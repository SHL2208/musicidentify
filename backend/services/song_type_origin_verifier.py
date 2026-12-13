"""Tầng 2: Đối chiếu nghệ sĩ/bản phát hành gốc qua API công khai miễn phí (Deezer + iTunes).

Hoàn toàn KHÔNG tiêu tốn quota Spotify API:
- Deezer Search API (https://api.deezer.com/search): nhanh (~6 req/s), có 'rank' (độ phổ biến).
- iTunes Search API (https://itunes.apple.com/search): miễn phí, có 'releaseDate' chuẩn ISO-8601,
  ưu tiên store VN và tích hợp circuit-breaker khi gặp 403/429.
- Kết hợp cache SQLite theo core_title để nhiều bản cover cùng tên chỉ lookup đúng 1 lần.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from typing import Any, cast

import requests
from requests.adapters import HTTPAdapter

from ..core.config import (
    SONG_TYPE_COVER_MIN_YEAR_GAP,
    SONG_TYPE_DEEZER_MAX_CPS,
    SONG_TYPE_ITUNES_COUNTRY,
    SONG_TYPE_ITUNES_MAX_CPS,
)
from ..core.models.song_type import DecisionSource, OriginCandidate, SongType
from ..core.utils import normalize_vietnamese_text
from .song_type_cache_service import SongTypeCacheService
from .song_type_rule_engine import MEDLEY_TITLE_PATTERN

logger = logging.getLogger(__name__)

BRACKET_PATTERN = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
FEAT_SUFFIX_PATTERN = re.compile(r"(?i)\s+\b(?:ft\.?|feat\.?|featuring)\s+.*$")
DERIVATIVE_CANDIDATE_PATTERN = re.compile(
    r"\b(remix|remake|cover|karaoke|instrumental|beat|lofi|lo-fi|slowed|speed\s*up|sped\s*up|"
    r"nightcore|vinahouse|mashup|live|acoustic|piano\s*ver|guitar\s*ver|ringtone|tribute)\b",
    re.IGNORECASE,
)
ARTIST_SPLIT_PATTERN = re.compile(r"[,&/;|+]|\b(?:feat\.?|ft\.?|x|and|và)\b", re.IGNORECASE)
CHANNEL_STUDIO_ARTIST_PATTERN = re.compile(
    r"\b(media|music|channel|studio|official|entertainment|records|production|productions|tv|audio)\b",
    re.IGNORECASE,
)
BENIGN_BRACKET_PATTERN = re.compile(
    r"\b(official|mv|music\s*video|lyric|lyrics|audio|ost|soundtrack|theme\s*song|"
    r"feat\.?|ft\.?|featuring|intro|outro|interlude|original)\b",
    re.IGNORECASE,
)
RECENT_SELF_RELEASE_WINDOW_DAYS = 180
HIGH_CONFIDENCE_DEEZER_RANK = 150000


class _RatePacer:
    """Bộ điều tiết tốc độ gọi API đơn giản, an toàn đa luồng."""

    def __init__(self, max_calls_per_sec: float):
        self.min_interval = 1.0 / max(0.05, float(max_calls_per_sec))
        self._lock = threading.Lock()
        self._last_ts = 0.0

    def pace(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_ts = time.monotonic()


def extract_core_title(title: str) -> str:
    """Trích xuất tên bài hát lõi (bỏ ngoặc, feat, hậu tố nhiễu) để tìm bản gốc."""
    t = str(title or "").strip()
    if not t:
        return ""
    t = BRACKET_PATTERN.sub(" ", t)
    t = FEAT_SUFFIX_PATTERN.sub("", t)
    if " - " in t:
        t = t.split(" - ", 1)[0]
    t = re.sub(r"\s+", " ", t).strip(" -–—_|/")
    return t


def _norm(text: str) -> str:
    return normalize_vietnamese_text(text or "", remove_special_chars=True).lower().strip()


def _norm_accented(text: str) -> str:
    """Chuẩn hóa giữ dấu tiếng Việt (NFC, lowercase, bỏ ký tự đặc biệt)."""
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _title_similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    aa, ab = _norm_accented(a), _norm_accented(b)
    if aa == ab:
        return 1.0
    unacc_sim = 1.0 if na == nb else SequenceMatcher(None, na, nb).ratio()
    acc_sim = SequenceMatcher(None, aa, ab).ratio() if aa and ab else unacc_sim
    return 0.65 * acc_sim + 0.35 * unacc_sim


def _is_generic_short_title(core_title: str) -> bool:
    """Tên bài ngắn/phổ thông (<= 2 từ hoặc <= 8 ký tự) rất dễ trùng tên ngẫu nhiên."""
    n = _norm(core_title)
    if not n:
        return True
    return len(n) <= 8 or len(n.split()) <= 2


def _parse_date_str(release_date: str | None) -> str | None:
    if not release_date:
        return None
    s = str(release_date).strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    m_yr = re.match(r"^(\d{4})", s)
    if m_yr:
        return f"{m_yr.group(1)}-01-01"
    return None


def _parse_year(release_date: str) -> int | None:
    if not release_date:
        return None
    m = re.match(r"^(\d{4})", str(release_date).strip())
    if not m:
        return None
    yr = int(m.group(1))
    return yr if 1900 <= yr <= 2100 else None


def _is_recent_self_release(cand_date: str | None, input_date: str | None) -> bool:
    """Kiểm tra ứng viên có ngày phát hành gần trùng hoặc muộn hơn input_release_date không."""
    if not cand_date or not input_date:
        return False
    try:
        c_dt = date.fromisoformat(cand_date)
        i_dt = date.fromisoformat(input_date)
    except ValueError:
        return False
    return (i_dt - c_dt).days < RECENT_SELF_RELEASE_WINDOW_DAYS


def _has_variant_bracket(title: str) -> bool:
    """Phát hiện ngoặc chứa hậu tố phiên bản/thể loại chưa rõ (không phải tag metadata thông thường)."""
    for match in BRACKET_PATTERN.findall(str(title or "")):
        inner = match[1:-1].strip()
        if not inner:
            continue
        if BENIGN_BRACKET_PATTERN.search(inner):
            continue
        # Chỉ cảnh giác các hậu tố chữ Latin ngắn có khả năng là tag phối khí/phiên bản
        if re.fullmatch(r"[A-Za-z0-9À-ỹ\s\-&+#\"']{2,30}", inner):
            return True
    return False


def _artists_match(input_artist: str, cand_artist: str) -> bool:
    """Kiểm tra nghệ sĩ đầu vào có trùng khớp nghệ sĩ của ứng viên không."""
    if not input_artist or not cand_artist:
        return False
    in_parts = [_norm(p) for p in ARTIST_SPLIT_PATTERN.split(input_artist) if _norm(p)]
    ca_parts = [_norm(p) for p in ARTIST_SPLIT_PATTERN.split(cand_artist) if _norm(p)]
    if not in_parts or not ca_parts:
        return False
    for ip in in_parts:
        for cp in ca_parts:
            if ip == cp:
                return True
            if len(ip) >= 4 and len(cp) >= 4 and (ip in cp or cp in ip):
                return True
            if SequenceMatcher(None, ip, cp).ratio() >= 0.85:
                return True
    return False


@dataclass
class OriginVerdict:
    """Kết quả đối chiếu nguồn gốc từ API công khai (Deezer / iTunes)."""

    song_type: SongType
    confidence: float
    source: DecisionSource
    reasons: list[str] = field(default_factory=list)
    original_artist: str | None = None
    original_title: str | None = None
    original_release_date: str | None = None
    reference_url: str | None = None
    candidates: list[OriginCandidate] = field(default_factory=list)
    needs_llm_confirmation: bool = False


class PublicOriginVerifier:
    """Đối chiếu nghệ sĩ gốc bằng Deezer Search + iTunes Search (0% Spotify API quota)."""

    DEEZER_ENDPOINT = "https://api.deezer.com/search"
    ITUNES_ENDPOINT = "https://itunes.apple.com/search"

    def __init__(
        self,
        cache_service: SongTypeCacheService | None = None,
        deezer_max_cps: float = SONG_TYPE_DEEZER_MAX_CPS,
        itunes_max_cps: float = SONG_TYPE_ITUNES_MAX_CPS,
        itunes_country: str = SONG_TYPE_ITUNES_COUNTRY,
        min_year_gap: int = SONG_TYPE_COVER_MIN_YEAR_GAP,
        http_timeout: float = 5.0,
        http_getter: Any = None,
    ):
        self.cache_service = cache_service
        self._deezer_pacer = _RatePacer(deezer_max_cps)
        self._itunes_pacer = _RatePacer(itunes_max_cps)
        self.itunes_country = itunes_country
        self.min_year_gap = max(1, int(min_year_gap))
        self.http_timeout = float(http_timeout)
        self._http_getter = http_getter
        self._itunes_cooldown_until = 0.0
        self._cb_lock = threading.Lock()
        self._thread_local = threading.local()

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(
                {
                    "User-Agent": "MusicIdentify-SongType/1.0 (+https://localhost)",
                    "Accept": "application/json",
                }
            )
            self._thread_local.session = sess
        return sess

    def _fetch_json(self, url: str) -> dict[str, Any] | None:
        if self._http_getter is not None:
            return self._http_getter(url)
        resp = self._get_session().get(url, timeout=self.http_timeout)
        if resp.status_code in (403, 429):
            raise urllib.error.HTTPError(
                url,
                resp.status_code,
                resp.reason or "Rate Limited",
                cast(Any, resp.headers),
                None,
            )
        resp.raise_for_status()
        return resp.json()

    def _is_itunes_in_cooldown(self) -> bool:
        with self._cb_lock:
            return time.monotonic() < self._itunes_cooldown_until

    def _trip_itunes_cooldown(self, seconds: float = 60.0) -> None:
        with self._cb_lock:
            self._itunes_cooldown_until = max(
                self._itunes_cooldown_until, time.monotonic() + seconds
            )

    def _search_deezer(self, core_title: str, limit: int = 15) -> list[OriginCandidate]:
        self._deezer_pacer.pace()
        params = urllib.parse.urlencode({"q": f'track:"{core_title}"', "limit": limit})
        url = f"{self.DEEZER_ENDPOINT}?{params}"
        try:
            payload = self._fetch_json(url) or {}
            items = payload.get("data") or []
            if not items and len(core_title.split()) >= 2:
                # Fallback tìm rộng không ngoặc kép cho tên bài >= 2 từ
                self._deezer_pacer.pace()
                params_broad = urllib.parse.urlencode({"q": core_title, "limit": limit})
                payload = self._fetch_json(f"{self.DEEZER_ENDPOINT}?{params_broad}") or {}
                items = payload.get("data") or []
        except Exception as exc:
            logger.debug("Lỗi gọi Deezer API cho '%s': %s", core_title, exc)
            return []

        results: list[OriginCandidate] = []
        for it in items:
            raw_title = str(it.get("title") or "").strip()
            artist_obj = it.get("artist") or {}
            artist_name = str(artist_obj.get("name") or "").strip()
            if not raw_title or not artist_name:
                continue
            if DERIVATIVE_CANDIDATE_PATTERN.search(raw_title):
                continue
            cand_core = extract_core_title(raw_title)
            sim = _title_similarity(core_title, cand_core)
            if sim < 0.88:
                continue
            results.append(
                OriginCandidate(
                    title=raw_title,
                    artist=artist_name,
                    album=str((it.get("album") or {}).get("title") or ""),
                    release_date="",
                    rank=int(it.get("rank") or 0),
                    url=str(it.get("link") or ""),
                    provider="deezer",
                    title_similarity=round(sim, 4),
                )
            )
        return results

    def _search_itunes(
        self, core_title: str, country: str | None = None, limit: int = 15
    ) -> list[OriginCandidate]:
        if self._is_itunes_in_cooldown():
            return []
        self._itunes_pacer.pace()
        params = urllib.parse.urlencode(
            {
                "term": core_title,
                "media": "music",
                "entity": "song",
                "country": country or self.itunes_country,
                "limit": limit,
            }
        )
        url = f"{self.ITUNES_ENDPOINT}?{params}"
        try:
            payload = self._fetch_json(url) or {}
            items = payload.get("results") or []
        except urllib.error.HTTPError as http_err:
            if http_err.code in (403, 429):
                logger.warning(
                    "iTunes Search API trả HTTP %s -> tạm nghỉ 60s (circuit-breaker)",
                    http_err.code,
                )
                self._trip_itunes_cooldown(60.0)
            else:
                logger.debug("Lỗi HTTP iTunes cho '%s': %s", core_title, http_err)
            return []
        except Exception as exc:
            logger.debug("Lỗi gọi iTunes API cho '%s': %s", core_title, exc)
            return []

        results: list[OriginCandidate] = []
        for it in items:
            raw_title = str(it.get("trackName") or "").strip()
            artist_name = str(it.get("artistName") or "").strip()
            if not raw_title or not artist_name:
                continue
            if DERIVATIVE_CANDIDATE_PATTERN.search(raw_title):
                continue
            cand_core = extract_core_title(raw_title)
            sim = _title_similarity(core_title, cand_core)
            if sim < 0.88:
                continue
            rel_raw = str(it.get("releaseDate") or "").strip()
            rel_date = rel_raw[:10] if len(rel_raw) >= 10 else rel_raw
            results.append(
                OriginCandidate(
                    title=raw_title,
                    artist=artist_name,
                    album=str(it.get("collectionName") or ""),
                    release_date=rel_date,
                    rank=0,
                    url=str(it.get("trackViewUrl") or ""),
                    provider="itunes",
                    title_similarity=round(sim, 4),
                )
            )
        return results

    def lookup_candidates(self, core_title: str, input_artist: str = "") -> list[OriginCandidate]:
        """Tra cứu danh sách ứng viên cho core_title (có cache SQLite)."""
        clean_core = core_title.strip()
        if not clean_core:
            return []

        if self.cache_service is not None:
            is_hit, cached = self.cache_service.get_origin_candidates(clean_core)
            if is_hit:
                return cached

        deezer_cands = self._search_deezer(clean_core)

        # Gọi iTunes có chọn lọc: chỉ bỏ qua nếu Deezer đã có bằng chứng mạnh (rank cao hoặc >= 2 nghệ sĩ)
        distinct_artists = {_norm(c.artist) for c in deezer_cands if c.artist}
        top_deezer_cand = max(deezer_cands, key=lambda c: c.rank, default=None)
        top_deezer_rank = top_deezer_cand.rank if top_deezer_cand else 0
        deezer_already_matched_input = bool(
            input_artist
            and top_deezer_cand is not None
            and _artists_match(input_artist, top_deezer_cand.artist)
            and (top_deezer_rank >= HIGH_CONFIDENCE_DEEZER_RANK or len(distinct_artists) >= 2)
        )
        need_itunes = (
            not deezer_already_matched_input
            and len(_norm(clean_core)) >= 4
            and (
                (not deezer_cands)
                or (len(distinct_artists) <= 1 and top_deezer_rank < HIGH_CONFIDENCE_DEEZER_RANK)
                or (len(distinct_artists) >= 2 and top_deezer_rank < HIGH_CONFIDENCE_DEEZER_RANK)
            )
        )

        itunes_cands: list[OriginCandidate] = []
        if need_itunes:
            itunes_cands = self._search_itunes(clean_core, country=self.itunes_country)

        # Hợp nhất theo cặp (norm_artist, norm_title) giữ lại cả rank (Deezer) lẫn release_date (iTunes)
        merged: dict[tuple[str, str], OriginCandidate] = {}
        for cand in deezer_cands + itunes_cands:
            key = (_norm(cand.artist), _norm(extract_core_title(cand.title)))
            existing = merged.get(key)
            if existing is None:
                merged[key] = cand
            else:
                # Ưu tiên ngày phát hành sớm hơn và rank cao hơn
                best_date = existing.release_date
                if cand.release_date and (not best_date or cand.release_date < best_date):
                    best_date = cand.release_date
                best_rank = max(existing.rank, cand.rank)
                best_url = existing.url or cand.url
                provider = (
                    "deezer+itunes" if existing.provider != cand.provider else existing.provider
                )
                merged[key] = OriginCandidate(
                    title=existing.title,
                    artist=existing.artist,
                    album=existing.album or cand.album,
                    release_date=best_date,
                    rank=best_rank,
                    url=best_url,
                    provider=provider,
                    title_similarity=max(existing.title_similarity, cand.title_similarity),
                )

        combined = list(merged.values())
        # Sắp xếp: ưu tiên bản có năm phát hành sớm hơn hoặc rank cao hơn
        combined.sort(
            key=lambda c: (
                0 if _parse_year(c.release_date) else 1,
                _parse_year(c.release_date) or 9999,
                -c.rank,
            )
        )

        if self.cache_service is not None:
            self.cache_service.set_origin_candidates(clean_core, combined)
        return combined

    def verify(
        self, title: str, artist: str = "", release_date: str | None = None
    ) -> OriginVerdict:
        """Đối chiếu nghệ sĩ đầu vào với tập ứng viên công khai từ Deezer/iTunes."""
        core_title = extract_core_title(title)
        if not core_title or len(_norm(core_title)) < 2:
            return OriginVerdict(
                song_type=SongType.UNCERTAIN,
                confidence=0.0,
                source=DecisionSource.DEFAULT,
                reasons=["Tên bài hát quá ngắn để đối chiếu nguồn công khai"],
            )

        clean_artist = str(artist or "").strip()
        candidates = self.lookup_candidates(core_title, input_artist=clean_artist)
        if not candidates:
            return OriginVerdict(
                song_type=SongType.UNCERTAIN,
                confidence=0.0,
                source=DecisionSource.PUBLIC_CATALOG,
                reasons=["Không tìm thấy ứng viên khớp tên bài trên Deezer/iTunes"],
                candidates=[],
            )

        if not clean_artist:
            return OriginVerdict(
                song_type=SongType.UNCERTAIN,
                confidence=0.0,
                source=DecisionSource.PUBLIC_CATALOG,
                reasons=["Thiếu tên nghệ sĩ đầu vào để đối chiếu bản gốc"],
                candidates=candidates[:5],
            )

        input_date_str = _parse_date_str(release_date)
        input_year = _parse_year(input_date_str or "")
        is_generic_short = _is_generic_short_title(core_title)
        is_channel_artist = bool(CHANNEL_STUDIO_ARTIST_PATTERN.search(clean_artist))
        is_medley = bool(MEDLEY_TITLE_PATTERN.search(str(title or "")))
        has_variant_bracket = _has_variant_bracket(title)
        skip_auto_original = is_channel_artist or is_medley or has_variant_bracket
        if is_medley:
            skip_reason = "Tiêu đề là Liên khúc/Medley, cần Gemini kiểm chứng"
        elif is_channel_artist:
            skip_reason = (
                "Nghệ sĩ có dấu hiệu kênh/studio phát hành lại, cần Gemini kiểm chứng bản gốc"
            )
        else:
            skip_reason = (
                "Tiêu đề chứa hậu tố phiên bản/thể loại trong ngoặc, cần Gemini kiểm chứng"
            )

        matched_cands = [c for c in candidates if _artists_match(clean_artist, c.artist)]
        other_cands = [c for c in candidates if not _artists_match(clean_artist, c.artist)]

        # Chọn bản gốc sớm nhất dựa theo release_date (iTunes)
        dated_cands = [c for c in candidates if _parse_year(c.release_date) is not None]
        earliest_cand = (
            min(dated_cands, key=lambda c: (_parse_year(c.release_date) or 9999, -c.rank))
            if dated_cands
            else None
        )

        # Chọn bản phổ biến nhất theo rank (Deezer)
        ranked_cands = [c for c in candidates if c.rank > 0]
        top_ranked_cand = max(ranked_cands, key=lambda c: c.rank) if ranked_cands else None

        # 1. Nếu có ngày phát hành (iTunes): so sánh năm/ngày phát hành sớm nhất
        if earliest_cand is not None:
            earliest_date_str = _parse_date_str(earliest_cand.release_date)
            earliest_year = _parse_year(earliest_cand.release_date) or 9999
            if _artists_match(clean_artist, earliest_cand.artist):
                is_weak_self_match = (
                    not other_cands
                    and _is_recent_self_release(earliest_date_str, input_date_str)
                    and earliest_cand.rank < HIGH_CONFIDENCE_DEEZER_RANK
                )
                if skip_auto_original or is_weak_self_match:
                    reason_text = (
                        skip_reason
                        if skip_auto_original
                        else (
                            f"Chỉ khớp chính bản mới phát hành ({earliest_cand.release_date}) "
                            "và chưa có bản gốc đối chứng, cần Gemini kiểm chứng"
                        )
                    )
                    return OriginVerdict(
                        song_type=SongType.UNCERTAIN,
                        confidence=0.0,
                        source=self._source_for(earliest_cand),
                        reasons=[reason_text],
                        candidates=candidates[:5],
                        needs_llm_confirmation=True,
                    )
                return OriginVerdict(
                    song_type=SongType.ORIGINAL,
                    confidence=0.82,
                    source=self._source_for(earliest_cand),
                    reasons=[
                        f"Nghệ sĩ '{clean_artist}' khớp bản phát hành sớm nhất trên {earliest_cand.provider.upper()} ({earliest_cand.release_date})"
                    ],
                    original_artist=earliest_cand.artist,
                    original_title=earliest_cand.title,
                    original_release_date=earliest_cand.release_date,
                    reference_url=earliest_cand.url or None,
                    candidates=candidates[:5],
                )

            # Kiểm tra xem ứng viên khác có thực sự phát hành sớm hơn ngày đầu vào không
            is_strictly_earlier_than_input = True
            if input_date_str and earliest_date_str and earliest_date_str >= input_date_str:
                is_strictly_earlier_than_input = False

            matched_years: list[int] = [
                y for c in matched_cands if (y := _parse_year(c.release_date)) is not None
            ]
            ref_year = min(matched_years) if matched_years else input_year
            year_gap = (ref_year - earliest_year) if ref_year is not None else self.min_year_gap

            if is_strictly_earlier_than_input and year_gap >= self.min_year_gap:
                short_note = " (tên bài ngắn/phổ thông dễ trùng tên)" if is_generic_short else ""
                return OriginVerdict(
                    song_type=SongType.UNCERTAIN,
                    confidence=0.0,
                    source=self._source_for(earliest_cand),
                    reasons=[
                        f"Tìm thấy bài trùng tên của '{earliest_cand.artist}' ({earliest_cand.release_date}) trên {earliest_cand.provider.upper()}{short_note}, cần Gemini đối chiếu ngữ cảnh"
                    ],
                    candidates=candidates[:5],
                    needs_llm_confirmation=True,
                )

        # 2. Fallback theo độ phổ biến (rank) của Deezer khi thiếu release_date
        if top_ranked_cand is not None:
            if _artists_match(clean_artist, top_ranked_cand.artist):
                is_low_rank_single = (
                    not other_cands and top_ranked_cand.rank < HIGH_CONFIDENCE_DEEZER_RANK
                )
                if skip_auto_original or is_low_rank_single:
                    reason_text = (
                        skip_reason
                        if skip_auto_original
                        else (
                            f"Chỉ khớp duy nhất 1 bản rank thấp trên Deezer "
                            f"(rank={top_ranked_cand.rank}), cần Gemini kiểm chứng bản gốc"
                        )
                    )
                    return OriginVerdict(
                        song_type=SongType.UNCERTAIN,
                        confidence=0.0,
                        source=self._source_for(top_ranked_cand),
                        reasons=[reason_text],
                        candidates=candidates[:5],
                        needs_llm_confirmation=True,
                    )
                return OriginVerdict(
                    song_type=SongType.ORIGINAL,
                    confidence=0.78,
                    source=self._source_for(top_ranked_cand),
                    reasons=[
                        f"Nghệ sĩ '{clean_artist}' khớp bản phổ biến nhất trên Deezer (rank={top_ranked_cand.rank})"
                    ],
                    original_artist=top_ranked_cand.artist,
                    original_title=top_ranked_cand.title,
                    original_release_date=top_ranked_cand.release_date or None,
                    reference_url=top_ranked_cand.url or None,
                    candidates=candidates[:5],
                )

            best_matched_rank = max((c.rank for c in matched_cands), default=0)
            if top_ranked_cand.rank >= 150000 and (
                best_matched_rank == 0 or top_ranked_cand.rank >= best_matched_rank * 3
            ):
                short_note = " (tên bài ngắn/phổ thông dễ trùng tên)" if is_generic_short else ""
                return OriginVerdict(
                    song_type=SongType.UNCERTAIN,
                    confidence=0.0,
                    source=self._source_for(top_ranked_cand),
                    reasons=[
                        f"Có bản trùng tên của '{top_ranked_cand.artist}' (rank={top_ranked_cand.rank} vs {best_matched_rank}) trên Deezer{short_note}, cần Gemini đối chiếu ngữ cảnh"
                    ],
                    candidates=candidates[:5],
                    needs_llm_confirmation=True,
                )

        # 3. Nghệ sĩ đầu vào khớp duy nhất trong tập ứng viên (không có nghệ sĩ khác)
        if matched_cands and not other_cands:
            c0 = matched_cands[0]
            c0_date = _parse_date_str(c0.release_date)
            is_unverified_single = c0.rank < HIGH_CONFIDENCE_DEEZER_RANK and (
                not c0_date or _is_recent_self_release(c0_date, input_date_str)
            )
            if skip_auto_original or is_unverified_single:
                reason_text = (
                    skip_reason
                    if skip_auto_original
                    else (
                        f"Chỉ tìm thấy duy nhất bản phát hành của '{clean_artist}' trên "
                        f"{c0.provider.upper()} (chưa đủ căn cứ bản gốc), cần Gemini kiểm chứng"
                    )
                )
                return OriginVerdict(
                    song_type=SongType.UNCERTAIN,
                    confidence=0.0,
                    source=self._source_for(c0),
                    reasons=[reason_text],
                    candidates=candidates[:5],
                    needs_llm_confirmation=True,
                )
            return OriginVerdict(
                song_type=SongType.ORIGINAL,
                confidence=0.76,
                source=self._source_for(c0),
                reasons=[
                    f"Nghệ sĩ '{clean_artist}' là chủ thể duy nhất khớp trên {c0.provider.upper()}"
                ],
                original_artist=c0.artist,
                original_title=c0.title,
                original_release_date=c0.release_date or None,
                reference_url=c0.url or None,
                candidates=candidates[:5],
            )

        return OriginVerdict(
            song_type=SongType.UNCERTAIN,
            confidence=0.0,
            source=DecisionSource.PUBLIC_CATALOG,
            reasons=["Có nhiều nghệ sĩ trùng tên bài trên Deezer/iTunes, cần Gemini xác nhận"],
            candidates=candidates[:5],
            needs_llm_confirmation=True,
        )

    @staticmethod
    def _source_for(cand: OriginCandidate) -> DecisionSource:
        if cand.provider == "deezer":
            return DecisionSource.DEEZER
        if cand.provider == "itunes":
            return DecisionSource.ITUNES
        return DecisionSource.PUBLIC_CATALOG
