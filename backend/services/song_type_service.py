"""Orchestrator phân loại Song Type đa tầng (0% Spotify API Quota).

Luồng phân loại:
1. Cache SQLite (song_type_result_cache)
2. Tầng 1: SongTypeRuleEngine (Regex + Catalog, 0ms)
3. Tầng 2: PublicOriginVerifier (Deezer + iTunes, dedup & cache theo core_title)
4. Tầng 3: SongTypeLLMClassifier (Gemini text-only theo lô 20 bài/request)
5. Fallback: Nếu không có dấu hiệu & tắt tầng 2/3 -> ORIGINAL (conf=0.5, needs_review=True)
"""

from __future__ import annotations

import json
import logging
import re
import threading
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

from ..core.config import SONG_TYPE_BATCH_WORKERS
from ..core.models.song_type import (
    SONG_TYPE_VI_LABELS,
    DecisionSource,
    SongType,
    SongTypeRequestItem,
    SongTypeResult,
    build_spotify_search_url,
    map_ground_truth_label,
)
from .song_type_cache_service import SongTypeCacheService
from .song_type_llm_classifier import LLMTrackInput, LLMVerdict, SongTypeLLMClassifier
from .song_type_origin_verifier import (
    OriginVerdict,
    PublicOriginVerifier,
    extract_core_title,
)
from .song_type_rule_engine import RuleVerdict, SongTypeRuleEngine

if TYPE_CHECKING:
    from ..core.interfaces.services.resolver_interface import IInputResolver

logger = logging.getLogger(__name__)

URL_PREFIX_PATTERN = re.compile(r"^https?://", re.IGNORECASE)
SPOTIFY_URL_PATTERN = re.compile(
    r"(?:open\.spotify\.com/(?:intl-[a-z]+/)?track/|spotify:track:)", re.IGNORECASE
)


def _attach_ground_truth(result: SongTypeResult, raw_ground_truth: str | None) -> SongTypeResult:
    gt = map_ground_truth_label(raw_ground_truth)
    if gt is None:
        return result.model_copy(update={"ground_truth": None, "is_correct": None})
    return result.model_copy(update={"ground_truth": gt, "is_correct": (result.song_type == gt)})


class SongTypeService:
    """Dịch vụ điều phối phân loại Song Type đơn bài và hàng loạt."""

    def __init__(
        self,
        rule_engine: SongTypeRuleEngine,
        origin_verifier: PublicOriginVerifier,
        llm_classifier: SongTypeLLMClassifier,
        cache_service: SongTypeCacheService | None = None,
        resolver: IInputResolver | None = None,
    ):
        self.rule_engine = rule_engine
        self.origin_verifier = origin_verifier
        self.llm_classifier = llm_classifier
        self.cache_service = cache_service
        self.resolver = resolver

    def resolve_input_metadata(self, query: str, artist: str = "") -> tuple[str, str]:
        """Nếu đầu vào là URL (YouTube / Spotify), trích xuất title + artist nhẹ (0 tải audio, 0 Spotify API quota)."""
        clean_q = str(query or "").strip()
        clean_a = str(artist or "").strip()
        if not clean_q or not URL_PREFIX_PATTERN.match(clean_q):
            return clean_q, clean_a

        # 1. Link Spotify -> dùng public oEmbed (không cần OAuth, 0 quota Web API)
        if SPOTIFY_URL_PATTERN.search(clean_q):
            try:
                oembed_url = "https://open.spotify.com/oembed?url=" + urllib.parse.quote(
                    clean_q, safe=""
                )
                req = urllib.request.Request(
                    oembed_url, headers={"User-Agent": "MusicIdentify-SongType/1.0"}
                )
                with urllib.request.urlopen(req, timeout=6.0) as resp:  # nosec B310
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    title = str(data.get("title") or "").strip()
                    if title:
                        return title, clean_a
            except Exception as exc:
                logger.debug("Không thể lấy Spotify oEmbed cho '%s': %s", clean_q, exc)

        # 2. Link YouTube / URL khác -> dùng resolver.get_url_metadata (chỉ metadata, không tải audio)
        if self.resolver is not None and hasattr(self.resolver, "get_url_metadata"):
            try:
                meta_title, _ = self.resolver.get_url_metadata(clean_q)
                if meta_title:
                    t_str = str(meta_title).strip()
                    if not clean_a and " - " in t_str:
                        parts = t_str.split(" - ", 1)
                        return parts[1].strip(), parts[0].strip()
                    return t_str, clean_a
            except Exception as exc:
                logger.debug("Không thể lấy metadata URL '%s': %s", clean_q, exc)

        return clean_q, clean_a

    def classify_single(
        self,
        title: str,
        artist: str = "",
        release_date: str | None = None,
        use_public_lookup: bool = True,
        use_gemini: bool = True,
        bypass_cache: bool = False,
        ground_truth: str | None = None,
    ) -> SongTypeResult:
        resolved_title, resolved_artist = self.resolve_input_metadata(title, artist)
        item = SongTypeRequestItem(
            index=1,
            title=resolved_title,
            artist=resolved_artist,
            release_date=release_date,
            ground_truth=ground_truth,
        )
        results = self.classify_batch(
            items=[item],
            use_public_lookup=use_public_lookup,
            use_gemini=use_gemini,
            max_workers=1,
            bypass_cache=bypass_cache,
        )
        return results[0]

    def classify_batch(
        self,
        items: list[SongTypeRequestItem],
        use_public_lookup: bool = True,
        use_gemini: bool = True,
        max_workers: int = SONG_TYPE_BATCH_WORKERS,
        on_progress: Callable[[str, int, int, SongTypeResult | None], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
        bypass_cache: bool = False,
    ) -> list[SongTypeResult]:
        """Phân loại hàng loạt theo các pha: CACHE -> RULE -> PUBLIC_LOOKUP -> GEMINI."""
        total = len(items)
        if total == 0:
            return []

        def _is_stopped() -> bool:
            if not stop_check:
                return False
            try:
                return bool(stop_check())
            except Exception:
                return False

        def _notify(phase: str, done: int, res: SongTypeResult | None = None) -> None:
            if on_progress:
                try:
                    on_progress(phase, done, total, res)
                except Exception:
                    pass

        final_results: list[SongTypeResult | None] = [None] * total
        completed_count = 0
        lock = threading.Lock()

        # Lưu trữ trạng thái trung gian cho các bài chưa chốt
        rule_verdicts: dict[int, RuleVerdict] = {}
        origin_verdicts: dict[int, OriginVerdict] = {}
        pending_public_indices: list[int] = []
        pending_llm_indices: list[int] = []

        # ------------------------------------------------------------------
        # PHA 1: CACHE (1 batch query) + TẦNG 1 (RULE ENGINE) - Tức thì
        # ------------------------------------------------------------------
        use_result_cache = (
            self.cache_service is not None
            and not bypass_cache
            and (use_public_lookup or use_gemini)
        )
        cached_map: dict[int, SongTypeResult] = {}
        if use_result_cache and self.cache_service is not None:
            cached_map = self.cache_service.get_results_batch(
                [(it.title, it.artist) for it in items],
                use_public_lookup=use_public_lookup,
                use_gemini=use_gemini,
            )

        to_cache_entries: list[tuple[str, str, SongTypeResult]] = []

        for pos, item in enumerate(items):
            if _is_stopped():
                break

            search_url = build_spotify_search_url(item.title, item.artist)

            # 1a. Kiểm tra cache kết quả
            cached = cached_map.get(pos)
            if cached is not None:
                res = cached.model_copy(
                    update={
                        "index": item.index or (pos + 1),
                        "input_title": item.title,
                        "input_artist": item.artist,
                        "source": DecisionSource.CACHE,
                        "spotify_search_url": cached.spotify_search_url or search_url,
                    }
                )
                res = _attach_ground_truth(res, item.ground_truth)
                final_results[pos] = res
                completed_count += 1
                _notify("RULE", completed_count, res)
                continue

            # 1b. Chạy Tầng 1 (Rule + Catalog)
            rv = self.rule_engine.classify(item.title, item.artist)
            rule_verdicts[pos] = rv
            if rv.song_type != SongType.UNCERTAIN and rv.confidence >= 0.80:
                res = SongTypeResult(
                    index=item.index or (pos + 1),
                    input_title=item.title,
                    input_artist=item.artist,
                    song_type=rv.song_type,
                    label_vi=rv.label_vi,
                    confidence=rv.confidence,
                    source=rv.source,
                    reasons=list(rv.reasons),
                    original_artist=rv.original_artist,
                    original_title=rv.original_title,
                    spotify_search_url=search_url,
                    needs_review=False,
                )
                res = _attach_ground_truth(res, item.ground_truth)
                final_results[pos] = res
                completed_count += 1
                if use_result_cache:
                    to_cache_entries.append((item.title, item.artist, res))
                _notify("RULE", completed_count, res)
            else:
                if use_public_lookup:
                    pending_public_indices.append(pos)
                elif use_gemini:
                    pending_llm_indices.append(pos)
                else:
                    res = self._build_fallback_result(pos, item, rv, None)
                    final_results[pos] = res
                    completed_count += 1
                    _notify("RULE", completed_count, res)

        # ------------------------------------------------------------------
        # PHA 2: TẦNG 2 (PUBLIC ORIGIN VERIFIER - DEEZER + ITUNES)
        # ------------------------------------------------------------------
        if pending_public_indices and not _is_stopped():
            # Gom nhóm theo core_title để mỗi tên bài chỉ lookup Deezer/iTunes đúng 1 lần,
            # đồng thời verify & báo tiến độ ngay khi từng nhóm hoàn tất.
            workers = max(1, min(int(max_workers), 8))
            core_groups: dict[str, list[int]] = {}
            group_order: list[str] = []
            for pos in pending_public_indices:
                core = extract_core_title(items[pos].title)
                core_key = core.lower().strip() or f"__empty_{pos}"
                if core_key not in core_groups:
                    core_groups[core_key] = []
                    group_order.append(core_key)
                core_groups[core_key].append(pos)

            def _process_core_group(positions: list[int]) -> list[tuple[int, OriginVerdict]]:
                if _is_stopped():
                    return []
                # Gọi lookup 1 lần cho cả nhóm (lưu vào origin_lookup_cache),
                # các bài cùng core_title sau đó sẽ đọc từ cache 0ms.
                out_list: list[tuple[int, OriginVerdict]] = []
                for pos in positions:
                    if _is_stopped():
                        break
                    it = items[pos]
                    ov = self.origin_verifier.verify(
                        it.title, it.artist, release_date=it.release_date
                    )
                    out_list.append((pos, ov))
                return out_list

            executor = ThreadPoolExecutor(max_workers=workers)
            try:
                futures = [
                    executor.submit(_process_core_group, core_groups[k]) for k in group_order
                ]
                for fut in as_completed(futures):
                    if _is_stopped():
                        for pending_f in futures:
                            pending_f.cancel()
                        break
                    try:
                        group_verdicts = fut.result()
                    except Exception as exc:
                        logger.debug("Lỗi nhóm public lookup: %s", exc)
                        continue

                    for pos, ov in group_verdicts:
                        item = items[pos]
                        origin_verdicts[pos] = ov
                        if (
                            ov.song_type != SongType.UNCERTAIN
                            and not ov.needs_llm_confirmation
                            and ov.confidence >= 0.75
                        ):
                            res = SongTypeResult(
                                index=item.index or (pos + 1),
                                input_title=item.title,
                                input_artist=item.artist,
                                song_type=ov.song_type,
                                label_vi=SONG_TYPE_VI_LABELS[ov.song_type],
                                confidence=ov.confidence,
                                source=ov.source,
                                reasons=list(ov.reasons),
                                original_artist=ov.original_artist,
                                original_title=ov.original_title,
                                original_release_date=ov.original_release_date,
                                reference_url=ov.reference_url,
                                spotify_search_url=build_spotify_search_url(
                                    item.title, item.artist
                                ),
                                needs_review=ov.confidence < 0.60,
                            )
                            res = _attach_ground_truth(res, item.ground_truth)
                            final_results[pos] = res
                            with lock:
                                completed_count += 1
                                done_now = completed_count
                            if use_result_cache:
                                to_cache_entries.append((item.title, item.artist, res))
                            _notify("PUBLIC_LOOKUP", done_now, res)
                        elif use_gemini:
                            pending_llm_indices.append(pos)
                            with lock:
                                done_now = completed_count
                            _notify("PUBLIC_LOOKUP", done_now, None)
                        else:
                            res = self._build_fallback_result(pos, item, rule_verdicts.get(pos), ov)
                            final_results[pos] = res
                            with lock:
                                completed_count += 1
                                done_now = completed_count
                            if use_result_cache and res.source != DecisionSource.DEFAULT:
                                to_cache_entries.append((item.title, item.artist, res))
                            _notify("PUBLIC_LOOKUP", done_now, res)
            finally:
                executor.shutdown(wait=not _is_stopped(), cancel_futures=True)

        # ------------------------------------------------------------------
        # PHA 3: TẦNG 3 (GEMINI TEXT-ONLY SONG SONG THEO POOL API KEYS)
        # ------------------------------------------------------------------
        if pending_llm_indices and not _is_stopped():
            # Tổng hợp ngữ cảnh nhẹ cấp batch để hỗ trợ nhận diện Silent Cover (VD: album cover, trùng tên bài cùng tuần)
            artist_total_counts: dict[str, int] = {}
            artist_cover_counts: dict[str, int] = {}
            core_title_artists: dict[str, set[str]] = {}
            for pos_i, it in enumerate(items):
                a_key = str(it.artist or "").strip().lower()
                if a_key:
                    artist_total_counts[a_key] = artist_total_counts.get(a_key, 0) + 1
                    decided = final_results[pos_i]
                    if decided is not None and decided.song_type == SongType.COVER:
                        artist_cover_counts[a_key] = artist_cover_counts.get(a_key, 0) + 1
                core_key = extract_core_title(it.title).lower().strip()
                if core_key and a_key:
                    core_title_artists.setdefault(core_key, set()).add(a_key)

            llm_inputs: list[LLMTrackInput] = []
            for pos in pending_llm_indices:
                item = items[pos]
                ov = origin_verdicts.get(pos)
                rv = rule_verdicts.get(pos)
                hint_parts: list[str] = []
                if rv and rv.source == DecisionSource.RULE_KEYWORD and rv.reasons:
                    hint_parts.append(rv.reasons[0])
                if ov and ov.reasons:
                    hint_parts.append(ov.reasons[0])

                a_key = str(item.artist or "").strip().lower()
                if (
                    a_key
                    and artist_cover_counts.get(a_key, 0) >= 1
                    and artist_total_counts.get(a_key, 0) >= 2
                ):
                    hint_parts.append(
                        f"Cùng nghệ sĩ này có {artist_cover_counts[a_key]}/{artist_total_counts[a_key]} "
                        "bài khác trong lô đã xác định là COVER (cân nhắc khả năng album cover)"
                    )
                core_key = extract_core_title(item.title).lower().strip()
                if core_key and len(core_title_artists.get(core_key, set())) >= 2:
                    hint_parts.append(
                        f"Tên bài '{extract_core_title(item.title)}' xuất hiện ở "
                        f"{len(core_title_artists[core_key])} nghệ sĩ khác nhau trong cùng lô phát hành"
                    )

                prior_hint = " | ".join(hint_parts)
                llm_inputs.append(
                    LLMTrackInput(
                        index=pos,
                        title=item.title,
                        artist=item.artist,
                        release_date=item.release_date,
                        prior_hint=prior_hint,
                        candidates=ov.candidates if ov else [],
                    )
                )

            llm_verdicts: dict[int, LLMVerdict] = self.llm_classifier.classify_batch(llm_inputs)

            for pos in pending_llm_indices:
                if _is_stopped():
                    break
                item = items[pos]
                ov = origin_verdicts.get(pos)
                lv = llm_verdicts.get(pos)
                if lv is not None:
                    reasons = [lv.reason_vi] if lv.reason_vi else ["Phân loại bởi Gemini Text-Only"]
                    if ov and ov.reasons:
                        reasons.extend(ov.reasons[:1])
                    is_uncertain = (lv.song_type == SongType.UNCERTAIN) or (lv.confidence < 0.60)
                    resolved_type = SongType.UNCERTAIN if is_uncertain else lv.song_type
                    res = SongTypeResult(
                        index=item.index or (pos + 1),
                        input_title=item.title,
                        input_artist=item.artist,
                        song_type=resolved_type,
                        label_vi=SONG_TYPE_VI_LABELS[resolved_type],
                        confidence=lv.confidence,
                        source=DecisionSource.GEMINI,
                        reasons=reasons,
                        original_artist=None
                        if is_uncertain
                        else (lv.original_artist or (ov.original_artist if ov else None)),
                        original_title=(ov.original_title if ov else None) or item.title,
                        original_release_date=ov.original_release_date if ov else None,
                        reference_url=ov.reference_url if ov else None,
                        spotify_search_url=build_spotify_search_url(item.title, item.artist),
                        needs_review=is_uncertain or (lv.confidence < 0.70),
                    )
                    res = _attach_ground_truth(res, item.ground_truth)
                    if use_result_cache and not is_uncertain:
                        to_cache_entries.append((item.title, item.artist, res))
                else:
                    # Gemini lỗi API / không trả kết quả -> fallback giữ kết quả tầng trước + needs_review=True
                    res = self._build_fallback_result(
                        pos,
                        item,
                        rule_verdicts.get(pos),
                        ov,
                        extra_reason="Gemini không trả kết quả -> giữ phương án dự phòng",
                    )

                final_results[pos] = res
                completed_count += 1
                _notify("GEMINI", completed_count, res)

        if to_cache_entries and self.cache_service is not None:
            self.cache_service.set_results_batch(
                to_cache_entries,
                use_public_lookup=use_public_lookup,
                use_gemini=use_gemini,
            )

        return [r for r in final_results if r is not None]

    @staticmethod
    def _build_fallback_result(
        pos: int,
        item: SongTypeRequestItem,
        rv: RuleVerdict | None,
        ov: OriginVerdict | None,
        extra_reason: str | None = None,
    ) -> SongTypeResult:
        search_url = build_spotify_search_url(item.title, item.artist)

        # Nếu Tầng 2 đã có phán đoán nghi vấn (VD: COVER conf=0.72), ưu tiên giữ lại
        if ov is not None and ov.song_type != SongType.UNCERTAIN:
            reasons = list(ov.reasons)
            if extra_reason:
                reasons.append(extra_reason)
            res = SongTypeResult(
                index=item.index or (pos + 1),
                input_title=item.title,
                input_artist=item.artist,
                song_type=ov.song_type,
                label_vi=SONG_TYPE_VI_LABELS[ov.song_type],
                confidence=ov.confidence,
                source=ov.source,
                reasons=reasons,
                original_artist=ov.original_artist,
                original_title=ov.original_title,
                original_release_date=ov.original_release_date,
                reference_url=ov.reference_url,
                spotify_search_url=search_url,
                needs_review=True,
            )
            return _attach_ground_truth(res, item.ground_truth)

        reasons = list(rv.reasons) if rv and rv.reasons else []
        if ov and ov.reasons:
            reasons.extend(ov.reasons[:1])
        if extra_reason:
            reasons.append(extra_reason)
        if not reasons:
            reasons = ["Không có dấu hiệu Cover/Remix/Live -> mặc định Original (cần rà soát)"]

        res = SongTypeResult(
            index=item.index or (pos + 1),
            input_title=item.title,
            input_artist=item.artist,
            song_type=SongType.ORIGINAL,
            label_vi=SONG_TYPE_VI_LABELS[SongType.ORIGINAL],
            confidence=0.50,
            source=DecisionSource.DEFAULT,
            reasons=reasons,
            original_artist=item.artist or None,
            original_title=item.title,
            spotify_search_url=search_url,
            needs_review=True,
        )
        return _attach_ground_truth(res, item.ground_truth)

    @staticmethod
    def evaluate(results: list[SongTypeResult]) -> dict[str, Any] | None:
        """Tính Accuracy, Precision/Recall/F1 và Ma trận nhầm lẫn 4 lớp cho các bài có Ground Truth."""
        labeled = [r for r in results if r.ground_truth is not None]
        if not labeled:
            return None

        from benchmark_evaluator import calculate_work_type_confusion_matrix

        y_true = [r.ground_truth.value for r in labeled if r.ground_truth is not None]
        y_pred = [r.song_type.value for r in labeled]
        return calculate_work_type_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            labels=["ORIGINAL", "REMIX", "COVER", "LIVE"],
        )
