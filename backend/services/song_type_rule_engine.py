"""Tầng 1: Bộ quy tắc phân loại Song Type dựa trên từ khóa và Catalog (SongTypeRuleEngine).

Tái sử dụng các pattern đã được kiểm chứng từ work_type_resolver (DRY, không chỉnh sửa file cũ),
tách riêng nhãn LIVE và trả về UNCERTAIN khi không có dấu hiệu rõ ràng để nhường cho Tầng 2/3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..core.models.song_type import SONG_TYPE_VI_LABELS, DecisionSource, SongType
from .work_type_resolver import (
    COVER_KEYWORD_PATTERN,
    LIVE_ORIGINAL_PATTERN,
    REMIX_PATTERN,
    remove_accents,
)

if TYPE_CHECKING:
    from ..core.interfaces.repositories.catalog_repository_interface import ICatalogRepository


EXPLICIT_REMIX_PATTERN = re.compile(
    r"\b(remix|remake|vinahouse|club\s*mix|drill|nightcore|lofi|lo-fi|slowed|speed\s*up|sped\s*up|mashup)\b",
    re.IGNORECASE,
)

EXTRA_REMIX_TITLE_PATTERN = re.compile(
    r"(?:^|[\s_\-\(\[])(full\s*mix|mashup)(?:$|[\s_\-\)\]])",
    re.IGNORECASE,
)

GENRE_REMIX_PAREN_PATTERN = re.compile(
    r"[\(\[]\s*[^\)\]]*\b("
    r"rnb\s*soul|pop\s*ballad|rumba|cha\s*cha\s*cha|slap\s*house|"
    r"cinematic|mixset|deluxe|pop"
    r")\b[^\)\]]*[\)\]]",
    re.IGNORECASE,
)

LIVE_STRICT_PATTERN = re.compile(
    r"\b(live\s*session|live\s*at|live\s*concert|live\s*performance|live\s*version|live\s*ver|"
    r"live\s*acoustic|live\s*band|trực\s*tiếp|truc\s*tiep|sân\s*khấu|san\s*khau|\blive\b)\b",
    re.IGNORECASE,
)

EXPLICIT_COVER_TITLE_PATTERN = re.compile(
    r"\b(cover|hát\s*lại|hat\s*lai|cover\s*by|ft\.?\s*cover|hát\s*karaoke|"
    r"acoustic\s*cover|tập\s*hát|hát\s*nhép|ai\s*cover|cover\s*version|người\s*hát\s*sau)\b",
    re.IGNORECASE,
)

ARTIST_COVER_KEYWORD_PATTERN = re.compile(
    r"\b(cover|hát\s*lại|hat\s*lai|ai\s*cover|tập\s*hát|phòng\s*trà)\b",
    re.IGNORECASE,
)

AI_VOICE_ARTIST_PATTERN = re.compile(r"\b(ai|virtual|voice\s*clone)\b", re.IGNORECASE)

MEDLEY_TITLE_PATTERN = re.compile(
    r"(?:^|[\s\(\[\-])(lk|liên\s*khúc|lien\s*khuc|medley)\b",
    re.IGNORECASE,
)


@dataclass
class RuleVerdict:
    """Kết quả phán đoán của Tầng 1 (Rule + Catalog)."""

    song_type: SongType
    confidence: float
    source: DecisionSource
    reasons: list[str] = field(default_factory=list)
    original_artist: str | None = None
    original_title: str | None = None

    @property
    def label_vi(self) -> str:
        return SONG_TYPE_VI_LABELS.get(self.song_type, self.song_type.value)


class SongTypeRuleEngine:
    """Phân loại Song Type thuần túy từ tiêu đề, nghệ sĩ và danh mục Catalog (0ms, offline)."""

    def __init__(self, catalog_repo: ICatalogRepository | None = None):
        self.catalog_repo = catalog_repo

    def classify(self, title: str, artist: str = "") -> RuleVerdict:
        t_clean = str(title or "").strip()
        a_clean = str(artist or "").strip()
        if not t_clean:
            return RuleVerdict(
                song_type=SongType.UNCERTAIN,
                confidence=0.0,
                source=DecisionSource.DEFAULT,
                reasons=["Tiêu đề bài hát trống"],
            )

        title_lower = t_clean.lower()
        title_unacc = remove_accents(t_clean)
        combined_lower = f"{t_clean} {a_clean}".strip().lower()
        combined_unacc = remove_accents(combined_lower)

        famous_cover_catalog = (
            self.catalog_repo.get_famous_cover_catalog() if self.catalog_repo else {}
        )
        famous_remix_catalog = (
            self.catalog_repo.get_famous_remix_catalog() if self.catalog_repo else set()
        )
        specialized_cover_channels = (
            self.catalog_repo.get_specialized_cover_channels() if self.catalog_repo else set()
        )

        # 1. Kiểm tra từ khóa Cover / Explicit Remix / Live trên tiêu đề
        cover_match = COVER_KEYWORD_PATTERN.search(title_lower) or COVER_KEYWORD_PATTERN.search(
            title_unacc
        )
        explicit_cover_match = EXPLICIT_COVER_TITLE_PATTERN.search(
            title_lower
        ) or EXPLICIT_COVER_TITLE_PATTERN.search(title_unacc)
        explicit_remix_match = EXPLICIT_REMIX_PATTERN.search(
            title_lower
        ) or EXPLICIT_REMIX_PATTERN.search(title_unacc)
        live_title_match = (
            LIVE_STRICT_PATTERN.search(title_lower)
            or LIVE_STRICT_PATTERN.search(title_unacc)
            or LIVE_ORIGINAL_PATTERN.search(title_lower)
        )

        # 1a. Ưu tiên LIVE trên tiêu đề trước REMIX_PATTERN/live_acoustic khi không có từ khóa Remix/Cover rõ ràng
        if live_title_match and not explicit_remix_match and not explicit_cover_match:
            kw = live_title_match.group(0).strip()
            return RuleVerdict(
                song_type=SongType.LIVE,
                confidence=0.92,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[f"Tiêu đề chứa từ khóa bản thu trực tiếp ('{kw}')"],
                original_artist=a_clean or None,
                original_title=t_clean,
            )

        if cover_match and not explicit_remix_match:
            kw = cover_match.group(0).strip()
            return RuleVerdict(
                song_type=SongType.COVER,
                confidence=0.95,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[f"Tiêu đề chứa từ khóa Cover rõ ràng ('{kw}')"],
                original_title=t_clean,
            )

        # 2. Từ khóa Remix trên tiêu đề (kể cả ca xung đột như 'Lofi Cover' hoặc bản phối đổi thể loại trong ngoặc)
        remix_title_match = (
            REMIX_PATTERN.search(title_lower)
            or REMIX_PATTERN.search(title_unacc)
            or EXPLICIT_REMIX_PATTERN.search(title_lower)
            or EXPLICIT_REMIX_PATTERN.search(title_unacc)
            or EXTRA_REMIX_TITLE_PATTERN.search(title_lower)
            or EXTRA_REMIX_TITLE_PATTERN.search(title_unacc)
            or GENRE_REMIX_PAREN_PATTERN.search(title_lower)
            or GENRE_REMIX_PAREN_PATTERN.search(title_unacc)
        )
        if remix_title_match:
            kw = remix_title_match.group(0).strip()
            reasons = [f"Tiêu đề chứa từ khóa Remake/Remix ('{kw}')"]
            if cover_match:
                reasons.append(
                    f"Tiêu đề có cả '{cover_match.group(0).strip()}' và '{kw}' -> ưu tiên Remake/Remix"
                )
            return RuleVerdict(
                song_type=SongType.REMIX,
                confidence=0.95,
                source=DecisionSource.RULE_KEYWORD,
                reasons=reasons,
                original_artist=a_clean or None,
                original_title=t_clean,
            )

        # 3. Danh mục Remix kinh điển từ Catalog
        for r_title in famous_remix_catalog:
            if r_title and remove_accents(r_title) in title_unacc:
                return RuleVerdict(
                    song_type=SongType.REMIX,
                    confidence=0.90,
                    source=DecisionSource.CATALOG,
                    reasons=[f"Khớp danh mục Remix catalog ('{r_title}')"],
                    original_artist=a_clean or None,
                    original_title=t_clean,
                )

        # 4. Từ khóa Remix / Cover / Live trên tên nghệ sĩ (dùng pattern chặt để tránh false-positive kiểu WDM, Ca Sĩ Giấu Mặt)
        artist_lower = a_clean.lower()
        artist_unacc = remove_accents(a_clean)
        remix_comb_match = EXPLICIT_REMIX_PATTERN.search(
            artist_lower
        ) or EXPLICIT_REMIX_PATTERN.search(artist_unacc)
        if remix_comb_match:
            kw = remix_comb_match.group(0).strip()
            return RuleVerdict(
                song_type=SongType.REMIX,
                confidence=0.88,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[f"Thông tin bài/nghệ sĩ chứa từ khóa Remake/Remix ('{kw}')"],
                original_artist=a_clean or None,
                original_title=t_clean,
            )

        cover_artist_match = ARTIST_COVER_KEYWORD_PATTERN.search(
            artist_lower
        ) or ARTIST_COVER_KEYWORD_PATTERN.search(artist_unacc)
        if cover_artist_match:
            kw = cover_artist_match.group(0).strip()
            return RuleVerdict(
                song_type=SongType.COVER,
                confidence=0.88,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[f"Thông tin nghệ sĩ chứa từ khóa Cover ('{kw}')"],
                original_title=t_clean,
            )

        live_comb_match = LIVE_STRICT_PATTERN.search(
            combined_lower
        ) or LIVE_ORIGINAL_PATTERN.search(combined_lower)
        if live_comb_match:
            kw = live_comb_match.group(0).strip()
            return RuleVerdict(
                song_type=SongType.LIVE,
                confidence=0.85,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[f"Thông tin bài/nghệ sĩ chứa dấu hiệu Live ('{kw}')"],
                original_artist=a_clean or None,
                original_title=t_clean,
            )

        # 6. Đối soát danh mục bài hát kinh điển thường bị Cover
        for song_name, orig_singer in famous_cover_catalog.items():
            song_unacc = remove_accents(song_name)
            orig_unacc = remove_accents(orig_singer)
            if song_unacc and song_unacc in title_unacc:
                if orig_unacc and orig_unacc not in combined_unacc:
                    return RuleVerdict(
                        song_type=SongType.COVER,
                        confidence=0.92,
                        source=DecisionSource.CATALOG,
                        reasons=[
                            f"Bài hát kinh điển '{song_name}' (gốc: {orig_singer}) được thể hiện bởi '{a_clean or 'không rõ'}'"
                        ],
                        original_artist=orig_singer,
                        original_title=song_name,
                    )
                if orig_unacc and orig_unacc in combined_unacc:
                    return RuleVerdict(
                        song_type=SongType.ORIGINAL,
                        confidence=0.92,
                        source=DecisionSource.CATALOG,
                        reasons=[
                            f"Khớp ca sĩ gốc '{orig_singer}' của bài '{song_name}' trong Catalog"
                        ],
                        original_artist=orig_singer,
                        original_title=song_name,
                    )

        # 7. Đối soát kênh / nghệ sĩ chuyên cover
        for cov_channel in specialized_cover_channels:
            cov_unacc = remove_accents(cov_channel)
            if cov_unacc and cov_unacc in combined_unacc:
                return RuleVerdict(
                    song_type=SongType.COVER,
                    confidence=0.90,
                    source=DecisionSource.CATALOG,
                    reasons=[f"Nghệ sĩ/kênh thuộc danh mục chuyên Cover ('{cov_channel}')"],
                    original_title=t_clean,
                )

        # 8. Nghệ sĩ ảo / AI Voice Clone
        if a_clean and AI_VOICE_ARTIST_PATTERN.search(a_clean):
            return RuleVerdict(
                song_type=SongType.COVER,
                confidence=0.85,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[f"Tên nghệ sĩ có dấu hiệu AI/Voice Clone ('{a_clean}')"],
                original_title=t_clean,
            )

        # 9. Dấu hiệu Liên khúc / Medley (không chốt cứng -> đẩy Gemini phân biệt tự hát vs hát lại)
        if MEDLEY_TITLE_PATTERN.search(title_lower) or MEDLEY_TITLE_PATTERN.search(title_unacc):
            return RuleVerdict(
                song_type=SongType.UNCERTAIN,
                confidence=0.0,
                source=DecisionSource.RULE_KEYWORD,
                reasons=[
                    "Tiêu đề là Liên khúc/Medley -> cần Gemini phân biệt hát bài chính chủ hay hát lại"
                ],
            )

        # 10. Không có dấu hiệu rõ ràng -> Trả UNCERTAIN để Tầng 2/3 xử lý
        return RuleVerdict(
            song_type=SongType.UNCERTAIN,
            confidence=0.0,
            source=DecisionSource.DEFAULT,
            reasons=["Tiêu đề và nghệ sĩ không có từ khóa đặc trưng; cần đối chiếu nguồn gốc"],
        )
