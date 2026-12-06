"""Domain models cho tính năng phân loại Song Type (Tab 4).

Tách biệt hoàn toàn khỏi WorkType (luồng Check AI) để không ảnh hưởng DB,
báo cáo hay benchmark AI hiện có.
"""

from __future__ import annotations

import urllib.parse
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SongType(str, Enum):
    """Nhãn phân loại tác phẩm khớp 1-1 với cột 'Song Type' của testcase nghiệp vụ."""

    ORIGINAL = "ORIGINAL"
    REMIX = "REMIX"
    COVER = "COVER"
    LIVE = "LIVE"
    UNCERTAIN = "UNCERTAIN"


SONG_TYPE_DISPLAY_LABELS: dict[SongType, str] = {
    SongType.ORIGINAL: "Original",
    SongType.REMIX: "Remake/Remix",
    SongType.COVER: "Cover",
    SongType.LIVE: "Live",
    SongType.UNCERTAIN: "Uncertain",
}

SONG_TYPE_VI_LABELS: dict[SongType, str] = {
    SongType.ORIGINAL: "ORIGINAL (Bản gốc chính chủ)",
    SongType.REMIX: "REMAKE/REMIX (Bản phối / làm lại)",
    SongType.COVER: "COVER (Bản hát lại)",
    SongType.LIVE: "LIVE (Bản thu trực tiếp)",
    SongType.UNCERTAIN: "UNCERTAIN (Chưa đủ căn cứ)",
}


class DecisionSource(str, Enum):
    """Nguồn đưa ra phán quyết phân loại Song Type."""

    CACHE = "CACHE"
    RULE_KEYWORD = "RULE_KEYWORD"
    CATALOG = "CATALOG"
    DEEZER = "DEEZER"
    ITUNES = "ITUNES"
    PUBLIC_CATALOG = "PUBLIC_CATALOG"
    GEMINI = "GEMINI"
    DEFAULT = "DEFAULT"


class OriginCandidate(BaseModel):
    """Ứng viên đối chiếu từ nguồn công khai (Deezer / iTunes)."""

    title: str
    artist: str
    album: str = ""
    release_date: str = ""
    rank: int = 0
    url: str = ""
    provider: str = ""  # "deezer" | "itunes"
    title_similarity: float = 0.0


class SongTypeRequestItem(BaseModel):
    """Một mục bài hát đầu vào cho tác vụ phân loại Song Type."""

    index: int = 0
    title: str
    artist: str = ""
    release_date: str | None = None
    ground_truth: str | None = None
    raw_row: dict[str, Any] = Field(default_factory=dict)


class SongTypeResult(BaseModel):
    """Kết quả phân loại Song Type cho một bài hát."""

    index: int = 0
    input_title: str
    input_artist: str = ""
    song_type: SongType
    label_vi: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: DecisionSource = DecisionSource.DEFAULT
    reasons: list[str] = Field(default_factory=list)
    original_artist: str | None = None
    original_title: str | None = None
    original_release_date: str | None = None
    reference_url: str | None = None
    spotify_search_url: str = ""
    needs_review: bool = False
    ground_truth: SongType | None = None
    is_correct: bool | None = None

    @property
    def display_label(self) -> str:
        return SONG_TYPE_DISPLAY_LABELS.get(self.song_type, self.song_type.value)


def build_spotify_search_url(title: str, artist: str = "") -> str:
    """Sinh liên kết tìm kiếm Spotify Web Search cục bộ (0 quota Spotify API)."""
    clean_t = str(title or "").strip()
    clean_a = str(artist or "").strip()
    if not clean_t and not clean_a:
        return ""
    if clean_a and clean_a.lower() not in clean_t.lower():
        query = f"{clean_t} {clean_a}".strip()
    else:
        query = clean_t or clean_a
    encoded = urllib.parse.quote(query)
    return f"https://open.spotify.com/search/{encoded}"


def map_ground_truth_label(raw: Any) -> SongType | None:
    """Ánh xạ nhãn cột 'Song Type' trong file Excel/CSV sang chuẩn SongType enum."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("none", "nan", "null", "n/a", "-"):
        return None
    if "live" in s:
        return SongType.LIVE
    if "cover" in s:
        return SongType.COVER
    if any(k in s for k in ("remix", "remake", "lofi", "lo-fi", "mashup")):
        return SongType.REMIX
    if "original" in s or "goc" in s or "gốc" in s:
        return SongType.ORIGINAL
    if "uncertain" in s:
        return SongType.UNCERTAIN
    return None
