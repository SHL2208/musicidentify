"""Controller điều phối yêu cầu phân loại Song Type (Tab 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ...core.interfaces.services.resolver_interface import IInputResolver
from ...core.models.song_type import SongTypeRequestItem, SongTypeResult
from ...services.song_type_service import SongTypeService
from ..schemas.dtos import StandardResponse


class SongTypeController:
    """Controller bọc StandardResponse cho các nghiệp vụ phân loại Song Type."""

    def __init__(
        self,
        song_type_service: SongTypeService,
        resolver: IInputResolver,
    ):
        self.song_type_service = song_type_service
        self.resolver = resolver

    def classify_single(
        self,
        title: str,
        artist: str = "",
        use_public_lookup: bool = True,
        use_gemini: bool = True,
        bypass_cache: bool = False,
    ) -> StandardResponse[SongTypeResult]:
        try:
            result = self.song_type_service.classify_single(
                title=title,
                artist=artist,
                use_public_lookup=use_public_lookup,
                use_gemini=use_gemini,
                bypass_cache=bypass_cache,
            )
            return StandardResponse[SongTypeResult](
                success=True,
                message="Phân loại Song Type thành công",
                data=result,
            )
        except Exception as exc:
            return StandardResponse[SongTypeResult](
                success=False,
                message=f"Lỗi khi phân loại Song Type: {exc}",
                error=str(exc),
            )

    def parse_batch_input(
        self, input_data: str | Path | pd.DataFrame
    ) -> StandardResponse[tuple[list[SongTypeRequestItem], Any]]:
        """Tái dùng parse_spotify_batch_input và tự nhận diện thêm cột Ground Truth 'Song Type'."""
        try:
            raw_items, orig_df = self.resolver.parse_spotify_batch_input(input_data)

            # Tìm cột Ground Truth 'Song Type' trong DataFrame gốc (nếu có)
            gt_col = None
            if isinstance(orig_df, pd.DataFrame):
                for col in orig_df.columns:
                    c_low = str(col).strip().lower()
                    if any(k in c_low for k in ("song type", "song_type", "loại bài", "work type")):
                        gt_col = col
                        break

            # Trích xuất danh sách SongTypeRequestItem giữ đúng thứ tự 1-1 với raw_items
            request_items: list[SongTypeRequestItem] = []
            if isinstance(orig_df, pd.DataFrame) and len(orig_df) >= len(raw_items):
                # Tìm cột title để khớp bỏ qua dòng trống giống parse_spotify_batch_input
                title_col = None
                artist_col = None
                release_date_col = None
                for c in orig_df.columns:
                    c_low = str(c).strip().lower()
                    if not title_col and any(
                        k in c_low
                        for k in ("tên bài", "title", "song", "track", "tên", "query", "từ khóa")
                    ):
                        title_col = c
                    if not artist_col and any(
                        k in c_low
                        for k in ("ca sĩ", "artist", "nghệ sĩ", "uploader", "singer", "performer")
                    ):
                        artist_col = c
                    if not release_date_col and any(
                        k in c_low
                        for k in ("release_date", "release date", "ngày phát hành", "phát hành")
                    ):
                        release_date_col = c
                if not title_col and len(orig_df.columns) > 0:
                    title_col = orig_df.columns[0]
                if not artist_col and len(orig_df.columns) > 1:
                    artist_col = orig_df.columns[1]

                idx_counter = 0
                for _, row in orig_df.iterrows():
                    t_val = (
                        str(row[title_col]).strip()
                        if title_col is not None and pd.notna(row[title_col])
                        else ""
                    )
                    if not t_val or t_val.lower() in ("nan", "none"):
                        continue
                    a_val = (
                        str(row[artist_col]).strip()
                        if artist_col is not None and pd.notna(row[artist_col])
                        else ""
                    )
                    gt_val = str(row[gt_col]).strip() if gt_col and pd.notna(row[gt_col]) else None
                    rel_val: str | None = None
                    if release_date_col and pd.notna(row[release_date_col]):
                        raw_rel = row[release_date_col]
                        if hasattr(raw_rel, "strftime"):
                            rel_val = raw_rel.strftime("%Y-%m-%d")
                        else:
                            s_rel = str(raw_rel).strip()
                            if s_rel and s_rel.lower() not in ("nan", "none", "nat"):
                                rel_val = (
                                    s_rel[:10]
                                    if len(s_rel) >= 10 and s_rel[:4].isdigit()
                                    else s_rel
                                )
                    idx_counter += 1
                    request_items.append(
                        SongTypeRequestItem(
                            index=idx_counter,
                            title=t_val,
                            artist=a_val,
                            release_date=rel_val,
                            ground_truth=gt_val,
                        )
                    )
            else:
                for i, raw in enumerate(raw_items, start=1):
                    request_items.append(
                        SongTypeRequestItem(
                            index=i,
                            title=str(raw.get("query") or "").strip(),
                            artist=str(raw.get("artist") or "").strip(),
                        )
                    )

            return StandardResponse[tuple[list[SongTypeRequestItem], Any]](
                success=True,
                message=f"Đã bóc tách {len(request_items)} bài hát",
                data=(request_items, orig_df),
            )
        except Exception as exc:
            return StandardResponse[tuple[list[SongTypeRequestItem], Any]](
                success=False,
                message=f"Lỗi khi đọc dữ liệu đầu vào: {exc}",
                error=str(exc),
            )
