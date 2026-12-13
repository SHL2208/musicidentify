"""Bộ đệm SQLite cục bộ cho tính năng Phân loại Song Type.

Lưu trữ 2 bảng độc lập trong data/song_type_cache.sqlite:
1. song_type_result_cache: Cache kết quả phân loại theo (pipeline_version, title, artist, flags).
2. origin_lookup_cache: Cache tập ứng viên Deezer/iTunes theo core_title (nhiều bản cover
   cùng tên bài chỉ cần gọi API công khai đúng 1 lần).
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..core.config import (
    SONG_TYPE_CACHE_DB_PATH,
    SONG_TYPE_CACHE_TTL_DAYS,
    SONG_TYPE_PIPELINE_VERSION,
)
from ..core.models.song_type import OriginCandidate, SongTypeResult
from ..core.utils import normalize_vietnamese_text

logger = logging.getLogger(__name__)


def _norm_key(text: str) -> str:
    return normalize_vietnamese_text(text or "", remove_special_chars=True).lower().strip()


class SongTypeCacheService:
    """Quản lý bộ đệm SQLite (WAL mode) an toàn đa luồng cho Song Type & Public Origin Lookup."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        ttl_days: int | None = None,
        pipeline_version: str | None = None,
    ):
        self.db_path = Path(db_path if db_path is not None else SONG_TYPE_CACHE_DB_PATH)
        self.ttl_days = max(1, int(ttl_days if ttl_days is not None else SONG_TYPE_CACHE_TTL_DAYS))
        self.pipeline_version = pipeline_version or SONG_TYPE_PIPELINE_VERSION
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connection() as conn:
                with conn:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS song_type_result_cache (
                            cache_key TEXT PRIMARY KEY,
                            title TEXT NOT NULL,
                            artist TEXT NOT NULL,
                            data JSON NOT NULL,
                            created_at REAL NOT NULL,
                            expires_at REAL NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_st_result_expires
                        ON song_type_result_cache(expires_at);
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS origin_lookup_cache (
                            core_title_key TEXT PRIMARY KEY,
                            core_title TEXT NOT NULL,
                            candidates JSON NOT NULL,
                            created_at REAL NOT NULL,
                            expires_at REAL NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_origin_lookup_expires
                        ON origin_lookup_cache(expires_at);
                        """
                    )
                    now = time.time()
                    conn.execute("DELETE FROM song_type_result_cache WHERE expires_at < ?;", (now,))
                    conn.execute("DELETE FROM origin_lookup_cache WHERE expires_at < ?;", (now,))
        except Exception as exc:
            logger.warning("⚠️ [SongTypeCacheService] Không thể khởi tạo SQLite Cache: %s", exc)

    def compute_result_key(
        self,
        title: str,
        artist: str = "",
        use_public_lookup: bool = True,
        use_gemini: bool = True,
    ) -> str:
        raw = (
            f"{self.pipeline_version}___{_norm_key(title)}___{_norm_key(artist)}"
            f"___p{int(use_public_lookup)}_g{int(use_gemini)}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def compute_origin_key(self, core_title: str) -> str:
        raw = f"origin_v1___{_norm_key(core_title)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def get_result(
        self,
        title: str,
        artist: str = "",
        use_public_lookup: bool = True,
        use_gemini: bool = True,
    ) -> SongTypeResult | None:
        if not (title or "").strip():
            return None
        key = self.compute_result_key(
            title=title,
            artist=artist,
            use_public_lookup=use_public_lookup,
            use_gemini=use_gemini,
        )
        now = time.time()
        try:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT data, expires_at FROM song_type_result_cache WHERE cache_key = ?;",
                    (key,),
                ).fetchone()
                if not row or float(row["expires_at"]) <= now:
                    return None
                payload = json.loads(row["data"])
                return SongTypeResult.model_validate(payload)
        except Exception as exc:
            logger.debug("Lỗi đọc song_type_result_cache: %s", exc)
            return None

    def set_result(
        self,
        title: str,
        artist: str,
        result: SongTypeResult,
        use_public_lookup: bool = True,
        use_gemini: bool = True,
    ) -> None:
        self.set_results_batch(
            [(title, artist, result)],
            use_public_lookup=use_public_lookup,
            use_gemini=use_gemini,
        )

    def get_results_batch(
        self,
        pairs: list[tuple[str, str]],
        use_public_lookup: bool = True,
        use_gemini: bool = True,
    ) -> dict[int, SongTypeResult]:
        """Đọc hàng loạt kết quả từ cache trong 1 kết nối SQLite duy nhất."""
        if not pairs:
            return {}
        key_to_indices: dict[str, list[int]] = {}
        for idx, (title, artist) in enumerate(pairs):
            if not (title or "").strip():
                continue
            k = self.compute_result_key(
                title=title,
                artist=artist,
                use_public_lookup=use_public_lookup,
                use_gemini=use_gemini,
            )
            key_to_indices.setdefault(k, []).append(idx)

        if not key_to_indices:
            return {}

        now = time.time()
        found: dict[int, SongTypeResult] = {}
        keys = list(key_to_indices.keys())
        try:
            with self._connection() as conn:
                # Chia chunk 500 keys để tránh giới hạn tham số SQLite
                for start in range(0, len(keys), 500):
                    chunk = keys[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT cache_key, data, expires_at FROM song_type_result_cache "  # nosec B608
                        f"WHERE cache_key IN ({placeholders});",
                        chunk,
                    ).fetchall()
                    for row in rows:
                        if float(row["expires_at"]) <= now:
                            continue
                        obj = SongTypeResult.model_validate(json.loads(row["data"]))
                        for idx in key_to_indices.get(row["cache_key"], ()):
                            found[idx] = obj
        except Exception as exc:
            logger.debug("Lỗi đọc batch song_type_result_cache: %s", exc)
        return found

    def set_results_batch(
        self,
        entries: list[tuple[str, str, SongTypeResult]],
        use_public_lookup: bool = True,
        use_gemini: bool = True,
    ) -> None:
        """Ghi hàng loạt kết quả vào cache trong 1 transaction SQLite duy nhất."""
        if not entries:
            return
        now = time.time()
        expires_at = now + self.ttl_days * 86400
        rows_to_insert: list[tuple[Any, ...]] = []
        for title, artist, result in entries:
            if not (title or "").strip():
                continue
            key = self.compute_result_key(
                title=title,
                artist=artist,
                use_public_lookup=use_public_lookup,
                use_gemini=use_gemini,
            )
            cache_obj = result.model_copy(
                update={"index": 0, "ground_truth": None, "is_correct": None}
            )
            rows_to_insert.append(
                (
                    key,
                    title.strip(),
                    (artist or "").strip(),
                    cache_obj.model_dump_json(),
                    now,
                    expires_at,
                )
            )
        if not rows_to_insert:
            return
        with self._lock:
            try:
                with self._connection() as conn:
                    with conn:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO song_type_result_cache
                            (cache_key, title, artist, data, created_at, expires_at)
                            VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            rows_to_insert,
                        )
            except Exception as exc:
                logger.debug("Lỗi ghi batch song_type_result_cache: %s", exc)

    def get_origin_candidates(self, core_title: str) -> tuple[bool, list[OriginCandidate]]:
        """Trả về (is_hit, candidates) từ origin_lookup_cache theo core_title."""
        if not (core_title or "").strip():
            return False, []
        key = self.compute_origin_key(core_title)
        now = time.time()
        try:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT candidates, expires_at FROM origin_lookup_cache WHERE core_title_key = ?;",
                    (key,),
                ).fetchone()
                if not row or float(row["expires_at"]) <= now:
                    return False, []
                raw_list: list[dict[str, Any]] = json.loads(row["candidates"])
                return True, [OriginCandidate.model_validate(c) for c in raw_list]
        except Exception as exc:
            logger.debug("Lỗi đọc origin_lookup_cache: %s", exc)
            return False, []

    def set_origin_candidates(self, core_title: str, candidates: list[OriginCandidate]) -> None:
        if not (core_title or "").strip():
            return
        key = self.compute_origin_key(core_title)
        now = time.time()
        # Negative cache (không có kết quả) giữ ngắn hơn (3 ngày) để tránh bám lỗi tạm thời
        ttl_days = self.ttl_days if candidates else min(3, self.ttl_days)
        expires_at = now + ttl_days * 86400
        payload = json.dumps([c.model_dump() for c in candidates], ensure_ascii=False)
        with self._lock:
            try:
                with self._connection() as conn:
                    with conn:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO origin_lookup_cache
                            (core_title_key, core_title, candidates, created_at, expires_at)
                            VALUES (?, ?, ?, ?, ?);
                            """,
                            (key, core_title.strip(), payload, now, expires_at),
                        )
            except Exception as exc:
                logger.debug("Lỗi ghi origin_lookup_cache: %s", exc)

    def clear_all(self) -> None:
        with self._lock:
            try:
                with self._connection() as conn:
                    with conn:
                        conn.execute("DELETE FROM song_type_result_cache;")
                        conn.execute("DELETE FROM origin_lookup_cache;")
            except Exception as exc:
                logger.debug("Lỗi xóa toàn bộ SongTypeCacheService: %s", exc)
