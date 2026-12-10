"""Quản lý tác vụ phân loại Song Type hàng loạt chạy ngầm (Thread-safe Snapshot).

Thiết kế theo khuôn SpotifyBatchJobManager:
- Chạy trên background thread, không block WebSocket của Streamlit.
- Hỗ trợ dừng giữa chừng (stop_job) và bảo toàn các kết quả đã xử lý.
- Tự động dọn job đã kết thúc quá TTL (mặc định 1 giờ).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..core.config import SONG_TYPE_BATCH_WORKERS
from ..core.models.song_type import SongTypeRequestItem, SongTypeResult
from .base_batch_job_manager import (
    DEFAULT_JOB_TTL_SECONDS,
    BaseBackgroundJob,
    BaseBackgroundJobManager,
)
from .song_type_service import SongTypeService

logger = logging.getLogger(__name__)


class SongTypeJobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class SongTypeBatchJobSnapshot:
    """Bản chụp trạng thái an toàn đa luồng của một phiên phân loại Song Type hàng loạt."""

    job_id: str
    status: SongTypeJobStatus
    phase: str
    total_tracks: int
    completed_tracks: int
    current_query: str
    counts_by_type: dict[str, int]
    needs_review_count: int
    elapsed_sec: float
    eta_sec: float
    results: list[SongTypeResult]
    evaluation: dict[str, Any] | None
    original_df: Any
    error_message: str | None
    stop_requested: bool


class SongTypeBatchJob(BaseBackgroundJob):
    """Thực thể đại diện cho một tác vụ phân loại Song Type hàng loạt độc lập."""

    def __init__(
        self,
        job_id: str,
        items: list[SongTypeRequestItem],
        original_df: Any = None,
        use_public_lookup: bool = True,
        use_gemini: bool = True,
        max_workers: int = SONG_TYPE_BATCH_WORKERS,
    ):
        self.items = list(items)
        super().__init__(job_id=job_id, total_tracks=len(self.items))
        self.original_df = original_df
        self.use_public_lookup = bool(use_public_lookup)
        self.use_gemini = bool(use_gemini)
        self.max_workers = max(1, min(int(max_workers), 8))

        self.status: SongTypeJobStatus = SongTypeJobStatus.QUEUED
        self.phase: str = "QUEUED"
        self.counts_by_type: dict[str, int] = {
            "ORIGINAL": 0,
            "REMIX": 0,
            "COVER": 0,
            "LIVE": 0,
            "UNCERTAIN": 0,
        }
        self.needs_review_count: int = 0
        self.results: list[SongTypeResult] = []
        self.evaluation: dict[str, Any] | None = None

    def build_snapshot(self) -> SongTypeBatchJobSnapshot:
        with self.lock:
            elapsed, eta = self._compute_timing(
                is_running=self.status == SongTypeJobStatus.RUNNING
            )
            return SongTypeBatchJobSnapshot(
                job_id=self.job_id,
                status=self.status,
                phase=self.phase,
                total_tracks=self.total_tracks,
                completed_tracks=self.completed_tracks,
                current_query=self.current_query,
                counts_by_type=dict(self.counts_by_type),
                needs_review_count=self.needs_review_count,
                elapsed_sec=elapsed,
                eta_sec=eta,
                results=list(self.results),
                evaluation=self.evaluation,
                original_df=self.original_df,
                error_message=self.error_message,
                stop_requested=self.stop_requested,
            )


class SongTypeBatchJobManager(
    BaseBackgroundJobManager[SongTypeBatchJob, SongTypeBatchJobSnapshot]
):
    """Quản lý các tác vụ phân loại Song Type chạy nền độc lập theo job_id."""

    _TERMINAL_STATUSES = (
        SongTypeJobStatus.COMPLETED,
        SongTypeJobStatus.STOPPED,
        SongTypeJobStatus.FAILED,
    )
    _STOPPABLE_STATUSES = (SongTypeJobStatus.QUEUED, SongTypeJobStatus.RUNNING)

    def __init__(
        self,
        song_type_service: SongTypeService,
        job_ttl_seconds: float = DEFAULT_JOB_TTL_SECONDS,
    ):
        super().__init__(job_ttl_seconds=job_ttl_seconds)
        self.song_type_service = song_type_service

    def update_service(self, song_type_service: SongTypeService) -> None:
        self.song_type_service = song_type_service

    def submit_job(
        self,
        items: list[SongTypeRequestItem],
        original_df: Any = None,
        use_public_lookup: bool = True,
        use_gemini: bool = True,
        max_workers: int = SONG_TYPE_BATCH_WORKERS,
    ) -> str:
        job = SongTypeBatchJob(
            job_id=self._new_job_id(),
            items=items,
            original_df=original_df,
            use_public_lookup=use_public_lookup,
            use_gemini=use_gemini,
            max_workers=max_workers,
        )
        return self._register_and_start_job(
            job, target=self._run_job, thread_prefix="song-type-batch"
        )

    def _run_job(self, job: SongTypeBatchJob) -> None:
        with job.lock:
            if job.stop_requested:
                job.status = SongTypeJobStatus.STOPPED
                job.finish_time = time.time()
                return
            job.status = SongTypeJobStatus.RUNNING
            job.phase = "RULE"
            job.start_time = time.time()

        def _on_progress(
            phase: str, completed: int, total: int, item_res: SongTypeResult | None
        ) -> None:
            with job.lock:
                job.phase = phase
                job.completed_tracks = completed
                job.total_tracks = total
                if item_res is not None:
                    job.current_query = item_res.input_title
                    key = item_res.song_type.value
                    job.counts_by_type[key] = job.counts_by_type.get(key, 0) + 1
                    if item_res.needs_review:
                        job.needs_review_count += 1

        def _stop_check() -> bool:
            with job.lock:
                return job.stop_requested

        try:
            batch_results = self.song_type_service.classify_batch(
                items=job.items,
                use_public_lookup=job.use_public_lookup,
                use_gemini=job.use_gemini,
                max_workers=job.max_workers,
                on_progress=_on_progress,
                stop_check=_stop_check,
            )
            evaluation = self.song_type_service.evaluate(batch_results)
            with job.lock:
                job.results = list(batch_results)
                job.completed_tracks = len(job.results)
                counts = {"ORIGINAL": 0, "REMIX": 0, "COVER": 0, "LIVE": 0, "UNCERTAIN": 0}
                for r in job.results:
                    counts[r.song_type.value] = counts.get(r.song_type.value, 0) + 1
                job.counts_by_type = counts
                job.needs_review_count = sum(1 for r in job.results if r.needs_review)
                job.evaluation = evaluation
                job.finish_time = time.time()
                job.phase = "DONE"
                job.status = (
                    SongTypeJobStatus.STOPPED
                    if job.stop_requested
                    else SongTypeJobStatus.COMPLETED
                )
        except Exception as exc:
            logger.exception("Lỗi trong luồng ngầm SongTypeBatchJob %s: %s", job.job_id, exc)
            with job.lock:
                job.error_message = str(exc)
                job.finish_time = time.time()
                job.status = SongTypeJobStatus.FAILED


_song_type_batch_manager_instance: SongTypeBatchJobManager | None = None
_song_type_batch_manager_lock = threading.Lock()


def get_song_type_batch_job_manager(
    song_type_service: SongTypeService,
) -> SongTypeBatchJobManager:
    """Singleton getter đảm bảo các phiên phân loại Song Type không mất khi Streamlit rerun."""
    global _song_type_batch_manager_instance
    with _song_type_batch_manager_lock:
        if _song_type_batch_manager_instance is None:
            _song_type_batch_manager_instance = SongTypeBatchJobManager(
                song_type_service=song_type_service
            )
        else:
            _song_type_batch_manager_instance.update_service(song_type_service)
        return _song_type_batch_manager_instance
