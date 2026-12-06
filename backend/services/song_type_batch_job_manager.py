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
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..core.config import SONG_TYPE_BATCH_WORKERS
from ..core.models.song_type import SongTypeRequestItem, SongTypeResult
from .song_type_service import SongTypeService

logger = logging.getLogger(__name__)

DEFAULT_JOB_TTL_SECONDS = 3600.0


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


class SongTypeBatchJob:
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
        self.job_id = job_id
        self.items = list(items)
        self.original_df = original_df
        self.use_public_lookup = bool(use_public_lookup)
        self.use_gemini = bool(use_gemini)
        self.max_workers = max(1, min(int(max_workers), 8))

        self.status: SongTypeJobStatus = SongTypeJobStatus.QUEUED
        self.phase: str = "QUEUED"
        self.total_tracks: int = len(self.items)
        self.completed_tracks: int = 0
        self.current_query: str = ""
        self.counts_by_type: dict[str, int] = field(default_factory=dict)  # type: ignore[assignment]
        self.counts_by_type = {"ORIGINAL": 0, "REMIX": 0, "COVER": 0, "LIVE": 0, "UNCERTAIN": 0}
        self.needs_review_count: int = 0

        self.submitted_at: float = time.time()
        self.start_time: float | None = None
        self.finish_time: float | None = None
        self.results: list[SongTypeResult] = []
        self.evaluation: dict[str, Any] | None = None
        self.error_message: str | None = None
        self.stop_requested: bool = False
        self.lock = threading.Lock()

    def build_snapshot(self) -> SongTypeBatchJobSnapshot:
        with self.lock:
            now = time.time()
            if self.start_time is None:
                elapsed = 0.0
            elif self.finish_time is not None:
                elapsed = max(0.0, self.finish_time - self.start_time)
            else:
                elapsed = max(0.0, now - self.start_time)

            remaining = max(0, self.total_tracks - self.completed_tracks)
            if (
                self.completed_tracks > 0
                and elapsed > 0
                and self.status == SongTypeJobStatus.RUNNING
            ):
                eta = (elapsed / self.completed_tracks) * remaining
            else:
                eta = 0.0

            return SongTypeBatchJobSnapshot(
                job_id=self.job_id,
                status=self.status,
                phase=self.phase,
                total_tracks=self.total_tracks,
                completed_tracks=self.completed_tracks,
                current_query=self.current_query,
                counts_by_type=dict(self.counts_by_type),
                needs_review_count=self.needs_review_count,
                elapsed_sec=round(elapsed, 2),
                eta_sec=round(eta, 2),
                results=list(self.results),
                evaluation=self.evaluation,
                original_df=self.original_df,
                error_message=self.error_message,
                stop_requested=self.stop_requested,
            )


class SongTypeBatchJobManager:
    """Quản lý các tác vụ phân loại Song Type chạy nền độc lập theo job_id."""

    def __init__(
        self,
        song_type_service: SongTypeService,
        job_ttl_seconds: float = DEFAULT_JOB_TTL_SECONDS,
    ):
        self.song_type_service = song_type_service
        self.job_ttl_seconds = float(job_ttl_seconds)
        self._jobs: dict[str, SongTypeBatchJob] = {}
        self._registry_lock = threading.Lock()

    def update_service(self, song_type_service: SongTypeService) -> None:
        self.song_type_service = song_type_service

    def cleanup_expired_jobs(self, now: float | None = None) -> int:
        current = now if now is not None else time.time()
        removed = 0
        with self._registry_lock:
            expired_ids: list[str] = []
            for jid, job in self._jobs.items():
                with job.lock:
                    is_terminal = job.status in (
                        SongTypeJobStatus.COMPLETED,
                        SongTypeJobStatus.STOPPED,
                        SongTypeJobStatus.FAILED,
                    )
                    ref_time = job.finish_time or job.submitted_at
                    if is_terminal and (current - ref_time) >= self.job_ttl_seconds:
                        expired_ids.append(jid)
            for jid in expired_ids:
                del self._jobs[jid]
                removed += 1
        return removed

    def submit_job(
        self,
        items: list[SongTypeRequestItem],
        original_df: Any = None,
        use_public_lookup: bool = True,
        use_gemini: bool = True,
        max_workers: int = SONG_TYPE_BATCH_WORKERS,
    ) -> str:
        self.cleanup_expired_jobs()
        job_id = uuid.uuid4().hex[:12]
        job = SongTypeBatchJob(
            job_id=job_id,
            items=items,
            original_df=original_df,
            use_public_lookup=use_public_lookup,
            use_gemini=use_gemini,
            max_workers=max_workers,
        )
        with self._registry_lock:
            self._jobs[job_id] = job

        worker = threading.Thread(
            target=self._run_job,
            args=(job,),
            name=f"song-type-batch-{job_id}",
            daemon=True,
        )
        worker.start()
        return job_id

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

    def get_snapshot(self, job_id: str | None) -> SongTypeBatchJobSnapshot | None:
        if not job_id:
            return None
        with self._registry_lock:
            job = self._jobs.get(job_id)
        if not job:
            return None
        return job.build_snapshot()

    def stop_job(self, job_id: str | None) -> bool:
        if not job_id:
            return False
        with self._registry_lock:
            job = self._jobs.get(job_id)
        if not job:
            return False
        with job.lock:
            if job.status in (SongTypeJobStatus.QUEUED, SongTypeJobStatus.RUNNING):
                job.stop_requested = True
                return True
        return False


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
