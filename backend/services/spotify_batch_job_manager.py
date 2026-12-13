import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from backend.core.config import SPOTIFY_BATCH_WORKERS
from backend.core.interfaces.services.spotify_service_interface import ISpotifyService
from backend.services.base_batch_job_manager import (
    DEFAULT_JOB_TTL_SECONDS,
    BaseBackgroundJob,
    BaseBackgroundJobManager,
)

logger = logging.getLogger(__name__)


class SpotifyJobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class SpotifyBatchJobSnapshot:
    """Bản chụp trạng thái an toàn (Thread-safe Snapshot) của một phiên tra cứu Spotify hàng loạt."""

    job_id: str
    status: SpotifyJobStatus
    total_tracks: int
    completed_tracks: int
    current_query: str
    found_count: int
    not_found_count: int
    elapsed_sec: float
    eta_sec: float
    results: list[dict[str, Any]]
    original_df: Any
    error_message: str | None
    stop_requested: bool


class SpotifyBatchJob(BaseBackgroundJob):
    """Thực thể đại diện cho một tác vụ tra cứu Spotify hàng loạt độc lập theo từng job_id."""

    def __init__(
        self,
        job_id: str,
        queries: list[dict[str, Any] | str],
        original_df: Any = None,
        max_workers: int = SPOTIFY_BATCH_WORKERS,
    ):
        self.queries = list(queries)
        super().__init__(job_id=job_id, total_tracks=len(self.queries))
        self.original_df = original_df
        self.max_workers = max(1, min(int(max_workers), 8))
        self.status: SpotifyJobStatus = SpotifyJobStatus.QUEUED
        self.found_count: int = 0
        self.not_found_count: int = 0
        self.results: list[dict[str, Any]] = []

    def build_snapshot(self) -> SpotifyBatchJobSnapshot:
        with self.lock:
            elapsed, eta = self._compute_timing(is_running=self.status == SpotifyJobStatus.RUNNING)
            return SpotifyBatchJobSnapshot(
                job_id=self.job_id,
                status=self.status,
                total_tracks=self.total_tracks,
                completed_tracks=self.completed_tracks,
                current_query=self.current_query,
                found_count=self.found_count,
                not_found_count=self.not_found_count,
                elapsed_sec=elapsed,
                eta_sec=eta,
                results=list(self.results),
                original_df=self.original_df,
                error_message=self.error_message,
                stop_requested=self.stop_requested,
            )


class SpotifyBatchJobManager(BaseBackgroundJobManager[SpotifyBatchJob, SpotifyBatchJobSnapshot]):
    """
    Quản lý các tác vụ tra cứu Spotify hàng loạt chạy ngầm độc lập theo từng job_id.
    - Không block WebSocket của Streamlit (tránh timeout 100s / lỗi 502 qua Cloudflare Tunnel).
    - Cách ly hoàn toàn giữa nhiều người dùng/máy truy cập song song.
    - Hỗ trợ dừng giữa chừng (stop_job) và bảo toàn kết quả đã tra cứu.
    - Tự động dọn dẹp job đã hoàn tất quá hạn (TTL) để tránh tràn RAM.
    """

    _TERMINAL_STATUSES = (
        SpotifyJobStatus.COMPLETED,
        SpotifyJobStatus.STOPPED,
        SpotifyJobStatus.FAILED,
    )
    _STOPPABLE_STATUSES = (SpotifyJobStatus.QUEUED, SpotifyJobStatus.RUNNING)

    def __init__(
        self,
        spotify_service: ISpotifyService,
        job_ttl_seconds: float = DEFAULT_JOB_TTL_SECONDS,
    ):
        super().__init__(job_ttl_seconds=job_ttl_seconds)
        self.spotify_service = spotify_service

    def update_service(self, spotify_service: ISpotifyService) -> None:
        self.spotify_service = spotify_service

    def submit_job(
        self,
        queries: list[dict[str, Any] | str],
        original_df: Any = None,
        max_workers: int = SPOTIFY_BATCH_WORKERS,
    ) -> str:
        """Tạo job mới, khởi chạy luồng ngầm và trả về job_id ngay lập tức."""
        job = SpotifyBatchJob(
            job_id=self._new_job_id(),
            queries=queries,
            original_df=original_df,
            max_workers=max_workers,
        )
        return self._register_and_start_job(
            job, target=self._run_job, thread_prefix="spotify-batch"
        )

    def _run_job(self, job: SpotifyBatchJob) -> None:
        with job.lock:
            if job.stop_requested:
                job.status = SpotifyJobStatus.STOPPED
                job.finish_time = time.time()
                return
            job.status = SpotifyJobStatus.RUNNING
            job.start_time = time.time()

        def _on_progress(completed: int, total: int, item: dict[str, Any]) -> None:
            with job.lock:
                job.completed_tracks = completed
                job.total_tracks = total
                job.current_query = str(item.get("input_query") or "")
                if item.get("is_found"):
                    job.found_count += 1
                else:
                    job.not_found_count += 1

        def _stop_check() -> bool:
            with job.lock:
                return job.stop_requested

        try:
            batch_res = self.spotify_service.batch_search_tracks(
                queries=job.queries,
                max_workers=job.max_workers,
                on_progress=_on_progress,
                stop_check=_stop_check,
            )
            with job.lock:
                job.results = list(batch_res or [])
                job.completed_tracks = len(job.results)
                job.found_count = sum(1 for r in job.results if r.get("is_found"))
                job.not_found_count = len(job.results) - job.found_count
                job.finish_time = time.time()
                if job.stop_requested:
                    job.status = SpotifyJobStatus.STOPPED
                else:
                    job.status = SpotifyJobStatus.COMPLETED
        except Exception as exc:
            logger.exception("Lỗi trong luồng ngầm SpotifyBatchJob %s: %s", job.job_id, exc)
            with job.lock:
                job.error_message = str(exc)
                job.finish_time = time.time()
                job.status = SpotifyJobStatus.FAILED


_spotify_batch_manager_instance: SpotifyBatchJobManager | None = None
_spotify_batch_manager_lock = threading.Lock()


def get_spotify_batch_job_manager(
    spotify_service: ISpotifyService,
) -> SpotifyBatchJobManager:
    """Singleton getter đảm bảo các phiên tra cứu Spotify không bị mất khi Streamlit rerun."""
    global _spotify_batch_manager_instance
    with _spotify_batch_manager_lock:
        if _spotify_batch_manager_instance is None:
            _spotify_batch_manager_instance = SpotifyBatchJobManager(
                spotify_service=spotify_service
            )
        else:
            _spotify_batch_manager_instance.update_service(spotify_service)
        return _spotify_batch_manager_instance
