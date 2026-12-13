import logging
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any

from backend.core.config import SPOTIFY_BATCH_WORKERS
from backend.core.interfaces.services.spotify_service_interface import ISpotifyService

logger = logging.getLogger(__name__)

DEFAULT_JOB_TTL_SECONDS = 3600.0  # Tự dọn job đã kết thúc sau 1 giờ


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


class SpotifyBatchJob:
    """Thực thể đại diện cho một tác vụ tra cứu Spotify hàng loạt độc lập theo từng job_id."""

    def __init__(
        self,
        job_id: str,
        queries: list[dict[str, Any] | str],
        original_df: Any = None,
        max_workers: int = SPOTIFY_BATCH_WORKERS,
    ):
        self.job_id = job_id
        self.queries = list(queries)
        self.original_df = original_df
        self.max_workers = max(1, min(int(max_workers), 8))
        self.status: SpotifyJobStatus = SpotifyJobStatus.QUEUED
        self.total_tracks: int = len(self.queries)
        self.completed_tracks: int = 0
        self.current_query: str = ""
        self.found_count: int = 0
        self.not_found_count: int = 0
        self.submitted_at: float = time.time()
        self.start_time: float | None = None
        self.finish_time: float | None = None
        self.results: list[dict[str, Any]] = []
        self.error_message: str | None = None
        self.stop_requested: bool = False
        self.lock = threading.Lock()

    def build_snapshot(self) -> SpotifyBatchJobSnapshot:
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
                and self.status == SpotifyJobStatus.RUNNING
            ):
                eta = (elapsed / self.completed_tracks) * remaining
            else:
                eta = 0.0

            return SpotifyBatchJobSnapshot(
                job_id=self.job_id,
                status=self.status,
                total_tracks=self.total_tracks,
                completed_tracks=self.completed_tracks,
                current_query=self.current_query,
                found_count=self.found_count,
                not_found_count=self.not_found_count,
                elapsed_sec=round(elapsed, 2),
                eta_sec=round(eta, 2),
                results=list(self.results),
                original_df=self.original_df,
                error_message=self.error_message,
                stop_requested=self.stop_requested,
            )


class SpotifyBatchJobManager:
    """
    Quản lý các tác vụ tra cứu Spotify hàng loạt chạy ngầm độc lập theo từng job_id.
    - Không block WebSocket của Streamlit (tránh timeout 100s / lỗi 502 qua Cloudflare Tunnel).
    - Cách ly hoàn toàn giữa nhiều người dùng/máy truy cập song song.
    - Hỗ trợ dừng giữa chừng (stop_job) và bảo toàn kết quả đã tra cứu.
    - Tự động dọn dẹp job đã hoàn tất quá hạn (TTL) để tránh tràn RAM.
    """

    def __init__(
        self,
        spotify_service: ISpotifyService,
        job_ttl_seconds: float = DEFAULT_JOB_TTL_SECONDS,
    ):
        self.spotify_service = spotify_service
        self.job_ttl_seconds = float(job_ttl_seconds)
        self._jobs: dict[str, SpotifyBatchJob] = {}
        self._registry_lock = threading.Lock()

    def update_service(self, spotify_service: ISpotifyService) -> None:
        self.spotify_service = spotify_service

    def cleanup_expired_jobs(self, now: float | None = None) -> int:
        """Xóa các job đã kết thúc quá thời gian TTL khỏi bộ nhớ."""
        current = now if now is not None else time.time()
        removed = 0
        with self._registry_lock:
            expired_ids: list[str] = []
            for jid, job in self._jobs.items():
                with job.lock:
                    is_terminal = job.status in (
                        SpotifyJobStatus.COMPLETED,
                        SpotifyJobStatus.STOPPED,
                        SpotifyJobStatus.FAILED,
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
        queries: list[dict[str, Any] | str],
        original_df: Any = None,
        max_workers: int = SPOTIFY_BATCH_WORKERS,
    ) -> str:
        """Tạo job mới, khởi chạy luồng ngầm và trả về job_id ngay lập tức."""
        self.cleanup_expired_jobs()

        job_id = uuid.uuid4().hex[:12]
        job = SpotifyBatchJob(
            job_id=job_id,
            queries=queries,
            original_df=original_df,
            max_workers=max_workers,
        )
        with self._registry_lock:
            self._jobs[job_id] = job

        worker_thread = threading.Thread(
            target=self._run_job,
            args=(job,),
            name=f"spotify-batch-{job_id}",
            daemon=True,
        )
        worker_thread.start()
        return job_id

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

    def get_snapshot(self, job_id: str | None) -> SpotifyBatchJobSnapshot | None:
        """Lấy bản chụp trạng thái mới nhất của job_id."""
        if not job_id:
            return None
        with self._registry_lock:
            job = self._jobs.get(job_id)
        if not job:
            return None
        return job.build_snapshot()

    def stop_job(self, job_id: str | None) -> bool:
        """Yêu cầu dừng an toàn một job đang chạy hoặc đang chờ."""
        if not job_id:
            return False
        with self._registry_lock:
            job = self._jobs.get(job_id)
        if not job:
            return False
        with job.lock:
            if job.status in (SpotifyJobStatus.QUEUED, SpotifyJobStatus.RUNNING):
                job.stop_requested = True
                return True
        return False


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
