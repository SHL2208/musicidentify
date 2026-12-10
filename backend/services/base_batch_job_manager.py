"""Lớp nền dùng chung cho các trình quản lý tác vụ chạy ngầm theo job_id (Thread-safe + TTL).

Được dùng chung bởi SpotifyBatchJobManager và SongTypeBatchJobManager nhằm tránh
trùng lặp logic lock, TTL cleanup, stop signal, tính elapsed/ETA và khởi tạo daemon thread.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, Generic, TypeVar

DEFAULT_JOB_TTL_SECONDS = 3600.0  # Tự dọn job đã kết thúc sau 1 giờ


def compute_elapsed_and_eta(
    start_time: float | None,
    finish_time: float | None,
    total_tracks: int,
    completed_tracks: int,
    is_running: bool,
    now: float | None = None,
) -> tuple[float, float]:
    """Tính thời gian đã chạy (elapsed_sec) và thời gian ước tính còn lại (eta_sec)."""
    current = now if now is not None else time.time()
    if start_time is None:
        elapsed = 0.0
    elif finish_time is not None:
        elapsed = max(0.0, finish_time - start_time)
    else:
        elapsed = max(0.0, current - start_time)

    remaining = max(0, total_tracks - completed_tracks)
    if completed_tracks > 0 and elapsed > 0 and is_running:
        eta = (elapsed / completed_tracks) * remaining
    else:
        eta = 0.0

    return round(elapsed, 2), round(eta, 2)


class BaseBackgroundJob:
    """Thực thể nền cho một tác vụ chạy ngầm độc lập theo job_id."""

    def __init__(self, job_id: str, total_tracks: int = 0):
        self.job_id = job_id
        self.status: Any = None
        self.total_tracks: int = total_tracks
        self.completed_tracks: int = 0
        self.current_query: str = ""
        self.submitted_at: float = time.time()
        self.start_time: float | None = None
        self.finish_time: float | None = None
        self.error_message: str | None = None
        self.stop_requested: bool = False
        self.lock = threading.Lock()

    def _compute_timing(self, is_running: bool) -> tuple[float, float]:
        """Tính (elapsed_sec, eta_sec) khi đang giữ self.lock."""
        return compute_elapsed_and_eta(
            start_time=self.start_time,
            finish_time=self.finish_time,
            total_tracks=self.total_tracks,
            completed_tracks=self.completed_tracks,
            is_running=is_running,
        )

    def build_snapshot(self) -> Any:
        raise NotImplementedError


TJob = TypeVar("TJob", bound=BaseBackgroundJob)
TSnapshot = TypeVar("TSnapshot")


class BaseBackgroundJobManager(Generic[TJob, TSnapshot]):
    """Trình quản lý registry job chạy ngầm theo job_id kèm dọn dẹp TTL tự động."""

    _TERMINAL_STATUSES: tuple[Any, ...] = ()
    _STOPPABLE_STATUSES: tuple[Any, ...] = ()

    def __init__(self, job_ttl_seconds: float = DEFAULT_JOB_TTL_SECONDS):
        self.job_ttl_seconds = float(job_ttl_seconds)
        self._jobs: dict[str, TJob] = {}
        self._registry_lock = threading.Lock()

    @staticmethod
    def _new_job_id() -> str:
        return uuid.uuid4().hex[:12]

    def cleanup_expired_jobs(self, now: float | None = None) -> int:
        """Xóa các job đã kết thúc quá thời gian TTL khỏi bộ nhớ."""
        current = now if now is not None else time.time()
        removed = 0
        with self._registry_lock:
            expired_ids: list[str] = []
            for jid, job in self._jobs.items():
                with job.lock:
                    is_terminal = job.status in self._TERMINAL_STATUSES
                    ref_time = job.finish_time or job.submitted_at
                    if is_terminal and (current - ref_time) >= self.job_ttl_seconds:
                        expired_ids.append(jid)
            for jid in expired_ids:
                del self._jobs[jid]
                removed += 1
        return removed

    def _register_and_start_job(
        self,
        job: TJob,
        target: Callable[[TJob], None],
        thread_prefix: str,
    ) -> str:
        """Đăng ký job vào registry và khởi chạy daemon worker thread."""
        self.cleanup_expired_jobs()
        with self._registry_lock:
            self._jobs[job.job_id] = job

        worker = threading.Thread(
            target=target,
            args=(job,),
            name=f"{thread_prefix}-{job.job_id}",
            daemon=True,
        )
        worker.start()
        return job.job_id

    def get_snapshot(self, job_id: str | None) -> TSnapshot | None:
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
            if job.status in self._STOPPABLE_STATUSES:
                job.stop_requested = True
                return True
        return False
