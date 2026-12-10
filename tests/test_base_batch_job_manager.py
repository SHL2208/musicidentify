import time
import unittest
from enum import Enum

from backend.services.base_batch_job_manager import (
    BaseBackgroundJob,
    BaseBackgroundJobManager,
    compute_elapsed_and_eta,
)
from backend.services.song_type_batch_job_manager import (
    SongTypeBatchJob,
    SongTypeBatchJobManager,
)
from backend.services.spotify_batch_job_manager import (
    SpotifyBatchJob,
    SpotifyBatchJobManager,
)


class _DummyStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class _DummyJob(BaseBackgroundJob):
    def __init__(self, job_id: str, total_tracks: int):
        super().__init__(job_id=job_id, total_tracks=total_tracks)
        self.status: _DummyStatus = _DummyStatus.QUEUED

    def build_snapshot(self) -> dict:
        with self.lock:
            elapsed, eta = self._compute_timing(is_running=self.status == _DummyStatus.RUNNING)
            return {
                "job_id": self.job_id,
                "status": self.status,
                "elapsed_sec": elapsed,
                "eta_sec": eta,
                "stop_requested": self.stop_requested,
            }


class _DummyManager(BaseBackgroundJobManager[_DummyJob, dict]):
    _TERMINAL_STATUSES = (_DummyStatus.COMPLETED, _DummyStatus.STOPPED, _DummyStatus.FAILED)
    _STOPPABLE_STATUSES = (_DummyStatus.QUEUED, _DummyStatus.RUNNING)

    def submit_dummy(self, total_tracks: int, worker_fn) -> str:
        job_id = self._new_job_id()
        job = _DummyJob(job_id=job_id, total_tracks=total_tracks)
        self._register_and_start_job(job, target=worker_fn, thread_prefix="dummy-batch")
        return job_id


class TestBaseBatchJobManager(unittest.TestCase):
    """Bộ kiểm thử TDD cho BaseBackgroundJobManager và kế thừa của Spotify/SongType managers."""

    def test_compute_elapsed_and_eta(self):
        # Chưa bắt đầu
        self.assertEqual(compute_elapsed_and_eta(None, None, 10, 0, False, now=100.0), (0.0, 0.0))
        # Đang chạy: 20s cho 4/10 bài -> còn 6 bài -> ETA = 30s
        self.assertEqual(
            compute_elapsed_and_eta(80.0, None, 10, 4, True, now=100.0), (20.0, 30.0)
        )
        # Đã hoàn thành: finish_time cố định, ETA = 0
        self.assertEqual(
            compute_elapsed_and_eta(80.0, 95.5, 10, 10, False, now=200.0), (15.5, 0.0)
        )

    def test_base_manager_lifecycle_stop_and_ttl_cleanup(self):
        mgr = _DummyManager(job_ttl_seconds=10.0)
        self.assertIsNone(mgr.get_snapshot(None))
        self.assertIsNone(mgr.get_snapshot("missing"))
        self.assertFalse(mgr.stop_job(None))
        self.assertFalse(mgr.stop_job("missing"))

        def _finish_fast(job: _DummyJob) -> None:
            with job.lock:
                job.status = _DummyStatus.RUNNING
                job.start_time = time.time() - 5.0
                job.completed_tracks = job.total_tracks
                job.finish_time = time.time()
                job.status = _DummyStatus.COMPLETED

        jid = mgr.submit_dummy(total_tracks=2, worker_fn=_finish_fast)
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap = mgr.get_snapshot(jid)
            if snap and snap["status"] == _DummyStatus.COMPLETED:
                break
            time.sleep(0.02)

        snap = mgr.get_snapshot(jid)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap["status"], _DummyStatus.COMPLETED)
        # Job đã hoàn thành -> không thể stop
        self.assertFalse(mgr.stop_job(jid))

        # TTL chưa hết -> chưa bị dọn
        self.assertEqual(mgr.cleanup_expired_jobs(now=time.time() + 1.0), 0)
        # TTL hết hạn -> bị dọn sạch
        self.assertEqual(mgr.cleanup_expired_jobs(now=time.time() + 20.0), 1)
        self.assertIsNone(mgr.get_snapshot(jid))

    def test_spotify_and_song_type_managers_inherit_base(self):
        self.assertTrue(issubclass(SpotifyBatchJob, BaseBackgroundJob))
        self.assertTrue(issubclass(SongTypeBatchJob, BaseBackgroundJob))
        self.assertTrue(issubclass(SpotifyBatchJobManager, BaseBackgroundJobManager))
        self.assertTrue(issubclass(SongTypeBatchJobManager, BaseBackgroundJobManager))


if __name__ == "__main__":
    unittest.main()
