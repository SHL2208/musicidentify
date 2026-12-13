import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api import app as api_app_module
from backend.api.routers import batch as batch_router_module
from backend.api.routers import tracks as tracks_router_module
from backend.api.schemas.dtos import StandardResponse
from backend.core.models.entities import DetectionResult, VerdictType
from backend.core.models.song_type import DecisionSource, SongType, SongTypeResult
from backend.services.batch_job_manager import BatchJob, BatchJobManager, JobStatus


class TestApiAsyncBatchAndParity(unittest.TestCase):
    """Bộ kiểm thử TDD cho Phase 2: REST Async Batch Jobs & REST API Parity."""

    def setUp(self):
        self.client = TestClient(api_app_module.app)

    def tearDown(self):
        api_app_module.app.dependency_overrides.clear()

    # ------------------------------------------------------------------
    # 1. BatchJobManager helpers: get_job_snapshot & stop_job
    # ------------------------------------------------------------------
    def test_batch_job_manager_lookup_and_stop_by_id(self):
        mock_batch_svc = MagicMock()
        mock_resolver = MagicMock()
        with patch.object(BatchJobManager, "_restore_from_disk"):
            mgr = BatchJobManager(batch_service=mock_batch_svc, resolver=mock_resolver)

        running_job = BatchJob(job_id="job_run1", job_name="Running Batch", queries=["Song A"])
        running_job.status = JobStatus.RUNNING
        queued_job = BatchJob(job_id="job_q2", job_name="Queued Batch", queries=["Song B"])
        queued_job.status = JobStatus.QUEUED

        mgr._active_job = running_job
        mgr._queue.append(queued_job)

        snap_run = mgr.get_job_snapshot("job_run1")
        self.assertIsNotNone(snap_run)
        assert snap_run is not None
        self.assertEqual(snap_run.job_id, "job_run1")
        self.assertEqual(snap_run.status, JobStatus.RUNNING)

        snap_q = mgr.get_job_snapshot("job_q2")
        self.assertIsNotNone(snap_q)
        assert snap_q is not None
        self.assertEqual(snap_q.job_id, "job_q2")

        self.assertIsNone(mgr.get_job_snapshot("non_existent"))

        # Dừng job đang chờ -> hủy khỏi queue
        self.assertTrue(mgr.stop_job("job_q2"))
        self.assertEqual(len(mgr._queue), 0)

        # Dừng job đang chạy -> bật cờ stop_requested
        self.assertTrue(mgr.stop_job("job_run1"))
        self.assertTrue(running_job.stop_requested)

        # Dừng job không tồn tại -> False
        self.assertFalse(mgr.stop_job("non_existent"))

    # ------------------------------------------------------------------
    # 2. Async Batch REST Endpoints (202 Accepted, Status, Stop)
    # ------------------------------------------------------------------
    def test_async_batch_queries_enqueue_status_and_stop(self):
        mock_mgr = MagicMock()
        fake_job = BatchJob(
            job_id="async123", job_name="Test Async", queries=["Son Tung - Lac Troi"]
        )
        fake_job.status = JobStatus.QUEUED
        fake_job.total_tracks = 1
        mock_mgr.enqueue_job.return_value = (True, "Đã xếp hàng đợi", fake_job)
        mock_mgr.get_job_snapshot.side_effect = lambda jid: (
            fake_job.get_snapshot() if jid == "async123" else None
        )
        mock_mgr.stop_job.side_effect = lambda jid: jid == "async123"

        api_app_module.app.dependency_overrides[batch_router_module.get_batch_job_manager] = (
            lambda: mock_mgr
        )

        with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
            # 1. Enqueue hợp lệ -> 202 Accepted
            r_enq = self.client.post(
                "/api/v1/batch/jobs/queries",
                json={"queries": ["Son Tung - Lac Troi"], "scan_mode": "smart"},
            )
            self.assertEqual(r_enq.status_code, 202)
            body = r_enq.json()
            self.assertTrue(body["success"])
            self.assertEqual(body["data"]["job_id"], "async123")
            self.assertEqual(body["data"]["status"], "QUEUED")

            # 2. Chặn SSRF trên endpoint async
            r_ssrf = self.client.post(
                "/api/v1/batch/jobs/queries",
                json={"queries": ["http://127.0.0.1:8000/health"]},
            )
            self.assertEqual(r_ssrf.status_code, 400)

            # 3. Poll status -> 200 / 404
            r_status = self.client.get("/api/v1/batch/jobs/async123")
            self.assertEqual(r_status.status_code, 200)
            self.assertEqual(r_status.json()["data"]["job_id"], "async123")

            r_missing = self.client.get("/api/v1/batch/jobs/unknown")
            self.assertEqual(r_missing.status_code, 404)

            # 4. Stop job -> 200 / 404
            r_stop = self.client.post("/api/v1/batch/jobs/async123/stop")
            self.assertEqual(r_stop.status_code, 200)
            self.assertTrue(r_stop.json()["success"])

            r_stop_missing = self.client.post("/api/v1/batch/jobs/unknown/stop")
            self.assertEqual(r_stop_missing.status_code, 404)

    def test_async_batch_upload_enqueues_and_enforces_limits(self):
        mock_mgr = MagicMock()
        mock_storage = MagicMock()
        fake_job = BatchJob(job_id="up999", job_name="songs.txt")
        fake_job.status = JobStatus.QUEUED
        mock_mgr.enqueue_job.return_value = (True, "Đã xếp hàng đợi", fake_job)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            mock_storage.get_temp_dir.return_value = tmp_path
            mock_storage.cleanup_file.side_effect = lambda p: Path(p).unlink(missing_ok=True)

            api_app_module.app.dependency_overrides[batch_router_module.get_batch_job_manager] = (
                lambda: mock_mgr
            )
            api_app_module.app.dependency_overrides[batch_router_module.get_storage_repo] = lambda: (
                mock_storage
            )

            with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
                # 1. File .exe bị chặn 400
                r_bad = self.client.post(
                    "/api/v1/batch/jobs/upload",
                    files={"file": ("bad.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
                )
                self.assertEqual(r_bad.status_code, 400)

                # 2. File quá dung lượng bị chặn 413 và không để rác
                with patch.object(batch_router_module, "MAX_BATCH_UPLOAD_BYTES", 64):
                    r_big = self.client.post(
                        "/api/v1/batch/jobs/upload",
                        files={"file": ("big.txt", io.BytesIO(b"A" * 128), "text/plain")},
                    )
                    self.assertEqual(r_big.status_code, 413)
                self.assertEqual(list(tmp_path.iterdir()), [])

                # 3. File .txt hợp lệ -> 202 Accepted và giữ file tạm cho worker
                r_ok = self.client.post(
                    "/api/v1/batch/jobs/upload",
                    files={"file": ("songs.txt", io.BytesIO(b"Lac Troi\n"), "text/plain")},
                )
                self.assertEqual(r_ok.status_code, 202)
                self.assertEqual(r_ok.json()["data"]["job_id"], "up999")
                self.assertEqual(len(list(tmp_path.iterdir())), 1)

    # ------------------------------------------------------------------
    # 3. REST API Parity: /tracks/correct & /song-type/classify
    # ------------------------------------------------------------------
    def test_tracks_correct_endpoint(self):
        mock_ctrl = MagicMock()
        mock_ctrl.correct_track_verdict.return_value = StandardResponse[DetectionResult](
            success=True,
            message="Đã đính chính thành công",
            data=DetectionResult(
                track_id="trk_1",
                track_title="Test Song",
                raw_query="Test Song",
                is_ai=False,
                verdict_type=VerdictType.CONFIRMED_HUMAN,
                verdict_label="CONFIRMED HUMAN",
                confidence_score=1.0,
                suspected_engine="None",
                reasons=["Human verified"],
                detailed_explanation="Verified by expert",
                is_human_corrected=True,
            ),
        )
        api_app_module.app.dependency_overrides[tracks_router_module.get_track_controller] = (
            lambda: mock_ctrl
        )

        with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
            r = self.client.post(
                "/api/v1/tracks/correct",
                json={
                    "track_id": "trk_1",
                    "is_ai": False,
                    "verdict_type": "CONFIRMED_HUMAN",
                    "verdict_label": "CONFIRMED HUMAN",
                    "note": "Verified",
                },
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body["success"])
            self.assertEqual(body["data"]["track_id"], "trk_1")
            mock_ctrl.correct_track_verdict.assert_called_once()

    def test_song_type_classify_endpoint_and_api_key_protection(self):
        mock_st_ctrl = MagicMock()
        mock_st_ctrl.classify_single.return_value = StandardResponse[SongTypeResult](
            success=True,
            message="OK",
            data=SongTypeResult(
                input_title="Lac Troi (Cover)",
                input_artist="Someone",
                song_type=SongType.COVER,
                label_vi="COVER (Bản hát lại)",
                confidence=0.95,
                source=DecisionSource.RULE_KEYWORD,
                reasons=["Title contains Cover"],
            ),
        )
        api_app_module.app.dependency_overrides[api_app_module.get_song_type_controller] = lambda: (
            mock_st_ctrl
        )

        # Kiểm tra auth khi API_ACCESS_KEY được bật
        with patch.dict(os.environ, {"API_ACCESS_KEY": "secret-123"}, clear=False):
            r_unauth = self.client.post(
                "/api/v1/song-type/classify",
                json={"title": "Lac Troi (Cover)", "artist": "Someone"},
            )
            self.assertEqual(r_unauth.status_code, 401)

            r_ok = self.client.post(
                "/api/v1/song-type/classify",
                json={"title": "Lac Troi (Cover)", "artist": "Someone"},
                headers={"X-API-Key": "secret-123"},
            )
            self.assertEqual(r_ok.status_code, 200)
            body = r_ok.json()
            self.assertTrue(body["success"])
            self.assertEqual(body["data"]["song_type"], "COVER")
            mock_st_ctrl.classify_single.assert_called_once()


if __name__ == "__main__":
    unittest.main()
