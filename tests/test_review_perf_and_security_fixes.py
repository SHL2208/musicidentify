import inspect
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.api import app as api_app_module
from backend.api.routers import batch as batch_router_module
from backend.core import container as container_module
from backend.core.database import Base
from backend.core.models.db_models import (
    AcousticMetricsModel,
    DetectionResultModel,
    MediaAssetModel,
    TrackModel,
)
from backend.core.models.entities import (
    DetectionResult,
    InputType,
    TrackItem,
    VerdictType,
)
from backend.repositories.database_track_repository import DatabaseTrackRepository
from backend.repositories.file_report_repository import FileReportRepository
from backend.services import resolver_service as resolver_module
from backend.services.batch_job_manager import BatchJob, BatchJobManager
from backend.services.signal_analyzer_service import SignalAnalyzerService
from backend.services.spotify_service import SpotifyService


class TestReviewPerfAndSecurityFixes(unittest.TestCase):
    """Bộ kiểm thử hồi quy (TDD) cho các lỗi Performance, Security và Correctness từ đợt Review."""

    def test_get_container_reuses_singleton_for_same_model(self):
        """1. get_container() phải tái sử dụng singleton khi default_model không đổi."""
        with patch.object(container_module, "_container_instance", None):
            with patch.object(container_module, "AppContainer") as mock_cls:
                mock_cls.side_effect = [MagicMock(name="c1"), MagicMock(name="c2")]
                c1 = container_module.get_container(default_model="gemini-2.5-flash")
                c2 = container_module.get_container(default_model="gemini-2.5-flash")
                self.assertIs(c1, c2)
                self.assertEqual(mock_cls.call_count, 1)

                # Khi đổi model mới được phép tạo lại container
                c3 = container_module.get_container(default_model="gemini-2.5-pro")
                self.assertIsNot(c1, c3)
                self.assertEqual(mock_cls.call_count, 2)

    def test_list_results_avoids_n_plus_1_queries(self):
        """2. list_results() phải dùng eager loading (<= 3 câu SQL thay vì 1 + 3N)."""
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(bind=engine)
        SessionTesting = sessionmaker(bind=engine)

        with SessionTesting() as seed_session:
            for idx in range(10):
                t_id = f"trk_{idx}"
                res_id = f"res_{t_id}"
                seed_session.add(
                    TrackModel(
                        id=t_id,
                        raw_query=f"Song {idx}",
                        input_type="SONG_NAME",
                        track_title=f"Song {idx}",
                        status="COMPLETED",
                    )
                )
                seed_session.add(
                    DetectionResultModel(
                        id=res_id,
                        track_id=t_id,
                        is_ai=False,
                        verdict_type=VerdictType.CONFIRMED_HUMAN.value,
                        verdict_label="CONFIRMED HUMAN",
                        confidence_score=0.95,
                        reasons=["Natural"],
                    )
                )
                seed_session.add(
                    AcousticMetricsModel(
                        id=f"m_{res_id}",
                        result_id=res_id,
                        sample_rate=44100,
                        duration_sec=30.0,
                        spectral_rolloff_95_hz=18000.0,
                    )
                )
                seed_session.add(
                    MediaAssetModel(
                        id=f"asset_spec_{t_id}",
                        track_id=t_id,
                        asset_type="SPECTROGRAM_FORENSIC",
                        file_path=f"/tmp/{t_id}.png",
                        public_url=f"https://example.com/{t_id}.png",
                    )
                )
            seed_session.commit()

        query_count = 0

        @event.listens_for(engine, "before_cursor_execute")
        def _count_queries(conn, cursor, statement, parameters, context, executemany):
            nonlocal query_count
            if statement.strip().upper().startswith("SELECT"):
                query_count += 1

        @contextmanager
        def fake_db_session():
            sess = SessionTesting()
            try:
                yield sess
                sess.commit()
            finally:
                sess.close()

        repo = DatabaseTrackRepository()
        with patch(
            "backend.repositories.database_track_repository.get_db_session",
            side_effect=fake_db_session,
        ):
            results = repo.list_results()

        self.assertEqual(len(results), 10)
        self.assertLessEqual(
            query_count,
            3,
            f"Phát hiện N+1 query trong list_results(): đã thực thi {query_count} câu SELECT cho 10 bài!",
        )

    def test_save_result_uploads_storage_before_db_session(self):
        """3. save_result() phải upload file lên Supabase Storage TRƯỚC khi mở DB transaction."""
        events: list[str] = []

        @contextmanager
        def tracking_db_session():
            events.append("db_session_enter")
            mock_session = MagicMock()
            mock_session.get.return_value = None
            try:
                yield mock_session
            finally:
                events.append("db_session_exit")

        repo = DatabaseTrackRepository()
        with tempfile.TemporaryDirectory() as tmpdir:
            spec_file = Path(tmpdir) / "spec.png"
            spec_file.write_bytes(b"fake-png-bytes")

            def fake_upload(file_path, bucket="spectrograms"):
                events.append(f"upload:{bucket}")
                return "https://cdn.example.com/spec.png"

            repo._storage_service = MagicMock()
            repo._storage_service.upload_file.side_effect = fake_upload

            res = DetectionResult(
                track_id="trk_upload_order",
                track_title="Order Test",
                input_type=InputType.SONG_NAME,
                raw_query="Order Test",
                is_ai=False,
                verdict_type=VerdictType.CONFIRMED_HUMAN,
                verdict_label="CONFIRMED HUMAN",
                confidence_score=0.95,
                suspected_engine="None",
                reasons=["ok"],
                detailed_explanation="ok",
                spectrogram_image_path=str(spec_file),
            )

            with (
                patch(
                    "backend.repositories.database_track_repository.get_db_session",
                    side_effect=tracking_db_session,
                ),
                patch(
                    "backend.repositories.database_track_repository.CLEANUP_LOCAL_MEDIA_AFTER_UPLOAD",
                    False,
                ),
            ):
                repo.save_result(res)

        self.assertIn("upload:spectrograms", events)
        self.assertIn("db_session_enter", events)
        self.assertLess(
            events.index("upload:spectrograms"),
            events.index("db_session_enter"),
            f"upload_file đang chạy BÊN TRONG DB session! Thứ tự thực tế: {events}",
        )

    def test_in_memory_cache_evicts_oldest_when_full(self):
        """4. In-memory cache của DatabaseTrackRepository phải có giới hạn kích thước (chống memory leak)."""
        repo = DatabaseTrackRepository()
        max_size = getattr(repo, "_MAX_CACHE_SIZE", None)
        self.assertIsNotNone(max_size, "DatabaseTrackRepository chưa định nghĩa _MAX_CACHE_SIZE")

        with (
            patch(
                "backend.repositories.database_track_repository.get_db_session",
                side_effect=RuntimeError("skip db"),
            ),
            patch("backend.repositories.database_track_repository.logger"),
        ):
            for i in range(max_size + 25):
                repo.save_track(
                    TrackItem(
                        id=f"trk_{i}",
                        raw_query=f"q_{i}",
                        input_type=InputType.SONG_NAME,
                        track_title=f"t_{i}",
                    )
                )

        self.assertLessEqual(len(repo._in_memory_cache_tracks), max_size)
        self.assertNotIn("trk_0", repo._in_memory_cache_tracks)

    def test_get_report_file_blocks_path_traversal(self):
        """5. FileReportRepository.get_report_file() phải chặn tuyệt đối Path Traversal (../)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "outputs"
            out_dir.mkdir()
            secret_file = root / ".env"
            secret_file.write_text("SECRET_KEY=123", encoding="utf-8")

            repo = FileReportRepository(output_dir=out_dir)
            self.assertIsNone(repo.get_report_file("../.env"))
            self.assertIsNone(repo.get_report_file("..\\.env"))
            self.assertIsNone(repo.get_report_file(str(secret_file)))

    def test_cors_config_is_spec_compliant(self):
        """6. CORSMiddleware không được kết hợp allow_origins=['*'] với allow_credentials=True."""
        cors_mw = [m for m in api_app_module.app.user_middleware if m.cls is CORSMiddleware]
        self.assertEqual(len(cors_mw), 1)
        kwargs = cors_mw[0].kwargs
        origins = kwargs.get("allow_origins", [])
        credentials = kwargs.get("allow_credentials", False)
        self.assertFalse(
            "*" in origins and credentials,
            "CORSMiddleware đang kết hợp allow_origins=['*'] với allow_credentials=True!",
        )

    def test_batch_upload_is_sync_and_cleans_up_on_error(self):
        """7. /batch/upload phải là sync def (không block event loop) và dọn file tạm trong finally."""
        fn = batch_router_module.upload_and_process_batch_file
        self.assertFalse(
            inspect.iscoroutinefunction(fn),
            "upload_and_process_batch_file là async def nhưng gọi blocking process_file()!",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_storage = MagicMock()
            mock_storage.get_temp_dir.return_value = Path(tmpdir)
            mock_controller = MagicMock()
            mock_controller.process_file.side_effect = RuntimeError("boom")

            fake_upload = MagicMock()
            fake_upload.filename = "list.txt"
            fake_upload.file = MagicMock()
            fake_upload.file.read.side_effect = [b"song 1\n", b""]

            with self.assertRaises(RuntimeError):
                fn(
                    file=fake_upload,
                    model_override=None,
                    enable_spotify=True,
                    controller=mock_controller,
                    storage=mock_storage,
                )

            mock_storage.cleanup_file.assert_called_once()

    def test_resolver_has_logger_defined(self):
        """8. resolver_service.py phải định nghĩa logger để tránh NameError trong khối except."""
        self.assertTrue(
            hasattr(resolver_module, "logger"),
            "resolver_service.py thiếu biến logger (gây NameError ở dòng 924 & 1025)!",
        )

    def test_signal_analyzer_computes_stft_only_once(self):
        """9. SignalAnalyzerService.analyze_audio() chỉ được gọi librosa.stft() 1 lần (tái sử dụng cho phase coherence)."""
        sr = 44100
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        audio = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "sample.wav"
            import soundfile as sf

            sf.write(str(wav_path), audio, sr)

            mock_fakeprint = MagicMock()
            mock_fakeprint.analyze_waveform.return_value = {
                "fakeprint_score": 0.1,
                "fakeprint_detected": False,
                "freqs": np.array([]),
                "residual_spectrum": np.array([]),
            }
            mock_storage = MagicMock()
            mock_storage.get_temp_dir.return_value = Path(tmpdir)
            analyzer = SignalAnalyzerService(
                fakeprint_detector=mock_fakeprint, storage_repo=mock_storage
            )

            import librosa

            orig_stft = librosa.stft
            with patch(
                "backend.services.signal_analyzer_service.librosa.stft",
                wraps=orig_stft,
            ) as spy_stft:
                analyzer.analyze_audio(wav_path, async_plot=False)
                self.assertEqual(
                    spy_stft.call_count,
                    1,
                    f"librosa.stft bị gọi {spy_stft.call_count} lần thay vì 1 lần!",
                )

    def test_batch_job_manager_writes_atomically_and_throttles(self):
        """10. BatchJobManager._save_state_to_disk() phải ghi atomic qua .tmp + os.replace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "batch_state.json"
            mock_batch_svc = MagicMock()
            mock_resolver = MagicMock()

            with patch("backend.services.batch_job_manager.BATCH_STATE_FILE", state_file):
                mgr = BatchJobManager(batch_service=mock_batch_svc, resolver=mock_resolver)
                job = BatchJob(job_id="j1", job_name="test", queries=["song 1"])
                with patch(
                    "backend.services.batch_job_manager.os.replace", wraps=os.replace
                ) as spy_replace:
                    mgr._save_state_to_disk(job)
                    self.assertEqual(
                        spy_replace.call_count,
                        1,
                        "_save_state_to_disk() chưa ghi atomic qua os.replace()!",
                    )

    def test_spotify_service_uses_persistent_http_session(self):
        """11. SpotifyService phải khởi tạo và tái sử dụng requests.Session (HTTP Keep-Alive)."""
        import requests

        with tempfile.TemporaryDirectory() as tmpdir:
            from backend.services.spotify_cache_service import SpotifyCacheService

            cache = SpotifyCacheService(db_path=Path(tmpdir) / "sp_cache.sqlite")
            svc = SpotifyService(client_id="cid", client_secret="csec", cache_service=cache)
            self.assertTrue(
                hasattr(svc, "_http_session") and isinstance(svc._http_session, requests.Session),
                "SpotifyService chưa dùng requests.Session cho HTTP Keep-Alive!",
            )


if __name__ == "__main__":
    unittest.main()
