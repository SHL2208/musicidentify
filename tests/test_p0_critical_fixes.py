import ast
import os
import socket
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api import app as api_app_module
from backend.api.routers import tracks as tracks_router_module
from backend.core import container as container_module
from backend.core.exceptions import AudioProcessingException
from backend.core.models.entities import (
    DetectionResult,
    InputType,
    TrackItem,
    VerdictType,
)
from backend.core.utils import validate_external_query
from backend.repositories.database_track_repository import DatabaseTrackRepository
from backend.services.audio_engine_service import AudioEngineService
from backend.services.gemini_classifier_service import GeminiClassifierService
from frontend.services.backend_client import BackendClient


class TestP0CriticalFixes(unittest.TestCase):
    """Bộ kiểm thử hồi quy cho 4 lỗi Critical (P0):
    1. Multi-user API Key & Model Override Isolation (không ghi đè global AppContainer).
    2. DNS-aware SSRF protection trong validate_external_query().
    3. Bắt buộc timeout cho toàn bộ lệnh subprocess.run (FFmpeg).
    4. Thread-safety cho LRU OrderedDict cache trong DatabaseTrackRepository.
    """

    def tearDown(self):
        api_app_module.app.dependency_overrides.clear()

    # ------------------------------------------------------------------
    # P0.1: Multi-user API Key & Model Override Isolation
    # ------------------------------------------------------------------
    def test_get_container_with_api_keys_does_not_overwrite_global_singleton(self):
        with (
            patch.object(container_module, "_container_instance", None),
            patch.object(container_module, "_container_signature", None),
            patch.object(container_module, "AppContainer") as mock_cls,
        ):
            shared_c = MagicMock(name="shared_container")
            private_c = MagicMock(name="private_container")
            mock_cls.side_effect = [shared_c, private_c]

            c_default_1 = container_module.get_container()
            c_private = container_module.get_container(api_keys=["user-a-secret-key"])
            c_default_2 = container_module.get_container()

            self.assertIs(c_default_1, shared_c)
            self.assertIs(c_private, private_c)
            self.assertIs(c_default_2, shared_c)
            self.assertIsNot(c_private, shared_c)
            self.assertEqual(mock_cls.call_count, 2)

    def test_backend_client_shares_container_and_passes_overrides_per_request(self):
        fake_container = MagicMock(name="shared_container")
        fake_resp = MagicMock()
        fake_resp.success = True
        fake_resp.data = DetectionResult(
            track_id="trk_1",
            track_title="Song A",
            is_ai=False,
            verdict_type=VerdictType.CONFIRMED_HUMAN,
            verdict_label="CONFIRMED HUMAN",
            confidence_score=0.95,
            suspected_engine="None",
            reasons=["OK"],
            detailed_explanation="Human recording.",
        )
        fake_container.track_controller.detect_track.return_value = fake_resp

        with patch(
            "frontend.services.backend_client.get_container", return_value=fake_container
        ) as mock_get:
            client_a = BackendClient(api_key_override="key_user_A", model_override="model_A")
            client_b = BackendClient(api_key_override=None, model_override="model_B")

            # Cả 2 client phải gọi get_container() không tham số và dùng chung container
            self.assertEqual(mock_get.call_count, 2)
            for call in mock_get.call_args_list:
                self.assertEqual(call.args, ())
                self.assertEqual(call.kwargs, {})
            self.assertIs(client_a.container, client_b.container)

            # User A gọi detect -> truyền đúng key_user_A và model_A
            client_a.detect_single_track(query="Song A")
            req_a, kwargs_a = fake_container.track_controller.detect_track.call_args
            self.assertEqual(req_a[0].model_override, "model_A")
            self.assertEqual(kwargs_a["api_key_override"], "key_user_A")

            # User B gọi detect -> không bị dính key_user_A, dùng đúng model_B
            client_b.detect_single_track(query="Song B")
            req_b, kwargs_b = fake_container.track_controller.detect_track.call_args
            self.assertEqual(req_b[0].model_override, "model_B")
            self.assertIsNone(kwargs_b["api_key_override"])

    def test_gemini_classifier_override_key_is_ephemeral_and_isolated(self):
        svc = GeminiClassifierService(api_keys=["global_key_1", "global_key_2"])
        fake_response = MagicMock()
        fake_response.text = (
            '{"vocal_ai_score": 1, "beat_ai_score": 1, "is_ai": false, '
            '"verdict_type": "CONFIRMED_HUMAN", "confidence_score": 0.95, '
            '"suspected_engine": "None", "reasons": ["Natural vocal"], '
            '"detailed_explanation": "Human recording.", "work_type": "ORIGINAL"}'
        )
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        orig_active_idx = GeminiClassifierService._active_key_index
        try:
            GeminiClassifierService._active_key_index = 2
            with patch("google.genai.Client", return_value=fake_client) as mock_genai_client:
                res = svc.classify_track(
                    track_id="trk_iso_1",
                    track_title="Test Song",
                    api_key_override="ephemeral_user_key",
                )
            self.assertEqual(res.verdict_type, VerdictType.CONFIRMED_HUMAN)
            mock_genai_client.assert_called_once_with(api_key="ephemeral_user_key")
            # Override key tuyệt đối không được lưu vào cache _clients toàn cục
            self.assertNotIn("ephemeral_user_key", svc._clients)
            # Sticky index của hệ thống không bị tác động bởi override key
            self.assertEqual(GeminiClassifierService._active_key_index, 2)
        finally:
            GeminiClassifierService._active_key_index = orig_active_idx

    # ------------------------------------------------------------------
    # P0.2: DNS-aware SSRF Protection
    # ------------------------------------------------------------------
    def test_validate_external_query_blocks_dns_resolving_to_private_ip(self):
        loopback_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]
        metadata_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))]
        public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("142.250.190.78", 0))]

        with patch("backend.core.utils.socket.getaddrinfo", return_value=loopback_dns):
            with self.assertRaises(ValueError):
                validate_external_query("http://127.0.0.1.nip.io:8000/health")

        with patch("backend.core.utils.socket.getaddrinfo", return_value=metadata_dns):
            with self.assertRaises(ValueError):
                validate_external_query("http://metadata.attacker.example/latest/meta-data/")

        with patch(
            "backend.core.utils.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")
        ):
            with self.assertRaises(ValueError):
                validate_external_query("https://nonexistent-domain.invalid/song.mp3")

        with patch("backend.core.utils.socket.getaddrinfo", return_value=public_dns):
            self.assertEqual(
                validate_external_query("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            )

        # Kiểm tra tích hợp qua FastAPI endpoint
        client = TestClient(api_app_module.app)
        mock_ctrl = MagicMock()
        api_app_module.app.dependency_overrides[tracks_router_module.get_track_controller] = (
            lambda: mock_ctrl
        )
        with (
            patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False),
            patch("backend.core.utils.socket.getaddrinfo", return_value=loopback_dns),
        ):
            resp = client.post(
                "/api/v1/tracks/detect", json={"query": "http://127.0.0.1.nip.io/test.mp3"}
            )
            self.assertEqual(resp.status_code, 400)
            mock_ctrl.detect_track.assert_not_called()

    # ------------------------------------------------------------------
    # P0.3: Mandatory Timeout on all FFmpeg subprocess.run calls
    # ------------------------------------------------------------------
    def test_all_ffmpeg_subprocess_calls_enforce_timeout(self):
        target_files = [
            Path("backend/services/audio_engine_service.py"),
            Path("backend/services/gemini_classifier_service.py"),
        ]
        checked_calls = 0
        for file_path in target_files:
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                    and node.func.attr == "run"
                ):
                    checked_calls += 1
                    kw_names = {kw.arg for kw in node.keywords}
                    self.assertIn(
                        "timeout",
                        kw_names,
                        f"{file_path}:{node.lineno} gọi subprocess.run mà thiếu timeout!",
                    )
        self.assertGreaterEqual(checked_calls, 7)

    def test_slice_ffmpeg_fallback_raises_audio_exception_on_timeout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = MagicMock()
            storage.get_temp_dir.return_value = Path(tmpdir)
            engine = AudioEngineService(storage_repo=storage, ffmpeg_path="ffmpeg")
            dummy_in = Path(tmpdir) / "in.wav"
            dummy_in.write_bytes(b"RIFF")

            with patch(
                "backend.services.audio_engine_service.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=45.0),
            ):
                with self.assertRaises(AudioProcessingException):
                    engine._slice_ffmpeg_fallback(dummy_in, "trk_timeout", total_duration=120.0)

    # ------------------------------------------------------------------
    # P0.4: Thread-safe LRU OrderedDict Cache in DatabaseTrackRepository
    # ------------------------------------------------------------------
    def test_database_track_repository_cache_thread_safety(self):
        repo = DatabaseTrackRepository()
        repo._MAX_CACHE_SIZE = 50
        errors: list[Exception] = []

        def writer(worker_id: int) -> None:
            try:
                for i in range(150):
                    tid = f"trk_{worker_id}_{i}"
                    track = TrackItem(
                        id=tid,
                        raw_query=f"Song {tid}",
                        input_type=InputType.SONG_NAME,
                        track_title=f"Song {tid}",
                    )
                    res = DetectionResult(
                        track_id=tid,
                        track_title=f"Song {tid}",
                        is_ai=False,
                        verdict_type=VerdictType.CONFIRMED_HUMAN,
                        verdict_label="CONFIRMED HUMAN",
                        confidence_score=0.9,
                        suspected_engine="None",
                        reasons=["OK"],
                        detailed_explanation="Human recording.",
                    )
                    repo._cache_put(repo._in_memory_cache_tracks, tid, track)
                    repo._cache_put(repo._in_memory_cache_results, tid, res)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def reader(worker_id: int) -> None:
            try:
                for i in range(150):
                    tid = f"trk_{worker_id % 4}_{i}"
                    repo.find_result_by_query_or_url(query=f"Song {tid}", track_id=tid)
                    with repo._cache_lock:
                        _ = list(repo._in_memory_cache_results.values())
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with (
            patch(
                "backend.repositories.database_track_repository.get_db_session",
                side_effect=RuntimeError("offline test"),
            ),
            patch("backend.repositories.database_track_repository.logger"),
        ):
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(writer, w) for w in range(4)] + [
                    pool.submit(reader, r) for r in range(4)
                ]
                for f in futures:
                    f.result()

        self.assertEqual(errors, [], f"Phát hiện lỗi concurrency trong LRU cache: {errors}")
        self.assertLessEqual(len(repo._in_memory_cache_tracks), 50)
        self.assertLessEqual(len(repo._in_memory_cache_results), 50)


if __name__ == "__main__":
    unittest.main()
