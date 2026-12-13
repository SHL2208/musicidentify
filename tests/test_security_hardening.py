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
from backend.core.models.entities import (
    DetectionResult,
    InputType,
    TrackItem,
    VerdictType,
    WorkType,
)
from backend.core.models.song_type import DecisionSource, SongType, SongTypeResult


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestSecurityHardening(unittest.TestCase):
    """Bộ kiểm thử TDD cho các lỗ hổng Critical: XSS, API Auth, SSRF/LFI, Upload Limit."""

    def setUp(self):
        self.client = TestClient(api_app_module.app)

    def tearDown(self):
        api_app_module.app.dependency_overrides.clear()

    # ------------------------------------------------------------------
    # 1. XSS Protection trên Streamlit UI
    # ------------------------------------------------------------------
    def test_verdict_card_escapes_html_and_blocks_javascript_urls(self):
        from frontend.components import verdict_card

        xss_payload = '<script>alert("xss")</script>'
        attr_payload = '" onmouseover="alert(1)'
        result = DetectionResult(
            track_id="trk_xss_1",
            track_title=xss_payload,
            raw_query=xss_payload,
            is_ai=True,
            verdict_type=VerdictType.AI_GENERATED,
            verdict_label="AI GENERATED",
            confidence_score=0.95,
            reasons=["Test reason"],
            detailed_explanation="Test explanation",
            suspected_engine=xss_payload,
            consensus_verdict=xss_payload,
            work_type=WorkType.COVER,
            original_artist=xss_payload,
            original_song_title=xss_payload,
            cover_performer=attr_payload,
            song_type=xss_payload,
            distributor=xss_payload,
            release_date=xss_payload,
            spotify_url="javascript:alert(1)",
            spotify_metadata={
                "title": xss_payload,
                "artist": attr_payload,
                "album": xss_payload,
                "cover_url": 'javascript:alert("img")',
            },
        )

        rendered_html: list[str] = []

        def _capture_markdown(body, *args, **kwargs):
            if kwargs.get("unsafe_allow_html"):
                rendered_html.append(str(body))

        fake_st = MagicMock()
        fake_st.markdown.side_effect = _capture_markdown
        fake_st.columns.side_effect = lambda n: [
            _DummyCtx() for _ in range(n if isinstance(n, int) else len(n))
        ]
        fake_st.button.return_value = False

        with (
            patch.object(verdict_card, "st", fake_st),
            patch.object(verdict_card, "components", MagicMock()),
        ):
            verdict_card.render_verdict_card(result)

        combined = "\n".join(rendered_html)
        self.assertNotIn("<script>alert(", combined)
        self.assertNotIn('onmouseover="alert(1)', combined)
        self.assertNotIn('href="javascript:', combined)
        self.assertNotIn('src="javascript:', combined)
        self.assertIn("&lt;script&gt;", combined)

    def test_song_type_view_escapes_html_fields(self):
        from frontend.components import song_type_view

        xss_title = '<img src=x onerror="alert(1)">'
        xss_artist = "<script>evil()</script>"
        res = SongTypeResult(
            input_title=xss_title,
            input_artist=xss_artist,
            song_type=SongType.COVER,
            label_vi="COVER (Bản hát lại)",
            confidence=0.9,
            source=DecisionSource.RULE_KEYWORD,
            reasons=["Test reason"],
        )

        rendered_html: list[str] = []

        def _capture_markdown(body, *args, **kwargs):
            if kwargs.get("unsafe_allow_html"):
                rendered_html.append(str(body))

        fake_st = MagicMock()
        fake_st.markdown.side_effect = _capture_markdown
        fake_st.columns.side_effect = lambda n: [
            _DummyCtx() for _ in range(n if isinstance(n, int) else len(n))
        ]

        with patch.object(song_type_view, "st", fake_st):
            song_type_view._render_single_result_card(res)

        combined = "\n".join(rendered_html)
        self.assertNotIn("<img src=x", combined)
        self.assertNotIn("<script>evil()", combined)
        self.assertIn("&lt;script&gt;evil()&lt;/script&gt;", combined)

    # ------------------------------------------------------------------
    # 2. Opt-in API Key Authentication
    # ------------------------------------------------------------------
    def test_api_key_auth_opt_in_and_health_always_public(self):
        mock_ctrl = MagicMock()
        mock_ctrl.resolve_track_info.return_value = StandardResponse[TrackItem](
            success=True,
            message="ok",
            data=TrackItem(id="t1", raw_query="Son Tung", input_type=InputType.SONG_NAME),
        )
        api_app_module.app.dependency_overrides[tracks_router_module.get_track_controller] = (
            lambda: mock_ctrl
        )

        # Khi API_ACCESS_KEY chưa được cấu hình -> cho phép local dev
        with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
            r_open = self.client.get("/api/v1/tracks/resolve", params={"query": "Son Tung"})
            self.assertEqual(r_open.status_code, 200)

        # Khi API_ACCESS_KEY được cấu hình -> bắt buộc header X-API-Key
        with patch.dict(os.environ, {"API_ACCESS_KEY": "super-secret-key"}, clear=False):
            r_health = self.client.get("/health")
            self.assertEqual(r_health.status_code, 200)

            r_missing = self.client.get("/api/v1/tracks/resolve", params={"query": "Son Tung"})
            self.assertEqual(r_missing.status_code, 401)

            r_wrong = self.client.get(
                "/api/v1/tracks/resolve",
                params={"query": "Son Tung"},
                headers={"X-API-Key": "wrong-key"},
            )
            self.assertEqual(r_wrong.status_code, 401)

            r_valid = self.client.get(
                "/api/v1/tracks/resolve",
                params={"query": "Son Tung"},
                headers={"X-API-Key": "super-secret-key"},
            )
            self.assertEqual(r_valid.status_code, 200)

    # ------------------------------------------------------------------
    # 3. SSRF & Local File Probe (LFI) Protection
    # ------------------------------------------------------------------
    def test_api_blocks_ssrf_and_local_file_paths(self):
        mock_ctrl = MagicMock()
        api_app_module.app.dependency_overrides[tracks_router_module.get_track_controller] = (
            lambda: mock_ctrl
        )
        api_app_module.app.dependency_overrides[batch_router_module.get_batch_controller] = lambda: (
            mock_ctrl
        )

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            existing_local_path = tf.name

        try:
            blocked_inputs = [
                "http://127.0.0.1:8000/health",
                "http://localhost:8501",
                "http://169.254.169.254/latest/meta-data/",
                "http://10.0.0.5/internal.mp3",
                "http://host.docker.internal:20128/v1",
                "file:///etc/passwd",
                "/etc/passwd",
                r"C:\Windows\win.ini",
                existing_local_path,
            ]

            with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
                for bad_q in blocked_inputs:
                    r_detect = self.client.post("/api/v1/tracks/detect", json={"query": bad_q})
                    self.assertEqual(
                        r_detect.status_code,
                        400,
                        f"/tracks/detect phải chặn input nguy hiểm: {bad_q}",
                    )
                    r_resolve = self.client.get("/api/v1/tracks/resolve", params={"query": bad_q})
                    self.assertEqual(
                        r_resolve.status_code,
                        400,
                        f"/tracks/resolve phải chặn input nguy hiểm: {bad_q}",
                    )

                r_batch = self.client.post(
                    "/api/v1/batch/queries", json={"queries": ["http://127.0.0.1:8501"]}
                )
                self.assertEqual(r_batch.status_code, 400)
                mock_ctrl.detect_track.assert_not_called()
                mock_ctrl.resolve_track_info.assert_not_called()
                mock_ctrl.process_queries.assert_not_called()
        finally:
            Path(existing_local_path).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 4. Batch Upload Limits (Extension, File Size, Max Queries)
    # ------------------------------------------------------------------
    def test_batch_upload_rejects_disallowed_extension_and_oversized_file(self):
        mock_ctrl = MagicMock()
        mock_storage = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            mock_storage.get_temp_dir.return_value = tmp_path
            mock_storage.cleanup_file.side_effect = lambda p: Path(p).unlink(missing_ok=True)

            api_app_module.app.dependency_overrides[batch_router_module.get_batch_controller] = (
                lambda: mock_ctrl
            )
            api_app_module.app.dependency_overrides[batch_router_module.get_storage_repo] = lambda: (
                mock_storage
            )

            with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
                # 1. Đuôi file không được phép (.exe)
                r_ext = self.client.post(
                    "/api/v1/batch/upload",
                    files={
                        "file": ("malware.exe", io.BytesIO(b"MZ..."), "application/octet-stream")
                    },
                )
                self.assertEqual(r_ext.status_code, 400)

                # 2. Kích thước vượt quá MAX_BATCH_UPLOAD_BYTES
                with patch.object(batch_router_module, "MAX_BATCH_UPLOAD_BYTES", 1024, create=True):
                    r_big = self.client.post(
                        "/api/v1/batch/upload",
                        files={"file": ("huge.txt", io.BytesIO(b"A" * 2048), "text/plain")},
                    )
                    self.assertEqual(r_big.status_code, 413)

                # Đảm bảo không để lại file rác trên đĩa
                self.assertEqual(list(tmp_path.iterdir()), [])
                mock_ctrl.process_file.assert_not_called()

    def test_batch_queries_rejects_empty_and_over_limit(self):
        mock_ctrl = MagicMock()
        api_app_module.app.dependency_overrides[batch_router_module.get_batch_controller] = lambda: (
            mock_ctrl
        )

        with patch.dict(os.environ, {"API_ACCESS_KEY": ""}, clear=False):
            r_empty = self.client.post("/api/v1/batch/queries", json={"queries": []})
            self.assertEqual(r_empty.status_code, 400)

            r_many = self.client.post(
                "/api/v1/batch/queries",
                json={"queries": [f"Song {i}" for i in range(501)]},
            )
            self.assertEqual(r_many.status_code, 400)
            mock_ctrl.process_queries.assert_not_called()


if __name__ == "__main__":
    unittest.main()
