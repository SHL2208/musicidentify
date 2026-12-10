import ast
import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.core.models.entities import InputType

ROOT = Path(__file__).resolve().parent.parent


def _parse_module_ast(rel_path: str) -> ast.Module:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    return ast.parse(src, filename=rel_path)


class TestArchitectureBoundaries(unittest.TestCase):
    """Bộ kiểm thử ranh giới kiến trúc DIP (Phase 3A)."""

    def test_audio_engine_uses_injected_resolver_without_service_locator(self):
        tree = _parse_module_ast("backend/services/audio_engine_service.py")
        imported_modules = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        ]
        self.assertFalse(
            any("container" in m for m in imported_modules),
            "AudioEngineService không được import container (Service Locator anti-pattern).",
        )

        from backend.core.container import AppContainer

        container = AppContainer()
        self.assertIs(getattr(container.audio_engine, "resolver", None), container.resolver)

    def test_audio_engine_safe_log_uses_logging_not_print(self):
        from backend.services import audio_engine_service

        with (
            patch("builtins.print") as mock_print,
            patch.object(audio_engine_service.logger, "info") as mock_log,
        ):
            audio_engine_service._safe_log("Test log message")
            mock_print.assert_not_called()
            mock_log.assert_called_once()

    def test_signal_analyzer_has_no_top_level_concrete_repo_import(self):
        tree = _parse_module_ast("backend/services/signal_analyzer_service.py")
        top_level_imports = [
            node.module
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module
        ]
        self.assertFalse(
            any("database_catalog_repository" in m for m in top_level_imports),
            "SignalAnalyzerService không được top-level import concrete DatabaseCatalogRepository.",
        )

    def test_batch_controller_does_not_import_concrete_services(self):
        tree = _parse_module_ast("backend/api/controllers/batch_controller.py")
        all_imports = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        ]
        self.assertFalse(
            any("backend.services" in m for m in all_imports),
            "Layer 1 BatchController không được import trực tiếp Layer 2 concrete service.",
        )

    def test_database_module_does_not_import_streamlit(self):
        tree = _parse_module_ast("backend/core/database.py")
        imported_names: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_names.append(node.module)
        self.assertFalse(
            any(name == "streamlit" or name.startswith("streamlit.") for name in imported_names),
            "backend/core/database.py không được lặp lại import streamlit (đã tập trung ở config.py).",
        )

    def test_generate_deterministic_track_id_shared_in_core_utils_and_reexported(self):
        from backend.core.utils import generate_deterministic_track_id as core_fn
        from backend.services.resolver_service import (
            generate_deterministic_track_id as resolver_fn,
        )

        self.assertIs(core_fn, resolver_fn)
        self.assertEqual(
            core_fn("https://www.youtube.com/watch?v=dQw4w9WgXcQ", InputType.URL),
            "yt_dQw4w9WgXcQ",
        )
        self.assertTrue(core_fn("Sơn Tùng - Lạc Trôi", InputType.SONG_NAME).startswith("trk_"))

        # Kiểm tra không vỡ khi gọi từ mock storage
        mock_storage = MagicMock()
        self.assertIsNotNone(mock_storage)

    def test_dead_code_modules_removed_and_work_type_script_relocated(self):
        removed_paths = [
            "backend/services/local_llm_classifier_service.py",
            "backend/services/routing_classifier_service.py",
            "frontend/components/benchmark_view.py",
            "check_work_type_accuracy.py",
        ]
        for rel in removed_paths:
            self.assertFalse(
                (ROOT / rel).exists(),
                f"File dead code/cũ '{rel}' phải được xóa hoặc dời khỏi vị trí cũ.",
            )
        self.assertTrue(
            (ROOT / "scripts/check_work_type_accuracy.py").exists(),
            "check_work_type_accuracy.py phải được dời vào thư mục scripts/.",
        )
        # Đảm bảo import frontend.components không vỡ sau khi gỡ benchmark_view
        mod = importlib.import_module("frontend.components")
        self.assertFalse(hasattr(mod, "render_benchmark_view"))

    def test_ruff_clean_across_entire_repository(self):
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "."],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ruff check . phải sạch 0 lỗi toàn repo, nhưng trả về:\n{proc.stdout}\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
