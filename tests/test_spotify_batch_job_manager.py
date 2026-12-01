import time
import unittest
from typing import Any
from unittest.mock import patch

from backend.core.interfaces.services.spotify_service_interface import ISpotifyService
from backend.services.spotify_batch_job_manager import (
    SpotifyBatchJobManager,
    SpotifyJobStatus,
)
from backend.services.spotify_service import SpotifyService


class _FakeSpotifyService(ISpotifyService):
    """Fake Spotify service mô phỏng độ trễ và hỗ trợ stop_check cho kiểm thử chạy ngầm."""

    def __init__(self, delay_per_track: float = 0.0):
        self.delay_per_track = delay_per_track

    def search_tracks(
        self, query: str, artist: str = "", limit: int = 5
    ) -> list[dict[str, Any]]:
        return []

    def get_track_by_url(self, url: str) -> dict[str, Any] | None:
        return None

    def find_best_match(
        self, title: str, artist: str = "", limit: int = 5
    ) -> dict[str, Any] | None:
        return None

    def batch_search_tracks(
        self,
        queries: list[dict[str, str]],
        max_workers: int = 4,
        on_progress: Any = None,
        stop_check: Any = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        total = len(queries)
        for idx, item in enumerate(queries):
            if stop_check and stop_check():
                break
            if self.delay_per_track > 0:
                time.sleep(self.delay_per_track)
            q_text = item["query"] if isinstance(item, dict) else str(item)
            rec = {
                "index": idx + 1,
                "input_query": q_text,
                "input_artist": item.get("artist", "") if isinstance(item, dict) else "",
                "spotify_title": f"Matched {q_text}",
                "spotify_artist": "Test Artist",
                "spotify_url": f"https://open.spotify.com/track/{idx}",
                "is_found": True,
                "match_score": 0.95,
            }
            results.append(rec)
            if on_progress:
                on_progress(len(results), total, rec)
        return results


def _wait_for_terminal(manager: SpotifyBatchJobManager, job_id: str, timeout: float = 5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = manager.get_snapshot(job_id)
        if snap and snap.status in (
            SpotifyJobStatus.COMPLETED,
            SpotifyJobStatus.STOPPED,
            SpotifyJobStatus.FAILED,
        ):
            return snap
        time.sleep(0.02)
    return manager.get_snapshot(job_id)


class TestSpotifyBatchJobManager(unittest.TestCase):
    def test_submit_450_tracks_runs_async_and_completes(self) -> None:
        service = _FakeSpotifyService(delay_per_track=0.0)
        manager = SpotifyBatchJobManager(spotify_service=service, job_ttl_seconds=3600)

        queries = [{"query": f"Song {i}", "artist": f"Artist {i}"} for i in range(450)]
        job_id = manager.submit_job(queries=queries, max_workers=4)

        snap = _wait_for_terminal(manager, job_id, timeout=5.0)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.status, SpotifyJobStatus.COMPLETED)
        self.assertEqual(snap.total_tracks, 450)
        self.assertEqual(snap.completed_tracks, 450)
        self.assertEqual(snap.found_count, 450)
        self.assertEqual(snap.not_found_count, 0)
        self.assertEqual(len(snap.results), 450)
        self.assertEqual(snap.results[0]["input_query"], "Song 0")
        self.assertEqual(snap.results[-1]["input_query"], "Song 449")

    def test_concurrent_sessions_are_isolated_by_job_id(self) -> None:
        service = _FakeSpotifyService(delay_per_track=0.002)
        manager = SpotifyBatchJobManager(spotify_service=service, job_ttl_seconds=3600)

        job_a = manager.submit_job(queries=[{"query": f"UserA_{i}"} for i in range(25)])
        job_b = manager.submit_job(queries=[{"query": f"UserB_{i}"} for i in range(15)])

        self.assertNotEqual(job_a, job_b)
        snap_a = _wait_for_terminal(manager, job_a, timeout=5.0)
        snap_b = _wait_for_terminal(manager, job_b, timeout=5.0)

        self.assertIsNotNone(snap_a)
        self.assertIsNotNone(snap_b)
        assert snap_a is not None and snap_b is not None
        self.assertEqual(snap_a.status, SpotifyJobStatus.COMPLETED)
        self.assertEqual(snap_b.status, SpotifyJobStatus.COMPLETED)
        self.assertEqual(len(snap_a.results), 25)
        self.assertEqual(len(snap_b.results), 15)
        self.assertTrue(all(r["input_query"].startswith("UserA_") for r in snap_a.results))
        self.assertTrue(all(r["input_query"].startswith("UserB_") for r in snap_b.results))

    def test_stop_job_cancels_mid_batch_and_preserves_partial_results(self) -> None:
        service = _FakeSpotifyService(delay_per_track=0.015)
        manager = SpotifyBatchJobManager(spotify_service=service, job_ttl_seconds=3600)

        queries = [{"query": f"Track {i}"} for i in range(100)]
        job_id = manager.submit_job(queries=queries, max_workers=2)

        time.sleep(0.08)
        stopped = manager.stop_job(job_id)
        self.assertTrue(stopped)

        snap = _wait_for_terminal(manager, job_id, timeout=5.0)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.status, SpotifyJobStatus.STOPPED)
        self.assertTrue(snap.stop_requested)
        self.assertGreater(len(snap.results), 0)
        self.assertLess(len(snap.results), 100)

    def test_ttl_cleanup_evicts_expired_terminal_jobs_only(self) -> None:
        service = _FakeSpotifyService(delay_per_track=0.0)
        manager = SpotifyBatchJobManager(spotify_service=service, job_ttl_seconds=60.0)

        job_id = manager.submit_job(queries=[{"query": "Old Song"}])
        snap = _wait_for_terminal(manager, job_id, timeout=5.0)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.status, SpotifyJobStatus.COMPLETED)

        self.assertEqual(manager.cleanup_expired_jobs(now=time.time() + 10.0), 0)
        self.assertIsNotNone(manager.get_snapshot(job_id))

        self.assertEqual(manager.cleanup_expired_jobs(now=time.time() + 120.0), 1)
        self.assertIsNone(manager.get_snapshot(job_id))

    def test_spotify_service_batch_search_honors_stop_check(self) -> None:
        service = SpotifyService(client_id="test_id", client_secret="test_secret")

        def _fake_find_best_match(title: str, artist: str = "", limit: int = 5):
            time.sleep(0.01)
            return {
                "id": f"id_{title}",
                "title": title,
                "artist": artist or "A",
                "album": "Alb",
                "release_date": "2024-01-01",
                "spotify_url": f"https://open.spotify.com/track/id_{title}",
                "match_score": 0.9,
            }

        stop_flag = {"stop": False}

        def _on_progress(completed: int, total: int, item: dict):
            if completed >= 3:
                stop_flag["stop"] = True

        queries = [{"query": f"Song {i}", "artist": "Artist"} for i in range(40)]
        with patch.object(service, "find_best_match", side_effect=_fake_find_best_match):
            results = service.batch_search_tracks(
                queries=queries,
                max_workers=2,
                on_progress=_on_progress,
                stop_check=lambda: stop_flag["stop"],
            )

        self.assertGreaterEqual(len(results), 3)
        self.assertLess(len(results), 40)


if __name__ == "__main__":
    unittest.main()
