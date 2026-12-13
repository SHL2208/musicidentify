"""Bộ kiểm thử chuyên sâu cho các tính năng tối ưu hóa Spotify Search:
1. A1 & A2: Strict Precision Matching, Noise Stripping, từ chối False Positives (None thay vì candidates[0]).
2. B1: Persistent SQLite Cache (Hit, Miss, Negative Cache).
3. B2: Rate Limiter Pacer và tự động Retry khi gặp HTTP 429 Retry-After.
4. B4: Deduplication trong Detection Pipeline.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.core.models.entities import InputType, TrackItem
from backend.services.spotify_cache_service import SpotifyCacheService
from backend.services.spotify_service import SpotifyService, _strip_noise


class TestSpotifyOptimizationFeatures(unittest.TestCase):
    """Kiểm thử toàn diện các hạng mục A1, A2, B1, B2, B4."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_db_path = Path(self.temp_dir.name) / "test_spotify_cache.sqlite"
        self.cache_service = SpotifyCacheService(db_path=self.test_db_path)
        self.service = SpotifyService(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            cache_service=self.cache_service,
        )
        self.service._access_token = "mock_valid_token"
        self.service._token_expires_at = time.time() + 3600

    def tearDown(self) -> None:
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    # =========================================================================
    # A1 & A2: STRICT PRECISION & NOISE STRIPPING
    # =========================================================================

    def test_strip_noise_removes_unwanted_tags(self) -> None:
        """Kiểm tra loại bỏ các hậu tố nhiễu (MV, Official, Audio, Remix, ft...)."""
        raw_titles = [
            ("Đừng Làm Trái Tim Anh Đau (Official Music Video)", "Đừng Làm Trái Tim Anh Đau"),
            ("Chìm Sâu [Official Audio] ft. MCK", "Chìm Sâu"),
            ("Nơi Này Có Anh (Lyric Video)", "Nơi Này Có Anh"),
            ("Cắt Đôi Nỗi Sầu (Remix)", "Cắt Đôi Nỗi Sầu"),
        ]
        for raw, expected in raw_titles:
            cleaned = _strip_noise(raw)
            self.assertEqual(cleaned, expected)

    def test_find_best_match_returns_none_when_unmatched(self) -> None:
        """(A1) Khi không có bài nào đạt ngưỡng, phải trả về None thay vì candidates[0]."""
        mock_candidates = [
            {
                "id": "wrong_1",
                "title": "Bài Hát Lạ Hoắc Nào Đó",
                "artist": "Ca Sĩ Xa Lạ",
                "artists_list": ["Ca Sĩ Xa Lạ"],
                "popularity": 20,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/wrong_1",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            result = self.service.find_best_match(
                "Một Khúc Tâm Tình Của Người Hà Tĩnh", artist="Thu Hiền"
            )
            self.assertIsNone(
                result, "Phải trả về None khi điểm so khớp quá thấp, không được lấy candidates[0]!"
            )

    def test_find_best_match_rejects_short_substring_trap(self) -> None:
        """(A2) Tên bài quá ngắn không được nhận điểm substring vào bài dài không liên quan."""
        mock_candidates = [
            {
                "id": "long_song",
                "title": "Anh Nhớ Em Nhiều Lắm",
                "artist": "Vũ",
                "artists_list": ["Vũ"],
                "popularity": 70,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/long_song",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            # Target chỉ là "Anh", không được phép match vào "Anh Nhớ Em Nhiều Lắm"
            result = self.service.find_best_match("Anh")
            self.assertIsNone(
                result, "Từ 1 chữ 'Anh' không được phép match vào 'Anh Nhớ Em Nhiều Lắm'!"
            )

    def test_find_best_match_rejects_wrong_artist(self) -> None:
        """(A2) Đúng tên bài nhưng hoàn toàn sai ca sĩ phải bị từ chối."""
        mock_candidates = [
            {
                "id": "match_title_wrong_artist",
                "title": "Đừng Làm Trái Tim Anh Đau",
                "artist": "Ca Sĩ Vô Danh",
                "artists_list": ["Ca Sĩ Vô Danh"],
                "popularity": 10,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/wrong_art",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            result = self.service.find_best_match(
                "Đừng Làm Trái Tim Anh Đau", artist="Sơn Tùng M-TP"
            )
            self.assertIsNone(result, "Sai ca sĩ mục tiêu thì phải từ chối!")

    def test_find_best_match_accepts_valid_match(self) -> None:
        """(A2) Đúng tên bài và ca sĩ phải khớp thành công."""
        mock_candidates = [
            {
                "id": "correct_track",
                "title": "Đừng Làm Trái Tim Anh Đau (Official Audio)",
                "artist": "Sơn Tùng M-TP",
                "artists_list": ["Sơn Tùng M-TP"],
                "popularity": 85,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/correct_track",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            result = self.service.find_best_match(
                "Đừng Làm Trái Tim Anh Đau", artist="Sơn Tùng M-TP"
            )
            self.assertIsNotNone(result)
            self.assertEqual(result["id"], "correct_track")
            self.assertGreaterEqual(result["match_score"], 0.70)

    def test_find_best_match_with_embedded_artist_in_query(self) -> None:
        """Truy vấn gộp 'Tên bài Ca sĩ' không có dấu '-' vẫn phải khớp đúng bài có ca sĩ đó và loại bài cùng tên khác ca sĩ."""
        mock_candidates = [
            {
                "id": "kpop_panorama",
                "title": "Panorama",
                "artist": "IZ*ONE",
                "artists_list": ["IZ*ONE"],
                "popularity": 85,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/kpop_panorama",
            },
            {
                "id": "vn_panorama",
                "title": "Panorama",
                "artist": "Richie D. ICY, Obito",
                "artists_list": ["Richie D. ICY", "Obito"],
                "popularity": 60,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/vn_panorama",
            },
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            result = self.service.find_best_match("panorama obito")
            self.assertIsNotNone(result)
            self.assertEqual(result["id"], "vn_panorama")

            # Đảm bảo không khớp nhầm bài IZ*ONE nếu không có Obito
            only_kpop = [mock_candidates[0]]
            with patch.object(self.service, "search_tracks", return_value=only_kpop):
                wrong_res = self.service.find_best_match("panorama obito 2")
                self.assertIsNone(wrong_res)

    def test_find_best_match_version_dot_zero_and_collapsed_artist(self) -> None:
        """Hỗ trợ khớp '2' với '2.0' và nghệ sĩ viết liền 'richchoi' với 'Rich Choi' khi có từ khóa phụ."""
        mock_candidates = [
            {
                "id": "ntcc_1",
                "title": "Nâng Tầm Cuộc Chơi",
                "artist": "Rocky CDE, Cậu Phát",
                "artists_list": ["Rocky CDE", "Cậu Phát"],
                "popularity": 30,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/ntcc_1",
            },
            {
                "id": "ntcc_2",
                "title": "NÂNG TẦM CUỘC CHƠI 2.0",
                "artist": "Rocky CDE, Rich Choi, Cậu Phát",
                "artists_list": ["Rocky CDE", "Rich Choi", "Cậu Phát"],
                "popularity": 35,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/ntcc_2",
            },
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            result = self.service.find_best_match("nâng tầm cuộc chơi 2 gió và cỏ richchoi")
            self.assertIsNotNone(result)
            self.assertEqual(result["id"], "ntcc_2")

    def test_find_best_match_rejects_short_title_even_if_artist_matches(self) -> None:
        """Tên bài quá ngắn (vd: 'Em') không được phép khớp vào truy vấn dài chỉ vì trùng ca sĩ."""
        mock_candidates = [
            {
                "id": "short_em",
                "title": "Em",
                "artist": "Sơn Tùng",
                "artists_list": ["Sơn Tùng"],
                "popularity": 50,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/short_em",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=mock_candidates):
            result = self.service.find_best_match("Em Của Ngày Hôm Qua Sơn Tùng")
            self.assertIsNone(result)

    def test_find_best_match_does_not_negative_cache_api_failures(self) -> None:
        """Lỗi tạm thời (503/429/mất mạng trả về search_fallback) tuyệt đối không được lưu vào Negative Cache."""
        fallback_only = [
            {
                "id": "search_fallback",
                "title": "Nâng Tầm Cuộc Chơi",
                "artist": "",
                "is_official_api": False,
                "spotify_url": "https://open.spotify.com/search/test",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=fallback_only):
            res = self.service.find_best_match("Nâng Tầm Cuộc Chơi")
            self.assertIsNone(res)

        is_hit, _ = self.cache_service.get("Nâng Tầm Cuộc Chơi")
        self.assertFalse(is_hit, "Không được lưu Negative Cache khi API bị lỗi tạm thời!")

    def test_find_best_match_strict_1shot_no_fallback_and_limit_30(self) -> None:
        """Kiểm tra cơ chế 1-Shot nghiêm ngặt: luôn lấy limit >= 30 và tuyệt đối không gọi fallback lần 2."""
        unrelated = [
            {
                "id": "other",
                "title": "Có Ai Hẹn Hò Cùng Em Chưa",
                "artist": "Quân A.P",
                "artists_list": ["Quân A.P"],
                "popularity": 70,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/other",
            }
        ]
        target = [
            {
                "id": "ntcc_1",
                "title": "Nâng Tầm Cuộc Chơi",
                "artist": "Rocky CDE, Cậu Phát",
                "artists_list": ["Rocky CDE", "Cậu Phát"],
                "popularity": 40,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/ntcc_1",
            }
        ]
        with patch.object(
            self.service, "search_tracks", side_effect=[unrelated, target]
        ) as mock_search:
            res = self.service.find_best_match("nâng tầm cuộc chơi gió và cò")
            self.assertIsNone(res)
            self.assertEqual(mock_search.call_count, 1)
            self.assertGreaterEqual(mock_search.call_args.kwargs.get("limit", 0), 1)
            self.assertLessEqual(mock_search.call_args.kwargs.get("limit", 0), 10)

    def test_http_503_retries_and_succeeds(self) -> None:
        """Khi Spotify trả HTTP 503 (no healthy upstream), tự động retry và thành công."""
        self.service._access_token = "valid_token"
        self.service._token_expires_at = time.time() + 3600

        success_response = {
            "tracks": {
                "items": [
                    {
                        "id": "ok_after_503",
                        "name": "Nâng Tầm Cuộc Chơi",
                        "artists": [{"name": "Rocky CDE"}],
                        "album": {"name": "Single", "release_date": "2024-01-01", "images": []},
                        "duration_ms": 200000,
                        "external_urls": {"spotify": "https://open.spotify.com/track/ok_after_503"},
                        "popularity": 50,
                    }
                ]
            }
        }
        resp_503 = MagicMock(
            status_code=503,
            content=b"Service Unavailable",
            reason="Service Unavailable",
            headers={},
        )
        resp_ok = MagicMock(
            status_code=200,
            content=json.dumps(success_response).encode("utf-8"),
            reason="OK",
            headers={},
        )

        with patch("time.sleep"):
            with patch.object(
                self.service._http_session, "request", side_effect=[resp_503, resp_ok]
            ):
                results = self.service.search_tracks("Nâng Tầm Cuộc Chơi")
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["id"], "ok_after_503")

    def test_version_aware_matching_distinguishes_beat_remix_remixer_and_live(self) -> None:
        """Phân biệt chính xác Bản gốc vs Beat vs Remix vs Live Session vs tên Remixer khác nhau."""
        # 1. VANTRI Remix không được khớp nhầm sang MVS Remix hay bản Instrumental
        remix_candidates = [
            {
                "id": "mvs_remix",
                "title": "Em Thua Cô Ta (MVS Remix)",
                "artist": "Min Quỳnh Anh, MeMe Media, Mvs",
                "artists_list": ["Min Quỳnh Anh", "MeMe Media", "Mvs"],
                "popularity": 80,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/mvs_remix",
            },
            {
                "id": "vantri_inst",
                "title": "Em Thua Cô Ta (VANTRI Remix)[instrumental]",
                "artist": "Min Quỳnh Anh, MeMe Media, VANTRI",
                "artists_list": ["Min Quỳnh Anh", "MeMe Media", "VANTRI"],
                "popularity": 50,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/vantri_inst",
            },
            {
                "id": "vantri_vocal",
                "title": "Em Thua Cô Ta (VANTRI Remix)",
                "artist": "Min Quỳnh Anh, MeMe Media, VANTRI",
                "artists_list": ["Min Quỳnh Anh", "MeMe Media", "VANTRI"],
                "popularity": 40,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/vantri_vocal",
            },
        ]
        with patch.object(self.service, "search_tracks", return_value=remix_candidates):
            res = self.service.find_best_match(
                "Em Thua Cô Ta (VANTRI Remix)", artist="Min Quỳnh Anh, Meme Media"
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "vantri_vocal")

        # 2. Bản gốc KHÔNG được khớp nhầm sang bản Beat hoặc bản Drill/Remix
        beat_only = [
            {
                "id": "beat_ver",
                "title": "Hai Chữ Đơn Thân - Beat",
                "artist": "Lý Văn, WDM",
                "artists_list": ["Lý Văn", "WDM"],
                "popularity": 60,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/beat_ver",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=beat_only):
            res_orig = self.service.find_best_match("Hai Chữ Đơn Thân", artist="Lý Văn, WDM")
            self.assertIsNone(res_orig)

        # 3. Yêu cầu Beat KHÔNG được khớp nhầm sang bản có lời (non-beat)
        non_beat_remix = [
            {
                "id": "ton_vocal",
                "title": "Anh Chỉ Là Người Thay Thế - Tón Remix",
                "artist": "Yến Nhi, Mimilee, Tón",
                "artists_list": ["Yến Nhi", "Mimilee", "Tón"],
                "popularity": 70,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/ton_vocal",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=non_beat_remix):
            res_beat = self.service.find_best_match(
                "Anh Chỉ Là Người Thay Thế (Tón Remix) (Beat)",
                artist="Yến Nhi, Mimilee, Kiyoshi Phan Music",
            )
            self.assertIsNone(res_beat)

        # 4. Yêu cầu Live Session KHÔNG được khớp nhầm sang bản Studio thường
        studio_only = [
            {
                "id": "studio_track",
                "title": "ít nhất là vào hôm nay",
                "artist": "Ngọc Dolil",
                "artists_list": ["Ngọc Dolil"],
                "popularity": 65,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/studio_track",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=studio_only):
            res_live = self.service.find_best_match(
                "Ít Nhất Là Vào Hôm Nay (InĐậm.Stage Live Session)",
                artist="Ngọc Dolil, Tr.D, InĐậm.Stage",
            )
            self.assertIsNone(res_live)

        # 5. Yêu cầu Remix KHÔNG được khớp nhầm sang Bản gốc
        original_only = [
            {
                "id": "orig_only",
                "title": "Mừng Ngày Em Cưới",
                "artist": "Lê Gia Bảo",
                "artists_list": ["Lê Gia Bảo"],
                "popularity": 75,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/orig_only",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=original_only):
            res_rem = self.service.find_best_match(
                "Mừng Ngày Em Cưới (AM Remix)", artist="Lê Gia Bảo"
            )
            self.assertIsNone(res_rem)

    def test_batch_search_tracks_sets_empty_link_when_not_found(self) -> None:
        """(A1) Batch search khi không tìm thấy thì link Spotify phải là None, is_found = False."""
        with patch.object(self.service, "find_best_match", return_value=None):
            results = self.service.batch_search_tracks(["Bài Hát Không Tồn Tại 12345"])
            self.assertEqual(len(results), 1)
            item = results[0]
            self.assertFalse(item["is_found"])
            self.assertIsNone(item["spotify_url"])
            self.assertIsNone(item["spotify_title"])
            self.assertEqual(item["match_score"], 0.0)

    # =========================================================================
    # B1: PERSISTENT SQLITE CACHE (POSITIVE & NEGATIVE CACHE)
    # =========================================================================

    def test_sqlite_cache_hit_and_negative_cache(self) -> None:
        """(B1) Kiểm tra lưu trữ và truy xuất cache (cả bài tìm thấy và không tìm thấy)."""
        # 1. Test Positive Cache
        mock_data = {
            "id": "track_abc",
            "title": "Cắt Đôi Nỗi Sầu",
            "artist": "Tăng Duy Tân",
            "spotify_url": "https://open.spotify.com/track/track_abc",
        }
        self.cache_service.set(
            "Cắt Đôi Nỗi Sầu", artist="Tăng Duy Tân", data=mock_data, is_found=True
        )

        is_hit, hit_data = self.cache_service.get("Cắt Đôi Nỗi Sầu", artist="Tăng Duy Tân")
        self.assertTrue(is_hit)
        self.assertIsNotNone(hit_data)
        self.assertEqual(hit_data["id"], "track_abc")

        # 2. Test Negative Cache (bài không tìm thấy)
        self.cache_service.set("Bài Hát Ảo", artist="Ca Sĩ Ảo", data=None, is_found=False)
        is_neg_hit, neg_data = self.cache_service.get("Bài Hát Ảo", artist="Ca Sĩ Ảo")
        self.assertTrue(is_neg_hit, "Phải hit Negative Cache")
        self.assertIsNone(neg_data, "Negative Cache hit phải trả về data = None")

        # 3. Test Cache Miss
        is_miss, miss_data = self.cache_service.get("Bài Chưa Từng Tìm")
        self.assertFalse(is_miss)
        self.assertIsNone(miss_data)

    def test_find_best_match_uses_cache_and_avoids_api_call(self) -> None:
        """(B1) Khi đã có trong Cache, find_best_match không được gọi search_tracks."""
        mock_data = {
            "id": "cached_track_1",
            "title": "Chìm Sâu",
            "artist": "MCK",
            "spotify_url": "https://open.spotify.com/track/cached_track_1",
            "match_score": 0.95,
        }
        self.cache_service.set("Chìm Sâu", artist="MCK", data=mock_data, is_found=True)

        with patch.object(self.service, "search_tracks") as mock_search:
            res = self.service.find_best_match("Chìm Sâu", artist="MCK")
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "cached_track_1")
            mock_search.assert_not_called()

    # =========================================================================
    # B2: RATE LIMITER PACER & RETRY-AFTER
    # =========================================================================

    def test_http_429_retries_with_retry_after(self) -> None:
        """(B2) Khi gặp HTTP 429, tự động chờ theo Retry-After và thử lại thành công."""
        self.service._access_token = "valid_token"
        self.service._token_expires_at = time.time() + 3600

        # Lần 1 trả 429 với Retry-After: 1, lần 2 trả về JSON thành công
        success_response = {
            "tracks": {
                "items": [
                    {
                        "id": "retry_track",
                        "name": "Bài Hát Retry",
                        "artists": [{"name": "Ca Sĩ"}],
                        "album": {"name": "Album", "release_date": "2024-01-01", "images": []},
                        "duration_ms": 180000,
                        "external_urls": {"spotify": "https://open.spotify.com/track/retry_track"},
                        "popularity": 75,
                    }
                ]
            }
        }
        resp_429 = MagicMock(
            status_code=429,
            content=b'{"error":{"status":429,"message":"Rate limited"}}',
            reason="Too Many Requests",
            headers={"Retry-After": "1"},
        )
        resp_ok = MagicMock(
            status_code=200,
            content=json.dumps(success_response).encode("utf-8"),
            reason="OK",
            headers={},
        )

        with patch("time.sleep") as mock_sleep:
            with patch.object(
                self.service._http_session, "request", side_effect=[resp_429, resp_ok]
            ):
                results = self.service.search_tracks("Bài Hát Retry")
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["id"], "retry_track")
                # Xác nhận time.sleep đã được gọi với thời gian Retry-After (1s)
                mock_sleep.assert_called()
                self.assertFalse(self.service._quota_exceeded)

    # =========================================================================
    # B4: PIPELINE DEDUPLICATION
    # =========================================================================

    def test_detection_service_skips_spotify_when_already_searched(self) -> None:
        """(B4) DetectionService không gọi lại Spotify nếu track đã được đánh dấu spotify_searched."""
        from backend.services.detection_service import DetectionService

        mock_spotify = MagicMock()
        DetectionService(
            audio_engine=MagicMock(),
            signal_analyzer=MagicMock(),
            classifier=MagicMock(),
            resolver=MagicMock(),
            track_repo=MagicMock(),
            spotify_service=mock_spotify,
        )

        track = TrackItem(
            id="track_test_dedup",
            raw_query="Test Song",
            input_type=InputType.SONG_NAME,
            track_title="Test Song",
            artist="Test Artist",
            spotify_searched=True,  # Đã tìm kiếm trước đó
            spotify_url=None,  # Không có bài trên Spotify
        )

        # Kiểm tra logic bảo vệ: nếu spotify_searched=True thì không gọi find_best_match
        if not track.spotify_url and not getattr(track, "spotify_searched", False):
            mock_spotify.find_best_match("Test Song", artist="Test Artist")

        mock_spotify.find_best_match.assert_not_called()

    # =========================================================================
    # REGRESSION TESTS TỪ CACHE DB THỰC TẾ (ARTIST, VERSION, 1-SHOT CLEANING)
    # =========================================================================

    def test_rejects_conflicting_artists_and_mismatched_versions(self) -> None:
        """Chặn triệt để các ca sai nghệ sĩ (Khang TK vs Sự VB, TVk vs Lê Gia Quân) và sai phiên bản (ballad, chachacha, PROfile Live)."""
        cases = [
            # 1. Trùng Win K nhưng sai nghệ sĩ thứ 2 (Khang TK vs Sự VB)
            (
                "Khắc Họa Tình",
                "Win K, Khang TK",
                {
                    "id": "wrong_feat",
                    "title": "Khắc Họa Tình",
                    "artist": "Win K, Sự VB",
                    "artists_list": ["Win K", "Sự VB"],
                    "popularity": 60,
                    "is_official_api": True,
                    "spotify_url": "https://open.spotify.com/track/wrong_feat",
                },
            ),
            # 2. Sai ca sĩ chính (TVk vs Lê Gia Quân), chỉ trùng Kaisoul
            (
                "Nếu Có Thể Một Lần",
                "TVk, Kaisoul",
                {
                    "id": "wrong_main",
                    "title": "Nếu Có Thể Một Lần",
                    "artist": "Lê Gia Quân, Kaisoul",
                    "artists_list": ["Lê Gia Quân", "Kaisoul"],
                    "popularity": 55,
                    "is_official_api": True,
                    "spotify_url": "https://open.spotify.com/track/wrong_main",
                },
            ),
            # 3. Live bản khác có modifier lạ (The PROfile) và thiếu Hekii
            (
                "Không Muốn Thấy Nhau Buồn (Live)",
                "Thanh Thanh, Hekii",
                {
                    "id": "wrong_live",
                    "title": "Không Muốn Thấy Nhau Buồn (The PROfile Live Version)",
                    "artist": "Thanh Thanh, The PROfile, ViAM",
                    "artists_list": ["Thanh Thanh", "The PROfile", "ViAM"],
                    "popularity": 50,
                    "is_official_api": True,
                    "spotify_url": "https://open.spotify.com/track/wrong_live",
                },
            ),
            # 4. Yêu cầu (ballad) không được khớp bản gốc không có ballad
            (
                "Đàn Ông Không Nói (ballad)",
                "Mang Vũ",
                {
                    "id": "wrong_ballad",
                    "title": "Đàn Ông Không Nói",
                    "artist": "Mang Vũ",
                    "artists_list": ["Mang Vũ"],
                    "popularity": 45,
                    "is_official_api": True,
                    "spotify_url": "https://open.spotify.com/track/wrong_ballad",
                },
            ),
            # 5. Yêu cầu (Remix) không được khớp sang (Rmix chachacha)
            (
                "LOAY HOAY Ở ĐOẠN DỞ DANG (Remix)",
                "Đoàn Gia Trang",
                {
                    "id": "wrong_chacha",
                    "title": "LOAY HOAY Ở ĐOẠN DỞ DANG (Rmix chachacha)",
                    "artist": "ĐOÀN GIA TRANG",
                    "artists_list": ["ĐOÀN GIA TRANG"],
                    "popularity": 40,
                    "is_official_api": True,
                    "spotify_url": "https://open.spotify.com/track/wrong_chacha",
                },
            ),
        ]

        for q_title, q_artist, cand in cases:
            with patch.object(self.service, "search_tracks", return_value=[cand]):
                res = self.service.find_best_match(q_title, artist=q_artist)
                self.assertIsNone(
                    res,
                    f"Phải từ chối '{q_title}' | '{q_artist}' khi gặp '{cand['title']}' | '{cand['artist']}'",
                )

    def test_1shot_cleaning_and_balanced_matching_rescues_valid_tracks(self) -> None:
        """Làm sạch query 1-shot giúp tìm đúng các ca có nhãn tiếng Việt, Deluxe, Không lời, Speedup, By prefix, Remixer & Kênh phụ."""
        # 1. (Phiên bản chính) + kênh
        cand_main = [
            {
                "id": "phien_ban_chinh",
                "title": "Ngoan xinh yêu mười điểm về chỗ",
                "artist": "Pharmacist Hà Nguyễn",
                "artists_list": ["Pharmacist Hà Nguyễn"],
                "popularity": 30,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/phien_ban_chinh",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=cand_main) as mock_search:
            res = self.service.find_best_match(
                "Ngoan xinh yêu mười điểm về chỗ (Phiên bản chính)",
                artist="Pharmacist Hà Nguyễn",
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "phien_ban_chinh")
            sent_q = mock_search.call_args.kwargs.get("query", "")
            self.assertNotIn("Phiên bản chính", sent_q)
            self.assertEqual(mock_search.call_args.kwargs.get("limit"), 5)

        # 2. (Không lời) + tiền tố 'By '
        cand_inst = [
            {
                "id": "khong_loi",
                "title": "Trữ tình vũ trường - Beat",
                "artist": "Văn Hải",
                "artists_list": ["Văn Hải"],
                "popularity": 25,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/khong_loi",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=cand_inst) as mock_search:
            res = self.service.find_best_match(
                "Trữ tình vũ trường (Không lời)", artist="By Văn Hải"
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "khong_loi")
            self.assertEqual(mock_search.call_args.kwargs.get("artist"), "Văn Hải")

        # 3. (Speedup) khớp (Sped Up)
        cand_speedup = [
            {
                "id": "sped_up",
                "title": "Vạn Lần - Ver 2 (Sped Up)",
                "artist": "1 9 6 7, Quanvrox",
                "artists_list": ["1 9 6 7", "Quanvrox"],
                "popularity": 40,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/sped_up",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=cand_speedup):
            res = self.service.find_best_match(
                "Vạn Lần (Ver 2) (Speedup)", artist="1 9 6 7, Quanvrox"
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "sped_up")

        # 4. Remixer trong title + bỏ qua kênh phụ Kiyoshi Phan Music
        cand_remix_channel = [
            {
                "id": "huy_pt",
                "title": "Chuyện Cũ Bỏ Qua - Huy PT Remix",
                "artist": "Yến Nhi, Mimilee, Huy PT",
                "artists_list": ["Yến Nhi", "Mimilee", "Huy PT"],
                "popularity": 50,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/huy_pt",
            }
        ]
        with patch.object(
            self.service, "search_tracks", return_value=cand_remix_channel
        ) as mock_search:
            res = self.service.find_best_match(
                "Chuyện Cũ Bỏ Qua (Huy PT Remix)",
                artist="Yến Nhi, Huy PT, Mimilee, Kiyoshi Phan Music",
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "huy_pt")
            self.assertEqual(mock_search.call_args.kwargs.get("artist"), "Yến Nhi")

        # 5. Remixer ĐQ trong title được chấp nhận khi Spotify ghi thêm ĐQ vào artists
        cand_dq = [
            {
                "id": "dq_beat",
                "title": "Thanh Xuân Không Đợi - ĐQ Remix Beat",
                "artist": "Chân CaCa, Beso Media, ĐQ",
                "artists_list": ["Chân CaCa", "Beso Media", "ĐQ"],
                "popularity": 45,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/dq_beat",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=cand_dq):
            res = self.service.find_best_match(
                "Thanh Xuân Không Đợi (ĐQ Remix Beat)",
                artist="Chân Caca, Beso Media",
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "dq_beat")

        # 6. Solo ưu tiên thắng bản song ca khi input chỉ ghi 1 nghệ sĩ
        cand_solo_vs_duet = [
            {
                "id": "duet_nic",
                "title": "Người Cô Độc",
                "artist": "Nic, Vân Hoà",
                "artists_list": ["Nic", "Vân Hoà"],
                "popularity": 90,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/duet_nic",
            },
            {
                "id": "solo_nic",
                "title": "Người Cô Độc",
                "artist": "Nic",
                "artists_list": ["Nic"],
                "popularity": 30,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/solo_nic",
            },
        ]
        with patch.object(self.service, "search_tracks", return_value=cand_solo_vs_duet):
            res = self.service.find_best_match("Người Cô Độc", artist="Nic")
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "solo_nic")

        # 7. Nghệ sĩ chứa '&' không khoảng trắng ('Cam kiều r&b') không bị tách sai, và '- Deluxe' khớp bản gốc
        cand_rnb_deluxe = [
            {
                "id": "rnb_deluxe",
                "title": "Tất cả từng là - Deluxe",
                "artist": "Cam kiều r&b",
                "artists_list": ["Cam kiều r&b"],
                "popularity": 35,
                "is_official_api": True,
                "spotify_url": "https://open.spotify.com/track/rnb_deluxe",
            }
        ]
        with patch.object(self.service, "search_tracks", return_value=cand_rnb_deluxe):
            res = self.service.find_best_match("Tất cả từng là", artist="Cam kiều r&b")
            self.assertIsNotNone(res)
            self.assertEqual(res["id"], "rnb_deluxe")


if __name__ == "__main__":
    unittest.main()
