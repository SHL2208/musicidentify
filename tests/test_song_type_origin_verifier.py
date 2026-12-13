"""Unit tests cho Tầng 2: PublicOriginVerifier (Deezer + iTunes, 0% Spotify API quota)."""

from __future__ import annotations

import urllib.error

from backend.core.models.song_type import DecisionSource, SongType
from backend.services.song_type_cache_service import SongTypeCacheService
from backend.services.song_type_origin_verifier import PublicOriginVerifier, extract_core_title


def test_extract_core_title_strips_brackets_and_feat():
    assert extract_core_title("Cắt Đôi Nỗi Sầu (Official MV) feat. Drum7") == "Cắt Đôi Nỗi Sầu"
    assert extract_core_title("Nàng Thơ [Acoustic] - Hoàng Dũng") == "Nàng Thơ"


def test_origin_verifier_matches_earliest_original(tmp_path):
    cache = SongTypeCacheService(db_path=tmp_path / "st_cache.sqlite")
    calls: list[str] = []

    def fake_get(url: str):
        calls.append(url)
        if "api.deezer.com" in url:
            return {
                "data": [
                    {
                        "title": "Nàng Thơ",
                        "artist": {"name": "Hoàng Dũng"},
                        "album": {"title": "25"},
                        "rank": 80000,
                        "link": "https://www.deezer.com/track/1",
                    },
                    {
                        "title": "Nàng Thơ",
                        "artist": {"name": "Ca Sĩ Cover B"},
                        "album": {"title": "Single"},
                        "rank": 40000,
                        "link": "https://www.deezer.com/track/2",
                    },
                ]
            }
        if "itunes.apple.com" in url:
            return {
                "results": [
                    {
                        "trackName": "Nàng Thơ",
                        "artistName": "Hoàng Dũng",
                        "collectionName": "25",
                        "releaseDate": "2020-07-31T12:00:00Z",
                        "trackViewUrl": "https://music.apple.com/vn/album/1",
                    },
                    {
                        "trackName": "Nàng Thơ",
                        "artistName": "Ca Sĩ Cover B",
                        "collectionName": "Single",
                        "releaseDate": "2023-01-10T12:00:00Z",
                        "trackViewUrl": "https://music.apple.com/vn/album/2",
                    },
                ]
            }
        return {}

    verifier = PublicOriginVerifier(
        cache_service=cache,
        deezer_max_cps=100.0,
        itunes_max_cps=100.0,
        http_getter=fake_get,
    )

    v_orig = verifier.verify("Nàng Thơ", "Hoàng Dũng")
    assert v_orig.song_type == SongType.ORIGINAL
    assert v_orig.confidence >= 0.75
    assert v_orig.original_artist == "Hoàng Dũng"

    # Lần 2 với ca sĩ khác cùng tên bài -> đọc từ origin_lookup_cache (0 HTTP call mới!)
    calls_before = len(calls)
    v_cov = verifier.verify("Nàng Thơ", "Ca Sĩ Cover B")
    assert len(calls) == calls_before
    assert v_cov.song_type == SongType.UNCERTAIN
    assert v_cov.needs_llm_confirmation is True


def test_accent_aware_similarity_and_release_date_guard(tmp_path):
    from backend.services.song_type_origin_verifier import _title_similarity

    # Không ghép nhầm hai từ tiếng Việt khác dấu/khác nghĩa
    assert _title_similarity("Thành-Thân", "Thanh Thản") < 0.88

    cache = SongTypeCacheService(db_path=tmp_path / "st_cache_guard.sqlite")

    def fake_get(url: str):
        if "api.deezer.com" in url:
            return {"data": []}
        if "itunes.apple.com" in url:
            return {
                "results": [
                    {
                        "trackName": "Cõi Nợ Trần Ai",
                        "artistName": "Đông Đào",
                        "releaseDate": "2026-11-11T00:00:00Z",
                        "trackViewUrl": "https://music.apple.com/vn/album/1",
                    }
                ]
            }
        return {}

    verifier = PublicOriginVerifier(
        cache_service=cache,
        deezer_max_cps=100.0,
        itunes_max_cps=100.0,
        http_getter=fake_get,
    )
    v = verifier.verify("Cõi Nợ Trần Ai", "Kha Mộc Lan", release_date="2026-10-06")
    assert v.song_type == SongType.UNCERTAIN
    assert "muộn hơn" not in " ".join(v.reasons).lower()
    assert not any("2026-11-11" in r and "sớm hơn" in r for r in v.reasons)


def test_channel_artist_and_medley_skip_auto_original(tmp_path):
    cache = SongTypeCacheService(db_path=tmp_path / "st_cache_ch.sqlite")

    def fake_get(url: str):
        if "api.deezer.com" in url:
            return {
                "data": [
                    {
                        "title": "Bức Họa Ba Người",
                        "artist": {"name": "Lâm Tuấn, V2T Media"},
                        "rank": 100000,
                        "link": "https://www.deezer.com/track/1",
                    }
                ]
            }
        return {"results": []}

    verifier = PublicOriginVerifier(
        cache_service=cache,
        deezer_max_cps=100.0,
        itunes_max_cps=100.0,
        http_getter=fake_get,
    )
    # Nghệ sĩ có chữ 'Media' -> không được tự chốt ORIGINAL ở Tầng 2
    v_ch = verifier.verify("Bức Họa Ba Người", "Lâm Tuấn, V2T Media")
    assert v_ch.song_type == SongType.UNCERTAIN
    assert v_ch.needs_llm_confirmation is True

    # Tiêu đề Liên khúc dù khớp nghệ sĩ -> không tự chốt ORIGINAL ở Tầng 2
    v_lk = verifier.verify("Lk Bức Họa Ba Người", "Lâm Tuấn")
    assert v_lk.song_type == SongType.UNCERTAIN
    assert v_lk.needs_llm_confirmation is True


def test_origin_verifier_deezer_rank_fallback_and_itunes_circuit_breaker(tmp_path):
    cache = SongTypeCacheService(db_path=tmp_path / "st_cache2.sqlite")
    itunes_calls = 0

    def fake_get(url: str):
        nonlocal itunes_calls
        if "itunes.apple.com" in url:
            itunes_calls += 1
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)  # type: ignore[arg-type]
        if "api.deezer.com" in url:
            if "Waiting" in url:
                return {
                    "data": [
                        {
                            "title": "Waiting For You",
                            "artist": {"name": "MONO"},
                            "rank": 600000,
                            "link": "https://www.deezer.com/track/99",
                        },
                        {
                            "title": "Waiting For You",
                            "artist": {"name": "Indie Singer"},
                            "rank": 50000,
                            "link": "https://www.deezer.com/track/100",
                        },
                    ]
                }
            return {"data": []}
        return {}

    verifier = PublicOriginVerifier(
        cache_service=cache,
        deezer_max_cps=100.0,
        itunes_max_cps=100.0,
        http_getter=fake_get,
    )

    # Deezer rank áp đảo của nghệ sĩ khác -> đẩy sang UNCERTAIN để Gemini xác nhận, không gọi iTunes
    v_cov = verifier.verify("Waiting For You", "Indie Singer")
    assert v_cov.song_type == SongType.UNCERTAIN
    assert v_cov.needs_llm_confirmation is True
    assert v_cov.source == DecisionSource.DEEZER
    assert itunes_calls == 0

    # Khi Deezer rỗng -> gọi iTunes, gặp 429 -> bật circuit-breaker
    verifier.verify("Unknown Track 1", "Artist Z")
    assert verifier._is_itunes_in_cooldown() is True

    prev_itunes_calls = itunes_calls
    verifier.verify("Unknown Track 2", "Artist Z")
    assert itunes_calls == prev_itunes_calls


def test_p1_no_early_exit_original_for_recent_single_or_variant_bracket(tmp_path):
    cache = SongTypeCacheService(db_path=tmp_path / "st_cache_p1.sqlite")
    itunes_calls = 0

    def fake_get(url: str):
        nonlocal itunes_calls
        if "api.deezer.com" in url:
            return {
                "data": [
                    {
                        "title": "Kỳ Vọng Sai Lầm",
                        "artist": {"name": "Cổ Lệ Na"},
                        "rank": 12000,
                        "link": "https://www.deezer.com/track/555",
                    }
                ]
            }
        if "itunes.apple.com" in url:
            itunes_calls += 1
            return {
                "results": [
                    {
                        "trackName": "Kỳ Vọng Sai Lầm",
                        "artistName": "Cổ Lệ Na",
                        "releaseDate": "2026-12-01T00:00:00Z",
                        "trackViewUrl": "https://music.apple.com/vn/album/555",
                    }
                ]
            }
        return {}

    verifier = PublicOriginVerifier(
        cache_service=cache,
        deezer_max_cps=100.0,
        itunes_max_cps=100.0,
        http_getter=fake_get,
    )

    # Single recent self-release với rank thấp -> phải gọi iTunes và đẩy sang Gemini thay vì chốt ORIGINAL
    v_recent = verifier.verify("Kỳ Vọng Sai Lầm", "Cổ Lệ Na", release_date="2026-12-02")
    assert itunes_calls == 1
    assert v_recent.song_type == SongType.UNCERTAIN
    assert v_recent.needs_llm_confirmation is True

    # Tiêu đề có ngoặc variant lạ -> không được tự chốt ORIGINAL ở Tầng 2
    v_var = verifier.verify("Kỳ Vọng Sai Lầm (Acoustic Ballad)", "Cổ Lệ Na")
    assert v_var.song_type == SongType.UNCERTAIN
    assert v_var.needs_llm_confirmation is True
