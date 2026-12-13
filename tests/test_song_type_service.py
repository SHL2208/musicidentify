"""Unit tests cho SongTypeService (cascaded flow, toggles, cache, Spotify Search Link, evaluation)."""

from __future__ import annotations

from backend.core.models.song_type import (
    DecisionSource,
    OriginCandidate,
    SongType,
    SongTypeRequestItem,
    build_spotify_search_url,
    map_ground_truth_label,
)
from backend.services.song_type_cache_service import SongTypeCacheService
from backend.services.song_type_llm_classifier import LLMVerdict
from backend.services.song_type_origin_verifier import OriginVerdict
from backend.services.song_type_rule_engine import SongTypeRuleEngine
from backend.services.song_type_service import SongTypeService


class _StubOriginVerifier:
    def __init__(self, mapping: dict[str, OriginVerdict]):
        self.mapping = mapping
        self.calls = 0

    def lookup_candidates(self, core_title: str):
        return []

    def verify(
        self, title: str, artist: str = "", release_date: str | None = None
    ) -> OriginVerdict:
        self.calls += 1
        return self.mapping.get(
            title,
            OriginVerdict(
                song_type=SongType.UNCERTAIN,
                confidence=0.0,
                source=DecisionSource.PUBLIC_CATALOG,
                reasons=["Không tìm thấy"],
            ),
        )


class _StubLLMClassifier:
    def __init__(self, verdicts: dict[int, LLMVerdict] | None = None, fail: bool = False):
        self.verdicts = verdicts or {}
        self.fail = fail
        self.batch_size = 20
        self.calls = 0

    def classify_batch(self, items):
        self.calls += 1
        if self.fail:
            return {}
        out = {}
        for it in items:
            if it.index in self.verdicts:
                out[it.index] = self.verdicts[it.index]
        return out


def test_helpers_spotify_search_url_and_ground_truth_mapping():
    url = build_spotify_search_url("Nàng Thơ", "Hoàng Dũng")
    assert url.startswith("https://open.spotify.com/search/")
    assert "N%C3%A0ng" in url

    assert map_ground_truth_label("Original") == SongType.ORIGINAL
    assert map_ground_truth_label("Remake/Remix") == SongType.REMIX
    assert map_ground_truth_label("Cover") == SongType.COVER
    assert map_ground_truth_label("Live") == SongType.LIVE
    assert map_ground_truth_label(None) is None


def test_song_type_service_cascaded_pipeline_and_cache(tmp_path):
    cache = SongTypeCacheService(db_path=tmp_path / "svc_cache.sqlite")
    rule = SongTypeRuleEngine(catalog_repo=None)
    origin = _StubOriginVerifier(
        {
            "Bài Gốc Rõ": OriginVerdict(
                song_type=SongType.ORIGINAL,
                confidence=0.82,
                source=DecisionSource.ITUNES,
                reasons=["Khớp iTunes sớm nhất"],
                original_artist="Ca Sĩ A",
                original_release_date="2020-01-01",
            ),
            "Bài Hát Tiêu Đề Trơn": OriginVerdict(
                song_type=SongType.COVER,
                confidence=0.72,
                source=DecisionSource.DEEZER,
                reasons=["Rank áp đảo trên Deezer"],
                original_artist="Ca Sĩ Gốc",
                candidates=[
                    OriginCandidate(
                        title="Bài Hát Tiêu Đề Trơn", artist="Ca Sĩ Gốc", provider="deezer"
                    )
                ],
                needs_llm_confirmation=True,
            ),
        }
    )
    llm = _StubLLMClassifier(
        verdicts={
            2: LLMVerdict(
                index=2,
                song_type=SongType.COVER,
                confidence=0.90,
                original_artist="Ca Sĩ Gốc",
                reason_vi="Xác nhận là bản hát lại.",
            )
        }
    )
    svc = SongTypeService(
        rule_engine=rule,
        origin_verifier=origin,
        llm_classifier=llm,
        cache_service=cache,
    )

    items = [
        SongTypeRequestItem(
            index=1, title="Hit (Vinahouse Remix)", artist="DJ", ground_truth="Remake/Remix"
        ),
        SongTypeRequestItem(index=2, title="Bài Gốc Rõ", artist="Ca Sĩ A", ground_truth="Original"),
        SongTypeRequestItem(
            index=3, title="Bài Hát Tiêu Đề Trơn", artist="Ca Sĩ B", ground_truth="Cover"
        ),
        SongTypeRequestItem(
            index=4, title="Đêm Nhạc (Live)", artist="Ca Sĩ C", ground_truth="Live"
        ),
    ]

    results = svc.classify_batch(items, use_public_lookup=True, use_gemini=True)
    assert [r.song_type for r in results] == [
        SongType.REMIX,
        SongType.ORIGINAL,
        SongType.COVER,
        SongType.LIVE,
    ]
    assert all(r.spotify_search_url.startswith("https://open.spotify.com/search/") for r in results)
    assert origin.calls == 2  # Chỉ gọi cho 2 bài không bắt được ở Rule
    assert llm.calls == 1  # Chỉ gọi cho bài Cover nghi vấn

    ev = svc.evaluate(results)
    assert ev is not None
    assert ev["accuracy"] == 1.0
    assert ev["total_evaluated"] == 4

    # Chạy lại lần 2 -> 100% cache hit, không gọi origin/llm thêm
    results2 = svc.classify_batch(items, use_public_lookup=True, use_gemini=True)
    assert all(r.source == DecisionSource.CACHE for r in results2)
    assert origin.calls == 2
    assert llm.calls == 1


def test_song_type_service_rule_only_toggle_marks_needs_review(tmp_path):
    cache = SongTypeCacheService(db_path=tmp_path / "svc_cache_rule.sqlite")
    rule = SongTypeRuleEngine(catalog_repo=None)
    origin = _StubOriginVerifier({})
    llm = _StubLLMClassifier({})
    svc = SongTypeService(rule, origin, llm, cache_service=cache)

    res = svc.classify_single(
        title="Tiêu Đề Trơn Không Rõ",
        artist="Ca Sĩ X",
        use_public_lookup=False,
        use_gemini=False,
    )
    assert res.song_type == SongType.ORIGINAL
    assert res.source == DecisionSource.DEFAULT
    assert res.confidence == 0.5
    assert res.needs_review is True
    assert origin.calls == 0
    assert llm.calls == 0


def test_song_type_service_p2_batch_context_hints_passed_to_llm(tmp_path):
    captured_inputs = []

    class _CapturingLLM:
        batch_size = 10

        def classify_batch(self, items):
            captured_inputs.extend(items)
            return {
                it.index: LLMVerdict(
                    index=it.index,
                    song_type=SongType.COVER,
                    confidence=0.88,
                    reason_vi="Nhận diện qua ngữ cảnh lô.",
                )
                for it in items
            }

    cache = SongTypeCacheService(db_path=tmp_path / "svc_cache_p2.sqlite")
    rule = SongTypeRuleEngine(catalog_repo=None)
    origin = _StubOriginVerifier({})
    llm = _CapturingLLM()
    svc = SongTypeService(rule, origin, llm, cache_service=cache)

    items = [
        SongTypeRequestItem(index=1, title="Hoa Nở Không Màu (Cover)", artist="Cổ Lệ Na"),
        SongTypeRequestItem(index=2, title="Kỳ Vọng Sai Lầm", artist="Cổ Lệ Na"),
        SongTypeRequestItem(index=3, title="Tia Sáng Rơi Xuống Sinh Mệnh", artist="F47"),
        SongTypeRequestItem(index=4, title="Tia Sáng Rơi Xuống Sinh Mệnh", artist="Nita Phạm"),
    ]
    svc.classify_batch(items, use_public_lookup=True, use_gemini=True)

    hints_by_title = {(it.title, it.artist): it.prior_hint for it in captured_inputs}
    assert "album cover" in hints_by_title[("Kỳ Vọng Sai Lầm", "Cổ Lệ Na")].lower()
    assert "2 nghệ sĩ khác nhau" in hints_by_title[("Tia Sáng Rơi Xuống Sinh Mệnh", "F47")]
