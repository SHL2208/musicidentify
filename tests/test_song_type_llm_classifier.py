"""Unit tests cho Tầng 3: SongTypeLLMClassifier (Gemini text-only batch)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from backend.core.models.song_type import OriginCandidate, SongType
from backend.services.song_type_llm_classifier import LLMTrackInput, SongTypeLLMClassifier


def test_llm_classifier_batch_parsing_and_key_failover():
    attempted_keys: list[str] = []

    def fake_client_factory(key: str):
        attempted_keys.append(key)

        class _FakeModels:
            def generate_content(self, **kwargs):
                if key == "bad-key":
                    raise RuntimeError("429 Quota exceeded")
                payload = {
                    "items": [
                        {
                            "index": 0,
                            "song_type": "COVER",
                            "confidence": 0.91,
                            "original_artist": "Tăng Duy Tân",
                            "reason_vi": "Ca sĩ khác hát lại hit của Tăng Duy Tân.",
                        },
                        {
                            "index": 1,
                            "song_type": "ORIGINAL",
                            "confidence": 0.88,
                            "original_artist": "Sơn Tùng M-TP",
                            "reason_vi": "Tác phẩm chính chủ của Sơn Tùng M-TP.",
                        },
                    ]
                }
                return SimpleNamespace(text=json.dumps(payload, ensure_ascii=False))

        return SimpleNamespace(models=_FakeModels())

    clf = SongTypeLLMClassifier(
        api_keys=["bad-key", "good-key"],
        model_name="gemini-3.5-flash-lite",
        batch_size=20,
        client_factory=fake_client_factory,
    )
    inputs = [
        LLMTrackInput(
            index=0,
            title="Bên Trên Tầng Lầu",
            artist="Ca Sĩ Lạ",
            candidates=[
                OriginCandidate(
                    title="Bên Trên Tầng Lầu",
                    artist="Tăng Duy Tân",
                    release_date="2022-06-10",
                    provider="itunes",
                )
            ],
        ),
        LLMTrackInput(index=1, title="Lạc Trôi", artist="Sơn Tùng M-TP"),
    ]

    res = clf.classify_batch(inputs)
    assert attempted_keys == ["bad-key", "good-key"]
    assert res[0].song_type == SongType.COVER
    assert res[0].original_artist == "Tăng Duy Tân"
    assert res[1].song_type == SongType.ORIGINAL


def test_llm_classifier_graceful_failure_returns_empty():
    def failing_factory(key: str):
        class _FakeModels:
            def generate_content(self, **kwargs):
                raise RuntimeError("Network down")

        return SimpleNamespace(models=_FakeModels())

    clf = SongTypeLLMClassifier(api_keys=["k1"], client_factory=failing_factory)
    res = clf.classify_batch([LLMTrackInput(index=0, title="Test", artist="A")])
    assert res == {}


def test_llm_prompt_includes_genre_remix_and_batch_cover_guidance():
    prompt = SongTypeLLMClassifier._build_prompt(
        [
            LLMTrackInput(
                index=0,
                title="Kỳ Vọng Sai Lầm",
                artist="Cổ Lệ Na",
                prior_hint="Cùng nghệ sĩ này có 1/2 bài khác trong lô đã xác định là COVER",
            )
        ]
    )
    assert "RnB Soul" in prompt
    assert "Rumba" in prompt
    assert "ALBUM COVER" in prompt
