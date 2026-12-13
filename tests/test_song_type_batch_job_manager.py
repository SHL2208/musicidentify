"""Unit tests cho SongTypeBatchJobManager (submit, snapshot, stop, TTL cleanup)."""

from __future__ import annotations

import time

from backend.core.models.song_type import SongType, SongTypeRequestItem
from backend.services.song_type_batch_job_manager import (
    SongTypeBatchJobManager,
    SongTypeJobStatus,
)
from backend.services.song_type_llm_classifier import SongTypeLLMClassifier
from backend.services.song_type_origin_verifier import PublicOriginVerifier
from backend.services.song_type_rule_engine import SongTypeRuleEngine
from backend.services.song_type_service import SongTypeService


def _make_service() -> SongTypeService:
    return SongTypeService(
        rule_engine=SongTypeRuleEngine(catalog_repo=None),
        origin_verifier=PublicOriginVerifier(http_getter=lambda url: {}),
        llm_classifier=SongTypeLLMClassifier(api_keys=[]),
        cache_service=None,
    )


def test_batch_job_manager_lifecycle_and_ttl():
    mgr = SongTypeBatchJobManager(song_type_service=_make_service(), job_ttl_seconds=1.0)
    items = [
        SongTypeRequestItem(
            index=1, title="Song A (Remix)", artist="DJ", ground_truth="Remake/Remix"
        ),
        SongTypeRequestItem(index=2, title="Song B (Cover)", artist="Singer", ground_truth="Cover"),
        SongTypeRequestItem(index=3, title="Song C (Live)", artist="Band", ground_truth="Live"),
    ]
    job_id = mgr.submit_job(items=items, use_public_lookup=False, use_gemini=False)
    assert job_id

    snap = None
    for _ in range(50):
        snap = mgr.get_snapshot(job_id)
        if snap and snap.status in (SongTypeJobStatus.COMPLETED, SongTypeJobStatus.FAILED):
            break
        time.sleep(0.05)

    assert snap is not None
    assert snap.status == SongTypeJobStatus.COMPLETED
    assert snap.completed_tracks == 3
    assert snap.counts_by_type["REMIX"] == 1
    assert snap.counts_by_type["COVER"] == 1
    assert snap.counts_by_type["LIVE"] == 1
    assert snap.evaluation is not None
    assert snap.evaluation["accuracy"] == 1.0

    # Kiểm tra TTL cleanup
    removed = mgr.cleanup_expired_jobs(now=time.time() + 10.0)
    assert removed == 1
    assert mgr.get_snapshot(job_id) is None


def test_batch_job_manager_stop_request():
    class _SlowService(SongTypeService):
        def classify_batch(self, items, **kwargs):
            stop_check = kwargs.get("stop_check")
            on_progress = kwargs.get("on_progress")
            out = []
            for idx, it in enumerate(items, start=1):
                if stop_check and stop_check():
                    break
                time.sleep(0.05)
                res_list = SongTypeService.classify_batch(
                    self, [it], use_public_lookup=False, use_gemini=False
                )
                res = res_list[0]
                out.append(res)
                if on_progress:
                    on_progress("RULE", idx, len(items), res)
            return out

    svc = _SlowService(
        rule_engine=SongTypeRuleEngine(catalog_repo=None),
        origin_verifier=PublicOriginVerifier(http_getter=lambda url: {}),
        llm_classifier=SongTypeLLMClassifier(api_keys=[]),
        cache_service=None,
    )
    mgr = SongTypeBatchJobManager(song_type_service=svc)
    items = [
        SongTypeRequestItem(index=i, title=f"Track {i} (Cover)", artist="A") for i in range(1, 20)
    ]
    job_id = mgr.submit_job(items=items, use_public_lookup=False, use_gemini=False)
    time.sleep(0.12)
    assert mgr.stop_job(job_id) is True

    snap = None
    for _ in range(50):
        snap = mgr.get_snapshot(job_id)
        if snap and snap.status == SongTypeJobStatus.STOPPED:
            break
        time.sleep(0.05)

    assert snap is not None
    assert snap.status == SongTypeJobStatus.STOPPED
    assert snap.completed_tracks < len(items)
    assert all(r.song_type == SongType.COVER for r in snap.results)
