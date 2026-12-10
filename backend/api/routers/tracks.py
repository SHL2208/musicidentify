from fastapi import APIRouter, Depends, HTTPException

from backend.core.config import SPOTIFY_SEARCH_LIMIT
from backend.core.container import get_container
from backend.core.models.entities import DetectionResult, TrackItem
from backend.core.utils import validate_external_query

from ..schemas.dtos import StandardResponse, TrackCorrectionRequest, TrackDetectRequest

router = APIRouter(prefix="/tracks", tags=["Tracks"])


def get_track_controller():
    return get_container().track_controller


@router.post("/detect", response_model=StandardResponse[DetectionResult])
def detect_single_track(request: TrackDetectRequest, controller=Depends(get_track_controller)):
    """Giám định một bài hát từ URL, Tên bài, hoặc Đường dẫn file."""
    try:
        validate_external_query(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return controller.detect_track(request)


@router.get("/resolve", response_model=StandardResponse[TrackItem])
def resolve_track_metadata(query: str, controller=Depends(get_track_controller)):
    """Tìm kiếm và phân giải siêu dữ liệu bài hát."""
    try:
        validate_external_query(query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return controller.resolve_track_info(query)


@router.post("/correct", response_model=StandardResponse[DetectionResult])
def correct_track_verdict(
    request: TrackCorrectionRequest, controller=Depends(get_track_controller)
):
    """Đính chính phán quyết AI/Human theo xác nhận của chuyên gia/người dùng."""
    return controller.correct_track_verdict(request)


@router.get("/spotify/search")
def search_spotify_tracks(
    query: str,
    artist: str = "",
    limit: int = SPOTIFY_SEARCH_LIMIT,
    controller=Depends(get_track_controller),
):
    """Tìm kiếm danh sách bài hát trên Spotify theo tên bài hoặc ca sĩ."""
    return controller.search_spotify(query=query, artist=artist, limit=limit)

