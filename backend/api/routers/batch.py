import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.core.container import get_container
from backend.core.models.entities import BatchReport
from backend.core.utils import validate_external_query

from ..schemas.dtos import BatchDetectRequest, BatchJobStatusResponse, StandardResponse

ALLOWED_BATCH_EXTENSIONS = {".txt", ".csv", ".xlsx"}
MAX_BATCH_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_QUERIES = 500
_UPLOAD_CHUNK_SIZE = 64 * 1024

router = APIRouter(prefix="/batch", tags=["Batch"])


def get_batch_controller():
    return get_container().batch_controller


def get_storage_repo():
    return get_container().storage_repository


def get_batch_job_manager():
    return get_container().batch_job_manager


def _validate_batch_queries(queries: list[str]) -> list[str]:
    non_empty = [q.strip() for q in queries if q and q.strip()]
    if not non_empty:
        raise HTTPException(status_code=400, detail="Danh sách queries không được để trống.")
    if len(non_empty) > MAX_BATCH_QUERIES:
        raise HTTPException(
            status_code=400,
            detail=f"Số lượng bài hát vượt quá giới hạn cho phép ({MAX_BATCH_QUERIES}).",
        )
    try:
        for q in non_empty:
            validate_external_query(q)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return non_empty


def _save_validated_upload(file: UploadFile, storage) -> Path:
    file_ext = Path(file.filename or "upload.txt").suffix.lower()
    if file_ext not in ALLOWED_BATCH_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng tệp '{file_ext}' không được hỗ trợ. Chỉ chấp nhận: .txt, .csv, .xlsx.",
        )

    temp_dir = storage.get_temp_dir()
    saved_path = temp_dir / f"batch_upload_{uuid.uuid4().hex[:8]}{file_ext}"

    try:
        total_written = 0
        with open(saved_path, "wb") as buffer:
            while True:
                chunk = file.file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_BATCH_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Kích thước tệp vượt quá giới hạn tối đa ({MAX_BATCH_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                buffer.write(chunk)
        return saved_path
    except Exception:
        storage.cleanup_file(saved_path)
        raise


def _snapshot_to_dto(snap) -> BatchJobStatusResponse:
    return BatchJobStatusResponse(
        job_id=snap.job_id,
        job_name=snap.job_name,
        status=snap.status.value if hasattr(snap.status, "value") else str(snap.status),
        total_tracks=snap.total_tracks,
        current_index=snap.current_index,
        current_track_title=snap.current_track_title,
        elapsed_sec=round(float(snap.elapsed_sec), 2),
        eta_sec=round(float(snap.eta_sec), 2),
        counts=dict(snap.counts),
        report_file_path=snap.report_file_path,
        error_message=snap.error_message,
    )


@router.post("/queries", response_model=StandardResponse[BatchReport])
def process_queries_batch(request: BatchDetectRequest, controller=Depends(get_batch_controller)):
    """Xử lý danh sách bài hát từ mảng văn bản URL / Tên bài hát."""
    _validate_batch_queries(request.queries)
    return controller.process_queries(request)


@router.post("/upload", response_model=StandardResponse[BatchReport])
def upload_and_process_batch_file(
    file: UploadFile = File(...),
    model_override: str | None = None,
    enable_spotify: bool = True,
    controller=Depends(get_batch_controller),
    storage=Depends(get_storage_repo),
):
    """Tải lên file danh sách (.txt, .csv, .xlsx) để quét tự động (chạy trên threadpool)."""
    saved_path = _save_validated_upload(file, storage)
    try:
        return controller.process_file(
            saved_path, model_override=model_override, enable_spotify=enable_spotify
        )
    finally:
        storage.cleanup_file(saved_path)


@router.post(
    "/jobs/queries",
    status_code=202,
    response_model=StandardResponse[BatchJobStatusResponse],
)
def enqueue_queries_batch_job(
    request: BatchDetectRequest,
    job_manager=Depends(get_batch_job_manager),
):
    """Đưa danh sách bài hát vào hàng đợi chạy ngầm (chống HTTP timeout, trả về job_id)."""
    clean_queries = _validate_batch_queries(request.queries)
    _, msg, job = job_manager.enqueue_job(
        queries=clean_queries,
        scan_mode=request.scan_mode,
        model_override=request.model_override,
        language=request.language or "vi",
        enable_spotify=request.enable_spotify,
    )
    return StandardResponse[BatchJobStatusResponse](
        success=True,
        message=msg,
        data=_snapshot_to_dto(job.get_snapshot()),
    )


@router.post(
    "/jobs/upload",
    status_code=202,
    response_model=StandardResponse[BatchJobStatusResponse],
)
def enqueue_upload_batch_job(
    file: UploadFile = File(...),
    model_override: str | None = None,
    scan_mode: str = "smart",
    language: str = "vi",
    enable_spotify: bool = True,
    job_manager=Depends(get_batch_job_manager),
    storage=Depends(get_storage_repo),
):
    """Tải lên tệp (.txt, .csv, .xlsx) và đưa vào hàng đợi chạy ngầm (trả về job_id)."""
    saved_path = _save_validated_upload(file, storage)
    _, msg, job = job_manager.enqueue_job(
        file_path=saved_path,
        job_name=file.filename or saved_path.name,
        scan_mode=scan_mode,
        model_override=model_override,
        language=language,
        enable_spotify=enable_spotify,
    )
    return StandardResponse[BatchJobStatusResponse](
        success=True,
        message=msg,
        data=_snapshot_to_dto(job.get_snapshot()),
    )


@router.get("/jobs/{job_id}", response_model=StandardResponse[BatchJobStatusResponse])
def get_batch_job_status(job_id: str, job_manager=Depends(get_batch_job_manager)):
    """Tra cứu trạng thái và tiến độ của tác vụ quét ngầm theo job_id."""
    snap = job_manager.get_job_snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tác vụ '{job_id}'.")
    return StandardResponse[BatchJobStatusResponse](
        success=True,
        message="Đã lấy trạng thái tác vụ",
        data=_snapshot_to_dto(snap),
    )


@router.post("/jobs/{job_id}/stop", response_model=StandardResponse[dict[str, str]])
def stop_batch_job(job_id: str, job_manager=Depends(get_batch_job_manager)):
    """Yêu cầu dừng an toàn tác vụ đang chạy hoặc hủy tác vụ đang chờ theo job_id."""
    stopped = job_manager.stop_job(job_id)
    if not stopped:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy tác vụ đang chạy/chờ với mã '{job_id}'.",
        )
    return StandardResponse[dict[str, str]](
        success=True,
        message=f"Đã gửi yêu cầu dừng tác vụ '{job_id}'",
        data={"job_id": job_id, "status": "STOP_REQUESTED"},
    )
