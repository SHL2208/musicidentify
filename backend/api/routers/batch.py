import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.core.container import get_container
from backend.core.models.entities import BatchReport
from backend.core.utils import validate_external_query

from ..schemas.dtos import BatchDetectRequest, StandardResponse

ALLOWED_BATCH_EXTENSIONS = {".txt", ".csv", ".xlsx"}
MAX_BATCH_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_QUERIES = 500
_UPLOAD_CHUNK_SIZE = 64 * 1024

router = APIRouter(prefix="/batch", tags=["Batch"])


def get_batch_controller():
    return get_container().batch_controller


def get_storage_repo():
    return get_container().storage_repository


@router.post("/queries", response_model=StandardResponse[BatchReport])
def process_queries_batch(request: BatchDetectRequest, controller=Depends(get_batch_controller)):
    """Xử lý danh sách bài hát từ mảng văn bản URL / Tên bài hát."""
    non_empty = [q.strip() for q in request.queries if q and q.strip()]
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

        return controller.process_file(
            saved_path, model_override=model_override, enable_spotify=enable_spotify
        )
    finally:
        storage.cleanup_file(saved_path)
