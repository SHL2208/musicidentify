from typing import Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class StandardResponse(BaseModel, Generic[T]):
    success: bool = True
    message: str = "Success"
    data: T | None = None
    error: str | None = None


class TrackDetectRequest(BaseModel):
    query: str = Field(description="URL bài hát, tên bài hát, hoặc đường dẫn file âm thanh")
    track_id: str | None = Field(
        default=None, description="ID bài hát đã có trong CSDL để cập nhật đè khi quét lại"
    )
    model_override: str | None = Field(
        default=None, description="Mô hình Gemini chỉ định (nếu muốn ghi đè)"
    )
    force_rescan: bool = Field(
        default=False, description="Bỏ qua cache và buộc phân tích lại từ đầu"
    )
    language: str | None = Field(
        default="vi", description="Ngôn ngữ cho kết quả luận cứ ('vi' hoặc 'en')"
    )
    enable_spotify: bool = Field(
        default=True,
        description="Bật/tắt tra cứu và đối soát siêu dữ liệu Spotify trong quá trình thẩm định",
    )


class BatchDetectRequest(BaseModel):
    queries: list[str] = Field(description="Danh sách link URL hoặc tên bài hát cần quét")
    model_override: str | None = Field(default=None, description="Mô hình Gemini chỉ định")
    scan_mode: str = Field(
        default="smart",
        description="Chế độ quét: 'smart' (bỏ qua bài có sẵn), 'force_all' (quét lại toàn bộ), 'retry_errors' (chỉ quét lỗi)",
    )
    language: str | None = Field(
        default="vi", description="Ngôn ngữ cho kết quả luận cứ ('vi' hoặc 'en')"
    )
    enable_spotify: bool = Field(
        default=True,
        description="Bật/tắt tra cứu và đối soát siêu dữ liệu Spotify khi quét hàng loạt",
    )


class TrackCorrectionRequest(BaseModel):
    track_id: str = Field(description="ID bài hát cần đính chính")
    is_ai: bool = Field(description="True nếu là AI, False nếu là Người thật")
    verdict_type: str = Field(
        description="Nhãn VerdictType (CONFIRMED_HUMAN, AI_GENERATED, HYBRID_AI)"
    )
    verdict_label: str = Field(description="Nhãn hiển thị trực quan")
    note: str | None = Field(default=None, description="Lý do hoặc ghi chú đính chính")


class ExportReportRequest(BaseModel):
    format: str = Field(default="xlsx", description="Định dạng xuất báo cáo: 'xlsx' hoặc 'csv'")


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    ffmpeg_available: bool
    configured_api_keys_count: int
    default_model: str


class BatchJobStatusResponse(BaseModel):
    job_id: str
    job_name: str
    status: str
    total_tracks: int = 0
    current_index: int = 0
    current_track_title: str = ""
    elapsed_sec: float = 0.0
    eta_sec: float = 0.0
    counts: dict[str, int] = Field(default_factory=dict)
    report_file_path: str | None = None
    error_message: str | None = None


class SongTypeClassifyRequest(BaseModel):
    title: str = Field(min_length=1, description="Tên bài hát cần phân loại Song Type")
    artist: str = Field(default="", description="Tên nghệ sĩ (nếu có)")
    use_public_lookup: bool = Field(default=True, description="Tra cứu Deezer/iTunes công khai")
    use_gemini: bool = Field(default=True, description="Sử dụng Gemini khi cần")
    bypass_cache: bool = Field(default=False, description="Bỏ qua SQLite cache")
