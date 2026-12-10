import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..core.config import DEFAULT_GEMINI_MODEL, GEMINI_API_KEYS, get_ffmpeg_binary
from ..core.container import get_container
from ..core.exceptions import MusicIdentifyException
from ..core.models.song_type import SongTypeResult
from .routers.batch import router as batch_router
from .routers.reports import router as reports_router
from .routers.tracks import router as tracks_router
from .schemas.dtos import HealthResponse, SongTypeClassifyRequest, StandardResponse

app = FastAPI(
    title="AI Music Detector API",
    description="Enterprise Multi-Tier Forensic Audio Detection API (FAANG Clean Architecture)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware (đọc từ biến môi trường, không kết hợp wildcard '*' với allow_credentials=True)
_raw_cors_origins = os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
_cors_origins = [o.strip() for o in _raw_cors_origins.split(",") if o.strip()]
_allow_credentials = "*" not in _cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global Exception Handler
@app.exception_handler(MusicIdentifyException)
async def custom_exception_handler(request: Request, exc: MusicIdentifyException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "message": exc.message,
            "details": exc.details,
            "error": exc.__class__.__name__,
        },
    )


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Xác thực X-API-Key (opt-in: tự động bật khi biến môi trường API_ACCESS_KEY được cấu hình)."""
    expected = os.getenv("API_ACCESS_KEY", "").strip()
    if expected and not (x_api_key and hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="API Key không hợp lệ hoặc bị thiếu.")


# Include Routers
_api_dependencies = [Depends(verify_api_key)]
app.include_router(tracks_router, prefix="/api/v1", dependencies=_api_dependencies)
app.include_router(batch_router, prefix="/api/v1", dependencies=_api_dependencies)
app.include_router(reports_router, prefix="/api/v1", dependencies=_api_dependencies)


def get_song_type_controller():
    return get_container().song_type_controller


@app.post(
    "/api/v1/song-type/classify",
    response_model=StandardResponse[SongTypeResult],
    dependencies=_api_dependencies,
    tags=["Song Type"],
)
def classify_song_type(
    request: SongTypeClassifyRequest,
    controller=Depends(get_song_type_controller),
):
    """Phân loại Song Type (Original / Remake-Remix / Cover / Live) từ metadata."""
    return controller.classify_single(
        title=request.title,
        artist=request.artist,
        use_public_lookup=request.use_public_lookup,
        use_gemini=request.use_gemini,
        bypass_cache=request.bypass_cache,
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Kiểm tra tình trạng sức khỏe của API server."""
    ffmpeg_exe = get_ffmpeg_binary()
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        ffmpeg_available=bool(ffmpeg_exe and len(ffmpeg_exe) > 0),
        configured_api_keys_count=len(GEMINI_API_KEYS),
        default_model=DEFAULT_GEMINI_MODEL,
    )
