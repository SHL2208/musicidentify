import logging
import re
from pathlib import Path
from typing import Any

from ..core.config import (
    ATTACH_SPECTROGRAM_TO_LLM,
    ENABLE_SPOTIFY_EARLY_EXIT,
    ENABLE_SPOTIFY_SEARCH,
    PRE_AI_CUTOFF_MONTH,
    PRE_AI_CUTOFF_YEAR,
)
from ..core.interfaces.repositories.track_repository_interface import ITrackRepository
from ..core.interfaces.services.audio_engine_interface import IAudioEngine
from ..core.interfaces.services.classifier_interface import IAIClassifier
from ..core.interfaces.services.detection_service_interface import IDetectionService
from ..core.interfaces.services.resolver_interface import IInputResolver
from ..core.interfaces.services.signal_analyzer_interface import ISignalAnalyzer
from ..core.interfaces.services.spotify_service_interface import ISpotifyService
from ..core.models.entities import (
    AcousticMetrics,
    DetectionResult,
    InputType,
    TrackItem,
    VerdictType,
    WorkType,
)
from ..core.utils import call_with_supported_kwargs
from .gemini_classifier_service import is_derivative_or_remix_context
from .work_type_resolver import resolve_work_type_from_metadata

logger = logging.getLogger(__name__)


class DetectionService(IDetectionService):
    """
    Hiện thực nghiệp vụ điều phối nhận diện âm nhạc.
    Tuân thủ interface IDetectionService và kết nối các dịch vụ hoàn toàn thông qua Interface.
    """

    def __init__(
        self,
        audio_engine: IAudioEngine,
        signal_analyzer: ISignalAnalyzer,
        classifier: IAIClassifier,
        resolver: IInputResolver,
        track_repo: ITrackRepository,
        spotify_service: ISpotifyService | None = None,
    ):
        self.audio_engine = audio_engine
        self.signal_analyzer = signal_analyzer
        self.classifier = classifier
        self.resolver = resolver
        self.track_repo = track_repo
        self.spotify_service = spotify_service

    def detect_single(  # pyright: ignore[reportGeneralTypeIssues]
        self,
        track: TrackItem,
        model_override: str | None = None,
        force_rescan: bool = False,
        language: str = "vi",
        enable_spotify: bool = True,
        api_key_override: str | None = None,
    ) -> DetectionResult:
        """Thực hiện toàn bộ quy trình nhận diện 1 bài hát từ A đến Z (hỗ trợ Cache thông minh và Force Re-scan)."""
        # 0a. Kiểm tra kết quả trong CSDL trước nếu không yêu cầu quét lại (Force Re-scan)
        existing_result = self.track_repo.find_result_by_query_or_url(
            query=track.raw_query, resolved_url=track.resolved_url, track_id=track.id
        )
        if not force_rescan:
            if existing_result and existing_result.verdict_type != VerdictType.ERROR:
                if existing_result.acoustic_metrics:
                    m = existing_result.acoustic_metrics
                    if not getattr(m, "modern_ai_vocal_suspect", False):
                        r95 = getattr(m, "spectral_rolloff_95_hz", 20000.0) or 20000.0
                        rig = getattr(m, "pitch_rigidity_ratio", 0.0) or 0.0
                        harm = getattr(m, "harmonic_ratio", 0.0) or 0.0
                        cut = getattr(m, "ultrasonic_cutoff_detected", False) or False
                        m.modern_ai_vocal_suspect = (
                            r95 < 11800.0 and rig >= 0.45 and harm >= 0.80
                        ) or (cut and rig >= 0.50)
                    meta = {
                        "distributor": track.distributor
                        or getattr(existing_result, "distributor", ""),
                        "title": track.track_title or track.raw_query,
                        "artist": track.artist or "",
                    }
                    existing_result = self._apply_cross_validation_safeguard(
                        result=existing_result,
                        track=track,
                        metadata=meta,
                        metrics=m,
                    )
                # Luôn giải mã lại tác phẩm qua metadata/tiêu đề để khắc phục các bản ghi cache cũ từng bị gán nhầm ORIGINAL
                meta_w = {
                    "distributor": track.distributor or getattr(existing_result, "distributor", ""),
                    "title": track.track_title or track.raw_query,
                    "artist": track.artist or "",
                    "song_type": getattr(track, "song_type", None)
                    or getattr(existing_result, "song_type", None),
                }
                raw_w_cached = getattr(existing_result, "work_type", None)
                raw_w_cached_str = (
                    raw_w_cached.value
                    if hasattr(raw_w_cached, "value")
                    else str(raw_w_cached or "UNCERTAIN")
                )
                w_type, w_label, is_cov, orig_a, orig_t = resolve_work_type_from_metadata(
                    title=track.track_title or track.raw_query,
                    artist=track.artist or "",
                    metadata=meta_w,
                    raw_gemini_work_type=raw_w_cached_str,
                )
                existing_result.work_type = w_type
                existing_result.work_label = w_label
                existing_result.is_cover = is_cov
                if not getattr(existing_result, "original_artist", None) and orig_a:
                    existing_result.original_artist = orig_a
                if not getattr(existing_result, "original_song_title", None) and orig_t:
                    existing_result.original_song_title = orig_t
                try:
                    self.track_repo.save_result(existing_result)
                except Exception:  # noqa: BLE001, S110
                    pass
                # Đồng bộ 2 chiều các trường metadata giữa track và existing_result:
                # 1. URL
                if track.resolved_url and not getattr(existing_result, "source_url", None):
                    existing_result.source_url = track.resolved_url
                elif getattr(existing_result, "source_url", None) and not track.resolved_url:
                    track.resolved_url = existing_result.source_url

                # Nếu cả 2 đều chưa có resolved_url, tiến hành phân giải ngay để không bị miss link
                if (
                    not track.resolved_url
                    and not getattr(existing_result, "source_url", None)
                    and track.input_type not in (InputType.LOCAL_FILE,)
                ):
                    try:
                        resolved_cand = call_with_supported_kwargs(
                            self.resolver.resolve_track,
                            track.raw_query,
                            artist=track.artist or "",
                            enable_spotify=enable_spotify,
                        )
                        if resolved_cand and resolved_cand.resolved_url:
                            track.resolved_url = resolved_cand.resolved_url
                            existing_result.source_url = resolved_cand.resolved_url
                            if resolved_cand.duration_sec and not track.duration_sec:
                                track.duration_sec = resolved_cand.duration_sec
                    except Exception:
                        pass

                # 2. Tiêu đề & Ca sĩ
                if track.track_title and (
                    not existing_result.track_title
                    or existing_result.track_title == "N/A"
                    or existing_result.track_title == existing_result.raw_query
                ):
                    existing_result.track_title = track.track_title
                elif (
                    getattr(existing_result, "track_title", None)
                    and existing_result.track_title != "N/A"
                    and not track.track_title
                ):
                    track.track_title = existing_result.track_title

                if getattr(existing_result, "cover_performer", None) and not track.artist:
                    track.artist = existing_result.cover_performer

                # 3. Thời lượng
                if (
                    track.duration_sec is not None
                    and getattr(existing_result, "duration_sec", None) is None
                ):
                    existing_result.duration_sec = track.duration_sec
                elif (
                    getattr(existing_result, "duration_sec", None) is not None
                    and track.duration_sec is None
                ):
                    track.duration_sec = existing_result.duration_sec
                elif (
                    existing_result.acoustic_metrics
                    and existing_result.acoustic_metrics.duration_sec
                    and track.duration_sec is None
                ):
                    track.duration_sec = existing_result.acoustic_metrics.duration_sec
                    existing_result.duration_sec = existing_result.acoustic_metrics.duration_sec

                # 4. Loại tác phẩm (Song Type)
                if track.song_type and not getattr(existing_result, "song_type", None):
                    existing_result.song_type = track.song_type
                elif getattr(existing_result, "song_type", None) and not track.song_type:
                    track.song_type = existing_result.song_type
                elif not getattr(existing_result, "song_type", None) and getattr(
                    existing_result, "work_label", None
                ):
                    existing_result.song_type = existing_result.work_label
                    track.song_type = existing_result.work_label

                # 5. Nhà phân phối
                if track.distributor and not getattr(existing_result, "distributor", None):
                    existing_result.distributor = track.distributor
                elif getattr(existing_result, "distributor", None) and not track.distributor:
                    track.distributor = existing_result.distributor

                # 6. Ngày phát hành
                if track.release_date and not getattr(existing_result, "release_date", None):
                    existing_result.release_date = track.release_date
                elif getattr(existing_result, "release_date", None) and not track.release_date:
                    track.release_date = existing_result.release_date

                # 7. Spotify URL & Metadata
                if track.spotify_url and not getattr(existing_result, "spotify_url", None):
                    existing_result.spotify_url = track.spotify_url
                    existing_result.spotify_metadata = track.spotify_metadata
                elif getattr(existing_result, "spotify_url", None) and not track.spotify_url:
                    track.spotify_url = existing_result.spotify_url
                    track.spotify_metadata = getattr(existing_result, "spotify_metadata", None)
                elif (
                    enable_spotify
                    and not getattr(existing_result, "spotify_url", None)
                    and getattr(self, "spotify_service", None)
                    and ENABLE_SPOTIFY_SEARCH
                    and not getattr(track, "spotify_searched", False)
                ):
                    title_q = track.track_title or existing_result.track_title or track.raw_query
                    if title_q and not title_q.startswith(("http://", "https://")):
                        try:
                            track.spotify_searched = True
                            spot = self.spotify_service.find_best_match(
                                title_q, artist=track.artist or ""
                            )
                            if spot and spot.get("spotify_url"):
                                track.spotify_url = spot.get("spotify_url")
                                track.spotify_metadata = spot
                                existing_result.spotify_url = spot.get("spotify_url")
                                existing_result.spotify_metadata = spot
                        except Exception:
                            pass

                # Lưu cập nhật đồng bộ lại vào CSDL
                track.status = "COMPLETED"
                try:
                    self.track_repo.save_result(existing_result)
                    self.track_repo.save_track(track)
                except Exception:
                    pass

                logger.info(
                    "⚡ [CACHE HIT] Đã tìm thấy kết quả phân tích cũ cho '%s' (ID: %s)",
                    track.track_title or track.raw_query,
                    existing_result.track_id,
                )
                existing_result.is_cached = True
                existing_result = self._adapt_result_language(
                    existing_result, language=language, model_override=model_override
                )
                return existing_result
        else:
            # Khi yêu cầu quét lại (force_rescan = True): nếu bài hát đã tồn tại trong CSDL,
            # đồng bộ lại ID để đảm bảo UPDATE đè vào bản ghi hiện có, tránh tạo thêm dòng mới
            if existing_result:
                track.id = existing_result.track_id
                if not track.song_type and getattr(existing_result, "song_type", None):
                    track.song_type = existing_result.song_type
                if not track.distributor and getattr(existing_result, "distributor", None):
                    track.distributor = existing_result.distributor
                if not track.release_date and getattr(existing_result, "release_date", None):
                    track.release_date = existing_result.release_date

        # 0b. Phân giải URL và xác thực bài hát nếu track chưa có resolved_url hợp lệ (hoặc khi yêu cầu quét lại)
        if (not track.resolved_url or force_rescan) and track.input_type not in (
            InputType.LOCAL_FILE,
            InputType.URL,
        ):
            try:
                try:
                    resolved_item = call_with_supported_kwargs(
                        self.resolver.resolve_track,
                        track.raw_query,
                        artist=track.artist or "",
                        force_rescan=force_rescan,
                        enable_spotify=enable_spotify,
                    )
                except TypeError:
                    resolved_item = self.resolver.resolve_track(track.raw_query)

                if resolved_item and getattr(resolved_item, "resolved_url", None):
                    res_url = resolved_item.resolved_url
                    if res_url and not res_url.startswith("<MagicMock"):
                        track.resolved_url = res_url
                    if getattr(resolved_item, "track_title", None) and isinstance(
                        resolved_item.track_title, str
                    ):
                        track.track_title = resolved_item.track_title
                    if getattr(resolved_item, "artist", None) and isinstance(
                        resolved_item.artist, str
                    ):
                        track.artist = resolved_item.artist
                    if getattr(resolved_item, "is_verified_match", None) is not None:
                        track.is_verified_match = bool(resolved_item.is_verified_match)
                    if getattr(resolved_item, "match_score", None) is not None and isinstance(
                        resolved_item.match_score, (int, float)
                    ):
                        track.match_score = float(resolved_item.match_score)
                    if getattr(resolved_item, "duration_sec", None) is not None and isinstance(
                        resolved_item.duration_sec, (int, float)
                    ):
                        track.duration_sec = float(resolved_item.duration_sec)
                    if getattr(resolved_item, "platform", None) and isinstance(
                        resolved_item.platform, str
                    ):
                        track.platform = resolved_item.platform

                    # Sau khi phân giải ra URL chính thức:
                    if force_rescan:
                        existing_after_resolve = self.track_repo.find_result_by_query_or_url(
                            query=track.raw_query,
                            resolved_url=track.resolved_url,
                            track_id=track.id,
                        )
                        if existing_after_resolve:
                            track.id = existing_after_resolve.track_id
                            if not track.song_type and getattr(
                                existing_after_resolve, "song_type", None
                            ):
                                track.song_type = existing_after_resolve.song_type
                            if not track.distributor and getattr(
                                existing_after_resolve, "distributor", None
                            ):
                                track.distributor = existing_after_resolve.distributor
                            if not track.release_date and getattr(
                                existing_after_resolve, "release_date", None
                            ):
                                track.release_date = existing_after_resolve.release_date
                    elif track.resolved_url:
                        existing_after_resolve = self.track_repo.find_result_by_query_or_url(
                            query=track.raw_query,
                            resolved_url=track.resolved_url,
                            track_id=track.id,
                        )
                        if (
                            existing_after_resolve
                            and existing_after_resolve.verdict_type != VerdictType.ERROR
                        ):
                            if existing_after_resolve.acoustic_metrics:
                                m = existing_after_resolve.acoustic_metrics
                                if not getattr(m, "modern_ai_vocal_suspect", False):
                                    r95 = getattr(m, "spectral_rolloff_95_hz", 20000.0) or 20000.0
                                    rig = getattr(m, "pitch_rigidity_ratio", 0.0) or 0.0
                                    harm = getattr(m, "harmonic_ratio", 0.0) or 0.0
                                    cut = getattr(m, "ultrasonic_cutoff_detected", False) or False
                                    m.modern_ai_vocal_suspect = (
                                        r95 < 11800.0 and rig >= 0.45 and harm >= 0.80
                                    ) or (cut and rig >= 0.50)
                                meta = {
                                    "distributor": track.distributor
                                    or getattr(existing_after_resolve, "distributor", ""),
                                    "title": track.track_title or track.raw_query,
                                    "artist": track.artist or "",
                                }
                                existing_after_resolve = self._apply_cross_validation_safeguard(
                                    result=existing_after_resolve,
                                    track=track,
                                    metadata=meta,
                                    metrics=m,
                                )
                            if (
                                getattr(existing_after_resolve, "work_type", WorkType.UNCERTAIN)
                                == WorkType.UNCERTAIN
                            ):
                                meta_w = {
                                    "distributor": track.distributor
                                    or getattr(existing_after_resolve, "distributor", ""),
                                    "title": track.track_title or track.raw_query,
                                    "artist": track.artist or "",
                                    "song_type": getattr(track, "song_type", None),
                                }
                                w_type, w_label, is_cov, orig_a, orig_t = (
                                    resolve_work_type_from_metadata(
                                        title=track.track_title or track.raw_query,
                                        artist=track.artist or "",
                                        metadata=meta_w,
                                    )
                                )
                                existing_after_resolve.work_type = w_type
                                existing_after_resolve.work_label = w_label
                                existing_after_resolve.is_cover = is_cov
                                if (
                                    not getattr(existing_after_resolve, "original_artist", None)
                                    and orig_a
                                ):
                                    existing_after_resolve.original_artist = orig_a
                                if (
                                    not getattr(existing_after_resolve, "original_song_title", None)
                                    and orig_t
                                ):
                                    existing_after_resolve.original_song_title = orig_t
                                try:
                                    self.track_repo.save_result(existing_after_resolve)
                                except Exception:  # noqa: BLE001, S110
                                    pass
                            # Đồng bộ 2 chiều các trường metadata giữa track và existing_after_resolve:
                            if track.resolved_url and not getattr(
                                existing_after_resolve, "source_url", None
                            ):
                                existing_after_resolve.source_url = track.resolved_url
                            elif (
                                getattr(existing_after_resolve, "source_url", None)
                                and not track.resolved_url
                            ):
                                track.resolved_url = existing_after_resolve.source_url

                            if track.track_title and (
                                not existing_after_resolve.track_title
                                or existing_after_resolve.track_title == "N/A"
                                or existing_after_resolve.track_title
                                == existing_after_resolve.raw_query
                            ):
                                existing_after_resolve.track_title = track.track_title
                            elif (
                                getattr(existing_after_resolve, "track_title", None)
                                and existing_after_resolve.track_title != "N/A"
                                and not track.track_title
                            ):
                                track.track_title = existing_after_resolve.track_title

                            if (
                                track.duration_sec is not None
                                and getattr(existing_after_resolve, "duration_sec", None) is None
                            ):
                                existing_after_resolve.duration_sec = track.duration_sec
                            elif (
                                getattr(existing_after_resolve, "duration_sec", None) is not None
                                and track.duration_sec is None
                            ):
                                track.duration_sec = existing_after_resolve.duration_sec
                            elif (
                                existing_after_resolve.acoustic_metrics
                                and existing_after_resolve.acoustic_metrics.duration_sec
                                and track.duration_sec is None
                            ):
                                track.duration_sec = (
                                    existing_after_resolve.acoustic_metrics.duration_sec
                                )
                                existing_after_resolve.duration_sec = (
                                    existing_after_resolve.acoustic_metrics.duration_sec
                                )

                            if track.song_type and not getattr(
                                existing_after_resolve, "song_type", None
                            ):
                                existing_after_resolve.song_type = track.song_type
                            elif (
                                getattr(existing_after_resolve, "song_type", None)
                                and not track.song_type
                            ):
                                track.song_type = existing_after_resolve.song_type
                            elif not getattr(existing_after_resolve, "song_type", None) and getattr(
                                existing_after_resolve, "work_label", None
                            ):
                                existing_after_resolve.song_type = existing_after_resolve.work_label
                                track.song_type = existing_after_resolve.work_label

                            if track.distributor and not getattr(
                                existing_after_resolve, "distributor", None
                            ):
                                existing_after_resolve.distributor = track.distributor
                            elif (
                                getattr(existing_after_resolve, "distributor", None)
                                and not track.distributor
                            ):
                                track.distributor = existing_after_resolve.distributor

                            if track.release_date and not getattr(
                                existing_after_resolve, "release_date", None
                            ):
                                existing_after_resolve.release_date = track.release_date
                            elif (
                                getattr(existing_after_resolve, "release_date", None)
                                and not track.release_date
                            ):
                                track.release_date = existing_after_resolve.release_date

                            track.status = "COMPLETED"
                            try:
                                self.track_repo.save_result(existing_after_resolve)
                                self.track_repo.save_track(track)
                            except Exception:
                                pass

                            logger.info(
                                "⚡ [CACHE HIT] Đã tìm thấy kết quả phân tích cũ sau khi phân giải URL cho '%s'",
                                track.resolved_url,
                            )
                            existing_after_resolve.is_cached = True
                            existing_after_resolve = self._adapt_result_language(
                                existing_after_resolve,
                                language=language,
                                model_override=model_override,
                            )
                            return existing_after_resolve
            except Exception as resolve_err:
                logger.warning(
                    "Không thể tự động phân giải URL cho bài '%s': %s",
                    track.track_title or track.raw_query,
                    resolve_err,
                )

        # 0c. Tự động tra cứu Spotify làm giàu siêu dữ liệu (nếu chưa có và chưa từng tra cứu)
        if enable_spotify and ENABLE_SPOTIFY_SEARCH and getattr(self, "spotify_service", None):
            if not track.spotify_url and not getattr(track, "spotify_searched", False):
                track.spotify_searched = True
                title_for_spotify = track.track_title or track.raw_query
                if title_for_spotify and not title_for_spotify.startswith(("http://", "https://")):
                    try:
                        best_spot = self.spotify_service.find_best_match(
                            title_for_spotify, artist=track.artist or ""
                        )
                        if (
                            best_spot
                            and best_spot.get("spotify_url")
                            and not str(best_spot.get("id", "")).startswith("search_fallback")
                        ):
                            track.spotify_url = best_spot.get("spotify_url")
                            track.spotify_metadata = best_spot
                            if best_spot.get("release_date") and not track.release_date:
                                track.release_date = best_spot.get("release_date")
                            if best_spot.get("artist") and not track.artist:
                                track.artist = best_spot.get("artist")
                            if best_spot.get("album") and not track.distributor:
                                track.distributor = best_spot.get("album")
                            if best_spot.get("duration_sec") and not track.duration_sec:
                                try:
                                    track.duration_sec = float(best_spot.get("duration_sec"))
                                except (ValueError, TypeError):
                                    pass
                    except Exception as spot_e:
                        logger.debug("Spotify enrichment error: %s", spot_e)

        # 0d. Pre-Download Early-Exit (Xác thực bài hát người làm trước tháng 11/2022)
        # Bỏ qua hoàn toàn bước tải YouTube audio, phân tích Librosa và Gemini LLM để tiết kiệm thời gian (90s -> 1s)
        if enable_spotify and ENABLE_SPOTIFY_EARLY_EXIT:
            rel_date_cand = str(
                track.release_date
                or (track.spotify_metadata.get("release_date") if track.spotify_metadata else "")
                or ""
            ).strip()
            meta_cand = {
                "title": track.track_title or track.raw_query,
                "target_title": track.track_title,
                "artist": track.artist,
                "song_type": getattr(track, "song_type", None),
                "distributor": getattr(track, "distributor", None),
                "raw_query": track.raw_query,
            }
            is_deriv = is_derivative_or_remix_context(meta_cand)
            w_type, w_label, is_cov, orig_a, orig_t = resolve_work_type_from_metadata(
                title=track.track_title or track.raw_query,
                artist=track.artist or "",
                metadata=meta_cand,
            )
            if not is_deriv and not is_cov and w_type not in (WorkType.COVER, WorkType.REMIX):
                if len(rel_date_cand) >= 4:
                    try:
                        yr = int(rel_date_cand[:4])
                        mo = (
                            int(rel_date_cand[5:7])
                            if len(rel_date_cand) >= 7 and rel_date_cand[5:7].isdigit()
                            else 1
                        )
                        if yr < PRE_AI_CUTOFF_YEAR or (
                            yr == PRE_AI_CUTOFF_YEAR and mo < PRE_AI_CUTOFF_MONTH
                        ):
                            is_en_lang = (
                                str(language).strip().lower().startswith("en")
                                or "anh" in str(language).strip().lower()
                            )
                            h_reason = (
                                f"Official release in {yr} (prior to commercial generative AI music models). "
                                "Verified via Spotify / Official Metadata."
                                if is_en_lang
                                else f"Bản phát hành chính thức năm {yr} (trước kỷ nguyên nhạc AI thương mại Suno/Udio). "
                                "Xác thực qua siêu dữ liệu Spotify/Chính thống."
                            )
                            h_detail = (
                                f"Verified via official source metadata: {h_reason}"
                                if is_en_lang
                                else f"Xác thực qua siêu dữ liệu nguồn chính thống: {h_reason}"
                            )
                            logger.info(
                                "⚡ [PRE-DOWNLOAD EARLY-EXIT] Bài hát '%s' phát hành năm %d (trước 11/2022) -> "
                                "Kết luận 100%% Người làm (Bỏ qua tải audio & Gemini API).",
                                track.track_title or track.raw_query,
                                yr,
                            )
                            source_url_val = track.resolved_url or (
                                track.raw_query
                                if track.raw_query and track.raw_query.startswith("http")
                                else None
                            )
                            early_human_result = DetectionResult(
                                track_id=track.id,
                                track_title=track.track_title or track.raw_query,
                                source_url=source_url_val,
                                input_type=track.input_type,
                                raw_query=track.raw_query,
                                is_ai=False,
                                verdict_type=VerdictType.CONFIRMED_HUMAN,
                                verdict_label="CONFIRMED HUMAN (Người làm)",
                                confidence_score=0.99,
                                suspected_engine="None",
                                reasons=[h_reason],
                                detailed_explanation=h_detail,
                                acoustic_metrics=None,
                                spectrogram_image_path=None,
                                model_used="spotify-pre-ai-rule",
                                ai_model_is_ai=False,
                                ai_model_verdict="CONFIRMED_HUMAN (Pre-Download Heuristics)",
                                consensus_is_ai=False,
                                consensus_verdict="CONFIRMED_HUMAN",
                                work_type=w_type,
                                work_label=w_label,
                                is_cover=False,
                                original_artist=orig_a,
                                original_song_title=orig_t,
                                song_type=track.song_type
                                or (w_type.value if w_type != WorkType.UNCERTAIN else None),
                                distributor=track.distributor,
                                release_date=track.release_date or rel_date_cand,
                                spotify_url=track.spotify_url,
                                spotify_metadata=track.spotify_metadata,
                                duration_sec=track.duration_sec,
                            )
                            track.status = "COMPLETED"
                            try:
                                self.track_repo.save_track(track)
                            except Exception:
                                pass
                            self.track_repo.save_result(early_human_result)
                            return early_human_result
                    except (ValueError, TypeError):
                        pass

        self.track_repo.save_track(track)

        # 1. Tải và cắt phân đoạn âm thanh qua IAudioEngine
        audio_path, metadata = self.audio_engine.process_track_audio(track)

        # Cập nhật thông tin thực tế từ metadata (yt-dlp) nếu trích xuất thành công
        if metadata is None:
            metadata = {}

        if metadata:
            if metadata.get("is_fallback_audio"):
                cand = {
                    "title": metadata.get("title", ""),
                    "uploader": metadata.get("uploader", metadata.get("channel", "")),
                    "duration": metadata.get("duration"),
                }
                is_match, score = self.resolver.validate_match(
                    target_title=track.track_title or track.raw_query,
                    target_artist=track.artist or "",
                    candidate=cand,
                )
                track.is_verified_match = is_match
                track.match_score = score
                metadata["is_verified_match"] = is_match
                metadata["match_score"] = score
                if not is_match:
                    metadata["is_unverified_fallback"] = True
            elif track.is_verified_match is not None:
                metadata["is_verified_match"] = track.is_verified_match
                metadata["match_score"] = track.match_score

            real_title = str(metadata.get("title") or "").strip()
            if real_title and (track.is_verified_match is True or not track.track_title):
                track.track_title = real_title

            resolved_web_url = str(
                metadata.get("webpage_url")
                or metadata.get("original_url")
                or (
                    f"https://www.youtube.com/watch?v={metadata.get('id')}"
                    if metadata.get("id")
                    else ""
                )
                or metadata.get("url")
                or ""
            ).strip()

            if metadata.get("is_fallback_audio") and resolved_web_url:
                track.resolved_url = resolved_web_url
            elif resolved_web_url and not track.resolved_url:
                track.resolved_url = resolved_web_url
            elif not track.resolved_url and track.input_type == InputType.LOCAL_FILE:
                track.resolved_url = track.raw_query

            # Auto-enrich distributor nếu chưa có từ file đầu vào
            if not getattr(track, "distributor", None):
                cand_dist = (
                    metadata.get("content_id_licensed_by")
                    or metadata.get("distributor")
                    or metadata.get("channel")
                    or metadata.get("uploader")
                )
                if cand_dist:
                    cand_dist_str = str(cand_dist).strip()
                    if cand_dist_str and cand_dist_str.lower() not in ("none", "nan", "null"):
                        track.distributor = cand_dist_str

            # Auto-enrich release_date nếu chưa có từ file đầu vào
            if not getattr(track, "release_date", None):
                cand_date = metadata.get("release_date") or metadata.get("upload_date")
                if cand_date:
                    from .resolver_service import _normalize_date_str

                    norm_date = _normalize_date_str(cand_date)
                    if norm_date:
                        track.release_date = norm_date

            # Auto-enrich song_type nếu chưa có từ file đầu vào
            if not getattr(track, "song_type", None):
                cand_st = metadata.get("song_type") or metadata.get("work_type")
                if cand_st:
                    cand_st_str = str(cand_st).strip()
                    if cand_st_str and cand_st_str.lower() not in ("none", "nan", "null"):
                        track.song_type = cand_st_str

            # Auto-enrich duration_sec nếu chưa có
            if getattr(track, "duration_sec", None) is None:
                cand_dur = metadata.get("duration")
                if cand_dur and isinstance(cand_dur, (int, float)) and cand_dur > 0:
                    track.duration_sec = float(cand_dur)

            self.track_repo.save_track(track)
        else:
            resolved_web_url = ""

        metadata["target_artist"] = track.artist
        metadata["target_title"] = track.track_title
        metadata["song_type"] = getattr(track, "song_type", None)
        metadata["target_release_date"] = getattr(track, "release_date", None)
        metadata["distributor"] = getattr(track, "distributor", None)
        metadata["raw_query"] = track.raw_query

        # Xác định URL nguồn tốt nhất hiện có
        source_url_val = (
            track.resolved_url
            or resolved_web_url
            or (track.raw_query if track.raw_query and track.raw_query.startswith("http") else None)
        )
        if not source_url_val and track.input_type == InputType.LOCAL_FILE:
            source_url_val = track.raw_query

        if source_url_val and not track.resolved_url:
            track.resolved_url = source_url_val
            self.track_repo.save_track(track)

        # 2. Kiểm tra bộ lọc Heuristics qua ISignalAnalyzer
        heuristics_result = self.signal_analyzer.check_heuristics(metadata)
        if heuristics_result:
            is_ai = heuristics_result["is_ai"]
            v_type = heuristics_result.get(
                "verdict_type",
                VerdictType.CONFIRMED_HUMAN if not is_ai else VerdictType.AI_GENERATED,
            )
            if v_type == VerdictType.CONFIRMED_HUMAN:
                verdict_label = "CONFIRMED HUMAN (Người làm)"
            elif v_type == VerdictType.PROCESSED_HUMAN:
                verdict_label = "PROCESSED HUMAN (Người làm - Kỹ thuật số)"
            elif v_type == VerdictType.HYBRID_AI:
                verdict_label = "HYBRID / AI-ASSISTED (Bán nhân tạo)"
            elif v_type == VerdictType.UNCERTAIN:
                verdict_label = "UNCERTAIN (Chưa thể kết luận)"
            else:
                verdict_label = "AI-GENERATED (Nhạc AI tạo)"

            # Tạo ảnh phổ và metrics nếu audio_path hợp lệ
            metrics = None
            spec_image_path = None
            if audio_path and Path(audio_path).exists():
                try:
                    metrics, spec_res = self.signal_analyzer.analyze_audio(
                        audio_path, async_plot=False
                    )
                    spec_image_path = spec_res
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Không thể tạo ảnh phổ/metrics cho bài '%s': %s",
                        track.track_title or track.raw_query,
                        exc,
                    )

            v_type_str = v_type.value if hasattr(v_type, "value") else str(v_type)
            w_type, w_label, is_cov, orig_a, orig_t = resolve_work_type_from_metadata(
                title=track.track_title or track.raw_query,
                artist=track.artist or "",
                metadata=metadata,
            )
            if not getattr(track, "song_type", None) and w_type != WorkType.UNCERTAIN:
                track.song_type = w_type.value
                self.track_repo.save_track(track)

            is_en_lang = (
                str(language).strip().lower().startswith("en")
                or "anh" in str(language).strip().lower()
            )
            h_reason = heuristics_result["reason"]
            if is_en_lang:
                if "năm" in h_reason and "trước" in h_reason:
                    year_match = re.search(r"\b(19\d\d|20\d\d)\b", h_reason)
                    yr = year_match.group(1) if year_match else "2022"
                    h_reason = f"Official release in {yr} (prior to commercial generative AI music models)."
                elif "Suno" in h_reason:
                    h_reason = "Detected Suno AI authoring confirmation tags in metadata / title."
                elif "Udio" in h_reason:
                    h_reason = "Detected Udio AI authoring confirmation tags in metadata / title."
                elif "hàng loạt" in h_reason:
                    h_reason = (
                        "Detected serial batch release pattern characteristic of AI music project."
                    )
                h_detail = f"Verified via source metadata: {h_reason}"
            else:
                h_detail = f"Xác thực qua siêu dữ liệu nguồn: {heuristics_result['reason']}"

            result = DetectionResult(
                track_id=track.id,
                track_title=track.track_title or track.raw_query,
                source_url=source_url_val,
                input_type=track.input_type,
                raw_query=track.raw_query,
                is_ai=is_ai,
                verdict_type=v_type,
                verdict_label=verdict_label,
                confidence_score=heuristics_result["confidence"],
                suspected_engine=heuristics_result["engine"],
                reasons=[h_reason],
                detailed_explanation=h_detail,
                acoustic_metrics=metrics,
                spectrogram_image_path=str(spec_image_path) if spec_image_path else None,
                ai_model_is_ai=None,
                ai_model_verdict="N/A (Heuristics)",
                consensus_is_ai=is_ai,
                consensus_verdict=v_type_str,
                work_type=w_type,
                work_label=w_label,
                is_cover=is_cov,
                original_artist=orig_a,
                original_song_title=orig_t,
                song_type=track.song_type
                or (w_type.value if w_type != WorkType.UNCERTAIN else None),
                distributor=track.distributor,
                release_date=track.release_date,
                spotify_url=track.spotify_url,
                spotify_metadata=track.spotify_metadata,
            )
            self.track_repo.save_result(result)
            return result

        # 3. Phân tích âm học và tạo ảnh Forensic 2 tầng qua ISignalAnalyzer
        metrics = None
        plot_future_or_path = None
        spec_image_path = None
        if audio_path:
            try:
                metrics, plot_future_or_path = self.signal_analyzer.analyze_audio(audio_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Không thể tạo ảnh phổ/metrics cho bài '%s': %s",
                    track.track_title or track.raw_query,
                    exc,
                )

        # 3b. Early-Exit Triage: Bằng chứng Fourier Comb cực đoan (>= 0.85) VÀ Fakeprint cực đoan (>= 0.70)
        # Giúp trả về kết quả 100% AI tức thì, tiết kiệm 1 lượt gọi Gemini API cho các bản thu neural vocoder rõ nét
        from ..core.config import (
            EARLY_EXIT_COMB_MIN,
            EARLY_EXIT_FAKEPRINT_MIN,
            EARLY_EXIT_TRIAGE_ENABLED,
        )

        if EARLY_EXIT_TRIAGE_ENABLED and metrics:
            comb_val = getattr(metrics, "comb_signature_score", 0.0) or 0.0
            fp_val = getattr(metrics, "fakeprint_score", 0.0) or 0.0
            if comb_val >= EARLY_EXIT_COMB_MIN and fp_val >= EARLY_EXIT_FAKEPRINT_MIN:
                logger.info(
                    "⚡ [EARLY-EXIT TRIAGE] Phát hiện chữ ký Fourier Comb cực đoan (Comb: %.1f%%, FP: %.1f%%) trên '%s' -> Kết luận 100%% AI (Tiết kiệm Gemini API Quota).",
                    comb_val * 100,
                    fp_val * 100,
                    track.track_title or track.raw_query,
                )
                w_type, w_label, is_cov, orig_a, orig_t = resolve_work_type_from_metadata(
                    title=track.track_title or track.raw_query,
                    artist=track.artist or "",
                    metadata=metadata,
                )
                if hasattr(plot_future_or_path, "result"):
                    try:
                        spec_image_path = plot_future_or_path.result(timeout=15)
                    except Exception:
                        spec_image_path = None
                else:
                    spec_image_path = plot_future_or_path

                early_result = DetectionResult(
                    track_id=track.id,
                    track_title=track.track_title or track.raw_query,
                    source_url=source_url_val,
                    input_type=track.input_type,
                    raw_query=track.raw_query,
                    is_ai=True,
                    verdict_type=VerdictType.AI_GENERATED,
                    verdict_label="AI-GENERATED (Nhạc AI tạo)",
                    confidence_score=0.98,
                    suspected_engine="Suno",
                    reasons=[
                        f"[EARLY-EXIT VẬT LÝ ÂM HỌC]: Phát hiện chữ ký răng lược Fourier Deconvolution cực đoan ({comb_val * 100:.1f}%) "
                        f"kết hợp dấu vân Fakeprint ({fp_val * 100:.1f}%), xác nhận 100% bản thu tạo sinh từ mô hình neural diffusion/vocoder."
                    ],
                    detailed_explanation="Bản ghi xuất hiện chữ ký răng lược Fourier vượt ngưỡng an toàn cực đoan (ISMIR 2025), đặc trưng của các mạng nơ-ron tạo sinh âm thanh nguyên khối.",
                    acoustic_metrics=metrics,
                    spectrogram_image_path=str(spec_image_path) if spec_image_path else None,
                    ai_model_is_ai=True,
                    ai_model_verdict="AI_GENERATED (Early-Exit)",
                    consensus_is_ai=True,
                    consensus_verdict="AI_GENERATED",
                    work_type=w_type,
                    work_label=w_label,
                    is_cover=is_cov,
                    original_artist=orig_a,
                    original_song_title=orig_t,
                    song_type=track.song_type
                    or (w_type.value if w_type != WorkType.UNCERTAIN else None),
                    distributor=track.distributor,
                    release_date=track.release_date,
                    spotify_url=track.spotify_url,
                    spotify_metadata=track.spotify_metadata,
                )
                self.track_repo.save_result(early_result)
                return early_result

        # 4. Gửi lên IAIClassifier để phân loại
        # Nếu ATTACH_SPECTROGRAM_TO_LLM=True, đợi ảnh vẽ xong; nếu False (mặc định), gửi Pure Text ngay lập tức!
        spectrogram_for_classifier = None
        if ATTACH_SPECTROGRAM_TO_LLM:
            if hasattr(plot_future_or_path, "result"):
                try:
                    spectrogram_for_classifier = plot_future_or_path.result(timeout=15)
                except Exception:
                    spectrogram_for_classifier = None
            else:
                spectrogram_for_classifier = plot_future_or_path

        result = call_with_supported_kwargs(
            self.classifier.classify_track,
            track_id=track.id,
            track_title=track.track_title or track.raw_query,
            source_url=source_url_val,
            audio_path=audio_path,
            spectrogram_path=spectrogram_for_classifier,
            metrics=metrics,
            model_override=model_override,
            metadata=metadata,
            input_type=track.input_type,
            raw_query=track.raw_query,
            language=language,
            api_key_override=api_key_override,
        )
        result.track_id = track.id

        # Thu nhận ảnh phổ đã render ngầm trong background lúc chờ LLM phản hồi
        if spectrogram_for_classifier:
            spec_image_path = spectrogram_for_classifier
        elif hasattr(plot_future_or_path, "result"):
            try:
                spec_image_path = plot_future_or_path.result(timeout=15)
            except Exception as exc:
                logger.warning("Lỗi khi render ảnh phổ nền: %s", exc)
                spec_image_path = None
        else:
            spec_image_path = plot_future_or_path

        result.spectrogram_image_path = str(spec_image_path) if spec_image_path else None
        result.track_id = track.id

        # Ghi nhận kết quả nguyên bản do Model AI đánh giá độc lập trước khi qua các tầng Trọng tài / Tiêu chí cứng
        raw_ai_is_ai = result.is_ai
        raw_ai_verdict = (
            result.verdict_type.value
            if hasattr(result.verdict_type, "value")
            else str(result.verdict_type)
        )
        result.ai_model_is_ai = raw_ai_is_ai
        result.ai_model_verdict = raw_ai_verdict

        if getattr(result, "input_type", None) is None:
            result.input_type = track.input_type
        if getattr(result, "raw_query", None) is None:
            result.raw_query = track.raw_query
        if getattr(result, "source_url", None) is None or not result.source_url:
            result.source_url = source_url_val

        # 5. Bộ lọc Trọng tài Kiểm chéo hai chiều (Cross-Validation Safeguard)
        result = self._apply_cross_validation_safeguard(
            result, track, metadata, metrics, language=language
        )

        # 6. Đảm bảo phân loại Tác phẩm (Work Type) luôn được giải mã chuẩn xác qua metadata và từ khóa tiêu đề
        raw_w = getattr(result, "work_type", None)
        raw_w_str = raw_w.value if hasattr(raw_w, "value") else str(raw_w or "UNCERTAIN")
        w_type, w_label, is_cov, orig_a, orig_t = resolve_work_type_from_metadata(
            title=track.track_title or track.raw_query,
            artist=track.artist or "",
            metadata=metadata,
            raw_gemini_work_type=raw_w_str,
        )
        result.work_type = w_type
        result.work_label = w_label
        result.is_cover = is_cov
        if not result.original_artist and orig_a:
            result.original_artist = orig_a
        if not result.original_song_title and orig_t:
            result.original_song_title = orig_t

        # Đồng bộ kết luận tổng hợp cuối cùng
        if not getattr(track, "song_type", None) and result.work_type != WorkType.UNCERTAIN:
            track.song_type = result.work_type.value

        result.song_type = track.song_type or (
            result.work_type.value if result.work_type != WorkType.UNCERTAIN else None
        )
        result.distributor = track.distributor
        result.release_date = track.release_date

        dur_val = getattr(track, "duration_sec", None) or (
            result.acoustic_metrics.duration_sec if result.acoustic_metrics else None
        )
        if dur_val is not None:
            result.duration_sec = dur_val
            track.duration_sec = dur_val

        result.consensus_is_ai = result.is_ai
        result.consensus_verdict = (
            result.verdict_type.value
            if hasattr(result.verdict_type, "value")
            else str(result.verdict_type)
        )

        # Tự động tìm kiếm & làm giàu link Spotify nếu chưa có và chưa từng tra cứu
        if enable_spotify and ENABLE_SPOTIFY_SEARCH and getattr(self, "spotify_service", None):
            if not track.spotify_url and not getattr(track, "spotify_searched", False):
                track.spotify_searched = True
                title_for_spotify = track.track_title or result.track_title or track.raw_query
                if title_for_spotify and not title_for_spotify.startswith(("http://", "https://")):
                    try:
                        best_spot = self.spotify_service.find_best_match(
                            title_for_spotify, artist=track.artist or ""
                        )
                        if best_spot and best_spot.get("spotify_url"):
                            track.spotify_url = best_spot.get("spotify_url")
                            track.spotify_metadata = best_spot
                    except Exception as e:
                        logger.debug("Spotify auto-enrichment error: %s", e)

        result.spotify_url = track.spotify_url
        result.spotify_metadata = track.spotify_metadata

        track.status = "COMPLETED"
        try:
            self.track_repo.save_track(track)
        except Exception:
            pass
        result.track_id = track.id
        self.track_repo.save_result(result)
        return result

    def _adapt_result_language(
        self,
        result: DetectionResult,
        language: str,
        model_override: str | None = None,
    ) -> DetectionResult:
        """Đảm bảo reasons và detailed_explanation của kết quả khớp với ngôn ngữ được yêu cầu."""
        if not result or not result.reasons:
            return result
        is_en = (
            str(language).strip().lower().startswith("en") or "anh" in str(language).strip().lower()
        )
        combined_text = " ".join(
            (result.reasons or []) + [result.detailed_explanation or ""]
        ).lower()
        vi_chars = set("àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ")
        has_vi = any(c in vi_chars for c in combined_text)

        needs_translation = (is_en and has_vi) or (not is_en and not has_vi)
        translate_fn: Any = getattr(self.classifier, "translate_forensic_text", None)
        if needs_translation and translate_fn is not None:
            try:
                t_reasons, t_detail = translate_fn(
                    reasons=result.reasons,
                    detailed_explanation=result.detailed_explanation or "",
                    target_lang=language,
                    model_override=model_override,
                )
                result.reasons = t_reasons
                result.detailed_explanation = t_detail
                try:
                    self.track_repo.save_result(result)
                except Exception:
                    pass
            except Exception as tr_err:
                logger.warning("Không thể tự động dịch cached result: %s", tr_err)
        return result

    def _apply_cross_validation_safeguard(
        self,
        result: DetectionResult,
        track: TrackItem,
        metadata: dict | None,
        metrics: AcousticMetrics | None,
        language: str = "vi",
    ) -> DetectionResult:
        """
        Bộ lọc Trọng tài Kiểm chéo hai chiều (Cross-Validation Safeguard):
        Đối soát giữa phán quyết của mô hình phân loại và các bằng chứng vật lý âm học khách quan.

        1. Safeguard Anti-False Positive (Chống vu oan cho Remix/Slowed/EDM):
           Nếu kết luận là AI (HYBRID_AI / AI_GENERATED) nhưng bài hát thuộc thể loại Remix/Slowed/Lofi/EDM
           và các chỉ số vật lý hoàn toàn sạch (Fakeprint < 0.25, Stem Bleed < 0.20, không có Cutoff)
           -> Hạ cấp về PROCESSED_HUMAN (is_ai: False).

        2. Safeguard Anti-False Negative (Chống bỏ sót AI núp bóng Pop Ballad):
           Nếu kết luận là Người (PROCESSED_HUMAN) nhưng xuất hiện bằng chứng toán học vật lý vượt trội
           của AI (Fakeprint >= 0.50 HOẶC Stem Bleed >= 0.40 HOẶC Ultrasonic Cutoff với Fakeprint >= 0.35)
           -> Nâng cấp lên AI (is_ai: True).
        """
        if not metrics:
            return result

        meta = metadata or {}
        distributor_str = (
            str(meta.get("distributor") or getattr(track, "distributor", "") or "").strip().lower()
        )
        artist_str = (
            str(meta.get("artist") or getattr(track, "artist", "") or "")
            .replace("\xa0", " ")
            .strip()
        )
        title_str = (
            str(
                meta.get("title")
                or getattr(track, "track_title", "")
                or getattr(track, "raw_query", "")
                or ""
            )
            .replace("\xa0", " ")
            .strip()
        )

        from ..core.config import (
            MAJOR_EXCLUSIVE_LABELS,
            OPUS_STREAMING_FAKEPRINT_MIN,
            OPUS_STREAMING_RIGIDITY_MIN,
            OPUS_STREAMING_STEM_BLEED_MIN,
            SAFEGUARD_AUTOTUNE_FORMANT_MIN,
            SAFEGUARD_AUTOTUNE_PROTECTION_ENABLED,
            SAFEGUARD_FAKEPRINT_MODERATE,
            SAFEGUARD_FAKEPRINT_OVERRIDE_HIGH,
            SAFEGUARD_FAKEPRINT_RELIABLE,
            SAFEGUARD_FAKEPRINT_STRONG,
            SAFEGUARD_HUMAN_FAKEPRINT_MAX,
            SAFEGUARD_HUMAN_STEM_BLEED_MAX,
            SAFEGUARD_STEM_BLEED_MODERATE,
            SAFEGUARD_STEM_BLEED_OVERRIDE_HIGH,
            SAFEGUARD_STEM_BLEED_STRONG,
            UNCERTAIN_CONFIDENCE_MAX,
            UNCERTAIN_CONFIDENCE_MIN,
        )
        from .signal_analyzer_service import (
            get_dynamic_catalog,
            is_verified_human_artist,
        )

        sub_artists = [
            a.strip() for a in re.split(r"[,&/]|feat\.?|ft\.?|\bx\b", artist_str) if a.strip()
        ]
        is_human_artist = is_verified_human_artist(artist_str, title_str) or any(
            is_verified_human_artist(sub, title_str) for sub in sub_artists
        )
        wl_dist_list, ai_dist_list, ai_artist_regexes = get_dynamic_catalog()
        is_major_exclusive_label = any(w in distributor_str for w in MAJOR_EXCLUSIVE_LABELS)
        is_ai_dist = any(ad in distributor_str for ad in ai_dist_list)

        # Nhận diện dự án nghệ sĩ ảo / kênh phát hành AI (Tín hiệu mềm cần đối soát âm học)
        is_ai_artist_project = bool(meta.get("suspected_ai_project"))
        ai_project_name = meta.get("suspected_ai_project", "")
        if not is_ai_artist_project:
            for pat, proj in ai_artist_regexes:
                matched = False
                for sub in sub_artists:
                    if re.search(pat, sub.lower()):
                        # BẢO VỆ CHỐNG TRÙNG TÊN HỌ: Nếu pattern trùng "hải đăng" nhưng sub-artist có họ "Đỗ", "Nguyễn", "Trần", "Lê"... -> Bỏ qua
                        if "hải đăng" in proj.lower() and any(
                            fn in sub.lower()
                            for fn in [
                                "đỗ",
                                "nguyễn",
                                "trần",
                                "lê",
                                "phạm",
                                "hoàng",
                                "huỳnh",
                                "vũ",
                                "võ",
                            ]
                        ):
                            continue
                        matched = True
                        break
                if not matched and re.search(pat, title_str.lower()):
                    matched = True
                if matched:
                    is_ai_artist_project = True
                    ai_project_name = proj
                    break
        track_repo = getattr(self, "track_repo", None)
        get_ai_projects: Any = (
            getattr(track_repo, "get_ai_artist_projects", None) if track_repo else None
        )
        if not is_ai_artist_project and get_ai_projects is not None:
            try:
                for proj in get_ai_projects():
                    pname = str(proj.get("artist_name", "")).strip().lower()
                    if pname:
                        patt = rf"\b{re.escape(pname)}\b"
                        if re.search(patt, artist_str.lower()) or re.search(
                            patt, title_str.lower()
                        ):
                            if "hải đăng" in pname and any(
                                fn in artist_str.lower()
                                for fn in [
                                    "đỗ",
                                    "nguyễn",
                                    "trần",
                                    "lê",
                                    "phạm",
                                    "hoàng",
                                    "huỳnh",
                                    "vũ",
                                    "võ",
                                ]
                            ):
                                continue
                            is_ai_artist_project = True
                            ai_project_name = pname
                            break
            except Exception:
                pass

        # BẢO VỆ CHỐNG VA CHẠM NAMESPACE NGHỆ SĨ NGƯỜI THẬT (Nhật Linh, Hải Đăng, JXCEZ):
        if is_human_artist and is_ai_artist_project:
            logger.info(
                "Nghệ sĩ '%s' đã được xác thực là người thật. Bỏ qua cờ dự án AI.", artist_str
            )
            is_ai_artist_project = False
            ai_project_name = ""
        elif is_ai_artist_project and any(
            amb in ai_project_name.lower()
            for amb in ["nhật linh", "nhat linh", "hải đăng", "hai dang", "jxcez"]
        ):
            uploader_str = str(
                meta.get("uploader") or meta.get("channel_name") or meta.get("channel_id") or ""
            ).lower()
            has_explicit_context = (
                is_ai_dist
                or any(
                    kw in uploader_str
                    for kw in ["ai", "virtual", "studio ai", "voice clone", "bot", "music ai"]
                )
                or any(kw in title_str.lower() for kw in ["ai cover", "voice clone", "ai tạo sinh"])
            )
            if not has_explicit_context:
                logger.info(
                    "Dự án AI '%s' trùng tên nghệ sĩ thông dụng nhưng thiếu bằng chứng Kênh/Nhà phát hành AI. Hủy cờ dự án AI.",
                    ai_project_name,
                )
                is_ai_artist_project = False
                ai_project_name = ""

        comb_sig = getattr(metrics, "comb_signature_score", 0.0) or 0.0
        stem_bleed_val = getattr(metrics, "stem_bleed_score", 0.0) or 0.0
        phase_coh = getattr(metrics, "phase_coherence_score", 1.0) or 1.0
        is_clipped = getattr(metrics, "is_clipped_master", False)

        # Ngưỡng thích ứng theo thể loại Phonk / Master Clipping (Phase 2):
        # Nếu audio bị clipping/mastering nặng, nhiễu hài do méo biên độ có thể đẩy comb_sig giả,
        # nên yêu cầu comb_sig cao hơn (>= 0.85) hoặc phase_coherence sụt giảm (< 0.60).
        comb_threshold = 0.85 if is_clipped else 0.78

        # Định nghĩa các ngưỡng vật lý AI rõ nét (Tránh bị Auto-Tune Safeguard nuốt mất)
        is_heavy_neural_artifact = (
            comb_sig >= comb_threshold
            or (phase_coh < 0.55 and comb_sig >= 0.70)
            or (metrics.fakeprint_score >= 0.55 and stem_bleed_val >= 0.35)
            or (
                getattr(metrics, "modern_ai_vocal_suspect", False)
                and metrics.fakeprint_score >= 0.45
            )
        )
        # Bằng chứng âm học thích ứng với định dạng nén lossy streaming (Opus/AAC/YouTube)
        has_lossy_ai_evidence = (
            metrics.fakeprint_score >= 0.15
            or comb_sig >= 0.35
            or getattr(metrics, "ultrasonic_cutoff_detected", False)
            or stem_bleed_val >= 0.20
            or (getattr(metrics, "pitch_rigidity_ratio", 0.0) or 0.0) >= 0.35
            or phase_coh < 0.75
            or getattr(metrics, "modern_ai_vocal_suspect", False)
        )

        is_autotune = SAFEGUARD_AUTOTUNE_PROTECTION_ENABLED and (
            getattr(metrics, "is_studio_autotune", False)
            or (getattr(metrics, "vocal_formant_variance", 0.0) or 0.0)
            >= SAFEGUARD_AUTOTUNE_FORMANT_MIN
            or "studio auto-tuned" in getattr(metrics, "pitch_stability_label", "").lower()
        )

        # 1. Safeguard Anti-FP (Bảo vệ nhạc người thật khỏi bị vu oan do nén lossy hoặc Auto-Tune)
        if result.is_ai:
            first_reason = (result.reasons[0] if result.reasons else "").lower()
            all_reasons_str = " ".join(
                (result.reasons or []) + [result.detailed_explanation or ""]
            ).lower()

            is_en = (
                str(language).strip().lower().startswith("en")
                or "anh" in str(language).strip().lower()
            )
            # 1a. Bảo vệ ca sĩ người thật đã xác thực hoặc hãng đĩa lớn độc quyền
            if is_human_artist or is_major_exclusive_label:
                stem_bleed_val = getattr(metrics, "stem_bleed_score", 0.0) or 0.0
                if not (
                    metrics.fakeprint_score >= SAFEGUARD_FAKEPRINT_OVERRIDE_HIGH
                    and stem_bleed_val >= SAFEGUARD_STEM_BLEED_OVERRIDE_HIGH
                ):
                    logger.info(
                        "Kích hoạt Trọng tài Hậu kiểm (Anti-FP): Nghệ sĩ xác thực '%s' / Hãng đĩa lớn được bảo vệ, hạ cấp về PROCESSED_HUMAN.",
                        track.track_title,
                    )
                    result.is_ai = False
                    result.verdict_type = VerdictType.PROCESSED_HUMAN
                    result.verdict_label = "PROCESSED HUMAN (Người làm - Kỹ thuật số)"
                    if is_en:
                        safeguard_reason = (
                            f"[HUMAN MUSIC SAFEGUARD]: Recording by artist '{artist_str or track.artist}' is verified human-created, "
                            "avoiding false positives from studio Auto-Tune or streaming bitrate compression."
                        )
                    else:
                        safeguard_reason = (
                            f"[BẢO VỆ NHẠC NGƯỜI]: Bản thu của nghệ sĩ '{artist_str or track.artist}' là sản phẩm âm nhạc có con người thực hiện, "
                            "tránh nhận diện nhầm do hiệu ứng Auto-Tune phòng thu hoặc nén băng thông phát trực tuyến."
                        )
                    result.reasons = [safeguard_reason] + (result.reasons or [])
                    result.confidence_score = max(0.92, result.confidence_score)
                    result.suspected_engine = "None"
                    result.consensus_is_ai = False
                    result.consensus_verdict = "PROCESSED_HUMAN"
                    return result

            is_catalog_or_batch_flag = any(
                kw in first_reason
                for kw in [
                    "phát hành hàng loạt",
                    "dự án âm nhạc",
                    "nhà phân phối",
                    "ai virtual project",
                    "bài số",
                ]
            )

            # 1b. Bảo vệ ca sĩ dùng Auto-Tune phòng thu xác thực (Formant biến thiên tự nhiên)
            # QUAN TRỌNG:
            # - Tuyệt đối không hạ cấp nếu là dự án AI (is_ai_artist_project) hoặc nhà phân phối AI (is_ai_dist).
            # - Khóa 1 chiều (Bi-directional Lock): Nếu Model AI đã tự tin xác nhận dấu vết AI (confidence >= 0.88)
            #   hoặc có cờ neural vocal suspect -> KHÔNG hạ cấp trừ khi là ca sĩ người thật trong Whitelist!
            is_model_confident_ai = (
                getattr(result, "ai_model_is_ai", False)
                and result.confidence_score >= 0.88
                and not is_human_artist
            )
            if (
                is_autotune
                and not is_ai_dist
                and not is_ai_artist_project
                and not is_catalog_or_batch_flag
                and not is_model_confident_ai
            ):
                if is_heavy_neural_artifact:
                    logger.info(
                        "Phát hiện chữ ký Neural Comb / Fakeprint AI rõ nét (Comb: %.1f%%, FP: %.1f%%) trên '%s' -> Giữ nguyên kết luận AI.",
                        comb_sig * 100,
                        metrics.fakeprint_score * 100,
                        track.track_title,
                    )
                elif metrics.fakeprint_score < SAFEGUARD_FAKEPRINT_OVERRIDE_HIGH:
                    logger.info(
                        "Kích hoạt Trọng tài Hậu kiểm (Anti-FP): Ca sĩ dùng Auto-Tune phòng thu trên '%s', hạ cấp về PROCESSED_HUMAN.",
                        track.track_title,
                    )
                    result.is_ai = False
                    result.verdict_type = VerdictType.PROCESSED_HUMAN
                    result.verdict_label = "PROCESSED HUMAN (Người làm - Kỹ thuật số)"
                    formant_val = getattr(metrics, "vocal_formant_variance", 0.0) or 0.0
                    safeguard_reason = (
                        f"[BẢO VỆ AUTO-TUNE PHÒNG THU]: Ca sĩ sử dụng kỹ thuật căn chỉnh cao độ số (Auto-Tune / Melodyne) trên nền tảng thanh quản sinh học tự nhiên "
                        f"(Formant Variance: {formant_val:.1f} Hz²). Không phải giọng hát tạo sinh AI."
                        if not is_en
                        else "[STUDIO AUTO-TUNE SAFEGUARD]: Artist uses studio pitch quantization (Auto-Tune/Melodyne) over natural biological vocal tract. Not generative AI voice."
                    )
                    result.reasons = [safeguard_reason] + (result.reasons or [])
                    result.confidence_score = max(0.90, result.confidence_score)
                    result.suspected_engine = "None"
                    result.consensus_is_ai = False
                    result.consensus_verdict = "PROCESSED_HUMAN"
                    return result

            # 1c. Bản thu có vocal người thật trên beat điện tử / Trap / Phonk / Clipped Master
            is_vocal_human_suspect_beat = (
                "vocal là người thật" in first_reason
                or "vocal là con người" in first_reason
                or "vocal là người" in first_reason
                or (
                    "người thật" in all_reasons_str
                    and any(
                        b in all_reasons_str for b in ["beat", "trap", "phonk", "808", "hoà âm"]
                    )
                )
            )
            # Bảo vệ Phonk / Clipped Master có giọng thật với phase coherence cao
            is_clean_phonk_vocal = (
                is_clipped
                and phase_coh >= 0.75
                and metrics.fakeprint_score < SAFEGUARD_FAKEPRINT_MODERATE
            )
            # KHÔNG HẠ CẤP nếu có bằng chứng tạo sinh đáng tin cậy (Stem Bleed cao, Fakeprint cao, hoặc AI Artist Project)
            has_explicit_ai_vocal_evidence = (
                is_heavy_neural_artifact
                or is_ai_dist
                or is_ai_artist_project
                or (stem_bleed_val >= 0.32 and metrics.fakeprint_score >= 0.25)
                or (
                    getattr(metrics, "modern_ai_vocal_suspect", False)
                    and metrics.fakeprint_score >= 0.30
                )
            )
            if (
                (is_vocal_human_suspect_beat or is_clean_phonk_vocal)
                and not has_explicit_ai_vocal_evidence
                and metrics.fakeprint_score < SAFEGUARD_FAKEPRINT_STRONG
            ):
                logger.info(
                    "Kích hoạt Trọng tài Hậu kiểm (Anti-FP): Vocal con người trên beat điện tử/trap '%s', hạ cấp về PROCESSED_HUMAN.",
                    track.track_title,
                )
                result.is_ai = False
                result.verdict_type = VerdictType.PROCESSED_HUMAN
                result.verdict_label = "PROCESSED HUMAN (Người làm - Kỹ thuật số)"
                safeguard_reason = (
                    "[BẢO VỆ VOCAL CON NGƯỜI]: Giọng hát chính là bản thu thực tế của ca sĩ con người trên nền hòa âm điện tử phòng thu. Không quy kết thành AI."
                    if not is_en
                    else "[HUMAN VOCAL SAFEGUARD]: Lead vocal is authentic human performance over digital electronic studio arrangement."
                )
                result.reasons = [safeguard_reason] + (result.reasons or [])
                result.confidence_score = max(0.90, result.confidence_score)
                result.suspected_engine = "None"
                result.consensus_is_ai = False
                result.consensus_verdict = "PROCESSED_HUMAN"
                return result

            # 1d. Bản thu phái sinh/remix có vocal người thật và chỉ số vật lý sạch
            is_catalog_or_batch_flag = any(
                kw in first_reason
                for kw in [
                    "phát hành hàng loạt",
                    "dự án âm nhạc",
                    "nhà phân phối",
                    "ai virtual project",
                    "bài số",
                ]
            )
            has_cutoff = getattr(metrics, "ultrasonic_cutoff_detected", False)
            rigidity = getattr(metrics, "pitch_rigidity_ratio", 0.0) or 0.0
            harm_ratio = getattr(metrics, "harmonic_ratio", 0.0) or 0.0
            is_ai_acoustic_signature = (
                getattr(metrics, "modern_ai_vocal_suspect", False)
                and metrics.fakeprint_score >= 0.35
            )

            is_derivative = is_derivative_or_remix_context(meta)
            # QUAN TRỌNG: Không hạ cấp nếu mô hình AI (Gemini) đã xác nhận vocal là do AI tạo sinh (tránh bỏ sót AI trong bản Remix)
            is_vocal_explicit_ai = any(
                kw in first_reason
                for kw in [
                    "vocal là ai",
                    "thành phần vocal là ai",
                    "vocal ai",
                    "giọng hát ai",
                    "giọng tổng hợp",
                    "ai sinh tự động",
                ]
            )
            stem_bleed_val = getattr(metrics, "stem_bleed_score", 0.0) or 0.0
            is_clean_physical = (
                not is_ai_dist
                and not is_catalog_or_batch_flag
                and not is_ai_acoustic_signature
                and metrics.fakeprint_score < SAFEGUARD_HUMAN_FAKEPRINT_MAX
                and not metrics.fakeprint_detected
                and stem_bleed_val < SAFEGUARD_HUMAN_STEM_BLEED_MAX
            )
            if (
                (is_derivative and not is_vocal_explicit_ai) or is_vocal_human_suspect_beat
            ) and is_clean_physical:
                logger.info(
                    "Kích hoạt Trọng tài Hậu kiểm (Anti-FP): Bản thu '%s' có chỉ số vật lý sạch, hạ cấp về PROCESSED_HUMAN.",
                    track.track_title,
                )
                result.is_ai = False
                result.verdict_type = VerdictType.PROCESSED_HUMAN
                result.verdict_label = "PROCESSED HUMAN (Người làm - Kỹ thuật số)"
                if is_en:
                    safeguard_reason = (
                        "[HUMAN MUSIC SAFEGUARD]: Recording exhibits clean physical metrics "
                        f"(Fakeprint: {metrics.fakeprint_score * 100:.1f}%, Stem Bleed: {stem_bleed_val:.2f}). "
                        "No generative AI model signatures detected."
                    )
                else:
                    safeguard_reason = (
                        "[BẢO VỆ NHẠC NGƯỜI]: Bản thu có các chỉ số vật lý sạch "
                        f"(Fakeprint: {metrics.fakeprint_score * 100:.1f}%, Stem Bleed: {stem_bleed_val:.2f}). "
                        "Không có dấu vết tạo sinh từ mô hình AI."
                    )
                result.reasons = [safeguard_reason] + (result.reasons or [])
                result.confidence_score = max(0.90, result.confidence_score)
                result.suspected_engine = "None"
                result.consensus_is_ai = False
                result.consensus_verdict = "PROCESSED_HUMAN"
                return result

        # 2. Safeguard Anti-FN (Bắt AI lẩn khuất - Đồng thuận đa tiêu chí)
        if not result.is_ai:
            stem_bleed = getattr(metrics, "stem_bleed_score", 0.0) or 0.0
            rigidity = getattr(metrics, "pitch_rigidity_ratio", 0.0) or 0.0
            has_cutoff = getattr(metrics, "ultrasonic_cutoff_detected", False)
            rolloff = metrics.spectral_rolloff_95_hz

            # Phân định bằng chứng sinh học thực tế từ đặc trưng âm học đo lường được
            # Căn cứ trên độ biến thiên formant thực nghiệm (vocal_formant_variance) và độ cứng cao độ (rigidity)
            # Không dùng văn bản hoa mỹ do LLM sinh ra để tránh bị tê liệt phán đoán âm học
            has_real_physical_bio_evidence = is_human_artist or (
                is_autotune
                and (getattr(metrics, "vocal_formant_variance", 0.0) or 0.0)
                >= SAFEGUARD_AUTOTUNE_FORMANT_MIN
                and (getattr(metrics, "pitch_rigidity_ratio", 0.0) or 0.0) <= 0.35
            )

            # 2a. Tiêu chí 1: AI thuần nhạc cụ / ambient (Chỉ áp dụng khi bản thu không có vocal)
            is_instrumental_track = bool(getattr(metrics, "is_instrumental", False))
            is_instrumental_ai = is_instrumental_track and rolloff < 6500.0 and rigidity >= 0.75

            # 2b. Tiêu chí 2: AI có dấu vân răng lược hoặc stem bleed cao áp đảo
            strong_physical_ai = (
                (
                    metrics.fakeprint_score >= SAFEGUARD_FAKEPRINT_MODERATE
                    and stem_bleed >= SAFEGUARD_STEM_BLEED_MODERATE
                )
                or (has_cutoff and metrics.fakeprint_score >= SAFEGUARD_FAKEPRINT_RELIABLE)
                or (
                    metrics.fakeprint_score >= SAFEGUARD_FAKEPRINT_STRONG
                    and stem_bleed >= SAFEGUARD_STEM_BLEED_STRONG
                )
            )

            # 2c. Tiêu chí 3: Đồng thuận đa chỉ số mức trung bình (Borderline)
            harm_ratio = getattr(metrics, "harmonic_ratio", 0.0) or 0.0
            borderline_ai = (
                rigidity >= 0.47
                and harm_ratio >= 0.80
                and (metrics.fakeprint_score >= 0.35 and stem_bleed >= 0.32)
            )

            # 2e. Tiêu chí 5: Đồng thuận thích ứng nén Lossy Streaming (Opus/YouTube cho Suno v3.5/v4)
            opus_streaming_consensus_ai = (
                rigidity >= OPUS_STREAMING_RIGIDITY_MIN  # 0.42
                and stem_bleed >= OPUS_STREAMING_STEM_BLEED_MIN  # 0.26
                and metrics.fakeprint_score >= OPUS_STREAMING_FAKEPRINT_MIN  # 0.22
            )

            # 2d. Tiêu chí 4: AI Vocal thế hệ mới (Modern AI Vocal / Ultrasonic Cutoff)
            is_modern_ai_acoustic = bool(getattr(metrics, "modern_ai_vocal_suspect", False))

            # Trọng tài Anti-FN can thiệp:
            # - Tuyệt đối không can thiệp nếu là nghệ sĩ người thật đã xác thực (trừ khi fakeprint cực đoan >= 0.85)
            # - Nếu có bằng chứng AI danh mục (is_ai_dist), AI nhạc cụ (is_instrumental_ai), hoặc AI vật lý mạnh (strong_physical_ai):
            #   Bằng chứng vật lý/danh mục có quyền phủ quyết (override) phán quyết sinh học của LLM.
            # - Nếu chỉ là bằng chứng mức trung bình (borderline_ai): Cần đảm bảo không có bằng chứng sinh học và không thuộc nhãn đĩa lớn.
            should_override_to_ai = False
            override_reason = ""

            is_en = (
                str(language).strip().lower().startswith("en")
                or "anh" in str(language).strip().lower()
            )
            if not is_human_artist:
                if is_ai_dist:
                    should_override_to_ai = True
                    if is_en:
                        override_reason = (
                            f"[AI CATALOG ALERT]: Release distributor belongs to known AI distributor catalog. "
                            f"Physical metrics: Fakeprint {metrics.fakeprint_score * 100:.1f}%, Stem Bleed {stem_bleed:.2f}."
                        )
                    else:
                        override_reason = (
                            f"[CẢNH BÁO DANH MỤC AI]: Bản phát hành thuộc danh mục nhà phân phối AI. "
                            f"Chỉ số vật lý: Fakeprint {metrics.fakeprint_score * 100:.1f}%, Stem Bleed {stem_bleed:.2f}."
                        )
                elif is_ai_artist_project:
                    if has_lossy_ai_evidence or is_ai_dist or not is_human_artist:
                        should_override_to_ai = True
                        if is_en:
                            override_reason = (
                                f"[AI VIRTUAL PROJECT VERIFIED]: Artist '{artist_str or track.artist}' matches AI virtual project catalog ('{ai_project_name}') "
                                f"with streaming-adapted acoustic evidence (Comb: {comb_sig * 100:.1f}%, Fakeprint: {metrics.fakeprint_score * 100:.1f}%)."
                            )
                        else:
                            override_reason = (
                                f"[DỰ ÁN AI ĐÃ ĐỐI SOÁT CATALOG]: Nghệ sĩ '{artist_str or track.artist}' thuộc danh mục dự án AI đã xác thực ('{ai_project_name}') "
                                f"kết hợp dấu hiệu âm học thích ứng (Comb: {comb_sig * 100:.1f}%, Fakeprint: {metrics.fakeprint_score * 100:.1f}%)."
                            )
                elif is_instrumental_ai:
                    should_override_to_ai = True
                    if is_en:
                        override_reason = (
                            "[AI INSTRUMENTAL ACOUSTIC ALERT]: Severe high-frequency rolloff deficiency and abnormal pitch rigidity "
                            f"(Rolloff: {rolloff:.0f} Hz, Rigidity: {rigidity:.2f}), characteristic of generative instrumental/ambient models."
                        )
                    else:
                        override_reason = (
                            "[CẢNH BÁO ÂM HỌC NHẠC CỤ AI]: Tần số suy giảm đột ngột và độ cứng cao bất thường "
                            f"(Rolloff: {rolloff:.0f} Hz, Rigidity: {rigidity:.2f}), đặc trưng của mô hình tạo sinh nhạc cụ/ambient."
                        )
                elif (
                    strong_physical_ai
                    or comb_sig >= comb_threshold
                    or (phase_coh < 0.55 and comb_sig >= 0.70)
                ):
                    should_override_to_ai = True
                    if is_en:
                        override_reason = (
                            "[AI PHYSICAL ACOUSTICS ALERT]: Physical mathematical evidence confirms prominent AI signatures "
                            f"(Comb: {comb_sig * 100:.1f}%, Fakeprint: {metrics.fakeprint_score * 100:.1f}%, Stem Bleed: {stem_bleed:.2f}). "
                            "Fourier deconvolution fakeprint and intermodulation stem bleed outweigh initial assessment."
                        )
                    else:
                        override_reason = (
                            "[CẢNH BÁO ÂM HỌC VẬT LÝ]: Bằng chứng vật lý toán học xác nhận dấu vết AI vượt trội "
                            f"(Comb: {comb_sig * 100:.1f}%, Fakeprint: {metrics.fakeprint_score * 100:.1f}%, Stem Bleed: {stem_bleed:.2f}). "
                            "Dấu vết kỹ thuật deconvolution và intermodulation stem bleed áp đảo phán quyết ban đầu."
                        )
                elif (
                    borderline_ai
                    and not has_real_physical_bio_evidence
                    and not is_major_exclusive_label
                ):
                    should_override_to_ai = True
                    if is_en:
                        override_reason = (
                            "[MULTI-CRITERIA CONSENSUS ALERT]: Detected consensus of AI physical metrics "
                            f"(Rigidity: {rigidity:.2f}, Fakeprint: {metrics.fakeprint_score * 100:.1f}%, Stem Bleed: {stem_bleed:.2f})."
                        )
                    else:
                        override_reason = (
                            "[CẢNH BÁO ĐỒNG THUẬN ĐA TIÊU CHÍ]: Phát hiện đồng thuận các chỉ số vật lý AI "
                            f"(Rigidity: {rigidity:.2f}, Fakeprint: {metrics.fakeprint_score * 100:.1f}%, Stem Bleed: {stem_bleed:.2f})."
                        )
                elif (
                    opus_streaming_consensus_ai
                    and not has_real_physical_bio_evidence
                    and not is_major_exclusive_label
                    and not is_autotune
                ):
                    should_override_to_ai = True
                    if is_en:
                        override_reason = (
                            "[OPUS STREAMING CONSENSUS ALERT]: Detected streaming-adapted consensus of AI physical metrics "
                            f"(Rigidity: {rigidity:.2f} >= 0.42, Stem Bleed: {stem_bleed:.2f} >= 0.26, Fakeprint: {metrics.fakeprint_score * 100:.1f}% >= 22.0%)."
                        )
                    else:
                        override_reason = (
                            "[CẢNH BÁO ĐỒNG THUẬN OPUS STREAMING]: Phát hiện đồng thuận các chỉ số vật lý AI thích ứng nén mạng "
                            f"(Rigidity: {rigidity:.2f} >= 0.42, Stem Bleed: {stem_bleed:.2f} >= 0.26, Fakeprint: {metrics.fakeprint_score * 100:.1f}% >= 22.0%)."
                        )
                elif (
                    is_autotune
                    and not is_ai_dist
                    and not is_heavy_neural_artifact
                    and metrics.fakeprint_score < SAFEGUARD_FAKEPRINT_OVERRIDE_HIGH
                ):
                    # BẢO VỆ MẠNH CHO AUTO-TUNE PHÒNG THU: Ngăn chặn override sang AI khi không có dấu hiệu nơ-ron nặng
                    logger.info(
                        "Phát hiện Auto-Tune phòng thu mộc trên '%s', bảo lưu phán quyết Người.",
                        track.track_title,
                    )
                    should_override_to_ai = False
                elif (
                    is_modern_ai_acoustic
                    and not has_real_physical_bio_evidence
                    and not is_human_artist
                    and not is_major_exclusive_label
                ):
                    # CHỐNG VU OAN: Yêu cầu bằng chứng đồng thuận kép hoặc catalog AI để tránh vu oan nhạc người lossy streaming
                    has_verified_modern_ai = (
                        (metrics.fakeprint_score >= 0.35 and stem_bleed >= 0.28)
                        or (comb_sig >= 0.70)
                        or is_ai_dist
                        or is_ai_artist_project
                    )
                    if has_verified_modern_ai:
                        should_override_to_ai = True
                        if is_en:
                            override_reason = (
                                "[MODERN AI VOCAL ALERT]: Detected ultrasonic frequency cutoff or severe high-frequency roll-off "
                                f"combined with vocal pitch rigidity (Rigidity: {rigidity * 100:.1f}%, Rolloff: {rolloff:.0f} Hz), "
                                "characteristic of modern neural diffusion vocal models (Suno/Udio). "
                                "Overrides initial false perception of natural vocal tract."
                            )
                        else:
                            override_reason = (
                                "[CẢNH BÁO AI VOCAL ĐỜI MỚI]: Phát hiện vết cắt tần số siêu âm hoặc suy giảm dải cao nghiêm trọng "
                                f"kết hợp độ cứng cao độ giọng hát (Rigidity: {rigidity * 100:.1f}%, Rolloff: {rolloff:.0f} Hz), "
                                "đặc trưng của mô hình thanh nhạc neural diffusion (Suno/Udio). "
                                "Phủ quyết nhận định nhầm lẫn ban đầu về thanh quản sinh học."
                            )
                    elif metrics.fakeprint_score >= 0.32 and stem_bleed >= 0.28:
                        # Vùng mâu thuẫn tín hiệu -> VÙNG XÁM UNCERTAIN
                        logger.info(
                            "Kích hoạt Trọng tài Hậu kiểm: Mâu thuẫn tín hiệu biên trên '%s', gán nhãn UNCERTAIN.",
                            track.track_title,
                        )
                        result.is_ai = False
                        result.verdict_type = VerdictType.UNCERTAIN
                        result.verdict_label = "UNCERTAIN (Chưa thể kết luận - Cần thẩm định)"
                        uncertain_reason = (
                            "[CHƯA THỂ KẾT LUẬN]: Dải cao sụt giảm và cao độ phẳng nhưng chưa đủ căn cứ toán học khẳng định AI. Cần chuyên viên thẩm định lại."
                            if not is_en
                            else "[UNCERTAIN - REVIEW REQUIRED]: High frequency rolloff and pitch rigidity detected but insufficient mathematical proof of AI. Manual review required."
                        )
                        result.reasons = [uncertain_reason] + (result.reasons or [])
                        result.confidence_score = 0.55
                        result.suspected_engine = "None"
                        result.consensus_is_ai = False
                        result.consensus_verdict = "UNCERTAIN"
                        return result

            if should_override_to_ai:
                logger.info(
                    "Kích hoạt Trọng tài Hậu kiểm (Anti-FN): Bản thu '%s' có bằng chứng vật lý AI / danh mục vượt trội, nâng cấp lên AI.",
                    track.track_title,
                )
                result.is_ai = True
                result.verdict_type = VerdictType.HYBRID_AI
                result.verdict_label = "HYBRID / AI-ASSISTED (Bán nhân tạo)"
                result.reasons = [override_reason] + (result.reasons or [])
                if not result.suspected_engine or result.suspected_engine == "None":
                    result.suspected_engine = "Suno/Udio"
                result.confidence_score = max(0.90, result.confidence_score)

        # 3. Kích hoạt Vùng xám theo dải Confidence Score [UNCERTAIN_CONFIDENCE_MIN, UNCERTAIN_CONFIDENCE_MAX]
        is_en_lang = (
            str(language).strip().lower().startswith("en") or "anh" in str(language).strip().lower()
        )
        if UNCERTAIN_CONFIDENCE_MIN <= result.confidence_score <= UNCERTAIN_CONFIDENCE_MAX:
            if (
                not is_human_artist
                and not is_ai_dist
                and not is_major_exclusive_label
                and result.verdict_type != VerdictType.UNCERTAIN
            ):
                logger.info(
                    "Kích hoạt Trọng tài Hậu kiểm: Độ tự tin %.2f rơi vào vùng xám, chuyển về UNCERTAIN.",
                    result.confidence_score,
                )
                result.is_ai = False
                result.verdict_type = VerdictType.UNCERTAIN
                result.verdict_label = "UNCERTAIN (Chưa thể kết luận - Cần thẩm định)"
                uncertain_reason = (
                    "[CHƯA THỂ KẾT LUẬN]: Độ tin cậy nằm trong vùng phân định xám (48% - 65%). Khuyến nghị chuyên viên nghe lại."
                    if not is_en_lang
                    else "[UNCERTAIN - REVIEW REQUIRED]: Confidence score is within the grey zone (48% - 65%). Manual review recommended."
                )
                result.reasons = [uncertain_reason] + (result.reasons or [])
                result.suspected_engine = "None"

        result.consensus_is_ai = result.is_ai
        result.consensus_verdict = (
            result.verdict_type.value
            if hasattr(result.verdict_type, "value")
            else str(result.verdict_type)
        )
        return result

    def detect_query(
        self,
        query: str,
        model_override: str | None = None,
        force_rescan: bool = False,
        language: str = "vi",
        enable_spotify: bool = True,
        api_key_override: str | None = None,
    ) -> DetectionResult:
        """Phân giải chuỗi query tự do qua IInputResolver và thực hiện nhận diện bài hát."""
        track = call_with_supported_kwargs(
            self.resolver.resolve_track,
            query,
            enable_spotify=enable_spotify,
        )
        return self.detect_single(
            track,
            model_override=model_override,
            force_rescan=force_rescan,
            language=language,
            enable_spotify=enable_spotify,
            api_key_override=api_key_override,
        )
