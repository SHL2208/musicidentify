"""Tầng 3: Phân loại Song Type bằng Gemini Text-Only theo lô (20 bài/request).

Chỉ gửi metadata văn bản (title, artist, gợi ý rule, bằng chứng Deezer/iTunes),
KHÔNG gửi audio -> tốc độ nhanh, chi phí thấp, structured JSON output.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from ..core.config import (
    GEMINI_API_KEYS,
    SONG_TYPE_LLM_BATCH_SIZE,
    SONG_TYPE_LLM_MODEL,
)
from ..core.models.song_type import OriginCandidate, SongType

logger = logging.getLogger(__name__)


@dataclass
class LLMTrackInput:
    """Dữ liệu đầu vào cho 1 bài hát gửi lên Gemini Text-Only."""

    index: int
    title: str
    artist: str = ""
    release_date: str | None = None
    prior_hint: str = ""
    candidates: list[OriginCandidate] = field(default_factory=list)


@dataclass
class LLMVerdict:
    """Kết quả phán đoán của Gemini cho 1 bài hát."""

    index: int
    song_type: SongType
    confidence: float
    original_artist: str | None = None
    reason_vi: str = ""


class _SingleSongTypeSchema(BaseModel):
    index: int = Field(description="Chỉ số index gốc của bài hát trong danh sách đầu vào")
    song_type: str = Field(
        description="Một trong 5 giá trị: ORIGINAL, REMIX, COVER, LIVE, UNCERTAIN"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Độ tin cậy từ 0.0 đến 1.0")
    original_artist: str | None = Field(
        default=None,
        description="Tên nghệ sĩ gốc (nếu là COVER hoặc biết chắc; để null nếu không rõ)",
    )
    reason_vi: str = Field(description="Lý do phân loại ngắn gọn bằng tiếng Việt (1 câu)")


class _BatchSongTypeSchema(BaseModel):
    items: list[_SingleSongTypeSchema]


def _parse_song_type_str(val: str | None) -> SongType:
    s = str(val or "").strip().upper()
    if s in ("REMAKE", "REMAKE/REMIX", "REMIX"):
        return SongType.REMIX
    if s in ("ORIGINAL", "COVER", "LIVE", "UNCERTAIN"):
        return SongType(s)
    return SongType.UNCERTAIN


class SongTypeLLMClassifier:
    """Gọi Gemini Text-Only theo lô để phân loại Song Type với failover đa API key."""

    def __init__(
        self,
        api_keys: list[str] | None = None,
        model_name: str | None = None,
        batch_size: int = SONG_TYPE_LLM_BATCH_SIZE,
        timeout_ms: int = 30000,
        client_factory: Any = None,
    ):
        raw_keys = api_keys if api_keys is not None else GEMINI_API_KEYS
        self.api_keys: list[str] = [k.strip() for k in raw_keys if k and str(k).strip()]
        self.model_name = (model_name or SONG_TYPE_LLM_MODEL).strip()
        self.batch_size = max(1, min(int(batch_size), 40))
        self.timeout_ms = int(timeout_ms)
        self._client_factory = client_factory
        self._clients: dict[str, Any] = {}
        self._client_lock = threading.Lock()

    def _get_client(self, key: str) -> Any:
        if not key:
            return None
        with self._client_lock:
            if key in self._clients:
                return self._clients[key]
            try:
                if self._client_factory is not None:
                    client = self._client_factory(key)
                else:
                    from google import genai

                    client = genai.Client(api_key=key)
                self._clients[key] = client
                return client
            except Exception as exc:
                logger.warning("[SongTypeLLMClassifier] Lỗi khởi tạo GenAI Client: %s", exc)
                return None

    @staticmethod
    def _build_prompt(batch: list[LLMTrackInput]) -> str:
        payload_rows: list[dict[str, Any]] = []
        for item in batch:
            top_cands = [
                {
                    "title": c.title,
                    "artist": c.artist,
                    "release_date": c.release_date,
                    "rank": c.rank,
                    "provider": c.provider,
                }
                for c in item.candidates[:3]
            ]
            row_dict: dict[str, Any] = {
                "index": item.index,
                "title": item.title,
                "artist": item.artist,
                "public_catalog_candidates": top_cands,
            }
            if item.release_date:
                row_dict["input_release_date"] = item.release_date
            if item.prior_hint:
                row_dict["note"] = item.prior_hint
            payload_rows.append(row_dict)

        return (
            "Bạn là chuyên gia dữ liệu âm nhạc (đặc biệt am hiểu V-Pop, Bolero, Nhạc Trẻ Việt Nam, "
            "Nhạc Hoa lời Việt, US-UK, K-Pop).\n"
            "Hãy phân loại từng bài hát dưới đây vào đúng 1 trong 5 nhãn:\n"
            "- ORIGINAL: Tác phẩm chính chủ do ca sĩ/nghệ sĩ gốc phát hành (bao gồm các ca khúc mới của nghệ sĩ indie/trẻ).\n"
            "- REMIX: Bản phối lại / làm lại (Remake, Remix, EDM, Vinahouse, Lofi, Slowed, Speed up, Mashup, Beat/Instrumental, hoặc bản phối đổi thể loại trong ngoặc như Rumba, Cha Cha Cha, RnB Soul, Pop Ballad, Slap House, Cinematic, Mixset, Deluxe).\n"
            "- COVER: Bản hát lại của ca sĩ khác (kể cả khi tiêu đề KHÔNG ghi chữ 'cover' nhưng bài hát thực sự là bản hát lại của một ca khúc nổi tiếng/kinh điển V-Pop, Bolero, Nhạc Hoa lời Việt, US-UK, K-Pop của nghệ sĩ khác).\n"
            "- LIVE: Bản thu âm trực tiếp tại sân khấu / concert / live session / live acoustic của ca sĩ gốc.\n"
            "- UNCERTAIN: Thực sự xung đột/mơ hồ không đủ căn cứ chắc chắn (chỉ dùng khi confidence < 0.60).\n\n"
            "NGUYÊN TẮC QUAN TRỌNG:\n"
            "1. PHÂN BIỆT TÊN BÀI NGẮN VS TÊN BÀI DÀI ĐẶC TRƯNG:\n"
            "   - Chỉ áp dụng cảnh giác 'trùng tên ngẫu nhiên' cho tên bài NGẮN/PHỔ THÔNG (1–3 từ, VD: 'Xa', 'Phantom', 'An Nhiên', 'Mưa').\n"
            "   - Với TÊN BÀI DÀI, ĐẶC TRƯNG (>= 4 từ) trùng khớp với ca khúc V-Pop / Bolero / Nhạc Hoa lời Việt / US-UK / K-Pop đã nổi tiếng trước đó của nghệ sĩ khác (VD: 'Hoa Nở Không Màu', 'Kỳ Vọng Sai Lầm', 'Ngày Mai Em Đi Mất', 'Sau Lưng Anh Có Ai Kìa', 'Chúng Ta Là Gì Của Nhau', 'Nỗi Buồn Chim Sáo') -> KHÔNG suy diễn là trùng tên ngẫu nhiên; hãy phân loại COVER (trừ khi nghệ sĩ đầu vào chính là ca sĩ gốc).\n"
            "2. NGHỆ SĨ DẠNG KÊNH / STUDIO PHÁT HÀNH LẠI ('Media', 'Music', 'Channel', 'Studio', 'Entertainment'...) HOẶC CÓ GỢI Ý ALBUM COVER TRONG 'note' (cùng nghệ sĩ có bài khác đã xác định COVER trong lô, hoặc cùng tên bài xuất hiện ở nhiều nghệ sĩ trong cùng lô): kiểm tra thật kỹ ca sĩ gốc theo kiến thức âm nhạc thay vì mặc định ORIGINAL.\n"
            "3. LIÊN KHÚC ('Lk', 'Liên khúc', 'Medley'): nếu chắc chắn hát lại liên khúc bài của nghệ sĩ khác -> COVER; nếu chắc chắn ca sĩ tự hát liên khúc hit của chính mình -> ORIGINAL; nếu KHÔNG CHẮC CHẮN -> lập tức gán UNCERTAIN (confidence < 0.60).\n"
            "4. DÂN CA / QUAN HỌ / CHÈO CỔ / CẢI LƯƠNG / NHẠC TRUYỀN THỐNG (không có tác giả/ca sĩ gốc hiện đại cụ thể do nghệ sĩ thể hiện lại) -> gán UNCERTAIN (confidence < 0.60) để người duyệt xác nhận, không ép sang ORIGINAL hay COVER.\n"
            "5. Nếu là bài hát mới của nghệ sĩ trẻ/indie chỉ trùng tên bài ngắn/vô danh hoặc khác hẳn thể loại/ngôn ngữ -> phân loại ORIGINAL.\n"
            "6. Không bịa đặt nghệ sĩ gốc nếu không chắc chắn (để original_artist = null). Trả về đầy đủ mọi index, lý do tiếng Việt ngắn gọn 1 câu.\n\n"
            f"DANH SÁCH CẦN PHÂN LOẠI:\n{json.dumps(payload_rows, ensure_ascii=False)}"
        )

    def _get_candidate_keys(self) -> list[str]:
        candidate_keys = list(self.api_keys)
        if not candidate_keys:
            from ..core.config import get_configured_gemini_api_keys

            candidate_keys = get_configured_gemini_api_keys()
        return candidate_keys

    def _classify_chunk(
        self, chunk: list[LLMTrackInput], start_key_idx: int = 0
    ) -> dict[int, LLMVerdict]:
        candidate_keys = self._get_candidate_keys()
        if not candidate_keys:
            logger.warning("[SongTypeLLMClassifier] Không có Gemini API key khả dụng.")
            return {}

        # Xoay vòng thứ tự key theo start_key_idx để phân tán tải đều khi chạy song song
        n_keys = len(candidate_keys)
        rotated_keys = [candidate_keys[(start_key_idx + i) % n_keys] for i in range(min(n_keys, 3))]

        prompt = self._build_prompt(chunk)
        config: Any
        try:
            from google.genai import types

            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_BatchSongTypeSchema,
                temperature=0.0,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
            )
        except Exception:
            config = None

        for key in rotated_keys:
            client = self._get_client(key)
            if not client:
                continue
            try:
                kwargs: dict[str, Any] = {"model": self.model_name, "contents": [prompt]}
                if config is not None:
                    kwargs["config"] = config
                resp = client.models.generate_content(**kwargs)
                raw_text = getattr(resp, "text", None) or ""
                if not raw_text.strip():
                    continue
                parsed = json.loads(raw_text)
                items_list = parsed.get("items") if isinstance(parsed, dict) else parsed
                if not isinstance(items_list, list):
                    continue
                verdicts: dict[int, LLMVerdict] = {}
                for row in items_list:
                    if not isinstance(row, dict) or "index" not in row:
                        continue
                    idx = int(row["index"])
                    conf = float(row.get("confidence", 0.5) or 0.5)
                    conf = max(0.0, min(1.0, conf))
                    verdicts[idx] = LLMVerdict(
                        index=idx,
                        song_type=_parse_song_type_str(row.get("song_type")),
                        confidence=conf,
                        original_artist=(
                            str(row["original_artist"]).strip()
                            if row.get("original_artist")
                            else None
                        ),
                        reason_vi=str(row.get("reason_vi") or "").strip(),
                    )
                return verdicts
            except Exception as exc:
                logger.warning("[SongTypeLLMClassifier] Lỗi gọi Gemini chunk: %s", exc)
                continue
        return {}

    def classify_batch(self, items: list[LLMTrackInput]) -> dict[int, LLMVerdict]:
        """Phân loại danh sách bài hát theo từng lô batch_size, chạy song song theo pool API keys."""
        if not items:
            return {}
        chunks = [
            items[start : start + self.batch_size]
            for start in range(0, len(items), self.batch_size)
        ]
        if len(chunks) == 1:
            return self._classify_chunk(chunks[0], start_key_idx=0)

        n_keys = max(1, len(self._get_candidate_keys()))
        workers = min(len(chunks), n_keys, 4)
        all_verdicts: dict[int, LLMVerdict] = {}
        if workers <= 1:
            for idx, chunk in enumerate(chunks):
                all_verdicts.update(self._classify_chunk(chunk, start_key_idx=idx))
            return all_verdicts

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._classify_chunk, chunk, idx): idx
                for idx, chunk in enumerate(chunks)
            }
            for fut in as_completed(futures):
                try:
                    all_verdicts.update(fut.result())
                except Exception as exc:
                    logger.warning("[SongTypeLLMClassifier] Lỗi song song chunk: %s", exc)
        return all_verdicts
