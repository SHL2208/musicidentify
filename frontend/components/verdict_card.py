import html
import re

import streamlit as st
import streamlit.components.v1 as components

from backend.core.models.entities import DetectionResult, VerdictType, WorkType


def _esc(val: object) -> str:
    """Escape HTML để phòng chống XSS khi render dữ liệu ngoại sinh qua unsafe_allow_html."""
    return html.escape(str(val or ""), quote=True)


def _safe_http_url(url: str | None) -> str:
    """Chỉ chấp nhận liên kết http/https hợp lệ (chặn javascript:, data:, ...)."""
    raw = (url or "").strip()
    return _esc(raw) if raw.startswith(("https://", "http://")) else ""


def render_verdict_card(result: DetectionResult):
    """Hiển thị thẻ phán quyết kép: Đánh giá Model AI & Kết luận Tổng hợp."""
    v_type = result.verdict_type

    # 1. Cấu hình giao diện cho Cột 2 (Kết luận Tổng hợp)
    if v_type == VerdictType.CONFIRMED_HUMAN:
        box_class = "verdict-box-human"
        title_color = "#10B981"
        icon = "🧑‍🎤"
        tier_title = "CONFIRMED HUMAN (Con người sáng tác & Biểu diễn)"
        desc = "Âm thanh tự nhiên, dải tần thoáng rộng, không phát hiện dấu vết sinh sóng AI."
    elif v_type == VerdictType.PROCESSED_HUMAN:
        box_class = "verdict-box-processed"
        title_color = "#F59E0B"
        icon = "🎛️"
        tier_title = "PROCESSED HUMAN (Người làm - Can thiệp phòng thu/Kỹ thuật số)"
        desc = "Ca sĩ người thật có can thiệp Auto-Tune/EDM/nén OTT hoặc codec YouTube Opus/AAC."
    elif v_type == VerdictType.HYBRID_AI:
        box_class = "verdict-box-hybrid"
        title_color = "#F97316"
        icon = "🧬"
        tier_title = "HYBRID / AI-ASSISTED (Tác phẩm lai ghép Người & AI)"
        desc = "Sự kết hợp giữa người hòa âm và vocal AI clone, hoặc ca sĩ thật hát trên beat sinh từ AI."
    elif v_type == VerdictType.AI_GENERATED:
        box_class = "verdict-box-ai"
        title_color = "#EF4444"
        icon = "🤖"
        tier_title = "AI-GENERATED (Nhạc sinh hoàn toàn bằng AI)"
        desc = "Tác phẩm sinh trực tiếp từ các mô hình Suno/Udio (hòa bệt âm sắc, dính noise cymbals, phổ răng lược)."
    elif v_type == VerdictType.UNCERTAIN:
        box_class = "verdict-box-uncertain"
        title_color = "#94A3B8"
        icon = "❔"
        tier_title = "UNCERTAIN (Chưa đủ căn cứ kết luận)"
        desc = "Dữ liệu âm thanh chưa đủ rõ ràng, bị nhiễu nặng hoặc có dấu hiệu mâu thuẫn để phân loại chắc chắn."
    else:
        box_class = "verdict-box-ai"
        title_color = "#EF4444"
        icon = "❌"
        tier_title = "ERROR (Lỗi thẩm định)"
        desc = "Có lỗi kỹ thuật xảy ra trong quá trình xử lý bài hát này."

    # 2. Cấu hình giao diện cho Cột 1 (Đánh giá Model AI)
    ai_raw_is_ai = getattr(result, "ai_model_is_ai", result.is_ai)
    ai_raw_verdict = getattr(result, "ai_model_verdict", None) or (
        "AI_GENERATED" if ai_raw_is_ai else "CONFIRMED_HUMAN"
    )
    if ai_raw_is_ai:
        ai_box_class = "verdict-box-ai"
        ai_color = "#EF4444"
        ai_icon = "🤖"
        ai_title = f"AI MODEL: {ai_raw_verdict}"
        ai_desc = "Mô hình AI phân tích tín hiệu nhận diện các đặc trưng sinh sóng nhân tạo."
    else:
        ai_box_class = "verdict-box-human"
        ai_color = "#10B981"
        ai_icon = "🧑‍🎤"
        ai_title = f"AI MODEL: {ai_raw_verdict}"
        ai_desc = "Mô hình AI nhận định âm thanh tự nhiên mang đặc tính thanh nhạc của con người."

    # Bảng phân tích kép (Dual Verdict Display)
    st.markdown("#### 🎯 Kết Quả Đối Soát Kép (Dual Output)")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
        <div class="{ai_box_class}" style="min-height: 220px;">
            <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; color: #94A3B8; letter-spacing: 0.05em; margin-bottom: 0.2rem;">
                Cột 1: Đánh Giá Model AI
            </div>
            <div class="verdict-title" style="color: {ai_color}; font-size: 1.35rem;">
                {ai_icon} {_esc(ai_title)}
            </div>
            <div style="font-size: 1.05rem; font-weight: 600; margin-top: 0.4rem;">
                Phân loại thô: <span style="color: {ai_color};">{"Có yếu tố AI" if ai_raw_is_ai else "Con người"}</span>
            </div>
            <div style="margin-top: 0.6rem; font-size: 0.9rem; color: #CBD5E1;">{ai_desc}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        consensus_text = getattr(result, "consensus_verdict", None) or tier_title
        st.markdown(
            f"""
        <div class="{box_class}" style="min-height: 220px;">
            <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; color: #94A3B8; letter-spacing: 0.05em; margin-bottom: 0.2rem;">
                Cột 2: Kết Luận Tổng Hợp
            </div>
            <div class="verdict-title" style="color: {title_color}; font-size: 1.35rem;">
                {icon} {_esc(consensus_text)}
            </div>
            <div style="font-size: 1.05rem; font-weight: 700; margin-top: 0.4rem;">
                Độ tin cậy: <span style="color: {title_color};">{result.confidence_score * 100:.1f}%</span>
            </div>
            <div class="badge-engine">Mô hình nghi vấn: {_esc(result.suspected_engine)}</div>
            <div style="margin-top: 0.6rem; font-size: 0.9rem; color: #CBD5E1;">{desc}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # Cảnh báo nếu có sự điều chỉnh giữa Model AI và Tiêu chí tổng hợp
    if ai_raw_is_ai != result.is_ai:
        st.info(
            f"ℹ️ **Điều chỉnh qua Tiêu chí cứng:** Model AI nhận định là `{ai_raw_verdict}`, "
            f"nhưng Kết luận Tổng hợp được xác lập là `{result.verdict_label}` nhờ bộ lọc kiểm định nguồn âm/nghệ sĩ/vật lý âm học."
        )

    # 3. Thẻ thẩm định Tác phẩm (Original vs Cover vs Remix)
    w_type = getattr(result, "work_type", WorkType.UNCERTAIN)
    orig_artist = getattr(result, "original_artist", None)
    orig_title = getattr(result, "original_song_title", None)
    cov_performer = getattr(result, "cover_performer", None)

    if w_type == WorkType.ORIGINAL:
        work_color = "#10B981"
        work_bg = "rgba(16, 185, 129, 0.12)"
        work_border = "rgba(16, 185, 129, 0.35)"
        work_icon = "💿"
        work_title = "ORIGINAL SONG (Tác phẩm chính chủ)"
        work_desc = (
            "Tác phẩm nguyên tác do chính tác giả / ca sĩ gốc thể hiện và phát hành chính thức."
        )
    elif w_type == WorkType.COVER:
        work_color = "#A855F7"
        work_bg = "rgba(168, 85, 247, 0.12)"
        work_border = "rgba(168, 85, 247, 0.35)"
        work_icon = "🎙️"
        suffix_artist = f" - Nghệ sĩ gốc: {orig_artist}" if orig_artist else ""
        work_title = f"COVER VERSION (Bản hát lại{suffix_artist})"
        perf_info = f" do {cov_performer} thể hiện" if cov_performer else ""
        song_info = f" ca khúc '{orig_title}'" if orig_title else " ca khúc"
        work_desc = f"Bản thể hiện lại{song_info}{perf_info}."
    elif w_type == WorkType.REMIX:
        work_color = "#06B6D4"
        work_bg = "rgba(6, 182, 212, 0.12)"
        work_border = "rgba(6, 182, 212, 0.35)"
        work_icon = "🎛️"
        work_title = "REMIX / PHÁI SINH (Phối khí mới - Giữ vocal gốc)"
        work_desc = "Bản phối lại (EDM, Vinahouse, Lo-Fi) sử dụng lại bản thu giọng hát của ca sĩ chính chủ."
    else:
        work_color = "#94A3B8"
        work_bg = "rgba(148, 163, 184, 0.12)"
        work_border = "rgba(148, 163, 184, 0.35)"
        work_icon = "❔"
        work_title = "UNCERTAIN (Chưa đủ thông tin đối chứng tác phẩm)"
        work_desc = "Chưa có đủ siêu dữ liệu hoặc bản thu đối chứng để khẳng định là nguyên tác hay bản cover."

    meta_badges = []
    if getattr(result, "song_type", None):
        meta_badges.append(
            f'<span style="background: rgba(255,255,255,0.08); padding: 4px 10px; border-radius: 6px; font-size: 0.85rem; color: #A7F3D0; border: 1px solid rgba(167, 243, 208, 0.2);">🏷️ Loại: <b>{_esc(result.song_type)}</b></span>'
        )
    if getattr(result, "distributor", None):
        meta_badges.append(
            f'<span style="background: rgba(255,255,255,0.08); padding: 4px 10px; border-radius: 6px; font-size: 0.85rem; color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.2);">🏢 Phân phối: <b>{_esc(result.distributor)}</b></span>'
        )
    if getattr(result, "release_date", None):
        meta_badges.append(
            f'<span style="background: rgba(255,255,255,0.08); padding: 4px 10px; border-radius: 6px; font-size: 0.85rem; color: #FBBF24; border: 1px solid rgba(251, 191, 36, 0.2);">📅 Phát hành: <b>{_esc(result.release_date)}</b></span>'
        )
    badges_html = (
        f'<div style="margin-top: 0.75rem; display: flex; gap: 0.5rem; flex-wrap: wrap;">{"".join(meta_badges)}</div>'
        if meta_badges
        else ""
    )

    st.markdown(
        f"""
        <div style="margin-top: 1rem; padding: 1rem 1.25rem; border-radius: 12px; background: {work_bg}; border: 1px solid {work_border};">
            <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; color: #94A3B8; letter-spacing: 0.05em; margin-bottom: 0.2rem;">
                Thẩm Định Bản Quyền & Tác Phẩm (Original vs Cover)
            </div>
            <div style="font-size: 1.2rem; font-weight: 700; color: {work_color}; margin-top: 0.2rem;">
                {work_icon} {_esc(work_title)}
            </div>
            <div style="font-size: 0.95rem; color: #E2E8F0; margin-top: 0.4rem;">
                {_esc(work_desc)}
            </div>
            {badges_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3b. Khối Bản Ghi & Trình Phát Spotify (Spotify Card & Embed Player)
    spotify_url = getattr(result, "spotify_url", None)
    spotify_meta = getattr(result, "spotify_metadata", {}) or {}
    if spotify_url:
        spot_title = spotify_meta.get("title") or result.track_title
        spot_artist = (
            spotify_meta.get("artist")
            or getattr(result, "original_artist", None)
            or getattr(result, "cover_performer", None)
            or ""
        )
        spot_album = spotify_meta.get("album")
        spot_cover = spotify_meta.get("cover_url")
        album_text = f" | Album: <i>{_esc(spot_album)}</i>" if spot_album else ""

        safe_cover_url = _safe_http_url(spot_cover)
        cover_img_html = ""
        if safe_cover_url:
            cover_img_html = f'<img src="{safe_cover_url}" style="width: 58px; height: 58px; border-radius: 8px; object-fit: cover; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">'

        safe_spotify_href = _safe_http_url(spotify_url)
        spotify_btn_html = (
            f"""
                <div>
                    <a href="{safe_spotify_href}" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">
                        <button style="background: #1DB954; color: #000000; font-weight: 700; border: none; border-radius: 20px; padding: 8px 18px; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; box-shadow: 0 4px 14px rgba(30, 215, 96, 0.35);">
                            <span>Mở trên Spotify</span> ↗
                        </button>
                    </a>
                </div>
            """
            if safe_spotify_href
            else ""
        )

        st.markdown(
            f"""
        <div style="margin-top: 1rem; padding: 1rem 1.25rem; border-radius: 12px; background: rgba(30, 215, 96, 0.08); border: 1px solid rgba(30, 215, 96, 0.35);">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem;">
                <div style="display: flex; align-items: center; gap: 1rem;">
                    {cover_img_html}
                    <div>
                        <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; color: #1DB954; letter-spacing: 0.05em;">
                            🟢 Bản Ghi Spotify Chính Thức
                        </div>
                        <div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-top: 0.15rem;">
                            🎧 {_esc(spot_title)}
                        </div>
                        <div style="font-size: 0.9rem; color: #CBD5E1; margin-top: 0.15rem;">
                            Nghệ sĩ: <b>{_esc(spot_artist or "Chính chủ")}</b>{album_text}
                        </div>
                    </div>
                </div>
                {spotify_btn_html}
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.caption("🔗 **Link Spotify (dạng text để sao chép):**")
        st.code(spotify_url, language=None)

        # Nhúng Spotify Embed iFrame nếu có link bài hát (track id)
        track_match = re.search(r"track/([a-zA-Z0-9]+)", spotify_url)
        if track_match:
            tr_id = track_match.group(1)
            embed_url = f"https://open.spotify.com/embed/track/{tr_id}?utm_source=generator&theme=0"
            st.write("")
            components.iframe(embed_url, height=152, scrolling=False)

    # 4. Phản hồi con người & Gắn nhãn nhanh vào Database
    candidate_artist = ""
    if getattr(result, "cover_performer", None):
        candidate_artist = str(result.cover_performer).strip()
    elif getattr(result, "original_artist", None):
        candidate_artist = str(result.original_artist).strip()
    elif " - " in (result.track_title or ""):
        parts = result.track_title.split(" - ")
        candidate_artist = parts[0].strip()

    st.markdown("---")
    st.markdown("##### ⚡ Phản Hồi & Gắn Nhãn Nhanh Vào Database")
    col_act1, col_act2 = st.columns(2)

    with col_act1:
        with st.popover("👤 Đánh dấu Ca sĩ Người Thật", use_container_width=True):
            st.markdown("**Thêm vào bảng `verified_human_artists`**")
            artist_input = st.text_input(
                "Tên ca sĩ / nghệ sĩ:",
                value=candidate_artist,
                key=f"input_human_{result.track_id}",
            )
            aliases_input = st.text_input(
                "Bí danh / Aliases (phân cách dấu phẩy, tùy chọn):",
                placeholder="vd: Tùng Núi, Sơn Tùng",
                key=f"input_alias_{result.track_id}",
            )
            if st.button(
                "Lưu Ca sĩ Người Thật",
                key=f"btn_save_human_{result.track_id}",
                use_container_width=True,
            ):
                if not artist_input.strip():
                    st.warning("Vui lòng nhập tên ca sĩ!")
                else:
                    try:
                        from frontend.services.backend_client import BackendClient

                        client = BackendClient()
                        ok = client.add_verified_human_artist(
                            name=artist_input.strip(),
                            aliases=aliases_input.strip() or None,
                        )
                        if ok:
                            st.success(f"Đã lưu ca sĩ '{artist_input}' vào DB & cập nhật cache!")
                        else:
                            st.error("Không thể lưu (DB offline hoặc lỗi kết nối).")
                    except Exception as e:
                        st.error(f"Lỗi: {e}")

    with col_act2:
        with st.popover("🤖 Đánh dấu Dự án AI", use_container_width=True):
            st.markdown("**Thêm vào bảng `ai_artist_projects`**")
            ai_input = st.text_input(
                "Tên dự án AI / Ca sĩ ảo:",
                value=candidate_artist,
                key=f"input_ai_{result.track_id}",
            )
            regex_input = st.text_input(
                "Regex nhận diện (tùy chọn):",
                placeholder=r"\b(tên_ca_sĩ)\b",
                key=f"input_regex_{result.track_id}",
            )
            if st.button(
                "Lưu Dự án AI",
                key=f"btn_save_ai_{result.track_id}",
                use_container_width=True,
            ):
                if not ai_input.strip():
                    st.warning("Vui lòng nhập tên dự án AI!")
                else:
                    try:
                        from frontend.services.backend_client import BackendClient

                        client = BackendClient()
                        ok = client.add_ai_artist_project(
                            name=ai_input.strip(),
                            regex_pattern=regex_input.strip() or None,
                        )
                        if ok:
                            st.success(f"Đã lưu dự án AI '{ai_input}' vào DB & cập nhật cache!")
                        else:
                            st.error("Không thể lưu (DB offline hoặc lỗi kết nối).")
                    except Exception as e:
                        st.error(f"Lỗi: {e}")
