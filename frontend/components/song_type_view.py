"""Giao diện Tab 4: Phân loại Song Type (Original / Remake-Remix / Cover / Live / Uncertain).

Hoạt động hoàn toàn bằng metadata (0 tải audio, 0% quota Spotify API):
- Tầng 1: Rule Engine + Catalog (0ms)
- Tầng 2: Tra cứu công khai Deezer + iTunes (có cache SQLite theo core_title)
- Tầng 3: Gemini Text-Only theo lô 20 bài/request
- Sinh Spotify Search Link cục bộ để kiểm chứng nhanh
"""

from __future__ import annotations

import html
import time

import pandas as pd
import streamlit as st

from backend.core.config import SONG_TYPE_BATCH_WORKERS, TEMP_DIR
from backend.core.models.song_type import SongType, SongTypeResult
from backend.services.batch_job_manager import format_time_duration
from backend.services.song_type_batch_job_manager import SongTypeJobStatus
from frontend.components.ui_compat import get_width_kwargs
from frontend.services.backend_client import BackendClient

BADGE_STYLES: dict[SongType, tuple[str, str]] = {
    SongType.ORIGINAL: ("#15803d", "#dcfce7"),
    SongType.REMIX: ("#7e22ce", "#f3e8ff"),
    SongType.COVER: ("#c2410c", "#ffedd5"),
    SongType.LIVE: ("#0369a1", "#e0f2fe"),
    SongType.UNCERTAIN: ("#475569", "#f1f5f9"),
}


@st.cache_data(show_spinner=False)
def _get_cached_song_type_export_bytes(
    _client: BackendClient, job_id: str, result_count: int, fmt: str = "xlsx"
) -> bytes | None:
    snap = _client.get_song_type_batch_snapshot(job_id)
    if not snap or not snap.results:
        return None
    return _client.export_song_type_report(
        original_df=snap.original_df,
        results=snap.results,
        evaluation=snap.evaluation,
        format=fmt,
    )


def _render_single_result_card(res: SongTypeResult) -> None:
    fg, bg = BADGE_STYLES.get(res.song_type, ("#334155", "#f1f5f9"))
    review_badge = (
        '<span style="background:#fef3c7;color:#b45309;padding:3px 10px;'
        'border-radius:999px;font-size:0.82rem;font-weight:600;margin-left:8px;">⚠️ Cần review</span>'
        if res.needs_review
        else ""
    )
    st.markdown(
        f"""
        <div style="border:1px solid {fg}33;background:{bg};padding:16px 20px;border-radius:12px;margin:10px 0;">
            <div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px;">
                <span style="background:{fg};color:#fff;padding:4px 12px;border-radius:999px;font-weight:700;font-size:0.95rem;">
                    {html.escape(str(res.display_label), quote=True)}
                </span>
                <span style="color:{fg};font-weight:600;">{html.escape(str(res.label_vi), quote=True)}</span>
                {review_badge}
            </div>
            <div style="margin-top:10px;color:#1e293b;font-size:0.93rem;">
                <b>Bài hát:</b> {html.escape(str(res.input_title), quote=True)} &nbsp;|&nbsp;
                <b>Nghệ sĩ:</b> {html.escape(str(res.input_artist or '—'), quote=True)} &nbsp;|&nbsp;
                <b>Độ tin cậy:</b> {res.confidence * 100:.0f}% &nbsp;|&nbsp;
                <b>Nguồn:</b> <code>{html.escape(str(res.source.value), quote=True)}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_info, col_links = st.columns([3, 2])
    with col_info:
        st.markdown("**📌 Lý do phân loại:**")
        for reason in res.reasons:
            st.markdown(f"- {reason}")
        if res.original_artist or res.original_release_date:
            orig_parts = []
            if res.original_artist:
                orig_parts.append(f"Nghệ sĩ gốc: **{res.original_artist}**")
            if res.original_title and res.original_title != res.input_title:
                orig_parts.append(f"Bài gốc: **{res.original_title}**")
            if res.original_release_date:
                orig_parts.append(f"Phát hành: **{res.original_release_date}**")
            st.info(" | ".join(orig_parts))

    with col_links:
        st.markdown("**🔗 Kiểm chứng nhanh (0% quota Spotify API):**")
        if res.spotify_search_url:
            st.link_button(
                "🔍 Tìm trên Spotify Web",
                res.spotify_search_url,
                **get_width_kwargs(st.link_button),
            )
        if res.reference_url:
            st.link_button(
                "🎵 Mở bản tham chiếu (iTunes/Deezer)",
                res.reference_url,
                **get_width_kwargs(st.link_button),
            )


def _render_evaluation_section(evaluation: dict, results: list[SongTypeResult]) -> None:
    st.markdown("### 📊 Đối soát độ chính xác (Ground Truth từ cột 'Song Type')")
    acc = float(evaluation.get("accuracy", 0.0)) * 100
    correct = int(evaluation.get("correct", 0))
    total = int(evaluation.get("total_evaluated", 0))
    per_class = evaluation.get("per_class") or {}
    cover_recall = float((per_class.get("COVER") or {}).get("recall", 0.0)) * 100
    remix_recall = float((per_class.get("REMIX") or {}).get("recall", 0.0)) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy tổng thể", f"{acc:.1f}%", f"{correct}/{total} bài đúng")
    c2.metric("Recall Cover", f"{cover_recall:.1f}%")
    c3.metric("Recall Remake/Remix", f"{remix_recall:.1f}%")
    c4.metric("Bài đoán sai", f"{total - correct}")

    col_prf, col_cm = st.columns([3, 2])
    with col_prf:
        prf_rows = []
        for lbl, m in per_class.items():
            prf_rows.append(
                {
                    "Nhãn": lbl,
                    "Support": m.get("total", 0),
                    "TP": m.get("tp", 0),
                    "FP": m.get("fp", 0),
                    "FN": m.get("fn", 0),
                    "Precision": f"{float(m.get('precision', 0.0)) * 100:.1f}%",
                    "Recall": f"{float(m.get('recall', 0.0)) * 100:.1f}%",
                    "F1": f"{float(m.get('f1_score', 0.0)) * 100:.1f}%",
                }
            )
        st.markdown("**Chỉ số Precision / Recall / F1 theo từng nhãn**")
        st.dataframe(pd.DataFrame(prf_rows), hide_index=True, **get_width_kwargs(st.dataframe))

    with col_cm:
        matrix = evaluation.get("matrix") or {}
        if matrix:
            st.markdown("**Ma trận nhầm lẫn (Hàng=Thực tế, Cột=Dự đoán)**")
            cm_df = pd.DataFrame.from_dict(matrix, orient="index")
            cm_df.index.name = "GT \\ Pred"
            st.dataframe(cm_df, **get_width_kwargs(st.dataframe))

    wrong_items = [r for r in results if r.is_correct is False]
    if wrong_items:
        with st.expander(f"🔎 Xem danh sách {len(wrong_items)} bài đoán sai", expanded=False):
            wrong_df = pd.DataFrame(
                [
                    {
                        "STT": r.index,
                        "Tên bài": r.input_title,
                        "Nghệ sĩ": r.input_artist,
                        "Thực tế (GT)": r.ground_truth.value if r.ground_truth else "",
                        "Dự đoán": r.song_type.value,
                        "Nguồn": r.source.value,
                        "Độ tin cậy": f"{r.confidence * 100:.0f}%",
                        "Lý do": " | ".join(r.reasons),
                    }
                    for r in wrong_items
                ]
            )
            st.dataframe(wrong_df, hide_index=True, **get_width_kwargs(st.dataframe))


def render_song_type_view(client: BackendClient) -> None:
    """Giao diện Tab 4: Phân loại Song Type (Đơn bài + Hàng loạt)."""
    st.markdown("### 🏷️ Phân Loại Song Type (Original / Remake-Remix / Cover / Live)")
    st.caption(
        "Phân loại thuần metadata — **không tải audio, không tốn quota Spotify API**. "
        "Kết hợp Rule/Catalog → Tra cứu công khai (Deezer + iTunes) → Gemini Text-Only (lô 20 bài) "
        "và tự sinh Spotify Search Link để kiểm chứng nhanh."
    )

    # Thanh tùy chọn pipeline
    opt1, opt2, opt3, opt4 = st.columns([2, 2, 2, 2])
    with opt1:
        use_public_lookup = st.toggle(
            "🌐 Tra cứu công khai (Deezer + iTunes)",
            value=True,
            key="song_type_use_public_lookup",
            help="Miễn phí, 0 quota Spotify API. Tự động cache theo tên bài lõi trong SQLite.",
        )
    with opt2:
        use_gemini = st.toggle(
            "✨ Gemini Text-Only (lô 20 bài)",
            value=True,
            key="song_type_use_gemini",
            help="Chỉ gửi văn bản metadata cho các bài chưa chắc chắn sau Rule + Deezer/iTunes.",
        )
    with opt3:
        max_workers = st.selectbox(
            "Số luồng tra cứu (Workers):",
            options=[1, 2, 4, 6],
            index=2 if SONG_TYPE_BATCH_WORKERS == 4 else 1,
            key="song_type_max_workers",
        )
    with opt4:
        mode = st.radio(
            "Chế độ:",
            ["🔍 Đơn bài", "📁 Hàng loạt (Batch)"],
            horizontal=True,
            key="song_type_mode_toggle",
        )

    st.divider()

    # =========================================================================
    # CHẾ ĐỘ 1: ĐƠN BÀI
    # =========================================================================
    if mode == "🔍 Đơn bài":
        c_title, c_artist, c_btn = st.columns([4, 3, 2])
        with c_title:
            title_input = st.text_input(
                "Tên bài hát hoặc link YouTube / Spotify:",
                placeholder="VD: Cắt Đôi Nỗi Sầu (Lofi Cover) hoặc https://youtu.be/...",
                key="song_type_single_title",
            )
        with c_artist:
            artist_input = st.text_input(
                "Nghệ sĩ (tùy chọn):",
                placeholder="VD: Tăng Duy Tân",
                key="song_type_single_artist",
            )
        with c_btn:
            st.write("")
            st.write("")
            bypass_cache = False
            run_single = st.button(
                "🏷️ Phân loại ngay",
                type="primary",
                key="btn_song_type_single",
                **get_width_kwargs(st.button),
            )

        bypass_cache = st.checkbox(
            "Bỏ qua cache SQLite (quét lại mới)",
            value=False,
            key="song_type_single_bypass_cache",
        )

        if run_single and title_input.strip():
            with st.spinner("Đang phân loại Song Type..."):
                try:
                    res = client.classify_song_type(
                        title=title_input.strip(),
                        artist=artist_input.strip(),
                        use_public_lookup=use_public_lookup,
                        use_gemini=use_gemini,
                        bypass_cache=bypass_cache,
                    )
                    st.session_state.song_type_single_result = res
                except Exception as exc:
                    st.error(f"Lỗi khi phân loại: {exc}")

        single_res: SongTypeResult | None = st.session_state.get("song_type_single_result")
        if single_res is not None:
            _render_single_result_card(single_res)
        return

    # =========================================================================
    # CHẾ ĐỘ 2: HÀNG LOẠT (BATCH)
    # =========================================================================
    input_method = st.radio(
        "Nguồn dữ liệu hàng loạt:",
        ["📄 Tải file Excel / CSV / TXT", "📝 Dán danh sách văn bản"],
        horizontal=True,
        key="song_type_batch_input_method",
    )

    items_to_run = []
    orig_df = None

    if input_method == "📄 Tải file Excel / CSV / TXT":
        uploaded = st.file_uploader(
            "Tải lên file danh sách bài hát (.xlsx, .csv, .txt). Nếu có cột 'Song Type', hệ thống sẽ tự đối soát độ chính xác:",
            type=["xlsx", "xls", "csv", "txt"],
            key="song_type_batch_uploader",
        )
        if uploaded is not None:
            sig = f"{uploaded.name}_{uploaded.size}"
            if st.session_state.get("song_type_uploaded_file_sig") != sig:
                save_path = TEMP_DIR / f"st_{uploaded.name}"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(uploaded.getbuffer())
                try:
                    parsed_items, parsed_df = client.parse_song_type_batch_input(save_path)
                    st.session_state.song_type_uploaded_file_sig = sig
                    st.session_state.song_type_parsed_items = parsed_items
                    st.session_state.song_type_parsed_orig_df = parsed_df
                except Exception as exc:
                    st.error(f"Lỗi đọc tệp: {exc}")
            items_to_run = st.session_state.get("song_type_parsed_items") or []
            orig_df = st.session_state.get("song_type_parsed_orig_df")
    else:
        raw_text = st.text_area(
            "Nhập mỗi dòng một bài theo định dạng `Tên bài - Nghệ sĩ` hoặc chỉ `Tên bài`:",
            height=160,
            placeholder="Cắt Đôi Nỗi Sầu - Tăng Duy Tân\nHoa Nở Không Màu (Cover) - Ca Sĩ B\nĐừng Làm Trái Tim Anh Đau (Vinahouse Remix) - DJ X",
            key="song_type_batch_textarea",
        )
        if raw_text.strip():
            try:
                items_to_run, orig_df = client.parse_song_type_batch_input(raw_text)
            except Exception as exc:
                st.error(f"Lỗi bóc tách văn bản: {exc}")

    if items_to_run:
        has_gt_count = sum(1 for it in items_to_run if it.ground_truth)
        info_msg = f"📋 Đã sẵn sàng **{len(items_to_run):,} bài hát**"
        if has_gt_count > 0:
            info_msg += f" (phát hiện **{has_gt_count:,}** nhãn Ground Truth từ cột `Song Type` -> sẽ tự động đối soát độ chính xác)"
        st.info(info_msg)

        if len(items_to_run) > 2000 and (use_public_lookup or use_gemini):
            st.warning(
                f"⚠️ File có **{len(items_to_run):,} bài**. Bật Deezer/iTunes + Gemini sẽ mất khá lâu cho các bài tiêu đề trơn. "
                "Với file cực lớn, bạn có thể tắt 2 toggle ở trên để chạy Rule + Catalog chỉ trong vài giây."
            )

    active_job_id = st.session_state.get("song_type_batch_job_id")
    snap = client.get_song_type_batch_snapshot(active_job_id) if active_job_id else None
    is_running = bool(
        snap and snap.status in (SongTypeJobStatus.QUEUED, SongTypeJobStatus.RUNNING)
    )

    col_start, col_stop, col_clear = st.columns([2, 1, 1])
    with col_start:
        if st.button(
            "🚀 Bắt đầu Phân loại Hàng loạt",
            type="primary",
            disabled=(not items_to_run or is_running),
            key="btn_song_type_batch_start",
            **get_width_kwargs(st.button),
        ):
            job_id = client.start_song_type_batch_job(
                items=items_to_run,
                original_df=orig_df,
                use_public_lookup=use_public_lookup,
                use_gemini=use_gemini,
                max_workers=int(max_workers),
            )
            st.session_state.song_type_batch_job_id = job_id
            st.rerun()

    with col_stop:
        if st.button(
            "⏹️ Dừng",
            disabled=not is_running,
            key="btn_song_type_batch_stop",
            **get_width_kwargs(st.button),
        ):
            client.stop_song_type_batch_job(active_job_id)
            st.rerun()

    with col_clear:
        if st.button(
            "🗑️ Xóa kết quả",
            disabled=(snap is None or is_running),
            key="btn_song_type_batch_clear",
            **get_width_kwargs(st.button),
        ):
            st.session_state.song_type_batch_job_id = None
            st.rerun()

    # Hiển thị tiến trình & kết quả của Job hiện tại (ưu tiên @st.fragment tránh full-page rerun)
    def _render_job_status_body() -> None:
        curr_snap = client.get_song_type_batch_snapshot(active_job_id) if active_job_id else None
        if curr_snap is None:
            return
        curr_running = curr_snap.status in (SongTypeJobStatus.QUEUED, SongTypeJobStatus.RUNNING)

        st.divider()
        pct = (
            (curr_snap.completed_tracks / curr_snap.total_tracks)
            if curr_snap.total_tracks > 0
            else 0.0
        )
        phase_labels = {
            "QUEUED": "Đang khởi tạo",
            "RULE": "Pha 1/3: Rule & Catalog",
            "PUBLIC_LOOKUP": "Pha 2/3: Tra cứu Deezer + iTunes",
            "GEMINI": "Pha 3/3: Xác nhận Gemini Text-Only",
            "DONE": "Hoàn tất",
        }
        phase_text = phase_labels.get(curr_snap.phase, curr_snap.phase)

        st.progress(
            min(1.0, max(0.0, pct)),
            text=(
                f"{phase_text} — {curr_snap.completed_tracks:,}/{curr_snap.total_tracks:,} bài "
                f"({pct * 100:.1f}%) | Đã chạy: {format_time_duration(curr_snap.elapsed_sec)}"
                + (
                    f" | Ước tính còn lại: {format_time_duration(curr_snap.eta_sec)}"
                    if curr_snap.eta_sec > 0 and curr_running
                    else ""
                )
            ),
        )

        # Thống kê phân bố nhãn
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Original", curr_snap.counts_by_type.get("ORIGINAL", 0))
        m2.metric("Remake/Remix", curr_snap.counts_by_type.get("REMIX", 0))
        m3.metric("Cover", curr_snap.counts_by_type.get("COVER", 0))
        m4.metric("Live", curr_snap.counts_by_type.get("LIVE", 0))
        m5.metric("Cần review ⚠️", curr_snap.needs_review_count)

        if curr_snap.status == SongTypeJobStatus.FAILED:
            st.error(f"❌ Tác vụ gặp lỗi: {curr_snap.error_message}")
        elif curr_snap.status == SongTypeJobStatus.STOPPED:
            st.warning("⏹️ Tác vụ đã được dừng theo yêu cầu. Các kết quả đã xử lý vẫn được giữ lại.")

        if curr_running and not hasattr(st, "fragment"):
            time.sleep(0.8)
            st.rerun()

        # Khi đã kết thúc / có kết quả
        if curr_snap.results:
            if curr_snap.evaluation:
                _render_evaluation_section(curr_snap.evaluation, curr_snap.results)
                st.divider()

            # Nút xuất Excel / CSV
            col_dl1, col_dl2, _ = st.columns([2, 2, 4])
            with col_dl1:
                xlsx_bytes = _get_cached_song_type_export_bytes(
                    client, curr_snap.job_id, len(curr_snap.results), "xlsx"
                )
                if xlsx_bytes:
                    st.download_button(
                        "📥 Tải báo cáo Excel (.xlsx)",
                        data=xlsx_bytes,
                        file_name=f"song_type_results_{curr_snap.job_id}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        **get_width_kwargs(st.download_button),
                    )
            with col_dl2:
                csv_bytes = _get_cached_song_type_export_bytes(
                    client, curr_snap.job_id, len(curr_snap.results), "csv"
                )
                if csv_bytes:
                    st.download_button(
                        "📄 Tải báo cáo CSV (.csv)",
                        data=csv_bytes,
                        file_name=f"song_type_results_{curr_snap.job_id}.csv",
                        mime="text/csv",
                        **get_width_kwargs(st.download_button),
                    )

            # Bộ lọc bảng kết quả
            st.markdown("### 📋 Bảng kết quả chi tiết")
            f1, f2, f3 = st.columns([2, 2, 2])
            with f1:
                filter_type = st.multiselect(
                    "Lọc theo nhãn dự đoán:",
                    options=["ORIGINAL", "REMIX", "COVER", "LIVE", "UNCERTAIN"],
                    default=["ORIGINAL", "REMIX", "COVER", "LIVE", "UNCERTAIN"],
                    key="song_type_filter_label",
                )
            with f2:
                only_review = st.checkbox(
                    "Chỉ hiện bài cần review ⚠️", value=False, key="song_type_filter_review"
                )
            with f3:
                only_wrong = st.checkbox(
                    "Chỉ hiện bài đoán sai ❌",
                    value=False,
                    disabled=(curr_snap.evaluation is None),
                    key="song_type_filter_wrong",
                )

            filtered = [
                r
                for r in curr_snap.results
                if r.song_type.value in filter_type
                and (not only_review or r.needs_review)
                and (not only_wrong or r.is_correct is False)
            ]

            table_rows = []
            for r in filtered[:1000]:
                row = {
                    "STT": r.index,
                    "Tên bài": r.input_title,
                    "Nghệ sĩ": r.input_artist,
                    "Song Type": r.display_label,
                    "Tin cậy": f"{r.confidence * 100:.0f}%",
                    "Nguồn": r.source.value,
                    "Nghệ sĩ gốc": r.original_artist or "",
                    "Năm gốc": r.original_release_date or "",
                    "Lý do": " | ".join(r.reasons),
                    "Spotify Search": r.spotify_search_url,
                    "Review": "⚠️" if r.needs_review else "",
                }
                if curr_snap.evaluation is not None:
                    row["GT"] = r.ground_truth.value if r.ground_truth else ""
                    row["Khớp"] = (
                        "✅" if r.is_correct is True else ("❌" if r.is_correct is False else "")
                    )
                table_rows.append(row)

            if len(filtered) > 1000:
                st.caption(
                    f"Đang hiển thị 1.000 / {len(filtered):,} dòng khớp bộ lọc (tải Excel để xem toàn bộ)."
                )
            st.dataframe(
                pd.DataFrame(table_rows),
                hide_index=True,
                column_config={
                    "Spotify Search": st.column_config.LinkColumn(
                        "Spotify Search", display_text="🔍 Mở Spotify"
                    )
                },
                **get_width_kwargs(st.dataframe),
            )

    if snap is not None:
        if hasattr(st, "fragment") and is_running:

            @st.fragment(run_every="2s")
            def _song_type_live_fragment():
                _render_job_status_body()

            _song_type_live_fragment()
        else:
            _render_job_status_body()
