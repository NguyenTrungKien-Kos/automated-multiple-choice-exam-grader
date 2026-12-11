"""Single-screen responsive Streamlit web app for the Automated OMR Exam Grader."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEFAULT_CONFIG, OMRConfig  # noqa: E402
from src.core.pipeline import BatchItemInput, BatchResult, process_batch  # noqa: E402
from src.exceptions import AnswerKeyError, TemplateMismatchError  # noqa: E402
from src.io.answer_key import (  # noqa: E402
    AnswerKeySet,
    parse_answer_file,
    parse_direct_text,
)
from src.io.excel_exporter import export_batch_to_excel_bytes  # noqa: E402
from src.templates.presets import (  # noqa: E402
    QUESTION_TYPE_LABELS,
    SUPPORTED_QUESTION_COUNTS,
    build_preset_template,
)
from src.templates.schema import OMRTemplate, load_template_json_str  # noqa: E402
from src.templates.sheet_generator import (  # noqa: E402
    generate_sheet_bytes_pdf,
    generate_sheet_bytes_png,
)
from src.ui.helpers import (  # noqa: E402
    DEFAULT_SAMPLES_DIR,
    bgr_to_rgb,
    build_omr_config_from_ui,
    build_question_detail_rows,
    build_sample_answer_text,
    build_summary_rows,
    compute_average_score_10,
    format_sheet_selector_label,
    load_demo_batch_inputs,
)
from src.ui.styles import (  # noqa: E402
    inject_custom_css,
    render_color_legend,
    render_hero_header,
    render_kpi_strip,
    render_section_title,
)

# Page configuration is applied inside main() so helper imports stay side-effect-free.

_DEFAULT_SLIDER_STATE = {
    "param_blur_ksize": DEFAULT_CONFIG.gaussian_blur_ksize,
    "param_canny_range": (
        DEFAULT_CONFIG.canny_threshold_low,
        DEFAULT_CONFIG.canny_threshold_high,
    ),
    "param_adaptive_block": DEFAULT_CONFIG.bubble_adaptive_block_size,
    "param_fill_min": DEFAULT_CONFIG.fill_min_threshold,
    "param_fill_strong": DEFAULT_CONFIG.fill_strong_threshold,
    "param_erase_gap": DEFAULT_CONFIG.erase_gap_threshold,
    "param_skip_blur": DEFAULT_CONFIG.skip_blur_check,
    "param_blur_threshold": int(DEFAULT_CONFIG.blur_laplacian_threshold),
}


@st.cache_data(show_spinner=False)
def _cached_blank_pdf(template_json_key: str) -> bytes:
    tpl = load_template_json_str(template_json_key)
    return generate_sheet_bytes_pdf(tpl)


@st.cache_data(show_spinner=False)
def _cached_blank_png(template_json_key: str) -> bytes:
    tpl = load_template_json_str(template_json_key)
    return generate_sheet_bytes_png(tpl)


def _init_session_state() -> None:
    defaults = {
        "cfg_num_questions": 20,
        "cfg_question_type": "4_options",
        "cfg_use_custom_json": False,
        "answer_input_mode": "Nhập trực tiếp",
        "answer_text_area": build_sample_answer_text(20, ("A", "B", "C", "D")),
        "scan_input_mode": "📁 Tải ảnh / PDF hàng loạt",
        "active_inputs": None,
        "active_source_label": "",
        "batch_result": None,
        "excel_bytes": None,
        "last_camera_digest": None,
        "show_debug_steps": False,
        "pending_demo_run": False,
        **_DEFAULT_SLIDER_STATE,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_tuning_params() -> None:
    for key, val in _DEFAULT_SLIDER_STATE.items():
        st.session_state[key] = val


def _fill_sample_answer_callback(num_questions: int, options: Tuple[str, ...]) -> None:
    st.session_state["answer_input_mode"] = "Nhập trực tiếp"
    st.session_state["answer_text_area"] = build_sample_answer_text(num_questions, options)


def _trigger_demo_dataset_callback() -> None:
    """Switch to the 20q 4-option sample preset, fill sample keys, and queue demo run."""
    st.session_state["cfg_use_custom_json"] = False
    st.session_state["cfg_num_questions"] = 20
    st.session_state["cfg_question_type"] = "4_options"
    st.session_state["answer_input_mode"] = "Nhập trực tiếp"
    st.session_state["answer_text_area"] = build_sample_answer_text(
        20, ("A", "B", "C", "D")
    )
    st.session_state["pending_demo_run"] = True


def _get_current_config() -> OMRConfig:
    canny_low, canny_high = st.session_state["param_canny_range"]
    return build_omr_config_from_ui(
        gaussian_blur_ksize=st.session_state["param_blur_ksize"],
        canny_low=canny_low,
        canny_high=canny_high,
        bubble_adaptive_block_size=st.session_state["param_adaptive_block"],
        fill_min_threshold=st.session_state["param_fill_min"],
        fill_strong_threshold=st.session_state["param_fill_strong"],
        erase_gap_threshold=st.session_state["param_erase_gap"],
        skip_blur_check=st.session_state["param_skip_blur"],
        blur_laplacian_threshold=st.session_state["param_blur_threshold"],
        collect_debug_images=True,
    )


def _run_and_store_batch(
    inputs: List[BatchItemInput],
    source_label: str,
    template: OMRTemplate,
    answer_keys: AnswerKeySet,
    config: OMRConfig,
) -> None:
    with st.spinner("Đang xử lý ảnh, nắn phẳng phối cảnh và chấm điểm..."):
        batch_result = process_batch(
            inputs,
            template=template,
            answer_keys=answer_keys,
            config=config,
        )
        excel_bytes = export_batch_to_excel_bytes(
            batch_result,
            answer_keys=answer_keys,
            template=template,
        )
    st.session_state["active_inputs"] = inputs
    st.session_state["active_source_label"] = source_label
    st.session_state["batch_result"] = batch_result
    st.session_state["excel_bytes"] = excel_bytes


def _render_template_and_answer_block() -> Tuple[Optional[OMRTemplate], Optional[AnswerKeySet]]:
    """Block 1: Template selector, blank sheet downloads, and standard answer keys."""
    render_section_title("1. Thiết lập nhanh — Mẫu phiếu & Đáp án chuẩn")
    col_tpl, col_key = st.columns([1.0, 1.25], gap="medium")

    template: Optional[OMRTemplate] = None
    template_error: Optional[str] = None

    with col_tpl:
        use_custom = st.checkbox(
            "Dùng file JSON mẫu phiếu tùy chỉnh",
            key="cfg_use_custom_json",
        )
        if not use_custom:
            sub_q, sub_t = st.columns([0.9, 1.4], gap="small")
            with sub_q:
                num_q = st.selectbox(
                    "Số câu",
                    options=list(SUPPORTED_QUESTION_COUNTS),
                    key="cfg_num_questions",
                )
            with sub_t:
                q_type = st.selectbox(
                    "Loại đáp án",
                    options=list(QUESTION_TYPE_LABELS.keys()),
                    format_func=lambda k: QUESTION_TYPE_LABELS[k],
                    key="cfg_question_type",
                )
            template = build_preset_template(num_q, q_type)
        else:
            custom_json_file = st.file_uploader(
                "Tải file cấu hình template (.json)",
                type=["json"],
                key="custom_template_uploader",
            )
            if custom_json_file is not None:
                try:
                    template = load_template_json_str(custom_json_file.getvalue())
                except TemplateMismatchError as exc:
                    template_error = f"Template JSON không hợp lệ: {exc}"
            else:
                template_error = "Vui lòng tải lên file `.json` định nghĩa mẫu phiếu."

        if template_error:
            st.error(template_error)
        elif template is not None:
            st.caption(
                f"Mẫu đang chọn: **{template.name}** "
                f"(`{template.total_questions}` câu · lựa chọn: `{', '.join(template.options)}`)"
            )
            tpl_json_key = json.dumps(template.to_dict(), sort_keys=True, ensure_ascii=False)
            dl_pdf, dl_png = st.columns(2, gap="small")
            with dl_pdf:
                st.download_button(
                    "⬇️ Phiếu trắng (PDF)",
                    data=_cached_blank_pdf(tpl_json_key),
                    file_name=f"{template.template_id}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            with dl_png:
                st.download_button(
                    "⬇️ Phiếu trắng (PNG)",
                    data=_cached_blank_png(tpl_json_key),
                    file_name=f"{template.template_id}.png",
                    mime="image/png",
                    width="stretch",
                )

    answer_keys: Optional[AnswerKeySet] = None
    key_error: Optional[str] = None

    with col_key:
        mode = st.radio(
            "Nguồn đáp án chuẩn",
            options=["Nhập trực tiếp", "Upload file (.csv / .xlsx)"],
            horizontal=True,
            key="answer_input_mode",
        )

        if mode == "Nhập trực tiếp":
            st.text_area(
                "Nhập đáp án (1 mã đề: `ABCD...` hoặc `1.A 2.B...`; nhiều mã đề: `101: ABCD...`)",
                height=115,
                key="answer_text_area",
                placeholder="Ví dụ:\n101: ABCDABCDABCDABCDABCD\n102: DCBADCBADCBADCBADCBA",
            )
            if template is not None:
                st.button(
                    "✨ Điền nhanh đáp án mẫu",
                    on_click=_fill_sample_answer_callback,
                    args=(template.total_questions, tuple(template.options)),
                    width="stretch",
                )
                try:
                    answer_keys = parse_direct_text(
                        st.session_state["answer_text_area"],
                        num_questions=template.total_questions,
                        valid_options=template.options,
                    )
                except AnswerKeyError as exc:
                    key_error = str(exc)
        else:
            key_file = st.file_uploader(
                "Tải file đáp án (.csv hoặc .xlsx, hỗ trợ nhiều mã đề)",
                type=["csv", "xlsx"],
                key="answer_file_uploader",
            )
            sample_csv = DEFAULT_SAMPLES_DIR / "answer_keys.csv"
            if sample_csv.is_file():
                st.download_button(
                    "⬇️ Tải file đáp án mẫu (answer_keys.csv)",
                    data=sample_csv.read_bytes(),
                    file_name="answer_keys.csv",
                    mime="text/csv",
                    width="stretch",
                )
            if template is not None:
                if key_file is None:
                    key_error = "Chưa tải file đáp án chuẩn (.csv / .xlsx)."
                else:
                    try:
                        answer_keys = parse_answer_file(
                            key_file.getvalue(),
                            filename=key_file.name,
                            num_questions=template.total_questions,
                            valid_options=template.options,
                        )
                    except AnswerKeyError as exc:
                        key_error = str(exc)

        if key_error:
            st.warning(f"⚠️ Đáp án chưa sẵn sàng: {key_error}")
        elif answer_keys is not None:
            codes_str = ", ".join(answer_keys.exam_codes)
            st.success(
                f"✅ Đã nạp đáp án cho {len(answer_keys)} mã đề ({codes_str}) · "
                f"{answer_keys.num_questions} câu."
            )

    return template, answer_keys


def _render_tuning_expander() -> None:
    """Collapsible parameter sliders mapped directly to OMRConfig."""
    with st.expander("⚙️ Tinh chỉnh tham số xử lý ảnh", expanded=False):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.select_slider(
                "Blur kernel (Gaussian)",
                options=[1, 3, 5, 7, 9, 11],
                key="param_blur_ksize",
                help="Kích thước nhân lọc nhiễu Gaussian trước khi dò biên.",
            )
            st.slider(
                "Canny thresholds (Thấp - Cao)",
                min_value=10,
                max_value=250,
                step=5,
                key="param_canny_range",
                help="Ngưỡng dò biên Canny khi tìm khung viền ngoài (fallback).",
            )
            st.select_slider(
                "Adaptive block size (Vùng tô)",
                options=list(range(11, 53, 2)),
                key="param_adaptive_block",
                help="Kích thước cửa sổ nhị phân hóa cục bộ vùng ô tròn.",
            )
            skip_blur = st.toggle(
                "Bỏ qua kiểm tra ảnh mờ",
                key="param_skip_blur",
                help="Ép hệ thống tiếp tục chấm ngay cả khi ảnh có độ nét thấp.",
            )
            st.slider(
                "Ngưỡng độ nét tối thiểu (Laplacian)",
                min_value=20,
                max_value=200,
                step=5,
                disabled=skip_blur,
                key="param_blur_threshold",
            )
        with c2:
            st.slider(
                "Ngưỡng tô tối thiểu (fill_min)",
                min_value=0.10,
                max_value=0.55,
                step=0.01,
                key="param_fill_min",
                help="Tỷ lệ mực tối thiểu để tính là đã tô (hỗ trợ bút chì nhạt).",
            )
            st.slider(
                "Ngưỡng tô đậm (fill_strong)",
                min_value=0.30,
                max_value=0.85,
                step=0.01,
                key="param_fill_strong",
                help="Mức tô đậm để ưu tiên khi có vết tẩy mờ ở ô khác.",
            )
            st.slider(
                "Ngưỡng chênh lệch tẩy xóa (erase_gap)",
                min_value=0.05,
                max_value=0.45,
                step=0.01,
                key="param_erase_gap",
                help="Độ chênh lệch tối thiểu giữa ô đậm nhất và vết tẩy mờ.",
            )
            if st.session_state["param_fill_strong"] < st.session_state["param_fill_min"]:
                st.caption("⚠️ Lưu ý: Ngưỡng tô đậm sẽ tự động lấy >= ngưỡng tô tối thiểu.")
            st.button(
                "↺ Khôi phục tham số mặc định",
                on_click=_reset_tuning_params,
                width="stretch",
            )


def _render_input_block(
    template: Optional[OMRTemplate],
    answer_keys: Optional[AnswerKeySet],
    config: OMRConfig,
) -> None:
    """Block 2: Batch upload, camera scan, one-click demo dataset, and re-grade button."""
    render_section_title("2. Quét & Tải bài làm")
    ready = template is not None and answer_keys is not None

    # Handle queued one-click demo run after state reset to 20q 4-options
    if st.session_state.get("pending_demo_run"):
        st.session_state["pending_demo_run"] = False
        demo_inputs = load_demo_batch_inputs()
        if ready and demo_inputs:
            assert template is not None and answer_keys is not None
            _run_and_store_batch(
                demo_inputs,
                f"Bộ ảnh mẫu có sẵn ({len(demo_inputs)} file)",
                template,
                answer_keys,
                config,
            )

    top_left, top_right = st.columns([1.4, 1.0], gap="small")
    with top_left:
        scan_mode = st.radio(
            "Chế độ nạp bài thi",
            options=["📁 Tải ảnh / PDF hàng loạt", "📷 Quét bằng Camera"],
            horizontal=True,
            key="scan_input_mode",
        )
    with top_right:
        demo_available = bool(load_demo_batch_inputs())
        st.button(
            "🚀 Dùng bộ ảnh mẫu có sẵn",
            on_click=_trigger_demo_dataset_callback,
            disabled=not demo_available,
            help="Nạp sẵn ảnh scan, ảnh chụp điện thoại nghiêng/xoay/bóng đổ, ca khó, PDF nhiều trang & ảnh lỗi.",
            width="stretch",
        )

    if scan_mode == "📁 Tải ảnh / PDF hàng loạt":
        uploaded_files = st.file_uploader(
            "Chọn ảnh (.jpg, .jpeg, .png) hoặc file .pdf (nhiều trang, nhiều file cùng lúc)",
            type=["jpg", "jpeg", "png", "pdf"],
            accept_multiple_files=True,
            key="batch_sheet_uploader",
        )
        st.caption(
            "Mẹo trên điện thoại: bấm **Browse files** → chọn **Camera** để chụp ảnh trực tiếp ngay cả khi chạy qua HTTP LAN."
        )
        btn_col1, btn_col2 = st.columns([1.2, 1.0], gap="small")
        with btn_col1:
            start_btn = st.button(
                f"✅ Chấm bài đã tải lên ({len(uploaded_files)} file)"
                if uploaded_files
                else "✅ Chấm bài đã tải lên",
                type="primary",
                disabled=not (ready and uploaded_files),
                width="stretch",
            )
        with btn_col2:
            has_active = bool(st.session_state.get("active_inputs"))
            regrade_btn = st.button(
                "🔄 Chấm lại với tham số hiện tại",
                disabled=not (ready and has_active),
                width="stretch",
            )

        if start_btn and ready and uploaded_files:
            assert template is not None and answer_keys is not None
            inputs: List[BatchItemInput] = [
                (f.getvalue(), f.name) for f in uploaded_files
            ]
            _run_and_store_batch(
                inputs,
                f"File tải lên ({len(inputs)} file)",
                template,
                answer_keys,
                config,
            )
        elif regrade_btn and ready and st.session_state.get("active_inputs"):
            assert template is not None and answer_keys is not None
            _run_and_store_batch(
                st.session_state["active_inputs"],
                st.session_state["active_source_label"] or "Đợt chấm hiện tại",
                template,
                answer_keys,
                config,
            )
    else:
        cam_photo = st.camera_input(
            "Đưa camera hướng vào toàn bộ phiếu trắc nghiệm (thấy rõ 4 góc)",
            key="omr_camera_input",
        )
        if cam_photo is not None:
            cam_bytes = cam_photo.getvalue()
            digest = hashlib.sha256(cam_bytes).hexdigest()
            cam_inputs: List[BatchItemInput] = [(cam_bytes, cam_photo.name or "camera_scan.jpg")]
            if digest != st.session_state.get("last_camera_digest"):
                st.session_state["last_camera_digest"] = digest
                if ready:
                    assert template is not None and answer_keys is not None
                    _run_and_store_batch(
                        cam_inputs,
                        "Quét từ Camera",
                        template,
                        answer_keys,
                        config,
                    )
                else:
                    st.warning("Vui lòng kiểm tra mẫu phiếu và đáp án chuẩn để chấm ảnh vừa chụp.")

            if st.button(
                "🔄 Chấm lại ảnh Camera với tham số hiện tại",
                type="primary",
                disabled=not ready,
                width="stretch",
            ):
                assert template is not None and answer_keys is not None
                _run_and_store_batch(
                    cam_inputs,
                    "Quét từ Camera",
                    template,
                    answer_keys,
                    config,
                )


def _render_results_block() -> None:
    """Block 3: Batch summary, Excel export, sheet inspector, and 8-step debug toggle."""
    batch_result: Optional[BatchResult] = st.session_state.get("batch_result")
    excel_bytes: Optional[bytes] = st.session_state.get("excel_bytes")
    source_label: str = st.session_state.get("active_source_label") or ""

    render_section_title("3. Kết quả chấm điểm & Xuất báo cáo")
    if batch_result is None or len(batch_result) == 0:
        st.info(
            "Chưa có kết quả chấm. Hãy tải ảnh/PDF, quét bằng Camera hoặc nhấn **🚀 Dùng bộ ảnh mẫu có sẵn** ở trên."
        )
        return

    avg_score_10 = compute_average_score_10(batch_result)
    render_kpi_strip(
        total_pages=batch_result.total_pages,
        ok_count=batch_result.ok_count,
        error_count=batch_result.error_count,
        avg_score_10=avg_score_10,
    )

    exp_left, exp_right = st.columns([1.2, 1.0], gap="small")
    with exp_left:
        if excel_bytes is not None:
            st.download_button(
                "📥 Tải báo cáo Excel (.xlsx — 3 sheet)",
                data=excel_bytes,
                file_name="ket_qua_cham_omr.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                width="stretch",
            )
    with exp_right:
        st.caption(
            f"Nguồn: **{source_label}** · Thời gian xử lý: **{batch_result.total_time_ms:.0f} ms**"
        )

    summary_rows = build_summary_rows(batch_result)
    st.dataframe(summary_rows, width="stretch", hide_index=True)

    st.markdown("#### 🔍 Chi tiết từng bài & Chế độ học thuật")
    indices = list(range(len(batch_result.results)))
    selected_idx = st.selectbox(
        "Chọn bài thi để xem chi tiết",
        options=indices,
        format_func=lambda i: format_sheet_selector_label(i, batch_result.results[i]),
        key="selected_sheet_index",
    )
    selected_res = batch_result.results[selected_idx]

    if selected_res.is_ok and selected_res.grade_result is not None:
        g = selected_res.grade_result
        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("SBD", g.student_id)
        m2.metric("Mã đề", g.exam_code)
        m3.metric("Số câu đúng", f"{g.correct_count}/{g.total_questions}")
        m4.metric("Điểm (10 / 100)", f"{g.score_10:.2f} / {g.score_100:.1f}")

        if selected_res.warnings:
            st.warning(" · ".join(selected_res.warnings))

        st.caption(
            f"Chiến lược bắt góc: `{selected_res.corner_strategy or 'N/A'}` · "
            f"Tự xoay: `{selected_res.rotation_applied_deg or 0}°` · "
            f"Độ nét Laplacian: `{(selected_res.blur_score or 0.0):.1f}` · "
            f"Thời gian: `{selected_res.processing_time_ms:.0f} ms`"
        )

        render_color_legend()
        view_img_col, view_tbl_col = st.columns([1.25, 1.0], gap="medium")
        with view_img_col:
            if selected_res.graded_image is not None:
                st.image(
                    bgr_to_rgb(selected_res.graded_image),
                    caption=f"Kết quả chấm: {selected_res.source_name}",
                    width="stretch",
                )
        with view_tbl_col:
            detail_rows = build_question_detail_rows(g)
            st.dataframe(
                detail_rows,
                width="stretch",
                hide_index=True,
                height=520,
            )
    else:
        st.error(
            f"❌ Bài thi **{selected_res.source_name}** (Trang {selected_res.page_index + 1}) "
            f"không thể chấm ({selected_res.error_type or 'Error'}): "
            f"{selected_res.error_message or 'Lỗi không xác định'}. "
            "Các bài khác trong đợt chấm vẫn được xử lý bình thường."
        )

    show_debug = st.toggle(
        "🔬 Hiển thị toàn bộ các bước xử lý ảnh trung gian",
        key="show_debug_steps",
    )
    if show_debug:
        bundle = selected_res.debug_steps
        if bundle is None or not bundle.steps:
            st.info("Không có ảnh bước trung gian cho bài thi này.")
        else:
            st.caption(
                "Các bước thuật toán Computer Vision tuần tự (kéo thanh trượt ở Khối 1 rồi bấm **Chấm lại** để quan sát thay đổi tức thì):"
            )
            steps = bundle.steps
            for i in range(0, len(steps), 2):
                cols = st.columns(2, gap="medium")
                for offset in range(2):
                    if i + offset < len(steps):
                        step = steps[i + offset]
                        with cols[offset]:
                            st.image(
                                bgr_to_rgb(step.image),
                                caption=step.title_vi,
                                width="stretch",
                            )


def main() -> None:
    st.set_page_config(
        page_title="Chấm điểm Trắc nghiệm OMR",
        page_icon="📝",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    inject_custom_css()
    render_hero_header(
        "📝 Hệ thống Chấm điểm Trắc nghiệm Tự động (OMR)",
        "Hỗ trợ 20/30/40/50 câu (A-D, A-C, Đ/S) · Ảnh chụp điện thoại, Scan & PDF nhiều trang · Xuất Excel 3 sheet",
    )

    template, answer_keys = _render_template_and_answer_block()
    _render_tuning_expander()
    config = _get_current_config()
    _render_input_block(template, answer_keys, config)
    _render_results_block()


if __name__ == "__main__":
    main()
