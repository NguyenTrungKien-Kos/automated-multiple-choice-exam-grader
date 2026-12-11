"""Tests for UI helpers, responsive styles, and Streamlit app integration."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpyxl
import pytest

import app as omr_app
from src.core.grader import DigitGridResult, GradeResult, QuestionEvaluation
from src.core.pipeline import BatchResult, SheetResult, process_batch
from src.io.answer_key import parse_direct_text
from src.io.excel_exporter import (
    SHEET_DETAIL,
    SHEET_STATS,
    SHEET_SUMMARY,
    export_batch_to_excel_bytes,
)
from src.templates.presets import build_preset_template
from src.ui.helpers import (
    bgr_to_rgb,
    build_omr_config_from_ui,
    build_question_detail_rows,
    build_sample_answer_text,
    build_summary_rows,
    compute_average_score_10,
    format_sheet_selector_label,
    get_demo_sample_paths,
    load_demo_batch_inputs,
)
from src.ui.styles import (
    CUSTOM_CSS,
    render_color_legend,
    render_hero_header,
    render_kpi_strip,
    render_section_title,
)


def test_build_sample_answer_text_variants() -> None:
    text_20 = build_sample_answer_text(20, ("A", "B", "C", "D"))
    assert "101: ABCDABCDABCDABCDABCD" in text_20
    assert "102: DCBADCBADCBADCBADCBA" in text_20

    text_tf = build_sample_answer_text(30, ("Đ", "S"))
    lines = text_tf.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("101: ")
    seq_101 = lines[0].split("101: ")[1]
    assert len(seq_101) == 30
    assert set(seq_101) == {"Đ", "S"}


def test_demo_sample_paths_and_inputs() -> None:
    paths = get_demo_sample_paths()
    assert len(paths) >= 7
    inputs = load_demo_batch_inputs()
    assert len(inputs) == len(paths)
    assert all(isinstance(data, bytes) and len(data) > 0 and name for data, name in inputs)


def test_build_omr_config_from_ui_clamps_and_normalizes() -> None:
    cfg = build_omr_config_from_ui(
        gaussian_blur_ksize=4,
        canny_low=160,
        canny_high=40,
        bubble_adaptive_block_size=24,
        fill_min_threshold=0.45,
        fill_strong_threshold=0.30,
        erase_gap_threshold=0.20,
        skip_blur_check=True,
    )
    assert cfg.gaussian_blur_ksize == 5
    assert cfg.bubble_adaptive_block_size == 25
    assert cfg.canny_threshold_low == 40
    assert cfg.canny_threshold_high == 160
    assert cfg.fill_strong_threshold >= cfg.fill_min_threshold
    assert cfg.skip_blur_check is True
    assert cfg.collect_debug_images is True


def test_summary_and_detail_row_formatting() -> None:
    dummy_grid = DigitGridResult(
        value="202601",
        is_valid=True,
        per_digit=["2", "0", "2", "6", "0", "1"],
        column_statuses=["OK"] * 6,
    )
    dummy_code = DigitGridResult(
        value="101",
        is_valid=True,
        per_digit=["1", "0", "1"],
        column_statuses=["OK"] * 3,
    )
    q_res = {
        1: QuestionEvaluation(
            question_number=1,
            options=["A", "B", "C", "D"],
            ratios={"A": 0.72, "B": 0.04, "C": 0.03, "D": 0.05},
            selected="A",
            status="FILLED",
            best_ratio=0.72,
            correct_answer="A",
            is_correct=True,
        ),
        2: QuestionEvaluation(
            question_number=2,
            options=["A", "B", "C", "D"],
            ratios={"A": 0.65, "B": 0.61, "C": 0.03, "D": 0.04},
            selected=None,
            status="MULTIPLE",
            marked_options=["A", "B"],
            best_ratio=0.65,
            correct_answer="B",
            is_correct=False,
        ),
    }
    grade = GradeResult(
        student_id="202601",
        student_id_result=dummy_grid,
        exam_code="101",
        exam_code_result=dummy_code,
        matched_exam_code="101",
        exam_key_found=True,
        total_questions=2,
        correct_count=1,
        wrong_count=0,
        blank_count=0,
        too_faint_count=0,
        multiple_count=1,
        score_10=5.0,
        score_100=50.0,
        accuracy_pct=50.0,
        question_results=q_res,
    )
    ok_sheet = SheetResult(source_name="ok.png", page_index=0, status="OK", grade_result=grade)
    err_sheet = SheetResult(
        source_name="bad.jpg",
        page_index=0,
        status="ERROR",
        error_message="Ảnh quá mờ",
        error_type="BlurryImageError",
    )
    batch = BatchResult(
        results=[ok_sheet, err_sheet],
        total_files=2,
        total_pages=2,
        ok_count=1,
        error_count=1,
        total_time_ms=120.5,
    )

    assert compute_average_score_10(batch) == "5.00"
    summary_rows = build_summary_rows(batch)
    assert len(summary_rows) == 2
    assert summary_rows[0]["Trạng thái"] == "OK"
    assert summary_rows[1]["Trạng thái"] == "ERROR"
    assert "Ảnh quá mờ" in summary_rows[1]["Ghi chú / Lỗi"]

    detail_rows = build_question_detail_rows(grade)
    assert len(detail_rows) == 2
    assert detail_rows[0]["Kết quả"] == "✅ Đúng"
    assert detail_rows[1]["Thí sinh tô"] == "A, B"
    assert "SBD: 202601" in format_sheet_selector_label(0, ok_sheet)
    assert "ERROR" in format_sheet_selector_label(1, err_sheet)


def test_bgr_to_rgb_and_responsive_css_and_html_helpers() -> None:
    bgr = np.zeros((10, 12, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255
    rgb = bgr_to_rgb(bgr)
    assert rgb.shape == (10, 12, 3)
    assert int(rgb[0, 0, 0]) == 255 and int(rgb[0, 0, 2]) == 0

    assert "@media (max-width: 768px)" in CUSTOM_CSS
    assert "min-height: 48px" in CUSTOM_CSS

    rendered: list[str] = []
    with patch("src.ui.styles.st.markdown", side_effect=lambda body, **_: rendered.append(body)):
        render_hero_header("Title <1>", "Subtitle")
        render_section_title("Section")
        render_kpi_strip(5, 4, 1, "8.25")
        render_color_legend()
    assert len(rendered) == 4
    assert "Title &lt;1&gt;" in rendered[0]
    assert "8.25" in rendered[2]
    assert "Xanh lá" in rendered[3]


def test_app_callbacks_blank_downloads_and_demo_pipeline() -> None:
    fake_state: dict = {}
    with patch.object(omr_app.st, "session_state", fake_state):
        omr_app._init_session_state()
        assert fake_state["cfg_num_questions"] == 20
        assert fake_state["cfg_question_type"] == "4_options"

        fake_state["param_blur_ksize"] = 9
        fake_state["param_fill_min"] = 0.40
        omr_app._reset_tuning_params()
        assert fake_state["param_blur_ksize"] == 5
        assert fake_state["param_fill_min"] == pytest.approx(0.28)

        omr_app._fill_sample_answer_callback(30, ("A", "B", "C"))
        assert "101: " in fake_state["answer_text_area"]

        omr_app._trigger_demo_dataset_callback()
        assert fake_state["pending_demo_run"] is True
        assert fake_state["cfg_num_questions"] == 20

        cfg = omr_app._get_current_config()
        assert cfg.collect_debug_images is True

    template = build_preset_template(20, "4_options")
    tpl_json = json.dumps(template.to_dict(), sort_keys=True, ensure_ascii=False)
    pdf_bytes = omr_app._cached_blank_pdf(tpl_json)
    png_bytes = omr_app._cached_blank_png(tpl_json)
    assert pdf_bytes.startswith(b"%PDF")
    assert png_bytes.startswith(b"\x89PNG")

    answer_keys = parse_direct_text(
        build_sample_answer_text(20, ("A", "B", "C", "D")),
        num_questions=20,
        valid_options=("A", "B", "C", "D"),
    )
    demo_inputs = load_demo_batch_inputs()
    batch_result = process_batch(
        demo_inputs,
        template=template,
        answer_keys=answer_keys,
        config=cfg,
    )
    assert batch_result.total_pages == 9
    assert batch_result.ok_count == 7
    assert batch_result.error_count == 2

    # Academic 8-step debug artifacts are populated for OK sheets and partial steps for ERROR sheets
    ok_res = next(r for r in batch_result.results if r.is_ok)
    assert ok_res.debug_steps is not None
    assert len(ok_res.debug_steps.steps) == 8

    summary_rows = build_summary_rows(batch_result)
    assert len(summary_rows) == 9
    assert compute_average_score_10(batch_result) != "—"

    excel_bytes = export_batch_to_excel_bytes(
        batch_result,
        answer_keys=answer_keys,
        template=template,
    )
    wb = openpyxl.load_workbook(io.BytesIO(excel_bytes))
    try:
        assert wb.sheetnames == [SHEET_SUMMARY, SHEET_DETAIL, SHEET_STATS]
    finally:
        wb.close()
