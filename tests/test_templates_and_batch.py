"""Integration tests for Task 4.3: all 12 template variants, multipage PDF, fault-tolerant batch, and Excel export."""

from __future__ import annotations

from pathlib import Path

import cv2
import openpyxl
import pytest

from src.core.pipeline import process_batch, process_single_image
from src.io.answer_key import parse_answer_file
from src.io.excel_exporter import (
    SHEET_DETAIL,
    SHEET_STATS,
    SHEET_SUMMARY,
    export_batch_to_excel,
)
from src.templates.presets import (
    QUESTION_TYPE_OPTIONS,
    SUPPORTED_QUESTION_COUNTS,
    build_preset_template,
)
from src.templates.sheet_generator import render_sheet_bgr

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.parametrize("num_questions", SUPPORTED_QUESTION_COUNTS)
@pytest.mark.parametrize("question_type", tuple(QUESTION_TYPE_OPTIONS.keys()))
def test_all_12_template_variants_grade_end_to_end(
    num_questions: int,
    question_type: str,
) -> None:
    """Every (20/30/40/50 x 4_options/3_options/true_false) preset grades 100% accurately."""
    template = build_preset_template(num_questions, question_type)
    sheet = render_sheet_bgr(template)

    sbd = [2, 0, 2, 6, 8, 9]
    code = [1, 0, 1]
    for col_i, d in enumerate(sbd):
        cv2.circle(
            sheet,
            template.get_digit_grid_centers_px(template.student_id_block)[col_i][d],
            20,
            (30, 30, 30),
            -1,
        )
    for col_i, d in enumerate(code):
        cv2.circle(
            sheet,
            template.get_digit_grid_centers_px(template.exam_code_block)[col_i][d],
            20,
            (30, 30, 30),
            -1,
        )

    opts = template.options
    q_centers = template.get_question_centers_px()
    key_map = {}
    for q in range(1, num_questions + 1):
        chosen_idx = (q - 1) % len(opts)
        key_map[q] = opts[chosen_idx]
        _, center, radius = q_centers[q][chosen_idx]
        cv2.circle(sheet, center, max(4, radius - 2), (32, 32, 32), -1)

    res = process_single_image(
        sheet,
        f"{template.template_id}.png",
        0,
        template,
        {"101": key_map},
    )
    assert res.status == "OK"
    assert res.grade_result is not None
    assert res.grade_result.student_id == "202689"
    assert res.grade_result.exam_code == "101"
    assert res.grade_result.correct_count == num_questions
    assert res.grade_result.score_10 == 10.0
    assert res.grade_result.score_100 == 100.0


def test_scan_variants_30q_40q_50q_sample_images() -> None:
    """Sample scan sheets for 30q (3-opt), 40q (4-opt), and 50q (Đ/S) read cleanly."""
    specs = [
        (30, "3_options", "scan_30q_3opt_code101.png", "202602", "101"),
        (40, "4_options", "scan_40q_4opt_code102.png", "202603", "102"),
        (50, "true_false", "scan_50q_tf_code101.png", "202604", "101"),
    ]
    for n_q, q_type, fname, expected_sbd, expected_code in specs:
        template = build_preset_template(n_q, q_type)
        opts = template.options
        if expected_code == "102":
            pattern = ["D", "C", "B", "A"]
            key_map = {q: pattern[(q - 1) % 4] for q in range(1, n_q + 1)}
        else:
            key_map = {q: opts[(q - 1) % len(opts)] for q in range(1, n_q + 1)}

        batch = process_batch(
            [SAMPLES_DIR / "scan" / fname],
            template,
            {expected_code: key_map},
        )
        assert batch.ok_count == 1
        g = batch[0].grade_result
        assert g is not None
        assert g.student_id == expected_sbd
        assert g.exam_code == expected_code
        assert g.correct_count == n_q
        assert g.score_10 == 10.0


def test_sample_batch_with_multipage_pdf_errors_and_3sheet_excel_export(
    tmp_path: Path,
) -> None:
    """Batch isolates missing-corner & blurry errors while grading valid images, phone sims, & 2-page PDF."""
    template = build_preset_template(20, "4_options")
    keys = parse_answer_file(
        SAMPLES_DIR / "answer_keys.xlsx",
        None,
        template.total_questions,
        template.options,
    )

    inputs = [
        SAMPLES_DIR / "scan" / "scan_20q_4opt_code101.png",
        SAMPLES_DIR / "phone_sim" / "phone_rot90_tilted_shadow.jpg",
        SAMPLES_DIR / "phone_sim" / "phone_rot180_tilted_dim.jpg",
        SAMPLES_DIR / "phone_sim" / "phone_rot270_tilted_noise.jpg",
        SAMPLES_DIR / "hard_cases" / "hard_cases_20q_4opt_code101.png",
        SAMPLES_DIR / "error_cases" / "error_missing_corner.jpg",
        SAMPLES_DIR / "error_cases" / "error_too_blurry.jpg",
        SAMPLES_DIR / "multipage_20q_2sheets.pdf",
    ]

    batch = process_batch(inputs, template, keys)
    assert batch.total_files == 8
    assert batch.total_pages == 9  # 7 images + 2-page PDF
    assert batch.ok_count == 7
    assert batch.error_count == 2

    # Check both error sheets failed cleanly with expected error types
    err_by_name = {r.source_name: r for r in batch.results if not r.is_ok}
    assert err_by_name["error_missing_corner.jpg"].error_type == "CornerDetectionError"
    assert err_by_name["error_too_blurry.jpg"].error_type == "BlurryImageError"

    # Check multipage PDF pages graded with their respective exam codes (101 & 102)
    pdf_pages = [r for r in batch.results if r.source_name == "multipage_20q_2sheets.pdf"]
    assert len(pdf_pages) == 2
    assert pdf_pages[0].grade_result is not None
    assert pdf_pages[0].grade_result.student_id == "202615"
    assert pdf_pages[0].grade_result.exam_code == "101"
    assert pdf_pages[0].grade_result.score_10 == 10.0

    assert pdf_pages[1].grade_result is not None
    assert pdf_pages[1].grade_result.student_id == "202616"
    assert pdf_pages[1].grade_result.exam_code == "102"
    assert pdf_pages[1].grade_result.score_10 == 10.0

    # Export Excel report and verify 3 sheets
    out_xlsx = export_batch_to_excel(
        batch,
        tmp_path / "sample_batch_report.xlsx",
        answer_keys=keys,
        template=template,
    )
    assert out_xlsx.is_file()

    wb = openpyxl.load_workbook(out_xlsx)
    try:
        assert wb.sheetnames == [SHEET_SUMMARY, SHEET_DETAIL, SHEET_STATS]
        assert wb[SHEET_SUMMARY].max_row == 1 + 9
        # 1 header + 2 subheader rows (101, 102) + 7 OK sheets = 10 rows
        assert wb[SHEET_DETAIL].max_row == 10
        assert wb[SHEET_STATS]["B3"].value == 9
        assert wb[SHEET_STATS]["B4"].value == 7
        assert wb[SHEET_STATS]["B5"].value == 2
        assert len(wb[SHEET_STATS]._charts) == 2
    finally:
        wb.close()
