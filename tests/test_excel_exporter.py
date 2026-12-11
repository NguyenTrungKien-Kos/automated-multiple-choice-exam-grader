"""Tests for Task 4.2: professional 3-sheet Excel report exporter."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List

import openpyxl
from openpyxl.chart import BarChart

from src.core.bubble_reader import SheetMeasurements
from src.core.grader import grade_sheet
from src.core.pipeline import BatchResult, SheetResult
from src.io.answer_key import parse_direct_text
from src.io.excel_exporter import (
    SHEET_DETAIL,
    SHEET_STATS,
    SHEET_SUMMARY,
    export_batch_to_excel,
    export_batch_to_excel_bytes,
)
from src.templates.presets import build_preset_template


def _build_measurements_from_statuses(
    sbd_digits: List[int],
    code_digits: List[int],
    correct_answers: Dict[int, str],
    overrides: Dict[int, str],
) -> SheetMeasurements:
    """Create synthetic SheetMeasurements for 20 4-option questions.

    ``overrides`` values may be an option letter ('A'..'D'), 'BLANK', 'TOO_FAINT', or 'MULTIPLE'.
    """
    opts = ["A", "B", "C", "D"]
    sbd_matrix = [[0.02] * 10 for _ in range(6)]
    for col_i, d in enumerate(sbd_digits):
        sbd_matrix[col_i][d] = 0.88

    code_matrix = [[0.02] * 10 for _ in range(3)]
    for col_i, d in enumerate(code_digits):
        code_matrix[col_i][d] = 0.88

    q_matrix: Dict[int, List[float]] = {}
    q_opts: Dict[int, List[str]] = {}
    for q in range(1, len(correct_answers) + 1):
        action = overrides.get(q, correct_answers[q])
        ratios = [0.02, 0.02, 0.02, 0.02]
        if action == "BLANK":
            pass
        elif action == "TOO_FAINT":
            ratios[0] = 0.22
        elif action == "MULTIPLE":
            ratios[0] = 0.85
            ratios[1] = 0.80
        else:
            ratios[opts.index(action)] = 0.88
        q_matrix[q] = ratios
        q_opts[q] = list(opts)

    return SheetMeasurements(
        student_id_matrix=sbd_matrix,
        exam_code_matrix=code_matrix,
        questions_matrix=q_matrix,
        question_options=q_opts,
        aligned_student_id_centers=[],
        aligned_exam_code_centers=[],
        aligned_question_centers={},
    )


def _fill_rgb(cell) -> str:
    fg = cell.fill.fgColor
    rgb = fg.rgb or ""
    return rgb[-6:].upper()


def test_export_batch_of_5_sheets_creates_valid_3_sheet_workbook(tmp_path: Path) -> None:
    template = build_preset_template(20, "4_options")
    key_set = parse_direct_text(
        "101: " + ("ABCD" * 5) + "\n102: " + ("DCBA" * 5),
        20,
        ["A", "B", "C", "D"],
    )

    # Build 4 OK sheets (varying correct/wrong/blank/multiple) + 1 ERROR sheet
    specs = [
        ("sheet_01.jpg", [0, 0, 0, 0, 0, 1], [1, 0, 1], "101", {}),  # 20/20 -> 10.0
        (
            "sheet_02.jpg",
            [0, 0, 0, 0, 0, 2],
            [1, 0, 1],
            "101",
            {1: "D", 2: "BLANK", 3: "MULTIPLE", 4: "TOO_FAINT"},
        ),  # 16/20 -> 8.0
        (
            "sheet_03.png",
            [0, 0, 0, 0, 0, 3],
            [1, 0, 2],
            "102",
            {1: "A", 2: "A", 3: "A", 4: "A", 5: "A"},
        ),
        ("batch.pdf", [0, 0, 0, 0, 0, 4], [1, 0, 2], "102", {1: "A", 20: "BLANK"}),
    ]

    sheet_results: List[SheetResult] = []
    for idx, (fname, sbd, code_digits, code_str, ov) in enumerate(specs):
        meas = _build_measurements_from_statuses(
            sbd, code_digits, key_set[code_str], ov
        )
        grade = grade_sheet(meas, key_set, template)
        sheet_results.append(
            SheetResult(
                source_name=fname,
                page_index=1 if fname == "batch.pdf" else 0,
                status="OK",
                grade_result=grade,
            )
        )

    sheet_results.append(
        SheetResult(
            source_name="corrupt_05.jpg",
            page_index=0,
            status="ERROR",
            error_type="CornerDetectionError",
            error_message="Cannot detect 4 corners",
        )
    )

    batch = BatchResult(
        results=sheet_results,
        total_files=5,
        total_pages=5,
        ok_count=4,
        error_count=1,
        total_time_ms=120.5,
    )

    out_path = tmp_path / "report.xlsx"
    saved_path = export_batch_to_excel(
        batch,
        out_path,
        answer_keys=key_set,
        template=template,
    )
    assert saved_path.is_file()

    # Also verify bytes helper produces a readable workbook
    xlsx_bytes = export_batch_to_excel_bytes(
        batch,
        answer_keys=key_set,
        template=template,
    )
    assert len(xlsx_bytes) > 0

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    try:
        assert wb.sheetnames == [SHEET_SUMMARY, SHEET_DETAIL, SHEET_STATS]

        # --- Verify Sheet 1: Bang_Diem_Tong_Hop ---
        ws1 = wb[SHEET_SUMMARY]
        assert ws1.max_row == 6  # 1 header + 5 sheets
        assert ws1.freeze_panes == "A2"
        assert ws1.cell(1, 1).value == "STT"
        assert ws1.cell(1, 14).value == "Ty_Le_Dung_%"
        assert ws1.cell(2, 6).value == "OK"
        assert ws1.cell(2, 12).value == 10.0
        assert ws1.cell(5, 3).value == 2  # 1-based page for batch.pdf page_index=1
        assert ws1.cell(6, 6).value == "ERROR"
        assert ws1.cell(6, 7).value == "Cannot detect 4 corners"
        assert _fill_rgb(ws1.cell(6, 6)) == "FADBD8"

        # --- Verify Sheet 2: Chi_Tiet_Tung_Cau ---
        ws2 = wb[SHEET_DETAIL]
        # 1 header + 2 subheaders (101, 102) + 4 OK sheets = 7 rows
        assert ws2.max_row == 7
        assert ws2.max_column == 6 + 20
        assert ws2.freeze_panes == "G4"
        assert "101" in str(ws2.cell(2, 2).value)
        assert "102" in str(ws2.cell(3, 2).value)
        assert ws2.cell(2, 7).value == "A"
        assert ws2.cell(3, 7).value == "D"

        # Student 2 (row 5): Q1 wrong ('D (A)'), Q2 BLANK ('BLANK (B)'), Q3 MULTIPLE, Q4 TOO_FAINT
        assert ws2.cell(5, 7).value == "D (A)"
        assert _fill_rgb(ws2.cell(5, 7)) == "F8D7DA"  # wrong -> light red
        assert ws2.cell(5, 8).value == "BLANK (B)"
        assert _fill_rgb(ws2.cell(5, 8)) == "FFF3CD"  # blank -> light yellow
        assert ws2.cell(5, 9).value == "MULTIPLE (C)"
        assert _fill_rgb(ws2.cell(5, 9)) == "FFE0B2"  # multiple -> light orange
        assert ws2.cell(5, 10).value == "TOO_FAINT (D)"
        assert _fill_rgb(ws2.cell(5, 10)) == "FFF3CD"  # too faint -> light yellow
        # Student 1 (row 4): Q1 correct ('A (A)') -> light green
        assert ws2.cell(4, 7).value == "A (A)"
        assert _fill_rgb(ws2.cell(4, 7)) == "D4EDDA"

        # --- Verify Sheet 3: Thong_Ke_De_Thi ---
        ws3 = wb[SHEET_STATS]
        assert ws3["B3"].value == 5  # total
        assert ws3["B4"].value == 4  # ok
        assert ws3["B5"].value == 1  # error
        assert ws3["B8"].value == 10.0  # max score
        # Table 2 starts at header row 14 -> 20 question rows (15..34)
        assert ws3.cell(14, 1).value == "Cau_So"
        assert ws3.cell(15, 1).value == 1
        assert ws3.cell(34, 1).value == 20
        # Charts present and BarChart type
        assert len(ws3._charts) == 2
        assert all(isinstance(ch, BarChart) for ch in ws3._charts)
    finally:
        wb.close()


def test_export_excel_single_code_and_all_error_batch() -> None:
    template = build_preset_template(20, "true_false")
    key_set = parse_direct_text("Đ S " * 10, 20, ["Đ", "S"])

    meas = _build_measurements_from_statuses([1, 2, 3, 4, 5, 6], [0, 0, 0], {q: "A" for q in range(1, 21)}, {})
    # Rebuild true_false measurements properly
    for q in range(1, 21):
        meas.question_options[q] = ["Đ", "S"]
        meas.questions_matrix[q] = [0.85, 0.02] if q % 2 else [0.02, 0.85]
    grade = grade_sheet(meas, key_set, template)

    single_bytes = export_batch_to_excel_bytes(
        [SheetResult(source_name="tf.png", page_index=0, status="OK", grade_result=grade)],
        answer_keys=key_set,
        template=template,
    )
    wb_single = openpyxl.load_workbook(io.BytesIO(single_bytes))
    try:
        ws2 = wb_single[SHEET_DETAIL]
        assert ws2.max_row == 3  # header + 1 DEFAULT key row + 1 student row
        assert ws2.cell(3, 7).value == "Đ"  # single-code mode shows direct choice
    finally:
        wb_single.close()

    # Edge case: batch with only ERROR sheets
    err_bytes = export_batch_to_excel_bytes(
        [
            SheetResult(
                source_name="blur.jpg",
                page_index=0,
                status="ERROR",
                error_message="Blurry image",
            )
        ],
        answer_keys=key_set,
        template=template,
    )
    wb_err = openpyxl.load_workbook(io.BytesIO(err_bytes))
    try:
        assert wb_err.sheetnames == [SHEET_SUMMARY, SHEET_DETAIL, SHEET_STATS]
        ws3 = wb_err[SHEET_STATS]
        assert ws3["B3"].value == 1
        assert ws3["B4"].value == 0
        assert ws3["B5"].value == 1
        assert ws3["B6"].value == 0.0
    finally:
        wb_err.close()
