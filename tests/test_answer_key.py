"""Tests for Task 4.1: multi-source answer key parsing (direct text, CSV, XLSX)."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pytest

from src.core.bubble_reader import SheetMeasurements
from src.core.grader import grade_sheet
from src.exceptions import AnswerKeyError
from src.io.answer_key import (
    AnswerKeySet,
    normalize_answer_option,
    parse_answer_file,
    parse_direct_text,
)
from src.templates.presets import build_preset_template


def _build_xlsx_bytes(rows: list[list[object]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_normalize_answer_option_handles_vietnamese_and_case() -> None:
    assert normalize_answer_option(" a ") == "A"
    assert normalize_answer_option("đ") == "Đ"
    assert normalize_answer_option("Đ") == "Đ"
    assert normalize_answer_option("\u00d0") == "Đ"  # Eth lookalike -> Đ
    assert normalize_answer_option("s") == "S"
    assert normalize_answer_option(None) == ""


def test_parse_direct_text_single_code_formats() -> None:
    # Continuous lowercase string
    res_seq = parse_direct_text("abcdabcdabcdabcdabcd", 20, ["A", "B", "C", "D"])
    assert isinstance(res_seq, AnswerKeySet)
    assert res_seq.exam_codes == ["DEFAULT"]
    assert not res_seq.is_multi_code
    assert res_seq["DEFAULT"][1] == "A"
    assert res_seq["DEFAULT"][20] == "D"

    # Space/comma separated with Vietnamese đ/Đ/s
    tokens_text = "đ, s, Đ, S, " * 5
    res_tf = parse_direct_text(tokens_text, 20, ["Đ", "S"])
    assert res_tf["DEFAULT"][1] == "Đ"
    assert res_tf["DEFAULT"][2] == "S"
    assert res_tf["DEFAULT"][19] == "Đ"
    assert res_tf["DEFAULT"][20] == "S"

    # Numbered format mixed inline and multiline
    numbered = "\n".join(
        f"{q}.{opt}" for q, opt in zip(range(1, 21), ("A", "B", "C") * 7)
    )
    res_num = parse_direct_text(numbered, 20, ["A", "B", "C"])
    assert res_num["DEFAULT"][1] == "A"
    assert res_num["DEFAULT"][2] == "B"
    assert res_num["DEFAULT"][20] == "B"

    # Vietnamese "Câu X: Y" format
    cau_text = " ".join(
        f"Câu {q}: {'đ' if q % 2 else 's'}" for q in range(1, 21)
    )
    res_cau = parse_direct_text(cau_text, 20, ["Đ", "S"])
    assert res_cau["DEFAULT"][1] == "Đ"
    assert res_cau["DEFAULT"][2] == "S"


def test_parse_direct_text_multi_exam_codes() -> None:
    text = """
    101: ABCDABCDABCDABCDABCD
    Mã đề 102: DCBADCBA DCBADCBA DCBA
    103:
    1.A 2.B 3.C 4.D 5.A 6.B 7.C 8.D 9.A 10.B
    11.C 12.D 13.A 14.B 15.C 16.D 17.A 18.B 19.C 20.D
    """
    res = parse_direct_text(text, 20, ["A", "B", "C", "D"])
    assert res.is_multi_code
    assert res.exam_codes == ["101", "102", "103"]
    assert res["101"][1] == "A"
    assert res["102"][1] == "D"
    assert res["102"][20] == "A"
    assert res["103"][15] == "C"


def test_parse_direct_text_validation_errors() -> None:
    # Wrong question count
    with pytest.raises(AnswerKeyError, match="nhận được 4 đáp án"):
        parse_direct_text("ABCD", 20, ["A", "B", "C", "D"])

    # Invalid option 'D' for 3-option exam (A, B, C)
    with pytest.raises(AnswerKeyError, match=r"câu 4.*'D'"):
        parse_direct_text("ABC" * 1 + "D" + "ABC" * 5 + "A", 20, ["A", "B", "C"])

    # Invalid option 'D' for True/False (Đ, S) - must NOT silently become Đ
    with pytest.raises(AnswerKeyError, match=r"câu 2.*'D'"):
        parse_direct_text("Đ D " + "Đ S " * 9, 20, ["Đ", "S"])

    # Missing question in numbered format
    with pytest.raises(AnswerKeyError, match="thiếu đáp án cho 1 câu"):
        incomplete = " ".join(f"{q}.A" for q in range(1, 20))
        parse_direct_text(incomplete, 20, ["A", "B", "C", "D"])

    # Duplicate exam code
    with pytest.raises(AnswerKeyError, match="trùng lặp"):
        parse_direct_text("101: " + "A" * 20 + "\n101: " + "B" * 20, 20, ["A", "B", "C", "D"])


def test_parse_answer_file_csv_vertical_and_horizontal(tmp_path: Path) -> None:
    # 1. Vertical CSV with semicolon delimiter, UTF-8 BOM, and Đ/S
    lines = ["Cau;101;102"]
    for q in range(1, 21):
        a1 = "đ" if q % 2 else "s"
        a2 = "S" if q % 2 else "Đ"
        lines.append(f"{q};{a1};{a2}")
    csv_path = tmp_path / "keys_vertical.csv"
    csv_path.write_bytes(("\ufeff" + "\n".join(lines)).encode("utf-8"))

    res_v = parse_answer_file(csv_path, None, 20, ["Đ", "S"])
    assert res_v.source == "csv"
    assert res_v.exam_codes == ["101", "102"]
    assert res_v["101"][1] == "Đ"
    assert res_v["101"][2] == "S"
    assert res_v["102"][1] == "S"
    assert res_v["102"][2] == "Đ"

    # 2. Horizontal CSV (Ma_De + Q1..Q20) via bytes stream
    header = ["Ma_De", *[f"Q{q}" for q in range(1, 21)]]
    row1 = ["201", *(["A", "B", "C"] * 7)[:20]]
    row2 = ["202", *(["C", "B", "A"] * 7)[:20]]
    csv_bytes = "\n".join(
        [",".join(header), ",".join(row1), ",".join(row2)]
    ).encode("utf-8")

    res_h = parse_answer_file(io.BytesIO(csv_bytes), "keys_h.csv", 20, ["A", "B", "C"])
    assert res_h.exam_codes == ["201", "202"]
    assert res_h["201"][1] == "A"
    assert res_h["202"][1] == "C"
    assert res_h["202"][20] == "B"


def test_parse_answer_file_xlsx_vertical_and_horizontal(tmp_path: Path) -> None:
    # 1. Vertical XLSX with numeric exam codes (101, 102)
    rows_v: list[list[object]] = [["Câu", 101, 102]]
    opts = ["A", "B", "C", "D"]
    for q in range(1, 31):
        rows_v.append([q, opts[(q - 1) % 4], opts[(q + 1) % 4]])
    xlsx_path = tmp_path / "keys_30q.xlsx"
    xlsx_path.write_bytes(_build_xlsx_bytes(rows_v))

    res_v = parse_answer_file(xlsx_path, None, 30, ["A", "B", "C", "D"])
    assert res_v.source == "xlsx"
    assert res_v.exam_codes == ["101", "102"]
    assert res_v["101"][1] == "A"
    assert res_v["102"][1] == "C"
    assert res_v["102"][30] == "D"

    # 2. Horizontal XLSX with Cau_1..Cau_20
    rows_h: list[list[object]] = [
        ["Mã đề", *[f"Cau_{q}" for q in range(1, 21)]],
        [301, *(["đ", "s"] * 10)],
    ]
    xlsx_bytes = _build_xlsx_bytes(rows_h)
    res_h = parse_answer_file(xlsx_bytes, "tf_keys.xlsx", 20, ["Đ", "S"])
    assert res_h.exam_codes == ["301"]
    assert res_h["301"][1] == "Đ"
    assert res_h["301"][20] == "S"


def test_parse_answer_file_reports_row_and_column_errors() -> None:
    # Invalid character 'D' for 3-option exam in row 5 (header=row 1, q4=row 5), col '102' (C)
    rows: list[list[object]] = [["Cau", "101", "102"]]
    for q in range(1, 21):
        c2 = "D" if q == 4 else "A"
        rows.append([q, "A", c2])
    xlsx_bytes = _build_xlsx_bytes(rows)

    with pytest.raises(AnswerKeyError, match=r"Dòng 5, cột '102' \(C\), câu 4"):
        parse_answer_file(xlsx_bytes, "bad_opt.xlsx", 20, ["A", "B", "C"])

    # Horizontal layout missing question column Q20
    bad_h = "Ma_De," + ",".join(f"Q{q}" for q in range(1, 20)) + "\n101," + ",".join(["A"] * 19)
    with pytest.raises(AnswerKeyError, match=r"thiếu 1 cột câu hỏi.*20"):
        parse_answer_file(bad_h.encode("utf-8"), "missing_col.csv", 20, ["A", "B", "C", "D"])

    # Unsupported extension
    with pytest.raises(AnswerKeyError, match="Định dạng file đáp án không được hỗ trợ"):
        parse_answer_file(b"ABCD", "keys.txt", 4, ["A", "B", "C", "D"])


def test_answer_key_set_integrates_directly_with_grade_sheet() -> None:
    template = build_preset_template(20, "4_options")
    key_set = parse_direct_text(
        "101: " + ("ABCD" * 5) + "\n102: " + ("DCBA" * 5),
        template.total_questions,
        template.options,
    )

    sbd_matrix = [[0.02] * 10 for _ in range(6)]
    for col_i, d in enumerate([1, 2, 3, 4, 5, 6]):
        sbd_matrix[col_i][d] = 0.85

    # Exam code 102
    code_matrix = [[0.02] * 10 for _ in range(3)]
    for col_i, d in enumerate([1, 0, 2]):
        code_matrix[col_i][d] = 0.85

    # Fill all 20 questions matching exam code 102 (DCBA * 5)
    expected_102 = ["D", "C", "B", "A"] * 5
    q_matrix = {}
    q_opts = {}
    for q in range(1, 21):
        ratios = [0.02, 0.02, 0.02, 0.02]
        ratios[["A", "B", "C", "D"].index(expected_102[q - 1])] = 0.85
        q_matrix[q] = ratios
        q_opts[q] = ["A", "B", "C", "D"]

    measurements = SheetMeasurements(
        student_id_matrix=sbd_matrix,
        exam_code_matrix=code_matrix,
        questions_matrix=q_matrix,
        question_options=q_opts,
        aligned_student_id_centers=[],
        aligned_exam_code_centers=[],
        aligned_question_centers={},
    )
    grade = grade_sheet(measurements, key_set, template)
    assert grade.matched_exam_code == "102"
    assert grade.correct_count == 20
    assert grade.score_10 == 10.0
    assert grade.score_100 == 100.0
