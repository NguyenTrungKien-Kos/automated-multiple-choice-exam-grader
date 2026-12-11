"""Tests for Task 3.2: hybrid OMR grading logic, SBD/exam code decoding, and multi-key scoring."""

from __future__ import annotations

import cv2
import pytest

from src.config import OMRConfig
from src.core.bubble_reader import SheetMeasurements, read_sheet_bubbles
from src.core.grader import (
    decode_digit_grid,
    evaluate_question_bubbles,
    grade_sheet,
)
from src.exceptions import AnswerKeyError
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import render_sheet_bgr


def _make_blank_measurements(
    num_questions: int,
    options: list[str],
    *,
    sbd_digits: list[int] | None = None,
    code_digits: list[int] | None = None,
) -> SheetMeasurements:
    """Build synthetic SheetMeasurements with optional marked SBD and Exam Code digits."""
    sbd_matrix = [[0.02] * 10 for _ in range(6)]
    if sbd_digits is not None:
        for col_i, d in enumerate(sbd_digits):
            sbd_matrix[col_i][d] = 0.88

    code_matrix = [[0.02] * 10 for _ in range(3)]
    if code_digits is not None:
        for col_i, d in enumerate(code_digits):
            code_matrix[col_i][d] = 0.88

    questions_matrix = {q: [0.02] * len(options) for q in range(1, num_questions + 1)}
    question_options = {q: list(options) for q in range(1, num_questions + 1)}
    return SheetMeasurements(
        student_id_matrix=sbd_matrix,
        exam_code_matrix=code_matrix,
        questions_matrix=questions_matrix,
        question_options=question_options,
        aligned_student_id_centers=[],
        aligned_exam_code_centers=[],
        aligned_question_centers={},
    )


def test_evaluate_question_bubbles_all_hybrid_cases() -> None:
    """Hybrid evaluator handles blank, too-faint, light pencil, erased+strong, and multiple."""
    cfg = OMRConfig()
    opts = ["A", "B", "C", "D"]

    # 1. Blank
    ev_blank = evaluate_question_bubbles([0.02, 0.04, 0.01, 0.03], opts, cfg)
    assert ev_blank.status == "BLANK"
    assert ev_blank.selected is None

    # 2. Too faint (above blank noise, below fill_min_threshold=0.28)
    ev_faint = evaluate_question_bubbles([0.03, 0.21, 0.02, 0.01], opts, cfg)
    assert ev_faint.status == "TOO_FAINT"
    assert ev_faint.selected is None

    # 3. Light pencil single mark
    ev_light = evaluate_question_bubbles([0.03, 0.02, 0.36, 0.04], opts, cfg)
    assert ev_light.status == "FILLED"
    assert ev_light.selected == "C"
    assert ev_light.erased_resolved is False

    # 4. Erased mark (0.33 >= 0.28) + strongly filled D (0.85 >= 0.52, gap 0.52 >= 0.22)
    ev_erased = evaluate_question_bubbles([0.33, 0.02, 0.01, 0.85], opts, cfg)
    assert ev_erased.status == "FILLED"
    assert ev_erased.selected == "D"
    assert ev_erased.erased_resolved is True

    # 5. Multiple marks (close fill ratios above fill_min_threshold)
    ev_multi = evaluate_question_bubbles([0.82, 0.74, 0.02, 0.03], opts, cfg)
    assert ev_multi.status == "MULTIPLE"
    assert ev_multi.selected is None
    assert ev_multi.marked_options == ["A", "B"]

    # 6. Weak ambiguous pair (0.31 vs 0.24 within relative_clear_gap=0.12)
    ev_weak_multi = evaluate_question_bubbles([0.31, 0.24, 0.02, 0.01], opts, cfg)
    assert ev_weak_multi.status == "MULTIPLE"
    assert ev_weak_multi.selected is None


def test_decode_digit_grid_handles_valid_erased_blank_and_multiple() -> None:
    """Digit grid decoder resolves valid/erased digits and emits '?' + warnings on errors."""
    cfg = OMRConfig()
    # 6 columns: 0=ok('2'), 1=blank('?'), 2=erased_resolved('5'), 3=multiple('?'), 4=ok('0'), 5=too_faint('?')
    matrix = [
        [0.02, 0.03, 0.86, 0.01, 0.02, 0.01, 0.02, 0.03, 0.01, 0.02],  # 2
        [0.02] * 10,  # blank
        [0.02, 0.34, 0.01, 0.02, 0.03, 0.82, 0.01, 0.02, 0.01, 0.02],  # 5 (erased 1)
        [0.01, 0.02, 0.78, 0.01, 0.02, 0.72, 0.01, 0.01, 0.02, 0.01],  # multiple (2 & 5)
        [0.91, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01, 0.02],  # 0
        [0.02, 0.03, 0.01, 0.19, 0.02, 0.01, 0.02, 0.01, 0.01, 0.02],  # too faint
    ]

    res = decode_digit_grid(matrix, cfg, field_name="student_id")
    assert res.value == "2?5?0?"
    assert res.is_valid is False
    assert res.column_statuses == [
        "OK",
        "BLANK",
        "ERASED_RESOLVED",
        "MULTIPLE",
        "OK",
        "TOO_FAINT",
    ]
    assert len(res.warnings) == 3


def test_grade_sheet_multi_exam_codes_and_three_scales() -> None:
    """Multi-code grading matches exam_code, evaluates all edge cases, and computes 3 scales."""
    template = build_preset_template(20, "4_options")
    opts = template.options
    meas = _make_blank_measurements(
        20, opts, sbd_digits=[2, 0, 2, 6, 0, 9], code_digits=[1, 0, 2]
    )

    key_101 = {q: "A" for q in range(1, 21)}
    key_102 = {q: opts[(q - 1) % 4] for q in range(1, 21)}

    # Make 15 correct (Q1..Q15), 2 wrong (Q16, Q17), 1 blank (Q18), 1 too_faint (Q19), 1 multiple (Q20)
    for q in range(1, 16):
        correct_idx = opts.index(key_102[q])
        meas.questions_matrix[q][correct_idx] = 0.85 if q != 5 else 0.38  # Q5 light pencil
        if q == 7:
            # Q7 erased wrong + strong correct
            wrong_idx = (correct_idx + 1) % 4
            meas.questions_matrix[q][wrong_idx] = 0.34

    meas.questions_matrix[16][(opts.index(key_102[16]) + 1) % 4] = 0.80  # wrong
    meas.questions_matrix[17][(opts.index(key_102[17]) + 2) % 4] = 0.78  # wrong
    # Q18 stays blank (0.02)
    meas.questions_matrix[19][0] = 0.21  # too faint
    meas.questions_matrix[20][0] = 0.78  # multiple
    meas.questions_matrix[20][1] = 0.75

    result = grade_sheet(meas, {"101": key_101, "102": key_102}, template)

    assert result.student_id == "202609"
    assert result.exam_code == "102"
    assert result.matched_exam_code == "102"
    assert result.exam_key_found is True
    assert result.total_questions == 20
    assert result.correct_count == 15
    assert result.wrong_count == 2
    assert result.blank_count == 2  # Q18 BLANK + Q19 TOO_FAINT
    assert result.too_faint_count == 1
    assert result.multiple_count == 1
    assert result.score_10 == 7.5
    assert result.score_100 == 75.0
    assert result.accuracy_pct == 75.0
    assert result.question_results[7].erased_resolved is True
    assert result.question_results[19].status == "TOO_FAINT"
    assert result.question_results[20].status == "MULTIPLE"


def test_grade_sheet_single_key_fallback_and_missing_multi_key_warning() -> None:
    """Single-key fallback applies when 1 key exists; unmatched multi-key flags warning."""
    template = build_preset_template(20, "3_options")
    opts = template.options
    meas = _make_blank_measurements(
        20, opts, sbd_digits=[0, 0, 1, 2, 3, 4], code_digits=None
    )
    for q in range(1, 11):
        meas.questions_matrix[q][0] = 0.90  # 10 'A's

    # Single key fallback with unreadable exam code '???'
    res_single = grade_sheet(meas, {"101": ["A"] * 20}, template)
    assert res_single.exam_code == "???"
    assert res_single.exam_key_found is True
    assert res_single.matched_exam_code == "101"
    assert res_single.correct_count == 10
    assert res_single.score_10 == 5.0
    assert len(res_single.warnings) > 0

    # Multi-key with unreadable exam code -> warning and exam_key_found=False
    res_multi = grade_sheet(
        meas, {"101": ["A"] * 20, "102": ["B"] * 20}, template
    )
    assert res_multi.exam_key_found is False
    assert res_multi.matched_exam_code is None
    assert res_multi.score_10 == 0.0
    assert any("not found" in w for w in res_multi.warnings)

    with pytest.raises(AnswerKeyError):
        grade_sheet(
            meas,
            {"101": ["A"] * 20, "102": ["B"] * 20},
            template,
            strict_exam_code=True,
        )


def test_grade_sheet_validates_invalid_answer_key_characters() -> None:
    """Invalid answer option for a 3-option template raises AnswerKeyError."""
    template = build_preset_template(20, "3_options")
    meas = _make_blank_measurements(20, template.options)
    bad_key = ["A"] * 19 + ["D"]  # 'D' not valid for 3_options (A, B, C)
    with pytest.raises(AnswerKeyError):
        grade_sheet(meas, bad_key, template)


def test_end_to_end_rendered_true_false_sheet_to_grade() -> None:
    """Rendered Đúng/Sai sheet read by bubble_reader grades accurately with lowercase key."""
    template = build_preset_template(20, "true_false")
    sheet = render_sheet_bgr(template)

    sbd_centers = template.get_digit_grid_centers_px(template.student_id_block)
    for col_i, digit in enumerate([1, 2, 3, 4, 5, 6]):
        cv2.circle(sheet, sbd_centers[col_i][digit], 20, (35, 35, 35), -1)

    code_centers = template.get_digit_grid_centers_px(template.exam_code_block)
    for col_i, digit in enumerate([2, 0, 1]):
        cv2.circle(sheet, code_centers[col_i][digit], 20, (35, 35, 35), -1)

    q_centers = template.get_question_centers_px()
    raw_key = ["đ" if q % 2 == 1 else "s" for q in range(1, 21)]
    for q in range(1, 21):
        # Answer 18 correctly, leave Q19 blank, mark Q20 wrong
        if q <= 18:
            opt_idx = 0 if raw_key[q - 1] == "đ" else 1
            cv2.circle(sheet, q_centers[q][opt_idx][1], 24, (40, 40, 40), -1)
        elif q == 20:
            wrong_idx = 1 if raw_key[q - 1] == "đ" else 0
            cv2.circle(sheet, q_centers[q][wrong_idx][1], 24, (40, 40, 40), -1)

    meas = read_sheet_bubbles(sheet, template)
    res = grade_sheet(meas, {"201": raw_key}, template)

    assert res.student_id == "123456"
    assert res.exam_code == "201"
    assert res.matched_exam_code == "201"
    assert res.correct_count == 18
    assert res.wrong_count == 1
    assert res.blank_count == 1
    assert res.score_10 == 9.0
    assert res.score_100 == 90.0
