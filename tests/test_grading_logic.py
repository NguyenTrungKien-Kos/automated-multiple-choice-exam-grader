"""Integration tests for Task 4.3: hybrid grading thresholds, SBD/Code decoding, and 3 score scales."""

from __future__ import annotations

from pathlib import Path

from src.config import OMRConfig
from src.core.grader import decode_digit_grid, evaluate_question_bubbles, grade_sheet
from src.core.pipeline import process_single_image
from src.io.answer_key import parse_answer_file
from src.io.image_loader import load_pages
from src.templates.presets import build_preset_template

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def test_hybrid_threshold_matrix_for_all_marking_cases() -> None:
    """Verify light pencil, erased+strong, double mark, too faint, and blank thresholds."""
    cfg = OMRConfig()
    opts = ["A", "B", "C", "D"]

    # Light pencil above fill_min_threshold
    light = evaluate_question_bubbles([0.04, 0.34, 0.03, 0.02], opts, cfg, question_number=1)
    assert light.status == "FILLED"
    assert light.selected == "B"
    assert light.erased_resolved is False

    # Erased (~0.34) + strong mark (0.88): dominance gap >= 0.22 -> resolves to C
    erased = evaluate_question_bubbles([0.34, 0.03, 0.88, 0.02], opts, cfg, question_number=2)
    assert erased.status == "FILLED"
    assert erased.selected == "C"
    assert erased.erased_resolved is True

    # Double mark: two strong bubbles -> MULTIPLE
    double = evaluate_question_bubbles([0.82, 0.78, 0.02, 0.01], opts, cfg, question_number=3)
    assert double.status == "MULTIPLE"
    assert double.selected is None

    # Too faint: weak trace below fill_min_threshold -> TOO_FAINT
    faint = evaluate_question_bubbles([0.02, 0.19, 0.03, 0.02], opts, cfg, question_number=4)
    assert faint.status == "TOO_FAINT"
    assert faint.selected is None

    # Blank: background noise only -> BLANK
    blank = evaluate_question_bubbles([0.02, 0.03, 0.01, 0.02], opts, cfg, question_number=5)
    assert blank.status == "BLANK"
    assert blank.selected is None


def test_sbd_and_exam_code_decoding_and_warnings() -> None:
    """Digit grid decoder handles valid digits, erased marks, blank, and multiple marks."""
    cfg = OMRConfig()
    col_ok = [0.02] * 10
    col_ok[4] = 0.88

    col_erased = [0.02] * 10
    col_erased[1] = 0.33
    col_erased[7] = 0.89

    col_blank = [0.03] * 10

    col_multi = [0.02] * 10
    col_multi[2] = 0.82
    col_multi[8] = 0.79

    decoded_ok = decode_digit_grid([col_ok, col_erased, col_ok], cfg, field_name="exam_code")
    assert decoded_ok.is_valid is True
    assert decoded_ok.value == "474"
    assert decoded_ok.column_statuses == ["OK", "ERASED_RESOLVED", "OK"]

    decoded_bad = decode_digit_grid(
        [col_ok, col_blank, col_multi], cfg, field_name="student_id"
    )
    assert decoded_bad.is_valid is False
    assert decoded_bad.value == "4??"
    assert decoded_bad.column_statuses == ["OK", "BLANK", "MULTIPLE"]
    assert len(decoded_bad.warnings) == 2


def test_end_to_end_sample_hard_cases_sheet() -> None:
    """Real CV pipeline accurately grades light pencil, erased, multiple, too-faint, and blank."""
    template = build_preset_template(20, "4_options")
    keys = parse_answer_file(SAMPLES_DIR / "answer_keys.csv", None, 20, template.options)
    page = load_pages(SAMPLES_DIR / "hard_cases" / "hard_cases_20q_4opt_code101.png")[0]

    res = process_single_image(page.image, page.source_name, 0, template, keys)
    assert res.status == "OK"
    assert res.grade_result is not None

    g = res.grade_result
    assert g.student_id == "202614"
    assert g.exam_code == "101"
    assert g.matched_exam_code == "101"
    assert g.correct_count == 14
    assert g.wrong_count == 0
    assert g.blank_count == 4  # Q9-Q10 (TOO_FAINT) + Q11-Q12 (BLANK)
    assert g.too_faint_count == 2
    assert g.multiple_count == 2  # Q7-Q8 (MULTIPLE)
    assert g.score_10 == 7.0
    assert g.score_100 == 70.0

    # Q1-Q4: light pencil
    for q in range(1, 5):
        assert g.question_results[q].status == "FILLED"
        assert g.question_results[q].is_correct is True

    # Q5-Q6: erased smudge + strong fill
    for q in (5, 6):
        assert g.question_results[q].status == "FILLED"
        assert g.question_results[q].erased_resolved is True
        assert g.question_results[q].is_correct is True

    # Q7-Q8: double mark -> MULTIPLE
    for q in (7, 8):
        assert g.question_results[q].status == "MULTIPLE"
        assert g.question_results[q].is_correct is False

    # Q9-Q10: too faint -> TOO_FAINT
    for q in (9, 10):
        assert g.question_results[q].status == "TOO_FAINT"
        assert g.question_results[q].is_correct is False

    # Q11-Q12: blank -> BLANK
    for q in (11, 12):
        assert g.question_results[q].status == "BLANK"
        assert g.question_results[q].is_correct is False
