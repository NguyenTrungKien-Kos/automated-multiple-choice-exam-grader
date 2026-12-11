"""Hybrid OMR bubble evaluation, Student ID/Exam Code decoding, and grading logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

from src.config import DEFAULT_CONFIG, OMRConfig
from src.core.bubble_reader import SheetMeasurements
from src.exceptions import AnswerKeyError, TemplateMismatchError
from src.templates.schema import OMRTemplate

BubbleStatus = Literal["FILLED", "BLANK", "TOO_FAINT", "MULTIPLE"]
DigitColumnStatus = Literal["OK", "BLANK", "TOO_FAINT", "MULTIPLE", "ERASED_RESOLVED"]

AnswerKeyInput = Union[
    Mapping[str, Mapping[int, str]],
    Mapping[str, Sequence[str]],
    Mapping[int, str],
    Sequence[str],
]


@dataclass
class QuestionEvaluation:
    """Evaluation result for a single multiple-choice question."""

    question_number: int
    options: List[str]
    ratios: Dict[str, float]
    selected: Optional[str]
    status: BubbleStatus
    marked_options: List[str] = field(default_factory=list)
    erased_resolved: bool = False
    best_ratio: float = 0.0
    second_ratio: float = 0.0
    correct_answer: Optional[str] = None
    is_correct: bool = False


@dataclass
class DigitGridResult:
    """Decoded value and per-column diagnostics for Student ID or Exam Code."""

    value: str
    is_valid: bool
    per_digit: List[Optional[str]]
    column_statuses: List[DigitColumnStatus]
    warnings: List[str] = field(default_factory=list)


@dataclass
class GradeResult:
    """Complete OMR grading result for a single sheet."""

    student_id: str
    student_id_result: DigitGridResult
    exam_code: str
    exam_code_result: DigitGridResult
    matched_exam_code: Optional[str]
    exam_key_found: bool
    total_questions: int
    correct_count: int
    wrong_count: int
    blank_count: int
    too_faint_count: int
    multiple_count: int
    score_10: float
    score_100: float
    accuracy_pct: float
    question_results: Dict[int, QuestionEvaluation]
    warnings: List[str] = field(default_factory=list)


def evaluate_question_bubbles(
    ratios: Sequence[float],
    options: Sequence[str],
    config: Optional[OMRConfig] = None,
    *,
    question_number: int = 0,
) -> QuestionEvaluation:
    """Evaluate fill ratios of one question using hybrid fixed + relative thresholds.

    Cases:
      1. r1 < fill_min_threshold -> BLANK or TOO_FAINT (0 pts).
      2. Only 1 bubble >= fill_min_threshold -> FILLED if clearly above background/r2;
         if r2 is non-trivial noise within relative_clear_gap, treated as MULTIPLE.
      3. >= 2 bubbles >= fill_min_threshold -> if r1 >= fill_strong_threshold and
         (r1 - r2) >= max(erase_gap_threshold, double_mark_delta), resolve as FILLED
         with erased_resolved=True.
      4. Otherwise -> MULTIPLE (0 pts).
    """
    if len(ratios) != len(options):
        raise ValueError(
            f"Length mismatch between ratios ({len(ratios)}) and options ({len(options)})."
        )
    if len(options) < 2:
        raise ValueError("A question must have at least 2 options.")

    cfg = config or DEFAULT_CONFIG
    opt_list = [str(o) for o in options]
    ratio_list = [float(r) for r in ratios]
    ratio_map = dict(zip(opt_list, ratio_list))

    ranked = sorted(
        zip(opt_list, ratio_list),
        key=lambda item: item[1],
        reverse=True,
    )
    best_opt, r1 = ranked[0]
    second_opt, r2 = ranked[1]

    faint_trace_floor = max(0.12, cfg.fill_min_threshold * 0.45)
    dominance_gap = max(cfg.erase_gap_threshold, cfg.double_mark_delta)

    # Case 1: Highest bubble below minimum fill threshold -> BLANK or TOO_FAINT
    if r1 < cfg.fill_min_threshold:
        status: BubbleStatus = "TOO_FAINT" if r1 >= faint_trace_floor else "BLANK"
        return QuestionEvaluation(
            question_number=question_number,
            options=opt_list,
            ratios=ratio_map,
            selected=None,
            status=status,
            marked_options=[],
            erased_resolved=False,
            best_ratio=r1,
            second_ratio=r2,
        )

    above_min = [opt for opt, r in zip(opt_list, ratio_list) if r >= cfg.fill_min_threshold]

    # Case 2: Only one bubble reaches fill_min_threshold
    if len(above_min) == 1:
        # Reject weak ambiguous marks where r2 is nearly as dark as a weak r1
        if (
            r1 < cfg.fill_strong_threshold
            and r2 >= faint_trace_floor
            and (r1 - r2) < cfg.relative_clear_gap
        ):
            return QuestionEvaluation(
                question_number=question_number,
                options=opt_list,
                ratios=ratio_map,
                selected=None,
                status="MULTIPLE",
                marked_options=[best_opt, second_opt],
                erased_resolved=False,
                best_ratio=r1,
                second_ratio=r2,
            )

        return QuestionEvaluation(
            question_number=question_number,
            options=opt_list,
            ratios=ratio_map,
            selected=best_opt,
            status="FILLED",
            marked_options=[best_opt],
            erased_resolved=False,
            best_ratio=r1,
            second_ratio=r2,
        )

    # Case 3: >= 2 bubbles >= fill_min_threshold, check if strongest clearly dominates erased mark
    if r1 >= cfg.fill_strong_threshold and (r1 - r2) >= dominance_gap:
        return QuestionEvaluation(
            question_number=question_number,
            options=opt_list,
            ratios=ratio_map,
            selected=best_opt,
            status="FILLED",
            marked_options=[best_opt],
            erased_resolved=True,
            best_ratio=r1,
            second_ratio=r2,
        )

    # Case 4: Multiple marks without clear dominance
    return QuestionEvaluation(
        question_number=question_number,
        options=opt_list,
        ratios=ratio_map,
        selected=None,
        status="MULTIPLE",
        marked_options=above_min,
        erased_resolved=False,
        best_ratio=r1,
        second_ratio=r2,
    )


def decode_digit_grid(
    matrix: Sequence[Sequence[float]],
    config: Optional[OMRConfig] = None,
    *,
    digits: Optional[Sequence[str]] = None,
    field_name: str = "digit_grid",
) -> DigitGridResult:
    """Decode a digit bubble matrix ([col][row]) into a digit string with '?' on errors."""
    cfg = config or DEFAULT_CONFIG
    if not matrix:
        return DigitGridResult(
            value="",
            is_valid=False,
            per_digit=[],
            column_statuses=[],
            warnings=[f"{field_name} matrix is empty."],
        )

    digit_labels = (
        [str(d) for d in digits]
        if digits is not None
        else [str(i) for i in range(len(matrix[0]))]
    )
    faint_trace_floor = max(0.12, cfg.digit_fill_min_threshold * 0.45)
    dominance_gap = max(cfg.erase_gap_threshold, cfg.double_mark_delta)

    chars: List[str] = []
    per_digit: List[Optional[str]] = []
    statuses: List[DigitColumnStatus] = []
    warnings: List[str] = []

    for col_idx, col_ratios in enumerate(matrix):
        if len(col_ratios) != len(digit_labels):
            raise ValueError(
                f"{field_name} column {col_idx} length ({len(col_ratios)}) "
                f"does not match digit labels ({len(digit_labels)})."
            )
        ranked = sorted(
            zip(digit_labels, (float(r) for r in col_ratios)),
            key=lambda item: item[1],
            reverse=True,
        )
        best_d, r1 = ranked[0]
        second_d, r2 = ranked[1] if len(ranked) > 1 else ("", 0.0)

        if r1 < cfg.digit_fill_min_threshold:
            col_status: DigitColumnStatus = (
                "TOO_FAINT" if r1 >= faint_trace_floor else "BLANK"
            )
            chars.append("?")
            per_digit.append(None)
            statuses.append(col_status)
            warnings.append(
                f"{field_name} column {col_idx + 1}: no mark above threshold "
                f"(max={r1:.2f} < {cfg.digit_fill_min_threshold:.2f})."
            )
            continue

        above_min_count = sum(1 for r in col_ratios if float(r) >= cfg.digit_fill_min_threshold)
        if above_min_count == 1:
            if (
                r1 < cfg.fill_strong_threshold
                and r2 >= faint_trace_floor
                and (r1 - r2) < cfg.relative_clear_gap
            ):
                chars.append("?")
                per_digit.append(None)
                statuses.append("MULTIPLE")
                warnings.append(
                    f"{field_name} column {col_idx + 1}: ambiguous marks "
                    f"({best_d}={r1:.2f}, {second_d}={r2:.2f})."
                )
            else:
                chars.append(best_d)
                per_digit.append(best_d)
                statuses.append("OK")
            continue

        if r1 >= cfg.fill_strong_threshold and (r1 - r2) >= dominance_gap:
            chars.append(best_d)
            per_digit.append(best_d)
            statuses.append("ERASED_RESOLVED")
        else:
            chars.append("?")
            per_digit.append(None)
            statuses.append("MULTIPLE")
            warnings.append(
                f"{field_name} column {col_idx + 1}: multiple marks "
                f"({best_d}={r1:.2f}, {second_d}={r2:.2f})."
            )

    value = "".join(chars)
    return DigitGridResult(
        value=value,
        is_valid="?" not in value,
        per_digit=per_digit,
        column_statuses=statuses,
        warnings=warnings,
    )


def _normalize_single_key_map(
    raw_key: Union[Mapping[int, str], Sequence[str]],
    template: OMRTemplate,
    code_label: str,
) -> Dict[int, str]:
    """Convert {q_num: opt} or [opt1, opt2, ...] into a validated {1..N: OPT} dict."""
    expected_q_options: Dict[int, List[str]] = {}
    for block in template.question_blocks:
        for q_num in range(block.start_q, block.end_q + 1):
            expected_q_options[q_num] = [o.strip().upper() for o in block.options]

    total_q = template.total_questions
    if isinstance(raw_key, Mapping):
        parsed: Dict[int, str] = {}
        for k, v in raw_key.items():
            try:
                q_num = int(k)
            except (TypeError, ValueError) as exc:
                raise AnswerKeyError(
                    f"Invalid question number {k!r} in answer key '{code_label}'."
                ) from exc
            parsed[q_num] = str(v).strip().upper()
    elif isinstance(raw_key, Sequence) and not isinstance(raw_key, (str, bytes)):
        if len(raw_key) != total_q:
            raise AnswerKeyError(
                f"Answer key '{code_label}' has {len(raw_key)} answers, "
                f"expected {total_q}."
            )
        parsed = {idx + 1: str(val).strip().upper() for idx, val in enumerate(raw_key)}
    else:
        raise AnswerKeyError(
            f"Unsupported answer key format for '{code_label}': {type(raw_key).__name__}."
        )

    missing = [q for q in range(1, total_q + 1) if q not in parsed]
    if missing:
        raise AnswerKeyError(
            f"Answer key '{code_label}' is missing questions: {missing[:5]}"
            + ("..." if len(missing) > 5 else "")
        )

    for q_num in range(1, total_q + 1):
        ans = parsed[q_num]
        valid_opts = expected_q_options[q_num]
        if ans not in valid_opts:
            raise AnswerKeyError(
                f"Invalid answer {ans!r} for question {q_num} in key '{code_label}'. "
                f"Expected one of {valid_opts}."
            )

    return {q_num: parsed[q_num] for q_num in range(1, total_q + 1)}


def _normalize_answer_keys(
    answer_keys: Any,
    template: OMRTemplate,
) -> Dict[str, Dict[int, str]]:
    """Normalize multi-code or single-code answer key inputs into {code: {q_num: OPT}}."""
    if hasattr(answer_keys, "keys_by_code"):
        answer_keys = answer_keys.keys_by_code

    if answer_keys is None:
        raise AnswerKeyError("Answer keys cannot be None.")

    if isinstance(answer_keys, Sequence) and not isinstance(answer_keys, (str, bytes)):
        return {"DEFAULT": _normalize_single_key_map(answer_keys, template, "DEFAULT")}

    if isinstance(answer_keys, Mapping):
        if not answer_keys:
            raise AnswerKeyError("Answer keys mapping is empty.")
        first_val = next(iter(answer_keys.values()))
        # Detect flat {1: 'A', 2: 'B', ...} vs multi-code {'101': {1: 'A', ...}}
        if isinstance(first_val, str):
            return {
                "DEFAULT": _normalize_single_key_map(
                    answer_keys,  # type: ignore[arg-type]
                    template,
                    "DEFAULT",
                )
            }
        normalized: Dict[str, Dict[int, str]] = {}
        for raw_code, raw_map in answer_keys.items():
            code = str(raw_code).strip()
            if not code:
                raise AnswerKeyError("Exam code key cannot be empty.")
            normalized[code] = _normalize_single_key_map(raw_map, template, code)
        return normalized

    raise AnswerKeyError(
        f"Unsupported answer_keys type: {type(answer_keys).__name__}."
    )


def grade_sheet(
    measurements: SheetMeasurements,
    answer_keys: AnswerKeyInput,
    template: OMRTemplate,
    config: Optional[OMRConfig] = None,
    *,
    strict_exam_code: bool = False,
) -> GradeResult:
    """Decode Student ID / Exam Code and grade all questions against standard answer keys."""
    cfg = config or DEFAULT_CONFIG
    normalized_keys = _normalize_answer_keys(answer_keys, template)

    sbd_res = decode_digit_grid(
        measurements.student_id_matrix,
        cfg,
        digits=template.student_id_block.digits,
        field_name="student_id",
    )
    code_res = decode_digit_grid(
        measurements.exam_code_matrix,
        cfg,
        digits=template.exam_code_block.digits,
        field_name="exam_code",
    )

    warnings: List[str] = []
    warnings.extend(sbd_res.warnings)
    warnings.extend(code_res.warnings)

    # Resolve matching exam code key
    matched_code: Optional[str] = None
    key_map: Optional[Dict[int, str]] = None
    exam_code = code_res.value

    if code_res.is_valid and exam_code in normalized_keys:
        matched_code = exam_code
        key_map = normalized_keys[exam_code]
    elif len(normalized_keys) == 1 and cfg.fallback_single_exam_code:
        only_code, only_map = next(iter(normalized_keys.items()))
        matched_code = only_code
        key_map = only_map
        if code_res.is_valid and exam_code != only_code:
            warnings.append(
                f"Exam code '{exam_code}' did not match key '{only_code}'; "
                f"used fallback single key '{only_code}'."
            )
        elif not code_res.is_valid and only_code != "DEFAULT":
            warnings.append(
                f"Exam code '{exam_code}' could not be fully decoded; "
                f"used fallback single key '{only_code}'."
            )
    else:
        available = sorted(normalized_keys.keys())
        msg = (
            f"Exam code '{exam_code}' not found in available answer keys {available}."
        )
        if strict_exam_code:
            raise AnswerKeyError(msg)
        warnings.append(msg)

    total_questions = template.total_questions
    if len(measurements.questions_matrix) != total_questions:
        raise TemplateMismatchError(
            f"Measured question count ({len(measurements.questions_matrix)}) "
            f"does not match template total_questions ({total_questions})."
        )

    question_results: Dict[int, QuestionEvaluation] = {}
    correct_count = 0
    wrong_count = 0
    blank_count = 0
    too_faint_count = 0
    multiple_count = 0

    for q_num in range(1, total_questions + 1):
        ratios = measurements.questions_matrix[q_num]
        options = measurements.question_options[q_num]
        ev = evaluate_question_bubbles(
            ratios,
            options,
            cfg,
            question_number=q_num,
        )

        if key_map is not None:
            correct_opt = key_map[q_num]
            ev.correct_answer = correct_opt
            if ev.status in ("BLANK", "TOO_FAINT"):
                blank_count += 1
                if ev.status == "TOO_FAINT":
                    too_faint_count += 1
            elif ev.status == "MULTIPLE":
                multiple_count += 1
            elif ev.selected == correct_opt:
                ev.is_correct = True
                correct_count += 1
            else:
                ev.is_correct = False
                wrong_count += 1
        else:
            if ev.status in ("BLANK", "TOO_FAINT"):
                blank_count += 1
                if ev.status == "TOO_FAINT":
                    too_faint_count += 1
            elif ev.status == "MULTIPLE":
                multiple_count += 1

        question_results[q_num] = ev

    exam_key_found = key_map is not None
    if exam_key_found and total_questions > 0:
        score_10 = round((correct_count / float(total_questions)) * 10.0, 2)
        score_100 = round((correct_count / float(total_questions)) * 100.0, 2)
        accuracy_pct = round((correct_count / float(total_questions)) * 100.0, 2)
    else:
        score_10 = 0.0
        score_100 = 0.0
        accuracy_pct = 0.0

    return GradeResult(
        student_id=sbd_res.value,
        student_id_result=sbd_res,
        exam_code=code_res.value,
        exam_code_result=code_res,
        matched_exam_code=matched_code,
        exam_key_found=exam_key_found,
        total_questions=total_questions,
        correct_count=correct_count,
        wrong_count=wrong_count,
        blank_count=blank_count,
        too_faint_count=too_faint_count,
        multiple_count=multiple_count,
        score_10=score_10,
        score_100=score_100,
        accuracy_pct=accuracy_pct,
        question_results=question_results,
        warnings=warnings,
    )
