"""Preset OMR template definitions for 20/30/40/50 questions across 4, 3, and Đ/S options."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

from src.exceptions import TemplateMismatchError
from src.templates.schema import (
    CornerMarkerSpec,
    DigitGridBlock,
    OMRTemplate,
    OrientationAnchorSpec,
    QuestionBlock,
    save_template_json,
)

CANONICAL_A4_SIZE: Tuple[int, int] = (2480, 3508)

SUPPORTED_QUESTION_COUNTS: Tuple[int, ...] = (20, 30, 40, 50)

QUESTION_TYPE_OPTIONS: Dict[str, List[str]] = {
    "4_options": ["A", "B", "C", "D"],
    "3_options": ["A", "B", "C"],
    "true_false": ["Đ", "S"],
}

QUESTION_TYPE_LABELS: Dict[str, str] = {
    "4_options": "4 đáp án (A, B, C, D)",
    "3_options": "3 đáp án (A, B, C)",
    "true_false": "Đúng / Sai (Đ, S)",
}

# Column distributions on portrait A4: (questions_per_column, row_spacing_px)
_COLUMN_LAYOUTS: Dict[int, Tuple[List[int], int]] = {
    20: ([10, 10], 145),
    30: ([10, 10, 10], 145),
    40: ([20, 20], 96),
    50: ([17, 17, 16], 110),
}

# Horizontal bubble spacing and first-option x offset relative to column box left edge
_OPTION_X_LAYOUT_2COL: Dict[int, Tuple[int, int]] = {
    4: (220, 210),
    3: (260, 260),
    2: (340, 320),
}

_OPTION_X_LAYOUT_3COL: Dict[int, Tuple[int, int]] = {
    4: (190, 128),
    3: (215, 165),
    2: (260, 210),
}


def get_preset_id(num_questions: int, question_type: str) -> str:
    """Return canonical template_id for a (num_questions, question_type) preset."""
    if num_questions not in SUPPORTED_QUESTION_COUNTS:
        raise TemplateMismatchError(
            f"Unsupported question count {num_questions}. "
            f"Expected one of {SUPPORTED_QUESTION_COUNTS}."
        )
    if question_type not in QUESTION_TYPE_OPTIONS:
        raise TemplateMismatchError(
            f"Unsupported question type {question_type!r}. "
            f"Expected one of {tuple(QUESTION_TYPE_OPTIONS.keys())}."
        )
    return f"omr_{num_questions}q_{question_type}"


def _default_corner_spec(w: int, h: int) -> CornerMarkerSpec:
    return CornerMarkerSpec(
        strategy="hybrid_fiducial",
        marker_size_norm=92.0 / w,
        positions={
            "TL": (158.0 / w, 158.0 / h),
            "TR": ((w - 158.0) / w, 158.0 / h),
            "BR": ((w - 158.0) / w, (h - 158.0) / h),
            "BL": (158.0 / w, (h - 158.0) / h),
        },
        outer_frame_rect=(80.0 / w, 80.0 / h, (w - 160.0) / w, (h - 160.0) / h),
    )


def _default_orientation_spec(w: int, h: int) -> OrientationAnchorSpec:
    return OrientationAnchorSpec(
        anchor_type="tl_badge_and_top_bar",
        tl_badge_rect=(224.0 / w, 118.0 / h, 72.0 / w, 80.0 / h),
        top_bar_rect=(320.0 / w, 126.0 / h, (w - 640.0) / w, 64.0 / h),
        expected_corner="TL",
    )


def _default_student_id_block(w: int, h: int) -> DigitGridBlock:
    return DigitGridBlock(
        name="student_id",
        num_digits=6,
        origin_x=1350.0 / w,
        origin_y=420.0 / h,
        col_spacing=76.0 / w,
        row_spacing=64.0 / h,
        bubble_radius=23.0 / w,
        orientation="vertical_columns",
        has_border=True,
        border_rect=(1230.0 / w, 240.0 / h, 590.0 / w, 820.0 / h),
    )


def _default_exam_code_block(w: int, h: int) -> DigitGridBlock:
    return DigitGridBlock(
        name="exam_code",
        num_digits=3,
        origin_x=2030.0 / w,
        origin_y=420.0 / h,
        col_spacing=92.0 / w,
        row_spacing=64.0 / h,
        bubble_radius=23.0 / w,
        orientation="vertical_columns",
        has_border=True,
        border_rect=(1860.0 / w, 240.0 / h, 480.0 / w, 820.0 / h),
    )


def _build_question_blocks(
    num_questions: int,
    options: Sequence[str],
    w: int,
    h: int,
) -> List[QuestionBlock]:
    col_counts, row_spacing_px = _COLUMN_LAYOUTS[num_questions]
    num_cols = len(col_counts)
    x_margin = 140.0
    usable_width = w - 2.0 * x_margin
    col_gap = 70.0 if num_cols == 2 else 65.0
    col_width = (usable_width - (num_cols - 1) * col_gap) / num_cols

    bubble_radius_px = 30.0 if num_cols == 2 else 26.0
    x_layout = _OPTION_X_LAYOUT_2COL if num_cols == 2 else _OPTION_X_LAYOUT_3COL
    first_opt_offset, opt_spacing_px = x_layout[len(options)]

    box_y = 1120.0
    header_offset_y = 135.0
    max_rows = max(col_counts)
    box_height = header_offset_y + (max_rows - 1) * row_spacing_px + 80.0

    blocks: List[QuestionBlock] = []
    current_q = 1
    for col_idx, count in enumerate(col_counts):
        box_x = x_margin + col_idx * (col_width + col_gap)
        start_q = current_q
        end_q = current_q + count - 1
        current_q = end_q + 1

        blocks.append(
            QuestionBlock(
                block_id=f"col_{col_idx + 1}_q{start_q}_{end_q}",
                start_q=start_q,
                end_q=end_q,
                options=list(options),
                origin_x=(box_x + first_opt_offset) / w,
                origin_y=(box_y + header_offset_y) / h,
                col_spacing=opt_spacing_px / w,
                row_spacing=row_spacing_px / h,
                bubble_radius=bubble_radius_px / w,
                has_border=True,
                border_rect=(box_x / w, box_y / h, col_width / w, box_height / h),
            )
        )

    return blocks


def build_preset_template(num_questions: int, question_type: str) -> OMRTemplate:
    """Build and validate an OMRTemplate preset for the given count and option type."""
    template_id = get_preset_id(num_questions, question_type)
    options = QUESTION_TYPE_OPTIONS[question_type]
    type_label = QUESTION_TYPE_LABELS[question_type]
    w, h = CANONICAL_A4_SIZE

    template = OMRTemplate(
        template_id=template_id,
        name=f"Phiếu {num_questions} câu - {type_label}",
        canonical_size=CANONICAL_A4_SIZE,
        corner_spec=_default_corner_spec(w, h),
        orientation_spec=_default_orientation_spec(w, h),
        student_id_block=_default_student_id_block(w, h),
        exam_code_block=_default_exam_code_block(w, h),
        question_blocks=_build_question_blocks(num_questions, options, w, h),
        question_type_summary=question_type,
        version="1.0",
    )
    template.validate()
    return template


def generate_all_preset_templates() -> Dict[str, OMRTemplate]:
    """Generate all 12 standard presets (20/30/40/50 questions x 4/3/Đ-S)."""
    presets: Dict[str, OMRTemplate] = {}
    for num_q in SUPPORTED_QUESTION_COUNTS:
        for q_type in QUESTION_TYPE_OPTIONS:
            tpl = build_preset_template(num_q, q_type)
            presets[tpl.template_id] = tpl
    return presets


def export_all_presets_to_dir(
    output_dir: Union[str, Path] = "templates_configs",
) -> List[Path]:
    """Generate and write all 12 preset JSON files into output_dir."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for tpl_id, tpl in generate_all_preset_templates().items():
        written.append(save_template_json(tpl, target_dir / f"{tpl_id}.json"))
    return written
