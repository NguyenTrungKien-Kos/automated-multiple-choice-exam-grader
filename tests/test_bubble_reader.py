"""Tests for Task 3.1: bubble binarization, micro-alignment, and fill measurement."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import OMRConfig
from src.core.bubble_reader import SheetMeasurements, read_sheet_bubbles
from src.core.orientation import correct_perspective_orientation, rotate_image_cw
from src.core.perspective import detect_and_warp_sheet
from src.core.preprocessing import PipelineDebugArtifacts, preprocess_image
from src.exceptions import ImageLoadError
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import render_sheet_bgr


def _draw_textured_pencil_circle(
    image: np.ndarray,
    center: tuple[int, int],
    radius: int,
    *,
    low: int = 110,
    high: int = 170,
    seed: int = 42,
) -> None:
    """Draw a realistic textured light-pencil mark inside a bubble."""
    rng = np.random.default_rng(seed)
    cx, cy = center
    h, w = image.shape[:2]
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    patch = image[y1:y2, x1:x2]
    noise = rng.integers(low, high + 1, size=(y2 - y1, x2 - x1), dtype=np.uint8)
    for ch in range(3):
        patch[:, :, ch] = np.where(mask, noise, patch[:, :, ch])


def test_blank_erased_light_pencil_and_dark_pen_separation() -> None:
    """Fill ratios clearly separate blank (with printed letters), erased, light pencil, and dark pen."""
    template = build_preset_template(20, "4_options")
    sheet = render_sheet_bgr(template)
    q_centers = template.get_question_centers_px()

    # Q1: A = dark pen, B = light pencil, C = very faint erased haze, D = blank (with printed 'D')
    cv2.circle(sheet, q_centers[1][0][1], 26, (28, 28, 28), -1)
    cv2.circle(sheet, q_centers[1][1][1], 25, (152, 152, 152), -1)
    cv2.circle(sheet, q_centers[1][2][1], 24, (212, 212, 212), -1)

    # Q2: A = textured pencil, B = leftover 25% erased smudge, C & D = blank
    _draw_textured_pencil_circle(sheet, q_centers[2][0][1], 25, low=115, high=172, seed=7)
    bx, by = q_centers[2][1][1]
    cv2.circle(sheet, (bx, by), 24, (212, 212, 212), -1)
    cv2.circle(sheet, (bx - 5, by - 4), 10, (125, 125, 125), -1)

    cfg = OMRConfig(collect_debug_images=True)
    artifacts = PipelineDebugArtifacts()
    meas = read_sheet_bubbles(sheet, template, config=cfg, debug_artifacts=artifacts)

    assert isinstance(meas, SheetMeasurements)
    q1 = meas.get_question_ratios_dict(1)
    q2 = meas.get_question_ratios_dict(2)
    q3 = meas.get_question_ratios_dict(3)  # All blank with A, B, C, D printed inside

    # Blank bubbles with printed A/B/C/D remain well below fill_min_threshold
    assert max(q3.values()) < 0.12
    assert q1["D"] < 0.12

    # Very faint erased haze stays near zero, far below light pencil
    assert q1["C"] < 0.10
    assert q1["B"] > 0.85
    assert q1["A"] > 0.95
    assert q1["B"] - q1["D"] > 0.70

    # Textured pencil vs leftover 25% smudge
    assert q2["A"] > 0.80
    assert q2["B"] < 0.45
    assert q2["A"] - q2["B"] >= cfg.erase_gap_threshold

    assert artifacts.bubble_binary is not None
    assert artifacts.bubble_grid_overlay is not None


def test_digit_grids_student_id_and_exam_code_measurements() -> None:
    """Student ID (6x10) and Exam Code (3x10) fill ratios peak strictly at marked digits."""
    template = build_preset_template(30, "3_options")
    sheet = render_sheet_bgr(template)

    expected_sbd = [2, 0, 2, 6, 4, 9]
    sbd_centers = template.get_digit_grid_centers_px(template.student_id_block)
    for col_i, digit in enumerate(expected_sbd):
        cv2.circle(sheet, sbd_centers[col_i][digit], 20, (35, 35, 35), -1)

    expected_code = [1, 0, 5]
    code_centers = template.get_digit_grid_centers_px(template.exam_code_block)
    for col_i, digit in enumerate(expected_code):
        cv2.circle(sheet, code_centers[col_i][digit], 20, (45, 45, 45), -1)

    meas = read_sheet_bubbles(sheet, template)

    assert len(meas.student_id_matrix) == 6
    for col_i, digit in enumerate(expected_sbd):
        col_ratios = meas.student_id_matrix[col_i]
        assert len(col_ratios) == 10
        assert int(np.argmax(col_ratios)) == digit
        assert col_ratios[digit] > 0.85
        other_max = max(r for idx, r in enumerate(col_ratios) if idx != digit)
        assert other_max < 0.10

    assert len(meas.exam_code_matrix) == 3
    for col_i, digit in enumerate(expected_code):
        col_ratios = meas.exam_code_matrix[col_i]
        assert len(col_ratios) == 10
        assert int(np.argmax(col_ratios)) == digit
        assert col_ratios[digit] > 0.85


def test_micro_alignment_recovers_small_block_shift() -> None:
    """Micro-alignment compensates for +-4 px residual shift in warped sheets."""
    template = build_preset_template(40, "4_options")
    sheet = render_sheet_bgr(template)
    q_centers = template.get_question_centers_px()

    for qn in range(1, 21):
        cv2.circle(sheet, q_centers[qn][(qn - 1) % 4][1], 25, (30, 30, 30), -1)

    shift_x, shift_y = 3, -4
    affine = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(
        sheet,
        affine,
        (sheet.shape[1], sheet.shape[0]),
        borderValue=(255, 255, 255),
    )

    cfg = OMRConfig(micro_align_max_shift_px=4)
    meas = read_sheet_bubbles(shifted, template, config=cfg)

    for block in template.question_blocks:
        assert meas.block_shifts[block.block_id] == (shift_x, shift_y)

    for qn in range(1, 21):
        chosen_idx = (qn - 1) % 4
        ratios = meas.questions_matrix[qn]
        assert ratios[chosen_idx] > 0.90
        assert max(r for i, r in enumerate(ratios) if i != chosen_idx) < 0.10


@pytest.mark.parametrize("question_type", ["4_options", "true_false"])
def test_end_to_end_rotated_tilted_shadowed_sheet_measurements(
    question_type: str,
) -> None:
    """Full Task 2.1 -> 2.3 -> 3.1 pipeline accurately reads shadowed, tilted, rotated sheets."""
    num_q = 50 if question_type == "true_false" else 30
    template = build_preset_template(num_q, question_type)
    sheet = render_sheet_bgr(template)
    q_centers = template.get_question_centers_px()
    num_opts = len(template.options)

    expected_answers = {}
    for qn in range(1, num_q + 1):
        opt_idx = qn % num_opts
        expected_answers[qn] = opt_idx
        cx, cy = q_centers[qn][opt_idx][1]
        if qn % 3 == 0:
            # Light pencil every 3rd question
            cv2.circle(sheet, (cx, cy), 22, (145, 145, 145), -1)
        else:
            cv2.circle(sheet, (cx, cy), 22, (35, 35, 35), -1)

    # Rotate 90 deg CW, add haze + diagonal shadow + perspective warp onto dark background
    rotated = rotate_image_cw(sheet, 90)
    hazy = np.clip(rotated.astype(np.float32) * 0.78 + 28.0, 0, 255).astype(np.uint8)
    grad = np.linspace(0.48, 1.0, hazy.shape[1], dtype=np.float32)[None, :]
    shadowed = np.clip(hazy.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)

    sh, sw = shadowed.shape[:2]
    cw, ch = int(sw * 1.28), int(sh * 1.28)
    canvas = np.full((ch, cw, 3), 80, dtype=np.uint8)
    src_quad = np.array(
        [[0.0, 0.0], [sw - 1.0, 0.0], [sw - 1.0, sh - 1.0], [0.0, sh - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [
            [sw * 0.15, sh * 0.13],
            [sw * 1.12, sh * 0.10],
            [sw * 1.15, sh * 1.15],
            [sw * 0.11, sh * 1.12],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(shadowed, matrix, (cw, ch))
    mask = cv2.warpPerspective(
        np.full((sh, sw), 255, dtype=np.uint8), matrix, (cw, ch)
    )
    canvas[mask > 127] = warped[mask > 127]

    cfg = OMRConfig(collect_debug_images=True)
    prep = preprocess_image(canvas, config=cfg)
    persp = detect_and_warp_sheet(prep, template=template, config=cfg)
    orient = correct_perspective_orientation(
        persp,
        template=template,
        config=cfg,
        debug_artifacts=prep.debug_artifacts,
    )
    meas = read_sheet_bubbles(
        orient.upright_bgr,
        template,
        config=cfg,
        debug_artifacts=prep.debug_artifacts,
    )

    for qn, expected_idx in expected_answers.items():
        ratios = meas.questions_matrix[qn]
        assert int(np.argmax(ratios)) == expected_idx
        assert ratios[expected_idx] >= 0.70
        other_max = max(r for idx, r in enumerate(ratios) if idx != expected_idx)
        assert other_max < 0.15

    assert prep.debug_artifacts is not None
    assert prep.debug_artifacts.bubble_binary is not None
    assert prep.debug_artifacts.bubble_grid_overlay is not None


def test_read_sheet_bubbles_rejects_empty_input() -> None:
    """Empty image raises ImageLoadError."""
    template = build_preset_template(20, "4_options")
    with pytest.raises(ImageLoadError):
        read_sheet_bubbles(np.empty((0, 0, 3), dtype=np.uint8), template)
