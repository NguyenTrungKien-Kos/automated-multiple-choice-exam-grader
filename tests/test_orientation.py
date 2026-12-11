"""Tests for Task 2.3: automatic 0/90/180/270-degree orientation correction."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import OMRConfig
from src.core.orientation import (
    correct_orientation,
    correct_perspective_orientation,
    rotate_image_cw,
)
from src.core.perspective import detect_and_warp_sheet
from src.core.preprocessing import preprocess_image
from src.exceptions import OrientationError
from src.io.image_loader import load_pages
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import render_sheet_bgr


def _simulate_rotated_tilted_photo(
    sheet_bgr: np.ndarray,
    *,
    rotation_cw_deg: int,
    tilt_deg: float = 8.0,
) -> np.ndarray:
    """Rotate a canonical sheet by 0/90/180/270 deg and apply mild perspective tilt."""
    rotated_sheet = rotate_image_cw(sheet_bgr, rotation_cw_deg)
    sh, sw = rotated_sheet.shape[:2]
    canvas_w, canvas_h = int(sw * 1.35), int(sh * 1.35)
    canvas = np.full((canvas_h, canvas_w, 3), 85, dtype=np.uint8)

    cx, cy = canvas_w / 2.0, canvas_h / 2.0
    scale = 0.78
    hw, hh = (sw * scale) / 2.0, (sh * scale) / 2.0
    corners = np.array(
        [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32
    )
    theta = np.radians(tilt_deg)
    rot_m = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float32,
    )
    tilted = corners @ rot_m.T
    # Apply subtle perspective keystoning
    tilted[0] *= 0.94
    tilted[1] *= 0.94
    tilted[2] *= 1.03
    tilted[3] *= 1.03
    dst_quad = tilted + np.array([cx, cy], dtype=np.float32)

    src_quad = np.array(
        [[0.0, 0.0], [sw - 1.0, 0.0], [sw - 1.0, sh - 1.0], [0.0, sh - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(rotated_sheet, matrix, (canvas_w, canvas_h))
    mask = cv2.warpPerspective(
        np.full((sh, sw), 255, dtype=np.uint8), matrix, (canvas_w, canvas_h)
    )
    canvas[mask > 127] = warped[mask > 127]
    return canvas


@pytest.mark.parametrize("input_rotation_deg", [0, 90, 180, 270])
def test_end_to_end_loader_preprocess_perspective_orientation_all_4_angles(
    input_rotation_deg: int,
) -> None:
    """Full Task 2.1 -> 2.3 pipeline restores 0/90/180/270 rotated + tilted sheets to upright 0 deg."""
    template = build_preset_template(30, "4_options")
    clean_sheet = render_sheet_bgr(template)
    photo_bgr = _simulate_rotated_tilted_photo(
        clean_sheet, rotation_cw_deg=input_rotation_deg, tilt_deg=9.0
    )

    ok, encoded = cv2.imencode(".png", photo_bgr)
    assert ok
    pages = load_pages(encoded.tobytes(), source_name=f"rot_{input_rotation_deg}.png")
    assert len(pages) == 1

    cfg = OMRConfig(collect_debug_images=True)
    prep = preprocess_image(pages[0].image, config=cfg)
    persp = detect_and_warp_sheet(prep, template=template, config=cfg)

    expected_landscape = input_rotation_deg in (90, 270)
    assert persp.is_landscape_warped is expected_landscape

    orient = correct_perspective_orientation(
        persp,
        template=template,
        config=cfg,
        debug_artifacts=prep.debug_artifacts,
    )

    expected_apply = (360 - input_rotation_deg) % 360
    assert orient.rotation_applied_deg == expected_apply
    assert orient.detected_orientation_deg == input_rotation_deg
    assert orient.method_used == "anchor_tl_badge_and_top_bar"
    assert orient.upright_bgr.shape[:2] == (
        template.canonical_height,
        template.canonical_width,
    )

    # Confirm the top bar & TL badge actually sit in the top-left / top after rotation
    gray_upright = cv2.cvtColor(orient.upright_bgr, cv2.COLOR_BGR2GRAY)
    tx, ty, tw, th = template.norm_to_px_rect(template.orientation_spec.top_bar_rect)
    top_mean = float(np.mean(gray_upright[ty : ty + th, tx : tx + tw]))
    bottom_y = template.canonical_height - ty - th
    bottom_mean = float(np.mean(gray_upright[bottom_y : bottom_y + th, tx : tx + tw]))
    assert top_mean < 110.0
    assert bottom_mean > 220.0

    assert prep.debug_artifacts is not None
    assert prep.debug_artifacts.warped_sheet is not None
    assert prep.debug_artifacts.orientation_corrected is not None


@pytest.mark.parametrize("input_rotation_deg", [0, 90, 180, 270])
def test_content_density_fallback_on_external_sheet_without_template(
    input_rotation_deg: int,
) -> None:
    """External sheet without template anchor is rotated upright via content density fallback."""
    card = np.full((1200, 900, 3), 255, dtype=np.uint8)
    # Dense header bar + title block at top
    cv2.rectangle(card, (60, 50), (840, 190), (25, 25, 25), -1)
    # Sparse bubble grid below
    for r in range(8):
        y = 320 + r * 95
        for c in range(4):
            cv2.circle(card, (210 + c * 150, y), 18, (0, 0, 0), 3)

    rotated = rotate_image_cw(card, input_rotation_deg)
    orient = correct_orientation(rotated, template=None)

    assert orient.method_used == "content_density_fallback"
    assert orient.rotation_applied_deg == (360 - input_rotation_deg) % 360
    assert orient.upright_bgr.shape[:2] == (1200, 900)


def test_blank_uniform_sheet_raises_orientation_error() -> None:
    """Featureless blank sheet has zero orientation contrast and raises OrientationError."""
    blank = np.full((1000, 700, 3), 255, dtype=np.uint8)
    template = build_preset_template(20, "4_options")

    with pytest.raises(OrientationError):
        correct_orientation(blank, template=template)
