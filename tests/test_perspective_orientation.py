"""Integration tests for Task 4.3: 4-corner detection, perspective warp, and 0/90/180/270 orientation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import OMRConfig
from src.core.orientation import correct_perspective_orientation, rotate_image_cw
from src.core.perspective import (
    compute_perspective_transform,
    detect_and_warp_sheet,
    order_points,
)
from src.core.preprocessing import preprocess_image
from src.exceptions import BlurryImageError, CornerDetectionError
from src.io.image_loader import load_pages
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import render_sheet_bgr

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.parametrize(
    ("filename", "expected_rotation_deg"),
    [
        ("phone_rot90_tilted_shadow.jpg", 270),
        ("phone_rot180_tilted_dim.jpg", 180),
        ("phone_rot270_tilted_noise.jpg", 90),
    ],
)
def test_sample_phone_captures_recover_perspective_and_orientation(
    filename: str,
    expected_rotation_deg: int,
) -> None:
    """Simulated phone captures (90/180/270 deg, tilted, shadowed, noisy) rectify upright."""
    template = build_preset_template(20, "4_options")
    page = load_pages(SAMPLES_DIR / "phone_sim" / filename)[0]
    cfg = OMRConfig()

    prep = preprocess_image(page.image, config=cfg)
    persp = detect_and_warp_sheet(prep, template=template, config=cfg)
    orient = correct_perspective_orientation(persp, template=template, config=cfg)

    assert persp.strategy_used == "hybrid_fiducial"
    assert orient.rotation_applied_deg == expected_rotation_deg
    assert orient.upright_bgr.shape[:2] == (
        template.canonical_height,
        template.canonical_width,
    )


@pytest.mark.parametrize("angle_cw", [0, 90, 180, 270])
def test_synthetic_tilted_sheet_all_four_orientations(angle_cw: int) -> None:
    """0/90/180/270 deg rotated + perspective-tilted sheets warp to upright canonical size."""
    template = build_preset_template(30, "3_options")
    sheet = render_sheet_bgr(template)
    rotated = rotate_image_cw(sheet, angle_cw)
    h, w = rotated.shape[:2]
    cw, ch = int(w * 1.2), int(h * 1.2)
    canvas = np.full((ch, cw, 3), 70, dtype=np.uint8)

    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array(
        [[w * 0.12, h * 0.10], [w * 1.08, h * 0.08], [w * 1.10, h * 1.09], [w * 0.09, h * 1.07]],
        dtype=np.float32,
    )
    warped, _ = compute_perspective_transform(rotated, src, cw, ch, dst_pts=dst)
    mask = cv2.warpPerspective(
        np.full((h, w), 255, dtype=np.uint8),
        cv2.getPerspectiveTransform(src, dst),
        (cw, ch),
    )
    canvas[mask > 127] = warped[mask > 127]

    prep = preprocess_image(canvas)
    persp = detect_and_warp_sheet(prep, template=template)
    orient = correct_perspective_orientation(persp, template=template)

    expected_fix = (360 - angle_cw) % 360
    assert orient.rotation_applied_deg == expected_fix
    assert orient.upright_bgr.shape[:2] == (
        template.canonical_height,
        template.canonical_width,
    )


def test_order_points_and_sample_error_images_raise_expected_exceptions() -> None:
    """order_points orders [TL, TR, BR, BL], while missing corner & blurry samples raise errors."""
    shuffled = np.array([[300, 400], [50, 40], [45, 390], [310, 35]], dtype=np.float32)
    ordered = order_points(shuffled)
    assert np.allclose(ordered[0], [50, 40])
    assert np.allclose(ordered[1], [310, 35])
    assert np.allclose(ordered[2], [300, 400])
    assert np.allclose(ordered[3], [45, 390])

    template = build_preset_template(20, "4_options")

    missing_corner_page = load_pages(SAMPLES_DIR / "error_cases" / "error_missing_corner.jpg")[0]
    prep_mc = preprocess_image(missing_corner_page.image)
    with pytest.raises(CornerDetectionError):
        detect_and_warp_sheet(prep_mc, template=template)

    blurry_page = load_pages(SAMPLES_DIR / "error_cases" / "error_too_blurry.jpg")[0]
    with pytest.raises(BlurryImageError):
        preprocess_image(blurry_page.image)
