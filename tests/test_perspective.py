"""Tests for Task 2.2: hybrid 4-corner detection and perspective transform."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import OMRConfig
from src.core.perspective import (
    detect_and_warp_sheet,
    four_point_transform,
    order_points,
)
from src.core.preprocessing import preprocess_image
from src.exceptions import CornerDetectionError
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import render_sheet_bgr


def _place_sheet_with_perspective_on_desk(
    sheet_bgr: np.ndarray,
    *,
    angle_deg: float = 25.0,
    tilt_factor: float = 0.08,
    noisy_desk: bool = True,
) -> np.ndarray:
    """Warp an OMR sheet onto a simulated textured desk canvas with rotation & tilt."""
    sh, sw = sheet_bgr.shape[:2]
    canvas_w, canvas_h = int(sw * 1.45), int(sh * 1.45)

    if noisy_desk:
        rng = np.random.default_rng(42)
        # Simulated wooden/textured desk with grain + distracting non-fiducial shapes
        desk = rng.integers(75, 135, size=(canvas_h, canvas_w, 3), dtype=np.uint8)
        desk[:, :, 0] = np.clip(desk[:, :, 0] * 0.75, 0, 255).astype(np.uint8)
        desk = cv2.GaussianBlur(desk, (7, 7), 0)
        # Add distracting pen / edge lines on the desk outside the sheet
        cv2.line(desk, (40, 120), (380, 620), (45, 45, 45), 14)
        cv2.circle(desk, (canvas_w - 180, 220), 65, (60, 60, 60), -1)
    else:
        desk = np.full((canvas_h, canvas_w, 3), 90, dtype=np.uint8)

    # Compute rotated & foreshortened destination corners inside the canvas
    cx, cy = canvas_w / 2.0, canvas_h / 2.0
    scale = 0.72
    hw, hh = (sw * scale) / 2.0, (sh * scale) / 2.0
    base_corners = np.array(
        [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32
    )
    theta = np.radians(angle_deg)
    rot = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float32,
    )
    rotated = base_corners @ rot.T
    # Apply perspective keystoning (top narrower than bottom)
    rotated[0] *= 1.0 - tilt_factor
    rotated[1] *= 1.0 - tilt_factor
    rotated[2] *= 1.0 + tilt_factor * 0.5
    rotated[3] *= 1.0 + tilt_factor * 0.5
    dst_quad = rotated + np.array([cx, cy], dtype=np.float32)

    src_quad = np.array(
        [[0.0, 0.0], [sw - 1.0, 0.0], [sw - 1.0, sh - 1.0], [0.0, sh - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)

    mask = np.full((sh, sw), 255, dtype=np.uint8)
    warped_sheet = cv2.warpPerspective(sheet_bgr, matrix, (canvas_w, canvas_h))
    warped_mask = cv2.warpPerspective(mask, matrix, (canvas_w, canvas_h))

    composite = desk.copy()
    composite[warped_mask > 127] = warped_sheet[warped_mask > 127]
    return composite


def test_order_points_handles_shuffled_and_45deg_diamond() -> None:
    """order_points always returns [TL, TR, BR, BL] without duplicate vertices."""
    pts = np.array([[500, 800], [100, 120], [120, 780], [490, 110]], dtype=np.float32)
    ordered = order_points(pts)
    assert ordered.shape == (4, 2)
    np.testing.assert_allclose(ordered[0], [100, 120])
    np.testing.assert_allclose(ordered[1], [490, 110])
    np.testing.assert_allclose(ordered[2], [500, 800])
    np.testing.assert_allclose(ordered[3], [120, 780])

    # Exact 45-degree diamond where (x+y) and (y-x) tie
    diamond = np.array([[100, 0], [200, 100], [100, 200], [0, 100]], dtype=np.float32)
    ordered_diamond = order_points(diamond)
    assert len({tuple(p) for p in ordered_diamond}) == 4


def test_four_point_transform_rectifies_tilted_rectangle() -> None:
    """four_point_transform maps skewed quad accurately to (dst_w, dst_h)."""
    canvas = np.full((600, 800, 3), 255, dtype=np.uint8)
    src_quad = np.array(
        [[180, 90], [640, 130], [700, 510], [120, 480]], dtype=np.float32
    )
    cv2.fillPoly(canvas, [src_quad.astype(np.int32)], (30, 120, 200))

    warped = four_point_transform(canvas, src_quad, dst_w=400, dst_h=500)
    assert warped.shape == (500, 400, 3)
    # Center and interior corners of warped rectangle must carry the filled color
    assert tuple(int(c) for c in warped[250, 200]) == (30, 120, 200)
    assert tuple(int(c) for c in warped[20, 20]) == (30, 120, 200)


def test_hybrid_fiducial_detection_on_25deg_tilted_noisy_desk() -> None:
    """Strategy 1 detects 4 concentric fiducials on 25-deg tilted sheet over noisy desk."""
    template = build_preset_template(20, "4_options")
    clean_sheet = render_sheet_bgr(template)
    photo = _place_sheet_with_perspective_on_desk(
        clean_sheet, angle_deg=25.0, tilt_factor=0.09, noisy_desk=True
    )

    cfg = OMRConfig(collect_debug_images=True)
    prep = preprocess_image(photo, config=cfg)
    result = detect_and_warp_sheet(prep, template=template, config=cfg)

    assert result.strategy_used == "hybrid_fiducial"
    assert result.warped_bgr.shape[:2] == (
        template.canonical_height,
        template.canonical_width,
    )
    assert result.is_landscape_warped is False

    # Verify fiducial centers land accurately at template canonical coordinates
    warped_gray = cv2.cvtColor(result.warped_bgr, cv2.COLOR_BGR2GRAY)
    for key, (cx, cy) in template.get_corner_points_px().items():
        # Center of concentric black-white-black fiducial must be dark (< 80)
        patch = warped_gray[int(cy) - 5 : int(cy) + 6, int(cx) - 5 : int(cx) + 6]
        assert float(np.mean(patch)) < 90.0, f"Corner {key} misaligned after warp"

    # Debug artifacts populated
    assert prep.debug_artifacts is not None
    assert prep.debug_artifacts.edges_or_thresh is not None
    assert prep.debug_artifacts.detected_contours_overlay is not None
    assert prep.debug_artifacts.warped_sheet is not None


def test_outer_frame_fallback_on_external_rectangular_sheet() -> None:
    """Strategy 2 fallback detects 4 corners of an external rectangular sheet without fiducials."""
    # Construct an external-style rectangular exam card (no concentric fiducials)
    card = np.full((1200, 900, 3), 255, dtype=np.uint8)
    cv2.rectangle(card, (20, 20), (880, 1180), (0, 0, 0), 8)
    # Draw simulated grid/header inside
    cv2.rectangle(card, (100, 90), (800, 170), (30, 30, 30), -1)
    for row in range(10):
        y = 260 + row * 80
        for col in range(4):
            cv2.circle(card, (220 + col * 150, y), 20, (0, 0, 0), 3)

    photo = _place_sheet_with_perspective_on_desk(
        card, angle_deg=-18.0, tilt_factor=0.07, noisy_desk=False
    )

    cfg = OMRConfig(collect_debug_images=True)
    prep = preprocess_image(photo, config=cfg)
    result = detect_and_warp_sheet(prep, template=None, config=cfg)

    assert result.strategy_used == "outer_frame"
    assert result.warped_bgr.shape[0] > result.warped_bgr.shape[1]
    assert result.corners_working_px.shape == (4, 2)


def test_occluded_corner_raises_corner_detection_error() -> None:
    """Missing/occluded corner raises CornerDetectionError instead of silently warping junk."""
    template = build_preset_template(20, "4_options")
    clean_sheet = render_sheet_bgr(template)

    # Heavily occlude bottom-right quadrant (destroying both BR fiducial & outer frame corner)
    occluded = clean_sheet.copy()
    h, w = occluded.shape[:2]
    cv2.rectangle(occluded, (w // 2, h // 2), (w, h), (255, 255, 255), -1)

    cfg = OMRConfig(skip_blur_check=True)
    prep = preprocess_image(occluded, config=cfg)
    with pytest.raises(CornerDetectionError):
        detect_and_warp_sheet(prep, template=template, config=cfg)
