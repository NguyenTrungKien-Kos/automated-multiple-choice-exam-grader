"""Automatic 0/90/180/270-degree sheet orientation detection and correction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_CONFIG, OMRConfig
from src.core.perspective import PerspectiveResult
from src.core.preprocessing import PipelineDebugArtifacts
from src.exceptions import OrientationError
from src.templates.schema import OMRTemplate

VALID_ROTATIONS_CW: Tuple[int, ...] = (0, 90, 180, 270)

_CV2_ROTATE_CODES: Dict[int, Optional[int]] = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


@dataclass
class OrientationResult:
    """Output of orientation detection and rotation to canonical upright 0 deg."""

    upright_bgr: np.ndarray
    rotation_applied_deg: int
    detected_orientation_deg: int
    method_used: str
    confidence: float
    scores: Dict[int, float] = field(default_factory=dict)


def rotate_image_cw(image: np.ndarray, angle_deg: int) -> np.ndarray:
    """Rotate an image clockwise by 0, 90, 180, or 270 degrees."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise OrientationError("Cannot rotate an empty image.")
    normalized = angle_deg % 360
    if normalized not in _CV2_ROTATE_CODES:
        raise ValueError(
            f"Unsupported rotation angle {angle_deg}. Expected one of {VALID_ROTATIONS_CW}."
        )
    code = _CV2_ROTATE_CODES[normalized]
    if code is None:
        return image.copy()
    return cv2.rotate(image, code)


def _norm_rect_darkness(
    darkness_map: np.ndarray,
    rect_norm: Tuple[float, float, float, float],
) -> float:
    """Return mean normalized darkness [0.0, 1.0] inside a normalized (x, y, w, h) ROI."""
    h, w = darkness_map.shape[:2]
    rx, ry, rw, rh = rect_norm
    x1 = max(0, min(w - 1, int(round(rx * w))))
    y1 = max(0, min(h - 1, int(round(ry * h))))
    x2 = max(x1 + 1, min(w, int(round((rx + rw) * w))))
    y2 = max(y1 + 1, min(h, int(round((ry + rh) * h))))
    roi = darkness_map[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(np.mean(roi))


def _mirror_rect(
    rect_norm: Tuple[float, float, float, float],
    *,
    flip_x: bool = False,
    flip_y: bool = False,
) -> Tuple[float, float, float, float]:
    """Mirror a normalized (x, y, w, h) box horizontally and/or vertically."""
    x, y, w, h = rect_norm
    nx = (1.0 - x - w) if flip_x else x
    ny = (1.0 - y - h) if flip_y else y
    return (nx, ny, w, h)


def _compute_darkness_map(image_bgr: np.ndarray) -> np.ndarray:
    """Compute a lighting-normalized darkness map in [0.0, 1.0] (1.0 = darkest ink)."""
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    # Normalize against bright paper percentile so dim shots keep strong contrast.
    paper_ref = float(np.percentile(gray, 92))
    if paper_ref < 30.0:
        paper_ref = 255.0
    normalized = np.clip(gray.astype(np.float32) / paper_ref, 0.0, 1.0)
    return 1.0 - normalized


def _score_anchor_orientation(
    darkness_map: np.ndarray,
    template: OMRTemplate,
) -> float:
    """Score how strongly a candidate image matches template's OrientationAnchorSpec."""
    spec = template.orientation_spec
    tl_rect = spec.tl_badge_rect
    top_rect = spec.top_bar_rect

    # Adapt badge expected rect based on expected_corner if customized.
    if spec.expected_corner == "TR":
        badge_rect = _mirror_rect(tl_rect, flip_x=True, flip_y=False)
    elif spec.expected_corner == "BR":
        badge_rect = _mirror_rect(tl_rect, flip_x=True, flip_y=True)
    elif spec.expected_corner == "BL":
        badge_rect = _mirror_rect(tl_rect, flip_x=False, flip_y=True)
    else:
        badge_rect = tl_rect

    badge_dark = _norm_rect_darkness(darkness_map, badge_rect)
    opposite_badge_dark = _norm_rect_darkness(
        darkness_map, _mirror_rect(badge_rect, flip_x=True, flip_y=True)
    )
    h_flip_badge_dark = _norm_rect_darkness(
        darkness_map, _mirror_rect(badge_rect, flip_x=True, flip_y=False)
    )
    v_flip_badge_dark = _norm_rect_darkness(
        darkness_map, _mirror_rect(badge_rect, flip_x=False, flip_y=True)
    )

    top_bar_dark = _norm_rect_darkness(darkness_map, top_rect)
    bottom_bar_dark = _norm_rect_darkness(
        darkness_map, _mirror_rect(top_rect, flip_x=False, flip_y=True)
    )

    # Strong positive contrast when badge is at expected corner and header bar is at top.
    badge_contrast = badge_dark - max(
        opposite_badge_dark, h_flip_badge_dark, v_flip_badge_dark
    )
    bar_contrast = top_bar_dark - bottom_bar_dark
    return float(1.2 * bar_contrast + 1.0 * badge_contrast)


def _score_content_density_fallback(darkness_map: np.ndarray) -> float:
    """Fallback orientation score for external sheets without a known anchor spec.

    Combines top-vs-bottom header ink density with horizontal text/bubble row alignment.
    """
    h, w = darkness_map.shape[:2]
    # Use a compact working copy for fast projection calculation.
    target_w = min(w, 600)
    scale = target_w / float(w)
    target_h = max(16, int(round(h * scale)))
    small = cv2.resize(darkness_map, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Exclude outer 5% border margin to ignore frame lines or dark edges.
    mx = max(1, int(round(target_w * 0.05)))
    my = max(1, int(round(target_h * 0.04)))
    inner = small[my : target_h - my, mx : target_w - mx]
    if inner.size == 0:
        return 0.0

    ih, _ = inner.shape
    top_band = inner[: max(1, int(ih * 0.22)), :]
    bottom_band = inner[max(0, ih - max(1, int(ih * 0.22))) :, :]

    top_density = float(np.mean(top_band))
    bottom_density = float(np.mean(bottom_band))
    header_bias = top_density - bottom_density

    # Upright sheets have strong row-to-row horizontal projection structure.
    row_profile = np.mean(inner, axis=1)
    col_profile = np.mean(inner, axis=0)
    row_std = float(np.std(row_profile))
    col_std = float(np.std(col_profile))
    horizontal_bias = row_std - col_std

    # Prefer portrait height >= width if aspect ratio is clearly non-square.
    aspect_bonus = 0.05 if h >= w else -0.05
    return float(2.0 * header_bias + 1.5 * horizontal_bias + aspect_bonus)


def _candidate_rotations_for_shape(
    warped_shape: Tuple[int, int],
    template: Optional[OMRTemplate],
) -> Sequence[int]:
    """Narrow candidate rotations when non-square template dimensions constrain aspect."""
    h, w = warped_shape[:2]
    if template is None:
        return VALID_ROTATIONS_CW

    canon_w, canon_h = template.canonical_size
    if canon_w == canon_h or w == h:
        return VALID_ROTATIONS_CW

    template_portrait = canon_h > canon_w
    warped_portrait = h > w
    if template_portrait == warped_portrait:
        return (0, 180)
    return (90, 270)


def correct_orientation(
    warped_bgr: np.ndarray,
    *,
    template: Optional[OMRTemplate] = None,
    config: Optional[OMRConfig] = None,
    debug_artifacts: Optional[PipelineDebugArtifacts] = None,
    min_confidence_margin: float = 0.015,
) -> OrientationResult:
    """Detect whether a warped sheet is rotated 0/90/180/270 deg and rotate upright.

    Works with both template OrientationAnchorSpec and external sheets via content density.
    Raises OrientationError on empty input or completely ambiguous/blank sheets.
    """
    if warped_bgr is None or not isinstance(warped_bgr, np.ndarray) or warped_bgr.size == 0:
        raise OrientationError("Cannot detect orientation of an empty image.")

    cfg = config or DEFAULT_CONFIG
    candidates = _candidate_rotations_for_shape(warped_bgr.shape, template)
    use_anchor = (
        template is not None
        and template.orientation_spec.anchor_type == "tl_badge_and_top_bar"
    )
    method_used = (
        "anchor_tl_badge_and_top_bar" if use_anchor else "content_density_fallback"
    )

    darkness_base = _compute_darkness_map(warped_bgr)
    scores: Dict[int, float] = {}
    for angle in candidates:
        cand_darkness = rotate_image_cw(darkness_base, angle)
        if use_anchor and template is not None:
            scores[angle] = _score_anchor_orientation(cand_darkness, template)
        else:
            scores[angle] = _score_content_density_fallback(cand_darkness)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_angle, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = float(best_score - second_score)

    # If anchor scores are inconclusive (e.g. external sheet paired with preset template),
    # try content-density fallback before giving up.
    if use_anchor and margin < min_confidence_margin:
        fallback_scores = {
            angle: _score_content_density_fallback(rotate_image_cw(darkness_base, angle))
            for angle in candidates
        }
        fb_ranked = sorted(fallback_scores.items(), key=lambda item: item[1], reverse=True)
        fb_best_angle, fb_best_score = fb_ranked[0]
        fb_second = fb_ranked[1][1] if len(fb_ranked) > 1 else 0.0
        fb_margin = float(fb_best_score - fb_second)
        if fb_margin > margin:
            scores = fallback_scores
            best_angle = fb_best_angle
            margin = fb_margin
            method_used = "content_density_fallback"

    if margin < min_confidence_margin:
        raise OrientationError(
            "Unable to determine sheet orientation confidently (image may be blank or uniform).",
            details=f"scores={scores}, margin={margin:.4f}",
        )

    upright_bgr = rotate_image_cw(warped_bgr, best_angle)
    if template is not None and (
        upright_bgr.shape[1],
        upright_bgr.shape[0],
    ) != template.canonical_size:
        upright_bgr = cv2.resize(
            upright_bgr,
            template.canonical_size,
            interpolation=cv2.INTER_LINEAR,
        )

    if debug_artifacts is not None:
        debug_artifacts.record(
            "orientation_corrected",
            upright_bgr,
            max_dim=cfg.debug_step_max_dim,
        )

    detected_orientation_deg = (360 - best_angle) % 360
    confidence = float(min(1.0, max(0.0, margin)))

    return OrientationResult(
        upright_bgr=upright_bgr,
        rotation_applied_deg=best_angle,
        detected_orientation_deg=detected_orientation_deg,
        method_used=method_used,
        confidence=confidence,
        scores=scores,
    )


def correct_perspective_orientation(
    perspective_result: PerspectiveResult,
    *,
    template: Optional[OMRTemplate] = None,
    config: Optional[OMRConfig] = None,
    debug_artifacts: Optional[PipelineDebugArtifacts] = None,
) -> OrientationResult:
    """Convenience wrapper applying orientation correction to a PerspectiveResult."""
    return correct_orientation(
        perspective_result.warped_bgr,
        template=template,
        config=config,
        debug_artifacts=debug_artifacts,
    )
