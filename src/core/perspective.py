"""Hybrid 4-corner detection (fiducial markers + outer frame fallback) and perspective warp."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_CONFIG, OMRConfig
from src.core.preprocessing import PreprocessResult
from src.exceptions import CornerDetectionError
from src.templates.schema import OMRTemplate


@dataclass
class _FiducialCandidate:
    """Internal representation of a concentric square fiducial candidate."""

    center: Tuple[float, float]
    area: float
    nesting_depth: int
    squareness: float
    contour: np.ndarray


@dataclass
class PerspectiveResult:
    """Output of 4-corner detection and perspective transformation."""

    warped_bgr: np.ndarray
    corners_working_px: np.ndarray
    corners_original_px: np.ndarray
    homography: np.ndarray
    strategy_used: str
    target_size: Tuple[int, int]
    is_landscape_warped: bool = False
    candidate_count: int = 0


def order_points(pts: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [TL, TR, BR, BL] in image (x, y) coordinates."""
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if arr.shape != (4, 2):
        raise ValueError(f"Expected 4 points of shape (4, 2), got {arr.shape}.")

    sums = arr[:, 0] + arr[:, 1]
    diffs = arr[:, 1] - arr[:, 0]

    tl_idx = int(np.argmin(sums))
    br_idx = int(np.argmax(sums))
    tr_idx = int(np.argmin(diffs))
    bl_idx = int(np.argmax(diffs))

    if len({tl_idx, tr_idx, br_idx, bl_idx}) == 4:
        return np.array(
            [arr[tl_idx], arr[tr_idx], arr[br_idx], arr[bl_idx]],
            dtype=np.float32,
        )

    # Fallback for exact 45-degree diamond ties: sort clockwise around centroid.
    centroid = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    cw_order = arr[np.argsort(angles)]  # Increasing angle in y-down image coords is clockwise
    # Rotate cyclic list so the point with smallest (x + y) comes first as TL.
    start_idx = int(np.argmin(cw_order[:, 0] + cw_order[:, 1]))
    rolled = np.roll(cw_order, -start_idx, axis=0)
    return rolled.astype(np.float32)


def _quad_edge_lengths(quad: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (top, right, bottom, left) edge lengths for ordered [TL, TR, BR, BL]."""
    tl, tr, br, bl = quad
    top = float(np.linalg.norm(tr - tl))
    right = float(np.linalg.norm(br - tr))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))
    return top, right, bottom, left


def compute_perspective_transform(
    image: np.ndarray,
    pts: Sequence[Sequence[float]] | np.ndarray,
    dst_w: Optional[int] = None,
    dst_h: Optional[int] = None,
    *,
    dst_pts: Optional[Sequence[Sequence[float]] | np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp an image using a 4-point perspective transform and return (warped, homography)."""
    ordered_src = order_points(pts)

    if dst_pts is not None:
        ordered_dst = order_points(dst_pts)
        if dst_w is None or dst_h is None:
            dst_w = max(1, int(round(float(np.max(ordered_dst[:, 0])) + 1)))
            dst_h = max(1, int(round(float(np.max(ordered_dst[:, 1])) + 1)))
    else:
        if dst_w is None or dst_h is None:
            top, right, bottom, left = _quad_edge_lengths(ordered_src)
            dst_w = max(1, int(round(max(top, bottom))))
            dst_h = max(1, int(round(max(left, right))))
        ordered_dst = np.array(
            [
                [0.0, 0.0],
                [float(dst_w - 1), 0.0],
                [float(dst_w - 1), float(dst_h - 1)],
                [0.0, float(dst_h - 1)],
            ],
            dtype=np.float32,
        )

    matrix = cv2.getPerspectiveTransform(ordered_src, ordered_dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (int(dst_w), int(dst_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return warped, matrix


def four_point_transform(
    image: np.ndarray,
    pts: Sequence[Sequence[float]] | np.ndarray,
    dst_w: Optional[int] = None,
    dst_h: Optional[int] = None,
    *,
    dst_pts: Optional[Sequence[Sequence[float]] | np.ndarray] = None,
) -> np.ndarray:
    """Apply a 4-point perspective transform to warp a region to (dst_w, dst_h)."""
    warped, _ = compute_perspective_transform(
        image, pts, dst_w=dst_w, dst_h=dst_h, dst_pts=dst_pts
    )
    return warped


def _contour_center(contour: np.ndarray) -> Optional[Tuple[float, float]]:
    """Return centroid (cx, cy) of a contour using moments or minAreaRect fallback."""
    moments = cv2.moments(contour)
    if moments["m00"] > 1e-6:
        return (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
    rect = cv2.minAreaRect(contour)
    return (float(rect[0][0]), float(rect[0][1]))


def _is_compact_square_contour(
    contour: np.ndarray,
    *,
    min_area: float,
    max_area: float,
    min_solidity: float = 0.78,
    min_extent: float = 0.68,
    max_aspect: float = 1.65,
    require_quad_shape: bool = True,
) -> Tuple[bool, float, float]:
    """Validate area, solidity, minAreaRect extent, aspect, and quad shape for a square marker."""
    area = float(cv2.contourArea(contour))
    if area < min_area or area > max_area:
        return False, area, 0.0

    peri = float(cv2.arcLength(contour, True))
    if peri <= 1e-6:
        return False, area, 0.0

    if require_quad_shape:
        approx = cv2.approxPolyDP(contour, 0.045 * peri, True)
        if not (4 <= len(approx) <= 5):
            return False, area, 0.0
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity > 0.90:
            return False, area, 0.0

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1e-6 or (area / hull_area) < min_solidity:
        return False, area, 0.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    if rw <= 1.0 or rh <= 1.0:
        return False, area, 0.0

    aspect = max(rw, rh) / min(rw, rh)
    if aspect > max_aspect:
        return False, area, 0.0

    extent = area / (rw * rh)
    if extent < min_extent:
        return False, area, 0.0

    squareness = min(rw, rh) / max(rw, rh)
    return True, area, squareness


def _validate_quad(
    quad: np.ndarray,
    image_shape: Tuple[int, int],
    *,
    min_area_ratio: float,
) -> Tuple[bool, str]:
    """Check convexity, area ratio, edge balance, and internal angles of a 4-gon."""
    h, w = image_shape[:2]
    image_area = float(h * w)
    ordered = order_points(quad)

    if not cv2.isContourConvex(ordered.astype(np.int32)):
        return False, "Detected quadrilateral is not convex or is self-intersecting."

    quad_area = float(cv2.contourArea(ordered))
    if quad_area < min_area_ratio * image_area:
        return (
            False,
            f"Detected sheet area ({quad_area:.0f} px^2) is below minimum ratio "
            f"{min_area_ratio:.2f} of image ({image_area:.0f} px^2).",
        )

    top, right, bottom, left = _quad_edge_lengths(ordered)
    min_dim = float(min(h, w))
    if min(top, right, bottom, left) < 0.12 * min_dim:
        return False, "Detected quadrilateral has a degenerate short edge."

    if max(top, bottom) / max(min(top, bottom), 1e-6) > 2.6:
        return False, "Detected quadrilateral top/bottom edges are too skewed."
    if max(left, right) / max(min(left, right), 1e-6) > 2.6:
        return False, "Detected quadrilateral left/right edges are too skewed."

    # Check all 4 interior angles lie in [25, 155] degrees.
    for i in range(4):
        p_prev = ordered[(i - 1) % 4]
        p_curr = ordered[i]
        p_next = ordered[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom <= 1e-6:
            return False, "Degenerate corner angle."
        cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_theta)))
        if angle_deg < 25.0 or angle_deg > 155.0:
            return False, f"Corner angle {angle_deg:.1f} deg outside valid range [25, 155]."

    return True, ""


def _select_best_quad_from_candidates(
    candidates: List[_FiducialCandidate],
    image_shape: Tuple[int, int],
    *,
    min_area_ratio: float,
) -> Optional[np.ndarray]:
    """Select the 4 candidates forming the highest-scoring valid quadrilateral."""
    if len(candidates) < 4:
        return None

    # Sort by nesting depth first, then area/squareness, and consider top 12 to keep combinations fast.
    ranked = sorted(
        candidates,
        key=lambda c: (c.nesting_depth, c.area * c.squareness),
        reverse=True,
    )[:12]

    best_score = -1.0
    best_quad: Optional[np.ndarray] = None

    for combo in combinations(ranked, 4):
        pts = np.array([c.center for c in combo], dtype=np.float32)
        ordered = order_points(pts)
        valid, _ = _validate_quad(
            ordered, image_shape, min_area_ratio=min_area_ratio
        )
        if not valid:
            continue

        quad_area = float(cv2.contourArea(ordered))
        depth_bonus = 1.0 + 0.35 * sum(min(c.nesting_depth, 2) for c in combo)
        # Prefer consistent marker sizes across the 4 corners.
        areas = [c.area for c in combo]
        size_consistency = min(areas) / max(max(areas), 1e-6)
        if size_consistency < 0.45:
            continue

        score = quad_area * depth_bonus * (0.5 + 0.5 * size_consistency)
        if score > best_score:
            best_score = score
            best_quad = ordered

    return best_quad


def detect_fiducial_corners(
    denoised_gray: np.ndarray,
    *,
    config: Optional[OMRConfig] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray, List[np.ndarray]]:
    """Strategy 1: detect 4 concentric square fiducial markers via RETR_TREE hierarchy.

    Returns (ordered_quad_or_None, binary_thresh, candidate_contours).
    """
    cfg = config or DEFAULT_CONFIG
    h, w = denoised_gray.shape[:2]
    img_area = float(h * w)

    binary = cv2.adaptiveThreshold(
        denoised_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        cfg.corner_adaptive_block_size,
        cfg.corner_adaptive_c,
    )

    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours or hierarchy is None:
        return None, binary, []

    hier = hierarchy[0]  # (N, 4): [Next, Prev, First_Child, Parent]
    min_outer_area = max(80.0, 0.00012 * img_area)
    max_outer_area = 0.04 * img_area

    candidates: List[_FiducialCandidate] = []
    for idx, cnt in enumerate(contours):
        first_child = int(hier[idx][2])
        if first_child == -1:
            continue

        ok, parent_area, squareness = _is_compact_square_contour(
            cnt,
            min_area=min_outer_area,
            max_area=max_outer_area,
        )
        if not ok:
            continue

        parent_center = _contour_center(cnt)
        if parent_center is None:
            continue
        (_, _), (pw, ph), _ = cv2.minAreaRect(cnt)
        max_center_dist = 0.25 * max(pw, ph)

        # Inspect direct children for a concentric square inner ring/hole.
        child_idx = first_child
        best_depth = 0
        while child_idx != -1:
            child_cnt = contours[child_idx]
            child_area = float(cv2.contourArea(child_cnt))
            area_ratio = child_area / max(parent_area, 1e-6)
            if 0.12 <= area_ratio <= 0.78:
                child_ok, _, _ = _is_compact_square_contour(
                    child_cnt,
                    min_area=12.0,
                    max_area=parent_area,
                    min_solidity=0.68,
                    min_extent=0.58,
                    max_aspect=1.80,
                    require_quad_shape=True,
                )
                child_center = _contour_center(child_cnt)
                if child_ok and child_center is not None:
                    dist = float(
                        np.hypot(
                            parent_center[0] - child_center[0],
                            parent_center[1] - child_center[1],
                        )
                    )
                    if dist <= max_center_dist:
                        depth = 1
                        grandchild_idx = int(hier[child_idx][2])
                        while grandchild_idx != -1:
                            gc_cnt = contours[grandchild_idx]
                            gc_area = float(cv2.contourArea(gc_cnt))
                            gc_ratio = gc_area / max(child_area, 1e-6)
                            gc_center = _contour_center(gc_cnt)
                            if (
                                0.08 <= gc_ratio <= 0.80
                                and gc_center is not None
                                and np.hypot(
                                    parent_center[0] - gc_center[0],
                                    parent_center[1] - gc_center[1],
                                )
                                <= max_center_dist
                            ):
                                depth = 2
                                break
                            grandchild_idx = int(hier[grandchild_idx][0])
                        best_depth = max(best_depth, depth)
            child_idx = int(hier[child_idx][0])

        if best_depth >= 1:
            candidates.append(
                _FiducialCandidate(
                    center=parent_center,
                    area=parent_area,
                    nesting_depth=best_depth,
                    squareness=squareness,
                    contour=cnt,
                )
            )

    # Fiducial markers sit inset inside the paper margins (~79% of total sheet area).
    fiducial_min_area_ratio = cfg.min_sheet_area_ratio * 0.70

    # Prefer 2-level concentric markers when >= 4 exist; allow 1-level fallback only when
    # either >= 3 two-level markers exist (at most 1 degraded inner dot) or 0 two-level exist.
    two_level = [c for c in candidates if c.nesting_depth >= 2]
    best_quad = None
    if len(two_level) >= 4:
        best_quad = _select_best_quad_from_candidates(
            two_level,
            denoised_gray.shape,
            min_area_ratio=fiducial_min_area_ratio,
        )
    if best_quad is None:
        if len(two_level) >= 3:
            ref_area = float(np.median([c.area for c in two_level]))
            pool = list(two_level)
            for c in candidates:
                if c.nesting_depth >= 2:
                    continue
                if not (0.55 * ref_area <= c.area <= 1.80 * ref_area):
                    continue
                if any(
                    np.hypot(c.center[0] - tc.center[0], c.center[1] - tc.center[1]) < 15.0
                    for tc in two_level
                ):
                    continue
                pool.append(c)
            if len(pool) >= 4:
                best_quad = _select_best_quad_from_candidates(
                    pool,
                    denoised_gray.shape,
                    min_area_ratio=fiducial_min_area_ratio,
                )
        elif len(two_level) == 0 and len(candidates) >= 4:
            best_quad = _select_best_quad_from_candidates(
                candidates,
                denoised_gray.shape,
                min_area_ratio=fiducial_min_area_ratio,
            )

    candidate_contours = [c.contour for c in candidates]
    return best_quad, binary, candidate_contours


def detect_outer_frame_corners(
    denoised_gray: np.ndarray,
    *,
    config: Optional[OMRConfig] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray, List[np.ndarray]]:
    """Strategy 2 fallback: detect largest 4-vertex outer frame using Canny + closing.

    Returns (ordered_quad_or_None, edges_image, candidate_contours).
    """
    cfg = config or DEFAULT_CONFIG
    h, w = denoised_gray.shape[:2]
    img_area = float(h * w)

    edges = cv2.Canny(
        denoised_gray,
        cfg.canny_threshold_low,
        cfg.canny_threshold_high,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, closed, []

    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for cnt in sorted_contours:
        area = float(cv2.contourArea(cnt))
        if area < cfg.min_sheet_area_ratio * img_area:
            break

        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue

        for eps_factor in (0.02, 0.015, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) == 4:
                ordered = order_points(approx.reshape(4, 2))
                valid, _ = _validate_quad(
                    ordered,
                    denoised_gray.shape,
                    min_area_ratio=cfg.min_sheet_area_ratio,
                )
                if valid:
                    return ordered, closed, [approx]

    return None, closed, sorted_contours[:3]


def _resolve_target_geometry(
    ordered_src: np.ndarray,
    strategy_used: str,
    template: Optional[OMRTemplate],
) -> Tuple[Tuple[int, int], np.ndarray, bool]:
    """Determine (target_w, target_h), destination 4 points, and landscape-warp flag."""
    top, right, bottom, left = _quad_edge_lengths(ordered_src)
    avg_w = 0.5 * (top + bottom)
    avg_h = 0.5 * (left + right)

    if template is None:
        dst_w = max(1, int(round(avg_w)))
        dst_h = max(1, int(round(avg_h)))
        dst_pts = np.array(
            [[0.0, 0.0], [dst_w - 1, 0.0], [dst_w - 1, dst_h - 1], [0.0, dst_h - 1]],
            dtype=np.float32,
        )
        return (dst_w, dst_h), dst_pts, False

    canon_w, canon_h = template.canonical_size
    template_is_portrait = canon_h >= canon_w
    quad_is_landscape = avg_w > avg_h
    is_landscape_warped = template_is_portrait and quad_is_landscape

    if strategy_used == "hybrid_fiducial":
        corners = template.get_corner_points_px()
        portrait_pts = np.array(
            [corners["TL"], corners["TR"], corners["BR"], corners["BL"]],
            dtype=np.float32,
        )
    elif template.corner_spec.strategy == "outer_frame":
        fx, fy, fw, fh = template.corner_spec.outer_frame_rect
        x1, y1 = fx * canon_w, fy * canon_h
        x2, y2 = (fx + fw) * canon_w, (fy + fh) * canon_h
        portrait_pts = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float32,
        )
    else:
        portrait_pts = np.array(
            [
                [0.0, 0.0],
                [float(canon_w - 1), 0.0],
                [float(canon_w - 1), float(canon_h - 1)],
                [0.0, float(canon_h - 1)],
            ],
            dtype=np.float32,
        )

    if not is_landscape_warped:
        return (canon_w, canon_h), portrait_pts, False

    # Rotate canonical points 90 deg CW into landscape (canon_h, canon_w) to avoid distortion.
    landscape_pts = np.array(
        [[float(canon_h - 1) - pt[1], pt[0]] for pt in portrait_pts],
        dtype=np.float32,
    )
    return (canon_h, canon_w), order_points(landscape_pts), True


def _draw_contour_debug_overlay(
    working_bgr: np.ndarray,
    chosen_quad: Optional[np.ndarray],
    candidate_contours: Sequence[np.ndarray],
    strategy_label: str,
) -> np.ndarray:
    """Render candidate contours and the selected 4-corner quadrilateral for debug view."""
    overlay = working_bgr.copy()
    if candidate_contours:
        cv2.drawContours(overlay, list(candidate_contours), -1, (255, 165, 0), 2)

    if chosen_quad is not None:
        pts_int = chosen_quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts_int], True, (0, 200, 0), 3)
        for label, (px, py) in zip(("TL", "TR", "BR", "BL"), chosen_quad):
            cx, cy = int(round(px)), int(round(py))
            cv2.circle(overlay, (cx, cy), 10, (0, 0, 255), -1)
            cv2.putText(
                overlay,
                label,
                (cx + 12, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    cv2.putText(
        overlay,
        f"Strategy: {strategy_label}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 140, 0) if chosen_quad is not None else (0, 0, 220),
        2,
        cv2.LINE_AA,
    )
    return overlay


def detect_and_warp_sheet(
    preprocess_result: PreprocessResult,
    *,
    template: Optional[OMRTemplate] = None,
    config: Optional[OMRConfig] = None,
    strategy: Optional[str] = None,
) -> PerspectiveResult:
    """Locate 4 sheet corners (hybrid fiducial + outer-frame fallback) and warp flat.

    Raises CornerDetectionError when no valid 4-corner quadrilateral can be detected.
    """
    cfg = config or DEFAULT_CONFIG
    resolved_strategy = strategy or (
        template.corner_spec.strategy if template is not None else "auto"
    )
    if resolved_strategy not in ("hybrid_fiducial", "outer_frame", "auto"):
        raise ValueError(f"Unsupported corner detection strategy: {resolved_strategy!r}.")

    denoised_gray = preprocess_result.denoised_gray
    working_bgr = preprocess_result.working_bgr

    chosen_quad: Optional[np.ndarray] = None
    debug_edges_or_thresh: Optional[np.ndarray] = None
    debug_candidates: List[np.ndarray] = []
    strategy_used = resolved_strategy

    if resolved_strategy in ("hybrid_fiducial", "auto"):
        quad_fid, thresh_img, fid_contours = detect_fiducial_corners(
            denoised_gray, config=cfg
        )
        debug_edges_or_thresh = thresh_img
        debug_candidates = fid_contours
        if quad_fid is not None:
            chosen_quad = quad_fid
            strategy_used = "hybrid_fiducial"

    if chosen_quad is None and resolved_strategy in ("hybrid_fiducial", "outer_frame", "auto"):
        quad_frame, edge_img, frame_contours = detect_outer_frame_corners(
            denoised_gray, config=cfg
        )
        if quad_frame is not None or resolved_strategy == "outer_frame":
            debug_edges_or_thresh = edge_img
            debug_candidates = frame_contours
        if quad_frame is not None:
            chosen_quad = quad_frame
            strategy_used = "outer_frame"

    artifacts = preprocess_result.debug_artifacts
    if chosen_quad is None:
        if artifacts is not None:
            artifacts.record(
                "edges_or_thresh", debug_edges_or_thresh, max_dim=cfg.debug_step_max_dim
            )
            artifacts.record(
                "detected_contours_overlay",
                _draw_contour_debug_overlay(
                    working_bgr, None, debug_candidates, f"{resolved_strategy} (FAILED)"
                ),
                max_dim=cfg.debug_step_max_dim,
            )
        raise CornerDetectionError(
            "Unable to detect 4 valid sheet corners (fiducial markers or outer frame).",
            details=f"strategy={resolved_strategy}, candidates={len(debug_candidates)}",
        )

    effective_min_area_ratio = (
        cfg.min_sheet_area_ratio * 0.70
        if strategy_used == "hybrid_fiducial"
        else cfg.min_sheet_area_ratio
    )
    valid, reason = _validate_quad(
        chosen_quad, working_bgr.shape, min_area_ratio=effective_min_area_ratio
    )
    if not valid:
        raise CornerDetectionError(
            "Detected 4 corners failed geometric validation.",
            details=reason,
        )

    target_size, dst_pts, is_landscape_warped = _resolve_target_geometry(
        chosen_quad, strategy_used, template
    )
    warped_bgr, homography = compute_perspective_transform(
        working_bgr,
        chosen_quad,
        dst_w=target_size[0],
        dst_h=target_size[1],
        dst_pts=dst_pts,
    )

    scale = preprocess_result.scale_factor if preprocess_result.scale_factor > 0 else 1.0
    corners_original_px = (chosen_quad / float(scale)).astype(np.float32)

    if artifacts is not None:
        artifacts.record(
            "edges_or_thresh", debug_edges_or_thresh, max_dim=cfg.debug_step_max_dim
        )
        artifacts.record(
            "detected_contours_overlay",
            _draw_contour_debug_overlay(
                working_bgr, chosen_quad, debug_candidates, strategy_used
            ),
            max_dim=cfg.debug_step_max_dim,
        )
        artifacts.record("warped_sheet", warped_bgr, max_dim=cfg.debug_step_max_dim)

    return PerspectiveResult(
        warped_bgr=warped_bgr,
        corners_working_px=chosen_quad,
        corners_original_px=corners_original_px,
        homography=homography,
        strategy_used=strategy_used,
        target_size=target_size,
        is_landscape_warped=is_landscape_warped,
        candidate_count=len(debug_candidates),
    )
