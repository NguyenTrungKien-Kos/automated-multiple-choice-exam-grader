"""OMR bubble binarization, local micro-alignment, and inner-circle fill measurement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_CONFIG, OMRConfig
from src.core.preprocessing import PipelineDebugArtifacts, to_grayscale
from src.exceptions import ImageLoadError
from src.templates.schema import DigitGridBlock, OMRTemplate, QuestionBlock


@dataclass
class SheetMeasurements:
    """Measured fill ratios [0.0, 1.0] and aligned coordinates for an upright OMR sheet."""

    student_id_matrix: List[List[float]]
    exam_code_matrix: List[List[float]]
    questions_matrix: Dict[int, List[float]]
    question_options: Dict[int, List[str]]
    aligned_student_id_centers: List[List[Tuple[int, int]]]
    aligned_exam_code_centers: List[List[Tuple[int, int]]]
    aligned_question_centers: Dict[int, List[Tuple[str, Tuple[int, int], int]]]
    block_shifts: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    binary_image: Optional[np.ndarray] = None
    normalized_gray: Optional[np.ndarray] = None

    def get_question_ratios_dict(self, question_number: int) -> Dict[str, float]:
        """Return {option_label: fill_ratio} for a given 1-based question number."""
        ratios = self.questions_matrix[question_number]
        options = self.question_options[question_number]
        return dict(zip(options, ratios))


def _ensure_odd(value: int, minimum: int = 3) -> int:
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


def _max_bubble_radius_px(template: OMRTemplate) -> int:
    radii = [
        template.norm_to_px_radius(template.student_id_block.bubble_radius),
        template.norm_to_px_radius(template.exam_code_block.bubble_radius),
    ]
    radii.extend(
        template.norm_to_px_radius(block.bubble_radius)
        for block in template.question_blocks
    )
    return max(radii)


def normalize_sheet_lighting(
    gray: np.ndarray,
    *,
    max_bubble_radius_px: int = 30,
    min_morph_kernel: int = DEFAULT_CONFIG.shadow_morph_kernel_size,
) -> np.ndarray:
    """Estimate smooth local paper illumination and divide out residual shadows.

    Uses a downsampled morphological closing kernel larger than filled bubble diameters
    so solid filled marks are never absorbed into the estimated background.
    """
    if gray is None or gray.ndim != 2 or gray.size == 0:
        raise ImageLoadError("normalize_sheet_lighting expects a non-empty 2D grayscale image.")

    h, w = gray.shape[:2]
    ds = max(1, min(w, h) // 600)
    if ds > 1:
        small_w = max(16, w // ds)
        small_h = max(16, h // ds)
        small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    # Ensure background kernel spans > 3x bubble diameter so solid marks are preserved.
    full_k = max(min_morph_kernel, int(round(max_bubble_radius_px * 6.0)))
    small_k = _ensure_odd(max(11, round(full_k / float(ds))), minimum=11)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small_k, small_k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

    blur_k = _ensure_odd(max(5, small_k // 2), minimum=5)
    bg_small = cv2.GaussianBlur(bg_small, (blur_k, blur_k), 0)

    if ds > 1:
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = bg_small

    norm = cv2.divide(gray, np.maximum(bg, 1).astype(np.uint8), scale=255)

    # Restore dynamic range on hazy / low-contrast camera captures without lifting paper noise.
    p_low = float(np.percentile(norm, 0.3))
    p_high = float(np.percentile(norm, 95.0))
    if p_low <= 95.0 and (p_high - p_low) >= 80.0 and (p_low > 12.0 or p_high < 245.0):
        stretched = (norm.astype(np.float32) - p_low) * (255.0 / (p_high - p_low))
        return np.clip(stretched, 0.0, 255.0).astype(np.uint8)
    return norm


def binarize_bubbles(
    normalized_gray: np.ndarray,
    *,
    max_bubble_radius_px: int = 30,
    config: Optional[OMRConfig] = None,
) -> np.ndarray:
    """Binarize normalized upright sheet so pen/pencil marks are white (255) on black (0).

    Combines block-scaled adaptive mean thresholding with a contrast floor to suppress
    faint paper smudges and thin light-gray option letters printed inside empty bubbles.
    """
    if normalized_gray is None or normalized_gray.ndim != 2 or normalized_gray.size == 0:
        raise ImageLoadError("binarize_bubbles expects a non-empty 2D grayscale image.")

    cfg = config or DEFAULT_CONFIG

    # Scale block size relative to bubble diameter so solid filled bubbles stay white inside.
    scale_factor = max(1.0, (max_bubble_radius_px * 4.5) / 25.0)
    eff_block_size = _ensure_odd(
        int(round(cfg.bubble_adaptive_block_size * scale_factor)),
        minimum=3,
    )

    adaptive = cv2.adaptiveThreshold(
        normalized_gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        eff_block_size,
        float(cfg.bubble_adaptive_c),
    )

    # Contrast gate rejects very faint erased haze while respecting bubble_adaptive_c tuning.
    darkness_cutoff = int(np.clip(192 - (cfg.bubble_adaptive_c - 8) * 3, 120, 235))
    contrast_mask = np.where(normalized_gray < darkness_cutoff, np.uint8(255), np.uint8(0))
    binary = cv2.bitwise_and(adaptive, contrast_mask)

    morph_k = int(cfg.bubble_morph_ksize)
    if morph_k >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return binary


def _compute_gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude used for ring-based micro-alignment."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _find_block_micro_shift(
    grad_mag: np.ndarray,
    centers_px: Sequence[Tuple[int, int]],
    bubble_radius_px: int,
    max_shift_px: int,
) -> Tuple[int, int]:
    """Find small (dx, dy) offset in [-max_shift_px, max_shift_px] aligning bubble rings."""
    if max_shift_px <= 0 or not centers_px:
        return (0, 0)

    h, w = grad_mag.shape[:2]
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    rx_pts = np.round(bubble_radius_px * np.cos(angles)).astype(np.int32)
    ry_pts = np.round(bubble_radius_px * np.sin(angles)).astype(np.int32)

    centers_arr = np.asarray(centers_px, dtype=np.int32).reshape(-1, 2)
    base_x = centers_arr[:, 0:1] + rx_pts[None, :]
    base_y = centers_arr[:, 1:2] + ry_pts[None, :]

    zero_score = float(
        np.mean(grad_mag[np.clip(base_y, 0, h - 1), np.clip(base_x, 0, w - 1)])
    )
    if zero_score <= 1e-3:
        return (0, 0)

    best_score = zero_score
    best_shift = (0, 0)
    for dy in range(-max_shift_px, max_shift_px + 1):
        ys = np.clip(base_y + dy, 0, h - 1)
        for dx in range(-max_shift_px, max_shift_px + 1):
            if dx == 0 and dy == 0:
                continue
            xs = np.clip(base_x + dx, 0, w - 1)
            score = float(np.mean(grad_mag[ys, xs]))
            if score > best_score:
                best_score = score
                best_shift = (dx, dy)

    # Keep exact template center unless shifted alignment improves ring match clearly.
    if best_shift != (0, 0) and best_score < zero_score * 1.03:
        return (0, 0)
    return best_shift


def _build_inner_mask(inner_radius_px: int) -> Tuple[np.ndarray, int]:
    """Create a filled circular mask of radius inner_radius_px and return (mask, area)."""
    r = max(1, int(inner_radius_px))
    size = 2 * r + 1
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (r, r), r, 255, -1)
    return mask, int(cv2.countNonZero(mask))


def measure_circle_fill_ratio(
    binary_image: np.ndarray,
    center_px: Tuple[int, int],
    bubble_radius_px: int,
    *,
    inner_mask_ratio: float = DEFAULT_CONFIG.inner_mask_ratio,
    _mask_cache: Optional[Dict[int, Tuple[np.ndarray, int]]] = None,
) -> float:
    """Measure white-pixel fill ratio [0.0, 1.0] inside the inner core of a bubble."""
    r_inner = max(2, int(round(bubble_radius_px * inner_mask_ratio)))
    if _mask_cache is not None and r_inner in _mask_cache:
        mask, mask_area = _mask_cache[r_inner]
    else:
        mask, mask_area = _build_inner_mask(r_inner)
        if _mask_cache is not None:
            _mask_cache[r_inner] = (mask, mask_area)

    if mask_area <= 0:
        return 0.0

    h, w = binary_image.shape[:2]
    cx, cy = int(center_px[0]), int(center_px[1])
    x1, y1 = cx - r_inner, cy - r_inner
    x2, y2 = cx + r_inner + 1, cy + r_inner + 1

    if x1 >= 0 and y1 >= 0 and x2 <= w and y2 <= h:
        roi = binary_image[y1:y2, x1:x2]
        filled = cv2.countNonZero(cv2.bitwise_and(roi, mask))
        return float(min(1.0, max(0.0, filled / float(mask_area))))

    # Safe boundary clipping when a bubble lies very close to image edges.
    ix1, iy1 = max(0, x1), max(0, y1)
    ix2, iy2 = min(w, x2), min(h, y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    mx1, my1 = ix1 - x1, iy1 - y1
    mx2, my2 = mx1 + (ix2 - ix1), my1 + (iy2 - iy1)
    roi = binary_image[iy1:iy2, ix1:ix2]
    sub_mask = mask[my1:my2, mx1:mx2]
    sub_area = int(cv2.countNonZero(sub_mask))
    if sub_area <= 0:
        return 0.0
    filled = cv2.countNonZero(cv2.bitwise_and(roi, sub_mask))
    return float(min(1.0, max(0.0, filled / float(sub_area))))


def _measure_digit_block(
    binary_image: np.ndarray,
    grad_mag: np.ndarray,
    template: OMRTemplate,
    block: DigitGridBlock,
    config: OMRConfig,
    mask_cache: Dict[int, Tuple[np.ndarray, int]],
) -> Tuple[List[List[float]], List[List[Tuple[int, int]]], Tuple[int, int]]:
    raw_centers = template.get_digit_grid_centers_px(block)
    r_px = template.norm_to_px_radius(block.bubble_radius)
    flat_centers = [pt for col in raw_centers for pt in col]
    dx, dy = _find_block_micro_shift(
        grad_mag, flat_centers, r_px, config.micro_align_max_shift_px
    )

    aligned_centers: List[List[Tuple[int, int]]] = []
    matrix: List[List[float]] = []
    for col in raw_centers:
        aligned_col: List[Tuple[int, int]] = []
        ratio_col: List[float] = []
        for cx, cy in col:
            pt = (cx + dx, cy + dy)
            aligned_col.append(pt)
            ratio_col.append(
                measure_circle_fill_ratio(
                    binary_image,
                    pt,
                    r_px,
                    inner_mask_ratio=config.inner_mask_ratio,
                    _mask_cache=mask_cache,
                )
            )
        aligned_centers.append(aligned_col)
        matrix.append(ratio_col)

    return matrix, aligned_centers, (dx, dy)


def _measure_question_block(
    binary_image: np.ndarray,
    grad_mag: np.ndarray,
    template: OMRTemplate,
    block: QuestionBlock,
    config: OMRConfig,
    mask_cache: Dict[int, Tuple[np.ndarray, int]],
) -> Tuple[
    Dict[int, List[float]],
    Dict[int, List[str]],
    Dict[int, List[Tuple[str, Tuple[int, int], int]]],
    Tuple[int, int],
]:
    r_px = template.norm_to_px_radius(block.bubble_radius)
    raw_points: List[Tuple[int, List[Tuple[str, Tuple[int, int]]]]] = []
    flat_centers: List[Tuple[int, int]] = []

    for q_off in range(block.num_questions):
        q_num = block.start_q + q_off
        opts: List[Tuple[str, Tuple[int, int]]] = []
        for opt_i, opt_label in enumerate(block.options):
            pt = template.norm_to_px_point(*block.get_bubble_center_norm(q_off, opt_i))
            opts.append((opt_label, pt))
            flat_centers.append(pt)
        raw_points.append((q_num, opts))

    dx, dy = _find_block_micro_shift(
        grad_mag, flat_centers, r_px, config.micro_align_max_shift_px
    )

    q_ratios: Dict[int, List[float]] = {}
    q_options: Dict[int, List[str]] = {}
    q_aligned: Dict[int, List[Tuple[str, Tuple[int, int], int]]] = {}

    for q_num, opts in raw_points:
        ratios: List[float] = []
        opt_labels: List[str] = []
        aligned_opts: List[Tuple[str, Tuple[int, int], int]] = []
        for opt_label, (cx, cy) in opts:
            pt = (cx + dx, cy + dy)
            ratio = measure_circle_fill_ratio(
                binary_image,
                pt,
                r_px,
                inner_mask_ratio=config.inner_mask_ratio,
                _mask_cache=mask_cache,
            )
            ratios.append(ratio)
            opt_labels.append(opt_label)
            aligned_opts.append((opt_label, pt, r_px))
        q_ratios[q_num] = ratios
        q_options[q_num] = opt_labels
        q_aligned[q_num] = aligned_opts

    return q_ratios, q_options, q_aligned, (dx, dy)


def _draw_bubble_grid_overlay(
    upright_bgr: np.ndarray,
    template: OMRTemplate,
    measurements: SheetMeasurements,
    config: OMRConfig,
) -> np.ndarray:
    """Render debug overlay showing inner sampling masks and measured fill percentages."""
    overlay = upright_bgr.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    def _draw_bubble(
        cx: int,
        cy: int,
        r_px: int,
        ratio: float,
        threshold: float,
    ) -> None:
        r_inner = max(2, int(round(r_px * config.inner_mask_ratio)))
        is_marked = ratio >= threshold
        color = (0, 200, 0) if is_marked else (255, 165, 0)
        cv2.circle(overlay, (cx, cy), r_px, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), r_inner, color, 2, cv2.LINE_AA)

        pct_text = f"{int(round(ratio * 100))}"
        cv2.putText(
            overlay,
            pct_text,
            (cx - 11, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            pct_text,
            (cx - 11, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (0, 110, 0) if is_marked else (150, 70, 0),
            1,
            cv2.LINE_AA,
        )

    sbd_r = template.norm_to_px_radius(template.student_id_block.bubble_radius)
    for col_i, col in enumerate(measurements.aligned_student_id_centers):
        for row_i, (cx, cy) in enumerate(col):
            _draw_bubble(
                cx,
                cy,
                sbd_r,
                measurements.student_id_matrix[col_i][row_i],
                config.digit_fill_min_threshold,
            )

    code_r = template.norm_to_px_radius(template.exam_code_block.bubble_radius)
    for col_i, col in enumerate(measurements.aligned_exam_code_centers):
        for row_i, (cx, cy) in enumerate(col):
            _draw_bubble(
                cx,
                cy,
                code_r,
                measurements.exam_code_matrix[col_i][row_i],
                config.digit_fill_min_threshold,
            )

    for q_num, opts in measurements.aligned_question_centers.items():
        ratios = measurements.questions_matrix[q_num]
        for (_, (cx, cy), r_px), ratio in zip(opts, ratios):
            _draw_bubble(cx, cy, r_px, ratio, config.fill_min_threshold)

    return overlay


def read_sheet_bubbles(
    upright_bgr: np.ndarray,
    template: OMRTemplate,
    *,
    config: Optional[OMRConfig] = None,
    debug_artifacts: Optional[PipelineDebugArtifacts] = None,
) -> SheetMeasurements:
    """Measure fill ratios for Student ID, Exam Code, and all question bubbles.

    Performs local shadow normalization, adaptive + contrast-gated binarization,
    morphological cleanup, block-level micro-alignment, and inner circular masking.
    """
    if upright_bgr is None or not isinstance(upright_bgr, np.ndarray) or upright_bgr.size == 0:
        raise ImageLoadError("Cannot read bubbles from an empty image.")

    cfg = config or DEFAULT_CONFIG
    working = upright_bgr
    if (working.shape[1], working.shape[0]) != template.canonical_size:
        working = cv2.resize(
            working,
            template.canonical_size,
            interpolation=cv2.INTER_LINEAR,
        )

    gray = to_grayscale(working)
    max_r_px = _max_bubble_radius_px(template)
    normalized_gray = normalize_sheet_lighting(
        gray,
        max_bubble_radius_px=max_r_px,
        min_morph_kernel=cfg.shadow_morph_kernel_size,
    )
    binary = binarize_bubbles(
        normalized_gray,
        max_bubble_radius_px=max_r_px,
        config=cfg,
    )
    grad_mag = _compute_gradient_magnitude(normalized_gray)

    mask_cache: Dict[int, Tuple[np.ndarray, int]] = {}
    block_shifts: Dict[str, Tuple[int, int]] = {}

    sbd_matrix, sbd_centers, sbd_shift = _measure_digit_block(
        binary, grad_mag, template, template.student_id_block, cfg, mask_cache
    )
    block_shifts[template.student_id_block.name] = sbd_shift

    code_matrix, code_centers, code_shift = _measure_digit_block(
        binary, grad_mag, template, template.exam_code_block, cfg, mask_cache
    )
    block_shifts[template.exam_code_block.name] = code_shift

    questions_matrix: Dict[int, List[float]] = {}
    question_options: Dict[int, List[str]] = {}
    aligned_question_centers: Dict[int, List[Tuple[str, Tuple[int, int], int]]] = {}

    for block in template.question_blocks:
        q_ratios, q_opts, q_aligned, q_shift = _measure_question_block(
            binary, grad_mag, template, block, cfg, mask_cache
        )
        questions_matrix.update(q_ratios)
        question_options.update(q_opts)
        aligned_question_centers.update(q_aligned)
        block_shifts[block.block_id] = q_shift

    measurements = SheetMeasurements(
        student_id_matrix=sbd_matrix,
        exam_code_matrix=code_matrix,
        questions_matrix=questions_matrix,
        question_options=question_options,
        aligned_student_id_centers=sbd_centers,
        aligned_exam_code_centers=code_centers,
        aligned_question_centers=aligned_question_centers,
        block_shifts=block_shifts,
        binary_image=binary,
        normalized_gray=normalized_gray,
    )

    if debug_artifacts is not None:
        max_dbg = cfg.debug_step_max_dim
        debug_artifacts.record("bubble_binary", binary, max_dim=max_dbg)
        overlay = _draw_bubble_grid_overlay(working, template, measurements, cfg)
        debug_artifacts.record("bubble_grid_overlay", overlay, max_dim=max_dbg)

    return measurements
