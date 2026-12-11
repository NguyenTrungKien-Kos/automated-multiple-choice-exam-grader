"""Visual grading overlay renderer and academic 8-step debug bundle builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_CONFIG, OMRConfig
from src.core.bubble_reader import SheetMeasurements
from src.core.grader import GradeResult
from src.core.preprocessing import PipelineDebugArtifacts, resize_with_scale
from src.exceptions import ImageLoadError
from src.templates.schema import OMRTemplate

# BGR color palette for graded sheet annotations
COLOR_CORRECT_BGR: Tuple[int, int, int] = (46, 175, 50)
COLOR_WRONG_BGR: Tuple[int, int, int] = (38, 38, 225)
COLOR_TRUE_ANS_BGR: Tuple[int, int, int] = (225, 115, 20)
COLOR_BLANK_BGR: Tuple[int, int, int] = (0, 195, 255)
COLOR_MULTIPLE_BGR: Tuple[int, int, int] = (0, 130, 255)
COLOR_SBD_VALID_BGR: Tuple[int, int, int] = (150, 135, 0)
COLOR_BANNER_BG_BGR: Tuple[int, int, int] = (24, 34, 52)


class DebugStep(NamedTuple):
    """Single intermediate CV processing step for academic display."""

    step_key: str
    title_vi: str
    image: np.ndarray


@dataclass
class DebugStepsBundle:
    """Ordered collection of intermediate processing steps from an OMR run."""

    steps: List[DebugStep]

    def as_tuples(self) -> List[Tuple[str, str, np.ndarray]]:
        """Return steps as plain (step_key, title_vi, image) tuples."""
        return [(s.step_key, s.title_vi, s.image) for s in self.steps]

    def get(self, step_key: str) -> Optional[np.ndarray]:
        """Look up an intermediate image by step_key."""
        for step in self.steps:
            if step.step_key == step_key:
                return step.image
        return None


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale or BGRA image to 3-channel uint8 BGR."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _combine_side_by_side(
    left: np.ndarray,
    right: np.ndarray,
    *,
    max_dim: int = DEFAULT_CONFIG.debug_step_max_dim,
) -> np.ndarray:
    """Place two intermediate images side by side with equal height and bounded width."""
    left_bgr = _ensure_bgr(left)
    right_bgr = _ensure_bgr(right)

    target_h = min(left_bgr.shape[0], right_bgr.shape[0])
    if left_bgr.shape[0] != target_h:
        new_w = max(1, int(round(left_bgr.shape[1] * (target_h / left_bgr.shape[0]))))
        left_bgr = cv2.resize(left_bgr, (new_w, target_h), interpolation=cv2.INTER_AREA)
    if right_bgr.shape[0] != target_h:
        new_w = max(1, int(round(right_bgr.shape[1] * (target_h / right_bgr.shape[0]))))
        right_bgr = cv2.resize(right_bgr, (new_w, target_h), interpolation=cv2.INTER_AREA)

    divider = np.full((target_h, 8, 3), 210, dtype=np.uint8)
    combined = np.hstack([left_bgr, divider, right_bgr])
    if max_dim > 0:
        combined, _ = resize_with_scale(combined, max_dim)
    return combined


def _draw_pill_badge(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    *,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.78,
) -> None:
    """Draw a compact labeled badge box clamped within image bounds."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 12, 8
    box_w = tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    x1 = max(4, min(w - box_w - 4, x))
    y1 = max(4, min(h - box_h - 4, y))
    x2 = x1 + box_w
    y2 = y1 + box_h

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(
        canvas,
        text,
        (x1 + pad_x, y1 + pad_y + th),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_graded_sheet(
    upright_bgr: np.ndarray,
    template: OMRTemplate,
    measurements: SheetMeasurements,
    grade_result: GradeResult,
    *,
    config: Optional[OMRConfig] = None,
    debug_artifacts: Optional[PipelineDebugArtifacts] = None,
) -> np.ndarray:
    """Render color-coded question marks, SBD/Exam Code badges, and summary banner."""
    if upright_bgr is None or not isinstance(upright_bgr, np.ndarray) or upright_bgr.size == 0:
        raise ImageLoadError("Cannot visualize grading result on an empty image.")

    cfg = config or DEFAULT_CONFIG
    canvas = _ensure_bgr(upright_bgr)
    if (canvas.shape[1], canvas.shape[0]) != template.canonical_size:
        canvas = cv2.resize(canvas, template.canonical_size, interpolation=cv2.INTER_LINEAR)

    # 1. Highlight Student ID & Exam Code digit selections + compact badges
    sbd_centers = (
        measurements.aligned_student_id_centers
        or template.get_digit_grid_centers_px(template.student_id_block)
    )
    sbd_r = template.norm_to_px_radius(template.student_id_block.bubble_radius)
    for col_i, digit_char in enumerate(grade_result.student_id_result.per_digit):
        if col_i >= len(sbd_centers):
            break
        if digit_char is not None and digit_char in template.student_id_block.digits:
            row_i = template.student_id_block.digits.index(digit_char)
            cx, cy = sbd_centers[col_i][row_i]
            cv2.circle(canvas, (cx, cy), sbd_r + 3, COLOR_SBD_VALID_BGR, 3, cv2.LINE_AA)
        elif sbd_centers[col_i]:
            cx, cy = sbd_centers[col_i][0]
            cv2.circle(canvas, (cx, max(12, cy - sbd_r - 12)), 8, COLOR_MULTIPLE_BGR, -1)

    sbd_bx, sbd_by, sbd_bw, _ = template.norm_to_px_rect(
        template.student_id_block.get_bounding_rect_norm(template.canonical_size)
    )
    _draw_pill_badge(
        canvas,
        sbd_bx + 8,
        max(80, sbd_by - 48),
        f"SBD: {grade_result.student_id or '???'}",
        bg_color=COLOR_SBD_VALID_BGR if grade_result.student_id_result.is_valid else COLOR_MULTIPLE_BGR,
    )

    code_centers = (
        measurements.aligned_exam_code_centers
        or template.get_digit_grid_centers_px(template.exam_code_block)
    )
    code_r = template.norm_to_px_radius(template.exam_code_block.bubble_radius)
    for col_i, digit_char in enumerate(grade_result.exam_code_result.per_digit):
        if col_i >= len(code_centers):
            break
        if digit_char is not None and digit_char in template.exam_code_block.digits:
            row_i = template.exam_code_block.digits.index(digit_char)
            cx, cy = code_centers[col_i][row_i]
            cv2.circle(canvas, (cx, cy), code_r + 3, COLOR_SBD_VALID_BGR, 3, cv2.LINE_AA)
        elif code_centers[col_i]:
            cx, cy = code_centers[col_i][0]
            cv2.circle(canvas, (cx, max(12, cy - code_r - 12)), 8, COLOR_MULTIPLE_BGR, -1)

    code_bx, code_by, _, _ = template.norm_to_px_rect(
        template.exam_code_block.get_bounding_rect_norm(template.canonical_size)
    )
    _draw_pill_badge(
        canvas,
        code_bx + 8,
        max(80, code_by - 48),
        f"Ma de: {grade_result.exam_code or '???'}",
        bg_color=COLOR_SBD_VALID_BGR if grade_result.exam_code_result.is_valid else COLOR_MULTIPLE_BGR,
    )

    # 2. Annotate every question with color-coded circles
    fallback_q_centers = template.get_question_centers_px()
    for q_num, ev in grade_result.question_results.items():
        opts_geometry = (
            measurements.aligned_question_centers.get(q_num)
            or fallback_q_centers.get(q_num, [])
        )
        opt_lookup: Dict[str, Tuple[Tuple[int, int], int]] = {
            opt_label: (pt, r_px) for opt_label, pt, r_px in opts_geometry
        }

        if ev.status == "FILLED":
            if ev.selected and ev.selected in opt_lookup:
                (sx, sy), sr = opt_lookup[ev.selected]
                if ev.is_correct:
                    cv2.circle(canvas, (sx, sy), sr + 4, COLOR_CORRECT_BGR, 5, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (sx, sy), sr + 4, COLOR_WRONG_BGR, 5, cv2.LINE_AA)
                    if ev.correct_answer and ev.correct_answer in opt_lookup:
                        (cx, cy), cr = opt_lookup[ev.correct_answer]
                        cv2.circle(canvas, (cx, cy), cr + 4, COLOR_TRUE_ANS_BGR, 5, cv2.LINE_AA)
        elif ev.status in ("BLANK", "TOO_FAINT"):
            if ev.correct_answer and ev.correct_answer in opt_lookup:
                (cx, cy), cr = opt_lookup[ev.correct_answer]
                cv2.circle(canvas, (cx, cy), cr + 5, COLOR_BLANK_BGR, 5, cv2.LINE_AA)
        elif ev.status == "MULTIPLE":
            for m_opt in ev.marked_options:
                if m_opt in opt_lookup:
                    (mx, my), mr = opt_lookup[m_opt]
                    cv2.circle(canvas, (mx, my), mr + 4, COLOR_MULTIPLE_BGR, 5, cv2.LINE_AA)
            if ev.correct_answer and ev.correct_answer in opt_lookup:
                (cx, cy), cr = opt_lookup[ev.correct_answer]
                cv2.circle(canvas, (cx, cy), cr + 9, COLOR_TRUE_ANS_BGR, 3, cv2.LINE_AA)

    # 3. Top summary banner (placed in top margin strip y=0..74 so sheet content stays clear)
    w = canvas.shape[1]
    banner_h = 74
    cv2.rectangle(canvas, (0, 0), (w, banner_h), COLOR_BANNER_BG_BGR, -1)

    if grade_result.exam_key_found:
        banner_text = (
            f"SBD: {grade_result.student_id or '???'} | "
            f"Ma de: {grade_result.matched_exam_code or grade_result.exam_code} | "
            f"Dung: {grade_result.correct_count}/{grade_result.total_questions} | "
            f"Diem 10: {grade_result.score_10:.2f} | "
            f"Diem 100: {grade_result.score_100:.1f}"
        )
    else:
        banner_text = (
            f"SBD: {grade_result.student_id or '???'} | "
            f"Ma de: {grade_result.exam_code or '???'} (Khong khop dap an) | "
            f"Tong cau: {grade_result.total_questions}"
        )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.05
    thickness = 2
    (tw, th), _ = cv2.getTextSize(banner_text, font, font_scale, thickness)
    if tw > w - 40:
        font_scale = max(0.55, font_scale * ((w - 40) / float(tw)))
        (tw, th), _ = cv2.getTextSize(banner_text, font, font_scale, thickness)

    text_x = max(20, (w - tw) // 2)
    text_y = (banner_h + th) // 2
    cv2.putText(
        canvas,
        banner_text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    if debug_artifacts is not None:
        debug_artifacts.record(
            "graded_sheet",
            canvas,
            max_dim=cfg.debug_step_max_dim,
        )

    return canvas


def build_debug_steps_bundle(
    debug_artifacts: Optional[PipelineDebugArtifacts],
    *,
    max_dim: int = DEFAULT_CONFIG.debug_step_max_dim,
) -> DebugStepsBundle:
    """Assemble the 8 ordered academic CV steps from PipelineDebugArtifacts."""
    if debug_artifacts is None:
        return DebugStepsBundle(steps=[])

    steps: List[DebugStep] = []

    if debug_artifacts.original is not None:
        steps.append(
            DebugStep(
                step_key="original",
                title_vi="1. Ảnh gốc (Original)",
                image=_ensure_bgr(debug_artifacts.original),
            )
        )

    if debug_artifacts.grayscale is not None and debug_artifacts.shadow_removed is not None:
        steps.append(
            DebugStep(
                step_key="shadow_removal",
                title_vi="2. Ảnh xám & Khử bóng (Grayscale & Shadow Removal)",
                image=_combine_side_by_side(
                    debug_artifacts.grayscale,
                    debug_artifacts.shadow_removed,
                    max_dim=max_dim,
                ),
            )
        )
    elif debug_artifacts.shadow_removed is not None or debug_artifacts.grayscale is not None:
        img = (
            debug_artifacts.shadow_removed
            if debug_artifacts.shadow_removed is not None
            else debug_artifacts.grayscale
        )
        assert img is not None
        steps.append(
            DebugStep(
                step_key="shadow_removal",
                title_vi="2. Ảnh xám & Khử bóng (Grayscale & Shadow Removal)",
                image=_ensure_bgr(img),
            )
        )

    if debug_artifacts.edges_or_thresh is not None:
        steps.append(
            DebugStep(
                step_key="edges_or_thresh",
                title_vi="3. Nhị phân / Biên cạnh tìm góc (Edges / Adaptive Threshold)",
                image=_ensure_bgr(debug_artifacts.edges_or_thresh),
            )
        )

    if debug_artifacts.detected_contours_overlay is not None:
        steps.append(
            DebugStep(
                step_key="corner_contours",
                title_vi="4. Đường bao 4 góc được chọn (4-Corner Contours)",
                image=_ensure_bgr(debug_artifacts.detected_contours_overlay),
            )
        )

    if debug_artifacts.warped_sheet is not None:
        steps.append(
            DebugStep(
                step_key="perspective_warped",
                title_vi="5. Ảnh sau Biến đổi phối cảnh (Perspective Warped)",
                image=_ensure_bgr(debug_artifacts.warped_sheet),
            )
        )

    if debug_artifacts.orientation_corrected is not None:
        steps.append(
            DebugStep(
                step_key="orientation_corrected",
                title_vi="6. Ảnh sau Tự xoay đúng chiều (Orientation Corrected)",
                image=_ensure_bgr(debug_artifacts.orientation_corrected),
            )
        )

    if (
        debug_artifacts.bubble_binary is not None
        and debug_artifacts.bubble_grid_overlay is not None
    ):
        steps.append(
            DebugStep(
                step_key="bubble_grid_and_threshold",
                title_vi="7. Ảnh nhị phân vùng tô & Lưới tọa độ (Bubble Grid & Threshold)",
                image=_combine_side_by_side(
                    debug_artifacts.bubble_binary,
                    debug_artifacts.bubble_grid_overlay,
                    max_dim=max_dim,
                ),
            )
        )
    elif (
        debug_artifacts.bubble_grid_overlay is not None
        or debug_artifacts.bubble_binary is not None
    ):
        img = (
            debug_artifacts.bubble_grid_overlay
            if debug_artifacts.bubble_grid_overlay is not None
            else debug_artifacts.bubble_binary
        )
        assert img is not None
        steps.append(
            DebugStep(
                step_key="bubble_grid_and_threshold",
                title_vi="7. Ảnh nhị phân vùng tô & Lưới tọa độ (Bubble Grid & Threshold)",
                image=_ensure_bgr(img),
            )
        )

    if debug_artifacts.graded_sheet is not None:
        steps.append(
            DebugStep(
                step_key="graded_sheet",
                title_vi="8. Ảnh kết quả chấm điểm (Final Graded Sheet)",
                image=_ensure_bgr(debug_artifacts.graded_sheet),
            )
        )

    return DebugStepsBundle(steps=steps)
