"""Pure helper utilities supporting the Streamlit OMR web application."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.config import OMRConfig
from src.core.grader import GradeResult
from src.core.pipeline import BatchResult, SheetResult

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLES_DIR = REPO_ROOT / "samples"

_DEMO_RELATIVE_PATHS: Tuple[str, ...] = (
    "scan/scan_20q_4opt_code101.png",
    "phone_sim/phone_rot90_tilted_shadow.jpg",
    "phone_sim/phone_rot180_tilted_dim.jpg",
    "phone_sim/phone_rot270_tilted_noise.jpg",
    "hard_cases/hard_cases_20q_4opt_code101.png",
    "multipage_20q_2sheets.pdf",
    "error_cases/error_missing_corner.jpg",
    "error_cases/error_too_blurry.jpg",
)


def build_sample_answer_text(num_questions: int, options: Sequence[str]) -> str:
    """Build deterministic multi-exam-code sample answer text for the active template."""
    opts = [str(o).strip().upper() for o in options if str(o).strip()]
    if not opts:
        opts = ["A", "B", "C", "D"]

    if num_questions == 20 and opts == ["A", "B", "C", "D"]:
        return "101: ABCDABCDABCDABCDABCD\n102: DCBADCBADCBADCBADCBA"

    seq_101 = [opts[i % len(opts)] for i in range(num_questions)]
    rev_opts = list(reversed(opts))
    seq_102 = [rev_opts[i % len(rev_opts)] for i in range(num_questions)]

    single_char = all(len(o) == 1 for o in opts)
    sep = "" if single_char else " "
    return f"101: {sep.join(seq_101)}\n102: {sep.join(seq_102)}"


def get_demo_sample_paths(samples_dir: Path = DEFAULT_SAMPLES_DIR) -> List[Path]:
    """Return existing 20-question sample sheet paths (scan, phone, hard, PDF, error)."""
    paths: List[Path] = []
    for rel in _DEMO_RELATIVE_PATHS:
        candidate = samples_dir / rel
        if candidate.is_file():
            paths.append(candidate)
    return paths


def load_demo_batch_inputs(
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
) -> List[Tuple[bytes, str]]:
    """Read demo sample files into (bytes, filename) tuples for process_batch()."""
    return [(path.read_bytes(), path.name) for path in get_demo_sample_paths(samples_dir)]


def build_omr_config_from_ui(
    *,
    gaussian_blur_ksize: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    bubble_adaptive_block_size: int = 25,
    fill_min_threshold: float = 0.28,
    fill_strong_threshold: float = 0.52,
    erase_gap_threshold: float = 0.22,
    skip_blur_check: bool = False,
    blur_laplacian_threshold: float = 80.0,
    collect_debug_images: bool = True,
) -> OMRConfig:
    """Construct a validated OMRConfig from Streamlit slider/toggle values."""
    low = int(min(canny_low, canny_high))
    high = int(max(canny_low, canny_high))
    if high <= low:
        high = low + 10

    fill_min = float(fill_min_threshold)
    fill_strong = max(float(fill_strong_threshold), fill_min)

    return OMRConfig(
        gaussian_blur_ksize=int(gaussian_blur_ksize),
        canny_threshold_low=low,
        canny_threshold_high=high,
        bubble_adaptive_block_size=int(bubble_adaptive_block_size),
        fill_min_threshold=fill_min,
        fill_strong_threshold=fill_strong,
        erase_gap_threshold=float(erase_gap_threshold),
        skip_blur_check=bool(skip_blur_check),
        blur_laplacian_threshold=float(blur_laplacian_threshold),
        collect_debug_images=bool(collect_debug_images),
    )


def compute_average_score_10(batch_result: BatchResult) -> str:
    """Compute mean score on scale 10 across valid sheets, or '—' when none succeeded."""
    scores = [
        res.grade_result.score_10
        for res in batch_result.results
        if res.is_ok and res.grade_result is not None
    ]
    if not scores:
        return "—"
    return f"{statistics.mean(scores):.2f}"


def build_summary_rows(batch_result: BatchResult) -> List[Dict[str, Any]]:
    """Build display-ready summary table rows for all pages in a BatchResult."""
    rows: List[Dict[str, Any]] = []
    for idx, res in enumerate(batch_result.results, start=1):
        if res.is_ok and res.grade_result is not None:
            g = res.grade_result
            code_display = g.exam_code
            if "?" in code_display and g.matched_exam_code and g.matched_exam_code != "DEFAULT":
                code_display = f"{g.exam_code} ({g.matched_exam_code})"

            note = "; ".join(res.warnings) if res.warnings else ""
            rows.append(
                {
                    "STT": idx,
                    "File": res.source_name,
                    "Trang": res.page_index + 1,
                    "SBD": g.student_id,
                    "Mã đề": code_display,
                    "Trạng thái": "OK",
                    "Số câu đúng": f"{g.correct_count}/{g.total_questions}",
                    "Điểm (10)": round(g.score_10, 2),
                    "Điểm (100)": round(g.score_100, 2),
                    "Ghi chú / Lỗi": note,
                }
            )
        else:
            rows.append(
                {
                    "STT": idx,
                    "File": res.source_name,
                    "Trang": res.page_index + 1,
                    "SBD": "—",
                    "Mã đề": "—",
                    "Trạng thái": "ERROR",
                    "Số câu đúng": "—",
                    "Điểm (10)": None,
                    "Điểm (100)": None,
                    "Ghi chú / Lỗi": res.error_message or res.error_type or "Lỗi xử lý",
                }
            )
    return rows


def build_question_detail_rows(grade_result: GradeResult) -> List[Dict[str, Any]]:
    """Build per-question inspection rows for a single graded sheet."""
    status_vi = {
        "FILLED": "Đã tô",
        "BLANK": "Bỏ trống",
        "TOO_FAINT": "Quá mờ",
        "MULTIPLE": "Tô trùng",
    }
    rows: List[Dict[str, Any]] = []
    for q_num in sorted(grade_result.question_results.keys()):
        ev = grade_result.question_results[q_num]
        if ev.status == "MULTIPLE" and ev.marked_options:
            selected_str = ", ".join(ev.marked_options)
        elif ev.selected is not None:
            selected_str = f"{ev.selected}*" if ev.erased_resolved else ev.selected
        else:
            selected_str = "—"

        outcome = "✅ Đúng" if ev.is_correct else "❌ Sai"
        if ev.correct_answer is None:
            outcome = "⚠️ Chưa có đáp án"

        rows.append(
            {
                "Câu": q_num,
                "Thí sinh tô": selected_str,
                "Đáp án": ev.correct_answer or "—",
                "Trạng thái": status_vi.get(ev.status, ev.status),
                "Tỷ lệ tô": f"{ev.best_ratio * 100:.0f}%",
                "Kết quả": outcome,
            }
        )
    return rows


def format_sheet_selector_label(index: int, res: SheetResult) -> str:
    """Format a concise label for selecting a sheet inside the detail viewer."""
    page_tag = f" (Tr.{res.page_index + 1})" if res.page_index > 0 else ""
    if res.is_ok and res.grade_result is not None:
        g = res.grade_result
        return (
            f"#{index + 1} · {res.source_name}{page_tag} — "
            f"SBD: {g.student_id} | {g.correct_count}/{g.total_questions} ({g.score_10:.2f} đ)"
        )
    return f"#{index + 1} · {res.source_name}{page_tag} — ❌ ERROR"


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale numpy image into RGB uint8 for Streamlit display."""
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    if image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
