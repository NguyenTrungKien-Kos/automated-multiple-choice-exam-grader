"""Generate a compact, realistic sample dataset (scan, phone-sim, hard cases, errors, PDF, keys)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import openpyxl
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.orientation import rotate_image_cw  # noqa: E402
from src.templates.presets import build_preset_template  # noqa: E402
from src.templates.schema import OMRTemplate  # noqa: E402
from src.templates.sheet_generator import render_sheet_bgr  # noqa: E402

SAMPLE_KEY_101: List[str] = list("ABCDABCDABCDABCDABCD")
SAMPLE_KEY_102: List[str] = list("DCBADCBADCBADCBADCBA")


def _draw_filled_bubble(
    sheet: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    *,
    mode: str = "pen",
) -> None:
    """Draw realistic pen, light pencil, erased-smudge, or too-faint marks inside a bubble."""
    cx, cy = center
    if mode == "pen":
        cv2.circle(sheet, (cx, cy), max(4, radius), (32, 32, 32), -1)
    elif mode == "light_pencil":
        cv2.circle(sheet, (cx, cy), max(4, radius - 1), (140, 140, 140), -1)
    elif mode == "erased":
        # Residual smudge covering ~34-40% of the inner bubble area after erasing
        r_inner = max(6, int(round(radius * 0.82)))
        cv2.ellipse(
            sheet,
            (cx - 1, cy + 1),
            (max(4, int(r_inner * 0.68)), max(4, int(r_inner * 0.56))),
            20,
            0,
            290,
            (120, 120, 120),
            -1,
        )
        cv2.line(
            sheet,
            (cx - r_inner // 2, cy - r_inner // 2),
            (cx + r_inner // 2, cy + r_inner // 2),
            (110, 110, 110),
            4,
        )
    elif mode == "too_faint":
        # Very light partial mark (~16-20% inner area, below fill_min_threshold=0.28)
        r_dot = max(3, int(round(radius * 0.34)))
        cv2.circle(sheet, (cx + 2, cy - 2), r_dot, (145, 145, 145), -1)
    else:
        raise ValueError(f"Unknown bubble mark mode: {mode!r}")


def _populate_sheet(
    template: OMRTemplate,
    *,
    sbd: Sequence[int],
    exam_code: Sequence[int],
    question_marks: Dict[int, List[Tuple[int, str]]],
) -> np.ndarray:
    """Render blank template sheet and mark SBD, exam code, and question bubbles."""
    sheet = render_sheet_bgr(template)

    sbd_centers = template.get_digit_grid_centers_px(template.student_id_block)
    for col_i, digit in enumerate(sbd):
        _draw_filled_bubble(sheet, sbd_centers[col_i][digit], 20, mode="pen")

    code_centers = template.get_digit_grid_centers_px(template.exam_code_block)
    for col_i, digit in enumerate(exam_code):
        _draw_filled_bubble(sheet, code_centers[col_i][digit], 20, mode="pen")

    q_centers = template.get_question_centers_px()
    for q_num, marks in question_marks.items():
        for opt_idx, mode in marks:
            _, center, radius = q_centers[q_num][opt_idx]
            _draw_filled_bubble(sheet, center, max(4, radius - 2), mode=mode)

    return sheet


def _simulate_phone_capture(
    sheet_bgr: np.ndarray,
    *,
    rotation_cw_deg: int,
    seed: int,
    add_half_shadow: bool = False,
    dim_factor: float = 0.88,
    blur_ksize: int = 3,
    output_max_dim: int = 1600,
) -> np.ndarray:
    """Apply realistic camera effects: rotation, perspective tilt, shadow, dim, blur, noisy desk."""
    rng = np.random.default_rng(seed)
    rotated = rotate_image_cw(sheet_bgr, rotation_cw_deg)

    # Downscale before warping to keep sample files compact yet sharp
    rh, rw = rotated.shape[:2]
    scale = min(1.0, float(output_max_dim) / float(max(rw, rh)))
    if scale < 1.0:
        rotated = cv2.resize(
            rotated,
            (int(round(rw * scale)), int(round(rh * scale))),
            interpolation=cv2.INTER_AREA,
        )

    img = rotated.astype(np.float32) * dim_factor + 14.0
    if add_half_shadow:
        # Smooth diagonal shadow across half of the sheet
        yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]].astype(np.float32)
        diag = (xx / max(1, img.shape[1])) * 0.65 + (yy / max(1, img.shape[0])) * 0.35
        shadow_map = np.clip(0.46 + 0.62 * diag, 0.46, 1.0)
        img = img * shadow_map[:, :, None]

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    if blur_ksize >= 3:
        img_u8 = cv2.GaussianBlur(img_u8, (blur_ksize, blur_ksize), 0)

    sh, sw = img_u8.shape[:2]
    cw, ch = int(sw * 1.24), int(sh * 1.24)

    # Textured noisy desk background
    desk_base = rng.integers(60, 105, size=(ch, cw, 3), dtype=np.uint8)
    desk = cv2.GaussianBlur(desk_base, (7, 7), 0)

    src_quad = np.array(
        [[0.0, 0.0], [sw - 1.0, 0.0], [sw - 1.0, sh - 1.0], [0.0, sh - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [
            [sw * 0.13, sh * 0.11],
            [sw * 1.09, sh * 0.09],
            [sw * 1.12, sh * 1.12],
            [sw * 0.10, sh * 1.10],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(img_u8, matrix, (cw, ch))
    mask = cv2.warpPerspective(
        np.full((sh, sw), 255, dtype=np.uint8), matrix, (cw, ch)
    )
    desk[mask > 127] = warped[mask > 127]

    # Mild camera sensor noise
    noise = rng.normal(0.0, 3.5, size=desk.shape).astype(np.float32)
    noisy = np.clip(desk.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def _save_compact_png(path: Path, image_bgr: np.ndarray, max_dim: int = 1754) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(w, h)))
    out = (
        cv2.resize(
            image_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image_bgr
    )
    ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError(f"Failed to encode PNG: {path}")
    path.write_bytes(buf.tobytes())


def _save_compact_jpg(path: Path, image_bgr: np.ndarray, quality: int = 88) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode JPG: {path}")
    path.write_bytes(buf.tobytes())


def _write_sample_answer_keys(samples_dir: Path) -> Tuple[Path, Path]:
    csv_path = samples_dir / "answer_keys.csv"
    xlsx_path = samples_dir / "answer_keys.xlsx"

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Cau", "101", "102"])
        for q in range(1, 21):
            writer.writerow([q, SAMPLE_KEY_101[q - 1], SAMPLE_KEY_102[q - 1]])

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Dap_An_Mau"
    ws.append(["Cau", "101", "102"])
    for q in range(1, 21):
        ws.append([q, SAMPLE_KEY_101[q - 1], SAMPLE_KEY_102[q - 1]])
    wb.save(xlsx_path)
    wb.close()
    return csv_path, xlsx_path


def _write_multipage_pdf(path: Path, images_bgr: Sequence[np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for img in images_bgr:
            h, w = img.shape[:2]
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("Failed to encode image for PDF.")
            page = doc.new_page(width=float(w) * 0.24, height=float(h) * 0.24)
            page.insert_image(page.rect, stream=buf.tobytes())
        doc.save(path)
    finally:
        doc.close()
    return path


def _pattern_marks(
    num_questions: int,
    options: Sequence[str],
    key_pattern: Optional[Sequence[str]] = None,
) -> Dict[int, List[Tuple[int, str]]]:
    marks: Dict[int, List[Tuple[int, str]]] = {}
    for q in range(1, num_questions + 1):
        if key_pattern is not None:
            opt_idx = list(options).index(key_pattern[(q - 1) % len(key_pattern)])
        else:
            opt_idx = (q - 1) % len(options)
        marks[q] = [(opt_idx, "pen")]
    return marks


def generate_sample_dataset(output_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Generate the complete sample dataset under ``samples/`` and return created paths."""
    samples_dir = output_dir or (REPO_ROOT / "samples")
    scan_dir = samples_dir / "scan"
    phone_dir = samples_dir / "phone_sim"
    hard_dir = samples_dir / "hard_cases"
    err_dir = samples_dir / "error_cases"

    created: Dict[str, Path] = {}

    csv_path, xlsx_path = _write_sample_answer_keys(samples_dir)
    created["answer_keys_csv"] = csv_path
    created["answer_keys_xlsx"] = xlsx_path

    # 1. Clean scan sheets across 20/30/40/50 questions & 4/3/Đ-S options
    t20 = build_preset_template(20, "4_options")
    s20 = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 0, 1],
        exam_code=[1, 0, 1],
        question_marks=_pattern_marks(20, t20.options, SAMPLE_KEY_101),
    )
    p = scan_dir / "scan_20q_4opt_code101.png"
    _save_compact_png(p, s20)
    created["scan_20q"] = p

    t30 = build_preset_template(30, "3_options")
    s30 = _populate_sheet(
        t30,
        sbd=[2, 0, 2, 6, 0, 2],
        exam_code=[1, 0, 1],
        question_marks=_pattern_marks(30, t30.options),
    )
    p = scan_dir / "scan_30q_3opt_code101.png"
    _save_compact_png(p, s30)
    created["scan_30q"] = p

    t40 = build_preset_template(40, "4_options")
    s40 = _populate_sheet(
        t40,
        sbd=[2, 0, 2, 6, 0, 3],
        exam_code=[1, 0, 2],
        question_marks=_pattern_marks(40, t40.options, SAMPLE_KEY_102),
    )
    p = scan_dir / "scan_40q_4opt_code102.png"
    _save_compact_png(p, s40)
    created["scan_40q"] = p

    t50 = build_preset_template(50, "true_false")
    s50 = _populate_sheet(
        t50,
        sbd=[2, 0, 2, 6, 0, 4],
        exam_code=[1, 0, 1],
        question_marks=_pattern_marks(50, t50.options),
    )
    p = scan_dir / "scan_50q_tf_code101.png"
    _save_compact_png(p, s50)
    created["scan_50q"] = p

    # 2. Phone-simulated captures (90/180/270 deg + tilt + shadow + dim + blur + desk noise)
    s20_p1 = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 1, 1],
        exam_code=[1, 0, 1],
        question_marks=_pattern_marks(20, t20.options, SAMPLE_KEY_101),
    )
    p = phone_dir / "phone_rot90_tilted_shadow.jpg"
    _save_compact_jpg(
        p,
        _simulate_phone_capture(
            s20_p1,
            rotation_cw_deg=90,
            seed=101,
            add_half_shadow=True,
            dim_factor=0.84,
            blur_ksize=3,
        ),
    )
    created["phone_90"] = p

    s20_p2 = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 1, 2],
        exam_code=[1, 0, 2],
        question_marks=_pattern_marks(20, t20.options, SAMPLE_KEY_102),
    )
    p = phone_dir / "phone_rot180_tilted_dim.jpg"
    _save_compact_jpg(
        p,
        _simulate_phone_capture(
            s20_p2,
            rotation_cw_deg=180,
            seed=102,
            add_half_shadow=False,
            dim_factor=0.78,
            blur_ksize=3,
        ),
    )
    created["phone_180"] = p

    s20_p3 = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 1, 3],
        exam_code=[1, 0, 1],
        question_marks=_pattern_marks(20, t20.options, SAMPLE_KEY_101),
    )
    p = phone_dir / "phone_rot270_tilted_noise.jpg"
    _save_compact_jpg(
        p,
        _simulate_phone_capture(
            s20_p3,
            rotation_cw_deg=270,
            seed=103,
            add_half_shadow=False,
            dim_factor=0.92,
            blur_ksize=3,
        ),
    )
    created["phone_270"] = p

    # 3. Hard-case sheet: light pencil, erased+strong, double mark, too faint, blank
    hard_marks: Dict[int, List[Tuple[int, str]]] = {}
    opts = t20.options
    for q in range(1, 21):
        correct_idx = opts.index(SAMPLE_KEY_101[q - 1])
        other_idx = (correct_idx + 1) % 4
        if 1 <= q <= 4:
            hard_marks[q] = [(correct_idx, "light_pencil")]
        elif 5 <= q <= 6:
            hard_marks[q] = [(other_idx, "erased"), (correct_idx, "pen")]
        elif 7 <= q <= 8:
            hard_marks[q] = [(correct_idx, "pen"), (other_idx, "pen")]
        elif 9 <= q <= 10:
            hard_marks[q] = [(correct_idx, "too_faint")]
        elif 11 <= q <= 12:
            hard_marks[q] = []  # blank
        else:
            hard_marks[q] = [(correct_idx, "pen")]

    s_hard = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 1, 4],
        exam_code=[1, 0, 1],
        question_marks=hard_marks,
    )
    p = hard_dir / "hard_cases_20q_4opt_code101.png"
    _save_compact_png(p, s_hard)
    created["hard_cases"] = p

    # 4. Error sheets for fault-tolerant batch testing
    # 4a. Missing corner (torn/occluded bottom-right quadrant destroying BR corner & outer frame)
    s20_torn = s20.copy()
    sh_t, sw_t = s20_torn.shape[:2]
    cv2.rectangle(
        s20_torn,
        (int(sw_t * 0.48), int(sh_t * 0.52)),
        (sw_t, sh_t),
        (255, 255, 255),
        -1,
    )
    err_corner = _simulate_phone_capture(
        s20_torn,
        rotation_cw_deg=0,
        seed=201,
        dim_factor=0.95,
        blur_ksize=1,
    )
    # Also mask the torn quadrant on the desk canvas so no artificial desk-paper edge remains
    eh, ew = err_corner.shape[:2]
    cv2.circle(err_corner, (int(ew * 0.80), int(eh * 0.80)), int(min(ew, eh) * 0.34), (82, 82, 82), -1)
    p = err_dir / "error_missing_corner.jpg"
    _save_compact_jpg(p, err_corner)
    created["error_missing_corner"] = p

    # 4b. Severely blurry image (Laplacian variance << 80)
    small_s20 = cv2.resize(s20, (1120, 1584), interpolation=cv2.INTER_AREA)
    err_blur = cv2.GaussianBlur(small_s20, (35, 35), 14.0)
    p = err_dir / "error_too_blurry.jpg"
    _save_compact_jpg(p, err_blur)
    created["error_too_blurry"] = p

    # 5. Multi-page PDF containing 2 sheets (code 101 & code 102)
    s_pdf_1 = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 1, 5],
        exam_code=[1, 0, 1],
        question_marks=_pattern_marks(20, t20.options, SAMPLE_KEY_101),
    )
    s_pdf_2 = _populate_sheet(
        t20,
        sbd=[2, 0, 2, 6, 1, 6],
        exam_code=[1, 0, 2],
        question_marks=_pattern_marks(20, t20.options, SAMPLE_KEY_102),
    )
    pdf_path = samples_dir / "multipage_20q_2sheets.pdf"
    _write_multipage_pdf(
        pdf_path,
        [
            cv2.resize(s_pdf_1, (1240, 1754), interpolation=cv2.INTER_AREA),
            cv2.resize(s_pdf_2, (1240, 1754), interpolation=cv2.INTER_AREA),
        ],
    )
    created["multipage_pdf"] = pdf_path

    return created


if __name__ == "__main__":
    paths = generate_sample_dataset()
    for name, path in paths.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"{name:24s} -> {path.relative_to(REPO_ROOT)} ({size_kb:.1f} KB)")
