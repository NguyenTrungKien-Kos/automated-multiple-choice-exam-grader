"""Tests for Task 3.3: visual grading overlay, 8-step debug bundle, and fault-tolerant batch pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from src.config import OMRConfig
from src.core.orientation import rotate_image_cw
from src.core.pipeline import BatchResult, SheetResult, process_batch, process_single_image
from src.core.visualizer import DebugStepsBundle, draw_graded_sheet
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import render_sheet_bgr


def _build_filled_sheet(
    num_questions: int,
    question_type: str,
    *,
    sbd: list[int],
    exam_code: list[int],
    answers: dict[int, int | list[int] | None],
) -> tuple[object, np.ndarray]:
    """Render a template sheet and fill SBD, Exam Code, and question bubbles."""
    template = build_preset_template(num_questions, question_type)
    sheet = render_sheet_bgr(template)

    sbd_centers = template.get_digit_grid_centers_px(template.student_id_block)
    for col_i, digit in enumerate(sbd):
        cv2.circle(sheet, sbd_centers[col_i][digit], 20, (35, 35, 35), -1)

    code_centers = template.get_digit_grid_centers_px(template.exam_code_block)
    for col_i, digit in enumerate(exam_code):
        cv2.circle(sheet, code_centers[col_i][digit], 20, (35, 35, 35), -1)

    q_centers = template.get_question_centers_px()
    for qn, choice in answers.items():
        if choice is None:
            continue
        if isinstance(choice, list):
            for opt_idx in choice:
                cv2.circle(sheet, q_centers[qn][opt_idx][1], 24, (40, 40, 40), -1)
        else:
            cv2.circle(sheet, q_centers[qn][choice][1], 24, (40, 40, 40), -1)

    return template, sheet


def _warp_with_tilt(sheet_bgr: np.ndarray, rotation_cw_deg: int) -> np.ndarray:
    """Rotate sheet by 0/90/180/270 and place with perspective tilt onto a desk background."""
    rotated = rotate_image_cw(sheet_bgr, rotation_cw_deg)
    sh, sw = rotated.shape[:2]
    cw, ch = int(sw * 1.28), int(sh * 1.28)
    canvas = np.full((ch, cw, 3), 85, dtype=np.uint8)
    src_quad = np.array(
        [[0.0, 0.0], [sw - 1.0, 0.0], [sw - 1.0, sh - 1.0], [0.0, sh - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [
            [sw * 0.14, sh * 0.12],
            [sw * 1.12, sh * 0.10],
            [sw * 1.15, sh * 1.14],
            [sw * 0.12, sh * 1.12],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(rotated, matrix, (cw, ch))
    mask = cv2.warpPerspective(
        np.full((sh, sw), 255, dtype=np.uint8), matrix, (cw, ch)
    )
    canvas[mask > 127] = warped[mask > 127]
    return canvas


def _images_to_pdf_bytes(images_bgr: list[np.ndarray]) -> bytes:
    """Pack multiple BGR images into a multi-page PDF byte payload."""
    doc = pymupdf.open()
    try:
        for img in images_bgr:
            h, w = img.shape[:2]
            ok, encoded = cv2.imencode(".png", img)
            assert ok
            page = doc.new_page(width=float(w) * 0.24, height=float(h) * 0.24)
            page.insert_image(page.rect, stream=encoded.tobytes())
        return doc.tobytes()
    finally:
        doc.close()


def test_process_single_image_visualizes_all_statuses_and_8_debug_steps() -> None:
    """Single-sheet pipeline renders color annotations and all 8 academic debug steps."""
    # Q1..Q16 correct, Q17 wrong, Q18 blank, Q19 multiple, Q20 correct -> 17/20 = 8.50 / 85.0
    answers: dict[int, int | list[int] | None] = {q: (q - 1) % 4 for q in range(1, 21)}
    answers[17] = (17 - 1 + 1) % 4  # wrong
    answers[18] = None  # blank
    answers[19] = [0, 1]  # multiple

    template, sheet = _build_filled_sheet(
        20,
        "4_options",
        sbd=[2, 0, 2, 6, 1, 5],
        exam_code=[1, 0, 1],
        answers=answers,
    )
    tilted = _warp_with_tilt(sheet, rotation_cw_deg=90)

    opts = template.options
    key_101 = {q: opts[(q - 1) % 4] for q in range(1, 21)}
    cfg = OMRConfig(collect_debug_images=True)

    res = process_single_image(
        tilted,
        "single_test.png",
        0,
        template,
        {"101": key_101},
        cfg,
    )

    assert isinstance(res, SheetResult)
    assert res.status == "OK"
    assert res.rotation_applied_deg == 270
    assert res.grade_result is not None
    assert res.grade_result.student_id == "202615"
    assert res.grade_result.exam_code == "101"
    assert res.grade_result.correct_count == 17
    assert res.grade_result.wrong_count == 1
    assert res.grade_result.blank_count == 1
    assert res.grade_result.multiple_count == 1
    assert res.grade_result.score_10 == 8.5
    assert res.grade_result.score_100 == 85.0

    assert res.graded_image is not None
    assert res.graded_image.shape[:2] == (
        template.canonical_height,
        template.canonical_width,
    )
    # Top banner strip should have dark background drawn
    assert float(np.mean(res.graded_image[10:60, 100:500])) < 100.0

    assert isinstance(res.debug_steps, DebugStepsBundle)
    tuples = res.debug_steps.as_tuples()
    assert len(tuples) == 8
    assert [t[0] for t in tuples] == [
        "original",
        "shadow_removal",
        "edges_or_thresh",
        "corner_contours",
        "perspective_warped",
        "orientation_corrected",
        "bubble_grid_and_threshold",
        "graded_sheet",
    ]
    for _, title_vi, img in tuples:
        assert title_vi
        assert img is not None and img.size > 0


def test_draw_graded_sheet_fallback_without_aligned_centers() -> None:
    """Visualizer falls back cleanly to template centers if aligned centers are omitted."""
    template, sheet = _build_filled_sheet(
        20,
        "4_options",
        sbd=[0, 0, 0, 0, 0, 1],
        exam_code=[1, 0, 2],
        answers={q: 0 for q in range(1, 21)},
    )
    res = process_single_image(
        sheet,
        "clean.png",
        0,
        template,
        {"102": ["A"] * 20},
        OMRConfig(collect_debug_images=False),
    )
    assert res.measurements is not None
    assert res.grade_result is not None
    res.measurements.aligned_question_centers = {}
    res.measurements.aligned_student_id_centers = []
    res.measurements.aligned_exam_code_centers = []

    rendered = draw_graded_sheet(sheet, template, res.measurements, res.grade_result)
    assert rendered.shape == sheet.shape


def test_process_batch_mixed_valid_rotated_multipage_pdf_and_error_isolation(
    tmp_path: Path,
) -> None:
    """Batch pipeline processes valid images + 2-page PDF and isolates broken sheets cleanly."""
    template = build_preset_template(20, "4_options")
    opts = template.options
    key_101 = {q: opts[(q - 1) % 4] for q in range(1, 21)}
    key_102 = {q: opts[q % 4] for q in range(1, 21)}
    answer_keys = {"101": key_101, "102": key_102}

    # Item 1: Valid rotated 90 deg + tilted (20/20 on key 101)
    _, sheet1 = _build_filled_sheet(
        20,
        "4_options",
        sbd=[1, 1, 1, 1, 1, 1],
        exam_code=[1, 0, 1],
        answers={q: (q - 1) % 4 for q in range(1, 21)},
    )
    photo1 = _warp_with_tilt(sheet1, rotation_cw_deg=90)
    ok1, enc1 = cv2.imencode(".png", photo1)
    assert ok1

    # Item 2: Valid rotated 180 deg + tilted (10/20 on key 102)
    _, sheet2 = _build_filled_sheet(
        20,
        "4_options",
        sbd=[2, 2, 2, 2, 2, 2],
        exam_code=[1, 0, 2],
        answers={q: (q % 4 if q <= 10 else None) for q in range(1, 21)},
    )
    photo2 = _warp_with_tilt(sheet2, rotation_cw_deg=180)
    path2 = tmp_path / "sheet2_180.jpg"
    cv2.imwrite(str(path2), photo2)

    # Item 3: 2-page PDF (page 0 -> key 101 18/20, page 1 -> key 102 20/20)
    _, pdf_s1 = _build_filled_sheet(
        20,
        "4_options",
        sbd=[3, 3, 3, 3, 3, 3],
        exam_code=[1, 0, 1],
        answers={q: ((q - 1) % 4 if q <= 18 else None) for q in range(1, 21)},
    )
    _, pdf_s2 = _build_filled_sheet(
        20,
        "4_options",
        sbd=[4, 4, 4, 4, 4, 4],
        exam_code=[1, 0, 2],
        answers={q: q % 4 for q in range(1, 21)},
    )
    pdf_bytes = _images_to_pdf_bytes([pdf_s1, pdf_s2])
    pdf_path = tmp_path / "two_sheets.pdf"
    pdf_path.write_bytes(pdf_bytes)

    # Item 4: Broken image with occluded corners (solid blank/occluded sheet)
    broken_sheet = np.full((1200, 900, 3), 240, dtype=np.uint8)
    cv2.putText(
        broken_sheet,
        "NO CORNERS",
        (250, 600),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (40, 40, 40),
        4,
    )
    ok_broken, enc_broken = cv2.imencode(".png", broken_sheet)
    assert ok_broken

    # Item 5: Corrupted unreadable bytes
    corrupt_bytes = b"not-a-valid-image-payload"

    cfg = OMRConfig(collect_debug_images=True)
    batch = process_batch(
        [
            (enc1.tobytes(), "sheet1_90.png"),
            path2,
            pdf_path,
            (enc_broken.tobytes(), "missing_corners.png"),
            (corrupt_bytes, "corrupt.jpg"),
        ],
        template,
        answer_keys,
        cfg,
    )

    assert isinstance(batch, BatchResult)
    assert batch.total_files == 5
    assert batch.total_pages == 6
    assert batch.ok_count == 4
    assert batch.error_count == 2
    assert len(batch) == 6

    ok_results = [r for r in batch if r.status == "OK"]
    err_results = [r for r in batch if r.status == "ERROR"]
    assert len(ok_results) == 4
    assert len(err_results) == 2

    assert ok_results[0].grade_result is not None
    assert ok_results[0].grade_result.student_id == "111111"
    assert ok_results[0].grade_result.score_10 == 10.0

    assert ok_results[1].grade_result is not None
    assert ok_results[1].grade_result.student_id == "222222"
    assert ok_results[1].grade_result.score_10 == 5.0

    assert ok_results[2].source_name == "two_sheets.pdf"
    assert ok_results[2].page_index == 0
    assert ok_results[2].grade_result is not None
    assert ok_results[2].grade_result.score_10 == 9.0

    assert ok_results[3].source_name == "two_sheets.pdf"
    assert ok_results[3].page_index == 1
    assert ok_results[3].grade_result is not None
    assert ok_results[3].grade_result.score_10 == 10.0

    assert err_results[0].source_name == "missing_corners.png"
    assert err_results[0].error_type == "CornerDetectionError"
    assert err_results[0].error_message

    assert err_results[1].source_name == "corrupt.jpg"
    assert err_results[1].error_type == "ImageLoadError"
    assert err_results[1].error_message
