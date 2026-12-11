"""Tests for OMR sheet generator (PNG & PDF outputs and CV-readiness)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from src.templates.presets import build_preset_template
from src.templates.sheet_generator import (
    generate_sample_blank_sheets,
    generate_sheet_bytes_pdf,
    generate_sheet_bytes_png,
    generate_sheet_pdf,
    generate_sheet_png,
    render_sheet_bgr,
)


def test_generate_png_and_pdf_for_representative_presets(tmp_path: Path) -> None:
    """PNG and PDF sheets generate cleanly at exact A4 dimensions for 20/30/50 presets."""
    cases = [
        (20, "4_options"),
        (30, "3_options"),
        (50, "true_false"),
    ]
    for num_q, q_type in cases:
        tpl = build_preset_template(num_q, q_type)
        png_path = generate_sheet_png(tpl, tmp_path / f"{tpl.template_id}.png")
        pdf_path = generate_sheet_pdf(tpl, tmp_path / f"{tpl.template_id}.pdf")

        assert png_path.is_file() and png_path.stat().st_size > 10_000
        assert pdf_path.is_file() and pdf_path.stat().st_size > 5_000

        with Image.open(png_path) as im:
            assert im.size == tpl.canonical_size

        with pymupdf.open(pdf_path) as doc:
            assert len(doc) == 1
            page = doc[0]
            assert round(page.rect.width) == 595
            assert round(page.rect.height) == 842
            pix = page.get_pixmap(dpi=150)
            assert pix.width > 1000 and pix.height > 1500


def test_bytes_generators_match_file_formats() -> None:
    """In-memory PNG and PDF byte generators return valid file headers."""
    tpl = build_preset_template(40, "4_options")
    png_bytes = generate_sheet_bytes_png(tpl)
    pdf_bytes = generate_sheet_bytes_pdf(tpl)

    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert pdf_bytes.startswith(b"%PDF-")


def test_cv_detectability_of_fiducials_frame_and_orientation_anchor() -> None:
    """Generated sheet exposes 4 nested corner fiducials, outer frame, and asymmetric TL badge."""
    tpl = build_preset_template(20, "4_options")
    bgr = render_sheet_bgr(tpl)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    # 1. Outer frame detected as a 4-vertex polygon via RETR_EXTERNAL
    ext_contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(ext_contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    assert len(approx) == 4

    # 2. All 4 corner fiducial regions contain nested parent->child->grandchild contours
    marker_size = round(tpl.corner_spec.marker_size_norm * tpl.canonical_width)
    for corner_name, (cx, cy) in tpl.get_corner_points_px().items():
        pad = marker_size // 2 + 12
        x0, y0 = round(cx) - pad, round(cy) - pad
        x1, y1 = round(cx) + pad, round(cy) + pad
        roi = inv[y0:y1, x0:x1]
        contours, hierarchy = cv2.findContours(roi, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        assert hierarchy is not None and len(contours) >= 3, (
            f"Corner {corner_name} missing nested contours"
        )
        # Verify at least one contour has both a child and a parent (3-level concentric structure)
        hier = hierarchy[0]
        has_middle_level = any(h[2] != -1 and h[3] != -1 for h in hier)
        assert has_middle_level, f"Corner {corner_name} lacked 3-level hierarchy"

    # 3. Asymmetric TL orientation badge has strong dark density vs empty symmetric TR corner
    bx, by, bw, bh = tpl.norm_to_px_rect(tpl.orientation_spec.tl_badge_rect)
    tl_roi = inv[by : by + bh, bx : bx + bw]
    tl_density = float(np.count_nonzero(tl_roi)) / float(tl_roi.size)
    assert tl_density > 0.65

    tr_x = tpl.canonical_width - bx - bw
    tr_roi = inv[by : by + bh, tr_x : tr_x + bw]
    tr_density = float(np.count_nonzero(tr_roi)) / float(tr_roi.size)
    assert tr_density < 0.05


def test_blank_bubbles_light_gray_labels_do_not_trigger_false_fill() -> None:
    """Inner light-gray option letters remain below OMR fill thresholds under adaptive thresholding."""
    tpl = build_preset_template(50, "true_false")
    bgr = render_sheet_bgr(tpl)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )

    for _, items in tpl.get_question_centers_px().items():
        for _, (cx, cy), r_px in items:
            r_inner = max(2, int(r_px * 0.72))
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, (cx, cy), r_inner, 255, -1)
            roi = cv2.bitwise_and(thresh, mask)
            fill_ratio = float(np.count_nonzero(roi)) / float(np.count_nonzero(mask))
            assert fill_ratio < 0.15


def test_generate_sample_blank_sheets_creates_expected_files(tmp_path: Path) -> None:
    """Batch sample sheet helper writes PNG and PDF pairs."""
    written = generate_sample_blank_sheets(tmp_path)
    assert len(written) == 8
    assert all(p.is_file() for p in written)
