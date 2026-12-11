"""Tests for Task 2.1: multi-format image/PDF loader and shadow-removal preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import pymupdf
import numpy as np
import pytest
from PIL import Image

from src.config import OMRConfig
from src.core.preprocessing import (
    PipelineDebugArtifacts,
    compute_blur_score,
    preprocess_image,
    remove_shadows_and_normalize,
    resize_with_scale,
)
from src.exceptions import BlurryImageError, ImageLoadError
from src.io.image_loader import LoadedPage, load_pages, load_single_image
from src.templates.presets import build_preset_template
from src.templates.sheet_generator import generate_sheet_bytes_pdf, render_sheet_bgr


def _make_two_page_pdf_bytes() -> bytes:
    """Create a 2-page PDF combining two generated OMR sheets."""
    tpl_20 = build_preset_template(20, "4_options")
    tpl_30 = build_preset_template(30, "3_options")
    pdf1 = generate_sheet_bytes_pdf(tpl_20)
    pdf2 = generate_sheet_bytes_pdf(tpl_30)

    merged = pymupdf.open()
    with pymupdf.open(stream=pdf1, filetype="pdf") as d1, pymupdf.open(
        stream=pdf2, filetype="pdf"
    ) as d2:
        merged.insert_pdf(d1)
        merged.insert_pdf(d2)
    try:
        return merged.tobytes()
    finally:
        merged.close()


class _NamedBytesStream(io.BytesIO):
    """Stream mimicking Streamlit UploadedFile with a .name attribute."""

    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


def test_load_pages_png_and_jpg_from_path_and_stream(tmp_path: Path) -> None:
    """Loader reads PNG and JPG files from disk paths and named byte streams."""
    img_rgb = np.full((180, 120, 3), 240, dtype=np.uint8)
    img_rgb[10:40, 10:50] = (20, 40, 200)

    png_path = tmp_path / "sheet.png"
    jpg_path = tmp_path / "sheet.jpg"
    Image.fromarray(img_rgb).save(png_path, format="PNG")
    Image.fromarray(img_rgb).save(jpg_path, format="JPEG", quality=95)

    png_pages = load_pages(png_path)
    jpg_pages = load_pages(jpg_path)

    assert len(png_pages) == 1
    assert len(jpg_pages) == 1
    assert isinstance(png_pages[0], LoadedPage)
    assert png_pages[0].image.shape == (180, 120, 3)
    assert png_pages[0].image.dtype == np.uint8
    assert png_pages[0].page_index == 0
    assert png_pages[0].source_name == "sheet.png"

    # Stream loading (reset seek position automatically)
    stream = _NamedBytesStream(png_path.read_bytes(), "camera_shot.png")
    stream.read(10)
    loaded = load_single_image(stream)
    assert loaded.source_name == "camera_shot.png"
    assert loaded.image.shape == (180, 120, 3)


def test_load_pages_applies_exif_transpose(tmp_path: Path) -> None:
    """Images with EXIF orientation tag are rotated upright on load."""
    # Stored pixel array is wide (200x100); EXIF orientation=6 means rotate 90 CW -> (100w x 200h).
    stored = np.full((100, 200, 3), 255, dtype=np.uint8)
    stored[0:25, 0:40] = (255, 0, 0)  # Red block in stored top-left

    pil_img = Image.fromarray(stored)
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW

    jpg_path = tmp_path / "phone_exif.jpg"
    pil_img.save(jpg_path, format="JPEG", exif=exif.tobytes(), quality=95)

    pages = load_pages(jpg_path)
    assert len(pages) == 1
    # After 90 deg CW transpose: height=200, width=100, and top-left becomes top-right.
    h, w, _ = pages[0].image.shape
    assert (h, w) == (200, 100)
    # In BGR, the red block is at top-right (high R channel, low B channel).
    top_right_pixel = pages[0].image[10, 85]
    assert int(top_right_pixel[2]) > 200
    assert int(top_right_pixel[0]) < 60


def test_load_pages_transparent_png_uses_white_background(tmp_path: Path) -> None:
    """RGBA PNG transparent regions composite onto white rather than black."""
    rgba = np.zeros((80, 80, 4), dtype=np.uint8)
    rgba[20:60, 20:60] = (0, 0, 0, 255)  # Opaque black center, transparent border

    png_path = tmp_path / "alpha_sheet.png"
    Image.fromarray(rgba, mode="RGBA").save(png_path)

    page = load_single_image(png_path)
    # Border should be white (255, 255, 255), center should be black (0, 0, 0)
    assert tuple(int(c) for c in page.image[5, 5]) == (255, 255, 255)
    assert tuple(int(c) for c in page.image[40, 40]) == (0, 0, 0)


def test_load_pages_multipage_pdf(tmp_path: Path) -> None:
    """Multi-page PDF renders every page into separate BGR LoadedPage objects."""
    pdf_bytes = _make_two_page_pdf_bytes()
    pdf_path = tmp_path / "exam_batch.pdf"
    pdf_path.write_bytes(pdf_bytes)

    pages_from_path = load_pages(pdf_path, dpi=150)
    pages_from_bytes = load_pages(pdf_bytes, source_name="batch.pdf", dpi=150)

    assert len(pages_from_path) == 2
    assert len(pages_from_bytes) == 2
    for idx, page in enumerate(pages_from_path):
        assert page.page_index == idx
        assert page.source_type == "pdf"
        assert page.source_name == "exam_batch.pdf"
        assert page.image.ndim == 3 and page.image.shape[2] == 3
        assert page.image.dtype == np.uint8
        # A4 portrait at 150 DPI -> ~1240 x 1754
        assert page.image.shape[0] > page.image.shape[1]


def test_load_pages_errors_raise_image_load_error(tmp_path: Path) -> None:
    """Missing, empty, unsupported, or corrupt inputs raise ImageLoadError."""
    with pytest.raises(ImageLoadError):
        load_pages(tmp_path / "does_not_exist.jpg")

    with pytest.raises(ImageLoadError):
        load_pages(b"", source_name="empty.png")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an image", encoding="utf-8")
    with pytest.raises(ImageLoadError):
        load_pages(bad_ext)

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg")
    with pytest.raises(ImageLoadError):
        load_pages(corrupt)


def test_resize_with_scale_preserves_aspect_ratio() -> None:
    """Resizing shrinks large images proportionally and keeps small images at scale 1.0."""
    large = np.zeros((3000, 2000, 3), dtype=np.uint8)
    resized, scale = resize_with_scale(large, max_dim=1500)
    assert resized.shape == (1500, 1000, 3)
    assert pytest.approx(scale, rel=1e-4) == 0.5

    small = np.zeros((600, 400, 3), dtype=np.uint8)
    kept, scale_small = resize_with_scale(small, max_dim=1500)
    assert kept.shape == (600, 400, 3)
    assert scale_small == 1.0


def test_blur_detection_and_skip_flag() -> None:
    """Sharp sheet passes blur check; heavily blurred sheet raises unless skipped."""
    template = build_preset_template(20, "4_options")
    sheet_bgr = render_sheet_bgr(template)

    sharp_score = compute_blur_score(sheet_bgr)
    assert sharp_score > 80.0

    # Heavy Gaussian blur simulates out-of-focus photo
    blurry = cv2.GaussianBlur(sheet_bgr, (51, 51), 15.0)
    blurry_score = compute_blur_score(blurry)
    assert blurry_score < 80.0

    cfg_strict = OMRConfig(blur_laplacian_threshold=80.0, skip_blur_check=False)
    with pytest.raises(BlurryImageError) as exc_info:
        preprocess_image(blurry, config=cfg_strict)
    assert exc_info.value.blur_score is not None
    assert exc_info.value.blur_score < 80.0

    cfg_skip = OMRConfig(blur_laplacian_threshold=80.0, skip_blur_check=True)
    result = preprocess_image(blurry, config=cfg_skip)
    assert result.is_blurry is True
    assert len(result.warnings) == 1


def test_shadow_removal_reduces_uneven_lighting_on_sheet() -> None:
    """Illumination normalization substantially reduces corner shadow darkness."""
    template = build_preset_template(20, "4_options")
    clean_sheet = render_sheet_bgr(template)
    working, _ = resize_with_scale(clean_sheet, 1600)

    # Create a smooth diagonal/corner shadow field (bright 1.0 -> dark 0.30 in bottom-right)
    h, w = working.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    illumination = 1.0 - 0.70 * ((yy / float(h)) * (xx / float(w)))
    shadowed_bgr = np.clip(
        working.astype(np.float32) * illumination[:, :, None], 0, 255
    ).astype(np.uint8)

    # Compare bright top-left paper vs shadowed bottom-right paper before vs after
    gray_before = cv2.cvtColor(shadowed_bgr, cv2.COLOR_BGR2GRAY)
    tl_before = float(np.median(gray_before[40:120, 40:120]))
    br_before = float(np.median(gray_before[h - 120 : h - 40, w - 120 : w - 40]))
    gap_before = abs(tl_before - br_before)

    shadow_removed, clahe_enhanced = remove_shadows_and_normalize(gray_before)
    tl_after = float(np.median(shadow_removed[40:120, 40:120]))
    br_after = float(np.median(shadow_removed[h - 120 : h - 40, w - 120 : w - 40]))
    gap_after = abs(tl_after - br_after)

    assert gap_before > 100.0
    assert gap_after < 20.0
    assert clahe_enhanced.shape == gray_before.shape


def test_preprocess_debug_artifacts_toggle() -> None:
    """Intermediate debug images are collected only when requested."""
    template = build_preset_template(20, "4_options")
    sheet_bgr = render_sheet_bgr(template)

    res_no_dbg = preprocess_image(sheet_bgr, config=OMRConfig(collect_debug_images=False))
    assert res_no_dbg.debug_artifacts is None

    cfg_dbg = OMRConfig(collect_debug_images=True, debug_step_max_dim=800)
    res_dbg = preprocess_image(sheet_bgr, config=cfg_dbg)
    assert isinstance(res_dbg.debug_artifacts, PipelineDebugArtifacts)
    for field_name in (
        "original",
        "grayscale",
        "shadow_removed",
        "clahe_enhanced",
        "denoised",
    ):
        img = getattr(res_dbg.debug_artifacts, field_name)
        assert img is not None
        assert max(img.shape[:2]) <= 800
