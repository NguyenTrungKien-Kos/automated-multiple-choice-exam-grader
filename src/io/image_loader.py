"""Image and PDF loading utilities with EXIF orientation normalization."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, List, Optional, Union

import cv2
import pymupdf
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import DEFAULT_CONFIG, OMRConfig
from src.exceptions import ImageLoadError

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS

InputSource = Union[str, Path, bytes, bytearray, BinaryIO]


@dataclass
class LoadedPage:
    """Represents a single decoded BGR image page from an image or PDF source."""

    image: np.ndarray
    source_name: str
    page_index: int = 0
    source_type: str = "image"

    def __post_init__(self) -> None:
        if self.image is None or not isinstance(self.image, np.ndarray) or self.image.size == 0:
            raise ImageLoadError(
                "Loaded page image is empty.",
                details=f"source={self.source_name}, page_index={self.page_index}",
            )
        if self.page_index < 0:
            raise ValueError(f"page_index must be >= 0 (got {self.page_index}).")


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Apply EXIF transpose and convert a Pillow image into an OpenCV BGR array."""
    oriented = ImageOps.exif_transpose(pil_image)

    # Composite transparent images onto a white background so paper stays white.
    if oriented.mode in ("RGBA", "LA") or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = oriented.convert("RGB")

    rgb_array = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


def load_image_bytes(
    data: bytes,
    source_name: str = "image_bytes",
) -> List[LoadedPage]:
    """Decode JPG/JPEG/PNG bytes into a single-item list of LoadedPage."""
    if not data:
        raise ImageLoadError("Input image data is empty.", details=source_name)

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            bgr = _pil_to_bgr(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(
            f"Cannot decode image '{source_name}'.",
            details=str(exc),
        ) from exc

    return [
        LoadedPage(
            image=bgr,
            source_name=source_name,
            page_index=0,
            source_type="image",
        )
    ]


def load_pdf_bytes(
    data: bytes,
    source_name: str = "document.pdf",
    *,
    dpi: int = DEFAULT_CONFIG.pdf_render_dpi,
) -> List[LoadedPage]:
    """Render every page of a PDF byte buffer into BGR LoadedPage objects."""
    if not data:
        raise ImageLoadError("Input PDF data is empty.", details=source_name)
    if dpi < 72:
        raise ValueError(f"dpi must be at least 72 (got {dpi}).")

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    pages: List[LoadedPage] = []

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise ImageLoadError(
            f"Cannot open PDF '{source_name}'.",
            details=str(exc),
        ) from exc

    try:
        if doc.needs_pass:
            raise ImageLoadError(
                f"PDF '{source_name}' is password-protected.",
                details="Encrypted PDFs are not supported.",
            )
        if doc.page_count == 0:
            raise ImageLoadError(
                f"PDF '{source_name}' contains no pages.",
            )

        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            if pixmap.n == 1:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
            elif pixmap.n == 3:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)

            pages.append(
                LoadedPage(
                    image=bgr,
                    source_name=source_name,
                    page_index=idx,
                    source_type="pdf",
                )
            )
    except ImageLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ImageLoadError(
            f"Failed while rendering pages from PDF '{source_name}'.",
            details=str(exc),
        ) from exc
    finally:
        doc.close()

    return pages


def _extract_bytes_and_name(
    source: InputSource,
    source_name: Optional[str],
) -> tuple[bytes, str]:
    """Normalize a path, raw bytes, or binary stream into (data, resolved_name)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = source_name or path.name
        if not path.is_file():
            raise ImageLoadError(
                f"Input file does not exist: '{path}'.",
                details=resolved_name,
            )
        try:
            return path.read_bytes(), resolved_name
        except OSError as exc:
            raise ImageLoadError(
                f"Cannot read input file '{path}'.",
                details=str(exc),
            ) from exc

    if isinstance(source, (bytes, bytearray)):
        return bytes(source), source_name or "uploaded_input"

    if hasattr(source, "read"):
        stream_name = source_name or getattr(source, "name", None) or "uploaded_stream"
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            raw = source.read()
        except Exception as exc:  # noqa: BLE001
            raise ImageLoadError(
                f"Cannot read from stream '{stream_name}'.",
                details=str(exc),
            ) from exc
        if not isinstance(raw, (bytes, bytearray)):
            raise ImageLoadError(
                f"Stream '{stream_name}' did not return bytes.",
                details=f"type={type(raw).__name__}",
            )
        return bytes(raw), str(stream_name)

    raise ImageLoadError(
        "Unsupported input source type.",
        details=f"type={type(source).__name__}",
    )


def _is_pdf_payload(data: bytes, resolved_name: str) -> bool:
    """Detect whether the payload should be parsed as PDF by extension or magic header."""
    ext = Path(resolved_name).suffix.lower()
    if ext in SUPPORTED_PDF_EXTENSIONS:
        return True
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return False
    if ext and ext not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            f"Unsupported file extension '{ext}' for '{resolved_name}'.",
            details=f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    return data.lstrip().startswith(b"%PDF-")


def load_pages(
    source: InputSource,
    *,
    source_name: Optional[str] = None,
    config: Optional[OMRConfig] = None,
    dpi: Optional[int] = None,
) -> List[LoadedPage]:
    """Load an image (JPG/JPEG/PNG) or multi-page PDF into a list of LoadedPage.

    Supports file paths, raw bytes, BytesIO, and Streamlit UploadedFile/camera_input.
    """
    cfg = config or DEFAULT_CONFIG
    target_dpi = dpi if dpi is not None else cfg.pdf_render_dpi
    data, resolved_name = _extract_bytes_and_name(source, source_name)

    if not data:
        raise ImageLoadError(
            f"Input '{resolved_name}' is empty.",
        )

    if _is_pdf_payload(data, resolved_name):
        return load_pdf_bytes(data, source_name=resolved_name, dpi=target_dpi)
    return load_image_bytes(data, source_name=resolved_name)


def load_single_image(
    source: InputSource,
    *,
    source_name: Optional[str] = None,
    config: Optional[OMRConfig] = None,
) -> LoadedPage:
    """Load a single image page; raises ImageLoadError if input has != 1 page."""
    pages = load_pages(source, source_name=source_name, config=config)
    if len(pages) != 1:
        raise ImageLoadError(
            f"Expected exactly 1 page from '{pages[0].source_name}', got {len(pages)}."
        )
    return pages[0]
