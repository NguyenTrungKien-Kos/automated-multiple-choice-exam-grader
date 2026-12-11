"""Input/output utilities for images, PDFs, answer keys, and Excel exports."""

from src.io.answer_key import (
    SUPPORTED_ANSWER_FILE_EXTENSIONS,
    AnswerKeySet,
    normalize_answer_option,
    parse_answer_file,
    parse_direct_text,
)
from src.io.image_loader import (
    SUPPORTED_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_PDF_EXTENSIONS,
    LoadedPage,
    load_image_bytes,
    load_pages,
    load_pdf_bytes,
    load_single_image,
)

__all__ = [
    "AnswerKeySet",
    "LoadedPage",
    "SUPPORTED_ANSWER_FILE_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_PDF_EXTENSIONS",
    "load_image_bytes",
    "load_pages",
    "load_pdf_bytes",
    "load_single_image",
    "normalize_answer_option",
    "parse_answer_file",
    "parse_direct_text",
]
