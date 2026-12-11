"""Input/output utilities for images, PDFs, answer keys, and Excel exports."""

from src.io.answer_key import (
    SUPPORTED_ANSWER_FILE_EXTENSIONS,
    AnswerKeySet,
    normalize_answer_option,
    parse_answer_file,
    parse_direct_text,
)
from src.io.excel_exporter import (
    SHEET_DETAIL,
    SHEET_STATS,
    SHEET_SUMMARY,
    build_excel_workbook,
    export_batch_to_excel,
    export_batch_to_excel_bytes,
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
    "SHEET_DETAIL",
    "SHEET_STATS",
    "SHEET_SUMMARY",
    "SUPPORTED_ANSWER_FILE_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_PDF_EXTENSIONS",
    "build_excel_workbook",
    "export_batch_to_excel",
    "export_batch_to_excel_bytes",
    "load_image_bytes",
    "load_pages",
    "load_pdf_bytes",
    "load_single_image",
    "normalize_answer_option",
    "parse_answer_file",
    "parse_direct_text",
]
