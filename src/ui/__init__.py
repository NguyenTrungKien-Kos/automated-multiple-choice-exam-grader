"""Streamlit UI helpers and responsive styles."""

from src.ui.helpers import (
    DEFAULT_SAMPLES_DIR,
    bgr_to_rgb,
    build_omr_config_from_ui,
    build_question_detail_rows,
    build_sample_answer_text,
    build_summary_rows,
    compute_average_score_10,
    format_sheet_selector_label,
    get_demo_sample_paths,
    load_demo_batch_inputs,
)
from src.ui.styles import (
    CUSTOM_CSS,
    inject_custom_css,
    render_color_legend,
    render_hero_header,
    render_kpi_strip,
    render_section_title,
)

__all__ = [
    "CUSTOM_CSS",
    "DEFAULT_SAMPLES_DIR",
    "bgr_to_rgb",
    "build_omr_config_from_ui",
    "build_question_detail_rows",
    "build_sample_answer_text",
    "build_summary_rows",
    "compute_average_score_10",
    "format_sheet_selector_label",
    "get_demo_sample_paths",
    "inject_custom_css",
    "load_demo_batch_inputs",
    "render_color_legend",
    "render_hero_header",
    "render_kpi_strip",
    "render_section_title",
]
