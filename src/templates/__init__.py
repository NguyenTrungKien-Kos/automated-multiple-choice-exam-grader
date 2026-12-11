"""Template schema, presets, and OMR sheet generator modules."""

from src.templates.presets import (
    CANONICAL_A4_SIZE,
    QUESTION_TYPE_LABELS,
    QUESTION_TYPE_OPTIONS,
    SUPPORTED_QUESTION_COUNTS,
    build_preset_template,
    export_all_presets_to_dir,
    generate_all_preset_templates,
    get_preset_id,
)
from src.templates.schema import (
    CornerMarkerSpec,
    DigitGridBlock,
    OMRTemplate,
    OrientationAnchorSpec,
    QuestionBlock,
    load_template_json,
    load_template_json_str,
    save_template_json,
)

__all__ = [
    "CANONICAL_A4_SIZE",
    "CornerMarkerSpec",
    "DigitGridBlock",
    "OMRTemplate",
    "OrientationAnchorSpec",
    "QUESTION_TYPE_LABELS",
    "QUESTION_TYPE_OPTIONS",
    "QuestionBlock",
    "SUPPORTED_QUESTION_COUNTS",
    "build_preset_template",
    "export_all_presets_to_dir",
    "generate_all_preset_templates",
    "get_preset_id",
    "load_template_json",
    "load_template_json_str",
    "save_template_json",
]
