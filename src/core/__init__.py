"""Core computer vision and grading pipeline modules."""

from src.core.bubble_reader import (
    SheetMeasurements,
    binarize_bubbles,
    measure_circle_fill_ratio,
    normalize_sheet_lighting,
    read_sheet_bubbles,
)
from src.core.orientation import (
    VALID_ROTATIONS_CW,
    OrientationResult,
    correct_orientation,
    correct_perspective_orientation,
    rotate_image_cw,
)
from src.core.perspective import (
    PerspectiveResult,
    compute_perspective_transform,
    detect_and_warp_sheet,
    detect_fiducial_corners,
    detect_outer_frame_corners,
    four_point_transform,
    order_points,
)
from src.core.preprocessing import (
    PipelineDebugArtifacts,
    PreprocessResult,
    compute_blur_score,
    preprocess_image,
    remove_shadows_and_normalize,
    resize_with_scale,
    to_grayscale,
)

__all__ = [
    "OrientationResult",
    "PerspectiveResult",
    "PipelineDebugArtifacts",
    "PreprocessResult",
    "SheetMeasurements",
    "VALID_ROTATIONS_CW",
    "binarize_bubbles",
    "compute_blur_score",
    "compute_perspective_transform",
    "correct_orientation",
    "correct_perspective_orientation",
    "detect_and_warp_sheet",
    "detect_fiducial_corners",
    "detect_outer_frame_corners",
    "four_point_transform",
    "measure_circle_fill_ratio",
    "normalize_sheet_lighting",
    "order_points",
    "preprocess_image",
    "read_sheet_bubbles",
    "remove_shadows_and_normalize",
    "resize_with_scale",
    "rotate_image_cw",
    "to_grayscale",
]
