"""Core computer vision and grading pipeline modules."""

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
    "PerspectiveResult",
    "PipelineDebugArtifacts",
    "PreprocessResult",
    "compute_blur_score",
    "compute_perspective_transform",
    "detect_and_warp_sheet",
    "detect_fiducial_corners",
    "detect_outer_frame_corners",
    "four_point_transform",
    "order_points",
    "preprocess_image",
    "remove_shadows_and_normalize",
    "resize_with_scale",
    "to_grayscale",
]
