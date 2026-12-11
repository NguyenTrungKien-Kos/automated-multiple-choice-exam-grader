"""Shared configuration parameters for the OMR processing and grading pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class OMRConfig:
    """Configuration dataclass holding tunable CV, threshold, and grading parameters.

    Attributes map directly to pipeline stages and Streamlit UI sliders.
    """

    # 1. Image loading & working resolution
    pdf_render_dpi: int = 220
    working_max_dim: int = 1600

    # 2. Sharpness / Blur detection (Laplacian variance)
    blur_laplacian_threshold: float = 80.0
    skip_blur_check: bool = False

    # 3. Illumination normalization & shadow removal
    shadow_morph_kernel_size: int = 51
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    gaussian_blur_ksize: int = 5

    # 4. Corner detection (Hybrid Fiducial + Canny Outer Frame fallback)
    canny_threshold_low: int = 50
    canny_threshold_high: int = 150
    corner_adaptive_block_size: int = 31
    corner_adaptive_c: int = 10
    min_sheet_area_ratio: float = 0.20

    # 5. Bubble binarization, micro-alignment & inner circular masking
    bubble_adaptive_block_size: int = 25
    bubble_adaptive_c: int = 8
    bubble_morph_ksize: int = 3
    micro_align_max_shift_px: int = 4
    inner_mask_ratio: float = 0.74

    # 6. Hybrid bubble grading thresholds (fixed + relative)
    fill_min_threshold: float = 0.28
    fill_strong_threshold: float = 0.52
    erase_gap_threshold: float = 0.22
    double_mark_delta: float = 0.14
    relative_clear_gap: float = 0.12

    # 7. Digit grid decoding (Student ID / Exam Code) & exam code fallback
    digit_fill_min_threshold: float = 0.30
    fallback_single_exam_code: bool = True

    # 8. Debug & academic visualization artifacts
    collect_debug_images: bool = False
    debug_step_max_dim: int = 1200

    def __post_init__(self) -> None:
        """Validate parameter ranges and normalize odd kernel/block sizes."""
        if self.working_max_dim < 400:
            raise ValueError("working_max_dim must be at least 400 pixels.")
        if self.pdf_render_dpi < 72:
            raise ValueError("pdf_render_dpi must be at least 72.")
        if self.blur_laplacian_threshold < 0:
            raise ValueError("blur_laplacian_threshold must be non-negative.")

        self.shadow_morph_kernel_size = self._ensure_odd_min(
            self.shadow_morph_kernel_size, 3, "shadow_morph_kernel_size"
        )
        self.gaussian_blur_ksize = self._ensure_odd_min(
            self.gaussian_blur_ksize, 1, "gaussian_blur_ksize"
        )
        self.corner_adaptive_block_size = self._ensure_odd_min(
            self.corner_adaptive_block_size, 3, "corner_adaptive_block_size"
        )
        self.bubble_adaptive_block_size = self._ensure_odd_min(
            self.bubble_adaptive_block_size, 3, "bubble_adaptive_block_size"
        )

        if not (0 < self.inner_mask_ratio <= 1.0):
            raise ValueError("inner_mask_ratio must be in (0.0, 1.0].")

        for name in (
            "fill_min_threshold",
            "fill_strong_threshold",
            "erase_gap_threshold",
            "double_mark_delta",
            "relative_clear_gap",
            "digit_fill_min_threshold",
        ):
            val = getattr(self, name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0 (got {val}).")

        if self.fill_strong_threshold < self.fill_min_threshold:
            raise ValueError(
                "fill_strong_threshold must be >= fill_min_threshold."
            )

    @staticmethod
    def _ensure_odd_min(value: int, minimum: int, name: str) -> int:
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum} (got {value}).")
        return value if value % 2 == 1 else value + 1


DEFAULT_CONFIG = OMRConfig()
