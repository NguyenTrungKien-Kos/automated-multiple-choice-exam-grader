"""Smoke tests verifying environment dependencies, config, and exceptions."""

from __future__ import annotations

import pytest

from src.config import DEFAULT_CONFIG, OMRConfig
from src.exceptions import (
    AnswerKeyError,
    BlurryImageError,
    CornerDetectionError,
    ImageLoadError,
    OMRError,
    OrientationError,
    TemplateMismatchError,
)


def test_core_dependencies_importable() -> None:
    """Core CV, PDF, Excel, and Web dependencies import cleanly."""
    import cv2  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import openpyxl  # noqa: F401
    import pandas  # noqa: F401
    import PIL  # noqa: F401
    import pymupdf  # noqa: F401
    import reportlab  # noqa: F401
    import scipy  # noqa: F401
    import skimage  # noqa: F401
    import streamlit  # noqa: F401


def test_default_config_initialization() -> None:
    """Default OMRConfig initializes with valid defaults and odd kernel sizes."""
    cfg = OMRConfig()
    assert cfg == DEFAULT_CONFIG
    assert cfg.shadow_morph_kernel_size % 2 == 1
    assert cfg.corner_adaptive_block_size % 2 == 1
    assert cfg.bubble_adaptive_block_size % 2 == 1
    assert 0 < cfg.inner_mask_ratio <= 1.0
    assert cfg.fill_strong_threshold >= cfg.fill_min_threshold


def test_config_normalizes_even_kernel_sizes() -> None:
    """Even kernel/block sizes are rounded up to the next odd integer."""
    cfg = OMRConfig(
        shadow_morph_kernel_size=50,
        gaussian_blur_ksize=4,
        corner_adaptive_block_size=30,
        bubble_adaptive_block_size=24,
    )
    assert cfg.shadow_morph_kernel_size == 51
    assert cfg.gaussian_blur_ksize == 5
    assert cfg.corner_adaptive_block_size == 31
    assert cfg.bubble_adaptive_block_size == 25


def test_config_validation_rejects_invalid_values() -> None:
    """Invalid OMRConfig parameter values raise ValueError."""
    with pytest.raises(ValueError):
        OMRConfig(working_max_dim=200)
    with pytest.raises(ValueError):
        OMRConfig(inner_mask_ratio=1.5)
    with pytest.raises(ValueError):
        OMRConfig(fill_min_threshold=0.6, fill_strong_threshold=0.4)


def test_exception_hierarchy() -> None:
    """All domain exceptions inherit from OMRError and store context."""
    for exc_cls in (
        ImageLoadError,
        BlurryImageError,
        CornerDetectionError,
        OrientationError,
        TemplateMismatchError,
        AnswerKeyError,
    ):
        assert issubclass(exc_cls, OMRError)

    blur_err = BlurryImageError(
        "Image is too blurry",
        blur_score=15.0,
        threshold=80.0,
        details="Laplacian variance below threshold",
    )
    assert blur_err.blur_score == 15.0
    assert blur_err.threshold == 80.0
    assert "Laplacian variance below threshold" in str(blur_err)
