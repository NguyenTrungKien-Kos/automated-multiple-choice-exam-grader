"""Image preprocessing: resizing, blur detection, shadow removal, and debug artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_CONFIG, OMRConfig
from src.exceptions import BlurryImageError, ImageLoadError


def resize_with_scale(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """Resize an image preserving aspect ratio so max(height, width) <= max_dim.

    Returns (resized_image, scale_factor) where scale_factor = new_size / original_size.
    Images already within max_dim are returned unchanged in dimensions with scale 1.0.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageLoadError("Cannot resize an empty image.")
    if max_dim < 1:
        raise ValueError(f"max_dim must be >= 1 (got {max_dim}).")

    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return image.copy(), 1.0

    scale = max_dim / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, scale


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA, or grayscale image into a single-channel uint8 array."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageLoadError("Cannot convert an empty image to grayscale.")
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return image[:, :, 0]
        if channels == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ImageLoadError(
        "Unsupported image channel layout for grayscale conversion.",
        details=f"shape={image.shape}",
    )


def compute_blur_score(image: np.ndarray) -> float:
    """Compute image sharpness using the variance of the Laplacian."""
    gray = to_grayscale(image)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


@dataclass
class PipelineDebugArtifacts:
    """Optional container storing intermediate images across OMR pipeline stages."""

    original: Optional[np.ndarray] = None
    grayscale: Optional[np.ndarray] = None
    shadow_removed: Optional[np.ndarray] = None
    clahe_enhanced: Optional[np.ndarray] = None
    denoised: Optional[np.ndarray] = None
    edges_or_thresh: Optional[np.ndarray] = None
    detected_contours_overlay: Optional[np.ndarray] = None
    warped_sheet: Optional[np.ndarray] = None
    orientation_corrected: Optional[np.ndarray] = None
    bubble_binary: Optional[np.ndarray] = None
    bubble_grid_overlay: Optional[np.ndarray] = None
    graded_sheet: Optional[np.ndarray] = None
    extras: Dict[str, np.ndarray] = field(default_factory=dict)

    def record(
        self,
        name: str,
        image: Optional[np.ndarray],
        *,
        max_dim: Optional[int] = None,
    ) -> None:
        """Store a bounded-resolution copy of an intermediate step image."""
        if image is None:
            return
        if max_dim is not None and max_dim > 0:
            stored, _ = resize_with_scale(image, max_dim)
        else:
            stored = image.copy()

        if hasattr(self, name) and name != "extras":
            setattr(self, name, stored)
        else:
            self.extras[name] = stored


@dataclass
class PreprocessResult:
    """Output of preprocessing stage ready for corner detection and warping."""

    working_bgr: np.ndarray
    scale_factor: float
    gray: np.ndarray
    shadow_removed: np.ndarray
    normalized_gray: np.ndarray
    denoised_gray: np.ndarray
    blur_score: float
    is_blurry: bool
    warnings: List[str] = field(default_factory=list)
    debug_artifacts: Optional[PipelineDebugArtifacts] = None


def remove_shadows_and_normalize(
    gray: np.ndarray,
    *,
    morph_kernel_size: int = DEFAULT_CONFIG.shadow_morph_kernel_size,
    clahe_clip_limit: float = DEFAULT_CONFIG.clahe_clip_limit,
    clahe_tile_grid_size: Tuple[int, int] = DEFAULT_CONFIG.clahe_tile_grid_size,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate illumination via morphological closing, divide out shadows, and apply CLAHE.

    Returns (shadow_removed, clahe_enhanced).
    """
    if gray is None or gray.ndim != 2 or gray.size == 0:
        raise ImageLoadError("remove_shadows_and_normalize expects a non-empty 2D grayscale image.")

    ksize = morph_kernel_size if morph_kernel_size % 2 == 1 else morph_kernel_size + 1
    ksize = max(3, ksize)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    safe_background = np.maximum(background, 1).astype(np.uint8)

    shadow_removed = cv2.divide(gray, safe_background, scale=255)

    if clahe_clip_limit > 0:
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip_limit),
            tileGridSize=clahe_tile_grid_size,
        )
        clahe_enhanced = clahe.apply(shadow_removed)
    else:
        clahe_enhanced = shadow_removed.copy()

    return shadow_removed, clahe_enhanced


def preprocess_image(
    image_bgr: np.ndarray,
    *,
    config: Optional[OMRConfig] = None,
    debug_artifacts: Optional[PipelineDebugArtifacts] = None,
) -> PreprocessResult:
    """Run Task 2.1 preprocessing: resize, sharpness check, shadow removal, CLAHE, and blur.

    Raises BlurryImageError if blur_score < config.blur_laplacian_threshold and
    config.skip_blur_check is False.
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ImageLoadError("Input image for preprocessing is empty.")

    cfg = config or DEFAULT_CONFIG
    working_bgr, scale_factor = resize_with_scale(image_bgr, cfg.working_max_dim)
    gray = to_grayscale(working_bgr)

    blur_score = compute_blur_score(gray)
    is_blurry = blur_score < cfg.blur_laplacian_threshold
    warnings: List[str] = []

    if is_blurry:
        if not cfg.skip_blur_check:
            raise BlurryImageError(
                f"Image is too blurry (Laplacian variance {blur_score:.2f} < {cfg.blur_laplacian_threshold:.2f}).",
                blur_score=blur_score,
                threshold=cfg.blur_laplacian_threshold,
            )
        warnings.append(
            f"Image sharpness below threshold ({blur_score:.2f} < {cfg.blur_laplacian_threshold:.2f}); proceeding because skip_blur_check=True."
        )

    shadow_removed, normalized_gray = remove_shadows_and_normalize(
        gray,
        morph_kernel_size=cfg.shadow_morph_kernel_size,
        clahe_clip_limit=cfg.clahe_clip_limit,
        clahe_tile_grid_size=cfg.clahe_tile_grid_size,
    )

    k = cfg.gaussian_blur_ksize
    if k > 1:
        denoised_gray = cv2.GaussianBlur(normalized_gray, (k, k), 0)
    else:
        denoised_gray = normalized_gray.copy()

    artifacts = debug_artifacts
    if artifacts is None and cfg.collect_debug_images:
        artifacts = PipelineDebugArtifacts()

    if artifacts is not None:
        max_dbg = cfg.debug_step_max_dim
        artifacts.record("original", working_bgr, max_dim=max_dbg)
        artifacts.record("grayscale", gray, max_dim=max_dbg)
        artifacts.record("shadow_removed", shadow_removed, max_dim=max_dbg)
        artifacts.record("clahe_enhanced", normalized_gray, max_dim=max_dbg)
        artifacts.record("denoised", denoised_gray, max_dim=max_dbg)

    return PreprocessResult(
        working_bgr=working_bgr,
        scale_factor=scale_factor,
        gray=gray,
        shadow_removed=shadow_removed,
        normalized_gray=normalized_gray,
        denoised_gray=denoised_gray,
        blur_score=blur_score,
        is_blurry=is_blurry,
        warnings=warnings,
        debug_artifacts=artifacts,
    )
