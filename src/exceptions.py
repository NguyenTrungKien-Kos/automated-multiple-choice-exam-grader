"""Custom structured exceptions for the OMR grading pipeline."""

from __future__ import annotations

from typing import Optional


class OMRError(Exception):
    """Base exception for all OMR processing and grading errors."""

    def __init__(self, message: str, *, details: Optional[str] = None) -> None:
        self.message = message
        self.details = details
        full_message = f"{message} ({details})" if details else message
        super().__init__(full_message)


class ImageLoadError(OMRError):
    """Raised when an input image or PDF file cannot be read or decoded."""


class BlurryImageError(OMRError):
    """Raised when an image fails the Laplacian sharpness check."""

    def __init__(
        self,
        message: str,
        *,
        blur_score: Optional[float] = None,
        threshold: Optional[float] = None,
        details: Optional[str] = None,
    ) -> None:
        self.blur_score = blur_score
        self.threshold = threshold
        super().__init__(message, details=details)


class CornerDetectionError(OMRError):
    """Raised when the four sheet boundary corners or fiducial markers cannot be located."""


class OrientationError(OMRError):
    """Raised when upright sheet orientation (0/90/180/270 deg) cannot be determined."""


class TemplateMismatchError(OMRError):
    """Raised when a template configuration is invalid or does not match the sheet/key."""


class AnswerKeyError(OMRError):
    """Raised when standard answer keys cannot be parsed or fail validation."""
