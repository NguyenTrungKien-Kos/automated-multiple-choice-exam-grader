"""End-to-end single-sheet and fault-tolerant batch OMR processing pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from src.config import DEFAULT_CONFIG, OMRConfig
from src.core.bubble_reader import SheetMeasurements, read_sheet_bubbles
from src.core.grader import (
    AnswerKeyInput,
    GradeResult,
    _normalize_answer_keys,
    grade_sheet,
)
from src.core.orientation import correct_perspective_orientation
from src.core.perspective import detect_and_warp_sheet
from src.core.preprocessing import PipelineDebugArtifacts, preprocess_image
from src.core.visualizer import (
    DebugStepsBundle,
    build_debug_steps_bundle,
    draw_graded_sheet,
)
from src.exceptions import OMRError
from src.io.image_loader import InputSource, LoadedPage, load_pages
from src.templates.schema import OMRTemplate

SheetStatus = Literal["OK", "ERROR"]
BatchItemInput = Union[InputSource, Tuple[InputSource, str], LoadedPage]


@dataclass
class SheetResult:
    """Processing and grading outcome for a single sheet page."""

    source_name: str
    page_index: int = 0
    status: SheetStatus = "OK"
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    grade_result: Optional[GradeResult] = None
    measurements: Optional[SheetMeasurements] = None
    graded_image: Optional[np.ndarray] = None
    debug_steps: Optional[DebugStepsBundle] = None
    debug_artifacts: Optional[PipelineDebugArtifacts] = None
    warnings: List[str] = field(default_factory=list)
    blur_score: Optional[float] = None
    corner_strategy: Optional[str] = None
    rotation_applied_deg: Optional[int] = None
    processing_time_ms: float = 0.0

    @property
    def is_ok(self) -> bool:
        return self.status == "OK"


@dataclass
class BatchResult:
    """Aggregated outcome of processing a batch of images and/or multi-page PDFs."""

    results: List[SheetResult]
    total_files: int
    total_pages: int
    ok_count: int
    error_count: int
    total_time_ms: float

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[SheetResult]:
        return iter(self.results)

    def __getitem__(self, index: int) -> SheetResult:
        return self.results[index]


def _resolve_input_name(item: BatchItemInput, fallback_idx: int) -> str:
    if isinstance(item, LoadedPage):
        return item.source_name
    if isinstance(item, tuple) and len(item) == 2:
        return str(item[1])
    if isinstance(item, (str, Path)):
        return Path(item).name
    name = getattr(item, "name", None)
    if name:
        return str(name)
    return f"input_{fallback_idx + 1}"


def process_single_image(
    image_bgr: np.ndarray,
    source_name: str,
    page_index: int,
    template: OMRTemplate,
    answer_keys: AnswerKeyInput,
    config: Optional[OMRConfig] = None,
    *,
    strict_exam_code: bool = False,
    debug_artifacts: Optional[PipelineDebugArtifacts] = None,
) -> SheetResult:
    """Execute the full end-to-end OMR pipeline on a single BGR image."""
    t0 = time.perf_counter()
    cfg = config or DEFAULT_CONFIG
    artifacts = (
        debug_artifacts
        if debug_artifacts is not None
        else (PipelineDebugArtifacts() if cfg.collect_debug_images else None)
    )

    prep = preprocess_image(image_bgr, config=cfg, debug_artifacts=artifacts)
    persp = detect_and_warp_sheet(prep, template=template, config=cfg)
    orient = correct_perspective_orientation(
        persp,
        template=template,
        config=cfg,
        debug_artifacts=artifacts,
    )
    measurements = read_sheet_bubbles(
        orient.upright_bgr,
        template,
        config=cfg,
        debug_artifacts=artifacts,
    )
    grade_res = grade_sheet(
        measurements,
        answer_keys,
        template,
        cfg,
        strict_exam_code=strict_exam_code,
    )
    graded_img = draw_graded_sheet(
        orient.upright_bgr,
        template,
        measurements,
        grade_res,
        config=cfg,
        debug_artifacts=artifacts,
    )

    debug_bundle = (
        build_debug_steps_bundle(artifacts, max_dim=cfg.debug_step_max_dim)
        if artifacts is not None
        else None
    )

    combined_warnings = [*prep.warnings, *grade_res.warnings]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return SheetResult(
        source_name=source_name,
        page_index=page_index,
        status="OK",
        grade_result=grade_res,
        measurements=measurements,
        graded_image=graded_img,
        debug_steps=debug_bundle,
        debug_artifacts=artifacts,
        warnings=combined_warnings,
        blur_score=prep.blur_score,
        corner_strategy=persp.strategy_used,
        rotation_applied_deg=orient.rotation_applied_deg,
        processing_time_ms=elapsed_ms,
    )


def process_batch(
    inputs: Sequence[BatchItemInput],
    template: OMRTemplate,
    answer_keys: AnswerKeyInput,
    config: Optional[OMRConfig] = None,
    *,
    strict_exam_code: bool = False,
) -> BatchResult:
    """Process multiple images/PDFs while safely isolating per-page errors."""
    t_batch = time.perf_counter()
    cfg = config or DEFAULT_CONFIG

    # Validate template and answer keys upfront before scanning pages.
    template.validate()
    normalized_keys = _normalize_answer_keys(answer_keys, template)

    if (
        isinstance(inputs, (str, Path, bytes, bytearray, LoadedPage))
        or hasattr(inputs, "read")
    ):
        input_items: Sequence[BatchItemInput] = [inputs]  # type: ignore[list-item]
    else:
        input_items = inputs

    results: List[SheetResult] = []
    for idx, item in enumerate(input_items):
        fallback_name = _resolve_input_name(item, idx)
        try:
            if isinstance(item, LoadedPage):
                pages = [item]
            elif isinstance(item, tuple) and len(item) == 2:
                src, name = item
                pages = load_pages(src, source_name=str(name), config=cfg)
            else:
                pages = load_pages(item, config=cfg)
        except (OMRError, Exception) as exc:  # noqa: BLE001
            results.append(
                SheetResult(
                    source_name=fallback_name,
                    page_index=0,
                    status="ERROR",
                    error_message=str(exc),
                    error_type=type(exc).__name__,
                )
            )
            continue

        for page in pages:
            t_page = time.perf_counter()
            page_artifacts = PipelineDebugArtifacts() if cfg.collect_debug_images else None
            try:
                sheet_res = process_single_image(
                    page.image,
                    page.source_name,
                    page.page_index,
                    template,
                    normalized_keys,
                    cfg,
                    strict_exam_code=strict_exam_code,
                    debug_artifacts=page_artifacts,
                )
                results.append(sheet_res)
            except (OMRError, Exception) as exc:  # noqa: BLE001
                elapsed_ms = round((time.perf_counter() - t_page) * 1000.0, 2)
                debug_bundle = (
                    build_debug_steps_bundle(
                        page_artifacts, max_dim=cfg.debug_step_max_dim
                    )
                    if page_artifacts is not None
                    else None
                )
                results.append(
                    SheetResult(
                        source_name=page.source_name,
                        page_index=page.page_index,
                        status="ERROR",
                        error_message=str(exc),
                        error_type=type(exc).__name__,
                        debug_steps=debug_bundle,
                        debug_artifacts=page_artifacts,
                        processing_time_ms=elapsed_ms,
                    )
                )

    ok_count = sum(1 for r in results if r.status == "OK")
    error_count = len(results) - ok_count
    total_ms = round((time.perf_counter() - t_batch) * 1000.0, 2)

    return BatchResult(
        results=results,
        total_files=len(input_items),
        total_pages=len(results),
        ok_count=ok_count,
        error_count=error_count,
        total_time_ms=total_ms,
    )
