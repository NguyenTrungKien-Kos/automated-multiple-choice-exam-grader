"""Flexible OMR template schema, JSON serialization, and geometry validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from src.exceptions import TemplateMismatchError

CornerStrategy = Literal["hybrid_fiducial", "outer_frame", "auto"]
DigitOrientation = Literal["vertical_columns", "horizontal_rows"]

REQUIRED_CORNER_KEYS = ("TL", "TR", "BR", "BL")


def _rect_intersects(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> bool:
    """Return True if two (x, y, w, h) rectangles overlap with positive area."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _validate_unit_point(x: float, y: float, label: str) -> None:
    if not (0.0 < x < 1.0 and 0.0 < y < 1.0):
        raise TemplateMismatchError(
            f"{label} coordinates must lie strictly inside (0.0, 1.0): got ({x}, {y})."
        )


def _validate_bubble_spacing_and_bounds(
    centers: Sequence[Tuple[float, float]],
    col_spacing: float,
    row_spacing: float,
    bubble_radius: float,
    canonical_size: Tuple[int, int],
    border_rect: Optional[Tuple[float, float, float, float]],
    label: str,
) -> None:
    """Ensure bubbles do not overlap neighbors and stay within sheet/border bounds."""
    width, height = canonical_size
    radius_px = bubble_radius * width
    if col_spacing * width <= 2.0 * radius_px:
        raise TemplateMismatchError(f"{label} horizontal bubbles overlap.")
    if row_spacing * height <= 2.0 * radius_px:
        raise TemplateMismatchError(f"{label} vertical bubbles overlap.")

    rx = bubble_radius
    ry = bubble_radius * width / height
    for cx, cy in centers:
        if cx - rx <= 0.0 or cx + rx >= 1.0 or cy - ry <= 0.0 or cy + ry >= 1.0:
            raise TemplateMismatchError(f"{label} bubble at ({cx:.4f}, {cy:.4f}) out of bounds.")

    if border_rect is not None:
        _validate_unit_rect(border_rect, f"{label}.border_rect")
        bx, by, bw, bh = border_rect
        for cx, cy in centers:
            if (
                cx - rx < bx
                or cx + rx > bx + bw
                or cy - ry < by
                or cy + ry > by + bh
            ):
                raise TemplateMismatchError(
                    f"{label} bubble at ({cx:.4f}, {cy:.4f}) extends outside border_rect."
                )


def _validate_unit_rect(rect: Tuple[float, float, float, float], label: str) -> None:
    x, y, w, h = rect
    if w <= 0.0 or h <= 0.0:
        raise TemplateMismatchError(
            f"{label} must have positive width and height: got {rect}."
        )
    if x < 0.0 or y < 0.0 or (x + w) > 1.0 or (y + h) > 1.0:
        raise TemplateMismatchError(
            f"{label} exceeds normalized bounds [0.0, 1.0]: got {rect}."
        )


@dataclass
class CornerMarkerSpec:
    """Specification of the 4 corner fiducial markers and optional outer frame."""

    strategy: CornerStrategy = "hybrid_fiducial"
    marker_size_norm: float = 92.0 / 2480.0
    positions: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    outer_frame_rect: Tuple[float, float, float, float] = (
        80.0 / 2480.0,
        80.0 / 3508.0,
        2320.0 / 2480.0,
        3348.0 / 3508.0,
    )

    def validate(self, canonical_size: Tuple[int, int]) -> None:
        """Validate corner marker strategy, coordinates, and outer frame."""
        if self.strategy not in ("hybrid_fiducial", "outer_frame", "auto"):
            raise TemplateMismatchError(
                f"Unsupported corner strategy: {self.strategy!r}."
            )
        if self.marker_size_norm <= 0.0 or self.marker_size_norm >= 0.25:
            raise TemplateMismatchError(
                f"marker_size_norm must be in (0.0, 0.25): got {self.marker_size_norm}."
            )
        if set(self.positions.keys()) != set(REQUIRED_CORNER_KEYS):
            raise TemplateMismatchError(
                f"Corner positions must contain keys {REQUIRED_CORNER_KEYS}, "
                f"got {tuple(self.positions.keys())}."
            )

        width, height = canonical_size
        half_w = self.marker_size_norm / 2.0
        half_h = (self.marker_size_norm * width / height) / 2.0
        for key in REQUIRED_CORNER_KEYS:
            cx, cy = self.positions[key]
            _validate_unit_point(cx, cy, f"CornerMarkerSpec.positions[{key}]")
            if (
                cx - half_w <= 0.0
                or cx + half_w >= 1.0
                or cy - half_h <= 0.0
                or cy + half_h >= 1.0
            ):
                raise TemplateMismatchError(
                    f"Corner marker {key} extends outside sheet boundaries."
                )

        _validate_unit_rect(self.outer_frame_rect, "CornerMarkerSpec.outer_frame_rect")

    def marker_rects(
        self, canonical_size: Tuple[int, int]
    ) -> Dict[str, Tuple[float, float, float, float]]:
        """Return normalized (x, y, w, h) bounding boxes for the 4 corner markers."""
        width, height = canonical_size
        w_norm = self.marker_size_norm
        h_norm = self.marker_size_norm * width / height
        return {
            key: (cx - w_norm / 2.0, cy - h_norm / 2.0, w_norm, h_norm)
            for key, (cx, cy) in self.positions.items()
        }


@dataclass
class OrientationAnchorSpec:
    """Asymmetric visual anchor used to distinguish 0/90/180/270 deg rotations."""

    anchor_type: str = "tl_badge_and_top_bar"
    tl_badge_rect: Tuple[float, float, float, float] = (
        224.0 / 2480.0,
        118.0 / 3508.0,
        72.0 / 2480.0,
        80.0 / 3508.0,
    )
    top_bar_rect: Tuple[float, float, float, float] = (
        320.0 / 2480.0,
        126.0 / 3508.0,
        1840.0 / 2480.0,
        64.0 / 3508.0,
    )
    expected_corner: str = "TL"

    def validate(self) -> None:
        """Validate anchor rectangles and expected corner."""
        if self.expected_corner not in REQUIRED_CORNER_KEYS:
            raise TemplateMismatchError(
                f"OrientationAnchorSpec.expected_corner must be one of {REQUIRED_CORNER_KEYS}."
            )
        _validate_unit_rect(self.tl_badge_rect, "OrientationAnchorSpec.tl_badge_rect")
        _validate_unit_rect(self.top_bar_rect, "OrientationAnchorSpec.top_bar_rect")


@dataclass
class DigitGridBlock:
    """OMR digit grid block (e.g., 6-digit Student ID or 3-digit Exam Code)."""

    name: str
    num_digits: int
    origin_x: float
    origin_y: float
    col_spacing: float
    row_spacing: float
    bubble_radius: float
    digits: List[str] = field(
        default_factory=lambda: [str(d) for d in range(10)]
    )
    orientation: DigitOrientation = "vertical_columns"
    has_border: bool = True
    border_rect: Optional[Tuple[float, float, float, float]] = None

    def get_bubble_center_norm(self, digit_col: int, digit_row: int) -> Tuple[float, float]:
        """Return normalized (x, y) center for (digit_col, digit_row)."""
        if self.orientation == "vertical_columns":
            cx = self.origin_x + digit_col * self.col_spacing
            cy = self.origin_y + digit_row * self.row_spacing
        else:
            cx = self.origin_x + digit_row * self.col_spacing
            cy = self.origin_y + digit_col * self.row_spacing
        return cx, cy

    def get_bounding_rect_norm(
        self, canonical_size: Tuple[int, int]
    ) -> Tuple[float, float, float, float]:
        """Return normalized (x, y, w, h) bounding box covering border or bubbles."""
        if self.border_rect is not None:
            return self.border_rect
        width, height = canonical_size
        rx = self.bubble_radius
        ry = self.bubble_radius * width / height
        centers = [
            self.get_bubble_center_norm(c, r)
            for c in range(self.num_digits)
            for r in range(len(self.digits))
        ]
        xs = [c[0] for c in centers]
        ys = [c[1] for c in centers]
        x_min, x_max = min(xs) - rx, max(xs) + rx
        y_min, y_max = min(ys) - ry, max(ys) + ry
        return (x_min, y_min, x_max - x_min, y_max - y_min)

    def validate(self, canonical_size: Tuple[int, int]) -> None:
        """Validate digit grid geometry and bubble bounds."""
        if self.num_digits < 1:
            raise TemplateMismatchError(
                f"DigitGridBlock '{self.name}' num_digits must be >= 1."
            )
        if len(self.digits) < 2 or len(set(self.digits)) != len(self.digits):
            raise TemplateMismatchError(
                f"DigitGridBlock '{self.name}' digits must contain >= 2 unique labels."
            )
        if self.orientation not in ("vertical_columns", "horizontal_rows"):
            raise TemplateMismatchError(
                f"DigitGridBlock '{self.name}' invalid orientation: {self.orientation!r}."
            )
        if self.col_spacing <= 0.0 or self.row_spacing <= 0.0 or self.bubble_radius <= 0.0:
            raise TemplateMismatchError(
                f"DigitGridBlock '{self.name}' spacings and radius must be positive."
            )

        centers = [
            self.get_bubble_center_norm(c, r)
            for c in range(self.num_digits)
            for r in range(len(self.digits))
        ]
        _validate_bubble_spacing_and_bounds(
            centers=centers,
            col_spacing=self.col_spacing,
            row_spacing=self.row_spacing,
            bubble_radius=self.bubble_radius,
            canonical_size=canonical_size,
            border_rect=self.border_rect,
            label=f"DigitGridBlock '{self.name}'",
        )


@dataclass
class QuestionBlock:
    """Column/group of sequential multiple-choice questions."""

    block_id: str
    start_q: int
    end_q: int
    options: List[str]
    origin_x: float
    origin_y: float
    col_spacing: float
    row_spacing: float
    bubble_radius: float
    has_border: bool = True
    border_rect: Optional[Tuple[float, float, float, float]] = None

    @property
    def num_questions(self) -> int:
        """Number of questions contained in this block."""
        return self.end_q - self.start_q + 1

    def get_bubble_center_norm(self, q_offset: int, opt_idx: int) -> Tuple[float, float]:
        """Return normalized (x, y) center for question offset and option index."""
        cx = self.origin_x + opt_idx * self.col_spacing
        cy = self.origin_y + q_offset * self.row_spacing
        return cx, cy

    def get_bounding_rect_norm(
        self, canonical_size: Tuple[int, int]
    ) -> Tuple[float, float, float, float]:
        """Return normalized (x, y, w, h) bounding box covering border or bubbles."""
        if self.border_rect is not None:
            return self.border_rect
        width, height = canonical_size
        rx = self.bubble_radius
        ry = self.bubble_radius * width / height
        centers = [
            self.get_bubble_center_norm(q_off, opt_i)
            for q_off in range(self.num_questions)
            for opt_i in range(len(self.options))
        ]
        xs = [c[0] for c in centers]
        ys = [c[1] for c in centers]
        x_min, x_max = min(xs) - rx, max(xs) + rx
        y_min, y_max = min(ys) - ry, max(ys) + ry
        return (x_min, y_min, x_max - x_min, y_max - y_min)

    def validate(self, canonical_size: Tuple[int, int]) -> None:
        """Validate question range, option labels, and bubble geometry."""
        if self.start_q < 1 or self.end_q < self.start_q:
            raise TemplateMismatchError(
                f"QuestionBlock '{self.block_id}' invalid range {self.start_q}..{self.end_q}."
            )
        if len(self.options) < 2 or len(set(self.options)) != len(self.options):
            raise TemplateMismatchError(
                f"QuestionBlock '{self.block_id}' options must have >= 2 unique labels."
            )
        if self.col_spacing <= 0.0 or self.row_spacing <= 0.0 or self.bubble_radius <= 0.0:
            raise TemplateMismatchError(
                f"QuestionBlock '{self.block_id}' spacings and radius must be positive."
            )

        centers = [
            self.get_bubble_center_norm(q_off, opt_i)
            for q_off in range(self.num_questions)
            for opt_i in range(len(self.options))
        ]
        _validate_bubble_spacing_and_bounds(
            centers=centers,
            col_spacing=self.col_spacing,
            row_spacing=self.row_spacing,
            bubble_radius=self.bubble_radius,
            canonical_size=canonical_size,
            border_rect=self.border_rect,
            label=f"QuestionBlock '{self.block_id}'",
        )


@dataclass
class OMRTemplate:
    """Complete geometric specification of an OMR answer sheet."""

    template_id: str
    name: str
    canonical_size: Tuple[int, int]
    corner_spec: CornerMarkerSpec
    orientation_spec: OrientationAnchorSpec
    student_id_block: DigitGridBlock
    exam_code_block: DigitGridBlock
    question_blocks: List[QuestionBlock]
    question_type_summary: str
    version: str = "1.0"

    @property
    def canonical_width(self) -> int:
        return self.canonical_size[0]

    @property
    def canonical_height(self) -> int:
        return self.canonical_size[1]

    @property
    def total_questions(self) -> int:
        """Total number of questions defined across all blocks."""
        return sum(block.num_questions for block in self.question_blocks)

    @property
    def options(self) -> List[str]:
        """Primary list of option labels from the first question block."""
        return list(self.question_blocks[0].options) if self.question_blocks else []

    def norm_to_px_point(self, x_norm: float, y_norm: float) -> Tuple[int, int]:
        """Convert normalized (x, y) coordinates to canonical pixel coordinates."""
        return (
            round(x_norm * self.canonical_width),
            round(y_norm * self.canonical_height),
        )

    def norm_to_px_rect(
        self, rect: Tuple[float, float, float, float]
    ) -> Tuple[int, int, int, int]:
        """Convert normalized (x, y, w, h) rectangle to canonical pixels."""
        x, y, w, h = rect
        return (
            round(x * self.canonical_width),
            round(y * self.canonical_height),
            round(w * self.canonical_width),
            round(h * self.canonical_height),
        )

    def norm_to_px_radius(self, radius_norm: float) -> int:
        """Convert normalized radius (relative to canonical_width) to pixels."""
        return max(1, round(radius_norm * self.canonical_width))

    def get_corner_points_px(self) -> Dict[str, Tuple[float, float]]:
        """Return canonical (x, y) pixel centers of the 4 corner fiducial markers."""
        return {
            key: (
                cx * self.canonical_width,
                cy * self.canonical_height,
            )
            for key, (cx, cy) in self.corner_spec.positions.items()
        }

    def get_digit_grid_centers_px(
        self, block: DigitGridBlock
    ) -> List[List[Tuple[int, int]]]:
        """Return [digit_col][digit_row] -> (cx, cy) pixel centers."""
        return [
            [
                self.norm_to_px_point(*block.get_bubble_center_norm(col_i, row_i))
                for row_i in range(len(block.digits))
            ]
            for col_i in range(block.num_digits)
        ]

    def get_question_centers_px(
        self,
    ) -> Dict[int, List[Tuple[str, Tuple[int, int], int]]]:
        """Return {question_number: [(option_label, (cx, cy), radius_px), ...]}."""
        mapping: Dict[int, List[Tuple[str, Tuple[int, int], int]]] = {}
        for block in self.question_blocks:
            r_px = self.norm_to_px_radius(block.bubble_radius)
            for q_off in range(block.num_questions):
                q_num = block.start_q + q_off
                mapping[q_num] = [
                    (
                        opt_label,
                        self.norm_to_px_point(*block.get_bubble_center_norm(q_off, opt_i)),
                        r_px,
                    )
                    for opt_i, opt_label in enumerate(block.options)
                ]
        return mapping

    def validate(self) -> None:
        """Run full structural, question-numbering, and non-overlap geometry checks."""
        if not self.template_id.strip() or not self.name.strip():
            raise TemplateMismatchError("template_id and name must be non-empty.")

        width, height = self.canonical_size
        if width < 200 or height < 200:
            raise TemplateMismatchError(
                f"canonical_size must be at least (200, 200): got {self.canonical_size}."
            )

        self.corner_spec.validate(self.canonical_size)
        self.orientation_spec.validate()
        self.student_id_block.validate(self.canonical_size)
        self.exam_code_block.validate(self.canonical_size)

        if not self.question_blocks:
            raise TemplateMismatchError("OMRTemplate must define at least one QuestionBlock.")

        seen_questions: set[int] = set()
        for block in self.question_blocks:
            block.validate(self.canonical_size)
            for q_num in range(block.start_q, block.end_q + 1):
                if q_num in seen_questions:
                    raise TemplateMismatchError(
                        f"Duplicate question number {q_num} in block '{block.block_id}'."
                    )
                seen_questions.add(q_num)

        expected = set(range(1, len(seen_questions) + 1))
        if seen_questions != expected:
            missing = sorted(expected - seen_questions)
            raise TemplateMismatchError(
                f"Question numbers must be contiguous starting from 1. Missing: {missing}."
            )

        # Verify no overlap between corners, orientation anchors, digit grids, and question blocks
        regions: List[Tuple[str, Tuple[float, float, float, float]]] = []
        for key, rect in self.corner_spec.marker_rects(self.canonical_size).items():
            regions.append((f"corner:{key}", rect))
        regions.append(("anchor:tl_badge", self.orientation_spec.tl_badge_rect))
        regions.append(("anchor:top_bar", self.orientation_spec.top_bar_rect))
        regions.append(
            (
                f"digit:{self.student_id_block.name}",
                self.student_id_block.get_bounding_rect_norm(self.canonical_size),
            )
        )
        regions.append(
            (
                f"digit:{self.exam_code_block.name}",
                self.exam_code_block.get_bounding_rect_norm(self.canonical_size),
            )
        )
        for block in self.question_blocks:
            regions.append(
                (
                    f"question_block:{block.block_id}",
                    block.get_bounding_rect_norm(self.canonical_size),
                )
            )

        for idx_a in range(len(regions)):
            name_a, rect_a = regions[idx_a]
            for idx_b in range(idx_a + 1, len(regions)):
                name_b, rect_b = regions[idx_b]
                if _rect_intersects(rect_a, rect_b):
                    raise TemplateMismatchError(
                        f"Overlapping template regions detected: '{name_a}' and '{name_b}'."
                    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize template into a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OMRTemplate":
        """Deserialize an OMRTemplate from a dictionary and validate it."""
        try:
            corner_raw = data["corner_spec"]
            corner_spec = CornerMarkerSpec(
                strategy=corner_raw.get("strategy", "hybrid_fiducial"),
                marker_size_norm=float(corner_raw["marker_size_norm"]),
                positions={
                    k: (float(v[0]), float(v[1]))
                    for k, v in corner_raw["positions"].items()
                },
                outer_frame_rect=tuple(float(x) for x in corner_raw["outer_frame_rect"]),  # type: ignore[arg-type]
            )

            orient_raw = data["orientation_spec"]
            orientation_spec = OrientationAnchorSpec(
                anchor_type=orient_raw.get("anchor_type", "tl_badge_and_top_bar"),
                tl_badge_rect=tuple(float(x) for x in orient_raw["tl_badge_rect"]),  # type: ignore[arg-type]
                top_bar_rect=tuple(float(x) for x in orient_raw["top_bar_rect"]),  # type: ignore[arg-type]
                expected_corner=orient_raw.get("expected_corner", "TL"),
            )

            student_id_block = _digit_block_from_dict(data["student_id_block"])
            exam_code_block = _digit_block_from_dict(data["exam_code_block"])
            question_blocks = [
                _question_block_from_dict(qb) for qb in data["question_blocks"]
            ]

            size_raw = data["canonical_size"]
            template = cls(
                template_id=str(data["template_id"]),
                name=str(data["name"]),
                canonical_size=(int(size_raw[0]), int(size_raw[1])),
                corner_spec=corner_spec,
                orientation_spec=orientation_spec,
                student_id_block=student_id_block,
                exam_code_block=exam_code_block,
                question_blocks=question_blocks,
                question_type_summary=str(data["question_type_summary"]),
                version=str(data.get("version", "1.0")),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise TemplateMismatchError(
                "Failed to parse OMRTemplate JSON structure.", details=str(exc)
            ) from exc

        template.validate()
        return template


def _digit_block_from_dict(raw: Dict[str, Any]) -> DigitGridBlock:
    border = raw.get("border_rect")
    return DigitGridBlock(
        name=str(raw["name"]),
        num_digits=int(raw["num_digits"]),
        origin_x=float(raw["origin_x"]),
        origin_y=float(raw["origin_y"]),
        col_spacing=float(raw["col_spacing"]),
        row_spacing=float(raw["row_spacing"]),
        bubble_radius=float(raw["bubble_radius"]),
        digits=[str(d) for d in raw.get("digits", [str(i) for i in range(10)])],
        orientation=raw.get("orientation", "vertical_columns"),
        has_border=bool(raw.get("has_border", True)),
        border_rect=tuple(float(x) for x in border) if border is not None else None,  # type: ignore[arg-type]
    )


def _question_block_from_dict(raw: Dict[str, Any]) -> QuestionBlock:
    border = raw.get("border_rect")
    return QuestionBlock(
        block_id=str(raw["block_id"]),
        start_q=int(raw["start_q"]),
        end_q=int(raw["end_q"]),
        options=[str(o) for o in raw["options"]],
        origin_x=float(raw["origin_x"]),
        origin_y=float(raw["origin_y"]),
        col_spacing=float(raw["col_spacing"]),
        row_spacing=float(raw["row_spacing"]),
        bubble_radius=float(raw["bubble_radius"]),
        has_border=bool(raw.get("has_border", True)),
        border_rect=tuple(float(x) for x in border) if border is not None else None,  # type: ignore[arg-type]
    )


def save_template_json(template: OMRTemplate, path: Union[str, Path]) -> Path:
    """Validate and save an OMRTemplate to a UTF-8 JSON file."""
    template.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(template.to_dict(), fh, ensure_ascii=False, indent=2)
    return target


def load_template_json(path: Union[str, Path]) -> OMRTemplate:
    """Load and validate an OMRTemplate from a JSON file path."""
    source = Path(path)
    if not source.is_file():
        raise TemplateMismatchError(f"Template JSON file not found: {source}")
    try:
        raw_text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise TemplateMismatchError(
            f"Unable to read template JSON file: {source}", details=str(exc)
        ) from exc
    return load_template_json_str(raw_text)


def load_template_json_str(json_text: Union[str, bytes]) -> OMRTemplate:
    """Parse and validate an OMRTemplate from a JSON string or bytes."""
    try:
        text = json_text.decode("utf-8") if isinstance(json_text, bytes) else json_text
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemplateMismatchError(
            "Invalid JSON content for OMRTemplate.", details=str(exc)
        ) from exc
    if not isinstance(data, dict):
        raise TemplateMismatchError("OMRTemplate JSON root must be an object.")
    return OMRTemplate.from_dict(data)
