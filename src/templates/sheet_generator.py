"""OMR answer sheet generator producing 1:1 aligned PDF (ReportLab) and PNG (Pillow) sheets."""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

from src.templates.presets import build_preset_template
from src.templates.schema import DigitGridBlock, OMRTemplate, _rect_intersects

RGBColor = Tuple[int, int, int]

COLOR_BLACK: RGBColor = (0, 0, 0)
COLOR_HEADER_DARK: RGBColor = (20, 24, 33)
COLOR_DARK_GRAY: RGBColor = (55, 65, 81)
COLOR_BUBBLE_TEXT: RGBColor = (182, 182, 182)
COLOR_LIGHT_FILL: RGBColor = (241, 245, 249)
COLOR_SUBTLE_LINE: RGBColor = (203, 213, 225)
COLOR_WHITE: RGBColor = (255, 255, 255)


@lru_cache(maxsize=1)
def _resolve_font_paths() -> Tuple[Path, Path]:
    """Locate bundled DejaVuSans Regular and Bold TTF fonts for full Vietnamese support."""
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular = ttf_dir / "DejaVuSans.ttf"
    bold = ttf_dir / "DejaVuSans-Bold.ttf"
    if regular.is_file() and bold.is_file():
        return regular, bold
    raise FileNotFoundError(
        f"Expected DejaVuSans fonts in {ttf_dir}, but could not locate them."
    )


@lru_cache(maxsize=1)
def _ensure_reportlab_fonts() -> Tuple[str, str]:
    """Register DejaVuSans Regular and Bold with ReportLab once."""
    regular_path, bold_path = _resolve_font_paths()
    if "DejaVuSans" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVuSans", str(regular_path)))
    if "DejaVuSans-Bold" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold_path)))
    return "DejaVuSans", "DejaVuSans-Bold"


class _SheetBackend(ABC):
    """Abstract drawing backend mapping canonical pixel coordinates to PNG or PDF."""

    def __init__(self, canonical_width: int, canonical_height: int) -> None:
        self.cw = float(canonical_width)
        self.ch = float(canonical_height)

    @abstractmethod
    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        stroke_color: Optional[RGBColor] = COLOR_BLACK,
        stroke_px: float = 2.0,
        fill_color: Optional[RGBColor] = None,
    ) -> None:
        """Draw a rectangle in canonical pixel coordinates (top-left origin)."""

    @abstractmethod
    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        stroke_color: Optional[RGBColor] = COLOR_BLACK,
        stroke_px: float = 2.0,
        fill_color: Optional[RGBColor] = None,
    ) -> None:
        """Draw a circle in canonical pixel coordinates."""

    @abstractmethod
    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: RGBColor = COLOR_BLACK,
        stroke_px: float = 2.0,
    ) -> None:
        """Draw a line segment in canonical pixel coordinates."""

    @abstractmethod
    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size_px: float,
        color: RGBColor = COLOR_BLACK,
        bold: bool = False,
        align: str = "center",
    ) -> None:
        """Draw vertically centered text at (x, y) with horizontal align left/center/right."""


class _PngBackend(_SheetBackend):
    """Pillow drawing backend targeting canonical PNG pixel resolution."""

    def __init__(self, canonical_width: int, canonical_height: int) -> None:
        super().__init__(canonical_width, canonical_height)
        self.image = Image.new("RGB", (canonical_width, canonical_height), COLOR_WHITE)
        self.draw = ImageDraw.Draw(self.image)
        regular_path, bold_path = _resolve_font_paths()
        self._font_paths = {False: str(regular_path), True: str(bold_path)}
        self._font_cache: Dict[Tuple[bool, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, bold: bool, size_px: float) -> ImageFont.FreeTypeFont:
        key = (bold, max(8, round(size_px)))
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(self._font_paths[key[0]], key[1])
        return self._font_cache[key]

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        stroke_color: Optional[RGBColor] = COLOR_BLACK,
        stroke_px: float = 2.0,
        fill_color: Optional[RGBColor] = None,
    ) -> None:
        box = [round(x), round(y), round(x + w), round(y + h)]
        width = max(1, round(stroke_px)) if stroke_color is not None else 0
        self.draw.rectangle(box, fill=fill_color, outline=stroke_color, width=width)

    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        stroke_color: Optional[RGBColor] = COLOR_BLACK,
        stroke_px: float = 2.0,
        fill_color: Optional[RGBColor] = None,
    ) -> None:
        box = [round(cx - r), round(cy - r), round(cx + r), round(cy + r)]
        width = max(1, round(stroke_px)) if stroke_color is not None else 0
        self.draw.ellipse(box, fill=fill_color, outline=stroke_color, width=width)

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: RGBColor = COLOR_BLACK,
        stroke_px: float = 2.0,
    ) -> None:
        self.draw.line(
            [(round(x1), round(y1)), (round(x2), round(y2))],
            fill=color,
            width=max(1, round(stroke_px)),
        )

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size_px: float,
        color: RGBColor = COLOR_BLACK,
        bold: bool = False,
        align: str = "center",
    ) -> None:
        anchor_map = {"left": "lm", "center": "mm", "right": "rm"}
        font = self._get_font(bold, size_px)
        self.draw.text(
            (round(x), round(y)),
            text,
            font=font,
            fill=color,
            anchor=anchor_map.get(align, "mm"),
        )


class _PdfBackend(_SheetBackend):
    """ReportLab drawing backend mapping canonical coordinates to A4 points."""

    def __init__(
        self,
        canonical_width: int,
        canonical_height: int,
        pdf_buffer: Union[str, Path, io.BytesIO],
    ) -> None:
        super().__init__(canonical_width, canonical_height)
        self.page_w, self.page_h = A4
        self.sx = self.page_w / self.cw
        self.sy = self.page_h / self.ch
        target = str(pdf_buffer) if isinstance(pdf_buffer, Path) else pdf_buffer
        self.canvas = rl_canvas.Canvas(target, pagesize=A4)
        self._font_regular, self._font_bold = _ensure_reportlab_fonts()

    def _pt_x(self, x: float) -> float:
        return x * self.sx

    def _pt_y(self, y: float) -> float:
        return self.page_h - y * self.sy

    @staticmethod
    def _rgb01(color: RGBColor) -> Tuple[float, float, float]:
        return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        stroke_color: Optional[RGBColor] = COLOR_BLACK,
        stroke_px: float = 2.0,
        fill_color: Optional[RGBColor] = None,
    ) -> None:
        c = self.canvas
        c.saveState()
        do_stroke = 1 if stroke_color is not None else 0
        do_fill = 1 if fill_color is not None else 0
        if stroke_color is not None:
            c.setStrokeColorRGB(*self._rgb01(stroke_color))
            c.setLineWidth(max(0.25, stroke_px * self.sx))
        if fill_color is not None:
            c.setFillColorRGB(*self._rgb01(fill_color))
        c.rect(
            self._pt_x(x),
            self._pt_y(y + h),
            w * self.sx,
            h * self.sy,
            stroke=do_stroke,
            fill=do_fill,
        )
        c.restoreState()

    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        stroke_color: Optional[RGBColor] = COLOR_BLACK,
        stroke_px: float = 2.0,
        fill_color: Optional[RGBColor] = None,
    ) -> None:
        c = self.canvas
        c.saveState()
        do_stroke = 1 if stroke_color is not None else 0
        do_fill = 1 if fill_color is not None else 0
        if stroke_color is not None:
            c.setStrokeColorRGB(*self._rgb01(stroke_color))
            c.setLineWidth(max(0.25, stroke_px * self.sx))
        if fill_color is not None:
            c.setFillColorRGB(*self._rgb01(fill_color))
        c.circle(
            self._pt_x(cx),
            self._pt_y(cy),
            r * self.sx,
            stroke=do_stroke,
            fill=do_fill,
        )
        c.restoreState()

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: RGBColor = COLOR_BLACK,
        stroke_px: float = 2.0,
    ) -> None:
        c = self.canvas
        c.saveState()
        c.setStrokeColorRGB(*self._rgb01(color))
        c.setLineWidth(max(0.25, stroke_px * self.sx))
        c.line(self._pt_x(x1), self._pt_y(y1), self._pt_x(x2), self._pt_y(y2))
        c.restoreState()

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size_px: float,
        color: RGBColor = COLOR_BLACK,
        bold: bool = False,
        align: str = "center",
    ) -> None:
        c = self.canvas
        c.saveState()
        font_name = self._font_bold if bold else self._font_regular
        font_pt = max(4.0, size_px * self.sx)
        c.setFont(font_name, font_pt)
        c.setFillColorRGB(*self._rgb01(color))
        tx = self._pt_x(x)
        ty = self._pt_y(y) - font_pt * 0.34
        if align == "left":
            c.drawString(tx, ty, text)
        elif align == "right":
            c.drawRightString(tx, ty, text)
        else:
            c.drawCentredString(tx, ty, text)
        c.restoreState()


def _draw_corner_fiducials_and_frame(
    backend: _SheetBackend, template: OMRTemplate
) -> None:
    """Draw the outer rectangular frame and 4 concentric black-white-black fiducials."""
    w, h = template.canonical_size
    fx, fy, fw, fh = template.corner_spec.outer_frame_rect
    backend.draw_rect(
        fx * w,
        fy * h,
        fw * w,
        fh * h,
        stroke_color=COLOR_BLACK,
        stroke_px=4.0,
        fill_color=None,
    )

    marker_size = template.corner_spec.marker_size_norm * w
    for cx, cy in template.get_corner_points_px().values():
        # Concentric black -> white -> black squares for robust RETR_TREE hierarchy detection
        for ratio, color in ((1.0, COLOR_BLACK), (0.65, COLOR_WHITE), (0.34, COLOR_BLACK)):
            side = marker_size * ratio
            backend.draw_rect(
                cx - side / 2.0,
                cy - side / 2.0,
                side,
                side,
                stroke_color=None,
                fill_color=color,
            )


def _draw_orientation_anchors(backend: _SheetBackend, template: OMRTemplate) -> None:
    """Draw the TL asymmetric marker and top calibration bar."""
    w, h = template.canonical_size
    bx, by, bw, bh = template.orientation_spec.tl_badge_rect
    px, py, pw, ph = bx * w, by * h, bw * w, bh * h
    backend.draw_rect(px, py, pw, ph, stroke_color=None, fill_color=COLOR_BLACK)
    # Small white inner notch at bottom-right of TL badge for crisp structural contrast
    backend.draw_rect(
        px + pw * 0.22,
        py + ph * 0.22,
        pw * 0.56,
        ph * 0.16,
        stroke_color=None,
        fill_color=COLOR_WHITE,
    )

    tx, ty, tw, th = template.orientation_spec.top_bar_rect
    rx, ry, rw, rh = tx * w, ty * h, tw * w, th * h
    backend.draw_rect(rx, ry, rw, rh, stroke_color=None, fill_color=COLOR_HEADER_DARK)
    backend.draw_text(
        rx + rw * 0.5,
        ry + rh * 0.5,
        f"PHIẾU TRẢ LỜI TRẮC NGHIỆM (OMR)  •  {template.total_questions} CÂU",
        size_px=rh * 0.44,
        color=COLOR_WHITE,
        bold=True,
        align="center",
    )


def _draw_header_info_and_instructions(
    backend: _SheetBackend, template: OMRTemplate
) -> None:
    """Draw decorative candidate info and fill instructions if left header area is free."""
    w, h = template.canonical_size
    occupied_norm = [
        template.student_id_block.get_bounding_rect_norm(template.canonical_size),
        template.exam_code_block.get_bounding_rect_norm(template.canonical_size),
        *[
            qb.get_bounding_rect_norm(template.canonical_size)
            for qb in template.question_blocks
        ],
    ]

    info_norm = (140.0 / w, 240.0 / h, 1040.0 / w, 520.0 / h)
    if not any(_rect_intersects(info_norm, occ) for occ in occupied_norm):
        ix, iy, iw, ih = info_norm[0] * w, info_norm[1] * h, info_norm[2] * w, info_norm[3] * h
        backend.draw_rect(ix, iy, iw, ih, stroke_color=COLOR_BLACK, stroke_px=3.0)
        band_h = 64.0
        backend.draw_rect(ix, iy, iw, band_h, stroke_color=COLOR_BLACK, stroke_px=2.0, fill_color=COLOR_LIGHT_FILL)
        backend.draw_text(
            ix + iw * 0.5,
            iy + band_h * 0.5,
            "THÔNG TIN THÍ SINH",
            size_px=30.0,
            color=COLOR_HEADER_DARK,
            bold=True,
            align="center",
        )

        fields = [
            "Họ và tên:",
            "Lớp / Phòng thi:",
            "Môn thi:",
            "Ngày thi:  ..... / ..... / 20.....",
        ]
        line_y = iy + 135.0
        line_step = 95.0
        for label in fields:
            backend.draw_text(
                ix + 28.0,
                line_y,
                label,
                size_px=28.0,
                color=COLOR_DARK_GRAY,
                bold=True,
                align="left",
            )
            if "Ngày thi" in label:
                backend.draw_text(
                    ix + 580.0,
                    line_y,
                    "Chữ ký:",
                    size_px=28.0,
                    color=COLOR_DARK_GRAY,
                    bold=True,
                    align="left",
                )
                backend.draw_line(
                    ix + 715.0,
                    line_y + 14.0,
                    ix + iw - 28.0,
                    line_y + 14.0,
                    color=COLOR_SUBTLE_LINE,
                    stroke_px=2.0,
                )
            else:
                label_end_x = ix + (285.0 if "Phòng" in label else 210.0)
                backend.draw_line(
                    label_end_x,
                    line_y + 14.0,
                    ix + iw - 28.0,
                    line_y + 14.0,
                    color=COLOR_SUBTLE_LINE,
                    stroke_px=2.0,
                )
            line_y += line_step

    guide_norm = (140.0 / w, 790.0 / h, 1040.0 / w, 270.0 / h)
    if not any(_rect_intersects(guide_norm, occ) for occ in occupied_norm):
        gx, gy, gw, gh = guide_norm[0] * w, guide_norm[1] * h, guide_norm[2] * w, guide_norm[3] * h
        backend.draw_rect(gx, gy, gw, gh, stroke_color=COLOR_BLACK, stroke_px=3.0)
        backend.draw_text(
            gx + 28.0,
            gy + 42.0,
            "HƯỚNG DẪN TÔ ĐÁP ÁN",
            size_px=27.0,
            color=COLOR_HEADER_DARK,
            bold=True,
            align="left",
        )
        backend.draw_text(
            gx + 28.0,
            gy + 95.0,
            "• Tô kín và đậm toàn bộ ô tròn bằng bút chì 2B trở lên hoặc bút bi tối màu.",
            size_px=22.0,
            color=COLOR_DARK_GRAY,
            align="left",
        )
        backend.draw_text(
            gx + 28.0,
            gy + 140.0,
            "• Nếu tẩy sai, hãy tẩy thật sạch trước khi tô lại. Không tô 2 ô cùng một câu.",
            size_px=22.0,
            color=COLOR_DARK_GRAY,
            align="left",
        )

        # Compact visual legend (small 14 px circles inside instruction box)
        demo_y = gy + 210.0
        backend.draw_circle(gx + 54.0, demo_y, 14.0, stroke_color=COLOR_BLACK, stroke_px=2.0, fill_color=COLOR_BLACK)
        backend.draw_text(gx + 82.0, demo_y, "Đúng", size_px=22.0, color=COLOR_DARK_GRAY, bold=True, align="left")

        backend.draw_circle(gx + 260.0, demo_y, 14.0, stroke_color=COLOR_BLACK, stroke_px=2.0)
        backend.draw_line(gx + 248.0, demo_y - 12.0, gx + 272.0, demo_y + 12.0, color=COLOR_BLACK, stroke_px=2.5)
        backend.draw_line(gx + 248.0, demo_y + 12.0, gx + 272.0, demo_y - 12.0, color=COLOR_BLACK, stroke_px=2.5)
        backend.draw_text(gx + 288.0, demo_y, "Sai (gạch chéo)", size_px=22.0, color=COLOR_DARK_GRAY, align="left")

        backend.draw_circle(gx + 540.0, demo_y, 14.0, stroke_color=COLOR_BLACK, stroke_px=2.0)
        backend.draw_circle(gx + 540.0, demo_y, 6.0, stroke_color=None, fill_color=COLOR_DARK_GRAY)
        backend.draw_text(gx + 568.0, demo_y, "Sai (tô quá nhỏ/nhạt)", size_px=22.0, color=COLOR_DARK_GRAY, align="left")


def _draw_digit_grid_block(
    backend: _SheetBackend,
    template: OMRTemplate,
    block: DigitGridBlock,
    title: str,
) -> None:
    """Draw a digit grid block (SBD or Exam Code) with write-in boxes and OMR bubbles."""
    w, h = template.canonical_size
    bx, by, bw, bh = block.get_bounding_rect_norm(template.canonical_size)
    rx, ry, rw, rh = bx * w, by * h, bw * w, bh * h

    if block.has_border:
        backend.draw_rect(rx, ry, rw, rh, stroke_color=COLOR_BLACK, stroke_px=3.0)
        band_h = 56.0
        backend.draw_rect(rx, ry, rw, band_h, stroke_color=COLOR_BLACK, stroke_px=2.0, fill_color=COLOR_LIGHT_FILL)
        backend.draw_text(
            rx + rw * 0.5,
            ry + band_h * 0.5,
            title,
            size_px=28.0,
            color=COLOR_HEADER_DARK,
            bold=True,
            align="center",
        )

    centers = template.get_digit_grid_centers_px(block)
    r_px = float(template.norm_to_px_radius(block.bubble_radius))
    write_box_size = min(r_px * 2.25, block.col_spacing * w * 0.82)
    write_box_y = ry + 72.0

    # Write-in squares above each column
    for col_i in range(block.num_digits):
        col_cx = centers[col_i][0][0]
        backend.draw_rect(
            col_cx - write_box_size / 2.0,
            write_box_y,
            write_box_size,
            write_box_size,
            stroke_color=COLOR_DARK_GRAY,
            stroke_px=2.0,
        )

    # Row labels (0..9) on the left of the first column
    first_col_x = centers[0][0][0]
    row_label_x = max(rx + 28.0, first_col_x - r_px - 32.0)
    for row_i, digit_label in enumerate(block.digits):
        row_cy = centers[0][row_i][1]
        backend.draw_text(
            row_label_x,
            row_cy,
            digit_label,
            size_px=r_px * 1.05,
            color=COLOR_DARK_GRAY,
            bold=True,
            align="center",
        )

    # OMR bubbles with light-gray thin digit labels inside
    for col_i in range(block.num_digits):
        for row_i, digit_label in enumerate(block.digits):
            cx, cy = centers[col_i][row_i]
            backend.draw_circle(
                cx,
                cy,
                r_px,
                stroke_color=COLOR_BLACK,
                stroke_px=3.0,
                fill_color=COLOR_WHITE,
            )
            backend.draw_text(
                cx,
                cy,
                digit_label,
                size_px=r_px * 0.88,
                color=COLOR_BUBBLE_TEXT,
                bold=False,
                align="center",
            )


def _draw_question_blocks(backend: _SheetBackend, template: OMRTemplate) -> None:
    """Draw all question blocks with column headers, question numbers, and bubbles."""
    w, h = template.canonical_size
    q_centers = template.get_question_centers_px()

    for block in template.question_blocks:
        bx, by, bw, bh = block.get_bounding_rect_norm(template.canonical_size)
        rx, ry, rw, rh = bx * w, by * h, bw * w, bh * h
        r_px = float(template.norm_to_px_radius(block.bubble_radius))

        if block.has_border:
            backend.draw_rect(rx, ry, rw, rh, stroke_color=COLOR_BLACK, stroke_px=3.0)
            header_h = 68.0
            backend.draw_rect(
                rx,
                ry,
                rw,
                header_h,
                stroke_color=COLOR_BLACK,
                stroke_px=2.0,
                fill_color=COLOR_LIGHT_FILL,
            )
            backend.draw_text(
                rx + 72.0,
                ry + header_h * 0.5,
                "Câu",
                size_px=26.0,
                color=COLOR_HEADER_DARK,
                bold=True,
                align="center",
            )
            first_q_bubbles = q_centers[block.start_q]
            for opt_label, (cx, _), _ in first_q_bubbles:
                backend.draw_text(
                    cx,
                    ry + header_h * 0.5,
                    opt_label,
                    size_px=28.0,
                    color=COLOR_HEADER_DARK,
                    bold=True,
                    align="center",
                )

        for q_num in range(block.start_q, block.end_q + 1):
            bubbles = q_centers[q_num]
            row_y = bubbles[0][1][1]
            # Subtle 5-question divider line for visual readability (kept thin and outside bubbles)
            if (q_num - block.start_q) > 0 and (q_num - 1) % 5 == 0:
                sep_y = row_y - (block.row_spacing * h) * 0.5
                backend.draw_line(
                    rx + 14.0,
                    sep_y,
                    rx + rw - 14.0,
                    sep_y,
                    color=COLOR_SUBTLE_LINE,
                    stroke_px=1.5,
                )

            backend.draw_text(
                rx + 72.0,
                row_y,
                f"{q_num:02d}",
                size_px=max(24.0, r_px * 1.05),
                color=COLOR_HEADER_DARK,
                bold=True,
                align="center",
            )

            for opt_label, (cx, cy), bubble_r in bubbles:
                backend.draw_circle(
                    cx,
                    cy,
                    float(bubble_r),
                    stroke_color=COLOR_BLACK,
                    stroke_px=3.0,
                    fill_color=COLOR_WHITE,
                )
                backend.draw_text(
                    cx,
                    cy,
                    opt_label,
                    size_px=bubble_r * 0.88,
                    color=COLOR_BUBBLE_TEXT,
                    bold=False,
                    align="center",
                )


def _render_template(backend: _SheetBackend, template: OMRTemplate) -> None:
    """Render an entire OMRTemplate onto the supplied drawing backend."""
    template.validate()
    _draw_corner_fiducials_and_frame(backend, template)
    _draw_orientation_anchors(backend, template)
    _draw_header_info_and_instructions(backend, template)
    _draw_digit_grid_block(backend, template, template.student_id_block, "SỐ BÁO DANH")
    _draw_digit_grid_block(backend, template, template.exam_code_block, "MÃ ĐỀ")
    _draw_question_blocks(backend, template)


def render_sheet_png_image(template: OMRTemplate) -> Image.Image:
    """Render an OMRTemplate to an RGB Pillow Image at canonical resolution."""
    backend = _PngBackend(*template.canonical_size)
    _render_template(backend, template)
    return backend.image


def render_sheet_bgr(template: OMRTemplate) -> np.ndarray:
    """Render an OMRTemplate to an OpenCV BGR numpy array at canonical resolution."""
    rgb = np.asarray(render_sheet_png_image(template))
    return rgb[:, :, ::-1].copy()


def generate_sheet_bytes_png(template: OMRTemplate) -> bytes:
    """Render an OMRTemplate to 300-DPI PNG bytes."""
    image = render_sheet_png_image(template)
    buf = io.BytesIO()
    image.save(buf, format="PNG", dpi=(300, 300))
    return buf.getvalue()


def generate_sheet_bytes_pdf(template: OMRTemplate) -> bytes:
    """Render an OMRTemplate to A4 PDF bytes using ReportLab."""
    buf = io.BytesIO()
    backend = _PdfBackend(*template.canonical_size, buf)
    _render_template(backend, template)
    backend.canvas.showPage()
    backend.canvas.save()
    return buf.getvalue()


def generate_sheet_png(template: OMRTemplate, output_path: Union[str, Path]) -> Path:
    """Render an OMRTemplate and save it as a 300-DPI PNG file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(generate_sheet_bytes_png(template))
    return target


def generate_sheet_pdf(template: OMRTemplate, output_path: Union[str, Path]) -> Path:
    """Render an OMRTemplate and save it as an A4 PDF file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(generate_sheet_bytes_pdf(template))
    return target


def generate_sample_blank_sheets(
    output_dir: Union[str, Path] = "samples/blank_sheets",
) -> List[Path]:
    """Generate representative blank PNG and PDF sheets for quick visual inspection."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    sample_specs = [
        (20, "4_options"),
        (30, "3_options"),
        (40, "4_options"),
        (50, "true_false"),
    ]
    written: List[Path] = []
    for num_q, q_type in sample_specs:
        tpl = build_preset_template(num_q, q_type)
        written.append(generate_sheet_png(tpl, target_dir / f"{tpl.template_id}.png"))
        written.append(generate_sheet_pdf(tpl, target_dir / f"{tpl.template_id}.pdf"))
    return written
