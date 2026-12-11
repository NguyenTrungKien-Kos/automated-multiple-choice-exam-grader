"""Professional 3-sheet Excel report exporter for OMR batch grading results."""

from __future__ import annotations

import io
import statistics
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

if TYPE_CHECKING:
    from src.core.grader import AnswerKeyInput, GradeResult
    from src.core.pipeline import BatchResult, SheetResult
    from src.templates.schema import OMRTemplate

BatchOrResults = Union["BatchResult", Sequence["SheetResult"]]

SHEET_SUMMARY = "Bang_Diem_Tong_Hop"
SHEET_DETAIL = "Chi_Tiet_Tung_Cau"
SHEET_STATS = "Thong_Ke_De_Thi"

_THIN_BORDER_SIDE = Side(style="thin", color="D0D7DE")
_CELL_BORDER = Border(
    left=_THIN_BORDER_SIDE,
    right=_THIN_BORDER_SIDE,
    top=_THIN_BORDER_SIDE,
    bottom=_THIN_BORDER_SIDE,
)

_HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

_SECTION_TITLE_FILL = PatternFill("solid", fgColor="2F5597")
_SECTION_TITLE_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

_SUBHEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
_SUBHEADER_FONT = Font(name="Calibri", size=10, bold=True, italic=True, color="1F3864")

_ERROR_ROW_FILL = PatternFill("solid", fgColor="FADBD8")
_ERROR_TEXT_FONT = Font(name="Calibri", size=10, bold=True, color="922B21")

_OK_BADGE_FILL = PatternFill("solid", fgColor="D4EDDA")
_OK_BADGE_FONT = Font(name="Calibri", size=10, bold=True, color="155724")

_CORRECT_FILL = PatternFill("solid", fgColor="D4EDDA")
_CORRECT_FONT = Font(name="Calibri", size=10, bold=True, color="155724")

_WRONG_FILL = PatternFill("solid", fgColor="F8D7DA")
_WRONG_FONT = Font(name="Calibri", size=10, color="721C24")

_BLANK_FILL = PatternFill("solid", fgColor="FFF3CD")
_BLANK_FONT = Font(name="Calibri", size=10, color="856404")

_MULTIPLE_FILL = PatternFill("solid", fgColor="FFE0B2")
_MULTIPLE_FONT = Font(name="Calibri", size=10, bold=True, color="BF360C")

_BODY_FONT = Font(name="Calibri", size=10, color="1F2328")
_BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F2328")

_ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
_ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
_ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")


def _extract_results_list(batch_or_results: BatchOrResults) -> List[SheetResult]:
    if hasattr(batch_or_results, "results"):
        return list(batch_or_results.results)  # type: ignore[union-attr]
    return list(batch_or_results)


def _resolve_total_questions(
    results: Sequence[SheetResult],
    key_map: Mapping[str, Mapping[int, str]],
    template: Optional[OMRTemplate],
) -> int:
    if template is not None:
        return template.total_questions
    for res in results:
        if res.is_ok and res.grade_result is not None and res.grade_result.total_questions > 0:
            return res.grade_result.total_questions
    for q_map in key_map.values():
        if q_map:
            return max(q_map.keys())
    return 0


def _resolve_key_map(
    results: Sequence[SheetResult],
    answer_keys: Optional[AnswerKeyInput],
) -> Dict[str, Dict[int, str]]:
    """Extract {exam_code: {q_num: correct_opt}} from answer_keys and/or graded results."""
    resolved: Dict[str, Dict[int, str]] = {}

    raw_keys: Any = answer_keys
    if raw_keys is not None and hasattr(raw_keys, "keys_by_code"):
        raw_keys = raw_keys.keys_by_code

    if isinstance(raw_keys, Sequence) and not isinstance(raw_keys, (str, bytes)):
        resolved["DEFAULT"] = {
            idx + 1: str(opt).strip().upper() for idx, opt in enumerate(raw_keys)
        }
    elif isinstance(raw_keys, Mapping) and raw_keys:
        first_val = next(iter(raw_keys.values()))
        if isinstance(first_val, str):
            resolved["DEFAULT"] = {
                int(k): str(v).strip().upper() for k, v in raw_keys.items()
            }
        else:
            for code, mapping in raw_keys.items():
                code_str = str(code).strip()
                if isinstance(mapping, Mapping):
                    resolved[code_str] = {
                        int(k): str(v).strip().upper() for k, v in mapping.items()
                    }
                elif isinstance(mapping, Sequence) and not isinstance(mapping, (str, bytes)):
                    resolved[code_str] = {
                        idx + 1: str(opt).strip().upper()
                        for idx, opt in enumerate(mapping)
                    }

    if resolved:
        return resolved

    # Fallback: reconstruct answer keys recorded inside graded SheetResult objects
    for res in results:
        if not res.is_ok or res.grade_result is None or not res.grade_result.exam_key_found:
            continue
        code = res.grade_result.matched_exam_code or "DEFAULT"
        if code in resolved:
            continue
        q_dict: Dict[int, str] = {}
        for q_num, ev in res.grade_result.question_results.items():
            if ev.correct_answer is not None:
                q_dict[q_num] = ev.correct_answer
        if q_dict:
            resolved[code] = q_dict

    return resolved


def _resolve_display_exam_code(grade: GradeResult) -> str:
    raw = grade.exam_code or ""
    if raw and "?" not in raw:
        return raw
    if grade.matched_exam_code and grade.matched_exam_code != "DEFAULT":
        return grade.matched_exam_code
    return raw or grade.matched_exam_code or ""


def _style_header_row(ws: Worksheet, row_idx: int, num_cols: int) -> None:
    ws.row_dimensions[row_idx].height = 24
    for col_idx in range(1, num_cols + 1):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = _ALIGN_CENTER
        cell.border = _CELL_BORDER


def _auto_fit_columns(
    ws: Worksheet,
    *,
    min_width: int = 8,
    max_width: int = 44,
    padding: int = 3,
    min_widths_by_col: Optional[Mapping[int, int]] = None,
) -> None:
    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            if isinstance(val, float):
                text = f"{val:.2f}"
            else:
                text = str(val)
            longest_line = max((len(line) for line in text.splitlines()), default=0)
            if longest_line > max_len:
                max_len = longest_line
        width = max(min_width, min(max_width, max_len + padding))
        if min_widths_by_col and col_idx in min_widths_by_col:
            width = max(width, min_widths_by_col[col_idx])
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def _write_summary_sheet(wb: openpyxl.Workbook, results: Sequence[SheetResult]) -> None:
    ws = wb.active
    ws.title = SHEET_SUMMARY

    headers = [
        "STT",
        "Ten_File",
        "Trang",
        "SBD",
        "Ma_De",
        "Trang_Thai",
        "Ly_Do_Loi",
        "So_Cau_Dung",
        "So_Cau_Sai",
        "Bo_Trong",
        "To_Trung",
        "Diem_Thang_10",
        "Diem_Thang_100",
        "Ty_Le_Dung_%",
    ]
    ws.append(headers)
    _style_header_row(ws, 1, len(headers))

    for stt, res in enumerate(results, start=1):
        page_num = res.page_index + 1
        if res.is_ok and res.grade_result is not None:
            g = res.grade_result
            row_vals: List[Any] = [
                stt,
                res.source_name,
                page_num,
                g.student_id,
                _resolve_display_exam_code(g),
                "OK",
                "",
                g.correct_count,
                g.wrong_count,
                g.blank_count,
                g.multiple_count,
                round(g.score_10, 2),
                round(g.score_100, 2),
                round(g.accuracy_pct, 2),
            ]
        else:
            reason = res.error_message or res.error_type or "Lỗi xử lý ảnh"
            row_vals = [
                stt,
                res.source_name,
                page_num,
                "",
                "",
                "ERROR",
                reason,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ]

        ws.append(row_vals)
        row_idx = ws.max_row
        ws.row_dimensions[row_idx].height = 20
        is_error = not res.is_ok or res.grade_result is None

        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.border = _CELL_BORDER
            cell.font = _BODY_FONT

            if col_idx in (1, 3, 4, 5, 6, 8, 9, 10, 11):
                cell.alignment = _ALIGN_CENTER
            elif col_idx in (12, 13, 14):
                cell.alignment = _ALIGN_RIGHT
                if cell.value is not None:
                    cell.number_format = "0.00"
            else:
                cell.alignment = _ALIGN_LEFT

            if is_error:
                cell.fill = _ERROR_ROW_FILL
                if col_idx in (6, 7):
                    cell.font = _ERROR_TEXT_FONT
            elif col_idx == 6:
                cell.fill = _OK_BADGE_FILL
                cell.font = _OK_BADGE_FONT

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(1, ws.max_row)}"
    _auto_fit_columns(ws, min_width=9, max_width=48)


def _write_detail_sheet(
    wb: openpyxl.Workbook,
    results: Sequence[SheetResult],
    key_map: Mapping[str, Mapping[int, str]],
    total_questions: int,
) -> None:
    ws = wb.create_sheet(title=SHEET_DETAIL)

    meta_headers = ["STT", "Ten_File", "Trang", "SBD", "Ma_De", "Diem_Thang_10"]
    q_headers = [f"Cau_{q}" for q in range(1, total_questions + 1)]
    headers = [*meta_headers, *q_headers]
    ws.append(headers)
    _style_header_row(ws, 1, len(headers))

    is_multi_code = len(key_map) > 1 or (
        len(key_map) == 1 and "DEFAULT" not in key_map
    )

    # Sub-header row(s) directly under header showing standard answer keys
    if key_map:
        for code in sorted(key_map.keys()):
            ans_dict = key_map[code]
            label = (
                "ĐÁP ÁN CHUẨN"
                if code == "DEFAULT"
                else f"ĐÁP ÁN CHUẨN (Mã đề {code})"
            )
            sub_row: List[Any] = ["-", label, "-", "-", code, "-"]
            for q in range(1, total_questions + 1):
                sub_row.append(ans_dict.get(q, ""))
            ws.append(sub_row)
            r_idx = ws.max_row
            ws.row_dimensions[r_idx].height = 20
            for c_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.fill = _SUBHEADER_FILL
                cell.font = _SUBHEADER_FONT
                cell.border = _CELL_BORDER
                cell.alignment = _ALIGN_LEFT if c_idx == 2 else _ALIGN_CENTER
    else:
        sub_row = ["-", "ĐÁP ÁN CHUẨN (Chưa có)", "-", "-", "-", "-"] + [""] * total_questions
        ws.append(sub_row)
        r_idx = ws.max_row
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.fill = _SUBHEADER_FILL
            cell.font = _SUBHEADER_FONT
            cell.border = _CELL_BORDER
            cell.alignment = _ALIGN_LEFT if c_idx == 2 else _ALIGN_CENTER

    first_student_row = ws.max_row + 1
    ok_results = [r for r in results if r.is_ok and r.grade_result is not None]

    for stt, res in enumerate(ok_results, start=1):
        g = res.grade_result
        assert g is not None
        row_vals: List[Any] = [
            stt,
            res.source_name,
            res.page_index + 1,
            g.student_id,
            _resolve_display_exam_code(g),
            round(g.score_10, 2),
        ]

        q_cell_styles: List[Tuple[Optional[PatternFill], Font]] = []
        for q in range(1, total_questions + 1):
            ev = g.question_results.get(q)
            if ev is None:
                row_vals.append("")
                q_cell_styles.append((None, _BODY_FONT))
                continue

            if ev.status in ("BLANK", "TOO_FAINT"):
                val_text = "BLANK" if ev.status == "BLANK" else "TOO_FAINT"
                fill, font = _BLANK_FILL, _BLANK_FONT
            elif ev.status == "MULTIPLE":
                val_text = "MULTIPLE"
                fill, font = _MULTIPLE_FILL, _MULTIPLE_FONT
            else:
                val_text = ev.selected or ""
                if ev.correct_answer is None:
                    fill, font = None, _BODY_FONT
                elif ev.is_correct:
                    fill, font = _CORRECT_FILL, _CORRECT_FONT
                else:
                    fill, font = _WRONG_FILL, _WRONG_FONT

            if is_multi_code and ev.correct_answer is not None:
                display_val = f"{val_text} ({ev.correct_answer})"
            else:
                display_val = val_text

            row_vals.append(display_val)
            q_cell_styles.append((fill, font))

        ws.append(row_vals)
        r_idx = ws.max_row
        ws.row_dimensions[r_idx].height = 20

        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.border = _CELL_BORDER
            if c_idx <= len(meta_headers):
                cell.font = _BODY_FONT
                if c_idx == 2:
                    cell.alignment = _ALIGN_LEFT
                elif c_idx == 6:
                    cell.alignment = _ALIGN_RIGHT
                    cell.number_format = "0.00"
                else:
                    cell.alignment = _ALIGN_CENTER
            else:
                cell.alignment = _ALIGN_CENTER
                fill, font = q_cell_styles[c_idx - len(meta_headers) - 1]
                if fill is not None:
                    cell.fill = fill
                cell.font = font

    ws.freeze_panes = f"G{first_student_row}"
    _auto_fit_columns(ws, min_width=8, max_width=36)


def _compute_score_distribution(scores_10: Sequence[float]) -> List[Tuple[str, int]]:
    bins = [
        ("0.0 - <2.0", 0.0, 2.0, False),
        ("2.0 - <4.0", 2.0, 4.0, False),
        ("4.0 - <6.0", 4.0, 6.0, False),
        ("6.0 - <8.0", 6.0, 8.0, False),
        ("8.0 - 10.0", 8.0, 10.0, True),
    ]
    counts: List[Tuple[str, int]] = []
    for label, low, high, include_high in bins:
        if include_high:
            cnt = sum(1 for s in scores_10 if low <= s <= high)
        else:
            cnt = sum(1 for s in scores_10 if low <= s < high)
        counts.append((label, cnt))
    return counts


def _write_stats_sheet(
    wb: openpyxl.Workbook,
    results: Sequence[SheetResult],
    total_questions: int,
) -> None:
    ws = wb.create_sheet(title=SHEET_STATS)

    ok_results = [r for r in results if r.is_ok and r.grade_result is not None]
    total_count = len(results)
    ok_count = len(ok_results)
    error_count = total_count - ok_count

    scores_10 = [r.grade_result.score_10 for r in ok_results if r.grade_result is not None]
    scores_100 = [r.grade_result.score_100 for r in ok_results if r.grade_result is not None]

    avg_10 = round(statistics.mean(scores_10), 2) if scores_10 else 0.0
    avg_100 = round(statistics.mean(scores_100), 2) if scores_100 else 0.0
    max_10 = round(max(scores_10), 2) if scores_10 else 0.0
    min_10 = round(min(scores_10), 2) if scores_10 else 0.0
    med_10 = round(statistics.median(scores_10), 2) if scores_10 else 0.0
    stdev_10 = round(statistics.pstdev(scores_10), 2) if len(scores_10) >= 2 else 0.0

    # --- Table 1: Batch Overview (Cols A-B, Rows 1-11) ---
    ws.merge_cells("A1:B1")
    ws["A1"] = "BẢNG 1: TỔNG QUAN ĐỢT CHẤM"
    for col_i in (1, 2):
        c = ws.cell(row=1, column=col_i)
        c.fill = _SECTION_TITLE_FILL
        c.font = _SECTION_TITLE_FONT
        c.alignment = _ALIGN_CENTER
        c.border = _CELL_BORDER
    ws.row_dimensions[1].height = 24

    ws["A2"] = "Chỉ số"
    ws["B2"] = "Giá trị"
    _style_header_row(ws, 2, 2)

    overview_rows: List[Tuple[str, Any, bool]] = [
        ("Tổng số bài tải lên (trang)", total_count, False),
        ("Số bài chấm thành công (OK)", ok_count, False),
        ("Số bài lỗi (ERROR)", error_count, False),
        ("Điểm trung bình (Thang 10)", avg_10, True),
        ("Điểm trung bình (Thang 100)", avg_100, True),
        ("Điểm cao nhất (Thang 10)", max_10, True),
        ("Điểm thấp nhất (Thang 10)", min_10, True),
        ("Trung vị (Thang 10)", med_10, True),
        ("Độ lệch chuẩn (Thang 10)", stdev_10, True),
    ]
    for offset, (metric, value, is_float) in enumerate(overview_rows, start=3):
        c_label = ws.cell(row=offset, column=1, value=metric)
        c_val = ws.cell(row=offset, column=2, value=value)
        c_label.font = _BODY_FONT
        c_label.alignment = _ALIGN_LEFT
        c_label.border = _CELL_BORDER
        c_val.font = _BOLD_FONT
        c_val.alignment = _ALIGN_RIGHT
        c_val.border = _CELL_BORDER
        if is_float:
            c_val.number_format = "0.00"
        ws.row_dimensions[offset].height = 20

    # --- Score Distribution Table (Cols H-I, Rows 1-7) ---
    ws.merge_cells("H1:I1")
    ws["H1"] = "PHÂN PHỐI ĐIỂM (THANG 10)"
    for col_i in (8, 9):
        c = ws.cell(row=1, column=col_i)
        c.fill = _SECTION_TITLE_FILL
        c.font = _SECTION_TITLE_FONT
        c.alignment = _ALIGN_CENTER
        c.border = _CELL_BORDER

    ws["H2"] = "Khoảng điểm"
    ws["I2"] = "Số bài"
    for col_i in (8, 9):
        c = ws.cell(row=2, column=col_i)
        c.fill = _HEADER_FILL
        c.font = _HEADER_FONT
        c.alignment = _ALIGN_CENTER
        c.border = _CELL_BORDER

    dist_bins = _compute_score_distribution(scores_10)
    for idx, (bin_label, count) in enumerate(dist_bins, start=3):
        c_bin = ws.cell(row=idx, column=8, value=bin_label)
        c_cnt = ws.cell(row=idx, column=9, value=count)
        c_bin.font = _BODY_FONT
        c_bin.alignment = _ALIGN_CENTER
        c_bin.border = _CELL_BORDER
        c_cnt.font = _BOLD_FONT
        c_cnt.alignment = _ALIGN_RIGHT
        c_cnt.border = _CELL_BORDER

    # --- Table 2: Per-Question Analysis (Cols A-F, Rows 13+) ---
    q_title_row = 13
    ws.merge_cells(f"A{q_title_row}:F{q_title_row}")
    ws.cell(row=q_title_row, column=1, value="BẢNG 2: PHÂN TÍCH THEO TỪNG CÂU HỎI")
    for col_i in range(1, 7):
        c = ws.cell(row=q_title_row, column=col_i)
        c.fill = _SECTION_TITLE_FILL
        c.font = _SECTION_TITLE_FONT
        c.alignment = _ALIGN_CENTER
        c.border = _CELL_BORDER
    ws.row_dimensions[q_title_row].height = 24

    q_header_row = 14
    q_headers = [
        "Cau_So",
        "So_Luot_Dung",
        "So_Luot_Sai",
        "Bo_Trong",
        "To_Trung",
        "Ty_Le_Dung_%",
    ]
    for col_i, h_text in enumerate(q_headers, start=1):
        ws.cell(row=q_header_row, column=col_i, value=h_text)
    _style_header_row(ws, q_header_row, len(q_headers))

    per_q_stats: List[Tuple[int, int, int, int, int, float]] = []
    for q in range(1, total_questions + 1):
        c_ok = 0
        c_wrong = 0
        c_blank = 0
        c_multi = 0
        for res in ok_results:
            assert res.grade_result is not None
            ev = res.grade_result.question_results.get(q)
            if ev is None:
                continue
            if ev.status in ("BLANK", "TOO_FAINT"):
                c_blank += 1
            elif ev.status == "MULTIPLE":
                c_multi += 1
            elif ev.is_correct:
                c_ok += 1
            elif ev.correct_answer is not None:
                c_wrong += 1
        pct = round((c_ok / ok_count) * 100.0, 2) if ok_count > 0 else 0.0
        per_q_stats.append((q, c_ok, c_wrong, c_blank, c_multi, pct))

    max_pct = max((row[5] for row in per_q_stats), default=0.0) if ok_count > 0 else None
    min_pct = min((row[5] for row in per_q_stats), default=0.0) if ok_count > 0 else None
    highlight_extremes = (
        max_pct is not None and min_pct is not None and max_pct != min_pct
    )

    q_data_start = q_header_row + 1
    for offset, (q, c_ok, c_wrong, c_blank, c_multi, pct) in enumerate(per_q_stats):
        r_idx = q_data_start + offset
        vals = [q, c_ok, c_wrong, c_blank, c_multi, pct]
        ws.row_dimensions[r_idx].height = 20

        row_fill: Optional[PatternFill] = None
        row_font = _BODY_FONT
        if highlight_extremes:
            if pct == max_pct:
                row_fill = _CORRECT_FILL
                row_font = _CORRECT_FONT
            elif pct == min_pct:
                row_fill = _WRONG_FILL
                row_font = _WRONG_FONT

        for col_i, val in enumerate(vals, start=1):
            cell = ws.cell(row=r_idx, column=col_i, value=val)
            cell.border = _CELL_BORDER
            cell.font = row_font
            if row_fill is not None:
                cell.fill = row_fill
            if col_i == 6:
                cell.alignment = _ALIGN_RIGHT
                cell.number_format = "0.00"
            else:
                cell.alignment = _ALIGN_CENTER

    # --- Charts in Sheet 3 (placed in Columns H+ without overlapping tables) ---
    dist_chart = BarChart()
    dist_chart.type = "col"
    dist_chart.style = 10
    dist_chart.title = "Phân phối điểm (Thang 10)"
    dist_chart.x_axis.title = "Khoảng điểm"
    dist_chart.y_axis.title = "Số bài thi"
    dist_chart.legend = None
    dist_data = Reference(ws, min_col=9, min_row=2, max_row=2 + len(dist_bins))
    dist_cats = Reference(ws, min_col=8, min_row=3, max_row=2 + len(dist_bins))
    dist_chart.add_data(dist_data, titles_from_data=True)
    dist_chart.set_categories(dist_cats)
    dist_chart.width = 16
    dist_chart.height = 9
    ws.add_chart(dist_chart, "H9")

    if total_questions > 0:
        q_chart = BarChart()
        q_chart.type = "col"
        q_chart.style = 10
        q_chart.title = "Tỷ lệ làm đúng theo từng câu (%)"
        q_chart.x_axis.title = "Câu số"
        q_chart.y_axis.title = "Tỷ lệ đúng (%)"
        q_chart.y_axis.scaling.min = 0
        q_chart.y_axis.scaling.max = 100
        q_chart.legend = None
        q_data_end = q_data_start + total_questions - 1
        q_data = Reference(ws, min_col=6, min_row=q_header_row, max_row=q_data_end)
        q_cats = Reference(ws, min_col=1, min_row=q_data_start, max_row=q_data_end)
        q_chart.add_data(q_data, titles_from_data=True)
        q_chart.set_categories(q_cats)
        q_chart.width = 20
        q_chart.height = 10
        ws.add_chart(q_chart, "H26")

    ws.freeze_panes = "A3"
    _auto_fit_columns(
        ws,
        min_width=10,
        max_width=36,
        min_widths_by_col={1: 30, 2: 14, 6: 16, 8: 16, 9: 12},
    )


def build_excel_workbook(
    batch_or_results: BatchOrResults,
    *,
    answer_keys: Optional[AnswerKeyInput] = None,
    template: Optional[OMRTemplate] = None,
) -> openpyxl.Workbook:
    """Create the 3-sheet OMR report Workbook in memory."""
    results = _extract_results_list(batch_or_results)
    key_map = _resolve_key_map(results, answer_keys)
    total_questions = _resolve_total_questions(results, key_map, template)

    wb = openpyxl.Workbook()
    _write_summary_sheet(wb, results)
    _write_detail_sheet(wb, results, key_map, total_questions)
    _write_stats_sheet(wb, results, total_questions)
    return wb


def export_batch_to_excel_bytes(
    batch_or_results: BatchOrResults,
    *,
    answer_keys: Optional[AnswerKeyInput] = None,
    template: Optional[OMRTemplate] = None,
) -> bytes:
    """Render the 3-sheet Excel report as in-memory .xlsx bytes."""
    wb = build_excel_workbook(
        batch_or_results,
        answer_keys=answer_keys,
        template=template,
    )
    buf = io.BytesIO()
    try:
        wb.save(buf)
        return buf.getvalue()
    finally:
        wb.close()


def export_batch_to_excel(
    batch_or_results: BatchOrResults,
    output_path: Union[str, Path],
    *,
    answer_keys: Optional[AnswerKeyInput] = None,
    template: Optional[OMRTemplate] = None,
) -> Path:
    """Export the 3-sheet Excel report to ``output_path`` and return the resolved Path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = build_excel_workbook(
        batch_or_results,
        answer_keys=answer_keys,
        template=template,
    )
    try:
        wb.save(path)
    finally:
        wb.close()
    return path
