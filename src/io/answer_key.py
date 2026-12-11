"""Multi-source standard answer key parsing and validation (direct text, CSV, XLSX)."""

from __future__ import annotations

import csv
import io
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    BinaryIO,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import openpyxl
from openpyxl.utils import get_column_letter

from src.exceptions import AnswerKeyError

AnswerFileSource = Union[str, Path, bytes, bytearray, BinaryIO]

SUPPORTED_ANSWER_FILE_EXTENSIONS = {".csv", ".xlsx"}

_VERTICAL_QUESTION_HEADERS = {
    "cau",
    "cau_so",
    "cau_hoi",
    "question",
    "question_no",
    "q",
    "stt",
    "no",
}

_SINGLE_KEY_ANSWER_HEADERS = {
    "dap_an",
    "dapan",
    "answer",
    "ans",
    "key",
}

_EXAM_CODE_HEADERS = {
    "ma_de",
    "made",
    "ma_de_thi",
    "exam_code",
    "code",
    "de",
}

_HORIZONTAL_Q_HEADER_RE = re.compile(
    r"^(?:q|cau|question)[_\s-]*(\d+)$|^(\d+)$",
    re.IGNORECASE,
)

_NUMBERED_ITEM_RE = re.compile(
    r"(?:^|[\s,;\|])(?:(?:câu|cau|question|q)\s*)?(\d+)\s*(?:[:.)\-]|->)\s*([^\s,;\|]+)",
    re.IGNORECASE,
)

_EXPLICIT_CODE_HEADER_RE = re.compile(
    r"^(?:mã\s*đề|ma\s*de|ma_de|exam\s*code|code|đề|de)\s*[:=\-]?\s*([A-Za-z0-9_-]+)\s*(?:[:=\-]\s*(.*))?$",
    re.IGNORECASE,
)

_BARE_CODE_HEADER_RE = re.compile(
    r"^([A-Za-z0-9_-]+)\s*[:=]\s*(.*)$",
)

_QUESTION_CELL_RE = re.compile(
    r"^(?:(?:câu|cau|question|q)\s*)?(\d+)$",
    re.IGNORECASE,
)


@dataclass
class AnswerKeySet:
    """Normalized multi-code or single-code standard answer keys."""

    keys_by_code: Dict[str, Dict[int, str]]
    num_questions: int
    valid_options: Tuple[str, ...]
    source: str = "direct_text"

    @property
    def exam_codes(self) -> List[str]:
        return list(self.keys_by_code.keys())

    @property
    def is_multi_code(self) -> bool:
        return len(self.keys_by_code) > 1 or (
            len(self.keys_by_code) == 1 and "DEFAULT" not in self.keys_by_code
        )

    def get_key(self, exam_code: str) -> Optional[Dict[int, str]]:
        return self.keys_by_code.get(exam_code)

    def __len__(self) -> int:
        return len(self.keys_by_code)

    def __contains__(self, exam_code: object) -> bool:
        return exam_code in self.keys_by_code

    def __getitem__(self, exam_code: str) -> Dict[int, str]:
        return self.keys_by_code[exam_code]


def normalize_answer_option(raw_value: Any) -> str:
    """Normalize an answer token to uppercase NFC, unifying Vietnamese đ/Đ/Ð."""
    if raw_value is None:
        return ""
    text = unicodedata.normalize("NFC", str(raw_value)).strip()
    if not text:
        return ""
    text = text.replace("\u00f0", "\u0111").replace("\u00d0", "\u0110")
    return text.upper()


def _normalize_valid_options(valid_options: Sequence[str]) -> Tuple[str, ...]:
    if not valid_options or isinstance(valid_options, (str, bytes)):
        raise AnswerKeyError("valid_options must be a non-empty sequence of option labels.")
    normalized: List[str] = []
    seen = set()
    for opt in valid_options:
        norm = normalize_answer_option(opt)
        if not norm:
            raise AnswerKeyError("valid_options cannot contain empty labels.")
        if norm not in seen:
            seen.add(norm)
            normalized.append(norm)
    return tuple(normalized)


def _validate_num_questions(num_questions: Optional[int]) -> int:
    if isinstance(num_questions, bool) or not isinstance(num_questions, int) or num_questions <= 0:
        raise AnswerKeyError(
            f"num_questions must be a positive integer (got {num_questions!r})."
        )
    return num_questions


def _normalize_header_name(raw_header: Any) -> str:
    """Strip Vietnamese diacritics and normalize a column header for matching."""
    text = unicodedata.normalize("NFD", str(raw_header or ""))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _format_cell_str(raw_value: Any) -> str:
    if raw_value is None:
        return ""
    if isinstance(raw_value, bool):
        return str(raw_value)
    if isinstance(raw_value, int):
        return str(raw_value)
    if isinstance(raw_value, float):
        if math.isnan(raw_value):
            return ""
        if raw_value.is_integer():
            return str(int(raw_value))
        return str(raw_value)
    return unicodedata.normalize("NFC", str(raw_value)).strip()


def _validate_complete_answer_map(
    answers: Dict[int, str],
    num_questions: int,
    valid_opts: Tuple[str, ...],
    context_label: str,
) -> Dict[int, str]:
    """Ensure answers contain exactly questions 1..num_questions with valid options."""
    missing = [q for q in range(1, num_questions + 1) if q not in answers]
    if missing:
        preview = ", ".join(str(q) for q in missing[:10])
        suffix = "..." if len(missing) > 10 else ""
        raise AnswerKeyError(
            f"{context_label}: thiếu đáp án cho {len(missing)} câu "
            f"(câu: {preview}{suffix}; cần đủ {num_questions} câu)."
        )

    out_of_range = sorted(q for q in answers if q < 1 or q > num_questions)
    if out_of_range:
        raise AnswerKeyError(
            f"{context_label}: số câu vượt phạm vi 1..{num_questions}: {out_of_range}."
        )

    valid_set = set(valid_opts)
    for q_num in range(1, num_questions + 1):
        opt = answers[q_num]
        if opt not in valid_set:
            raise AnswerKeyError(
                f"{context_label}, câu {q_num}: đáp án {opt!r} không hợp lệ "
                f"(cho phép: {', '.join(valid_opts)})."
            )

    return {q: answers[q] for q in range(1, num_questions + 1)}


def _split_unnumbered_tokens(
    line_text: str,
    valid_opts: Tuple[str, ...],
) -> List[str]:
    """Split an unnumbered answer line into normalized option tokens."""
    single_char_mode = all(len(opt) == 1 for opt in valid_opts)
    chunks = [chunk for chunk in re.split(r"[\s,;\|]+", line_text.strip()) if chunk]
    tokens: List[str] = []
    for chunk in chunks:
        norm_chunk = normalize_answer_option(chunk)
        if not norm_chunk:
            continue
        if single_char_mode and len(norm_chunk) > 1:
            tokens.extend(list(norm_chunk))
        else:
            tokens.append(norm_chunk)
    return tokens


def _parse_numbered_lines(
    lines_with_no: Sequence[Tuple[int, str]],
    num_questions: int,
    valid_opts: Tuple[str, ...],
    code_label: str,
) -> Dict[int, str]:
    """Parse numbered answer items like '1.A 2.B' or 'Câu 1: Đ' across lines."""
    answers: Dict[int, str] = {}
    valid_set = set(valid_opts)

    for line_no, text in lines_with_no:
        matches = list(_NUMBERED_ITEM_RE.finditer(text))
        if not matches:
            raise AnswerKeyError(
                f"Mã đề '{code_label}', dòng {line_no}: không đúng định dạng đánh số câu ({text!r})."
            )

        # Ensure no stray unparsed characters exist outside matched numbered items
        rebuilt_parts: List[str] = []
        cursor = 0
        for m in matches:
            rebuilt_parts.append(text[cursor : m.start()])
            cursor = m.end()
        rebuilt_parts.append(text[cursor:])
        leftover = re.sub(r"[\s,;\|]+", "", "".join(rebuilt_parts))
        if leftover:
            raise AnswerKeyError(
                f"Mã đề '{code_label}', dòng {line_no}: chứa ký tự thừa không hợp lệ {leftover!r}."
            )

        for m in matches:
            q_num = int(m.group(1))
            raw_opt = m.group(2)
            opt = normalize_answer_option(raw_opt)
            if q_num < 1 or q_num > num_questions:
                raise AnswerKeyError(
                    f"Mã đề '{code_label}', dòng {line_no}: số câu {q_num} "
                    f"nằm ngoài phạm vi 1..{num_questions}."
                )
            if q_num in answers:
                raise AnswerKeyError(
                    f"Mã đề '{code_label}', dòng {line_no}: trùng lặp câu {q_num}."
                )
            if opt not in valid_set:
                raise AnswerKeyError(
                    f"Mã đề '{code_label}', dòng {line_no}, câu {q_num}: "
                    f"đáp án {raw_opt!r} không hợp lệ (cho phép: {', '.join(valid_opts)})."
                )
            answers[q_num] = opt

    return _validate_complete_answer_map(
        answers,
        num_questions,
        valid_opts,
        f"Mã đề '{code_label}'",
    )


def _parse_single_code_lines(
    lines_with_no: Sequence[Tuple[int, str]],
    num_questions: int,
    valid_opts: Tuple[str, ...],
    code_label: str,
) -> Dict[int, str]:
    """Parse one exam code's answer lines (auto-detecting numbered vs sequence)."""
    if not lines_with_no:
        raise AnswerKeyError(f"Mã đề '{code_label}': chưa có dữ liệu đáp án.")

    has_numbered = any(_NUMBERED_ITEM_RE.search(text) for _, text in lines_with_no)
    if has_numbered:
        return _parse_numbered_lines(lines_with_no, num_questions, valid_opts, code_label)

    valid_set = set(valid_opts)
    tokens_with_line: List[Tuple[int, str]] = []
    for line_no, text in lines_with_no:
        for tok in _split_unnumbered_tokens(text, valid_opts):
            tokens_with_line.append((line_no, tok))

    if len(tokens_with_line) != num_questions:
        raise AnswerKeyError(
            f"Mã đề '{code_label}': nhận được {len(tokens_with_line)} đáp án, "
            f"nhưng mẫu phiếu yêu cầu {num_questions} câu."
        )

    answers: Dict[int, str] = {}
    for q_idx, (line_no, tok) in enumerate(tokens_with_line, start=1):
        if tok not in valid_set:
            raise AnswerKeyError(
                f"Mã đề '{code_label}', dòng {line_no}, câu {q_idx}: "
                f"đáp án {tok!r} không hợp lệ (cho phép: {', '.join(valid_opts)})."
            )
        answers[q_idx] = tok

    return answers


def _detect_exam_code_header(
    line_text: str,
    num_questions: int,
) -> Optional[Tuple[str, str]]:
    """Return (exam_code, inline_body) if line declares an exam code, else None."""
    explicit_match = _EXPLICIT_CODE_HEADER_RE.match(line_text)
    if explicit_match:
        code = explicit_match.group(1).strip()
        rest = (explicit_match.group(2) or "").strip()
        return code, rest

    # Reject multi-pair numbered lines like "1:A 2:B"
    if len(list(_NUMBERED_ITEM_RE.finditer(line_text))) >= 2:
        return None

    bare_match = _BARE_CODE_HEADER_RE.match(line_text)
    if not bare_match:
        return None

    lhs = bare_match.group(1).strip()
    rhs = bare_match.group(2).strip()

    # "Q1: A" or "Cau1: A" is a single numbered question, not an exam code.
    if re.match(r"^(?:q|cau)\d+$", lhs, re.IGNORECASE):
        return None

    if not rhs:
        return lhs, ""

    # If RHS contains numbered items (e.g. "101: 1.A 2.B") or >= 2 answer items
    if _NUMBERED_ITEM_RE.search(rhs):
        return lhs, rhs

    rhs_chunks = [c for c in re.split(r"[\s,;\|]+", rhs) if c]
    if len(rhs_chunks) >= 2 or (len(rhs_chunks) == 1 and len(rhs_chunks[0]) >= 2):
        return lhs, rhs

    # Single-token RHS: treat as exam code if LHS is non-numeric or > num_questions
    if not lhs.isdigit() or int(lhs) > num_questions:
        return lhs, rhs

    return None


def parse_direct_text(
    text: str,
    num_questions: int,
    valid_options: Sequence[str] = ("A", "B", "C", "D"),
    *,
    default_code: str = "DEFAULT",
) -> AnswerKeySet:
    """Parse standard answer keys from direct user text (single or multi-exam-code).

    Supported formats:
      - Continuous string: ``ABCDABCD...``
      - Separated tokens: ``A B C D ...`` or ``Đ, S, Đ, S ...``
      - Numbered items: ``1.A 2.B ...`` or ``Câu 1: A``
      - Multiple exam codes: ``101: ABCD...`` / ``Mã đề 101: A B C ...`` per line or block
    """
    if not isinstance(text, str):
        raise AnswerKeyError("Đáp án nhập trực tiếp phải là chuỗi văn bản.")
    n_questions = _validate_num_questions(num_questions)
    valid_opts = _normalize_valid_options(valid_options)

    normalized_text = unicodedata.normalize("NFC", text)
    lines_with_no: List[Tuple[int, str]] = []
    for idx, raw_line in enumerate(normalized_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines_with_no.append((idx, stripped))

    if not lines_with_no:
        raise AnswerKeyError("Nội dung đáp án trực tiếp đang trống.")

    header_matches = [
        _detect_exam_code_header(line_text, n_questions)
        for _, line_text in lines_with_no
    ]
    is_multi_mode = any(match is not None for match in header_matches)

    if not is_multi_mode:
        code_label = default_code.strip() or "DEFAULT"
        parsed_map = _parse_single_code_lines(
            lines_with_no,
            n_questions,
            valid_opts,
            code_label,
        )
        return AnswerKeySet(
            keys_by_code={code_label: parsed_map},
            num_questions=n_questions,
            valid_options=valid_opts,
            source="direct_text",
        )

    grouped: List[Tuple[str, int, List[Tuple[int, str]]]] = []
    seen_codes: set[str] = set()
    for (line_no, line_text), header in zip(lines_with_no, header_matches):
        if header is not None:
            code, inline_body = header
            if not code:
                raise AnswerKeyError(f"Dòng {line_no}: mã đề không được để trống.")
            if code in seen_codes:
                raise AnswerKeyError(f"Dòng {line_no}: mã đề '{code}' bị trùng lặp.")
            seen_codes.add(code)
            body_lines: List[Tuple[int, str]] = (
                [(line_no, inline_body)] if inline_body else []
            )
            grouped.append((code, line_no, body_lines))
        else:
            if not grouped:
                raise AnswerKeyError(
                    f"Dòng {line_no}: thiếu tiêu đề mã đề trước dòng đáp án ({line_text!r})."
                )
            grouped[-1][2].append((line_no, line_text))

    keys_by_code: Dict[str, Dict[int, str]] = {}
    for code, header_line, body_lines in grouped:
        if not body_lines:
            raise AnswerKeyError(
                f"Mã đề '{code}' (dòng {header_line}): không có đáp án đi kèm."
            )
        keys_by_code[code] = _parse_single_code_lines(
            body_lines,
            n_questions,
            valid_opts,
            code,
        )

    return AnswerKeySet(
        keys_by_code=keys_by_code,
        num_questions=n_questions,
        valid_options=valid_opts,
        source="direct_text",
    )


def _extract_file_bytes_and_ext(
    file_path_or_bytes: AnswerFileSource,
    filename: Optional[str],
) -> Tuple[bytes, str, str]:
    """Read raw bytes and resolve (resolved_filename, lower_extension)."""
    resolved_name = filename or ""

    if isinstance(file_path_or_bytes, (str, Path)):
        path = Path(file_path_or_bytes)
        if not resolved_name:
            resolved_name = path.name
        if not path.is_file():
            raise AnswerKeyError(f"Không tìm thấy file đáp án: '{path}'.")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise AnswerKeyError(f"Không thể đọc file đáp án '{path}': {exc}") from exc
    elif isinstance(file_path_or_bytes, (bytes, bytearray)):
        data = bytes(file_path_or_bytes)
    elif hasattr(file_path_or_bytes, "read"):
        if not resolved_name:
            resolved_name = str(getattr(file_path_or_bytes, "name", "") or "")
        if hasattr(file_path_or_bytes, "seek"):
            try:
                file_path_or_bytes.seek(0)
            except OSError:
                pass
        raw = file_path_or_bytes.read()
        data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    else:
        raise AnswerKeyError(
            f"Nguồn file đáp án không hợp lệ: {type(file_path_or_bytes).__name__}."
        )

    if not data:
        raise AnswerKeyError(f"File đáp án '{resolved_name or '<bytes>'}' đang rỗng.")

    ext = Path(resolved_name).suffix.lower() if resolved_name else ""
    if ext not in SUPPORTED_ANSWER_FILE_EXTENSIONS:
        raise AnswerKeyError(
            f"Định dạng file đáp án không được hỗ trợ ({ext or 'không rõ'}). "
            f"Chỉ hỗ trợ: {', '.join(sorted(SUPPORTED_ANSWER_FILE_EXTENSIONS))}."
        )
    return data, resolved_name or f"answer_key{ext}", ext


def _decode_csv_text(data: bytes, filename: str) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1258", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AnswerKeyError(f"Không thể giải mã ký tự file CSV '{filename}'.")


def _read_csv_rows(data: bytes, filename: str) -> List[Tuple[int, List[str]]]:
    text = _decode_csv_text(data, filename)
    sample = "\n".join(text.splitlines()[:10])
    delimiter = ","
    if sample.strip():
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            delimiter = dialect.delimiter
        except csv.Error:
            first_line = sample.splitlines()[0]
            counts = {d: first_line.count(d) for d in (",", ";", "\t")}
            best_delim = max(counts, key=lambda k: counts[k])
            if counts[best_delim] > 0:
                delimiter = best_delim

    rows: List[Tuple[int, List[str]]] = []
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    for row_idx, raw_row in enumerate(reader, start=1):
        formatted = [_format_cell_str(cell) for cell in raw_row]
        if any(cell != "" for cell in formatted):
            rows.append((row_idx, formatted))
    return rows


def _read_xlsx_rows(data: bytes, filename: str) -> List[Tuple[int, List[str]]]:
    try:
        wb = openpyxl.load_workbook(
            io.BytesIO(data),
            data_only=True,
            read_only=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise AnswerKeyError(f"Không thể mở file Excel '{filename}': {exc}") from exc

    try:
        ws = wb.active
        if ws is None:
            raise AnswerKeyError(f"File Excel '{filename}' không có sheet nào.")
        rows: List[Tuple[int, List[str]]] = []
        for row_idx, raw_row in enumerate(ws.iter_rows(values_only=True), start=1):
            formatted = [_format_cell_str(cell) for cell in raw_row]
            if any(cell != "" for cell in formatted):
                rows.append((row_idx, formatted))
        return rows
    finally:
        wb.close()


def _trim_empty_trailing_columns(
    rows: List[Tuple[int, List[str]]],
) -> List[Tuple[int, List[str]]]:
    max_col = 0
    for _, cells in rows:
        for idx in range(len(cells) - 1, -1, -1):
            if cells[idx] != "":
                max_col = max(max_col, idx + 1)
                break
    if max_col == 0:
        return []
    return [
        (row_idx, cells[:max_col] + [""] * max(0, max_col - len(cells)))
        for row_idx, cells in rows
    ]


def _extract_horizontal_question_number(norm_header: str) -> Optional[int]:
    m = _HORIZONTAL_Q_HEADER_RE.match(norm_header)
    if not m:
        return None
    q_str = m.group(1) or m.group(2)
    return int(q_str)


def _parse_question_number_cell(
    raw_cell: str,
    row_idx: int,
    col_header: str,
    col_letter: str,
    num_questions: int,
) -> int:
    m = _QUESTION_CELL_RE.match(raw_cell.strip())
    if not m:
        raise AnswerKeyError(
            f"Dòng {row_idx}, cột '{col_header}' ({col_letter}): "
            f"số câu không hợp lệ ({raw_cell!r})."
        )
    q_num = int(m.group(1))
    if q_num < 1 or q_num > num_questions:
        raise AnswerKeyError(
            f"Dòng {row_idx}, cột '{col_header}' ({col_letter}): "
            f"số câu {q_num} nằm ngoài phạm vi 1..{num_questions}."
        )
    return q_num


def _parse_vertical_table(
    header_row_idx: int,
    headers: List[str],
    norm_headers: List[str],
    data_rows: List[Tuple[int, List[str]]],
    q_col_idx: int,
    num_questions: int,
    valid_opts: Tuple[str, ...],
) -> Dict[str, Dict[int, str]]:
    """Parse vertical layout: question column ('Cau') + one or more exam code columns."""
    code_columns: List[Tuple[int, str, str]] = []
    seen_codes: set[str] = set()

    for idx, (raw_h, norm_h) in enumerate(zip(headers, norm_headers)):
        if idx == q_col_idx:
            continue
        if not raw_h:
            raise AnswerKeyError(
                f"Dòng {header_row_idx}, cột {get_column_letter(idx + 1)}: "
                f"tiêu đề cột mã đề bị trống."
            )
        code = "DEFAULT" if norm_h in _SINGLE_KEY_ANSWER_HEADERS else raw_h.strip()
        if code in seen_codes:
            raise AnswerKeyError(
                f"Dòng {header_row_idx}, cột {get_column_letter(idx + 1)}: "
                f"trùng lặp cột mã đề '{code}'."
            )
        seen_codes.add(code)
        code_columns.append((idx, code, raw_h))

    if not code_columns:
        raise AnswerKeyError(
            f"Dòng {header_row_idx}: không tìm thấy cột mã đề nào bên cạnh cột '{headers[q_col_idx]}'."
        )

    valid_set = set(valid_opts)
    keys_by_code: Dict[str, Dict[int, str]] = {code: {} for _, code, _ in code_columns}
    seen_questions: set[int] = set()
    q_col_letter = get_column_letter(q_col_idx + 1)

    for row_idx, cells in data_rows:
        q_raw = cells[q_col_idx]
        if not q_raw:
            raise AnswerKeyError(
                f"Dòng {row_idx}, cột '{headers[q_col_idx]}' ({q_col_letter}): thiếu số câu."
            )
        q_num = _parse_question_number_cell(
            q_raw,
            row_idx,
            headers[q_col_idx],
            q_col_letter,
            num_questions,
        )
        if q_num in seen_questions:
            raise AnswerKeyError(
                f"Dòng {row_idx}, cột '{headers[q_col_idx]}' ({q_col_letter}): "
                f"trùng lặp câu {q_num}."
            )
        seen_questions.add(q_num)

        for col_idx, code, col_header in code_columns:
            col_letter = get_column_letter(col_idx + 1)
            raw_opt = cells[col_idx]
            opt = normalize_answer_option(raw_opt)
            if not opt:
                raise AnswerKeyError(
                    f"Dòng {row_idx}, cột '{col_header}' ({col_letter}), câu {q_num}: "
                    f"thiếu đáp án cho mã đề '{code}'."
                )
            if opt not in valid_set:
                raise AnswerKeyError(
                    f"Dòng {row_idx}, cột '{col_header}' ({col_letter}), câu {q_num}: "
                    f"đáp án {raw_opt!r} không hợp lệ cho mã đề '{code}' "
                    f"(cho phép: {', '.join(valid_opts)})."
                )
            keys_by_code[code][q_num] = opt

    return {
        code: _validate_complete_answer_map(
            ans_map,
            num_questions,
            valid_opts,
            f"Mã đề '{code}'",
        )
        for code, ans_map in keys_by_code.items()
    }


def _parse_horizontal_table(
    header_row_idx: int,
    headers: List[str],
    norm_headers: List[str],
    data_rows: List[Tuple[int, List[str]]],
    code_col_idx: int,
    num_questions: int,
    valid_opts: Tuple[str, ...],
) -> Dict[str, Dict[int, str]]:
    """Parse horizontal layout: 'Ma_De' column + question columns 'Q1..QN' / 'Cau_1..Cau_N'."""
    q_columns: List[Tuple[int, int, str]] = []
    seen_q_cols: set[int] = set()

    for idx, (raw_h, norm_h) in enumerate(zip(headers, norm_headers)):
        if idx == code_col_idx:
            continue
        q_num = _extract_horizontal_question_number(norm_h)
        col_letter = get_column_letter(idx + 1)
        if q_num is None:
            raise AnswerKeyError(
                f"Dòng {header_row_idx}, cột '{raw_h}' ({col_letter}): "
                f"không nhận diện được cột câu hỏi (dùng Q1..Q{num_questions} hoặc Cau_1..Cau_{num_questions})."
            )
        if q_num < 1 or q_num > num_questions:
            raise AnswerKeyError(
                f"Dòng {header_row_idx}, cột '{raw_h}' ({col_letter}): "
                f"số câu {q_num} vượt phạm vi 1..{num_questions}."
            )
        if q_num in seen_q_cols:
            raise AnswerKeyError(
                f"Dòng {header_row_idx}, cột '{raw_h}' ({col_letter}): "
                f"trùng lặp cột câu {q_num}."
            )
        seen_q_cols.add(q_num)
        q_columns.append((idx, q_num, raw_h))

    missing_cols = [q for q in range(1, num_questions + 1) if q not in seen_q_cols]
    if missing_cols:
        preview = ", ".join(str(q) for q in missing_cols[:10])
        suffix = "..." if len(missing_cols) > 10 else ""
        raise AnswerKeyError(
            f"Dòng {header_row_idx}: thiếu {len(missing_cols)} cột câu hỏi "
            f"(câu: {preview}{suffix}; cần đủ 1..{num_questions})."
        )

    valid_set = set(valid_opts)
    keys_by_code: Dict[str, Dict[int, str]] = {}
    code_col_letter = get_column_letter(code_col_idx + 1)

    for row_idx, cells in data_rows:
        code = cells[code_col_idx].strip()
        if not code:
            raise AnswerKeyError(
                f"Dòng {row_idx}, cột '{headers[code_col_idx]}' ({code_col_letter}): "
                f"mã đề không được để trống."
            )
        if code in keys_by_code:
            raise AnswerKeyError(
                f"Dòng {row_idx}, cột '{headers[code_col_idx]}' ({code_col_letter}): "
                f"mã đề '{code}' bị trùng lặp."
            )

        ans_map: Dict[int, str] = {}
        for col_idx, q_num, col_header in q_columns:
            col_letter = get_column_letter(col_idx + 1)
            raw_opt = cells[col_idx]
            opt = normalize_answer_option(raw_opt)
            if not opt:
                raise AnswerKeyError(
                    f"Dòng {row_idx}, cột '{col_header}' ({col_letter}): "
                    f"thiếu đáp án câu {q_num} cho mã đề '{code}'."
                )
            if opt not in valid_set:
                raise AnswerKeyError(
                    f"Dòng {row_idx}, cột '{col_header}' ({col_letter}): "
                    f"đáp án {raw_opt!r} không hợp lệ cho mã đề '{code}', câu {q_num} "
                    f"(cho phép: {', '.join(valid_opts)})."
                )
            ans_map[q_num] = opt

        keys_by_code[code] = {q: ans_map[q] for q in range(1, num_questions + 1)}

    return keys_by_code


def parse_answer_file(
    file_path_or_bytes: AnswerFileSource,
    filename: Optional[str] = None,
    num_questions: Optional[int] = None,
    valid_options: Sequence[str] = ("A", "B", "C", "D"),
) -> AnswerKeySet:
    """Parse standard answer keys from a CSV or XLSX file (vertical or horizontal layout).

    Supported table layouts:
      1. Vertical (columns per exam code): question column (`Cau`, `Question`, `STT`, ...)
         plus one or more exam code columns (`101`, `102`, ... or `Dap_An` for `DEFAULT`).
      2. Horizontal (rows per exam code): exam code column (`Ma_De`, `Exam_Code`, ...)
         plus question columns (`Q1..QN`, `Cau_1..Cau_N`, or `1..N`).
    """
    n_questions = _validate_num_questions(num_questions)
    valid_opts = _normalize_valid_options(valid_options)
    data, resolved_name, ext = _extract_file_bytes_and_ext(file_path_or_bytes, filename)

    raw_rows = (
        _read_csv_rows(data, resolved_name)
        if ext == ".csv"
        else _read_xlsx_rows(data, resolved_name)
    )
    rows = _trim_empty_trailing_columns(raw_rows)
    if not rows:
        raise AnswerKeyError(f"File đáp án '{resolved_name}' không có dữ liệu.")
    if len(rows) < 2:
        raise AnswerKeyError(
            f"File đáp án '{resolved_name}' chỉ có dòng tiêu đề, chưa có dữ liệu đáp án."
        )

    header_row_idx, headers = rows[0]
    norm_headers = [_normalize_header_name(h) for h in headers]
    data_rows = rows[1:]

    exam_code_col_idx = next(
        (i for i, h in enumerate(norm_headers) if h in _EXAM_CODE_HEADERS),
        None,
    )
    vertical_q_col_idx = next(
        (i for i, h in enumerate(norm_headers) if h in _VERTICAL_QUESTION_HEADERS),
        None,
    )

    if exam_code_col_idx is not None:
        other_q_matches = [
            _extract_horizontal_question_number(h) is not None
            for i, h in enumerate(norm_headers)
            if i != exam_code_col_idx
        ]
        if other_q_matches and any(other_q_matches):
            keys_by_code = _parse_horizontal_table(
                header_row_idx,
                headers,
                norm_headers,
                data_rows,
                exam_code_col_idx,
                n_questions,
                valid_opts,
            )
            return AnswerKeySet(
                keys_by_code=keys_by_code,
                num_questions=n_questions,
                valid_options=valid_opts,
                source=ext.lstrip("."),
            )

    if vertical_q_col_idx is not None:
        keys_by_code = _parse_vertical_table(
            header_row_idx,
            headers,
            norm_headers,
            data_rows,
            vertical_q_col_idx,
            n_questions,
            valid_opts,
        )
        return AnswerKeySet(
            keys_by_code=keys_by_code,
            num_questions=n_questions,
            valid_options=valid_opts,
            source=ext.lstrip("."),
        )

    raise AnswerKeyError(
        f"Không nhận diện được cấu trúc bảng trong '{resolved_name}' "
        f"(tiêu đề dòng {header_row_idx}: {headers}). "
        f"Vui lòng dùng cột 'Cau' + các cột mã đề ('101', '102'...) "
        f"hoặc cột 'Ma_De' + các cột 'Q1..Q{n_questions}' / 'Cau_1..Cau_{n_questions}'."
    )
