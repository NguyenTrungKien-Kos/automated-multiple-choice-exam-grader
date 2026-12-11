"""Unit tests for TemplateSchema validation, JSON serialization, and 12 presets."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from src.exceptions import TemplateMismatchError
from src.templates.presets import (
    QUESTION_TYPE_OPTIONS,
    SUPPORTED_QUESTION_COUNTS,
    build_preset_template,
    generate_all_preset_templates,
    get_preset_id,
)
from src.templates.schema import (
    load_template_json,
    load_template_json_str,
    save_template_json,
)


def test_all_12_presets_valid_and_non_overlapping() -> None:
    """All 12 presets (4 counts x 3 option types) validate cleanly with non-overlapping bubbles."""
    presets = generate_all_preset_templates()
    assert len(presets) == 12

    for num_q in SUPPORTED_QUESTION_COUNTS:
        for q_type, expected_opts in QUESTION_TYPE_OPTIONS.items():
            tpl_id = get_preset_id(num_q, q_type)
            assert tpl_id in presets
            tpl = presets[tpl_id]
            tpl.validate()

            assert tpl.total_questions == num_q
            assert tpl.options == expected_opts
            assert tpl.student_id_block.num_digits == 6
            assert tpl.exam_code_block.num_digits == 3

            q_map = tpl.get_question_centers_px()
            assert sorted(q_map.keys()) == list(range(1, num_q + 1))

            # Verify no two bubbles across the entire sheet touch or overlap
            all_bubbles = []
            w = tpl.canonical_width
            sid_r = tpl.norm_to_px_radius(tpl.student_id_block.bubble_radius)
            for col in tpl.get_digit_grid_centers_px(tpl.student_id_block):
                for pt in col:
                    all_bubbles.append((pt, sid_r))
            code_r = tpl.norm_to_px_radius(tpl.exam_code_block.bubble_radius)
            for col in tpl.get_digit_grid_centers_px(tpl.exam_code_block):
                for pt in col:
                    all_bubbles.append((pt, code_r))
            for q_num, items in q_map.items():
                assert [opt for opt, _, _ in items] == expected_opts
                for _, pt, r in items:
                    all_bubbles.append((pt, r))
                    assert 0 < pt[0] - r and pt[0] + r < w
                    assert 0 < pt[1] - r and pt[1] + r < tpl.canonical_height

            for i in range(len(all_bubbles)):
                (x1, y1), r1 = all_bubbles[i]
                for j in range(i + 1, len(all_bubbles)):
                    (x2, y2), r2 = all_bubbles[j]
                    assert math.hypot(x2 - x1, y2 - y1) > (r1 + r2)


def test_committed_json_configs_load_cleanly() -> None:
    """All 12 JSON preset files in templates_configs/ load and validate."""
    config_dir = Path(__file__).resolve().parent.parent / "templates_configs"
    json_files = sorted(config_dir.glob("*.json"))
    assert len(json_files) == 12
    for json_path in json_files:
        tpl = load_template_json(json_path)
        assert tpl.template_id == json_path.stem


def test_save_and_load_json_roundtrip(tmp_path: Path) -> None:
    """Saving and reloading a template preserves full schema equality."""
    original = build_preset_template(30, "true_false")
    out_file = tmp_path / "nested" / "custom.json"
    saved_path = save_template_json(original, out_file)
    assert saved_path.is_file()

    loaded = load_template_json(saved_path)
    assert loaded == original
    assert loaded.options == ["Đ", "S"]


def test_validation_rejects_duplicate_or_gap_questions() -> None:
    """Duplicate question numbers or numbering gaps raise TemplateMismatchError."""
    tpl = build_preset_template(20, "4_options")

    dup = copy.deepcopy(tpl)
    dup.question_blocks[1].start_q = 10  # overlaps block 1 (1..10)
    dup.question_blocks[1].end_q = 19
    with pytest.raises(TemplateMismatchError, match="Duplicate question"):
        dup.validate()

    gap = copy.deepcopy(tpl)
    gap.question_blocks[1].start_q = 12
    gap.question_blocks[1].end_q = 21
    gap.question_blocks[1].border_rect = None
    with pytest.raises(TemplateMismatchError, match="contiguous"):
        gap.validate()


def test_validation_rejects_out_of_bounds_and_overlapping_blocks() -> None:
    """Out-of-bounds coordinates and overlapping blocks raise TemplateMismatchError."""
    tpl = build_preset_template(20, "4_options")

    oob = copy.deepcopy(tpl)
    oob.question_blocks[0].origin_x = 0.99
    with pytest.raises(TemplateMismatchError):
        oob.validate()

    overlap = copy.deepcopy(tpl)
    overlap.question_blocks[1].origin_x = overlap.question_blocks[0].origin_x
    overlap.question_blocks[1].border_rect = None
    with pytest.raises(TemplateMismatchError, match="Overlapping template regions"):
        overlap.validate()


def test_invalid_preset_or_json_raises_error() -> None:
    """Unsupported preset parameters and malformed JSON raise TemplateMismatchError."""
    with pytest.raises(TemplateMismatchError):
        build_preset_template(25, "4_options")
    with pytest.raises(TemplateMismatchError):
        build_preset_template(20, "5_options")
    with pytest.raises(TemplateMismatchError):
        load_template_json_str("{not valid json")
    with pytest.raises(TemplateMismatchError):
        load_template_json_str('{"template_id": "incomplete"}')
