# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
from fuser import sweep
from fuser.config_parser import FuserConfigSchema
from fuser.sweep import expand_fuser_configs, iter_variants
from helpers.chip_architecture import ChipArchitecture

BASE = {
    "operands": [
        {"name": "input_A", "dims": [32, 32], "format": ["Float16_b"], "rtol": 0.016},
        {"name": "out", "dims": [32, 32], "format": "Float16_b"},
    ],
    "operations": [
        {
            "math": [
                {"type": "Fpu", "unpack_to_dest": False, "block_size": [32, 32]},
                {"type": "UnarySfpu", "operation": "Abs"},
            ],
        }
    ],
}


def _with_variants(variants):
    return {**deepcopy(BASE), "variants": variants}


def test_without_variants_yields_the_definition():
    assert list(iter_variants("case", BASE)) == [("case", BASE)]


def test_variants_overlay_the_shared_definition():
    definition = _with_variants(
        {
            "dest16": {"dest_acc": False},
            "dest32": {
                "dest_acc": True,
                "operands": {"out": {"format": "Float32", "rtol": 0.01}},
                "operations": [{"math": [{"unpack_to_dest": True}]}],
            },
        }
    )
    snapshot = deepcopy(definition)
    variants = dict(iter_variants("quasar/case", definition))
    assert list(variants) == ["quasar/case_dest16", "quasar/case_dest32"]
    assert variants["quasar/case_dest16"] == {**BASE, "dest_acc": False}

    dest32 = variants["quasar/case_dest32"]
    assert dest32["dest_acc"] is True
    assert dest32["operands"][0] == BASE["operands"][0]
    assert dest32["operands"][1] == {
        "name": "out",
        "dims": [32, 32],
        "format": "Float32",
        "rtol": 0.01,
    }
    fpu, sfpu = dest32["operations"][0]["math"]
    assert fpu == {"type": "Fpu", "unpack_to_dest": True, "block_size": [32, 32]}
    assert sfpu == BASE["operations"][0]["math"][1]
    assert definition == snapshot, "variants must not modify the shared definition"


def test_variant_name_prefixes_the_sweep_suffix():
    definition = _with_variants(
        {"dest16": {"dest_acc": False}, "dest32": {"dest_acc": True}}
    )
    definition["operands"][0]["format"] = ["Float16_b", "Float32"]
    names = [name for name, _ in expand_fuser_configs("case", definition)]
    assert names == [
        "case_dest16__operand1_format_Float16_b",
        "case_dest16__operand1_format_Float32",
        "case_dest32__operand1_format_Float16_b",
        "case_dest32__operand1_format_Float32",
    ]


@pytest.mark.parametrize(
    "variants, message",
    [
        ({}, "non-empty mapping"),
        ([{"dest_acc": True}], "non-empty mapping"),
        ({"dest32": True}, "must be a mapping"),
        ({"dest 32": {}}, "name must be"),
        ({"dest32_": {}}, "name must be"),
        ({"dest32": {"supported_archs": ["quasar"]}}, "cannot override"),
        ({"dest32": {"variants": {}}}, "cannot override"),
        ({"dest32": {"operands": {"missing": {"format": "Float32"}}}}, "missing"),
        ({"dest32": {"operands": [{"format": "Float32"}]}}, "operand names"),
        ({"dest32": {"operations": [{}, {}]}}, "more entries"),
    ],
    ids=[
        "empty",
        "list",
        "not_mapping",
        "space_in_name",
        "trailing_underscore",
        "arch_key",
        "nested_variants",
        "unknown_operand",
        "operands_list",
        "too_many_stages",
    ],
)
def test_invalid_variants_are_rejected(variants, message):
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match=message
    ):
        list(iter_variants("case", _with_variants(variants)))


# Float32 unpacked straight to a 16-bit Dest is rejected on every architecture.
DATACOPY = {
    "dest_acc": False,
    "operands": [
        {"name": "input_A", "dims": [32, 32], "format": "Float32"},
        {"name": "out", "dims": [32, 32], "format": "Float32"},
    ],
    "operations": [
        {
            "math": [
                {
                    "type": "Fpu",
                    "in0": "input_A",
                    "operation": "Datacopy",
                    "unpacker": "UnpackerA",
                    "math_fidelity": "LoFi",
                    "unpack_to_dest": False,
                    "block_size": [32, 32],
                }
            ],
            "pack": [{"output": "out", "packer": "Packer", "block_size": [32, 32]}],
        }
    ],
}


def _unpack_to_dest(value):
    return {"operations": [{"math": [{"unpack_to_dest": value}]}]}


def _validated(variants):
    definition = {**deepcopy(DATACOPY), "variants": variants}
    return [name for name, _ in sweep.validated_fuser_configs("case", definition)]


@pytest.fixture
def blackhole(monkeypatch):
    monkeypatch.setattr(
        sweep, "get_chip_architecture", lambda: ChipArchitecture.BLACKHOLE
    )


def test_variant_without_sweep_reraises(blackhole):
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match="Validation failed for case_bad"
    ):
        _validated({"good": {}, "bad": _unpack_to_dest(True)})


def test_variant_with_sweep_filters_rejected_cases(blackhole):
    assert _validated({"good": {}, "swept": _unpack_to_dest([False, True])}) == [
        "case_good",
        "case_swept__op1_math1_unpack_to_dest_False",
    ]


@pytest.mark.parametrize(
    "overlay",
    [
        _unpack_to_dest([True]),
        {"operands": {"out": {"format": ["Float32"], "rtoll": 0.1}}},
    ],
    ids=["all_rejected", "overlay_typo"],
)
def test_empty_variant_raises_next_to_a_valid_sibling(blackhole, overlay):
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match=r"Fuser sweep 'case_bad' has no valid cases \(1 rejected\)"
    ):
        _validated({"good": {}, "bad": overlay})


def test_duplicate_case_names_across_yamls_raise(monkeypatch, tmp_path, blackhole):
    definitions = {
        "foo": {**deepcopy(DATACOPY), "variants": {"bar": {}}},
        "foo_bar": deepcopy(DATACOPY),
    }
    monkeypatch.setattr(sweep, "FUSER_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(sweep, "_log_fuser_to_file", lambda: None)
    monkeypatch.setattr(
        FuserConfigSchema, "load_definition", staticmethod(definitions.__getitem__)
    )
    paths = [tmp_path / f"{name}.yaml" for name in definitions]
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match="'foo_bar' from 'foo_bar' duplicates a case from 'foo'"
    ):
        sweep.collect_fuser_cases(paths)
    assert list(sweep.collect_fuser_cases(paths[:1])) == ["foo_bar"]
