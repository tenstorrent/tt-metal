# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
from fuser.sweep import expand_fuser_configs, iter_variants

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
