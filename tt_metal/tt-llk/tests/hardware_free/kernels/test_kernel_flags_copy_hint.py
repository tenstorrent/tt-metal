# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hardware free: LLK_COPY_KERNEL needs the factory's hint and is not derived from the SFPU chain text.

usage: python3 test_kernel_flags_copy_hint.py (or pytest).
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
API = REPO / "tt_metal/hw/ckernels/blackhole/metal/llk_api"
UNARY = REPO / "ttnn/cpp/ttnn/operations/eltwise/unary/common/unary_op_utils.cpp"
HINT_OPS = ["IDENTITY", "BITCAST", "LGAMMA", "HARDSWISH", "LOGSIGMOID"]


def test_hint_defaults_to_zero():
    text = (API / "llk_kernel_flags.h").read_text()
    assert re.search(
        r"#ifndef\s+LLK_COPY_KERNEL_HINT\s*\n#define\s+LLK_COPY_KERNEL_HINT\s+0", text
    )


def test_copy_kernel_reads_the_hint_not_the_chain_text():
    text = (API / "llk_copy_kernel.h").read_text()
    assert "LLK_COPY_KERNEL_HINT" in text
    assert "SFPU_OP_CHAIN" not in text and "#__VA_ARGS__" not in text


def test_unary_factory_sets_it_for_the_copy_ops():
    if not UNARY.is_file():
        pytest.skip(
            "ttnn sources are not part of this checkout (tt-llk / tt_metal/hw archive)"
        )
    text = UNARY.read_text()
    body = text[text.index("get_unary_chain_defines(") :]
    for op in HINT_OPS:
        assert (
            f"case UnaryOpType::{op}"
            in body.split('defines["LLK_COPY_KERNEL_HINT"]')[0][-600:]
        ), op
    assert 'defines["LLK_COPY_KERNEL_HINT"] = "1"' in body


if __name__ == "__main__":
    test_hint_defaults_to_zero()
    test_copy_kernel_reads_the_hint_not_the_chain_text()
    test_unary_factory_sets_it_for_the_copy_ops()
    print("ok")
