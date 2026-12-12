# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hardware free: LLK_SIZE_MODE is an explicit define with default 0, never derived from the program.

llk_kernel_flags.h reads the define a program factory sets and defaults it to 0 (main's code for a kernel that sets none). The
header must not compute it from the CB count, the formats or another factory define, and each in-tree factory of a program near
the kernel config buffer limit must set it on its compute kernel. usage: python3 test_kernel_flags_size_mode.py (or pytest).
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
FLAGS = REPO / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_kernel_flags.h"
OPS = REPO / "ttnn/cpp/ttnn/operations"
FACTORIES = [
    "transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp",
    "experimental/gemma4/sliding_ring_sdpa/device/sliding_ring_sdpa_program_factory.cpp",
    "experimental/deepseek_prefill/hybrid_routed_expert_ffn/device/hybrid_half_merge.cpp",
    "transformer/chunk_gated_delta_rule/device/chunk_gdn_compute_config.hpp",
    "transformer/chunk_gated_delta_rule/device/chunk_gdn_mono_program_factory.cpp",
]


def test_default_is_zero_and_not_derived():
    text = FLAGS.read_text()
    defs = re.findall(r"#define\s+LLK_SIZE_MODE\b[ \t]*([^\n]*)", text)
    assert defs == [
        "0"
    ], f"LLK_SIZE_MODE must have the single definition 0, found {defs}"
    assert re.search(
        r"#ifndef\s+LLK_SIZE_MODE\s*\n#define\s+LLK_SIZE_MODE\s+0", text
    ), "the default must be guarded by #ifndef"


def test_factories_set_it_on_the_compute_kernel():
    if not (REPO / "ttnn/CMakeLists.txt").is_file():
        pytest.skip(
            "ttnn sources are not part of this checkout (tt-llk / tt_metal/hw archive)"
        )
    for rel in FACTORIES:
        assert (
            '"LLK_SIZE_MODE", "1"' in (OPS / rel).read_text()
        ), f"{rel} does not set LLK_SIZE_MODE"


if __name__ == "__main__":
    test_default_is_zero_and_not_derived()
    test_factories_set_it_on_the_compute_kernel()
    print("ok")
