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
SET = r'"LLK_SIZE_MODE", "1"\);'
# Per factory file, the places that must set the define, each pinned to its compute kernel descriptor.
FACTORIES = {
    # compute_kernel.defines ... compute_kernel.config = ComputeConfigDescriptor{...}
    "transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp": [
        r"compute_kernel\.defines\.emplace_back\("
        + SET
        + r"\s*compute_kernel\.config = ComputeConfigDescriptor\{"
    ],
    "experimental/gemma4/sliding_ring_sdpa/device/sliding_ring_sdpa_program_factory.cpp": [
        r"compute_kernel\.defines\.emplace_back\("
        + SET
        + r"\s*compute_kernel\.config = ComputeConfigDescriptor\{"
    ],
    # the merged kernels of the compute processor class only
    "experimental/deepseek_prefill/hybrid_routed_expert_ffn/device/hybrid_half_merge.cpp": [
        r"if \(kernel\.config\.index\(\) == compute_role\(\)\) \{\s*kernel\.defines\.emplace_back\("
        + SET
    ],
    # the defines of chunk_gdn_prep, used on the compute kernel of the fused and the phased factory
    "transformer/chunk_gated_delta_rule/device/chunk_gdn_compute_config.hpp": [
        r"gdn_prep_defines\(.*?\sdefines\.emplace_back\(" + SET + r"\s*return defines;"
    ],
    "transformer/chunk_gated_delta_rule/device/chunk_gdn_fused_program_factory.cpp": [
        r'KernelDescriptor prep_compute\{\s*\.kernel_source = kdir \+ "compute/chunk_gdn_prep\.cpp",.{0,300}?\.defines = gdn_prep_defines\('
    ],
    "transformer/chunk_gated_delta_rule/device/chunk_gdn_phased_program_factory.cpp": [
        r'compute\.kernel_source = kdir \+ "compute/chunk_gdn_prep\.cpp";.{0,800}?compute\.defines = gdn_prep_defines\('
    ],
    "transformer/chunk_gated_delta_rule/device/chunk_gdn_mono_program_factory.cpp": [
        r"compute\.config = gdn_compute_config\([^;]*;(?:\s*//[^\n]*)*\s*compute\.defines\.emplace_back\("
        + SET
    ],
}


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
    for rel, patterns in FACTORIES.items():
        text = (OPS / rel).read_text()
        for pattern in patterns:
            assert re.search(
                pattern, text, re.S
            ), f"{rel} does not set LLK_SIZE_MODE on its compute kernel: {pattern}"


if __name__ == "__main__":
    test_default_is_zero_and_not_derived()
    test_factories_set_it_on_the_compute_kernel()
    print("ok")
