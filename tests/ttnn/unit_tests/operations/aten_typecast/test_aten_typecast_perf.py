# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-measurement driver for aten_typecast (run under scripts/run_safe_pytest.sh --profile; this
checkout's script does not accept --no-py-zones).

One call per (shape, direction): device kernel time has no warm-up transient. Correctness is still asserted
(exact), so a profiled run cannot report a number for a wrong kernel; but the --profile wrapper masks the exit code,
so correctness is gated by the plain acceptance run, not this file.
"""

import pytest
import torch
import ttnn

from ttnn.operations.aten_typecast import aten_typecast

_TORCH = {"float32": torch.float32, "bfloat16": torch.bfloat16, "int32": torch.int32}
_TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32}

# Only cells of more than 32 tiles are measured (eval/prompts/perf_rules.txt); the decode calls (1, 1, 1024) and
# (1, 1, 16, 128) are 32 and 4 tiles, so they only have to pass the golden suite and are not timed here.
PERF_SHAPES = [
    pytest.param((1, 128, 3072), id="prefill_3072"),  # 384 tiles
    pytest.param((1, 128, 1024), id="prefill_1024"),  # 128 tiles
    pytest.param((1, 1, 2048, 2048), id="large_4096_tiles"),  # 4096 tiles, multi-block cores
]
DIRECTIONS = [("bfloat16", "float32"), ("float32", "bfloat16")]


@pytest.mark.parametrize("src,dst", DIRECTIONS, ids=[f"{s}-{d}" for s, d in DIRECTIONS])
@pytest.mark.parametrize("shape", PERF_SHAPES)
def test_aten_typecast_perf(device, shape, src, dst):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(shape), x.to(_TORCH[dst]))


# Refinement 1 recipes (trunc, i2f, i2f + rne_bf16, int32 copy) at the golden pair-grid shape (2, 3, 64, 512), 192 tiles:
# the "one R1 recipe" entry of the R3 / R5 no-regression guard set.
R1_SHAPE = (2, 3, 64, 512)
R1_DIRECTIONS = [
    ("float32", "int32"),
    ("bfloat16", "int32"),
    ("int32", "float32"),
    ("int32", "bfloat16"),
    ("int32", "int32"),
]


@pytest.mark.parametrize("src,dst", R1_DIRECTIONS, ids=[f"{s}-{d}" for s, d in R1_DIRECTIONS])
def test_aten_typecast_perf_int32(device, src, dst):
    torch.manual_seed(0)
    if src == "int32":
        x = torch.randint(-(2**31), 2**31 - 1, R1_SHAPE, dtype=torch.int32)
    else:
        x = (torch.randn(R1_SHAPE, dtype=torch.float32) * 1000).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(R1_SHAPE), x.to(_TORCH[dst]))
