# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time of the DRAM-sharded decode matmul with 1, 2 or 3 readers per DRAM bank (Task 65.4), one Blackhole chip.

Case ids: <shape>-readers<N>, e.g. upstream4096x6144-readers2. test_profile_dram_readers runs one call checked
against torch (PCC), 2 warm-up calls, then 3 profiled calls between the PROFILE_START / PROFILE_END signposts. Run
each case in its own process (Tracy post-processing fails on mixed runs), then summarize the runs together:

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_dram_readers.py -k upstream4096x6144-readers1
    python models/demos/qwen38_flash_next/perf/analyze_profile_moe.py --calls 3 \
        generated/profiler/reports/<readers1 run> generated/profiler/reports/<readers2 run> ...

test_dram_readers_identical (no Tracy needed) runs 1, 2 and 3 readers on the same inputs in one process and checks
that the outputs are bit-identical.
"""
import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole

WARMUP_CALLS = 2
PROFILED_CALLS = 3
READERS = (1, 2, 3)
M = 32  # one tile row: decode
# (K, N) per shape id. upstream4096x6144: the fused-QKV shape upstream measured on P150, bf8 HiFi2: 103.5 -> 64.7 us
# with 1 -> 2 readers (tenstorrent/tt-metal f2c0b2623f).
SHAPES = {"upstream4096x6144": (4096, 6144)}
ACT_GRID = (8, 2)  # cores that hold the sharded activation and output: K and N split over 16 cores


def _setup(device, K, N, readers):
    """Inputs (seeded, so every reader count gets the same ones), device tensors and the matmul call."""
    banks = device.dram_grid_size().x
    if N % (ttnn.TILE_SIZE * banks * readers):
        pytest.skip(f"N={N} does not split into {banks} banks x {readers} readers of whole tiles")
    cores = ACT_GRID[0] * ACT_GRID[1]

    torch.manual_seed(0)
    a = torch.randn(1, 1, M, K).bfloat16().float()
    w = torch.randn(1, 1, K, N).bfloat16().float()

    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    w_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [K, N // banks], ttnn.ShardOrientation.ROW_MAJOR),
    )
    w_t = ttnn.from_torch(w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=w_memcfg)
    a_t = ttnn.from_torch(
        a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a_t = ttnn.interleaved_to_sharded(
        a_t, ACT_GRID, [M, K // cores], ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.ShardOrientation.ROW_MAJOR
    )

    program_config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=K // cores // ttnn.TILE_SIZE // 4,
        per_core_M=M // ttnn.TILE_SIZE,
        per_core_N=N // cores // ttnn.TILE_SIZE,
        fused_activation=None,
        num_workers_per_dram_bank=readers,
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    def call():
        return ttnn.matmul(
            a_t,
            w_t,
            program_config=program_config,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=compute_config,
        )

    return (a @ w), (a_t, w_t), call


def _to_torch(out):
    host = ttnn.to_torch(ttnn.sharded_to_interleaved(out, ttnn.DRAM_MEMORY_CONFIG))
    ttnn.deallocate(out)
    return host


@pytest.mark.parametrize("readers", READERS, ids=[f"readers{r}" for r in READERS])
@pytest.mark.parametrize("shape", list(SHAPES), ids=list(SHAPES))
def test_profile_dram_readers(device, shape, readers):
    if not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    K, N = SHAPES[shape]
    golden, inputs, call = _setup(device, K, N, readers)

    passing, pcc = comp_pcc(golden, _to_torch(call()), 0.999)
    logger.info(f"{shape} readers={readers}: {pcc}")
    assert passing, pcc

    for _ in range(WARMUP_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(device)
    signpost("PROFILE_START")
    for _ in range(PROFILED_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(device)
    signpost("PROFILE_END")

    for t in inputs:
        ttnn.deallocate(t)


@pytest.mark.parametrize("shape", list(SHAPES), ids=list(SHAPES))
def test_dram_readers_identical(device, shape):
    if not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    K, N = SHAPES[shape]
    outs = {}
    for readers in READERS:
        _, inputs, call = _setup(device, K, N, readers)
        outs[readers] = _to_torch(call())
        for t in inputs:
            ttnn.deallocate(t)
    for readers in READERS[1:]:
        diff = (outs[readers] - outs[1]).abs().max().item()
        logger.info(f"{shape} readers={readers} vs readers=1: max abs diff {diff}")
        assert torch.equal(outs[readers], outs[1]), f"readers={readers} differs from readers=1 (max abs {diff})"
