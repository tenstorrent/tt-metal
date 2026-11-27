# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN decode projections on one Galaxy chip: interleaved matmuls against DRAM-sharded ones with 1, 2 or 3
readers per DRAM bank (Task 65.4, QWEN38_GDN_DRAM_READERS). Answers what the DRAM-sharded GDN weights pay off.

Per-chip shapes of Qwen3.8-Flash-Next at TP 4 (hidden 2560; 16 key / 48 value heads of 128), one tile row (decode):
  gdn_in   [32, 2560] x [2560, 4120]  qkv | z | a | b
           interleaved: one linear over the folded weight (QWEN38_FUSED_PROJ, qwen36 _col_proj with TTNN's default
                        decode config), result to L1
           dram:        one DRAM-sharded qkvzab matmul (tp_common.sharded_decode_matmul): reshard x to L1, matmul,
                        result to L1 interleaved
  gdn_out  [32, 1536] x [1536, 2560]
           interleaved: the 1D decode config of tt/decode_matmul.py (QWEN38_DECODE_MATMUL_1D), result to DRAM
           dram:        reshard x to L1, DRAM-sharded matmul, result to DRAM

The DRAM-sharded cases time the reshards too (they are part of the price of the layout). As in the model
(model_config._init_gdn_dram_sharded), the gdn_in weight is zero-padded so that each bank's columns split evenly over
the readers (the padded columns are not compared). The model keeps gdn_out interleaved with the 1D config, faster than
any DRAM-sharded variant (Galaxy, main d2b4623305: 14.5 us against 26.1 / 23.0 / 22.9); its dram cases stay to show
it. Its weight fills its banks, so it takes the most readers up to the asked ones that split its 10 tiles per bank
(dram3: 2 readers).

Case ids: <proj>-<variant>, variant interleaved | dram1 | dram2 | dram3. Each case checks its output against torch,
then runs 2 warm-up calls and 3 profiled calls between the PROFILE_START / PROFILE_END signposts. One case per process:

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_gdn_dram_readers.py -k gdn_out-interleaved
    python models/demos/qwen38_flash_next/perf/analyze_profile_moe.py --calls 3 generated/profiler/reports/<run> ...

test_gdn_dram_readers_identical (no Tracy) checks that dram2 and dram3 give the same output as dram1, bit for bit.
"""
import math

import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.qwen38_flash_next.tt import decode_matmul

WARMUP_CALLS = 2
PROFILED_CALLS = 3
M = 32  # one tile row: the row's users at decode
HIDDEN = 2560
# proj -> (K, N)
PROJ = {
    "gdn_in": (HIDDEN, 4120),
    "gdn_out": (1536, HIDDEN),
}
VARIANTS = ("interleaved", "dram1", "dram2", "dram3")


def _readers(proj, N, readers):
    """The readers per bank the model gives the projection (model_config._init_gdn_dram_sharded): the out weight
    fills its banks and takes the most readers up to `readers` that split its tiles per bank."""
    if proj != "gdn_out":
        return readers
    tiles_per_bank = N // tpc.TILE_SIZE // tpc.DRAM_CORES
    return max(r for r in range(1, readers + 1) if tiles_per_bank % r == 0)


def _padded_n(n, readers):
    """Weight width with whole tiles per bank and per reader (the multi-reader kernel splits a bank's shard evenly)."""
    tiles_per_bank = math.ceil(math.ceil(n / tpc.TILE_SIZE) / tpc.DRAM_CORES)
    tiles_per_bank = math.ceil(tiles_per_bank / readers) * readers
    return tiles_per_bank * tpc.DRAM_CORES * tpc.TILE_SIZE


def _inputs(K, N):
    torch.manual_seed(0)
    x = torch.randn(1, 1, M, K).bfloat16().float()
    w = torch.randn(1, 1, K, N).bfloat16().float()
    return x, w


def _setup(device, proj, variant):
    """Device tensors and the call for one case. Returns (golden, call, tensors to free)."""
    assert device.dram_grid_size().x == tpc.DRAM_CORES, "tp_common assumes 8 DRAM banks"
    K, N = PROJ[proj]
    x, w = _inputs(K, N)
    golden = (x @ w)[..., :N]
    x_memcfg = ttnn.L1_MEMORY_CONFIG if proj == "gdn_out" else ttnn.DRAM_MEMORY_CONFIG
    x_t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=x_memcfg)

    if variant == "interleaved":
        w_t = ttnn.from_torch(
            w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        if proj == "gdn_out":
            # As in the model: the out projection's x is K-sharded (matmul_1d_decode interleaves it first, then frees
            # that copy; an x already in L1 interleaved would be freed instead).
            x_sharded = ttnn.to_memory_config(x_t, tpc.create_activation_shard_config(K))
            ttnn.deallocate(x_t)
            x_t = x_sharded
            progcfg_1d = decode_matmul.decode_1d_config(
                K, N, decode_matmul.GDN_OUT_CORE_BUDGET, device.compute_with_storage_grid_size()
            )

            def call():
                return [
                    tpc.matmul_1d_decode(
                        x_t, w_t, progcfg_1d, tpc.COMPUTE_HIFI2, out_memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                ]

        else:

            def call():
                return [
                    ttnn.linear(x_t, w_t, compute_kernel_config=tpc.COMPUTE_HIFI2, memory_config=ttnn.L1_MEMORY_CONFIG)
                ]

        return golden, call, [x_t, w_t]

    readers = _readers(proj, N, int(variant[len("dram") :]))
    n_pad = _padded_n(N, readers)
    w_pad = torch.nn.functional.pad(w, (0, n_pad - N))
    w_t = ttnn.from_torch(
        w_pad,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=tpc.create_dram_sharded_mem_config(K, n_pad),
    )
    progcfg = tpc.create_dram_sharded_matmul_program_config(M, K, n_pad)
    progcfg.num_workers_per_dram_bank = readers
    act_shard = tpc.create_activation_shard_config(K)
    out_memcfg = ttnn.L1_MEMORY_CONFIG if proj == "gdn_in" else ttnn.DRAM_MEMORY_CONFIG

    def call():
        return [
            tpc.sharded_decode_matmul(
                x_t, w_t, tpc.COMPUTE_HIFI2, progcfg, act_shard, None, K, decode_out_memory_config=out_memcfg
            )
        ]

    return golden, call, [x_t, w_t]


def _output(outs, N):
    """The outputs joined along N, padding dropped, on host."""
    host = torch.cat([ttnn.to_torch(o) for o in outs], dim=-1)[..., :N]
    for o in outs:
        ttnn.deallocate(o)
    return host


def _free(tensors):
    for t in tensors:
        ttnn.deallocate(t)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("proj", list(PROJ))
def test_profile_gdn_dram_readers(device, proj, variant):
    if variant not in ("interleaved", "dram1") and not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    golden, call, tensors = _setup(device, proj, variant)

    passing, pcc = comp_pcc(golden, _output(call(), PROJ[proj][1]), 0.999)
    logger.info(f"{proj}-{variant}: {pcc}")
    assert passing, pcc

    for _ in range(WARMUP_CALLS):
        _free(call())
    ttnn.synchronize_device(device)
    signpost("PROFILE_START")
    for _ in range(PROFILED_CALLS):
        _free(call())
    ttnn.synchronize_device(device)
    signpost("PROFILE_END")
    _free(tensors)


@pytest.mark.parametrize("proj", list(PROJ))
def test_gdn_dram_readers_identical(device, proj):
    if not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    N = PROJ[proj][1]
    outs = {}
    for variant in ("dram1", "dram2", "dram3"):
        _, call, tensors = _setup(device, proj, variant)
        outs[variant] = _output(call(), N)
        _free(tensors)
    for variant in ("dram2", "dram3"):
        diff = (outs[variant] - outs["dram1"]).abs().max().item()
        logger.info(f"{proj} {variant} vs dram1: max abs diff {diff}")
        assert torch.equal(outs[variant], outs["dram1"]), f"{proj} {variant} differs from dram1 (max abs {diff})"
