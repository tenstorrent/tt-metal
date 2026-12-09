# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The routed experts' SwiGLU-OAI activation (moe_block/per_core_routed_expert/device/kernels/routed_expert_glu.hpp) on
device over fp32 (gate, up) pairs, as the expert kernel runs it (fp32 dest, SFPU on the pack thread, bf16 out): for
each (2^f polynomial degree, Newton steps) variant, its bf16 outputs against the fp32-accurate variant (5, 2) and
against the exact value, and its SFPU time per tile (logged; the variant is a test-only define). Asserted for the
header's default (the expert kernel's, "default" below, degree 3 / 1 Newton step): its outputs equal the (3, 1)
variant's, at most one bf16 ulp from (5, 2) in at most 2 % of the values (0.8 % measured).
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole

TILE = 32 * 32
VARIANTS = ["52", "42", "32", "22", "51", "41", "31", "21", "default"]
SWEEP_TILES = 4096  # 4M pairs
TIME_TILES, TIME_REPS = 256, 33


def sweep_inputs(num_tiles, seed=0):
    """gate: a uniform grid over [-60, 10] (both clamps and the saturation) and normal draws (std 1 and 3, the
    expert pre-activations' range); up: normal (std 3, crossing the +-7 clamp)."""
    n = num_tiles * TILE
    g = torch.Generator().manual_seed(seed)
    gate = torch.cat(
        [
            torch.linspace(-60.0, 10.0, n // 2),
            torch.randn(n // 4, generator=g),
            3 * torch.randn(n - n // 2 - n // 4, generator=g),
        ]
    )
    gate = gate[torch.randperm(n, generator=g)]
    up = 3 * torch.randn(n, generator=g)
    return gate, up


def exact(gate, up):
    gg = gate.double().clamp(-50, 7)
    return (up.double().clamp(-7, 7) + 1) * gg * torch.sigmoid(1.702 * gg)


def run(device, gate_t, up_t, variant, reps):
    num_tiles = gate_t.numel() // TILE
    shape = [1, num_tiles, 32, 32]
    dev = lambda t: ttnn.from_torch(  # noqa: E731
        t.reshape(shape),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    gate, up = dev(gate_t), dev(up_t)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(idx, fmt, page):
        return ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )

    reader_rt = ttnn.RuntimeArgs()
    reader_rt[0][0] = [gate.buffer_address(), up.buffer_address(), num_tiles, 0]
    writer_rt = ttnn.RuntimeArgs()
    writer_rt[0][0] = [out.buffer_address(), num_tiles, 0]
    compute_config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source="tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp",
            core_ranges=core,
            compile_time_args=ttnn.TensorAccessorArgs(gate).get_compile_time_args()
            + ttnn.TensorAccessorArgs(up).get_compile_time_args(),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
            core_ranges=core,
            compile_time_args=[16] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="tests/tt_metal/tt_metal/test_kernels/compute/routed_expert_glu_sweep.cpp",
            core_ranges=core,
            compile_time_args=[num_tiles, reps],
            defines=[] if variant == "default" else [("GLU_EXP_DEG", variant[0]), ("GLU_NEWTON", variant[1])],
            runtime_args=[],
            config=compute_config,
        ),
    ]
    program = ttnn.ProgramDescriptor(
        kernels=kernels,
        semaphores=[],
        cbs=[cb(0, ttnn.float32, 4 * TILE), cb(1, ttnn.float32, 4 * TILE), cb(16, ttnn.bfloat16, 2 * TILE)],
    )
    call = lambda: ttnn.generic_op([gate, up, out], program)  # noqa: E731
    return call


def timed(device, call, n=5):
    call()
    ttnn.synchronize_device(device)
    best = 1e9
    for _ in range(n):
        t0 = time.perf_counter()
        call()
        ttnn.synchronize_device(device)
        best = min(best, time.perf_counter() - t0)
    return best


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole SFPU kernel")
def test_routed_expert_glu_sweep(device):
    gate, up = sweep_inputs(SWEEP_TILES)
    ex = exact(gate, up)
    ex_bf16 = ex.float().bfloat16()
    tg, tu = sweep_inputs(TIME_TILES, seed=1)
    outs, rows = {}, []
    for v in VARIANTS:
        o = ttnn.to_torch(run(device, gate, up, v, 1)()).reshape(-1)
        outs[v] = o
        # SFPU time per activation call per tile: (reps - 1) extra calls per tile
        t1 = timed(device, run(device, tg, tu, v, 1))
        tn = timed(device, run(device, tg, tu, v, TIME_REPS))
        ns = (tn - t1) / ((TIME_REPS - 1) * TIME_TILES) * 1e9
        ref = outs["52"]
        diff = (o != ref).double().mean().item()
        bits = lambda t: t.view(torch.int16).int()  # noqa: E731
        ulp = (bits(o) - bits(ref)).abs().max().item()
        rel = ((o.double() - ex).abs() / ex.abs().clamp_min(1e-30))[ex.abs() > 1e-30]
        vs_exact = (o != ex_bf16).double().mean().item()
        rows.append((v, ns, diff, ulp, vs_exact, rel.max().item()))
        logger.info(
            f"GLU variant {v}: {ns:.1f} ns per tile; bf16 differs from (5, 2) in {diff:.3e} "
            f"(max {ulp} bf16 ulp); differs from the rounded exact value in {vs_exact:.3e}; max rel err vs exact "
            f"{rel.max().item():.2e}"
        )
    logger.info("GLU SUMMARY variant ns/tile differ_vs_52 max_ulp differ_vs_exact max_rel")
    for r in rows:
        logger.info("GLU SUMMARY %s %.1f %.3e %d %.3e %.2e" % r)
    _, _, diff, ulp, _, _ = rows[VARIANTS.index("default")]
    assert torch.equal(outs["default"], outs["31"]), "the header's default is degree 3, one Newton step"
    assert ulp <= 1 and diff <= 0.02, (diff, ulp)
