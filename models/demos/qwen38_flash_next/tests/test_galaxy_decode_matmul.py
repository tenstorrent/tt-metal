# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Galaxy sweep of the decode projection configs (QWEN38_DECODE_MATMUL_1D, tt/decode_matmul.py).

Each decode projection, at its per-chip shape (one tile of rows, bfloat8_b interleaved weight), runs with the TTNN
default config (what the 2D mesh runs today) and with the 1D mcast_in0 config on a range of core counts. The test
checks every 1D config against the default (PCC) and prints the device time per call to pick the core counts of
tt/decode_matmul.py. Timed as the serving decode runs: CALLS calls captured in one trace, the trace replayed REPLAYS
times between device synchronizations (an eager loop measures the host dispatch to 32 chips instead).
"""

import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tt import decode_matmul as dm
from models.demos.qwen38_flash_next.tt.model import COMPUTE_LM_HEAD

CALLS, REPLAYS = 20, 20  # calls per trace, timed replays
TRACE_REGION = 64 << 20
MIN_PCC = 0.9999  # the same product in another accumulation order
CORE_COUNTS = (8, 16, 22, 33, 40, 44, 55, 66, 80, 88, 96, 104, 110, 120, 130)

# name: (K, N, compute config, the core budget tt/decode_matmul.py starts from; None: the whole grid)
SHAPES = {
    "gdn_qkvz": (2560, 4096, tpc.COMPUTE_HIFI2, dm.GDN_QKVZ_CORE_BUDGET),
    # qwen36's gdn_qkvz_decode_1d_progcfg budget. The folded [qkv | z | a | b] weight (a / b folded in, _fuse_ab) runs
    # the TTNN default: this row decides whether it should take a 1D config as well.
    "gdn_qkvzab_fused": (2560, 4120, tpc.COMPUTE_HIFI2, 44),
    "gdn_out": (1536, 2560, tpc.COMPUTE_HIFI2, dm.GDN_OUT_CORE_BUDGET),
    "slot_qg": (2560, 12288, tpc.COMPUTE_HIFI2, 96),  # TTNN default kept (no gain)
    "slot_kv": (2560, 512, tpc.COMPUTE_HIFI2, dm.SLOT_KV_CORE_BUDGET),
    "slot_qkv_fused": (2560, 13312, tpc.COMPUTE_HIFI2, 104),  # TTNN default kept (no gain)
    "slot_wo": (6144, 2560, tpc.COMPUTE_HIFI2, dm.SLOT_WO_CORE_BUDGET),
    "lm_head": (2560, 62080, COMPUTE_LM_HEAD, None),  # TTNN default kept (no gain)
}


def _put(mesh, t, dtype):
    return ttnn.from_torch(
        t,
        device=mesh,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _time(mesh, fn):
    """Mean device time per call (us) of fn(): CALLS calls in one trace, replayed REPLAYS times."""
    ttnn.deallocate(fn())  # compile outside the capture
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = [fn() for _ in range(CALLS)]  # kept until the trace is released: the trace owns their buffers
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)  # warm-up
    t0 = time.perf_counter()
    for _ in range(REPLAYS):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / (REPLAYS * CALLS) * 1e6
    ttnn.release_trace(mesh, trace)
    for out in outs:
        ttnn.deallocate(out)
    return us


def _chip0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
@pytest.mark.parametrize("name", list(SHAPES))
def test_decode_matmul_sweep(mesh_device, name):
    k, n, compute, start = SHAPES[name]
    grid = mesh_device.compute_with_storage_grid_size()
    g = torch.Generator().manual_seed(0)
    x = _put(mesh_device, torch.randn(1, 1, ttnn.TILE_SIZE, k, generator=g), ttnn.bfloat16)
    w = _put(mesh_device, torch.randn(1, 1, k, n, generator=g) / k**0.5, ttnn.bfloat8_b)
    out_dtype = ttnn.float32 if name == "lm_head" else ttnn.bfloat16

    def default():
        return ttnn.linear(x, w, dtype=out_dtype, compute_kernel_config=compute, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def with_config(config):
        def run():
            x_l1 = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)  # as tp_common.matmul_1d_decode
            y = ttnn.linear(
                x_l1,
                w,
                dtype=out_dtype,
                compute_kernel_config=compute,
                program_config=config,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_l1)
            return y

        return run

    reference = default()
    ref = _chip0(reference)
    ttnn.deallocate(reference)
    default_us = _time(mesh_device, default)
    print(f"{name} [32 x {k}] x [{k} x {n}]: default {default_us:.1f} us")

    start = grid.x * grid.y if start is None else start
    counts = sorted({c for c in CORE_COUNTS if c <= grid.x * grid.y} | {start})
    seen, failed, best = set(), [], None
    for cores in counts:
        config = dm.decode_1d_config(k, n, cores, grid)
        key = (config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y, config.per_core_N)
        if key in seen:
            continue
        seen.add(key)
        run = with_config(config)
        try:
            y = run()
        except RuntimeError as e:  # e.g. the circular buffers of a large per_core_N do not fit in L1
            print(f"  1D {cores:3d} cores: does not run ({str(e).splitlines()[0][:120]})")
            continue
        p = pcc(_chip0(y), ref)
        ttnn.deallocate(y)
        us = _time(mesh_device, run)
        grid_desc = f"{key[0]}x{key[1]} per_core_N {key[2]} in0_block_w {config.in0_block_w}"
        mark = " <- start" if cores == start else ""
        print(f"  1D {cores:3d} cores ({grid_desc}): {us:7.1f} us ({default_us / us:.2f}x), PCC {p:.6f}{mark}")
        if p < MIN_PCC:
            failed.append(f"{cores} cores: PCC {p:.6f}")
        if best is None or us < best[0]:
            best = (us, cores)
    print(f"  best: {best[1]} cores, {best[0]:.1f} us ({default_us / best[0]:.2f}x the default)")
    for t in (x, w):
        ttnn.deallocate(t)
    assert not failed, f"{name}: " + "; ".join(failed)
