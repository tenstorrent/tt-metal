# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dispatch_path stage 1: what does one generic_op dispatch cost on the host, and what is it made of?

Prints lines 'DP <label> <us/call>' (median of 5 reps of N back-to-back calls + one synchronize).
Run: scripts/tt-probe.sh g6_zeros_like_dispatch_path <<< "import runpy; runpy.run_path('ttnn/ttnn/operations/g6_zeros_like/perf_experiments/dispatch_path/run.py', run_name='__main__')"
"""

import importlib
import statistics
import time
from pathlib import Path

import pytest
import ttnn

M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
pd = M._pd
HERE = Path(__file__).parent
EMPTY_KERNEL = str(HERE / "kernels" / "empty_dm.cpp")


def t(dev, name, fn, n=300, sync=True):
    for _ in range(20):
        fn()
    ttnn.synchronize_device(dev)
    reps = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        if sync:
            ttnn.synchronize_device(dev)
        reps.append((time.perf_counter() - t0) / n * 1e6)
    print(f"DP {name:60s} {statistics.median(reps):8.2f} us/call", flush=True)


def synthetic_pd(dev, num_cores, per_core_args, num_common=1, addr=0):
    grid = dev.compute_with_storage_grid_size()
    crs = ttnn.num_cores_to_corerangeset(num_cores, grid, False)
    rt = ttnn.RuntimeArgs()
    if per_core_args:
        for c in ttnn.corerange_to_cores(crs, row_wise=False):
            rt[c.x][c.y] = list(range(per_core_args))
    k = ttnn.KernelDescriptor(
        kernel_source=EMPTY_KERNEL,
        core_ranges=crs,
        compile_time_args=[],
        runtime_args=rt,
        common_runtime_args=[addr] * num_common,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
    )
    return k, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


def run(device):
    import torch

    dev = device
    rng = ttnn.MeshCoordinateRange(dev.shape)
    cases = {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        "L2_bf8": ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT),
    }
    for name, (shape, dt, lay) in cases.items():
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = M.g6_zeros_like(x)
        ttnn.synchronize_device(dev)
        assert not bool((ttnn.to_torch(o) != 0).any())
        call = [c for es, c in sum(M._call_cache.values(), []) if es == x.spec][0]
        prog = call.program
        print(f"DP === {name}: cores={len(pd.plan(o).cores)}", flush=True)
        out = ttnn.allocate_tensor_on_device(call.spec, dev)
        t(dev, f"{name} stock zeros_like (new out)", lambda: ttnn.zeros_like(x))
        t(dev, f"{name} stock zeros_like (into optional)", lambda: ttnn.zeros_like(x, optional_tensor=out))
        t(dev, f"{name} g6 full call (new out)", lambda: M.g6_zeros_like(x))
        t(dev, f"{name} g6 full call (into optional)", lambda: M.g6_zeros_like(x, optional_tensor=out))
        t(dev, f"{name} descriptor_for(out) [python only]", lambda: prog.descriptor_for(out), sync=False)
        d = prog.descriptor_for(out)
        t(dev, f"{name} generic_op(prebuilt PD)", lambda: ttnn.generic_op([out], d))
        mpd = ttnn.MeshProgramDescriptor({rng: d})
        t(
            dev,
            f"{name} MeshProgramDescriptor({{rng: pd}}) build [python only]",
            lambda: ttnn.MeshProgramDescriptor({rng: d}),
            sync=False,
        )
        t(dev, f"{name} generic_op(prebuilt MPD)", lambda: ttnn.generic_op([out], mpd))
        t(
            dev,
            f"{name} compute_program_descriptor_hash(PD) [python only]",
            lambda: ttnn.compute_program_descriptor_hash(d),
            sync=False,
        )
        t(
            dev,
            f"{name} descriptor_for + generic_op (current dispatch)",
            lambda: ttnn.generic_op([out], prog.descriptor_for(out)),
        )
        ttnn.synchronize_device(dev)
        assert not bool((ttnn.to_torch(out) != 0).any())

    # Synthetic: empty kernel, N cores, with / without per-core runtime args.
    print("DP === synthetic empty kernel", flush=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec((32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG), dev
    )
    for n in (1, 3, 10, 40, 80, 130):
        for per_core in (0, 2):
            k, d = synthetic_pd(dev, n, per_core)
            t(
                dev,
                f"synthetic cores={n:3d} per_core_args={per_core} generic_op(prebuilt PD)",
                lambda: ttnn.generic_op([out], d),
            )
    # Large common args (a per-core table in common args instead of per-core args).
    for n, ncommon in ((80, 161), (130, 261)):
        k, d = synthetic_pd(dev, n, 0, num_common=ncommon)
        t(
            dev,
            f"synthetic cores={n:3d} common_args={ncommon} generic_op(prebuilt PD)",
            lambda: ttnn.generic_op([out], d),
        )
    t(dev, "empty python lambda", lambda: None, sync=False)
