# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""writer_issue_cost: cost per NoC page write of the page_replicate writer's store loop.

Each of C cores holds K resident slots (an L1 height-sharded x) and stores N pages of P bytes to
out pages  base_c + j * C  (slot j % K), flushing every F writes. Variants: see writer_bench.cpp.
Bit-exact correctness of every variant is the only assert; device kernel duration is measured
in-process (ReadDeviceProfiler) and per-write ns = (T_variant - T_nowrite) / N.

Run:  scripts/run_safe_pytest.sh --run-all <this file> [-k <config>]
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

from pathlib import Path

import pytest
import importlib as _importlib

torch = _importlib.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn
from loguru import logger

KERNEL = str(Path(__file__).parent / "writer_bench.cpp")
VARIANTS = [  # index = VARIANT of writer_bench.cpp
    "nowrite",
    "baseline",
    "onepkt",
    "stateful",
    "walk",
    "walkstate",
    "hwfloor",
    "addronly",
    "onepkt_trid",
    "walkstate_trid",
    "walk2buf",
    "walkstate2buf",
    "acc2buf",
    "statebatch",
    "walkstatebatch",
    "accbatch",
]
UNGATED = ("nowrite", "hwfloor", "addronly")
TRIALS = int(os.environ.get("WIC_TRIALS", "1"))

# name: (cores C, writes per core N, page bytes P, out placement, slots K, flush every F)
CONFIGS = {
    "c1_p512_l1": (1, 512, 512, "l1", 64, 16),
    "c8_p512_l1": (8, 128, 512, "l1", 64, 16),
    "c8_p256_l1": (8, 128, 256, "l1", 64, 16),
    "c8_p2048_l1": (8, 128, 2048, "l1", 64, 16),
    "c8_p512_dram": (8, 128, 512, "dram", 64, 16),
    "c8_p2048_dram": (8, 128, 2048, "dram", 64, 16),
    "c110_p512_l1": (110, 10, 512, "l1", 10, 8),
    "c110_p512_dram": (110, 10, 512, "dram", 10, 8),
    "c8_p512_l1_noflush": (8, 128, 512, "l1", 64, 0),
    "c8_p512_l1_f8": (8, 128, 512, "l1", 64, 8),
    "c8_p512_shard": (8, 128, 512, "shard", 64, 16),
    "c1_p32k_l1": (1, 16, 32768, "l1", 2, 8),
}

RESULTS = {}


def _cores(device, n):
    grid = device.compute_with_storage_grid_size()
    crs = ttnn.num_cores_to_corerangeset(n, grid, True)
    return crs, ttnn.corerange_to_cores(crs, row_wise=True)


def _measure(device, run):
    ttnn.ReadDeviceProfiler(device)
    run()
    ttnn.ReadDeviceProfiler(device)
    total = 0
    per_program = {}
    for _chip, programs in ttnn.get_latest_programs_perf_data().items():
        for program in programs:
            uid = program.program_execution_uid
            key = (uid.runtime_id, uid.trace_id, uid.trace_id_counter)
            res = program.program_analyses_results.get("DEVICE KERNEL DURATION [ns]")
            if res is not None:
                per_program[key] = max(per_program.get(key, 0), int(res.duration))
    for v in per_program.values():
        total += v
    return total


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    lines = ["", "writer_issue_cost  arch=BH  (per-write ns = (T - T_nowrite) / N)"]
    for cfg in CONFIGS:
        c, n, p, place, k, f = CONFIGS[cfg]
        floor = RESULTS.get((cfg, "nowrite"))
        base = RESULTS.get((cfg, "baseline"))
        if not RESULTS:
            return
        for v in VARIANTS:
            t = RESULTS.get((cfg, v))
            if t is None:
                continue
            per = "" if floor is None or v == "nowrite" else f"{(t - floor) / n:8.1f} ns/write"
            spd = "" if base is None or v in ("nowrite", "baseline") else f"  x{(base - floor) / max(t - floor, 1):.2f}"
            lines.append(f"  {cfg:20s} C={c:3d} N={n:4d} P={p:5d} {place:5s} F={f}  {v:10s} {t:9d} ns {per}{spd}")
    text = "\n".join(lines)
    logger.info(text)
    with open(Path(__file__).parent / "last_report.txt", "a") as fh:
        fh.write(text + "\n")


@pytest.mark.parametrize(
    "variant", [v for v in VARIANTS if v in os.environ.get("WIC_VARIANTS", ",".join(VARIANTS)).split(",")]
)
@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_writer_issue_cost(device, cfg, variant):
    c, n, p, place, k, f = CONFIGS[cfg]
    w = p // 2  # bf16 row-major page = one row of w elements
    crs, cores = _cores(device, c)

    x_torch = torch.randn(c * k, w).to(torch.bfloat16)
    x_mem = ttnn.create_sharded_memory_config(
        (k, w),
        crs,
        ttnn.ShardStrategy.HEIGHT,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    x = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=x_mem)

    out_rows = c * n
    if place == "l1":
        out_mem = ttnn.L1_MEMORY_CONFIG
    elif place == "dram":
        out_mem = ttnn.DRAM_MEMORY_CONFIG
    else:
        o_crs, _ = _cores(device, 8)
        out_mem = ttnn.create_sharded_memory_config(
            (out_rows // 8, w),
            o_crs,
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
    out = ttnn.from_torch(
        torch.zeros(out_rows, w, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=out_mem,
    )

    slot_bytes = int(x.buffer_aligned_page_size())
    out_page_size = int(out.buffer_aligned_page_size())
    ct = [VARIANTS.index(variant), p, out_page_size, n, c, k, slot_bytes, f]
    ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    rt = ttnn.RuntimeArgs()
    for idx, core in enumerate(cores):
        rt[core.x][core.y] = [x.buffer_address(), out.buffer_address(), idx]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])

    def run():
        ttnn.generic_op([x, out], desc)

    run()  # compile + correctness
    if variant not in UNGATED:
        got = ttnn.to_torch(out)
        j = torch.arange(n)
        expect = x_torch.reshape(c, k, w)[:, j % k, :].permute(1, 0, 2).reshape(out_rows, w)
        assert torch.equal(got, expect), f"{cfg}/{variant}: output mismatch"

    times = sorted(_measure(device, run) for _ in range(TRIALS))
    RESULTS[(cfg, variant)] = times[len(times) // 2]
