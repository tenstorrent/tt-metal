# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end check of the writer_issue_cost candidate inside gen_repeat itself.

impl=base runs the op with op_kernels_base/ (a verbatim copy of the op's kernels/); every other impl
<name> runs op_kernels_<name>/ (the same kernels, writer swapped):
  batch  raw one-packet issue without the per-write software counter update; counters bumped per block.
  cand3  batch + interleaved out: jterm tabulated once as (bank, bank-row offset), base resolved once per
         x page, unit address = add + one wrap compare, stateful issue (command word + length set once). The kernel
directory is switched by setting the descriptor module's KERNEL_DIR in this process only (the op's
files are not touched); plan / descriptor / program caches are cleared per test. Bit-exact vs torch
x.repeat is the only assert. Device kernel duration: median of LAUNCHES launches, each read alone.

Run:  scripts/run_safe_pytest.sh --run-all <this file> [-k r2]
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import statistics
import zlib
from pathlib import Path

import pytest
import importlib as _importlib

torch = _importlib.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn
from loguru import logger

import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as gdesc
from ttnn.operations.gen_repeat import gen_repeat

HERE = Path(__file__).parent
LAUNCHES = int(os.environ.get("WIC_LAUNCHES", "5"))
RESULTS = {}


def _hs(shape, x):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(x=x, y=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


def _ws(shape, x):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(x=x, y=1),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


def _cases():
    rm, tl, f32, bf = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, ttnn.float32, ttnn.bfloat16
    L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    big = [1, 1, 1024, 256]
    return {
        # id: (shape, dtype, layout, x placement, reps, out memory config)
        "r2": ([1, 2, 256, 128], f32, rm, _hs((1, 2, 256, 128), 8), [2, 1, 1, 1], L1),
        "r3": ([1, 2, 256, 128], bf, rm, _hs((1, 2, 256, 128), 8), [2, 1, 1, 1], L1),
        "r13": (big, bf, tl, _hs(tuple(big), 8), [1, 1, 1, 2], L1),
        "r14": (big, bf, tl, _hs(tuple(big), 8), [4, 1, 1, 1], DR),
        "r15": (big, bf, rm, _hs(tuple(big), 8), [2, 1, 1, 1], L1),
        "r16": (big, f32, rm, _hs(tuple(big), 8), [2, 1, 1, 1], L1),
        "r19": (big, bf, rm, _hs(tuple(big), 8), [4, 1, 1, 1], DR),
        "w3": (big, bf, rm, _hs(tuple(big), 8), [1, 1, 1, 3], None),
        "r0": ([1, 2, 128, 64], f32, rm, _hs((1, 2, 128, 64), 4), [1, 1, 1, 2], _hs((1, 2, 128, 128), 4)),
        "r4": ([1, 2, 64, 128], bf, rm, _ws((1, 2, 64, 128), 4), [2, 1, 1, 1], DR),
        "r6": ([1, 2, 64, 128], bf, rm, _ws((1, 2, 64, 128), 4), [2, 1, 1, 1], L1),
        "r12": ([1, 2, 2, 131072], bf, rm, None, [1, 1, 1, 3], None),
        "p1": ([1, 1, 1, 256], bf, tl, None, [1, 1, 16, 1], None),
        "dr_rm": ([1, 4, 256, 256], bf, rm, None, [3, 1, 1, 1], None),
        "dr_tl": ([1, 4, 256, 256], f32, tl, None, [3, 1, 1, 1], None),
        "rmany": ([1, 1, 32, 256], bf, rm, None, [40, 1, 1, 1], L1),  # R_tot 40: jterm table path
        "rhuge": ([1, 1, 32, 256], bf, rm, None, [80, 1, 1, 1], L1),  # R_tot 80 > MAX_JTAB: fallback path
        "multi": ([2, 3, 64, 128], bf, rm, None, [2, 1, 3, 1], L1),  # R over two dims: multi-digit jterm table
    }


CASES = _cases()
SPLITS = {"stat": True, "spread": False}
IMPLS = os.environ.get("WIC_IMPLS", "base,cand3").split(",")


def _kernel_ns(device, run):
    ttnn.ReadDeviceProfiler(device)
    run()
    ttnn.ReadDeviceProfiler(device)
    per_program = {}
    for _chip, programs in ttnn.get_latest_programs_perf_data().items():
        for program in programs:
            uid = program.program_execution_uid
            key = (uid.runtime_id, uid.trace_id, uid.trace_id_counter)
            res = program.program_analyses_results.get("DEVICE KERNEL DURATION [ns]")
            if res is not None:
                per_program[key] = max(per_program.get(key, 0), int(res.duration))
    return sum(per_program.values())


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    if not RESULTS:
        return
    lines = ["", f"writer_issue_cost e2e (median of {LAUNCHES} launches, DEVICE KERNEL DURATION ns)"]
    for (case, split), d in sorted(RESULTS.items()):
        b = d.get("base")
        cells = "  ".join(
            f"{i}={d[i]}" + ("" if i == "base" or not b else f" ({(b - d[i]) / b * 100:+.1f}%)")
            for i in IMPLS
            if i in d
        )
        lines.append(f"  {case:4s} {split:6s} regime={d.get('regime', '?'):16s} {cells}")
    text = "\n".join(lines)
    logger.info(text)
    with open(HERE / "last_e2e_report.txt", "a") as fh:
        fh.write(text + "\n")


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("split", list(SPLITS))
@pytest.mark.parametrize("case", list(CASES))
def test_op_e2e(device, case, split, impl):
    shape, dtype, layout, placement, reps, out_mc = CASES[case]
    gdesc.KERNEL_DIR = HERE / f"op_kernels_{impl}"
    old_stationary = gdesc.SHARD_STATIONARY
    gdesc.SHARD_STATIONARY = SPLITS[split]
    gdesc._PLAN_CACHE.clear()
    gdesc._DESCRIPTOR_CACHE.clear()
    device.clear_program_cache()
    try:
        torch.manual_seed(zlib.crc32(case.encode()) & 0x7FFFFFFF)
        x = torch.rand(shape, dtype=torch.bfloat16)
        xt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=placement)
        kwargs = {"repeat_dims": ttnn.Shape(reps)}
        if out_mc is not None:
            kwargs["memory_config"] = out_mc
        out = gen_repeat(xt, **kwargs)
        expected = x.repeat(*reps).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
        got = ttnn.to_torch(out)
        assert torch.equal(got.to(expected.dtype), expected), f"{case}/{split}/{impl}: output differs from x.repeat"
        regime = "?"
        try:
            rep = gdesc.plan_report(xt, out, list(shape), list(reps))
            regime = str(rep.get("regime", "?"))
        except Exception:  # report only
            pass
        ttnn.deallocate(out)

        holder = []

        def run():
            holder.append(gen_repeat(xt, **kwargs))

        times = []
        for _ in range(LAUNCHES):
            times.append(_kernel_ns(device, run))
            ttnn.deallocate(holder.pop())
        slot = RESULTS.setdefault((case, split), {})
        slot[impl] = int(statistics.median(times))
        slot["regime"] = regime
    finally:
        gdesc.SHARD_STATIONARY = old_stationary
        gdesc.KERNEL_DIR = Path(gdesc.__file__).parent / "kernels"
