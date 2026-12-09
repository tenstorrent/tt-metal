# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""overlap_write_flush bake-off (perf tournament round 1): self-aimed READ + read barrier per chunk
(op today) vs self-aimed WRITE + writes_flushed per chunk (+ posted / mixed variants).

test_correct : bit-exact byte memmove at pinned (src, dst) inside a uint32 ROW_MAJOR BLOCK_SHARDED
               scratch (8x8 grid, 32-B rows, so any 16-B multiple d is exact), every variant,
               R in {1, 2}, d in +-{16 .. S}, S in {2176, 8704, 17408}, chunk knob < |d|.
test_bench   : DEVICE KERNEL DURATION per (case, variant); run under
               scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k test_bench
               then `python3 report.py <ops_perf_results.csv>` (labels in generated/owf_labels.json).
"""
import json
import os
from pathlib import Path

import pytest
import torch
import ttnn

from ttnn.operations.gen_move import gen_move_program_descriptor as PD

KERNEL = str(Path(__file__).parent / "move_variants.cpp")
VARIANTS = {
    "read": 0,
    "write": 1,
    "posted": 2,
    "mixed": 3,
    "write_nowait": 4,
    "read_nowait": 5,
    "write_state": 6,
    "read_state": 7,
}
GRID = (8, 8)
ROW_B = 32  # bytes per scratch row (8 uint32)
Y_B = 4 * 8704  # scratch bytes per core
Y_ROWS = Y_B // ROW_B


def _grid():
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID[0] - 1, GRID[1] - 1))})


def build(shard_bytes, variant, num_movers=2, max_chunk=None):
    if variant == "op":
        return PD.build_program_for(shard_bytes, _grid(), max_chunk, 1, num_movers)
    c = shard_bytes if max_chunk is None else min(max_chunk, shard_bytes)
    cfgs = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=_grid(),
            compile_time_args=[shard_bytes, c, num_movers, m, VARIANTS[variant]],
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[0, 0],
            config=cfgs[m],
            defines=PD.zone_defines(),
        )
        for m in range(num_movers)
    ]
    return PD.CachedProgram(kernels, shard_bytes, _grid())


def scratch(device, seed=0):
    torch.manual_seed(seed)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(), [Y_ROWS, ROW_B // 4], ttnn.ShardOrientation.ROW_MAJOR),
    )
    host = torch.randint(0, 2**31 - 1, (1, 1, GRID[1] * Y_ROWS, GRID[0] * ROW_B // 4), dtype=torch.int32)
    y = ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    return y


def per_core_words(t):
    """(1,1,H,W) -> [cores, Y_B/4] words in per-core L1 byte order."""
    t2 = t.reshape(GRID[1], Y_ROWS, GRID[0], ROW_B // 4).permute(0, 2, 1, 3)
    return t2.reshape(GRID[0] * GRID[1], -1).clone()


# (shard_bytes, src_off, dst_off, max_chunk)
S = 8704
CORRECT_CASES = []
for d in [16, 32, 48, 1088, 2176, 3264, 4352, 4368, 7616, 8688, 8704]:
    CORRECT_CASES.append((S, 0, d, None))
    CORRECT_CASES.append((S, d, 0, None))
CORRECT_CASES += [
    (S, 48, 4400, None),  # odd base
    (S, 0, 4352, 544),  # chunk knob < |d|
    (S, 4352, 0, 2176),
    (S, 8704, 0, 1088),  # disjoint multi-chunk
    (S, 0, 17408, None),  # disjoint far
    (2176, 0, 1088, None),
    (2176, 2176, 2160, None),
    (17408, 0, 16, None),
    (17408, 0, 4352, None),
    (17408, 4352, 0, None),
    (17408, 0, 17408 - 16, None),
]


@pytest.mark.parametrize("variant", ["read", "write", "posted", "mixed", "write_state", "read_state"])
@pytest.mark.parametrize("movers", [1, 2])
@pytest.mark.parametrize("case", CORRECT_CASES, ids=lambda c: f"S{c[0]}_s{c[1]}_d{c[2]}_c{c[3]}")
def test_correct(device, case, movers, variant):
    sb, so, do, mc = case
    assert max(so, do) + sb <= Y_B
    y = scratch(device, seed=so * 7 + do)
    try:
        before = per_core_words(ttnn.to_torch(y))
        base = y.buffer_address()
        prog = build(sb, variant, movers, mc)
        ttnn.generic_op([y], prog.descriptor(base + so, base + do))
        after = per_core_words(ttnn.to_torch(y))
        exp = before.clone()
        exp[:, do // 4 : (do + sb) // 4] = before[:, so // 4 : (so + sb) // 4]
        bad = after != exp
        assert not bool(
            bad.any()
        ), f"{int(bad.sum())} words differ, cores {sorted(set(bad.nonzero()[:, 0].tolist()))[:8]}"
    finally:
        ttnn.deallocate(y)


@pytest.mark.parametrize("variant", ["write_nowait", "read_nowait"])
@pytest.mark.parametrize(
    "case",
    [(S, 0, 16, None), (S, 0, 1088, None), (S, 0, 4352, None), (S, 4352, 0, None)],
    ids=lambda c: f"S{c[0]}_s{c[1]}_d{c[2]}",
)
def test_negative_control(device, case, variant):
    """Teeth check: drop the hazard wait. Expected to FAIL (corrupt) if the wait is load-bearing."""
    test_correct(device, case, 2, variant)


# ---- bench ----------------------------------------------------------------------------------
BENCH_CASES = {  # name: (S, src_off, dst_off)
    "floor": (S, 0, 0),
    "up_half": (S, 0, 4352),
    "up_full": (S, 0, 8704),
    "up_tile": (S, 0, 1088),
    "down_half": (S, 4352, 0),
}
BENCH_VARIANTS = os.environ.get("OWF_VARIANTS", "op,read,write,posted,mixed").split(",")
BENCH_MOVERS = int(os.environ.get("OWF_MOVERS", "2"))
LAUNCHES = 12


def _bench_cases():
    sel = os.environ.get("OWF_CASES")
    if sel:
        out = {}
        for tok in sel.split(","):
            if tok in BENCH_CASES:
                out[tok] = BENCH_CASES[tok]
            else:  # "S:src:dst"
                s, a, b = (int(v) for v in tok.split(":"))
                out[tok] = (s, a, b)
        return out
    return BENCH_CASES


def test_bench(device):
    y = scratch(device)
    base = y.buffer_address()
    labels = []
    progs = {}
    cases = _bench_cases()
    for v in BENCH_VARIANTS:
        for sb in {c[0] for c in cases.values()}:
            progs[(v, sb)] = build(sb, v, BENCH_MOVERS)
    # warm-compile every program once (labelled warm, dropped by the report)
    for (v, sb), p in progs.items():
        ttnn.generic_op([y], p.descriptor(base, base + 16))
        labels.append(["warm", v])
    ttnn.synchronize_device(device)
    for case, (sb, so, do) in cases.items():
        for rep in range(LAUNCHES):
            order = BENCH_VARIANTS if rep % 2 == 0 else BENCH_VARIANTS[::-1]
            for v in order:
                ttnn.generic_op([y], progs[(v, sb)].descriptor(base + so, base + do))
                labels.append([case if so != do else "floor", v])
            ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
    out = Path(os.environ.get("TT_METAL_HOME", ".")) / "generated" / "owf_labels.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(labels, open(out, "w"))
    ttnn.deallocate(y)
