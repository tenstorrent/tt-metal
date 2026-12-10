# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bench + correctness for the direct shard-stationary writer (perf experiment).

test_perf: the bench_cases.py::test_bench_direct cases r2, r3, r13..r17 (same inputs, same seed), launch 1 checked
bit-exact against torch x.repeat, launches 2..12 between BENCH_BEGIN_<case>_cand / BENCH_END_<case>_cand
signposts (read with generated/meta/gen_repeat/bench/bench_median.py). Env: BENCH_CASES=r2,...; DIRECT_MODE=0|1|2;
DIRECT_RISCS=1|2.

test_correct: a domain sweep of shapes / reps / dtypes / layouts / out placements over every mode x riscs.
"""

from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path

import pytest
import importlib as _importlib

torch = _importlib.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
import stationary_direct as sd  # noqa: E402

LAUNCHES = 12


def _hs(shape, x, column=False):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(x=1, y=x) if column else ttnn.CoreGrid(x=x, y=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


rm, tl, f32, bf = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, ttnn.float32, ttnn.bfloat16
L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
BIG = [1, 1, 1024, 256]
CASES = {
    "r2": ([1, 2, 256, 128], f32, rm, 8, [2, 1, 1, 1], L1),
    "r3": ([1, 2, 256, 128], bf, rm, 8, [2, 1, 1, 1], L1),
    "r13": (BIG, bf, tl, 8, [1, 1, 1, 2], L1),
    "r14": (BIG, bf, tl, 8, [4, 1, 1, 1], DR),
    "r15": (BIG, bf, rm, 8, [2, 1, 1, 1], L1),
    "r16": (BIG, f32, rm, 8, [2, 1, 1, 1], L1),
    "r17": (BIG, f32, tl, 8, [4, 1, 1, 1], DR),
    # domain sweep (not in bench_cases.py): DRAM-out ROW_MAJOR, shard cores in a COLUMN, 4 shards
    "r19": (BIG, bf, rm, 8, [4, 1, 1, 1], DR),
    "c13": (BIG, bf, tl, -8, [1, 1, 1, 2], L1),  # negative cores: shard grid 1 x 8 (a column)
    "c14": (BIG, bf, tl, -8, [4, 1, 1, 1], DR),
    "c15": (BIG, bf, rm, -8, [2, 1, 1, 1], L1),
    "q13": (BIG, bf, tl, 4, [1, 1, 1, 2], L1),
}


def _upload(x, dtype, layout, cores, device):
    rows = 1
    for d in x.shape[:-1]:
        rows *= int(d)
    if cores < 0:
        mc = _hs(tuple(x.shape), -cores, column=True)
    elif rows % cores == 0:
        mc = _hs(tuple(x.shape), cores)
    else:  # uneven: the last shard is partial
        q = 32 if layout == tl else 1
        h = -(-(-(-rows // cores)) // q) * q
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))])
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (h, int(x.shape[-1])), ttnn.ShardOrientation.ROW_MAJOR),
        )
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mc)


def _check(x, reps, dtype, got):
    expected = x.repeat(*reps).to(torch.float32 if dtype == f32 else torch.bfloat16)
    got = ttnn.to_torch(got)
    assert list(got.shape) == list(expected.shape)
    assert torch.equal(got.to(expected.dtype), expected), "output differs from torch x.repeat"


def _selected():
    wanted = [c.strip() for c in os.environ.get("BENCH_CASES", "").split(",") if c.strip()]
    return wanted or ["r2"]


@pytest.mark.parametrize("case_id", _selected())
def test_perf(case_id, device):
    from tracy import signpost

    mode = int(os.environ.get("DIRECT_MODE", "2"))
    riscs = os.environ.get("DIRECT_RISCS", "2")
    riscs = riscs if riscs in ("n", "d", "h") else int(riscs)
    share = os.environ.get("DIRECT_W")
    share = None if share is None else int(share) / 100.0
    shape, dtype, layout, cores, reps, out_mc = CASES[case_id]
    torch.manual_seed(zlib.crc32(case_id.encode()) & 0x7FFFFFFF)
    x = torch.rand(shape, dtype=torch.bfloat16)
    xt = _upload(x, dtype, layout, cores, device)
    impl = os.environ.get("DIRECT_IMPL", "cand")
    if impl == "cand":
        noc = int(os.environ.get("DIRECT_NOC", "1"))
        launch = lambda: sd.run(xt, reps, out_mc, mode=mode, riscs=riscs, ncrisc_share=share, noc=noc)  # noqa: E731
    else:  # the real op as the baseline: stat = its shard-stationary split, spread = SHARD_STATIONARY off
        from ttnn.operations.gen_repeat import gen_repeat
        from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as gd

        gd.SHARD_STATIONARY = impl == "stat"
        launch = lambda: gen_repeat(xt, repeat_dims=ttnn.Shape(reps), memory_config=out_mc)  # noqa: E731
    print(f"\nBENCH_CASE case={case_id} impl={impl} mode={mode} riscs={riscs} ncrisc_share={share}", flush=True)
    first = launch()
    ttnn.synchronize_device(device)
    signpost(f"BENCH_BEGIN_{case_id}_{impl}")
    for _ in range(2, LAUNCHES + 1):
        r = launch()
        ttnn.synchronize_device(device)
        ttnn.deallocate(r)
    signpost(f"BENCH_END_{case_id}_{impl}")
    _check(x, reps, dtype, first)
    print(f"BENCH_OK case={case_id} impl={impl} bit-exact", flush=True)


# (shape, dtype, layout, shard cores, reps, out)
SWEEP = [
    ([1, 2, 256, 128], f32, rm, 8, [2, 1, 1, 1], L1),
    ([1, 2, 256, 128], bf, rm, 8, [2, 1, 1, 1], DR),
    ([1, 1, 1024, 256], bf, tl, 8, [1, 1, 1, 2], L1),
    ([1, 1, 1024, 256], bf, tl, 8, [4, 1, 1, 1], DR),
    ([1, 1, 1024, 256], bf, tl, 8, [2, 3, 2, 1], L1),  # repeated H on whole tiles + outer reps
    ([1, 1, 1024, 256], bf, tl, 8, [1, 1, 3, 2], DR),
    ([2, 3, 64, 64], f32, tl, 6, [2, 1, 2, 3], L1),  # 6 shards, rank-4 mixed reps
    ([3, 160, 96], bf, tl, 5, [2, 2, 1], DR),  # rank 3, 5 shards
    ([1, 1, 1024, 256], bf, rm, 8, [1, 1, 1, 3], L1),  # ROW_MAJOR reps[-1] > 1 (512 B sticks)
    ([1, 1, 1024, 256], f32, rm, 8, [2, 1, 1, 2], DR),  # ROW_MAJOR rep_w on DRAM (1 KB sticks, 64 B aligned)
    ([1, 2, 256, 128], bf, rm, 7, [1, 2, 1, 1], L1),  # partial last shard (512 rows / 7 cores)
    ([4, 96, 32], bf, rm, 3, [3, 1, 1], L1),  # rank 3, 64 B sticks
    ([1, 1, 1024, 256], bf, tl, -8, [4, 1, 1, 1], DR),  # shard cores in a column
    ([1, 1, 1024, 256], bf, rm, 8, [4, 1, 1, 1], DR),  # ROW_MAJOR DRAM out, NCRISC 20% share under "h"
]


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("riscs", [1, 2, "d", "h", "n"])
@pytest.mark.parametrize("idx", range(len(SWEEP)))
def test_correct(idx, riscs, mode, device):
    shape, dtype, layout, cores, reps, out_mc = SWEEP[idx]
    torch.manual_seed(idx)
    x = torch.rand(shape, dtype=torch.bfloat16)
    xt = _upload(x, dtype, layout, cores, device)
    got = sd.run(xt, reps, out_mc, mode=mode, riscs=riscs)
    _check(x, reps, dtype, got)
