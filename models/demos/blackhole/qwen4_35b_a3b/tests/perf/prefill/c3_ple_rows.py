# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3 CPU timing + equality of the multi-thread PLE rows lookup (``ttnn/prefill/ple_rows.py``) on the real table.  No device.

    env -u TT_VISIBLE_DEVICES nice -n 10 python c3_ple_rows.py --n 2048 --threads 1,2,4,8,16 [--mode pread|mmap] [--out F.jsonl]
Tokens = the real text of the b5 accuracy file (users' tokens, step-major) repeated to n.  Prints us/token per thread count (warm page cache: each
config runs --reps times, the first pass is a warm-up) and whether every config equals the single-thread ``lookup_tokens_lanes`` bit for bit.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple_rows as pr

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2048)
ap.add_argument("--threads", default="1,2,4,8,16")
ap.add_argument("--mode", default="pread", choices=["pread", "mmap"])
ap.add_argument("--reps", type=int, default=3)
ap.add_argument(
    "--fresh",
    action="store_true",
    help="every timed rep uses NEW random tokens (cold mappings: no row reuse); mmap mode drops the mappings first",
)
ap.add_argument("--out", default=None)
a = ap.parse_args()
acc = torch.load(
    "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt",
    map_location="cpu",
    mmap=True,
    weights_only=False,
)
real = acc["tokens"].t().reshape(-1).numpy().astype(np.int64)  # [steps * users], step-major
toks = np.tile(real, -(-a.n // real.size))[: a.n]
table = PleTable.open(SNAPSHOT, mode=a.mode)
tail = pr.initial_tail(table)
ref, ref_tail = table.lookup_tokens_lanes(toks[None], tail[None])
ref = ref[0]
fo = open(a.out, "a") if a.out else None
for th in [int(x) for x in a.threads.split(",")]:
    pool = ThreadPoolExecutor(max_workers=th) if th > 1 else None
    ts = []
    rng = np.random.default_rng(th)
    for r in range(a.reps + 1):
        tk = toks if (r == 0 or not a.fresh) else rng.integers(0, table.cfg.vocab_size, a.n).astype(np.int64)
        if a.fresh and a.mode == "mmap":
            table.release_mappings()
        t0 = time.perf_counter()
        rows, tl = pr.lookup_rows(table, tk, tail, pool, th)
        ts.append(time.perf_counter() - t0)
        if r == 0:
            rows0, tl0 = rows.copy(), tl.copy()
    ts = sorted(ts[1:])
    rec = dict(
        ev="ple_rows",
        mode=a.mode,
        n=a.n,
        threads=th,
        ms=round(ts[len(ts) // 2] * 1e3, 2),
        us_per_token=round(ts[len(ts) // 2] / a.n * 1e6, 2),
        tokens_per_s=int(a.n / ts[len(ts) // 2]),
        fresh=a.fresh,
        equal=bool(np.array_equal(rows0, ref)) and bool(np.array_equal(tl0, ref_tail[0, -1])),
    )
    print(json.dumps(rec), flush=True)
    if fo:
        fo.write(json.dumps(rec) + "\n")
    if pool:
        pool.shutdown()
