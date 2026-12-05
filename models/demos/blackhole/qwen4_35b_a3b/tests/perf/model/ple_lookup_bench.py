# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-HOSTGAP: CPU-only microbench of the host PLE lookup (hash + 512-row gather of the 41 GB n-gram table), no device.
   python ple_lookup_bench.py [--steps 400] : per variant, us per step (median / min / p90 / max), first 20 and later steps separately."""
import argparse
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleHostLookup, PleTable, ngram_ids  # noqa: E402


def run(label, mode, advise, steps, seed=0):
    t = PleTable.open(SNAPSHOT, mode=mode, advise=advise)
    h = PleHostLookup(t, lanes=32)
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, CFG.vocab_size, size=(steps, 32))
    ts = []
    for i in range(steps):
        x = toks[i].tolist()
        t0 = time.perf_counter()
        h.step(x)
        ts.append((time.perf_counter() - t0) * 1e6)
    q = lambda v, p: sorted(v)[int(len(v) * p)]  # noqa: E731
    late = ts[steps // 2 :]
    print(
        f"{label:28s} first20 med {statistics.median(ts[:20]):8.0f}  | later: med {statistics.median(late):7.0f} min {min(late):7.0f} p90 {q(late, .9):7.0f} max {max(late):8.0f} us",
        flush=True,
    )
    return t


def hash_only(steps):
    t = PleTable.open(SNAPSHOT)
    h = PleHostLookup(t, lanes=32)
    rng = np.random.default_rng(1)
    toks = rng.integers(0, CFG.vocab_size, size=(steps, 32, 1))
    ts = []
    for i in range(steps):
        t0 = time.perf_counter()
        ngram_ids(toks[i], h.contexts, t.eos, t.multipliers, t.head_vocab_sizes, t.head_offsets)
        ts.append((time.perf_counter() - t0) * 1e6)
    print(f"{'hash only (numpy)':28s} med {statistics.median(ts):7.0f} min {min(ts):7.0f} us", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--variants", default="hash,pread_adv,pread,mmap")
    a = ap.parse_args()
    for v in a.variants.split(","):
        if v == "hash":
            hash_only(a.steps)
        elif v == "pread_adv":
            run("pread + WILLNEED (default)", "pread", True, a.steps)
        elif v == "pread":
            run("pread, no advise", "pread", False, a.steps)
        elif v == "mmap":
            run("mmap windows", "mmap", False, a.steps)
