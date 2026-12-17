# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the ``draft_walk`` single-core op on the ttsim simulator (or a chip) against the host model and ``g0/eval_al.Draft.walk``; NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_walk -t 1200 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/draft_walk_sim.py

Tables: random normal edges, tie-heavy (values from a 4-value set), negative, +-0, large magnitude, per (B, K) in {(4, 7), (4, 3), (4, 5), (8, 3), (1, 7)}. The two audit mutants
(last-max tie rule, no pred dependency) must DIFFER from the oracle on the tie-heavy tables (the test would be vacuous otherwise). One SUMMARY line, sim=1."""

import sys
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import TOPK, DraftWalk, out_words, reference_walk

sys.path.insert(0, "/home/ttuser/ssinghal/qwen4_program/g0")


def tables(rng, B, K, kind):
    n = B * K
    if kind == "normal":
        e = rng.standard_normal((n, TOPK, TOPK)).astype(np.float32)
    elif kind == "ties":
        e = rng.choice(np.array([-1.5, 0.0, -0.0, 2.25], dtype=np.float32), size=(n, TOPK, TOPK))
    elif kind == "neg":
        e = -np.abs(rng.standard_normal((n, TOPK, TOPK))).astype(np.float32) * 1e3
    else:  # large
        e = (rng.standard_normal((n, TOPK, TOPK)) * 1e30).astype(np.float32)
    cand = rng.integers(0, 248320, size=(n, TOPK)).astype(np.int64)
    return e, cand


def torch_walk(e, cand, B, K):
    """g0/eval_al.Draft.walk per lane (the oracle): scores [K, 16 pred, 16 cand], slot 0 starts at pred 0."""
    import eval_al as E

    out = np.zeros(out_words(B, K), dtype=np.uint32)
    for u in range(B):
        ids = E.Draft.walk(torch.from_numpy(cand[u * K : (u + 1) * K]), torch.from_numpy(e[u * K : (u + 1) * K]))
        for l, t in enumerate(ids):
            out[l * B + u] = t
    return out


def main():
    t0 = time.time()
    dev = open_dev()
    rng = np.random.default_rng(0)
    bad, n_cases, mutants_differ = [], 0, {1: 0, 2: 0}
    for B, K in [(4, 7), (4, 3), (4, 5), (8, 3), (1, 7)] + [
        (8, 7),
        (8, 5),
        (6, 7),
    ]:  # D-796: B * K = 56 / 40 / 42 > 32: 64-word output
        for kind in ["normal", "ties", "neg", "large"]:
            for rep in range(2):
                e, cand = tables(rng, B, K, kind)
                want = torch_walk(e, cand, B, K)
                assert (reference_walk(e, cand, B, K) == want).all(), (B, K, kind, "host model != eval_al.Draft.walk")
                et = ttnn.from_torch(
                    torch.from_numpy(e),
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ct = ttnn.from_torch(
                    torch.from_numpy(cand.astype(np.int32)),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for mutant in (0, 1, 2):
                    out = ttnn.from_torch(
                        torch.zeros(1, 1, 1, out_words(B, K), dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    DraftWalk(dev, B, K, et, ct, out, mutant=mutant).run()
                    got = (ttnn.to_torch(out).reshape(-1).to(torch.int64) & 0xFFFFFFFF).numpy().astype(np.uint32)
                    if mutant == 0:
                        n_cases += 1
                        if not (got == want).all():
                            bad.append((B, K, kind, rep))
                    elif kind == "ties" and not (got == want).all():
                        mutants_differ[mutant] += 1
        print(f"B={B} K={K} done {time.time() - t0:.0f}s", flush=True)
    # D-796: a 64-word buffer serving a smaller K (dflash2f ``P["walk"]`` is sized for R - 1 = 7 and used for every k <= 7)
    e, cand = tables(rng, 8, 3, "normal")
    et = ttnn.from_torch(
        torch.from_numpy(e),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ct = ttnn.from_torch(
        torch.from_numpy(cand.astype(np.int32)),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.from_torch(
        torch.zeros(1, 1, 1, 64, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    DraftWalk(dev, 8, 3, et, ct, out).run()
    got = (ttnn.to_torch(out).reshape(-1).to(torch.int64) & 0xFFFFFFFF).numpy().astype(np.uint32)
    if not (got == reference_walk(e, cand, 8, 3, 64)).all():
        bad.append(("wide-buffer", 8, 3))
    close_dev(dev)
    ok = not bad and all(v > 0 for v in mutants_differ.values())
    print(
        f"SUMMARY sim=1 draft_walk cases={n_cases} mismatches={len(bad)} {bad[:3]} mutants_caught(last-max={mutants_differ[1]}, no-dependency={mutants_differ[2]}) {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
