# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the device walk's integer logic (``ttnn/fused/draft_walk reference_walk``, the host model of the single-core kernel) against ``g0/eval_al.Draft.walk`` on the REAL edge
scores of the G0 set A rounds (the 899 rounds of ``g0/al_A_tapA.json``): the picks must be bit-equal, one lane at a time and with 4 consecutive rounds stacked as 4 lanes.
CPU only. Each round is the reference's own bf16 forward (about 0.07 s with 4 threads), so run it at the cheap end of the CPU rules:

    source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh    # mock cluster (the walk model lives next to the op, which imports ttnn), python_env
    cd /home/ttuser/ssinghal/qwen4_program && OMP_NUM_THREADS=2 nice -n 19 taskset -c 4-7 $PY $WT/models/demos/blackhole/qwen4_35b_a3b/tools/walk_oracle_setA.py [--users 0,1] [--tap A] [--out FILE]

The scores are captured by wrapping ``Draft.walk`` (the reference calls ``self.walk(cand, scores)`` with the [7, 16, 16] edge table of every round); nothing else of the reference is changed.
Exit 0 only if every round matches. Writes the one-line verdict to --out (default g0/walk_oracle_A.json)."""

import argparse
import json
import sys
import time

import numpy as np
import torch

G0 = "/home/ttuser/ssinghal/qwen4_program/g0"
sys.path.insert(0, G0)
sys.path.insert(0, "/home/ttuser/ssinghal/wt/qwen4_dfl_ke")
import eval_al as E  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import (  # noqa: E402  (imports ttnn: needs the mock cluster env or a device env)
    reference_walk,
)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A")
    ap.add_argument("--tap", default="A")
    ap.add_argument("--users", default=None)
    ap.add_argument("--out", default=f"{G0}/walk_oracle_A.json")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-rounds", type=int, default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(min(a.threads, 4))
    prompts = json.load(open(f"{G0}/prompts_{a.set}.json"))
    users = [int(u) for u in a.users.split(",")] if a.users else list(range(len(prompts)))
    t0 = time.time()
    emb, head = E.load_target_tables()
    model = E.Draft(emb, head)
    seen = {"rounds": 0, "mismatch_single": 0, "mismatch_stacked": 0, "ties_first_index": 0}
    pending = []  # (cand [7,16] int64, scores [7,16,16] fp32, oracle picks)

    def flush(batch):
        B, K = len(batch), 7
        e = np.concatenate([b[1].numpy() for b in batch]).astype(np.float32)
        c = np.concatenate([b[0].numpy() for b in batch])
        got = reference_walk(e, c, B, K)
        for u, b in enumerate(batch):
            if [int(got[l * B + u]) for l in range(K)] != b[2]:
                seen["mismatch_stacked"] += 1

    orig = E.Draft.walk

    def walk(cand, scores):
        want = orig(cand, scores)
        e = scores.float().numpy()[None].reshape(7, 16, 16)
        got = reference_walk(e, cand.numpy(), 1, 7)
        if [int(got[l]) for l in range(7)] != want:
            seen["mismatch_single"] += 1
        seen["rounds"] += 1
        # a tie among the maxima of any visited row would exercise the first-index rule
        i = int(scores[0, 0].argmax())
        seen["ties_first_index"] += int((scores[0, 0] == scores[0, 0].max()).sum() > 1)
        pending.append((cand.clone(), scores.float().clone(), want))
        if len(pending) == 4:
            flush(pending[:])
            pending.clear()
        return want

    model.walk = walk
    for u in users:
        ids, x = E.load_taps(f"{G0}/taps_{a.set}/u{u:02d}.pt", a.tap)
        p0 = len(prompts[u])
        model.run_trajectory(ids, x, p0, a.max_rounds)
        print(
            f"user {u}: rounds so far {seen['rounds']} mismatches single {seen['mismatch_single']} stacked {seen['mismatch_stacked']} {time.time() - t0:.0f}s",
            flush=True,
        )
    ok = seen["mismatch_single"] == 0 and seen["mismatch_stacked"] == 0 and seen["rounds"] > 0
    verdict = dict(seen, users=users, set=a.set, tap=a.tap, ok=ok, seconds=round(time.time() - t0))
    json.dump(verdict, open(a.out, "w"))
    print("SUMMARY walk_oracle", json.dumps(verdict), "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
