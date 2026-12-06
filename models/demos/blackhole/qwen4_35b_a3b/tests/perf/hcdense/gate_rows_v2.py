# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC HC-read step 1 on the MTP V2 round (``MtpV2Model``, 2 B live rows, dead rows 2 B..31 filled by ``v2_dead_rows``): ``QWEN4_HC_GATE_ROWS`` off vs on, eager, ONE device (ttsim or a chip).

Builds the V2 model twice (flag 0 / 1, env applied before each build), runs ``generate_mtp`` on the same prompts and compares: the emitted tokens (G1' token equality), the final hidden
(input of the LM head) of EVERY call, live rows 0..2B-1 bit for bit, and that ALL 32 rows stay finite (the dead-row fill matmuls read dead rows with coefficient 0: a NaN / Inf there would
poison live rows).  ``--dead`` = ``QWEN4_V2_DEAD_ROWS`` (moe | ple | off).  Exit 1 on any difference / non-finite row.

    PYTHONPATH=<worktree> bin/sim.sh run b2-hcdense -t 3400 -- python gate_rows_v2.py --layers 4 --live 4 --prompt-len 3 --new-tokens 2 [--dead moe] --out X.jsonl"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.mtp import run_mtp_v2 as R  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--live", type=int, default=4)
ap.add_argument("--prompt-len", type=int, default=3)
ap.add_argument("--new-tokens", type=int, default=2)
ap.add_argument("--dead", default=None, help="QWEN4_V2_DEAD_ROWS (default: the model's: moe)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
a.layer_ids, a.pair_users, a.chip, a.context, a.root = None, 0, 0, 8192, R.ROOT
fo = open(a.out, "a") if a.out else None


def emit(**r):
    s = json.dumps(r)
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


def run(mesh, flag):
    saved = {k: os.environ.get(k) for k in ("QWEN4_HC_GATE_ROWS", "QWEN4_V2_DEAD_ROWS")}
    os.environ["QWEN4_HC_GATE_ROWS"] = flag
    if a.dead:
        os.environ["QWEN4_V2_DEAD_ROWS"] = a.dead
    try:
        m = R.build(mesh, a, lanes=True, use_trace=False)
        rows = {h.gate_rows for layer in m.layers for h in layer.hc.values()} | {
            h.gate_rows for h in m.draft.layer.hc.values()
        }
        hidden = []
        head = m.parts.head
        orig = head.head

        def tap(h):
            hidden.append(ttnn.to_torch(h).float().reshape(32, -1).clone())
            return orig(h)

        head.head = tap
        prompts = torch.randint(
            0, CFG.vocab_size, (a.live, a.prompt_len), generator=torch.Generator().manual_seed(0)
        ).tolist()
        res = m.generate_mtp(prompts, a.new_tokens)
        out = dict(
            tokens=[list(t) for t in res.tokens],
            hidden=hidden,
            gate_rows=sorted(x for x in rows if x is not None),
            rounds=len(res.rounds),
        )
        m.close()
        del m
        gc.collect()
        return out
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=4096)
ok = True
try:
    off, on = run(mesh, "0"), run(mesh, "1")
    n, live = min(len(off["hidden"]), len(on["hidden"])), 2 * a.live
    live_eq = all(torch.equal(x[:live], y[:live]) for x, y in zip(off["hidden"][:n], on["hidden"][:n]))
    all_eq = all(torch.equal(x, y) for x, y in zip(off["hidden"][:n], on["hidden"][:n]))
    finite = all(bool(torch.isfinite(h).all()) for h in off["hidden"] + on["hidden"])
    dead_max = [
        round(float(h[live:].abs().max()), 3) if bool(torch.isfinite(h[live:]).all()) else None for h in on["hidden"]
    ]
    ok = (
        live_eq
        and finite
        and off["tokens"] == on["tokens"]
        and len(off["hidden"]) == len(on["hidden"])
        and on["gate_rows"] == [live]
        and off["gate_rows"] == []
    )
    emit(ev="verdict", ok=ok, tokens_equal=off["tokens"] == on["tokens"], live_rows_bit_equal=live_eq, all_rows_bit_equal=all_eq, all_rows_finite=finite,
         calls=len(on["hidden"]), live_rows=live, gate_rows_on=on["gate_rows"], gate_rows_off=off["gate_rows"], dead_rows_max_on=dead_max,
         dead_mode=a.dead or "moe", rounds=on["rounds"], tokens=on["tokens"])  # fmt: skip
finally:
    ttnn.close_mesh_device(mesh)
sys.exit(0 if ok else 1)
