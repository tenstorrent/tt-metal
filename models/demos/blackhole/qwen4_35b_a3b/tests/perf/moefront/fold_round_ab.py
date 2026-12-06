# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_MF_DEAD_FOLD`` in the model: the MTP V2 round of ONE chip slice (``MtpV2Model``, real weights, real prompts, ``QWEN4_V2_DEAD_ROWS=moe``), fold off vs on.  ONE run = one fold setting
in its own process (``--fold 0 | 1``); the second run compares with the first run's ``--save`` file via ``--ref``.

  eager (default): ``use_trace`` off; every layer's MoE (and the MTP draft layer's) is recorded right after it ran: idx / scores of ALL 32 rows (bits), the block partial's live rows (2 B) and dead rows
      (sha1) -> ``--save``; with ``--ref``: idx / scores of every layer and round bit-equal on all 32 rows, the live rows of every block partial bit-equal, the generated tokens equal (the dead rows of the
      partial differ by design: row-0 copies vs zeros, reported).  Real data, whole model: any dead-row dependence of a live row shows up here.
  --trace: the round / commit replay-only time (``MtpV2Model.round_us``, the stage traces back to back + the commit trace), one number per run: the A/B is the two runs.
  chips.sh run ... timeout -s TERM 900 env PYTHONPATH=<wt> python fold_round_ab.py --live 4 --layers 40 --fold 1 --ref f0.pt --out x.jsonl     (simulator: --layers 2, bin/sim.sh run)
One JSON line per record."""

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "models/demos/blackhole/qwen4_35b_a3b/tests/perf/mtp"))

ap = argparse.ArgumentParser()
ap.add_argument("--live", type=int, default=4)
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
ap.add_argument("--batch", default="docs0")
ap.add_argument("--prompt-len", type=int, default=32)
ap.add_argument("--new-tokens", type=int, default=6)
ap.add_argument("--chip", type=int, default=0)
ap.add_argument("--context", type=int, default=4224)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--root", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
ap.add_argument("--trace", action="store_true", help="replay-only round / commit time instead of the eager recording")
ap.add_argument("--trace-mb", type=int, default=1024)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--windows", type=int, default=5)
ap.add_argument("--save", default="")
ap.add_argument("--ref", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
a.pair_users, a.layer_ids = 0, None
os.environ["QWEN4_V2_DEAD_ROWS"] = "moe"
os.environ["QWEN4_MF_DEAD_FOLD"] = str(a.fold)
os.environ.setdefault("QWEN4_LAYER_IMPL", "")
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import run_mtp_v2 as H  # noqa: E402  (single-chip WP2b harness: build, batch_prompts)
import torch  # noqa: E402

import ttnn  # noqa: E402

fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def sha(t):
    return hashlib.sha1(t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]


class Recorder:
    """Reads the fused front's persistent idx / scores and the block partial right after each layer's MoE (eager calls only: never during a trace capture)."""

    def __init__(self, mesh, model, n_live_rows):
        self.mesh, self.n, self.calls, self.capturing = mesh, n_live_rows, [], False
        orig_capture = model.driver.capture

        def cap(fn):
            self.capturing = True
            try:
                return orig_capture(fn)
            finally:
                self.capturing = False

        model.driver.capture = cap
        for idx, layer in enumerate(model.layers):
            self.wrap(layer, model.layer_ids[idx])
        self.wrap(model.draft.layer, -1)

    def wrap(self, layer, lid):
        orig = layer.moe

        def moe(block, ctx):
            out = orig(block, ctx)
            if not self.capturing:
                ttnn.synchronize_device(self.mesh)
                front = layer.moe_shard.blk.front
                rd = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
                rows = rd(out).reshape(-1, 2048)[:32]
                self.calls.append(
                    dict(
                        layer=lid,
                        idx=rd(front.idx).reshape(32, 8).to(torch.int16),
                        scores=rd(front.scores).reshape(32, 8).to(torch.bfloat16).view(torch.int16),
                        out_live=sha(rows[: self.n]),
                        out_dead=sha(rows[self.n :]),
                        out_finite=bool(torch.isfinite(rows).all()),
                    )
                )
            return out

        layer.moe = moe


def active_per_layer(calls, local=64):
    per = {}
    for c in calls:
        ids = c["idx"].to(torch.int64)
        per.setdefault(c["layer"], []).append(
            max(len({int(e) for e in ids.flatten().tolist() if int(e) // local == k}) for k in range(256 // local))
        )
    return round(sum(sum(v) / len(v) for v in per.values()) / max(len(per), 1), 3)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
rec(ev="open", fold=a.fold, live=a.live, layers=a.layers, trace=a.trace, batch=a.batch)
try:
    m = H.build(mesh, a, lanes=True, use_trace=a.trace)
    layers = [*m.layers, m.draft.layer]
    rec(ev="fold_state", fold_requested=a.fold, v2_fold=m.v2.fold, dead_rows=m.v2.dead_rows,
        fronts=[getattr(getattr(layer.moe_shard.blk, "front", None), "opts", None) is not None and layer.moe_shard.blk.front.opts.live_tokens for layer in layers][:3])  # fmt: skip
    assert m.v2.fold == bool(a.fold), "the fold did not apply (flag, mode or a layer without the fused front)"
    prompts = H.batch_prompts(a, a.batch)
    if a.trace:
        m.generate_mtp(prompts, 8)  # eager rounds + capture of A | P | B + commit
        rnd, com = m.round_us(reps=a.reps, windows=a.windows)
        rec(
            ev="replay_only",
            fold=a.fold,
            live=a.live,
            layers=a.layers,
            round_us=round(rnd, 1),
            commit_us=round(com, 1),
            total_ms=round((rnd + com) / 1e3, 3),
        )
    else:
        r = Recorder(mesh, m, 2 * a.live)
        t0 = time.time()
        res = m.generate_mtp(prompts, a.new_tokens)
        rec(ev="eager_done", secs=round(time.time() - t0, 1), calls=len(r.calls), rounds=len(res.rounds), active_busiest_mean=active_per_layer(r.calls),
            finite=all(c["out_finite"] for c in r.calls))  # fmt: skip
        saved = dict(calls=r.calls, tokens=res.tokens)
        if a.save:
            torch.save(saved, a.save)
        if a.ref:
            ref = torch.load(a.ref, weights_only=False)
            bad = dict(idx=0, scores=0, out_live=0, out_dead_differs=0)
            first = None
            n = min(len(ref["calls"]), len(r.calls))
            for i in range(n):
                x, y = ref["calls"][i], r.calls[i]
                same = dict(
                    idx=bool(torch.equal(x["idx"], y["idx"])), scores=bool(torch.equal(x["scores"], y["scores"])),
                    out_live=x["out_live"] == y["out_live"],
                )  # fmt: skip
                for k, v in same.items():
                    bad[k] += not v
                bad["out_dead_differs"] += x["out_dead"] != y["out_dead"]
                if first is None and not all(same.values()):
                    first = dict(call=i, layer=y["layer"], same=same)
            tokens_equal = ref["tokens"] == res.tokens
            ok = (
                len(ref["calls"]) == len(r.calls)
                and not (bad["idx"] or bad["scores"] or bad["out_live"])
                and tokens_equal
            )
            rec(ev="ref_cmp", ok=ok, calls_ref=len(ref["calls"]), calls_this=len(r.calls), mismatches=bad, first_mismatch=first, tokens_equal=tokens_equal,
                active_busiest_mean_ref=active_per_layer(ref["calls"]), active_busiest_mean_this=active_per_layer(r.calls))  # fmt: skip
            if not ok:
                raise SystemExit("FOLD != FILL on the real model: see ref_cmp")
    m.close()
finally:
    ttnn.close_mesh_device(mesh)
