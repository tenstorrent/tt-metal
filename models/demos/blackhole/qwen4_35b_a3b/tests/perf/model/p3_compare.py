# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn: the P3 gdn_step in the full model, one chip slice (identity hooks), versus the default-layout model.

  run  --layers N --steps S --out f.pt   one process = one layout (``QWEN4_GDN_P3=1`` in the environment or not): the model eager, then
                                         traced, same tokens; per step the sampled tokens, the candidate rows, the final hidden (eager only)
                                         and, after the last step, every GDN layer's state; eager vs traced must be bit-identical.
  cmp  a.pt b.pt                         PCC of hidden / candidates / GDN states between two layouts, token agreement.

Run through chips.sh with ``QWEN4_LAYER_IMPL=`` (empty: the layer module of THIS tree, not another worktree's).
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def run(a):
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    def rec(**k):
        line = json.dumps(k, default=str)
        print(line, flush=True)

    toks = torch.randint(0, CFG.vocab_size, (32, a.steps), generator=torch.Generator().manual_seed(a.seed))
    layer_ids = [int(x) for x in a.layer_ids.split(",")] if a.layer_ids else list(range(a.layers))
    rec(
        ev="args",
        **vars(a),
        p3=gdn_p3.enabled(),
        preset=os.environ.get("QWEN4_GDN_PRESET"),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
    )
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    res = {}
    try:
        for mode in a.modes.split(","):
            m = M.Qwen4Model(
                mesh, CFG, a.root, chip=a.chip, layer_ids=layer_ids,
                options=M.ModelOptions(split_trace=True, use_trace=(mode == "traced"), warm_calls=1),
            )  # fmt: skip
            taps = []
            orig = m.parts.head.head

            def tap(hidden, orig=orig, taps=taps):
                taps.append(ttnn.to_torch(hidden).float().reshape(32, -1).clone())
                return orig(hidden)

            if mode == "eager":  # a device read cannot happen inside a trace capture
                m.parts.head.head = tap
            gs = sys.modules[gdn_p3.GDN_STEP]
            rec(ev="built", mode=mode, secs=round(m.build_s, 1), variants=m.variant_count(), gdn_split_tiles=gs.SPLIT_TILES,
                gdn_state_sharded=any(ly.mix.state.memory_config().is_sharded() for ly in m.layers if ly.kind == "gdn"))  # fmt: skip
            m.reset_state()
            tokens, cands, walls = [], [], []
            for pos in range(a.steps):
                r = m.step(toks[:, pos], pos)
                tokens.append(r.tokens.clone())
                cands.append(ttnn.to_torch(m._cand).float().reshape(32, -1).clone())
                walls.append(round(r.wall_s * 1e3, 2))
            states = {i: ly.mix.state_host() for i, ly in zip(layer_ids, m.layers) if ly.kind == "gdn"}
            d = dict(
                tokens=torch.stack(tokens),
                cands=torch.stack(cands),
                hidden=torch.stack(taps) if taps else None,
                states=states,
            )
            rec(ev="run", mode=mode, wall_ms_last=walls[-6:])
            if mode == "traced":
                try:
                    d["replay_only"] = m.replay_only_us(a.steps - 1)
                    rec(ev="replay_only", **d["replay_only"])
                except KeyError as e:
                    rec(ev="replay_only_unavailable", err=str(e))
            res[mode] = d
            m.close()
            del m
    finally:
        ttnn.close_mesh_device(mesh)
    if "eager" in res and "traced" in res:
        e, t = res["eager"], res["traced"]
        same = dict(
            tokens=torch.equal(e["tokens"], t["tokens"]),
            cands=torch.equal(e["cands"], t["cands"]),
            states=all(torch.equal(e["states"][i], t["states"][i]) for i in e["states"]),
        )
        rec(ev="eager_vs_traced", **same, ok=all(same.values()))
        e["states"] = None  # one copy of the states on disk (traced) is enough once they are bit-identical
    torch.save(dict(args=vars(a), p3=gdn_p3.enabled(), res=res), a.out)
    rec(ev="saved", path=a.out)


def cmp(a):
    x, y = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
    print(f"A = {a.a} (p3={x['p3']})   B = {a.b} (p3={y['p3']})")
    for mode in x["res"]:
        if mode not in y["res"]:
            continue
        p, q = x["res"][mode], y["res"][mode]
        out = dict(mode=mode, tokens_equal=float((p["tokens"] == q["tokens"]).float().mean()))
        if p["hidden"] is not None and q["hidden"] is not None:
            out["hidden_pcc_per_step"] = [
                round(pcc(p["hidden"][s], q["hidden"][s]), 6) for s in range(p["hidden"].shape[0])
            ]
        if p["hidden"] is not None and q["hidden"] is not None:
            out["hidden_max_abs_diff"] = float((p["hidden"] - q["hidden"]).abs().max())
        out["cands_bit_identical"] = torch.equal(p["cands"], q["cands"])
        out["cand_pcc_per_step"] = [round(pcc(p["cands"][s], q["cands"][s]), 6) for s in range(p["cands"].shape[0])]
        sp, sq = p["states"], q["states"]
        if sp and sq:
            per = {i: pcc(sp[i], sq[i]) for i in sp}
            out["gdn_state_pcc_min"] = round(min(per.values()), 9)
            out["gdn_state_max_abs_diff"] = max(float((sp[i] - sq[i]).abs().max()) for i in sp)
            out["gdn_state_bit_identical"] = all(torch.equal(sp[i], sq[i]) for i in sp)
            out["gdn_state_pcc_worst_layer"] = min(per, key=per.get)
            out["gdn_state_pcc_by_layer"] = {i: round(v, 6) for i, v in per.items()}
        print(json.dumps(out))
    for tag, r in (("A", x), ("B", y)):
        for mode, d in r["res"].items():
            if d.get("replay_only"):
                print(tag, mode, "replay_only_us", d["replay_only"])


FLOOR_US = 5.3  # stock program floor (B6-FUSION program-count budget, D-81)


def gain(a):
    """D-81 record: replay-only us of the flag-off run ``a.a`` and the flag-on run ``a.b`` (both ``run --modes traced``), the programs removed per step and the
    ratio ``saved_us / (programs_removed * 5.3 us)`` (merge gate: >= 0.5, or explained)."""
    x, y = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
    off, on = x["res"]["traced"]["replay_only"], y["res"]["traced"]["replay_only"]
    saved = off["median_us"] - on["median_us"]
    product = a.programs_removed * FLOOR_US
    print(json.dumps(dict(
        ev="gain", B=a.B, replay_us_off=off["median_us"], replay_us_on=on["median_us"], saved_us=round(saved, 1),
        programs_removed=a.programs_removed, product_us=round(product, 1),
        ratio=round(saved / product, 2) if product else None, est_saved_us=a.est_us,
        est_ratio=round(saved / a.est_us, 2) if a.est_us else None,
    )))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=None, help="log label (run_int.sh passes it)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--layers", type=int, default=4)
    r.add_argument("--layer-ids", default=None)
    r.add_argument("--steps", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--chip", type=int, default=0, help="converter chip slice 0..3")
    r.add_argument("--root", default=ROOT)
    r.add_argument("--trace-mb", type=int, default=256)
    r.add_argument("--modes", default="eager,traced")
    r.add_argument("--out", required=True)
    c = sub.add_parser("cmp")
    c.add_argument("a")
    c.add_argument("b")
    g = sub.add_parser("gain")
    g.add_argument("a", help="flag-off traced run (.pt)")
    g.add_argument("b", help="flag-on traced run (.pt)")
    g.add_argument("--programs-removed", type=int, required=True)
    g.add_argument("--B", type=int, default=4)
    g.add_argument("--est-us", type=float, default=0.0, help="the estimate of the lever (the 50 % gate)")
    a = ap.parse_args()
    t0 = time.time()
    {"run": run, "cmp": cmp, "gain": gain}[a.cmd](a)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
