# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-moeblock: the fused moe_front in the full model, one chip slice, versus the stock chain (same pattern as p3_compare.py).

  run   --layers N | --layer-ids a,b --steps S --out f.pt   one process = one setting (``QWEN4_MOE_FRONT=1`` in the environment or not): the
                        model eager, then traced, same random tokens; per step tokens, candidate rows, final hidden (eager); with the front on,
                        the status record of EVERY layer's front is read after every eager step (kernels missing / wait timeouts) and after the
                        traced run; replay-only step time.  Eager vs traced must be bit-identical.
  cmp   a.pt b.pt       PCC of hidden / candidates between two settings (front off vs on), token agreement, replay-only times.
  dual  --layers N ...  ``QWEN4_MOE_FRONT=1 QWEN4_MOE_FRONT_KEEP_STOCK=1``: every MoE block runs the front AND the stock chain on the SAME input
                        (the model continues on the front's output): per layer fraction of tokens whose top-8 set differs (ties vs the bf16
                        oracle logits split off), PCC of the two MoE partials, front vs oracle routing.

Run through chips.sh with ``QWEN4_LAYER_IMPL=`` (empty: the layer module of THIS tree).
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
ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"  # chain-order QSA store (wconv2)


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def rec(**k):
    print(json.dumps(k, default=str), flush=True)


def build(a, mesh, mode, ids):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    return M.Qwen4Model(
        mesh, CFG, a.root, chip=a.chip, layer_ids=ids,
        options=M.ModelOptions(split_trace=True, use_trace=(mode == "traced"), warm_calls=1),
    )  # fmt: skip


def fronts(m):
    return [(ly.index, ly.moe_shard.blk.front) for ly in m.layers if ly.moe_shard.blk.front is not None]


def status_bad(m, where):
    """Read every layer's front status; -> list of layers with a missing kernel record or a wait timeout."""
    bad = []
    for idx, f in fronts(m):
        s = f.read_status()
        if not s["ok"]:
            bad.append(dict(layer=idx, status=s))
    rec(ev="status", where=where, layers=len(fronts(m)), bad=bad)
    return bad


def layer_ids_of(a):
    return [int(x) for x in a.layer_ids.split(",")] if a.layer_ids else list(range(a.layers))


def dram_report(mesh, tag):
    import ttnn

    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    rec(ev="dram", tag=tag, allocated=v.total_bytes_allocated_per_bank * v.num_banks, per_bank=v.total_bytes_allocated_per_bank,
        free_per_bank=v.total_bytes_free_per_bank, largest_free_per_bank=v.largest_contiguous_bytes_free_per_bank)  # fmt: skip


def run(a):
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    toks = torch.randint(0, CFG.vocab_size, (32, a.steps), generator=torch.Generator().manual_seed(a.seed))
    ids = layer_ids_of(a)
    rec(
        ev="args",
        **vars(a),
        front=F.enabled(),
        r1=F.r1_enabled(),
        keep_stock=os.environ.get(F.ENV + "_KEEP_STOCK"),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
    )
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    res = {}
    bad_all = []
    try:
        dram_report(mesh, "empty")
        for mode in a.modes.split(","):
            m = build(a, mesh, mode, ids)
            taps = []
            orig = m.parts.head.head

            def tap(hidden, orig=orig, taps=taps):
                taps.append(ttnn.to_torch(hidden).float().reshape(32, -1).clone())
                return orig(hidden)

            if mode == "eager":
                m.parts.head.head = tap
            rec(ev="built", mode=mode, secs=round(m.build_s, 1), variants=m.variant_count(), fronts=len(fronts(m)))
            dram_report(mesh, f"built_{mode}")
            m.reset_state()
            tokens, cands, walls = [], [], []
            for pos in range(a.steps):
                if fronts(m):
                    for _, f in fronts(m):
                        f.reset_status()
                r = m.step(toks[:, pos], pos)
                tokens.append(r.tokens.clone())
                cands.append(ttnn.to_torch(m._cand).float().reshape(32, -1).clone())
                walls.append(round(r.wall_s * 1e3, 2))
                if mode == "eager" and fronts(m):
                    bad_all += status_bad(m, f"eager step {pos}")
            d = dict(tokens=torch.stack(tokens), cands=torch.stack(cands), hidden=torch.stack(taps) if taps else None)
            rec(ev="run", mode=mode, wall_ms_last=walls[-6:])
            if mode == "traced":
                if fronts(m):
                    bad_all += status_bad(m, "traced (last replayed step)")
                try:
                    d["replay_only"] = m.replay_only_us(a.steps - 1)
                    rec(ev="replay_only", **d["replay_only"])
                    if fronts(m):
                        bad_all += status_bad(m, "after replay_only (many replays)")
                except KeyError as e:
                    rec(ev="replay_only_unavailable", err=str(e))
            res[mode] = d
            m.close()
            del m
    finally:
        ttnn.close_mesh_device(mesh)
    if "eager" in res and "traced" in res:
        e, t = res["eager"], res["traced"]
        same = dict(tokens=torch.equal(e["tokens"], t["tokens"]), cands=torch.equal(e["cands"], t["cands"]))
        rec(ev="eager_vs_traced", **same, ok=all(same.values()))
    rec(ev="status_summary", front=F.enabled(), r1=F.r1_enabled(), bad=len(bad_all))
    torch.save(dict(args=vars(a), front=F.enabled(), r1=F.r1_enabled(), res=res), a.out)
    rec(ev="saved", path=a.out)


def cmp(a):
    x, y = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
    print(f"A = {a.a} (front={x['front']}, r1={x.get('r1')})   B = {a.b} (front={y['front']}, r1={y.get('r1')})")
    for mode in x["res"]:
        if mode not in y["res"]:
            continue
        p, q = x["res"][mode], y["res"][mode]
        out = dict(mode=mode, tokens_equal=float((p["tokens"] == q["tokens"]).float().mean()))
        if p["hidden"] is not None and q["hidden"] is not None:
            out["hidden_pcc_per_step"] = [
                round(pcc(p["hidden"][s], q["hidden"][s]), 6) for s in range(p["hidden"].shape[0])
            ]
            out["hidden_max_abs_diff"] = float((p["hidden"] - q["hidden"]).abs().max())
        out["cands_bit_identical"] = torch.equal(p["cands"], q["cands"])
        out["cand_pcc_per_step"] = [round(pcc(p["cands"][s], q["cands"][s]), 6) for s in range(p["cands"].shape[0])]
        print(json.dumps(out))
    for tag, r in (("A", x), ("B", y)):
        for mode, d in r["res"].items():
            if d.get("replay_only"):
                print(tag, mode, "replay_only_us", d["replay_only"])


def dual(a):
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    assert (
        F.enabled() and os.environ.get(F.ENV + "_KEEP_STOCK") == "1"
    ), "dual needs QWEN4_MOE_FRONT=1 QWEN4_MOE_FRONT_KEEP_STOCK=1"
    toks = torch.randint(0, CFG.vocab_size, (32, a.steps), generator=torch.Generator().manual_seed(a.seed))
    ids = layer_ids_of(a)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    stats = {}
    try:
        m = build(a, mesh, "eager", ids)
        rec(ev="built", secs=round(m.build_s, 1), fronts=len(fronts(m)))
        cur = dict(step=0)
        for ly in m.layers:
            shard, idx = ly.moe_shard, ly.index

            def partial(x, keep_routing=False, shard=shard, idx=idx):
                blk = shard.blk
                blk.use_front = True
                of = blk.block(x, keep_routing=True)
                rf = blk.last_routing
                tf = ttnn.to_torch(of).float().reshape(32, -1).clone()
                blk.use_front = False
                os_ = blk.block(x, keep_routing=True)
                rs = blk.last_routing
                ts = ttnn.to_torch(os_).float().reshape(32, -1).clone()
                blk.use_front = True
                ttnn.deallocate(os_)
                xt = ttnn.to_torch(x).float().reshape(32, -1).bfloat16()
                lg, _, oi = mb.oracle_routing(xt, shard.bw.router, 8, True)
                mf_, mt_, mr_ = mb.match_top8(rf[0], lg, oi)
                ms_, mts, mrs = mb.match_top8(rs[0], lg, oi)
                same = torch.tensor([set(p.tolist()) == set(q.tolist()) for p, q in zip(rf[0], rs[0])])
                d = stats.setdefault(
                    idx, dict(tokens=0, differ=0, differ_tie=0, front=[0, 0, 0], stock=[0, 0, 0], pcc=[], pcc_same=[])
                )
                d["tokens"] += 32
                d["differ"] += int((~same).sum())
                top9 = torch.topk(lg, 9, dim=-1).values
                d["differ_tie"] += int(
                    (~same & (top9[:, 7] == top9[:, 8])).sum()
                )  # sets differ AND the oracle logits tie at the 8th / 9th
                if same.any():
                    d["pcc_same"].append(
                        pcc(tf[same], ts[same])
                    )  # the two MoE partials on the tokens both chains routed identically
                for k, v in (("front", (mf_, mt_, mr_)), ("stock", (ms_, mts, mrs))):
                    d[k] = [u + w for u, w in zip(d[k], v)]
                d["pcc"].append(pcc(tf, ts))
                return of

            shard.partial = partial
        m.reset_state()
        for pos in range(a.steps):
            m.step(toks[:, pos], pos)
            bad = status_bad(m, f"dual step {pos}")
            for _, f in fronts(m):
                f.reset_status()
            if bad:
                break
        m.close()
    finally:
        ttnn.close_mesh_device(mesh)
    tot = dict(tokens=0, differ=0, differ_tie=0, front=[0, 0, 0], stock=[0, 0, 0])
    for i, d in sorted(stats.items()):
        rec(ev="layer", layer=i, tokens=d["tokens"], differ=d["differ"], differ_tie=d["differ_tie"], front_exact_tie_real=d["front"],
            stock_exact_tie_real=d["stock"], moe_pcc_min=round(min(d["pcc"]), 6), moe_pcc_mean=round(sum(d["pcc"]) / len(d["pcc"]), 6),
            moe_pcc_same_routing_min=round(min(d["pcc_same"]), 6) if d["pcc_same"] else None)  # fmt: skip
        tot["tokens"] += d["tokens"]
        tot["differ"] += d["differ"]
        tot["differ_tie"] += d["differ_tie"]
        tot["front"] = [u + w for u, w in zip(tot["front"], d["front"])]
        tot["stock"] = [u + w for u, w in zip(tot["stock"], d["stock"])]
    rec(ev="total", **tot, differ_frac=tot["differ"] / max(tot["tokens"], 1),
        pcc_same_routing_min=min((min(d["pcc_same"]) for d in stats.values() if d["pcc_same"]), default=None))  # fmt: skip
    torch.save(dict(args=vars(a), stats=stats), a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "dual"):
        r = sub.add_parser(name)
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
    a = ap.parse_args()
    t0 = time.time()
    {"run": run, "cmp": cmp, "dual": dual}[a.cmd](a)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
