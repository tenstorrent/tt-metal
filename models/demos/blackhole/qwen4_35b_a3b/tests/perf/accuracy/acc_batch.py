# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B live users (``QWEN4_B``) vs the B=32 run on the same tokens: do the live users see the same numbers? CPU only, on ``run_acc_device.py`` outputs.

  bits    first (layer, position, tap) where users 0..B-1 differ from the B=32 run (bit equality per tap), taps of the segment files
          ``--ref`` (B=32) and ``--cmp`` (B); "all equal" when none differs
  text    paired NLL / KL / agreement of users 0..B-1 (final hidden through the bfp8 head), ref = B=32, lever = B
  routes  router top-8 of slice 0 in a B run: are the dead rows (B..31) identical to each other, how many experts does each chip activate with and
          without them (A_live vs A_all: the dead rows cost A(B+1) - A(B))

    python acc_batch.py bits --live 4 --ref acc/b32_main_*.pt --cmp acc/b4_main_*.pt
    python acc_batch.py text --live 4 --ref acc/sw_dflt_main_28_40.pt acc/sw_dflt_docs0_28_40.pt --cmp ...
    python acc_batch.py routes --live 4 --cmp acc/b4_main_*.pt --out routes_b4.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

USERS_DIM = {
    "R_mid": 2,
    "R_out": 2,
    "attn_sum": 1,
    "mlp_sum": 1,
    "blk_attn": 1,
    "blk_mlp": 1,
    "route_idx": 1,
    "route_scores": 1,
}
LOCAL = 64  # routed experts per chip (EP4 of 256)


def first_difference(ref: dict, cmp: dict, live: int):
    """(layer, position, tap) of the first mismatch of users 0..live-1 over the per-layer taps, layers in order, else None."""
    layers = sorted({i for k in USERS_DIM for i in ref.get(k, {})})
    best = None
    for i in layers:
        for k, dim in USERS_DIM.items():
            if i not in ref.get(k, {}) or i not in cmp.get(k, {}):
                continue
            a, b = ref[k][i].narrow(dim, 0, live), cmp[k][i].narrow(dim, 0, live)
            bad = (a != b).reshape(a.shape[0], -1).any(-1).nonzero()
            if bad.numel():
                cand = (i, int(bad[0]), k)
                best = cand if best is None or cand[:2] < best[:2] else best
        if best is not None and best[0] == i:
            return best
    return best


def load_all(paths):
    out = {}
    for p in paths:
        d = torch.load(p)
        for k, v in d.items():
            if isinstance(v, dict):
                out.setdefault(k, {}).update(v)
            else:
                out[k] = v
    return out


def cmd_bits(a):
    ref, cmp = load_all(a.ref), load_all(a.cmp)
    diff = first_difference(ref, cmp, a.live)
    res = dict(live=a.live, first_difference=diff)
    if "hidden" in ref and "hidden" in cmp:
        res["hidden_equal"] = bool(torch.equal(ref["hidden"][:, : a.live], cmp["hidden"][:, : a.live]))
    taps = [k for k in USERS_DIM if k in ref and k in cmp]
    res["taps_compared"] = taps
    print(json.dumps(res))


def cmd_text(a):
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM_HEAD_NAME, Qwen4Checkpoint
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_levers_text import compare, load, summarize
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import QuantSource
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

    torch.set_num_threads(6)
    head = QuantSource(Qwen4Checkpoint(SNAPSHOT), {"lm_head": "bfp8"}).tensor(LM_HEAD_NAME).float()
    parts, exact = [], []
    for r, c in zip(a.ref, a.cmp):
        tr, hr = load([r])
        tc, hc = load([c])
        assert torch.equal(tr, tc)
        hr, hc, tk = hr[: a.live], hc[: a.live], tr[: a.live]
        exact.append(bool(torch.equal(hr, hc)))
        part = compare(hr, hc, head, tk)
        parts.append(
            {k: torch.cat([v, v]) if v.shape[0] == 1 else v for k, v in part.items()}
        )  # >= 2 clusters for the bootstrap
    res = summarize(parts, first=8) if len(parts) * a.live > 1 else {}
    res.update(live=a.live, batches=len(parts), hidden_bit_equal_per_batch=exact)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_routes(a):
    d = load_all(a.cmp)
    idx, sc = d["route_idx"], d["route_scores"]  # layer -> [S, 32, 8]
    live = a.live
    rows = dict(layers=0, dead_identical=0, dead_scores_identical=0, dead_equals_a_live_row=0, steps=0)
    over = {k: [] for k in range(4)}
    a_live_all, a_all_all = [], []
    for i in sorted(idx):
        ri, rs = idx[i], sc[i]
        S = ri.shape[0]
        for p in range(S):
            dead = ri[p, live:].sort(-1).values
            ident = bool((dead == dead[:1]).all()) if live < 32 else True
            rows["steps"] += 1
            rows["dead_identical"] += ident
            if live < 32:
                rows["dead_scores_identical"] += bool((rs[p, live:] == rs[p, live : live + 1]).all())
                lv = ri[p, :live].sort(-1).values
                rows["dead_equals_a_live_row"] += bool((lv == dead[:1]).all(-1).any())
            al, aa = [], []
            for k in range(4):
                inl = lambda x: ((x >= k * LOCAL) & (x < (k + 1) * LOCAL))  # noqa: E731
                al.append(len(set(ri[p, :live][inl(ri[p, :live])].tolist())))
                aa.append(len(set(ri[p][inl(ri[p])].tolist())))
                over[k].append(aa[-1] - al[-1])
            a_live_all.append(max(al))
            a_all_all.append(max(aa))
    n = len(a_live_all)
    res = dict(
        live=live, layers=len(idx), layer_steps=rows["steps"], dead_rows_identical_frac=rows["dead_identical"] / rows["steps"],
        dead_scores_identical_frac=rows["dead_scores_identical"] / rows["steps"] if live < 32 else 1.0,
        dead_equals_a_live_row_frac=rows["dead_equals_a_live_row"] / rows["steps"] if live < 32 else 0.0,
        A_busiest_live=sum(a_live_all) / n, A_busiest_all=sum(a_all_all) / n,
        dead_overhead_per_chip_mean=[sum(over[k]) / len(over[k]) for k in range(4)],
        dead_overhead_max=max(max(v) for v in over.values()),
    )  # fmt: skip
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bits", "text", "routes"])
    ap.add_argument("--live", type=int, required=True)
    ap.add_argument("--ref", nargs="+")
    ap.add_argument("--cmp", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"bits": cmd_bits, "text": cmd_text, "routes": cmd_routes}[a.mode](a)


if __name__ == "__main__":
    main()
