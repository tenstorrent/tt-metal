# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 1: ``ttnn/draft/dflash2.py`` (per-rank stock-op program, tp = 1 with the TP4 per-rank shapes) against its torch mirror, on the ttsim
Blackhole SIMULATOR (or a chip). NOT a pytest (it opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && unset TT_METAL_MOCK_CLUSTER_DESC_PATH
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_sim -t 3000 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/draft_sim_check.py [--rounds N] [--no-selector]

The fixture is a random draft with the per-rank structure of the real one (4 q heads, 1 KV head, hd 128, conv group count 32) at hidden 512 / 2 layers /
window 128 (ring 160 slots, positions wrap). Per round: D5 append (garbage rows beyond ADV) -> D6 block -> selector, compared with the mirror
(``conv_exact`` + ``score_fp32``). Prints one SUMMARY line (sim=1). Timings are meaningless on the simulator.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DraftTT, build_tables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import run_lockstep, selector_lockstep
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

PROGRAM = Path("/home/ttuser/ssinghal/qwen4_program")
CFG = DraftConfig(
    hidden=512,
    layers=2,
    nh=4,
    nkv=1,
    hd=128,
    inter=768,
    window=128,
    theta=1.0e4,
    block=8,
    mask_id=1000,
    taps=(3, 5, 7, 9, 11),
    conv_k=2,
    conv_gs=16,
    rank=64,
    topk=16,
    vocab=1024,
    mult=1.0,
)
# tp 4 fixture: the real head structure (16 q heads over 4 ranks = 4 each, 2 KV heads: ranks (0, 1) / (2, 3) share one), all ranks in lockstep on ONE device
CFG_TP4 = DraftConfig(
    hidden=512,
    layers=2,
    nh=16,
    nkv=2,
    hd=128,
    inter=768,
    window=128,
    theta=1.0e4,
    block=8,
    mask_id=1000,
    taps=(3, 5, 7, 9, 11),
    conv_k=2,
    conv_gs=16,
    rank=64,
    topk=16,
    vocab=1024,
    mult=1.0,
)


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.float().flatten(), b.float().flatten()]))[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--no-selector", action="store_true")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument(
        "--fused",
        default="",
        help="phase 2: run ttnn/draft/dflash2f.DraftFused with these fused ops (comma list of FusedOpts fields, 'all', or 'v3' = the default knobs; unnamed knobs = stock v0); default = the stock phase 1 program",
    )
    ap.add_argument(
        "--bench-path",
        action="store_true",
        help="the G-E1 bench's setup: ONE shared device embed table, rings bulk-loaded from the host mirror after the warm-up (DraftTT.load_ring)",
    )
    ap.add_argument(
        "--tp",
        type=int,
        default=1,
        choices=[1, 4],
        help="4: the four ranks of the TP design in lockstep on this one device (CFG_TP4)",
    )
    a = ap.parse_args(argv)
    CFG = CFG_TP4 if a.tp == 4 else globals()["CFG"]
    t0 = time.time()
    B, n = 4, 400
    d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
    g = torch.Generator().manual_seed(2)
    embed = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
    ids = [torch.randint(0, 900, (n,), generator=g) for _ in range(B)]
    taps = [(torch.randn(CFG.ntaps, n, CFG.hidden, generator=g) * 0.7).to(torch.bfloat16) for _ in range(B)]
    raw = load_raw(d)
    mir = DraftMirror(
        raw,
        CFG,
        a.tp,
        embed,
        head,
        dt=torch.bfloat16,
        ar_mode="seq" if a.tp > 1 else "fp32",
        conv_exact=True,
        score_fp32=True,
    )
    mir.new_rings(B)
    mir32 = DraftMirror(
        raw, CFG, a.tp, embed, head, dt=torch.float32
    )  # the exact algebra: what both bf16 programs approximate
    mir32.new_rings(B)
    dev = open_dev()
    per = CFG.vocab // a.tp
    if a.bench_path:
        embed = ttnn.from_torch(
            embed, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    mk = DraftTT
    kw = {}
    if a.fused:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts

        fields = FusedOpts.__dataclass_fields__
        base = (
            "conv",
            "ring",
            "d5",
            "attn",
            "mlp",
        )  # 'all' = these five; knobs: name (bool True) or name=int, e.g. ``all,mm_tiles=32,head_bf8``
        want = {}
        for tok in (t for t in a.fused.split(",") if t):
            k, _, v = tok.partition("=")
            if k == "all":
                want.update({f: True for f in base})
                continue
            if k == "v3":  # the default config's knobs (G-E2b)
                want.update(mm_tiles=32, norm_cores=16, head_bf8=True)
                continue
            assert k in fields, f"unknown fused op {k}"
            want[k] = int(v) if v else True
        opts = {f: want.get(f, False) for f in base}
        opts.update({k: v for k, v in want.items() if k not in base})
        mk, kw = DraftFused, dict(opts=FusedOpts.v0(**opts))  # knobs not named stay at the stock v0 values
        print("fused ops:", want, flush=True)
    ranks = [
        mk(
            dev,
            shard_weights(raw, CFG, a.tp, r),
            CFG,
            lanes=B,
            embed=embed,
            lm_head_shard=head[r * per : (r + 1) * per],
            **kw,
        )
        for r in range(a.tp)
    ]
    tt = ranks[0]
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    p = [0] * B

    def d5(p_ctx, adv, garbage_from=None):
        rows = torch.zeros(CFG.ntaps, B * LANE_ROWS, CFG.hidden, dtype=torch.bfloat16)
        for u in range(B):
            for j in range(LANE_ROWS):
                ok = (j < adv[u]) if garbage_from is None else True
                rows[:, j * B + u] = (
                    taps[u][:, p_ctx[u] + j] if ok else (torch.randn(CFG.ntaps, CFG.hidden) * 9).to(torch.bfloat16)
                )
        T = build_tables(CFG, B, p_ctx, p_ctx, 4)
        cat = rows.permute(1, 0, 2).reshape(1, 1, B * LANE_ROWS, -1)
        for rk in ranks:
            rk.append(rk.up(cat), T)
        mir.append_all(rows, p_ctx, adv)
        mir32.append_all(rows.float(), p_ctx, adv)

    # warm: fill the rings to p0s with all-valid rows (finished lanes append garbage at their own p with adv 0)
    p0s = [16, 48, 96, 136]
    for step in range(max(p0s) // LANE_ROWS):
        adv = [LANE_ROWS if p[u] < p0s[u] else 0 for u in range(B)]
        d5(p, adv)
        p = [p[u] + adv[u] for u in range(B)]
    print(f"warm done p={p} {time.time() - t0:.0f}s", flush=True)
    if (
        a.bench_path
    ):  # overwrite the device rings with the mirror's (what the bench does at p0): later rounds + the PCC below read the loaded rings
        for r, rk in enumerate(ranks):
            rk.load_ring(mir.rings[r])
    for l in range(CFG.layers):  # the D5 ring write: bit-for-bit up to the matmul rounding of K / V
        for name, ring_tt, ring_m in (
            ("K", tt.ringK[l], mir.rings[0].K[l]),
            ("V", tt.ringV[l], mir.rings[0].V[l]),
        ):  # rank 0
            a_ = ttnn.to_torch(ring_tt).reshape(B, CFG.ring_slots, CFG.hd)
            valid = torch.zeros(B, CFG.ring_slots, dtype=torch.bool)
            for u in range(B):
                valid[u, : min(p[u], CFG.ring_slots)] = True  # slots ever written (positions < p, p < RS at warm)
            print(f"  ring{name}[{l}] PCC {pcc(a_[valid], ring_m[:, :, 0][valid]):.5f} (written slots) ", flush=True)

    rng = np.random.default_rng(7)
    rec = []
    for rnd in range(a.rounds):
        anchors = [int(ids[u][p[u]]) for u in range(B)]
        T = build_tables(CFG, B, p, p, 4)
        blk = torch.full((B, LANE_ROWS), CFG.mask_id, dtype=torch.long)
        blk[:, 0] = torch.tensor(anchors)
        hid_dev = tt.block(blk.reshape(-1), T) if a.tp == 1 else run_lockstep(ranks, blk.reshape(-1), T)
        hid_tt = ttnn.to_torch(hid_dev).reshape(B, LANE_ROWS, CFG.hidden)
        hid_m = mir.block(anchors, p)
        hid_32 = mir32.block(anchors, p)
        r = dict(
            rnd=rnd,
            pcc=pcc(hid_tt, hid_m),
            maxerr=float((hid_tt.float() - hid_m.float()).abs().max()),
            eq=None,
            pcc32=pcc(hid_tt, hid_32),
            pcc32_m=pcc(hid_m, hid_32),
        )
        if (
            not a.no_selector and a.tp > 1
        ):  # tp ranks: top-16 per vocab shard, host merge, masked codebook gathers, batched edges + walk op, vs the mirror's propose on the same hidden
            hd_ = tt.up(hid_tt.reshape(1, 1, B * LANE_ROWS, CFG.hidden))
            r["eq"] = selector_lockstep(ranks, hd_, anchors, a.k).tolist() == mir.propose(hid_tt, anchors, a.k).tolist()
            r["eq_dev"] = r["eq"]
        elif not a.no_selector:  # the selector on the SAME hidden (the TT one): device vs mirror tables, then the walks
            cand, val, trans = tt.scores(tt.up(hid_tt.reshape(1, 1, B * LANE_ROWS, CFG.hidden)), anchors, a.k)
            cand_m, un_m, tr_m = mir.selector_tables(hid_tt, anchors, a.k)
            same = [sorted(cand[i].tolist()) == sorted(cand_m[i].tolist()) for i in range(B * a.k)]
            r["cand_sets"] = float(np.mean(same))
            # a differing set must be a TIE at the 16th logit (stock ttnn.topk does not break ties by lower id): same 16th value on both sides
            r["diff_is_tie"] = all(float(val[i].min()) == float(un_m[i].min()) for i in range(B * a.k) if not same[i])
            # edge scores [row, pred slot, cand slot]: the cand axis is this row's candidate order, the pred axis the PREVIOUS row's (the anchor for j = 0);
            # align both by candidate id, on rows whose candidate sets (and the previous row's) are equal
            ident = torch.arange(CFG.topk)
            ok_rows, t1, t2 = [], [], []
            for i in range(B * a.k):
                j = i % a.k
                if not same[i] or (j and not same[i - 1]):
                    continue
                c1, c2 = cand[i].argsort(), cand_m[i].argsort()
                q1, q2 = (ident, ident) if j == 0 else (cand[i - 1].argsort(), cand_m[i - 1].argsort())
                t1.append(trans[i][q1][:, c1])
                t2.append(tr_m[i][q2][:, c2])
            if t1:
                r["trans_pcc"] = pcc(torch.stack(t1), torch.stack(t2))
            r["eq"] = DraftTT.walk_host(cand, val, trans, B, a.k).tolist() == mir.propose(hid_tt, anchors, a.k).tolist()
            r["eq_dev"] = (
                tt.propose_device(tt.up(hid_tt.reshape(1, 1, B * LANE_ROWS, CFG.hidden)), anchors, a.k).tolist()
                == DraftTT.walk_host(cand, val, trans, B, a.k).tolist()
            )
        rec.append(r)
        print(
            f"round {rnd} p={p} hidden PCC {r['pcc']:.5f} maxerr {r['maxerr']:.3f} vs fp32 mirror {r['pcc32']:.5f} (bf16 mirror vs fp32 {r['pcc32_m']:.5f}) selector: cand sets equal {r.get('cand_sets')} trans PCC {r.get('trans_pcc')} diff_is_tie={r.get('diff_is_tie')} proposals_equal={r['eq']} device_walk_equal={r.get('eq_dev')} {time.time() - t0:.0f}s",
            flush=True,
        )
        adv = [int(x) for x in rng.integers(1, 9, B)]
        d5(p, adv)
        p = [p[u] + adv[u] for u in range(B)]
    print(
        f"explicit matmul configs on rank 0: {tt.mm_explicit}; sharded norms: {getattr(tt, 'norm_sharded', 0)}",
        flush=True,
    )
    close_dev(dev)
    ok = min(r["pcc"] for r in rec) >= 0.995
    print(
        f"SUMMARY sim=1 ke_sim rounds={len(rec)} hidden_pcc_min={min(r['pcc'] for r in rec):.5f} proposals_equal={sum(bool(r['eq']) for r in rec)}/{len(rec)} device_walk_equal={sum(bool(r.get('eq_dev')) for r in rec)}/{len(rec)} {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
