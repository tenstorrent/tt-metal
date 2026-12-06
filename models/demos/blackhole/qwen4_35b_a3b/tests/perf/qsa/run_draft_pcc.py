# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-69 fix S rung (ONE chip OR the ttsim simulator; ``bin/sim.sh run b2-qsa -- python run_draft_pcc.py ...``): the DRAFT passes (passes 2 .. D + 1 of the MTP layer: scratch KV row, no index
state, ONE query-only index_tail4; ``StepInputs.host_lanes_draft`` + ``QsaChipStock.draft``) on the SAME caches as pass 1 of the rows chain A (``rows_per_user`` 3 / 4).  Per round:
 1. pass 1 of A (all rows) vs the plain K = 1 control P (``rows_per_user=1``) run row after row (the D-69 check: out / attn / sel / kv / idx / ring bit-equal);
 2. the draft passes d = 1 .. D of A on their own step-input dicts (own random hidden per (user, row, d), lane positions = pass-1 positions + d);
 3. STATE check A vs P: kv rows [0, ctx - 1 - 8), compressed index cache and ring are bit-equal to the clean pass-1 state (the draft passes wrote none of them), the scratch rows of every written
    (user, row, d) are non-zero, the dead row ctx - 1 is exactly 0;
 4. REFERENCE of the draft pass outputs: the state of P is snapshotted; per row j (all users at once) it is restored and P runs the plain decode at q = p_j + d for d = 1 .. D (own write at q,
    history <= p_j, the earlier draft entries of row j at p_j + 1 .. q - 1): A's draft out / attn rows of row j must match BIT-FOR-BIT when no position p_j + 1 .. q is = 3 mod 4 (same token set, same order) and with PCC >= 0.9999
    when a block completes inside p_j + 1 .. q (the plain run then selects that block as a compressed block, the draft sees its 4 tokens individually: same set, other order); A's selected ids never contain a later pass-1 entry (p_j + 1 .. p_j + d);
 5. P is restored (clean) and the next round's pass 1 must again be bit-equal (a draft pass that had left state behind shows there).
``--ksplit 1``: A is the K-split chain: PCC > 0.9995 vs the plain rows, kv / idx / ring still bit-equal.  ``--broken-state 1``: the BROKEN variant: the draft passes run the normal row programs with the
index position at q (they write real index state): the state check / the next round must FAIL.  One ``SUMMARY`` line per round (sim=1 on ttsim).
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
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
os.environ["QWEN4_QSA_ROWS34"] = "1"
os.environ["QWEN4_QSA_DRAFT_SCRATCH"] = "1"

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import (  # noqa: E402
    SCRATCH_ROWS,
    SENT,
    TILE,
    QsaChipStock,
    QsaShape,
    StepInputs,
    scratch_row,
)

SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
FAST = dict(fused=True, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True)


def summary(**kw):
    print("SUMMARY " + " ".join([f"sim={SIM}"] + [f"{k}={v}" for k, v in kw.items()]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rpu", type=int, default=3, choices=(3, 4))
    ap.add_argument(
        "--users", type=int, default=5
    )  # pool users (the pair's users); > 4 = more users than index query pairs
    ap.add_argument("--live", type=int, default=0)  # live users (0 = all)
    ap.add_argument("--hist", type=int, default=64)  # multiple of 4
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--passes", type=int, default=1)  # D draft passes (rpu 3: 1, rpu 4: 1 or 2)
    ap.add_argument("--ksplit", type=int, default=0)
    ap.add_argument(
        "--broken-state", type=int, default=0, help="BROKEN variant: the draft passes write real index state"
    )
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument("--cap", type=int, default=8320)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--tailfuse",
        type=int,
        default=0,
        help="D-116 (c): the ROWS chain (pass 1 and the draft passes) with tail_fuse; the plain control stays unfused",
    )
    ap.add_argument("--save-dir", default=None, help="sim run: save the draft outputs of every round (.pt)")
    ap.add_argument(
        "--compare-dir", default=None, help="silicon run: bit-compare the draft outputs with the saved sim outputs"
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert a.hist % 4 == 0 and 1 <= a.passes and a.passes * a.rpu <= SCRATCH_ROWS
    torch.set_num_threads(4)
    rpu, U, D = a.rpu, a.users, a.passes
    live = a.live or U
    w, cfg = qd.load_weights(a.layer)
    ws = w.chip_shard(cfg.per_chip(4).qsa, a.head)
    case = qd.make_case(w, users=U, hist=a.hist, steps=rpu * a.rounds * (1 + D) + 2, seed=a.seed)
    kvh = a.head % cfg.per_chip(4).qsa.kv_tp
    cos, sin = qd.rope_table_cfg(ws.dims, a.hist + 4 * rpu * a.rounds + 16)
    H = ws.dims.hidden_size
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap, pad_to=2112)
    cap, keep_rows = a.cap, a.cap - 1 - SCRATCH_ROWS  # kv rows [0, keep_rows) hold true entries only
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    ok = True
    try:

        def build(rows, split, fuse=False):
            ch = QsaChipStock(
                dev, ws, shape, 0, wdtype="bf8", sdpa_chunk=96, mask_out=False, kv_mode="row", rows_per_user=rows,
                ksplit=bool(split), tail_fuse=fuse, **FAST,
            )  # fmt: skip
            ch.tap = ("sparse", "flat")
            blocks = qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
            ch.load_history(case["keys"][:, kvh : kvh + 1], case["values"][:, kvh : kvh + 1], blocks)
            if ch.ks:  # the MODEL's pool (reset zeroes kv): ones columns only on the written rows [0, hist)
                kv = ttnn.to_torch(ch.kv).clone()
                kv[:, :, a.hist :, ksp.HD : ksp.K_COL] = 0
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(kv, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), ch.kv
                )
            return ch

        t0 = time.time()
        plain, rows = build(1, 0), build(rpu, a.ksplit, bool(a.tailfuse))  # plain K = 1 control first
        rows.draft_index_state = bool(a.broken_state)
        summary(rung="DRAFT", event="init", rpu=rpu, users=U, live=live, hist=a.hist, passes=D, ks=a.ksplit,
                broken_state=a.broken_state, s=round(time.time() - t0, 1))  # fmt: skip
        inp_m, inp_p = StepInputs(shape, 0, cos, sin, live, rpu), StepInputs(shape, 0, cos, sin, live, 1)
        n_user = [a.hist + (u % 4) for u in range(live)]
        g = torch.Generator().manual_seed(100 + a.seed)
        draft_inp = {d: {} for d in range(1, D + 1)}  # own step-input dicts of the draft passes (never pass 1's)

        def run(chain, inputs, lane_pos, x, host=None):
            chain.set_inputs(host if host is not None else inputs.host_lanes(lane_pos))
            chain.set_hidden(x)
            out = ttnn.to_torch(chain.run())
            ttnn.synchronize_device(dev)
            return (
                out[0, 0].float(),
                chain.dbg["flat"][0, 0].float(),
                chain.dbg["sparse"][0, 0].to(torch.int64) & 0xFFFFFFFF,
            )

        def run_draft(d, lane_pos, x):
            saved = rows.inp, rows.draft
            rows.inp, rows.draft = draft_inp[d], d
            try:
                return run(
                    rows,
                    None,
                    None,
                    x,
                    host=inp_m.host_lanes_draft(lane_pos, d, broken_index_state=bool(a.broken_state)),
                )
            finally:
                rows.inp, rows.draft = saved

        def state(chain):
            return [ttnn.to_torch(t) for t in (chain.kv, chain.idx, chain.ring)]

        def restore(chain, st):
            for t, h in zip((chain.kv, chain.idx, chain.ring), st):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(h, dtype=ttnn.bfloat16, layout=t.layout), t)

        tag = f"R10_rpu{rpu}_u{U}_l{live}_h{a.hist}_d{D}_ks{a.ksplit}"
        for t in range(a.rounds):
            hid = [case["hidden"][rpu * t + r][:live] for r in range(rpu)]
            hid2 = {
                (d, r): case["hidden"][rpu * a.rounds + (t * D + d - 1) * rpu + r][:live]
                for d in range(1, D + 1)
                for r in range(rpu)
            }
            pos1 = [n_user[u] + r for u in range(live) for r in range(rpu)]  # pass-1 lane positions
            res = dict(rung="DRAFT", round=t, rpu=rpu, passes=D, pos=",".join(str(n) for n in n_user))
            # ---- 1. pass 1 vs the plain control (the D-69 check)
            x_m = torch.randn(TILE, H, generator=g).bfloat16()
            for r in range(rpu):
                x_m[r : rpu * live : rpu] = hid[r]
            out_m, flat_m, sp_m = run(rows, inp_m, pos1, x_m)
            bit1 = True
            for r in range(rpu):
                x_p = torch.randn(TILE, H, generator=g).bfloat16()
                x_p[:live] = hid[r]
                o_p, f_p, s_p = run(plain, inp_p, [n_user[u] + r for u in range(live)], x_p)
                m = slice(r, rpu * live, rpu)
                if not a.ksplit:
                    bit1 &= torch.equal(out_m[m], o_p[:live]) and torch.equal(flat_m[m], f_p[:live])
                else:
                    bit1 &= qd.pcc(out_m[m], o_p[:live]) > 0.9995
            # ---- 2. the draft passes of A
            dout = {}
            for d in range(1, D + 1):
                x_d = torch.randn(TILE, H, generator=g).bfloat16()
                for r in range(rpu):
                    x_d[r : rpu * live : rpu] = hid2[(d, r)]
                dout[d] = run_draft(d, pos1, x_d)
            res["dead_absmax"] = max(
                (float(dout[d][0][rpu * live :].abs().max()) if rpu * live < TILE else 0.0) for d in dout
            )
            res["nan"] = int(any(torch.isnan(dout[d][0]).any() for d in dout))
            # ---- 3. state of A == the clean pass-1 state of P (the draft passes wrote none of it)
            kv_a, idx_a, ring_a = state(rows)
            kv_p, idx_p, ring_p = state(plain)
            dead_row = float(kv_a[0, 0, cap - 1].float().abs().max())
            if rows.ks:
                kv_a = ksp.strip_ones(kv_a.float()).bfloat16()
            bits = dict(
                kv=bool(torch.equal(kv_a[0, :live, :keep_rows], kv_p[0, :live, :keep_rows])),
                idx=bool(torch.equal(idx_a[:live], idx_p[:live])),
                ring=bool(torch.equal(ring_a[:, :live], ring_p[:, :live])),
            )
            scr = all(
                float(kv_a[0, u, scratch_row(shape, rpu, d, j)].float().abs().sum()) > 0
                for u in range(live)
                for d in range(1, D + 1)
                for j in range(rpu)
            )
            res.update(bit_pass1=int(bit1), dead_row=dead_row, scratch_written=int(scr))
            res.update({f"bit_{k}": int(v) for k, v in bits.items()})
            # ---- 4. the reference of the draft outputs: plain decode at q = p_j + d on the restored pass-1 state
            snap = state(plain)
            good = (
                bit1 and all(bits.values()) and scr and dead_row == 0.0 and res["dead_absmax"] == 0.0 and not res["nan"]
            )
            cmp_bit, cmp_pcc, worst, edge_pcc = True, [], 1.0, []
            clean_sel = True
            for j in range(rpu):
                restore(plain, snap)
                for d in range(1, D + 1):
                    qs = [n_user[u] + j + d for u in range(live)]
                    x_p = torch.randn(TILE, H, generator=g).bfloat16()
                    x_p[:live] = hid2[(d, j)]
                    o_p, f_p, _ = run(plain, inp_p, qs, x_p)
                    m = slice(j, rpu * live, rpu)
                    for u in range(live):
                        lane = rpu * u + j
                        p_o, p_a = qd.pcc(dout[d][0][lane], o_p[u]), qd.pcc(dout[d][1][lane], f_p[u])
                        eq = torch.equal(dout[d][0][lane], o_p[u]) and torch.equal(dout[d][1][lane], f_p[u])
                        edge = any(
                            (n_user[u] + j + i) % 4 == 3 for i in range(1, d + 1)
                        )  # the plain run completes a block of an earlier draft position: the token set is the same, the order is not
                        (edge_pcc if edge else cmp_pcc).append(min(p_o, p_a))
                        worst = min(worst, p_o, p_a)
                        if not a.ksplit and not edge:
                            cmp_bit &= eq
                        # the draft selection never holds a later pass-1 entry (p_j + 1 .. p_j + d), only true tokens <= p_j and this row's scratch rows
                        if not a.ksplit:
                            row = dout[d][2][lane]
                            sel = set((row[row != SENT] - u * cap).tolist())
                            pj = n_user[u] + j
                            allowed = set(scratch_row(shape, rpu, dd, j) for dd in range(1, d + 1))
                            clean_sel &= (
                                all(s <= pj or s in allowed for s in sel) and scratch_row(shape, rpu, d, j) in sel
                            )
            restore(plain, snap)  # P is clean again
            res.update(cmp_bit=int(cmp_bit), worst_pcc=f"{worst:.6f}", n_edge=len(edge_pcc),
                       edge_min_pcc=f"{min(edge_pcc, default=1.0):.6f}", clean_sel=int(clean_sel))  # fmt: skip
            good = good and cmp_bit and clean_sel and worst > (0.9995 if a.ksplit else 0.9999)
            if (
                a.tailfuse
            ):  # the merged program ran in pass 1 and in every draft pass (a silent fallback would make the check vacuous)
                good = good and rows.tail_fused_runs == (t + 1) * (1 + D)
                res["tail_fused_runs"] = rows.tail_fused_runs
            ok &= bool(good)
            res["ok"] = int(good)
            if a.save_dir:
                Path(a.save_dir).mkdir(parents=True, exist_ok=True)
                torch.save(
                    {f"out{d}": dout[d][0] for d in dout} | {f"flat{d}": dout[d][1] for d in dout},
                    Path(a.save_dir) / f"{tag}_r{t}.pt",
                )
            if a.compare_dir:
                ref = torch.load(Path(a.compare_dir) / f"{tag}_r{t}.pt")
                bad = sum(
                    int((ref[f"{k}{d}"].view(torch.int32) != dout[d][i].view(torch.int32)).sum())
                    for d in dout
                    for i, k in enumerate(("out", "flat"))
                )
                res["simcmp_mismatch"] = bad
                ok &= bad == 0
            summary(**res)
            for u in range(live):  # accept: advance 1 .. rpu rows; the next round's pass 1 overwrites the stale rows
                n_user[u] += 1 + (t + u) % rpu
        plain.close()
        rows.close()
    finally:
        ttnn.close_mesh_device(dev)
    summary(rung="DRAFT", done=1, ok=int(ok))
    if a.out:
        open(a.out, "a").write(
            json.dumps(
                dict(
                    rpu=rpu,
                    users=U,
                    live=live,
                    hist=a.hist,
                    passes=D,
                    ksplit=a.ksplit,
                    broken=a.broken_state,
                    ok=bool(ok),
                )
            )
            + "\n"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
