# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-69 rung (ONE chip OR the ttsim simulator; ``bin/sim.sh run b2-qsa -- python run_rows34_pcc.py ...``): the FAST QSA chain with ``rows_per_user`` 3 / 4 (MTP k = 2 / 3:
lane = (user, row), one index_tail4 program per row, ``QWEN4_QSA_ROWS34=1``) vs the plain K = 1 chain (``rows_per_user=1``, built on the SAME case) run ``rpu`` times per round
on the same inputs (positions n_u, n_u + 1, ...: the sequential decode).  Every user has its own start position (hist + u: all four phases n % 4, so every round crosses 0 / 1
/ 2 block edges) and its own advance (1 .. rpu rows per round: reject = the position is not advanced).  Per round and row r the chain rows must agree BIT-FOR-BIT with the plain run
r: out rows, gated attention, selected token sets (``--ksplit 0``), KV rows, index cache, ring; dead lanes exactly 0; selections causal (row r never selects past n + r).
``--ksplit 1``: the rows chain is the K-split chain (lanes = users x rpu in {4, 8} -> K = 8): PCC vs the plain K = 1 rows (> 0.9995), KV / index / ring still bit-equal.
``--oneindex 1`` (Stage C / K1, any rpu 2 / 3 / 4): the rows chain runs ONE index_tail4 program per round for all rows of a user (the launch count is checked); the same bit-for-bit comparison against the stock plain chain.
``--row-order 0,1`` (rpu 3: the last row's program dropped) / ``0,2,1`` ...: the deliberately BROKEN variants, the checks must FAIL.  One ``SUMMARY`` line per round (sim=1 on ttsim).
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

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import (  # noqa: E402
    SENT,
    TILE,
    QsaChipStock,
    QsaShape,
    StepInputs,
)

SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
FAST = dict(fused=True, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True)


def summary(**kw):
    print("SUMMARY " + " ".join([f"sim={SIM}"] + [f"{k}={v}" for k, v in kw.items()]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rpu", type=int, default=3, choices=(2, 3, 4))
    ap.add_argument("--users", type=int, default=4)  # pool users (the pair's users)
    ap.add_argument("--live", type=int, default=0)  # live users (0 = all); the others are dead pool lanes
    ap.add_argument("--hist", type=int, default=64)  # multiple of 4
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ksplit", type=int, default=0)
    ap.add_argument(
        "--row-order",
        default="",
        help="BROKEN variant: the index_tail4 row programs in this order, e.g. 0,1 (drop the last row)",
    )
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument("--cap", type=int, default=8320)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--tailfuse",
        type=int,
        default=0,
        help="D-116 (c): the ROWS chain with tail_fuse (index_tail4 row program 0 + main_tail_live in one program); the plain control stays unfused",
    )
    ap.add_argument(
        "--oneindex",
        type=int,
        default=0,
        help="Stage C / K1: the ROWS chain runs ONE index_tail4 program for all rows of a user (QWEN4_QSA_ONE_INDEX); the plain control (stock chain) is unchanged; the launch count is checked",
    )
    ap.add_argument("--save-dir", default=None, help="sim run: save the rows chain outputs of every round (.pt)")
    ap.add_argument(
        "--compare-dir", default=None, help="silicon run: bit-compare the rows chain outputs with the saved sim outputs"
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert a.hist % 4 == 0
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    rpu, U = a.rpu, a.users
    live = a.live or U
    w, cfg = qd.load_weights(a.layer)
    ws = w.chip_shard(cfg.per_chip(4).qsa, a.head)
    case = qd.make_case(w, users=U, hist=a.hist, steps=rpu * a.rounds + 2, seed=a.seed)
    kvh = a.head % cfg.per_chip(4).qsa.kv_tp
    cos, sin = qd.rope_table_cfg(ws.dims, a.hist + 4 * rpu * a.rounds + 16)
    H = ws.dims.hidden_size
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap, pad_to=2112)
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    ok = True
    try:

        def build(rows, split, fuse=False, one=False):
            ch = QsaChipStock(
                dev, ws, shape, 0, wdtype="bf8", sdpa_chunk=96, mask_out=False, kv_mode="row", rows_per_user=rows,
                ksplit=bool(split), tail_fuse=fuse, one_index=one, **FAST,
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
        plain, rows = build(1, 0), build(
            rpu, a.ksplit, bool(a.tailfuse), bool(a.oneindex)
        )  # plain K = 1 control first, as in the K-split rungs
        if a.row_order:
            rows.row_order = tuple(int(x) for x in a.row_order.split(","))
        kk = rows.ks.k if rows.ks else 1
        summary(
            rung="ROWS34",
            event="init",
            rpu=rpu,
            users=U,
            live=live,
            hist=a.hist,
            k=kk,
            row_order=a.row_order or "default",
            one_index=int(rows.one_index),
            s=round(time.time() - t0, 1),
        )
        inp_m, inp_p = StepInputs(shape, 0, cos, sin, live, rpu), StepInputs(shape, 0, cos, sin, live, 1)
        n_user = [a.hist + (u % 4) for u in range(live)]
        g = torch.Generator().manual_seed(100 + a.seed)

        def run(chain, inputs, lane_pos, x):
            chain.set_inputs(inputs.host_lanes(lane_pos))
            chain.set_hidden(x)
            out = ttnn.to_torch(chain.run())
            ttnn.synchronize_device(dev)
            return (
                out[0, 0].float(),
                chain.dbg["flat"][0, 0].float(),
                chain.dbg["sparse"][0, 0].to(torch.int64) & 0xFFFFFFFF,
            )

        tag = f"R9_rpu{rpu}_u{U}_l{live}_h{a.hist}_ks{a.ksplit}"
        for t in range(a.rounds):
            hid = [case["hidden"][rpu * t + r][:live] for r in range(rpu)]  # row r of every user
            x_m = torch.randn(TILE, H, generator=g).bfloat16()
            for r in range(rpu):
                x_m[r : rpu * live : rpu] = hid[r]
            out_m, flat_m, sp_m = run(rows, inp_m, [n_user[u] + r for u in range(live) for r in range(rpu)], x_m)
            res = dict(rung="ROWS34", round=t, rpu=rpu, pos=",".join(str(n) for n in n_user))
            res["dead_absmax"] = float(out_m[rpu * live :].abs().max()) if rpu * live < TILE else 0.0
            res["nan"] = int(torch.isnan(out_m).any())
            caus = True
            if (
                not a.ksplit
            ):  # the selection tap of the K = 1 chain: row r of user u never selects past n_u + r, no duplicates
                for u in range(live):
                    for r in range(rpu):
                        row = sp_m[rpu * u + r]
                        sel = (row[row != SENT] - u * a.cap).tolist()
                        caus &= max(sel, default=-1) <= n_user[u] + r and len(set(sel)) == len(sel)
            res["causal"] = int(caus)
            bits = dict(out=True, attn=True, sel=True)
            pccs, worst = [], 1.0
            for r in range(
                rpu
            ):  # the plain chain, run r: every user at n_u + r on the same hidden rows (sequential decode)
                x_p = torch.randn(TILE, H, generator=g).bfloat16()
                x_p[:live] = hid[r]
                o_p, f_p, s_p = run(plain, inp_p, [n_user[u] + r for u in range(live)], x_p)
                m = slice(r, rpu * live, rpu)
                if a.ksplit:
                    p_o, p_a = qd.pcc(out_m[m], o_p[:live]), qd.pcc(flat_m[m], f_p[:live])
                    worst = min(worst, p_o, p_a)
                    pccs.append(f"{p_o:.6f}/{p_a:.6f}")
                else:
                    bits["out"] &= torch.equal(out_m[m], o_p[:live])
                    bits["attn"] &= torch.equal(flat_m[m], f_p[:live])
                    bits["sel"] &= all(torch.equal(sp_m[rpu * u + r], s_p[u]) for u in range(live))
                    pccs.append(f"{qd.pcc(out_m[m], o_p[:live]):.6f}")
            kv_m, kv_p = ttnn.to_torch(rows.kv)[0], ttnn.to_torch(plain.kv)[0]
            if rows.ks:
                kv_m = ksp.strip_ones(kv_m.float()).bfloat16()
            bits["kv"] = bool(torch.equal(kv_m[:live], kv_p[:live]))
            bits["idx"] = bool(torch.equal(ttnn.to_torch(rows.idx)[:live], ttnn.to_torch(plain.idx)[:live]))
            bits["ring"] = bool(torch.equal(ttnn.to_torch(rows.ring)[:, :live], ttnn.to_torch(plain.ring)[:, :live]))
            if a.ksplit:
                bits.pop("out"), bits.pop("attn"), bits.pop("sel")
            good = (
                all(bits.values())
                and res["dead_absmax"] == 0.0
                and not res["nan"]
                and caus
                and (not a.ksplit or worst > 0.9995)
            )
            ok &= bool(good)
            res.update({f"bit_{k}": int(v) for k, v in bits.items()})
            if a.tailfuse:  # the merged program ran in every round (a silent fallback would make the check vacuous)
                good &= rows.tail_fused_runs == t + 1
                res["tail_fused_runs"] = rows.tail_fused_runs
            if (
                a.oneindex and not a.row_order
            ):  # ONE index program per round (a silent fallback to the per-row programs would make the check vacuous)
                good &= rows.one_index and rows.index_programs == t + 1
            res["index_programs"] = rows.index_programs
            ok &= bool(good)
            res.update(pcc_rows_vs_plain=",".join(pccs), ok=int(good))
            if a.save_dir:
                Path(a.save_dir).mkdir(parents=True, exist_ok=True)
                torch.save(dict(out=out_m, flat=flat_m), Path(a.save_dir) / f"{tag}_r{t}.pt")
            if a.compare_dir:
                ref = torch.load(Path(a.compare_dir) / f"{tag}_r{t}.pt")
                bad = int((ref["out"].view(torch.int32) != out_m.view(torch.int32)).sum()) + int(
                    (ref["flat"].view(torch.int32) != flat_m.view(torch.int32)).sum()
                )
                res["simcmp_mismatch"] = bad
                ok &= bad == 0
            summary(**res)
            for u in range(live):  # accept: advance 1 .. rpu (reject = fewer): the next round overwrites the stale rows
                n_user[u] += 1 + (t + u) % rpu
        plain.close()
        rows.close()
    finally:
        ttnn.close_mesh_device(dev)
    summary(rung="ROWS34", done=1, ok=int(ok))
    if a.out:
        open(a.out, "a").write(
            json.dumps(dict(rpu=rpu, users=U, live=live, hist=a.hist, ksplit=a.ksplit, ok=bool(ok))) + "\n"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
