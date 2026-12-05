# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA WP3 (ONE chip via chips.sh): MTP k=1 lanes = (user, row) on the stock QSA chain (``rows_per_user=2``, users = users per pair).
Each round feeds rows [x_n, d] (positions n, n+1) per user; ``--accept`` per round decides whether the user advances 2 (accept) or 1 (reject: the position
is simply not advanced, the row-1 KV / ring / index writes are overwritten next round). Checks per round:
  * oracle (tt/qsa.py, one token at a time, state rolled back on reject): out-proj PCC and gated attention PCC of BOTH rows, the selected-token sets, the KV
    rows n and n + 1, the compressed index block(s) completed by either row; the causal checks (row 0's selected set never contains n + 1);
  * ``--plain 1``: the plain one-row chain (16 pool users, rows_per_user=1) run twice per round on the same inputs (positions n, then n + 1: the
    sequential decode) must agree BIT-FOR-BIT with the two rows (out rows, gated attention, selected indices, KV rows, index cache, ring).
``--vary 1``: every user gets its own start position and accept pattern (per-lane positions; plain comparison only, the oracle steps all users together)."""
import argparse
import json
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import SENT, TILE, QsaChipStock, QsaShape, StepInputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--users", type=int, default=8)  # users per pair (rows_per_user 2 -> 2 x users lanes)
ap.add_argument("--live", type=int, default=0)  # live users (0 = all)
ap.add_argument("--hist", type=int, default=1024)  # multiple of 4
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--accept", default="1,0,1,0,1,0,1,0")  # advance 2 (1) / 1 (0) per round, cycled
ap.add_argument("--plain", type=int, default=1)
ap.add_argument("--oracle", type=int, default=1)
ap.add_argument("--vary", type=int, default=0)
ap.add_argument(
    "--trace", type=int, default=0
)  # 1: the MTP chain runs as a captured trace replayed per round (inputs refreshed in place; out only)
ap.add_argument(
    "--mutate", type=int, default=0
)  # 1: run the row-1 index pass BEFORE row 0 (wrong order): the checks must FAIL
ap.add_argument("--head", type=int, default=0)
ap.add_argument("--pair", type=int, default=0)  # DP pair: its lanes are the tile rows 16 * pair ..
ap.add_argument("--cap", type=int, default=8320)
ap.add_argument("--chunk", type=int, default=96)
ap.add_argument("--pad", type=int, default=2112)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
assert a.hist % 4 == 0
torch.set_num_threads(8)
U = a.users
live = a.live or U
accept = [int(x) for x in a.accept.split(",")]
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
chip = 2 * a.pair + a.head  # chip = (pair, kv head)
row0 = 16 * a.pair
ws = w.chip_shard(geom, chip)
case = qd.make_case(w, users=U, hist=a.hist, steps=2 * a.rounds + 2, seed=a.seed)
cos, sin = qd.rope_table_cfg(ws.dims, a.hist + 4 * a.rounds + 16)
H = ws.dims.hidden_size
g = torch.Generator().manual_seed(100 + a.seed)
dev = open_dev(300)
fo = open(a.out, "a")


def rec(d):
    print(json.dumps(d), flush=True)
    fo.write(json.dumps(d) + "\n")
    fo.flush()


def build(users, rpu):
    shape = QsaShape.from_dims(ws.dims, users=users, ctx=a.cap, pad_to=a.pad)
    ch = QsaChipStock(
        dev, ws, shape, row0, wdtype="bf8", sdpa_chunk=a.chunk, fused=True, mask_out=False, kv_mode="row",
        rows_per_user=rpu, **qsa_flag.chain_options(),
    )  # fmt: skip
    ch.tap = ("sparse", "flat")
    keys, values, raw = case["keys"][:, h0 : h0 + 1], case["values"][:, h0 : h0 + 1], case["raw"]
    reps = users // U
    if reps > 1:  # the plain reference has 16 pool users: users U.. are dead copies
        keys, values, raw = (t.repeat(reps, *[1] * (t.ndim - 1)) for t in (keys, values, raw))
    blocks = qd.pool_blocks(raw, cos, sin, ws.index_k_norm, ws.eps)
    ch.load_history(keys, values, blocks)
    return shape, ch


h0 = a.head
t0 = time.time()
shape_m, mtp = build(U, 2)
if a.mutate:
    mtp.row_order = (1, 0)
shape_p, plain = build(16, 1) if a.plain else (None, None)
ttnn.synchronize_device(dev)
rec(
    dict(
        event="init", users=U, live=live, hist=a.hist, head=h0, vary=a.vary, plain=a.plain, s=round(time.time() - t0, 1)
    )
)
inp_m = StepInputs(shape_m, row0, cos, sin, live, 2)
inp_p = StepInputs(shape_p, row0, cos, sin, live, 1) if a.plain else None
orc = (
    qd.Oracle(ws, qd.shard_case(case, w, slice(0, U), h0), U, a.hist, 2 * a.rounds + 2)
    if (a.oracle and not a.vary)
    else None
)
n_user = [a.hist + (u % 5 if a.vary else 0) for u in range(live)]  # per-user position of row 0
acc_rng = torch.Generator().manual_seed(7)


def run(chain, inputs, lane_pos, rows):
    chain.set_inputs(inputs.host_lanes(lane_pos))
    chain.set_hidden(rows)
    out = ttnn.to_torch(chain.run())
    ttnn.synchronize_device(dev)
    return out[0, 0].float(), chain.dbg["flat"][0, 0].float(), chain.dbg["sparse"][0, 0].to(torch.int64) & 0xFFFFFFFF


tr = {}


def run_traced(chain, inputs, lane_pos, rows):
    """Captured once (after an eager warm-up), replayed per round with the inputs refreshed in place: what the model does per step."""
    chain.set_inputs(inputs.host_lanes(lane_pos))
    chain.set_hidden(rows)
    if "tid" not in tr:
        chain.tap = ()
        ttnn.deallocate(chain.run())
        ttnn.synchronize_device(dev)
        tr["tid"] = ttnn.begin_trace_capture(dev, cq_id=0)
        tr["out"] = chain.run()
        ttnn.end_trace_capture(dev, tr["tid"], cq_id=0)
        ttnn.synchronize_device(dev)
    ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=True)
    return ttnn.to_torch(tr["out"])[0, 0].float(), None, None


def idx_sets(sp, lane, user):
    row = sp[lane]
    return (row[row != SENT] - user * a.cap).tolist()


for t in range(a.rounds):
    hf = [case["hidden"][2 * t], case["hidden"][2 * t + 1]]  # [U, H] per row (the oracle steps every pool user)
    h = [x[:live] for x in hf]
    x_m = torch.randn(TILE, H, generator=g).bfloat16()
    for r in range(2):
        x_m[row0 + r : row0 + 2 * live : 2] = h[r]
    lane_pos = [n_user[u] + r for u in range(live) for r in range(2)]
    t1 = time.time()
    try:
        out_m, flat_m, sp_m = (run_traced if a.trace else run)(mtp, inp_m, lane_pos, x_m)
    except Exception as e:  # noqa
        rec(dict(event="error", round=t, error=str(e).splitlines()[0][:400]))
        raise
    res = dict(event="round", round=t, n=n_user[0], pos=lane_pos[:4], eager_s=round(time.time() - t1, 2))
    dead_rows = [r for r in range(TILE) if not row0 <= r < row0 + 2 * live]
    res["dead_absmax"] = float(out_m[dead_rows].abs().max()) if dead_rows else 0.0
    res["nan"] = bool(torch.isnan(out_m).any())
    # ---- causality: row 0's selected set never contains n + 1 (nor anything beyond n); row 1's contains only <= n + 1
    caus = True
    for u in range(0 if a.trace else live):
        t0s, t1s = idx_sets(sp_m, row0 + 2 * u, u), idx_sets(sp_m, row0 + 2 * u + 1, u)
        caus &= max(t0s, default=-1) <= n_user[u] and max(t1s, default=-1) <= n_user[u] + 1
        caus &= (n_user[u] + 1 not in t0s) and len(set(t0s)) == len(t0s) and len(set(t1s)) == len(t1s)
    res["causal_ok"] = bool(caus)
    kvh = ttnn.to_torch(mtp.kv)[0]  # [U, C, 512]
    if orc is not None:
        o0 = orc.step(hf[0])
        snap = (orc.state, orc.length)
        o1 = orc.step(hf[1])
        n = n_user[0]
        for r, o in enumerate((o0, o1)):
            o_out, o_pre, o_sel, o_k, o_v = o
            rows = slice(row0 + r, row0 + 2 * live, 2)
            res[f"pcc_out_r{r}"] = round(qd.pcc(out_m[rows], o_out[:live].float()), 6)
            if not a.trace:
                res[f"pcc_attn_r{r}"] = round(qd.pcc(flat_m[rows], o_pre[:live].float()), 6)
            jac = []
            for u in range(0 if a.trace else live):
                m = torch.zeros(o_sel.shape[1], dtype=torch.bool)
                m[torch.tensor(idx_sets(sp_m, row0 + 2 * u + r, u), dtype=torch.long)] = True
                inter, uni = (m & o_sel[u]).sum().item(), (m | o_sel[u]).sum().item()
                jac.append(inter / uni)
            if jac:
                res[f"sel_jaccard_min_r{r}"] = round(min(jac), 5)
            res[f"pcc_kv_row_r{r}"] = round(
                qd.pcc(kvh[:live, n + r].float(), torch.cat([o_v[:live, 0], o_k[:live, 0]], -1).float()), 6
            )
        # compressed blocks completed by row 0 (n % 4 == 3) / row 1 ((n + 1) % 4 == 3): compare with the oracle's pooled block
        icm = ttnn.to_torch(mtp.idx)[:, 0].float()  # [U, R, 128]
        for r, st in ((0, snap[0]), (1, orc.state)):
            p = n + r
            if p % 4 == 3:
                blk = p // 4
                ob = qd.pool_blocks(st.raw_index_keys[:, : (blk + 1) * 4], cos, sin, ws.index_k_norm, ws.eps)[:, blk]
                res[f"pcc_idx_block_r{r}"] = round(qd.pcc(icm[:live, blk], ob[:live].float()), 6)
        if not accept[t % len(accept)]:  # reject: roll the oracle back to the state after row 0 only
            orc.state, orc.length = snap
    # ---- plain one-row chain twice (the sequential decode on the same inputs) must be bit-equal to the two rows
    if plain is not None:
        bits = {}
        x_p = [torch.randn(TILE, H, generator=g).bfloat16() for _ in range(2)]
        outs = []
        for r in range(2):
            x_p[r][row0 : row0 + live] = h[r]
            outs.append(run(plain, inp_p, [n_user[u] + r for u in range(live)], x_p[r]))
        pl = slice(row0, row0 + live)
        eq_out = all(torch.equal(out_m[row0 + r : row0 + 2 * live : 2], outs[r][0][pl]) for r in range(2))
        eq_attn = (
            all(torch.equal(flat_m[row0 + r : row0 + 2 * live : 2], outs[r][1][pl]) for r in range(2))
            if not a.trace
            else None
        )
        eq_sel = (
            all(
                idx_sets(sp_m, row0 + 2 * u + r, u) == idx_sets(outs[r][2], row0 + u, u)
                for u in range(live)
                for r in range(2)
            )
            if not a.trace
            else None
        )
        kvp = ttnn.to_torch(plain.kv)[0]
        eq_kv = bool(
            torch.equal(kvh[:live], kvp[:live])
        )  # live users only: dead pool lanes see different garbage hidden rows
        eq_idx = bool(torch.equal(ttnn.to_torch(mtp.idx)[:live], ttnn.to_torch(plain.idx)[:live]))
        eq_ring = bool(torch.equal(ttnn.to_torch(mtp.ring)[:, :live], ttnn.to_torch(plain.ring)[:, :live]))
        res.update(
            bit_out=eq_out, bit_attn=eq_attn, bit_sel=eq_sel, bit_kv=eq_kv, bit_idx=eq_idx, bit_ring=eq_ring,
            maxdiff_out=float(max((out_m[row0 + r : row0 + 2 * live : 2] - outs[r][0][pl]).abs().max() for r in range(2))),
        )  # fmt: skip
    rec(res)
    # advance: accept -> +2, reject -> +1 (per user when --vary)
    for u in range(live):
        acc = int(torch.rand(1, generator=acc_rng) < 0.5) if a.vary else accept[t % len(accept)]
        n_user[u] += 1 + acc

if a.trace:
    ttnn.release_trace(dev, tr["tid"])
mtp.close()
if plain is not None:
    plain.close()
ttnn.synchronize_device(dev)
ttnn.close_mesh_device(dev)
