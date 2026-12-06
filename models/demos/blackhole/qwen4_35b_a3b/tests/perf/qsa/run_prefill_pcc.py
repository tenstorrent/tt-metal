# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA C2 gate (ONE chip via chips.sh): QSA PREFILL (ttnn/qsa_prefill.py) vs the TOKEN-BY-TOKEN DECODE CHAIN (ttnn/qsa_stock.py, the same chain that serves decode).
Chain A (decode chain): all 16 pool users live (one hidden stream each), positions 0..T-1 one token per step, then ``--follow`` more steps.
Chain P (fresh pool): every user slot prefilled with its stream (``--chunks`` 1 or 2+ chunks, the state of chunk i is chunk i+1's initial state, chunk boundaries are
free), then the SAME ``--follow`` decode steps run on chain P (reading the prefill-written pool) and are compared with chain A's.
Compared: layer output of every prefilled token (PCC per user / min per-token row), K / V rows, complete compressed index blocks, the ring (state PCC + bit-equal fraction),
after prefill and again after the follow-up steps; follow-up step outputs."""
import argparse
import json
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--chunks", default="64")
ap.add_argument("--follow", type=int, default=16)
ap.add_argument("--users", type=int, default=16)
ap.add_argument("--pair", type=int, default=0)
ap.add_argument("--head", type=int, default=0)
ap.add_argument("--cap", type=int, default=0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument(
    "--fast", type=int, default=1
)  # the FAST decode chain (fused, idx_tail, kv row, chunk 96, pad 2112) vs the plain stock P0 chain
ap.add_argument(
    "--ksplit", type=int, default=0
)  # 1 = chain P is the K-split chain (F-QSA a: 544-wide pool [V|1|K], K from pick_k(users)); chain A stays the plain K = 1 chain (R6: prefill / K-split coexistence)
ap.add_argument(
    "--probe", type=int, default=0
)  # 1 = chain A (K = 1) margin probe after every decode step: the K-split merge precondition (row max logit in [X - 75, X - 10]) on THIS data
ap.add_argument(
    "--maskout", type=int, default=1
)  # QsaChipStock(mask_out=): 0 = the R5 setting (no row-mask multiply after the out-proj)
ap.add_argument(
    "--tapflat", type=int, default=0
)  # 1 = compare the pre-out-proj gated attention ("flat") of chain A / chain P in the follow-up steps (localizes attention vs out-proj)
ap.add_argument(
    "--dbgks", type=int, default=0
)  # 1 = skip chain A; after the prefill run ONE K-split decode step with the sdpa taps and compare every virtual row with the float64 sparse_sdpa reference on the device pool / query / selection
ap.add_argument(
    "--asteps", type=int, default=0
)  # --dbgks: how many chain A (K = 1) steps run before chain P is built (0 = none); bisects the device-state dependence of the prefill -> K-split follow failure
ap.add_argument("--sdpa_fid", default="HiFi2")
ap.add_argument("--sdpa_exact", type=int, default=0)  # 1 = non-approx exp
ap.add_argument(
    "--sparse", type=int, default=1
)  # 1 = QsaPrefill(sparse=True): contexts beyond 2051 run the top-512-block selection
ap.add_argument(
    "--sel", type=int, default=0
)  # 1 = compare user 0's selected-token mask (sparse path) with the CPU oracle qsa_selected_token_mask
ap.add_argument("--mm_fp32", type=int, default=1)
ap.add_argument("--mm_cfg", default="auto")
ap.add_argument("--expand", default="matmul")
ap.add_argument("--glue", default="nlp")
ap.add_argument(
    "--idx_pc", default=""
)  # indexer_score_dsa program config "q_chunk,k_chunk,head_group" (default: the op's)
ap.add_argument(
    "--mask", default="", choices=["", "own", "none"]
)  # QsaPrefill.write_mask: own = this chip owns the pool (masked write path, must equal the default path bit for bit), none = non-owner (pool must stay all zero)
a = ap.parse_args()
torch.set_num_threads(8)
chunks = [int(c) for c in a.chunks.split(",")]
total, follow = sum(chunks), a.follow
cap = a.cap or max(
    2304, -(-(total + follow + 40) // 128) * 128
)  # the decode chain's top-512 needs >= 512 compressed rows (ctx >= 1920)
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))

w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
U, p, h = a.users, a.pair, a.head
chip = p * geom.kv_tp + h
row0 = 16 * p
ws = w.chip_shard(geom, chip)
H = ws.dims.hidden_size
cos, sin = qd.rope_table_cfg(ws.dims, cap + 8)
g = torch.Generator().manual_seed(a.seed)
X = torch.empty(U, total + follow, H)
X[:, 0] = torch.randn(U, H, generator=g)
for t in range(1, total + follow):  # AR(1) streams, unit variance
    X[:, t] = 0.9 * X[:, t - 1] + (1 - 0.81) ** 0.5 * torch.randn(U, H, generator=g)
X = X.bfloat16()
dead_rows = torch.randn(TILE, H, generator=g).bfloat16()

if a.fast:
    ck = dict(
        fused=True,
        sdpa_chunk=96,
        kv_mode="row",
        idx_tail=True,
        sel_pipe=True,
        post_tiles=2,
        seg_mask=True,
        mt_live=True,
        mask_out=bool(a.maskout),
    )
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=cap, pad_to=2112)
else:
    ck = dict()
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=cap)
dev = open_dev()
rec(dict(event="init", chunks=chunks, follow=follow, users=U, cap=cap, chip=chip, fast=a.fast, total=total))


FL = {}


def decode_step(chain, inputs, t, hid):
    x32 = dead_rows.clone()
    x32[row0 : row0 + U] = hid
    chain.set_inputs(inputs.host(t))
    chain.set_hidden(x32)
    o = chain.run()
    if "flat" in chain.tap:
        FL[id(chain)] = chain.dbg.pop("flat")[0, 0, row0 : row0 + U].float()
    r = ttnn.to_torch(o)[0, 0, row0 : row0 + U].float()
    ttnn.deallocate(o)
    return r


def ones_ok_but_dummy(whole):
    """K-split pool [users, ctx, 544]: ones columns == 1 on every row except the F-1 dummy row (user 0, ctx - 1: all zero, ones too)."""
    if whole.shape[-1] != ksp.KV_WIDTH:
        return None
    o = whole[..., ksp.HD : ksp.K_COL].clone()
    dummy_zero = bool((o[0, -1] == 0).all())
    o[0, -1] = 1.0
    return bool((o == 1).all()) and dummy_zero


def snapshot(chain, n_tok):
    nb = n_tok // 4
    whole = ttnn.to_torch(chain.kv)[0].float()
    idx_all = ttnn.to_torch(chain.idx)[:, 0].float()
    ring_all = ttnn.to_torch(chain.ring)[0].float()
    full = whole[:, :n_tok]
    rec(
        dict(
            event="junk",
            n_tok=n_tok,
            kv_tail_absmax=float(ksp.strip_ones(whole[:, n_tok:]).abs().max()),
            kv_last_row_absmax=float(ksp.strip_ones(whole[:, -1:]).abs().max()),
            ones_all_but_dummy=ones_ok_but_dummy(whole),
            idx_tail_absmax=float(idx_all[:, nb:].abs().max()),
            ring_rows_beyond4_absmax=float(ring_all[:, 4:].abs().max()),
        )
    )
    return dict(
        ones_ok=bool((full[..., ksp.HD : ksp.K_COL] == 1).all()) if full.shape[-1] == ksp.KV_WIDTH else None,
        kv=ksp.strip_ones(full),
        idx=ttnn.to_torch(chain.idx)[:, 0, :nb].float(),
        ring=ttnn.to_torch(chain.ring)[0, :, :4].float(),
    )


def cmp_state(tag, A, B, hd=ws.dims.head_dim):
    res = dict(event="state", tag=tag)
    for name, sl in (("v", slice(0, hd)), ("k", slice(hd, 2 * hd))):
        a_, b_ = A["kv"][..., sl], B["kv"][..., sl]
        res[f"pcc_{name}_min_user"] = round(min(qd.pcc(a_[u], b_[u]) for u in range(U)), 6)
        res[f"bit_equal_{name}"] = round(float((a_ == b_).float().mean()), 6)
        res[f"absmax_{name}"] = float((a_ - b_).abs().max())
    res["pcc_idx_min_user"] = round(min(qd.pcc(A["idx"][u], B["idx"][u]) for u in range(U)), 6)
    res["bit_equal_idx"] = round(float((A["idx"] == B["idx"]).float().mean()), 6)
    res["absmax_idx"] = float((A["idx"] - B["idx"]).abs().max())
    res["pcc_ring_min_user"] = round(min(qd.pcc(A["ring"][u], B["ring"][u]) for u in range(U)), 6)
    res["bit_equal_ring"] = round(float((A["ring"] == B["ring"]).float().mean()), 6)
    rec(res)


# ------------------------------------------------------------------ chain A: the token-by-token decode chain
t0 = time.time()
chainA = QsaChipStock(dev, ws, shape, row0, **ck)
inA = StepInputs(shape, row0, cos, sin)
outA = torch.zeros(total + follow, U, H)
snapA = None
selA = {}
if a.sel or a.probe:
    chainA.tap = ("sparse",)
if a.tapflat:
    chainA.tap = chainA.tap + ("flat",)
flatA = {}
margins = []
for t in range(a.asteps if a.dbgks else total + follow):
    outA[t] = decode_step(chainA, inA, t, X[:, t])
    if a.tapflat:
        flatA[t] = FL.pop(id(chainA))
    if a.probe:
        sp_ = chainA.dbg.get("sparse")
        margins.append(chainA.probe_margin()[0])
    if a.sel and t < total and t >= 2051:
        sp = chainA.dbg.pop("sparse")[0, 0].to(torch.int64) & 0xFFFFFFFF
        row = sp[row0]
        toks = row[row != 0xFFFFFFFF]
        m_ = torch.zeros(t + 1, dtype=torch.bool)
        m_[toks[toks <= t]] = True
        selA[t] = m_
    if t == total - 1:
        snapA = snapshot(chainA, total)
if margins:
    mt_ = torch.stack(margins)  # [steps, heads, lanes]
    rep_ = ksp.margin_report(mt_)
    rec(
        dict(
            event="margin",
            steps=len(margins),
            per_step_max=[round(float(m.max()), 2) for m in margins[:: max(1, len(margins) // 12)]],
            **rep_,
        )
    )
snapA_end = snapshot(chainA, total + follow)
rec(dict(event="chainA", steps=total + follow, s=round(time.time() - t0, 1), nan=bool(torch.isnan(outA).any())))
chainA.close()

# ------------------------------------------------------------------ chain P: prefill every slot, then the same follow-up decode steps
chainP = QsaChipStock(dev, ws, shape, row0, ksplit=bool(a.ksplit), **ck)
rec(dict(event="chainP", ksplit=bool(a.ksplit), k=chainP.ks.k if chainP.ks else 1, kv_cols=chainP.kv_cols))
pre = QsaPrefill(
    dev,
    chainP,
    ws,
    cos,
    sin,
    sdpa_fid=a.sdpa_fid,
    sdpa_approx=not a.sdpa_exact,
    sparse=bool(a.sparse),
    idx_pc=tuple(int(x) for x in a.idx_pc.split(",")) if a.idx_pc else None,
    mm_fp32=bool(a.mm_fp32),
    mm_cfg=a.mm_cfg,
    expand=a.expand,
    glue=a.glue,
)
if a.mask:
    f_ = 1.0 if a.mask == "own" else 0.0
    row_ = lambda v, w: ttnn.from_torch(  # noqa: E731
        torch.full((1, 1, 1, w), v).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pre.write_mask = {w: (row_(f_, w), row_(1.0 - f_, w)) for w in (pre.kv_cols, pre.s.idx_dim)}
outP = torch.zeros(total, U, H)
t0 = time.time()
pre.tap = ("smask",) if a.sel else ()
sel_rows = {}
for u in range(U):
    p0 = 0
    for t in chunks:
        xd = pre.upload(X[u, p0 : p0 + t], p0)
        od = pre.forward(xd, u, p0, t)
        outP[p0 : p0 + t, u] = ttnn.to_torch(od)[0, 0, :t].float()
        if a.sel and u == 0 and "smask" in pre.dbg:
            sel_rows[p0] = (t, (pre.dbg.pop("smask")[0, 0, :t] == 0))  # [t, Lk] bool: selected AND visible
        ttnn.deallocate(od)
        ttnn.deallocate(xd)
        p0 += t
ttnn.synchronize_device(dev)
rec(dict(event="prefill", users=U, chunks=chunks, s=round(time.time() - t0, 2), nan=bool(torch.isnan(outP).any())))
refo = outA[:total]
per_user = [qd.pcc(outP[:, u], refo[:, u]) for u in range(U)]
rowpcc = torch.stack([torch.tensor([qd.pcc(outP[t, u], refo[t, u]) for t in range(total)]) for u in range(min(U, 4))])
rec(
    dict(
        event="prefill_out",
        pcc_min_user=round(min(per_user), 6),
        pcc_all=round(qd.pcc(outP, refo), 6),
        min_token_row_pcc=round(float(rowpcc.min()), 6),
        users_checked_rows=min(U, 4),
        worst_rows=[
            (int(i // total), int(i % total), round(float(rowpcc.flatten()[i]), 5))
            for i in rowpcc.flatten().argsort()[:5]
        ],
    )
)
for ci, (lo, hi) in enumerate(
    zip(torch.cumsum(torch.tensor([0] + chunks[:-1]), 0).tolist(), torch.cumsum(torch.tensor(chunks), 0).tolist())
):
    rec(
        dict(
            event="prefill_out_chunk",
            chunk=ci,
            p0=lo,
            t=hi - lo,
            pcc_min_user=round(min(qd.pcc(outP[lo:hi, u], refo[lo:hi, u]) for u in range(U)), 6),
        )
    )
if a.sel and sel_rows:
    import torch.nn.functional as F

    from models.demos.blackhole.qwen4_35b_a3b.reference import qsa_selected_token_mask

    xs = X[0, :total].float()
    proj = F.linear(xs, ws.index_qk.float())
    iqe = proj[:, : 4 * 128].bfloat16().reshape(1, total, 4, 128)
    raw = proj[:, 4 * 128 :].bfloat16().reshape(1, total, 128)
    causal = (torch.arange(total).reshape(1, -1) <= torch.arange(total).reshape(-1, 1)).reshape(1, 1, total, total)
    orc_sel = qsa_selected_token_mask(
        iqe,
        raw,
        cos[:total].unsqueeze(0),
        sin[:total].unsqueeze(0),
        causal,
        q_norm_weight=ws.index_q_norm,
        k_norm_weight=ws.index_k_norm,
        token_budget=2048,
        compress_ratio=4,
        eps=ws.eps,
    )[
        0, 0
    ]  # [total, total] bool
    jac, nsel_dev, nsel_orc, jac_a = [], [], [], []
    for p0_, (t_, dev_sel) in sel_rows.items():
        for i in range(t_):
            pos = p0_ + i
            d_ = dev_sel[i, : pos + 1]
            o_ = orc_sel[pos, : pos + 1]
            jac.append(float((d_ & o_).sum()) / max(1, float((d_ | o_).sum())))
            if pos in selA:
                jac_a.append(float((d_ & selA[pos]).sum()) / max(1, float((d_ | selA[pos]).sum())))
            nsel_dev.append(int(d_.sum()))
            nsel_orc.append(int(o_.sum()))
    jt = torch.tensor(jac)
    first_sparse = max(0, 2052 - 0)
    rec(
        dict(
            event="selection",
            rows=len(jac),
            jaccard_min=round(float(jt.min()), 5),
            jaccard_mean=round(float(jt.mean()), 6),
            rows_below_1=int((jt < 1.0).sum()),
            n_selected_dev_max=max(nsel_dev),
            n_selected_orc_max=max(nsel_orc),
            sparse_rows_jaccard_min=round(float(jt[first_sparse:].min()), 5) if len(jt) > first_sparse else None,
            vs_decode_chain_rows=len(jac_a),
            vs_decode_chain_jaccard_min=round(min(jac_a), 5) if jac_a else None,
            vs_decode_chain_jaccard_mean=round(sum(jac_a) / len(jac_a), 6) if jac_a else None,
            vs_decode_chain_rows_below_1=sum(1 for j in jac_a if j < 1.0),
        )
    )
if (
    a.mask == "none"
):  # a non-owner chip: nothing of the pool may have been written (no NaN either: the RS zero-multiply needs finite partials)
    snP = snapshot(chainP, total)
    rec(
        dict(
            event="pool_untouched",
            kv_absmax=float(snP["kv"].abs().max()),
            idx_absmax=float(snP["idx"].abs().max()),
            ring_absmax=float(snP["ring"].abs().max()),
            out_finite=bool(torch.isfinite(outP).all()),
        )
    )
    pre.close()
    chainP.close()
    ttnn.close_mesh_device(dev)
    raise SystemExit(0)
snapP = snapshot(chainP, total)
rec(dict(event="ones", after="prefill", ok=snapP["ones_ok"]))
if a.dbgks:
    ks_ = chainP.ks
    chainP.tap = ("sparse", "att", "flat")
    inP = StepInputs(shape, row0, cos, sin)
    decode_step(chainP, inP, total, X[:, total])
    flat_dev = FL.pop(id(chainP))  # [U lane rows, 8 heads x 256]
    sp = chainP.dbg["sparse"].reshape(-1, chainP.dbg["sparse"].shape[-1])
    att = chainP.dbg["att"].float()
    kvf = ttnn.to_torch(chainP.kv).reshape(-1, ksp.KV_WIDTH).float()
    sq = ttnn.to_torch(chainP.sq_buf)[0].float()
    rec(
        dict(
            event="dbgks_shapes",
            sparse=list(chainP.dbg["sparse"].shape),
            att=list(att.shape),
            sq=list(sq.shape),
            kv=list(kvf.shape),
            rows=ks_.rows,
            k=ks_.k,
            lanes=ks_.lanes,
        )
    )
    R = ks_.rows
    sel = sp[:R].to(torch.int64) & 0xFFFFFFFF
    ref = ksp.sdpa_ref(sq[:8, :R], kvf, sel, ksp.V_DIM, ws.dims.head_dim**-0.5, sink_logit=chainP.sink_x)
    dv = att[0, :8, :R].double()
    for lane in range(ks_.lanes):
        per_split = []
        for sidx in range(ks_.k):
            v = ks_.row(lane, sidx)
            nvalid = int((sel[v] != ksp.SENT).sum())
            err_n = float((dv[:, v, : ksp.HD] - ref[:, v, : ksp.HD]).abs().max())
            err_d = float((dv[:, v, ksp.HD : ksp.HD + 1] - ref[:, v, ksp.HD : ksp.HD + 1]).abs().max())
            per_split.append(
                (
                    sidx,
                    nvalid,
                    round(err_n, 5),
                    round(err_d, 6),
                    round(float(ref[:, v, ksp.HD].abs().max()), 6),
                    round(float(dv[:, v, ksp.HD].abs().max()), 6),
                )
            )
        mr = ksp.merge_ref(ref[:, lane * ks_.k : (lane + 1) * ks_.k].reshape(8, ks_.k, ksp.V_DIM), ksp.KSplit(ks_.k, 1))
        md = ksp.merge_ref(dv[:, lane * ks_.k : (lane + 1) * ks_.k].reshape(8, ks_.k, ksp.V_DIM), ksp.KSplit(ks_.k, 1))
        fl = flat_dev[lane].reshape(8, ksp.HD)
        rec(
            dict(
                event="dbgks_flat",
                asteps=a.asteps,
                lane=lane,
                flat_absmax_per_head=[round(float(x), 4) for x in fl.abs().amax(1)],
                merged_absmax_per_head=[round(float(x), 4) for x in md.abs().amax(-1)[:, 0]] if md.dim() == 3 else None,
                ratio_per_head=[
                    round(float(a_ / max(b_, 1e-9)), 3)
                    for a_, b_ in zip(fl.abs().amax(1), md.abs().reshape(8, -1).amax(1))
                ],
            )
        )
        rec(
            dict(
                event="dbgks_lane",
                lane=lane,
                splits=per_split,
                merged_pcc=round(qd.pcc(md.float(), mr.float()), 6),
                merged_absmax_dev=float(md.abs().max()),
                merged_absmax_ref=float(mr.abs().max()),
            )
        )
    pre.close()
    chainP.close()
    ttnn.close_mesh_device(dev)
    raise SystemExit(0)
cmp_state("after_prefill", snapA, snapP)
inP = StepInputs(shape, row0, cos, sin)
if a.tapflat:
    chainP.tap = ("flat",)
for k in range(follow):
    t = total + k
    o = decode_step(chainP, inP, t, X[:, t])
    if a.tapflat:
        fp_, fa_ = FL.pop(id(chainP)), flatA[t]
        rec(
            dict(
                event="follow_flat",
                step=k,
                pos=t,
                pcc_min_user=round(min(qd.pcc(fp_[u], fa_[u]) for u in range(U)), 6),
                pcc_per_user=[round(qd.pcc(fp_[u], fa_[u]), 4) for u in range(U)],
                absmax_p=float(fp_.abs().max()),
                absmax_a=float(fa_.abs().max()),
                finite=bool(torch.isfinite(fp_).all()),
            )
        )
    rec(
        dict(
            event="follow",
            step=k,
            pos=t,
            pcc_min_user=round(min(qd.pcc(o[u], outA[t, u]) for u in range(U)), 6),
            pcc_all=round(qd.pcc(o, outA[t]), 6),
            nan=bool(torch.isnan(o).any()),
        )
    )
cmp_state("after_follow", snapA_end, snapshot(chainP, total + follow))
pre.close()
chainP.close()
ttnn.close_mesh_device(dev)
