# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-MOEBLOCK bench: router + shared expert + combine + routed experts (stock) on ONE chip.  Run ONLY as
  chips.sh run b2-moeblock -- env PYTHONPATH=<worktree> python bench_block.py --mode pcc|real|perf|variants --out <jsonl> [...]
One JSON line per record into --out (and stdout).  ``real`` = real layer weights, the 4 chips' partials run one after the
other on this chip and summed on the host (EP4 + TP4 shared) against the full-layer oracle."""

import argparse
import gc
import json
import os
import subprocess
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc, trace_time
from models.demos.blackhole.qwen4_35b_a3b.tt.moe import MoeRouting
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["pcc", "real", "perf", "variants", "count", "router_stat"])
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--chip", type=int, default=1)  # which chip of the EP4/TP4 layout this chip plays
ap.add_argument("--layer", type=int, default=3)
ap.add_argument("--actives", default="41,45")
ap.add_argument("--merge", default="none")
ap.add_argument("--router-dtype", default="bf16")
ap.add_argument("--shared-dtype", default="bf8")
ap.add_argument("--x-sharded", action="store_true")
ap.add_argument("--gate-mode", default="scale_out")
ap.add_argument("--act-cores", type=int, default=16)
ap.add_argument("--experts-fidelity", default="HiFi4")  # LoFi = experts P1 recipe (gain -0.9 %), HiFi4 = unbiased
ap.add_argument("--shared-fidelity", default="HiFi4")
ap.add_argument("--calls", type=int, default=2)
ap.add_argument("--router-source", default="random", choices=["random", "real"])
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--inputs", type=int, default=5)  # real: number of x draws
ap.add_argument("--router-scale", type=float, default=1.0)  # pcc: router weight scale (logit spread)
a = ap.parse_args()

fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)
).stdout.strip()
OPTS = mb.BlockOpts(
    router_dtype=a.router_dtype,
    shared_dtype=a.shared_dtype,
    shared_fidelity=a.shared_fidelity,
    act_cores=a.act_cores,
    merge=a.merge,
    x_sharded=a.x_sharded,
    gate_mode=a.gate_mode,
)
META = dict(
    commit=commit,
    chips=os.environ.get("TT_VISIBLE_DEVICES"),
    chip_role=a.chip,
    tag=a.tag,
    opts=OPTS.__dict__,
    experts=f"stock lean/pinned/sharded_out/ohsd8/fp32acc/{a.experts_fidelity}",
)


def rec(**k):
    s = json.dumps({**META, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def make_x(kind, w, geo, gen):
    """x [32, H] bf16.  Routing stress is built through the input: x = noise + sum_e c_e * r_e / |r_e|^2 raises the
    logit of expert e by c_e for every token (rows of the random router are almost orthogonal)."""
    base = torch.randn(geo.tokens, geo.hidden, generator=gen)
    if kind == "random":
        return base.bfloat16()
    rows = w.router.float()
    unit = rows / (rows.norm(dim=1, keepdim=True) ** 2)
    local = list(range(geo.local_lo, geo.local_lo + geo.local_experts))
    if kind == "hot3":
        return (base + 4.0 * unit[[local[3], local[17], local[40]]].sum(0)).bfloat16()
    if kind == "skew":  # persistent popularity skew over all experts
        c = (torch.randn(geo.global_experts, generator=gen) * 2.0).clamp(min=0)
        return (base + (c[:, None] * unit).sum(0)).bfloat16()
    if kind == "all32_on_8":  # every token picks the same 8 local experts
        return (base + 12.0 * unit[local[:8]].sum(0)).bfloat16()
    raise ValueError(kind)


def host_active(x, w, geo, bf16_logits=True):
    lg, sc, idx = mb.oracle_routing(x, w.router, geo.top_k, bf16_logits)
    return es.active_local(idx, geo)


def x_with_active(w, geo, target, seed0=100):
    """A random x whose oracle routing has exactly ``target`` active local experts (for the timing cases)."""
    for s in range(seed0, seed0 + 4000):
        x = make_x("random", w, geo, torch.Generator().manual_seed(s))
        if host_active(x, w, geo) == target:
            return x, s
    raise RuntimeError(f"no x with {target} active local experts")


def upload_x(mesh, x):
    return ttnn.from_torch(
        x.reshape(1, 1, *x.shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def set_x(xt, x):
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), xt
    )


def build(mesh, geo, w, weights=None, opts=OPTS, seed=0):
    se = es.StockExperts(
        mesh,
        geo,
        weights=weights,
        seed=seed,
        tail="lean",
        route="pinned",
        sharded_out=True,
        ohsd=8,
        fp32_dest_acc_en=True,
        math_fidelity=getattr(ttnn.MathFidelity, a.experts_fidelity),
    )
    return se, mb.MoeBlock(mesh, se, w, a.chip, opts)


def read(t, geo):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, geo.hidden)[: geo.tokens]


def block_rows(blk, mesh, xt, x, w, geo, wq, q, case, calls):
    """Eager calls: partial vs the oracle on (a) the original weights + the oracle's own routing, (b) the device weights
    (bfp4 experts, bf8 shared) + the DEVICE routing; top-8 id match vs the oracle router (fp32 and bf16 logits)."""
    rows = []
    for c in range(calls):
        set_x(xt, x)
        out = blk.block(xt, keep_routing=True)
        ttnn.synchronize_device(mesh)
        got = read(out, geo)
        ttnn.deallocate(out)
        idx_d, sc_d = blk.last_routing
        ref_o, routing_o = mb.oracle_partial(x, w, geo, a.chip, blk.se.w0, blk.se.w1, blk.se.w2)
        ref_q, _ = mb.oracle_partial(x, wq, geo, a.chip, *q, routing=MoeRouting(None, sc_d, idx_d))
        lg32, sc32, i32 = mb.oracle_routing(x, w.router, geo.top_k, False)
        lg16, sc16, i16 = mb.oracle_routing(x, w.router, geo.top_k, True)
        m32, m16 = mb.match_top8(idx_d, lg32, i32), mb.match_top8(idx_d, lg16, i16)
        rows.append(
            dict(
                case=case,
                call=c,
                active_dev=es.active_local(idx_d, geo),
                active_oracle=es.active_local(i32, geo),
                pcc_oracle_orig=pcc(got, ref_o),
                pcc_dev_weights_dev_routing=pcc(got, ref_q),
                gain=float((got * ref_q).sum() / (ref_q * ref_q).sum().clamp_min(1e-30)),
                finite=bool(torch.isfinite(got).all()),
                top8_exact_fp32=m32[0],
                top8_tie_fp32=m32[1],
                top8_real_fp32=m32[2],
                top8_exact_bf16=m16[0],
                top8_tie_bf16=m16[1],
                top8_real_bf16=m16[2],
                score_maxabs_vs_bf16oracle_matching=float(
                    max(
                        [
                            (torch.sort(sc_d[t])[0] - torch.sort(sc16[t].float())[0]).abs().max().item()
                            for t in range(geo.tokens)
                            if set(idx_d[t].tolist()) == set(i16[t].tolist())
                        ]
                        or [-1]
                    )
                ),
            )
        )
    return rows


def op_hist(fn, mesh):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    res = fn()
    cap = ttnn.graph.end_graph_capture()
    names = [n["params"].get("name", "") for n in cap if n.get("node_type") == "function_start"]
    prim = [
        x
        for x in names
        if x.startswith("ttnn::prim::") or "DeviceOperation" in x or x.startswith("tt::tt_metal::operation")
    ]
    for t in res if isinstance(res, (tuple, list)) else (res,):
        if t is not None and hasattr(t, "deallocate"):
            ttnn.deallocate(t)
    import collections

    return len(prim), dict(collections.Counter(prim))


mesh = open_dev(96)
rec(ev="open", cluster=str(ttnn.cluster.get_cluster_type()))
try:
    geo = es.Geo.from_config(es.load_config(), ep=4, chip=a.chip)
    cfg = geo.cfg
    if a.mode == "pcc":
        w = mb.BlockWeights.random(cfg, seed=3, router_scale=a.router_scale)
        se, blk = build(mesh, geo, w)
        wq = w.device_view(
            ttnn.bfloat8_b if a.shared_dtype == "bf8" else ttnn.bfloat16,
            ttnn.bfloat16 if a.router_dtype == "bf16" else ttnn.bfloat8_b,
        )
        q = [es.quantize_like_device(t, ttnn.bfloat4_b) for t in (se.w0, se.w1, se.w2)]
        xt = upload_x(mesh, torch.zeros(32, 2048).bfloat16())
        gen = torch.Generator().manual_seed(21)
        cases = [(f"random{i}", "random") for i in range(4)] + [
            ("hot3", "hot3"),
            ("skew", "skew"),
            ("all32_on_8", "all32_on_8"),
        ]
        for name, kind in cases:
            x = make_x(kind, w, geo, gen)
            for r in block_rows(blk, mesh, xt, x, w, geo, wq, q, name, a.calls):
                rec(ev="pcc_eager", **r)
        # trace: one captured block, in-place x updates, routing/outputs persistent (they are the traced outputs)
        set_x(xt, make_x("random", w, geo, gen))
        for _ in range(2):
            blk.block(xt)  # compile + second warm call (sharded-L1 programs cache at the second address)
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        out = blk.block(xt, keep_routing=False)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        for name, kind in cases:
            x = make_x(kind, w, geo, gen)
            set_x(xt, x)
            for r in range(2):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                got = read(out, geo)
                ref_o, _ = mb.oracle_partial(x, w, geo, a.chip, se.w0, se.w1, se.w2)
                # routing is not readable from a traced run: compare with the bf16-logit oracle routing (ties may differ)
                lg16, sc16, i16 = mb.oracle_routing(x, w.router, geo.top_k, True)
                ref_q, _ = mb.oracle_partial(x, wq, geo, a.chip, *q, routing=MoeRouting(None, sc16, i16))
                rec(
                    ev="pcc_trace",
                    case=name,
                    replay=r,
                    pcc_dev_weights_oracle_bf16_routing=pcc(got, ref_q),
                    pcc_oracle_orig=pcc(got, ref_o),
                    finite=bool(torch.isfinite(got).all()),
                )
        ttnn.release_trace(mesh, tid)
    elif a.mode == "router_stat":
        # router only, many tokens: device top-8 ids vs the oracle (fp32 logits / bf16 logits), ties counted
        if a.router_source == "real":
            from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

            w = mb.BlockWeights.from_checkpoint(Qwen4Checkpoint(SNAPSHOT), a.layer)
        else:
            w = mb.BlockWeights.random(cfg, seed=3)
        se, blk = build(mesh, geo, w)
        xt = upload_x(mesh, torch.zeros(32, 2048).bfloat16())
        tot = dict(tokens=0, exact32=0, tie32=0, real32=0, exact16=0, tie16=0, real16=0)
        smax = 0.0
        for b in range(a.batches):
            x = make_x("random", w, geo, torch.Generator().manual_seed(7000 + b))
            set_x(xt, x)
            xs = blk.reshard_x(xt)
            probs, idx = blk.topk_softmax(blk.route_logits(xs))
            ttnn.synchronize_device(mesh)
            idx_d = (
                ttnn.to_torch(idx).reshape(-1, 32)[:32, :8].to(torch.int64)
                if False
                else ttnn.to_torch(idx).reshape(32, 8).to(torch.int64)
            )
            sc_d = ttnn.to_torch(probs).reshape(32, 8).float()
            lg32, sc32, i32 = mb.oracle_routing(x, w.router, 8, False)
            lg16, sc16, i16 = mb.oracle_routing(x, w.router, 8, True)
            m32, m16 = mb.match_top8(idx_d, lg32, i32), mb.match_top8(idx_d, lg16, i16)
            tot["tokens"] += 32
            for k, v in zip(("exact32", "tie32", "real32"), m32):
                tot[k] += v
            for k, v in zip(("exact16", "tie16", "real16"), m16):
                tot[k] += v
            for t in range(32):
                if set(idx_d[t].tolist()) == set(i16[t].tolist()):
                    smax = max(smax, float((sc_d[t].sort()[0] - sc16[t].float().sort()[0]).abs().max()))
            ttnn.deallocate(probs)
            ttnn.deallocate(idx)
        rec(
            ev="router_stat",
            source=a.router_source,
            layer=a.layer if a.router_source == "real" else None,
            router_dtype=a.router_dtype,
            logit_std=float(
                torch.cat(
                    [
                        mb.oracle_routing(
                            make_x("random", w, geo, torch.Generator().manual_seed(1)), w.router, 8, False
                        )[0]
                    ]
                ).std()
            ),
            score_maxabs_vs_bf16_oracle_on_matching_tokens=smax,
            **tot,
            exact_pct_fp32=100 * tot["exact32"] / tot["tokens"],
            exact_pct_bf16=100 * tot["exact16"] / tot["tokens"],
            exact_or_tie_pct_bf16=100 * (tot["exact16"] + tot["tie16"]) / tot["tokens"],
        )
    elif a.mode == "real":
        from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM, Qwen4Checkpoint
        from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeWeights
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

        ck = Qwen4Checkpoint(SNAPSHOT)
        w = mb.BlockWeights.from_checkpoint(ck, a.layer)
        prefix = f"{LM}.layers.{a.layer}.mlp"
        e_i = cfg.expert_intermediate_size

        class FloatSource:  # the oracle computes in fp32
            def tensor(self, name):
                return ck.tensor(name).float()

            def tensor_slice(self, name, sel):
                return ck.tensor_slice(name, sel).float()

        xs_in = [make_x("random", w, geo, torch.Generator().manual_seed(1000 + i)) for i in range(a.inputs)]
        # a real-weights input with extra router spread: skew built from the real router rows
        xs_in.append(make_x("skew", w, geo, torch.Generator().manual_seed(77)))
        oracle = Moe(MoeWeights(FloatSource(), cfg, prefix))
        full = [oracle(x.float())[0] for x in xs_in]  # fp32 full-layer outputs, oracle routing
        rec(ev="real_oracle", layer=a.layer, inputs=len(xs_in), active_all=[host_active(x, w, geo) for x in xs_in])
        partials = [[None] * 4 for _ in xs_in]  # device partial per chip
        refq = [[None] * 4 for _ in xs_in]
        routings = [None] * len(xs_in)
        xt = upload_x(mesh, torch.zeros(32, 2048).bfloat16())
        for c in range(4):
            t0 = time.time()
            g_c = es.Geo.from_config(cfg, ep=4, chip=c)
            lo, hi = g_c.expert_range
            gu = ck.tensor_slice(f"{prefix}.experts.gate_up_proj", (slice(lo, hi), slice(None), slice(None)))
            dn = ck.tensor_slice(f"{prefix}.experts.down_proj", (slice(lo, hi), slice(None), slice(None)))
            w0 = gu[:, :e_i, :].transpose(1, 2).contiguous().unsqueeze(0)
            w1 = gu[:, e_i:, :].transpose(1, 2).contiguous().unsqueeze(0)
            w2 = dn.transpose(1, 2).contiguous().unsqueeze(0)
            del gu, dn
            a.chip = c
            se = es.StockExperts(
                mesh,
                g_c,
                weights=(w0, w1, w2),
                tail="lean",
                route="pinned",
                sharded_out=True,
                ohsd=8,
                fp32_dest_acc_en=True,
                math_fidelity=getattr(ttnn.MathFidelity, a.experts_fidelity),
            )
            blk = mb.MoeBlock(mesh, se, w, c, OPTS)
            wq = w.device_view()
            q = [es.quantize_like_device(t, ttnn.bfloat4_b) for t in (w0, w1, w2)]
            rec(ev="real_chip_loaded", chip=c, s=round(time.time() - t0, 1))
            for i, x in enumerate(xs_in):
                set_x(xt, x)
                out = blk.block(xt, keep_routing=True)
                ttnn.synchronize_device(mesh)
                partials[i][c] = read(out, g_c)
                ttnn.deallocate(out)
                idx_d, sc_d = blk.last_routing
                if c == 0:
                    routings[i] = (idx_d.clone(), sc_d.clone())
                else:  # the router is replicated: every chip must produce the same routing
                    assert torch.equal(routings[i][0].sort(-1)[0], idx_d.sort(-1)[0]), "router differs between runs"
                refq[i][c], _ = mb.oracle_partial(
                    x, wq, g_c, c, *q, routing=MoeRouting(None, routings[i][1], routings[i][0])
                )
                rec(
                    ev="real_partial",
                    chip=c,
                    input=i,
                    pcc_chip_partial_dev_weights_dev_routing=pcc(partials[i][c], refq[i][c]),
                )
            del se, blk, w0, w1, w2, q
            gc.collect()
        for i, x in enumerate(xs_in):
            got = sum(partials[i])
            ref_dev = sum(refq[i])
            lg32, sc32, i32 = mb.oracle_routing(x, w.router, cfg.top_k, False)
            lg16, sc16, i16 = mb.oracle_routing(x, w.router, cfg.top_k, True)
            m32, m16 = mb.match_top8(routings[i][0], lg32, i32), mb.match_top8(routings[i][0], lg16, i16)
            rec(
                ev="real_sum",
                input=i,
                pcc_sum_vs_full_layer_oracle=pcc(got, full[i].reshape(32, -1)),
                pcc_sum_vs_oracle_dev_weights_dev_routing=pcc(got, ref_dev),
                top8_exact_fp32=m32[0],
                top8_tie_fp32=m32[1],
                top8_real_fp32=m32[2],
                top8_exact_bf16=m16[0],
                top8_tie_bf16=m16[1],
                top8_real_bf16=m16[2],
                finite=bool(torch.isfinite(got).all()),
            )
    elif a.mode in ("perf", "count", "variants"):
        w = mb.BlockWeights.random(cfg, seed=3)
        se, blk = build(mesh, geo, w)
        orig = (se.x, se.idx, se.scores)  # the persistent input buffers (blk.routed() re-points the attributes)
        xt = upload_x(mesh, torch.zeros(32, 2048).bfloat16())
        x, seed = x_with_active(w, geo, 41)
        set_x(xt, x)
        for _ in range(2):
            ttnn.deallocate(blk.block(blk.reshard_x(xt) if a.x_sharded else xt))
        ttnn.synchronize_device(mesh)
        # persistent intermediates for the isolated pieces
        xs = blk.reshard_x(xt)
        logits, g, u, s = blk.projections(xs)
        probs, idx = blk.topk_softmax(logits)
        r = blk.route(logits)
        x_rows = blk.x_rows(xt)
        red = blk.routed(x_rows, r)
        sh = blk.shared_partial(*blk.projections(xs)[1:])
        ttnn.synchronize_device(mesh)
        xb = xs if a.x_sharded else xt  # what the block is handed: the sharded x when the HC read would emit it
        vals, _ = ttnn.topk(logits, k=8, dim=-1, largest=True, sorted=True)
        ws_logits = blk.r_lin(xs) if a.merge == "none" else None
        drm = ttnn.untilize(probs, use_multicore=True)
        s3 = ttnn.reshape(drm, (1, 32, 8))
        if a.mode == "count":
            for what, fn in (
                ("overhead_chain_no_experts", lambda: blk.block(xb, red=red)),
                ("block_total", lambda: blk.block(xb)),
            ):
                n, hist = op_hist(fn, mesh)
                rec(ev="count", what=what, n_device_ops=n, hist=hist)
        if a.mode in ("perf", "variants"):
            pieces = {
                "x_reshard": lambda: blk.reshard_x(xt),
                "x_rows_untilize": lambda: blk.x_rows(xt),
                "router_matmul": (lambda: blk.r_lin(xs)) if a.merge == "none" else (lambda: blk.m_lin(xs)),
                "topk8": lambda: ttnn.topk(logits, k=8, dim=-1, largest=True, sorted=True),
                "softmax8": lambda: ttnn.softmax(vals, dim=-1, numeric_stable=True, compute_kernel_config=blk.ckc_sm),
                "untilize_scores": lambda: ttnn.untilize(probs, use_multicore=True),
                "untilize_idx": lambda: ttnn.untilize(idx, use_multicore=True),
                "shard_copy": lambda: ttnn.to_memory_config(s3, se.routing_l1),
                "routing_forms_all4": lambda: (lambda d: tuple(d[k] for k in ("idx", "scores", "idx_l1", "scores_l1")))(
                    blk.routing_forms(probs, idx)
                ),
                "router_tail_stock_total": lambda: blk.route(logits),
                "shared_down_mm": lambda: blk.d_lin(blk_h),
                "combine_add": lambda: blk.combine(red, sh),
            }
            if a.merge == "none":
                blk_h = ttnn.multiply(
                    g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=blk.mid_mc
                )
                pieces.update(
                    router_s2i=lambda: ttnn.to_memory_config(ws_logits, ttnn.L1_MEMORY_CONFIG),
                    shared_gate_mm=lambda: blk.g_lin(xs),
                    shared_up_mm=lambda: blk.u_lin(xs),
                    shared_sg_mm=lambda: blk.sg_lin(xs),
                    shared_mul_silu=lambda: ttnn.multiply(
                        g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=blk.mid_mc
                    ),
                )
            else:
                blk_h = ttnn.to_memory_config(
                    ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]), blk.mid_mc
                )
                pieces.update(
                    merged_slices_x4=lambda: blk.projections(xs),
                    shared_mul_silu=lambda: ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]),
                )
            if a.mode == "variants":
                pieces = {
                    k: v
                    for k, v in pieces.items()
                    if k
                    in (
                        "router_matmul",
                        "merged_slices_x4",
                        "shared_gate_mm",
                        "shared_up_mm",
                        "shared_sg_mm",
                        "shared_mul_silu",
                        "shared_down_mm",
                    )
                }
            for name, fn in pieces.items():
                try:
                    rec(ev="piece", x_seed=seed, piece=name, **trace_time(mesh, fn))
                except Exception as e:  # keep going: a piece may need a persistent input form
                    rec(ev="piece_fail", piece=name, err=str(e)[:300])

            def prefix(stage):
                """in-situ prefixes of the overhead chain (x prep -> + router -> + shared -> + combine); differences = stage cost"""
                xs_ = blk.reshard_x(xt)
                xr_ = blk.x_rows(xt)
                if stage == "prep":
                    return xs_, xr_
                lg_ = blk.route_logits(xs_) if a.merge == "none" else blk.projections(xs_)[0]
                r_ = blk.route(lg_)
                if stage == "router":
                    return xs_, xr_, lg_, r_["idx"], r_["scores"], r_["idx_l1"], r_["scores_l1"], r_["keep"]
                if a.merge == "none":
                    g_, u_, s_ = (
                        blk.g_lin(xs_),
                        blk.u_lin(xs_),
                        ttnn.to_memory_config(blk.sg_lin(xs_), ttnn.L1_MEMORY_CONFIG),
                    )
                else:
                    _, g_, u_, s_ = blk.projections(xs_)
                sh_ = blk.shared_partial(g_, u_, s_)
                if stage == "shared":
                    return xs_, xr_, lg_, r_["idx"], r_["scores"], r_["idx_l1"], r_["scores_l1"], r_["keep"], sh_
                return (
                    xs_,
                    xr_,
                    lg_,
                    r_["idx"],
                    r_["scores"],
                    r_["idx_l1"],
                    r_["scores_l1"],
                    r_["keep"],
                    blk.combine(red, sh_),
                )

            for st in ("prep", "router", "shared", "combine"):
                rec(ev="prefix", x_seed=seed, stage=st, **trace_time(mesh, lambda st=st: prefix(st)))
            for name, fn in (("overhead_chain_no_experts", lambda: blk.block(xb, red=red)),):
                rec(ev="chain", x_seed=seed, chain=name, **trace_time(mesh, fn))
            n, hist = op_hist(lambda: blk.block(xb, red=red), mesh)
            rec(ev="count", what="overhead_chain_no_experts", n_device_ops=n, hist=hist)
        if a.mode == "perf":
            # experts alone at exactly A active local experts (route_active, the experts agent's routing generator)
            se.x, se.idx, se.scores = orig
            gen = torch.Generator().manual_seed(9)
            for fid in ("HiFi4", "LoFi"):
                se.math_fidelity = getattr(ttnn.MathFidelity, fid)
                for target in [int(v) for v in a.actives.split(",")]:
                    idxh, sch = es.route_active(gen, geo, target)
                    se.set_inputs(x, idxh, sch)
                    rec(
                        ev="experts",
                        fidelity=fid,
                        target_active=target,
                        rows=es.routed_rows(idxh, geo),
                        **trace_time(mesh, lambda: se.block()),
                    )
            se.math_fidelity = getattr(ttnn.MathFidelity, a.experts_fidelity)
            # integrated block on 16 random inputs (device-built routing): A and rows from an eager run, then timed
            for d in range(16):
                xd = make_x("random", w, geo, torch.Generator().manual_seed(500 + d))
                set_x(xt, xd)
                ttnn.deallocate(blk.block(xt))
                out = blk.block(xt, keep_routing=True)
                ttnn.synchronize_device(mesh)
                ttnn.deallocate(out)
                idx_d = blk.last_routing[0]
                t = trace_time(mesh, lambda: blk.block(xt), secs=0.6, min_windows=5)
                rec(
                    ev="draw",
                    draw=d,
                    active=es.active_local(idx_d, geo),
                    rows=es.routed_rows(idx_d, geo),
                    fidelity=a.experts_fidelity,
                    **t,
                )
finally:
    ttnn.close_mesh_device(mesh)
