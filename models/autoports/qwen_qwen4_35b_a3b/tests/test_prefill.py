#!/usr/bin/env python3
"""Prefill vs the fp32 reference (goldens from tests/make_goldens.py). Run through tools/devjob.sh.

    python tests/test_prefill.py layers [--layers 0-39]     per layer, teacher-forced from the golden input hyper
    python tests/test_prefill.py full                        one-shot prefill: per-layer (free running), logits KL /
                                                             top-1 at every position, states vs the reference state,
                                                             chunked (unaligned split) == one-shot
    python tests/test_prefill.py long [--golden long2304]    sparse-QSA positions: QSA layers' outputs and caches
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

from prefill import BLOCK, Qwen4Prefill, Qwen4State  # noqa: E402
from weights import Qwen4Weights, dram_used_per_chip  # noqa: E402

import ttnn  # noqa: E402

GOLD = os.environ.get("QWEN4_GOLDEN_DIR", "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens")


def parse(r):
    out = []
    for part in r.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def pcc(a, b):
    a = a.double().flatten()
    b = b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else float("nan")


def gain(tt, ref):
    """least-squares gain g minimizing |tt - g*ref| (1.0 = no uniform scale error)."""
    tt, ref = tt.double().flatten(), ref.double().flatten()
    return float((tt @ ref) / (ref @ ref))


def cmp(name, tt, ref, out):
    tt, ref = tt.float(), ref.float()
    r = dict(pcc=pcc(tt, ref), gain=gain(tt, ref), rel=float((tt - ref).norm() / ref.norm()))
    out[name] = r
    return r


def host(t, mesh, dim=None):
    if dim is None:
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=dim)).float()


def kl_top1(ref_logits, tt_logits):
    lp = torch.log_softmax(ref_logits.double(), -1)
    lq = torch.log_softmax(tt_logits.double(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top1 = (ref_logits.argmax(-1) == tt_logits.argmax(-1)).float()
    return dict(
        kl_mean=float(kl.mean()),
        kl_p95=float(kl.quantile(0.95)),
        kl_max=float(kl.max()),
        top1=float(top1.mean()),
        n=int(kl.numel()),
    )


def open_mesh():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 2))


def setup(mesh, layers, head, max_blocks=64, num_blocks=256):
    t0 = time.time()
    W = Qwen4Weights(mesh)
    for li in layers:
        W.load_layer(li)
    if head:
        W.load_head()
    t_load = time.time() - t0
    st = Qwen4State(mesh, W.cfg, num_blocks=num_blocks, max_blocks_per_user=max_blocks)
    # non-trivial paging: slot s gets blocks in a scrambled order from a slot-specific range
    rng = np.random.default_rng(0)
    for s in range(4):
        st.page_table[s] = s * max_blocks + rng.permutation(max_blocks)
    P = Qwen4Prefill(mesh, W, st, max_chunk=4096)
    used, tot = dram_used_per_chip(mesh)
    print(f"[setup] weights {t_load:.1f}s; DRAM per chip {used / 2**30:.2f}/{tot / 2**30:.2f} GiB", flush=True)
    return W, st, P


def gather_paged(cache_dev, mesh, pt_row, L, rows_per_block=BLOCK, valid_rows=BLOCK, dim=None):
    """[num_blocks, 1, rows, D] paged cache -> [L, D] (chip 0, or chips concatenated on D when dim=-1)."""
    c = host(cache_dev, mesh, dim)
    nb = (L + valid_rows - 1) // valid_rows
    rows = [c[int(pt_row[b]), 0, :valid_rows] for b in range(nb)]
    return torch.cat(rows, 0)[:L]


W_HEAD = os.environ.get("QWEN4_TEST_HEAD", "1") == "1"


def run_layers(mesh, gold, layers):
    dump = gold["dump"]
    toks = gold["tokens"].tolist()
    W, st, P = setup(mesh, layers, head=W_HEAD)
    res = {}
    if W_HEAD:
        ctx = {}
        P.prepare(toks, 0, 0, ctx)
        T, Tp = ctx["T"], ctx["Tp"]
        hf = dump["final_hyper"].float()
        hf = torch.cat([hf, hf[-1:].repeat(Tp - T, 1)])
        lg = P.head(P.up(hf.reshape(1, 1, Tp, -1), ttnn.float32), ctx, all_logits=True)
        res["head_logits"] = kl_top1(gold["logits"], lg)
        print("head (teacher-forced final hyper):", res["head_logits"], flush=True)
    for li in layers:
        ctx = {}
        P.prepare(toks, 0, 0, ctx)
        T, Tp = ctx["T"], ctx["Tp"]
        hin = dump[f"L{li}.in_hyper"].float()
        hin = torch.cat([hin, hin[-1:].repeat(Tp - T, 1)])
        h = P.up(hin.reshape(1, 1, Tp, -1), ttnn.float32)
        dbg = {}
        t0 = time.time()
        hout = P.layer(li, h, ctx, dbg)
        ttnn.synchronize_device(mesh)
        dt = time.time() - t0
        r = {}
        nxt = dump[f"L{li + 1}.in_hyper"] if li + 1 < W.cfg.n_layers else dump["final_hyper"]
        if "ple_out" in dbg:
            cmp("ple_out", host(dbg["ple_out"], mesh)[0, 0, :T], dump[f"L{li}.ple_out_hyper"], r)
        cmp("attn_in", host(dbg["attn_in"], mesh)[0, 0, :T], dump[f"L{li}.attn_in"], r)
        cmp("attn_out", host(dbg["attn_out"], mesh)[0, 0, :T], dump[f"L{li}.attn_out"], r)
        cmp("moe_in", host(dbg["moe_in"], mesh)[0, 0, :T], dump[f"L{li}.moe_in"], r)
        cmp("moe_out", host(dbg["moe_out"], mesh)[0, 0, :T], dump[f"L{li}.moe_out"], r)
        cmp("out", host(hout, mesh)[0, 0, :T], nxt, r)
        res[li] = r
        print(
            f"L{li} ({W.layers[li].kind}, {dt * 1e3:.0f} ms): "
            + "  ".join(f"{k} pcc={v['pcc']:.5f} gain={v['gain']:.4f} rel={v['rel']:.4f}" for k, v in r.items()),
            flush=True,
        )
    return res


def check_states(mesh, cfg, st, gold_state, slot, L, tag, res):
    pt = st.page_table[slot]
    for li, lt in enumerate(cfg.layer_types):
        if lt == "linear_attention":
            rec = host(st.gdn_rec[li], mesh, dim=1)[slot]  # [32 heads, 128, 128]
            cmp(f"{tag}.L{li}.gdn_rec", rec, gold_state[f"L{li}.gdn_rec"], res)
            conv = host(st.gdn_conv[li], mesh, dim=-1)[:, 0, slot]  # [3, 8192] (chips' local channels)
            ref = gold_state[f"L{li}.gdn_conv"]  # [3, 8192] global channel order q|k|v
            # local channel order per chip c: q heads 8c.., k heads 8c.., v heads 16c..
            idx = []
            for ch in range(2):
                idx += list(range(ch * 1024, (ch + 1) * 1024)) + list(range(2048 + ch * 1024, 2048 + (ch + 1) * 1024))
                idx += list(range(4096 + ch * 2048, 4096 + (ch + 1) * 2048))
            cmp(f"{tag}.L{li}.gdn_conv", conv, ref[:, idx], res)
        else:
            kk = host(st.k[li], mesh, dim=1)  # [nb, 2, 64, 256]
            kf = torch.cat([kk[int(pt[b]), :, :] for b in range((L + 63) // 64)], 1)[:, :L]  # [2, L, 256]
            cmp(f"{tag}.L{li}.k", kf.transpose(0, 1), gold_state[f"L{li}.qsa_k"], res)
            vv = host(st.v[li], mesh, dim=1)
            vf = torch.cat([vv[int(pt[b]), :, :] for b in range((L + 63) // 64)], 1)[:, :L]
            cmp(f"{tag}.L{li}.v", vf.transpose(0, 1), gold_state[f"L{li}.qsa_v"], res)
            cmp(f"{tag}.L{li}.idx_raw", gather_paged(st.idx_raw[li], mesh, pt, L), gold_state[f"L{li}.idx_raw"], res)
            nc = L // cfg.idx_ratio
            comp = gather_paged(st.idx_comp[li], mesh, pt, nc, valid_rows=BLOCK // cfg.idx_ratio)
            cmp(f"{tag}.L{li}.idx_comp", comp, gold_state[f"L{li}.idx_comp"], res)
    for li in cfg.ple_layers:
        pc = host(st.ple_conv[li], mesh)[:, 0, slot]
        cmp(f"{tag}.L{li}.ple_conv", pc, gold_state[f"L{li}.ple_conv"], res)
        res[f"{tag}.L{li}.ple_ctx_equal"] = bool(torch.equal(st.ple_ctx[slot], gold_state[f"L{li}.ple_ctx"]))


def run_full(mesh, gold, split):
    toks = gold["tokens"].tolist()
    T = len(toks)
    W, st, P = setup(mesh, range(40), head=True)
    cfg = W.cfg
    res = {"T": T}
    # warm-up (program cache) then timed one-shot with all-position logits
    P.prefill(toks, 3, 0)
    ttnn.synchronize_device(mesh)
    t0 = time.time()
    lg = P.prefill(toks, 0, 0, all_logits=True)
    res["oneshot_s_all_logits"] = time.time() - t0
    # free-running per-layer drift (same computation, layer by layer, slot 0 again)
    dump = gold["dump"]
    ctx = {}
    h = P.prepare(toks, 0, 0, ctx)
    drift = {}
    for li in range(cfg.n_layers):
        h = P.layer(li, h, ctx)
        nxt = dump[f"L{li + 1}.in_hyper"] if li + 1 < cfg.n_layers else dump["final_hyper"]
        r = {}
        cmp("hyper", host(h, mesh)[0, 0, :T], nxt, r)
        drift[li] = r["hyper"]
    lg2 = P.head(h, ctx, all_logits=True)
    res["free_running_hyper"] = drift
    print(
        "free-running hyper drift:",
        {k: (round(v["pcc"], 5), round(v["gain"], 4), round(v["rel"], 4)) for k, v in drift.items()},
        flush=True,
    )
    res["layerwise_vs_prefill_logits_maxdiff"] = float((lg2 - lg).abs().max())
    res["logits"] = kl_top1(gold["logits"], lg)
    print("logits vs fp32:", res["logits"], flush=True)
    t0 = time.time()
    last = P.prefill(toks, 2, 0)
    res["oneshot_s_last"] = time.time() - t0
    res["last_vs_all_maxdiff"] = float((last - lg[-1]).abs().max())
    check_states(mesh, cfg, st, gold["state"], 0, T, "oneshot", res)
    # chunked at an unaligned split
    a = P.prefill(toks[:split], 1, 0, all_logits=True)
    b = P.prefill(toks[split:], 1, split, all_logits=True)
    lc = torch.cat([a, b], 0)
    res["chunked_vs_fp32"] = kl_top1(gold["logits"], lc)
    res["chunked_vs_oneshot"] = kl_top1(lg, lc)
    res["chunked_vs_oneshot"]["max_abs_logit_diff"] = float((lc - lg).abs().max())
    print("chunked vs one-shot:", res["chunked_vs_oneshot"], flush=True)
    lp = torch.log_softmax(lg.double(), -1)
    kl_pos = (lp.exp() * (lp - torch.log_softmax(lc.double(), -1))).sum(-1)
    lr = torch.log_softmax(gold["logits"].double(), -1)
    kl_ref = (lr.exp() * (lr - lp)).sum(-1)
    res["kl_pos_chunked_vs_oneshot"] = [round(float(x), 4) for x in kl_pos]
    res["kl_pos_oneshot_vs_fp32"] = [round(float(x), 4) for x in kl_ref]
    print("per-position KL chunked||oneshot:", res["kl_pos_chunked_vs_oneshot"], flush=True)
    print("per-position KL fp32||oneshot:", res["kl_pos_oneshot_vs_fp32"], flush=True)
    check_states(mesh, cfg, st, gold["state"], 1, T, "chunked", res)
    return res


def run_long(mesh, gold, layers, cuts=(1000, 2100)):
    """QSA layers teacher-forced on a prompt that reaches the sparse positions (>= 2051)."""
    dump = gold["dump"]
    toks = gold["tokens"].tolist()
    W, st, P = setup(mesh, layers, head=False)
    res = {}
    for li in layers:
        if W.layers[li].kind != "qsa":
            continue
        for mode in ("oneshot", "chunked"):
            b = [0, *cuts, len(toks)]
            spans = [(0, len(toks))] if mode == "oneshot" else list(zip(b[:-1], b[1:]))
            slot = 0 if mode == "oneshot" else 1
            outs = []
            for s0, s1 in spans:
                ctx = {}
                P.prepare(toks[s0:s1], slot, s0, ctx)
                T, Tp = ctx["T"], ctx["Tp"]
                lw = W.layers[li]
                xa = dump[f"L{li}.attn_in"].float()[s0:s1]
                xa = torch.cat([xa, xa[-1:].repeat(Tp - T, 1)])
                xa_d = ttnn.typecast(P.up(xa.reshape(1, 1, Tp, -1), ttnn.float32), ttnn.bfloat16)
                ya = P.allreduce(P.qsa(li, lw.attn, xa_d, T, s0, st.page_table[slot], ctx))
                outs.append(host(ya, mesh)[0, 0, :T])
            ya = torch.cat(outs, 0)
            ref = dump[f"L{li}.attn_out"].float()
            r = {}
            cmp("attn_out", ya, ref, r)
            cmp("attn_out_dense_pos", ya[:2051], ref[:2051], r)
            cmp("attn_out_sparse_pos", ya[2051:], ref[2051:], r)
            res[f"L{li}.{mode}"] = r
            print(
                f"L{li} {mode}: " + "  ".join(f"{k} pcc={v['pcc']:.5f} gain={v['gain']:.4f}" for k, v in r.items()),
                flush=True,
            )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["layers", "full", "long"])
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--golden", default=None)
    ap.add_argument("--split", type=int, default=77)
    ap.add_argument("--cuts", default="1000,2100", help="long mode: chunk boundaries of the chunked run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gname = a.golden or ("long2304" if a.mode == "long" else "short")
    gold = torch.load(os.path.join(GOLD, f"{gname}.pt"))
    mesh = open_mesh()
    try:
        if a.mode == "layers":
            res = run_layers(mesh, gold, parse(a.layers))
        elif a.mode == "full":
            res = run_full(mesh, gold, a.split)
        else:
            res = run_long(mesh, gold, parse(a.layers), tuple(int(x) for x in a.cuts.split(",")))
    finally:
        ttnn.close_mesh_device(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("RESULT", json.dumps(res, default=str)[:20000])


if __name__ == "__main__":
    main()
