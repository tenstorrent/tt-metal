# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill layers (tt/prefill.py) vs the fp32 per-layer goldens prefill_S4096: per layer, the golden stream_in of the
first S tokens is fed (layer-local check: no error carried from earlier layers) and every recorded stage is compared
(pcc, relative error, gain = <dev, ref> / <ref, ref>); MoE top-k sets vs the golden; with S = 4096 the final GDN
state vs gdn.rec_after. Bars (doc/PREFILL.md): stream_out pcc >= 0.9999, block outputs >= 0.999.

  tools/devjob.sh pf_layer 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_layer.py --layers 0 1 3 --S 1024
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import stats  # noqa: E402

GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"
BARS = {"stream_out": 0.9999, "stream_mid": 0.9999, "attn_gr.x": 0.999, "mlp_gr.x": 0.999, "gdn.y": 0.999,
        "qsa.y": 0.999, "moe.y": 0.99}  # fmt: skip


def compare(L, rec, g, S, sub):
    """rec: prefill.layer() record of layer L; g: golden layer dict -> {key: stats}"""
    out = {}
    subs = [i for i, p in enumerate(sub) if p < S]
    pos = torch.tensor([sub[i] for i in subs])

    def ref(k):
        if k in g:
            return g[k][:S], None
        if k + "@subset" in g:
            return g[k + "@subset"][subs], pos
        return None, None

    blk = "qsa" if L in PF.QSA_LAYERS else "gdn"
    pairs = {"attn_gr.x": "attn_gr.x", "attn_gr.c": "attn_gr.c", "mlp_gr.x": "mlp_gr.x", "mlp_gr.c": "mlp_gr.c",
             "blk.y": f"{blk}.y", "stream_mid": "stream_mid", "moe.y": "moe.y", "stream_out": "stream_out",
             "gdn.core_out": "gdn.core_out", "stream_after_ple": "stream_after_ple", "moe.router_logits":
             "moe.router_logits", "gdn.z": "gdn.z", "gdn.g": "gdn.g", "gdn.beta": "gdn.beta",
             "gdn.qkv_conv": "gdn.qkv_conv", "moe.routed": "moe.routed", "moe.shared": "moe.shared"}  # fmt: skip
    for k, gk in pairs.items():
        if k not in rec:
            continue
        r, p = ref(gk)
        if r is None:
            continue
        d = rec[k] if p is None else rec[k][p]
        out[gk] = stats(d, r)
    if "moe.topk_ids" in rec:
        a = torch.sort(rec["moe.topk_ids"], -1).values
        b = torch.sort(g["moe.topk_ids"][:S], -1).values
        out["moe.topk_set_match"] = (a == b).all(-1).float().mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0])
    ap.add_argument("--S", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=0, help="prefill chunk (0 = S): tests chunked continuation")
    ap.add_argument("--qsa", default="torch", choices=["torch", "device"])
    ap.add_argument("--out", default="")
    ap.add_argument("--dense-fid", default="hifi4")
    ap.add_argument("--xp", default="kernel", choices=["kernel", "loop"])
    ap.add_argument("--gr-fid", default="hifi4")
    ap.add_argument("--router-fp32", action="store_true")
    ap.add_argument(
        "--dense-src",
        default="cache",
        choices=["cache", "decode"],
        help="GDN in/out, router, shared expert (+ experts) from decode-built tensors via the gather",
    )
    ap.add_argument("--gr-tail", action="store_true", help="GR tail as one kernel (pf_grx)")
    ap.add_argument("--gr-norm-w", action="store_true", help="GR norms with the scale as the rms_norm weight")
    ap.add_argument("--route-host", action="store_true", help="top-8 routing on host (default: device ttnn.topk fp32)")
    ap.add_argument(
        "--no-inject-kernel", action="store_true", help="inject as ttnn slices + mul + add (default: pf_inj kernel)"
    )
    ap.add_argument("--xrm", action="store_true", help="experts kernel reads x rows from the row-major activations")
    ap.add_argument(
        "--xp-src",
        default="cache",
        choices=["cache", "decode"],
        help="expert weights: prefill cache relaid on device, or a decode-built bank tensor (+ shared row)",
    )
    ap.add_argument("--bucket", type=int, default=0, help="pad every chunk to this many rows (Prefill buckets)")
    ap.add_argument("--ple", default="host", choices=["host", "dev"], help="n-gram lookup: host memmap or device table")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(GOLD, "index.json")))
    sub = idx["positions_subset"]
    ids = torch.tensor(idx["token_ids"][: a.S])
    mesh = open_mesh()
    res = {}
    ok = True
    try:
        for L in a.layers:
            g = torch.load(os.path.join(GOLD, f"layer_{L:02d}.pt"))
            t0 = time.time()
            qsa = None
            if a.qsa == "device" and L in PF.QSA_LAYERS:
                from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
                from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

                st = DeviceState(mesh, B=1, max_ctx=max(4096, a.S), layers=[L])
                qsa = QsaPrefill(mesh, st, layers=[L])
            ple_dev, host_tab = None, None
            if a.ple == "dev" and L == PF.PLE_LAYER:
                from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ple import CompactPleTable
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import model

                M = model()
                cfg = M.Cfg()
                lw = Checkpoint().layer(L)
                host_tab = Checkpoint().ngram_table()
                rows_all = M.ngram_ids(cfg, ids, torch.full((2,), cfg.eos, dtype=torch.long), lw)
                ple_dev = CompactPleTable(mesh, host_tab, rows_all)
            xp_banks = None
            if a.xp_src == "decode":  # the decode MoE stage's tensor: 256 routed experts + the shared one at slot 256
                from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_weights import moe_chip
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import bank_tensor

                lw = Checkpoint().layer(L)
                ms = [moe_chip(lw, c) for c in range(4)]
                gus = [torch.cat([m["xp_gu"].float(), m["sh_gu"][None]]) for m in ms]
                dns = [torch.cat([m["xp_dn"].float(), m["sh_dn"][None]]) for m in ms]
                xp_banks = {L: bank_tensor(mesh, gus, dns)}
                del gus, dns, ms, lw
            dense_src = None
            if a.dense_src == "decode" and L not in PF.QSA_LAYERS:
                dense_src, xp_banks, keep = decode_sources(mesh, L)
            pf = PF.Prefill(
                mesh,
                buckets=(a.bucket,) if a.bucket else None,
                dense_src=dense_src,
                xp_banks=xp_banks,
                layers=[L],
                head=False,
                qsa=qsa,
                ple_dev=ple_dev,
                opts=PF.Opts(
                    dense_fid=a.dense_fid,
                    gr_fid=a.gr_fid,
                    router_fp32_x=a.router_fp32,
                    xp=a.xp,
                    inject_kernel=not a.no_inject_kernel,
                    route_dev=not a.route_host,
                    gr_norm_w=a.gr_norm_w,
                ),
            )
            load_s = time.time() - t0
            rec = {}
            carry, _ = pf.run(
                ids, chunk=a.chunk or (a.S + 127) // 128 * 128, rec=None, stream=g["stream_in"][: a.S], logits=False
            )  # fmt: skip  (warm-up / compile, timing)
            t_run = pf.timing["chunks"][-1][1]
            carry, _ = pf.run(ids, chunk=a.chunk or (a.S + 127) // 128 * 128, rec=rec, stream=g["stream_in"][: a.S],
                              logits=False)  # fmt: skip
            r = compare(L, _merge(rec, L), g, a.S, sub)
            if host_tab is not None and not a.chunk:
                pr = rec[L][0]["ple"]
                ref_e = host_tab.lookup(pr["ngram_rows"]).flatten(-2).to(torch.bfloat16).float()
                eq = bool(torch.equal(pr["emb"].float(), ref_e))
                r["ple.emb_equal_host"] = eq
                ok = ok and eq
            if L not in PF.QSA_LAYERS and a.S == 4096:
                st = pf.export_state(carry)[L]
                r["gdn.rec_after"] = stats(st["gdn.rec_state"], g["gdn.rec_after"])
                r["gdn.conv_state_after"] = stats(st["gdn.conv_state"][:, 1:], g["gdn.conv_state_after"][:, 1:])
            r["time_s"] = t_run
            r["load_s"] = load_s
            res[L] = r
            print(f"layer {L}: run {t_run:.3f}s (warm), load {load_s:.1f}s")
            for k, v in r.items():
                if isinstance(v, dict):
                    bar = BARS.get(k)
                    flag = "" if bar is None or v["pcc"] >= bar else "  <-- BELOW BAR"
                    if flag:
                        ok = False
                    print(f"  {k:24s} pcc {v['pcc']:.6f} rel {v['rel']:.2e} gain {v['gain']:.5f}{flag}")
                else:
                    print(f"  {k:24s} {v}")
            del pf
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL")


def decode_sources(mesh, L):
    """decode-layout tensors of GDN layer L built the way the decode stack builds them (Matvec / bank layouts from
    tt/mk/layer.GdnLayerWeights): -> (dense_src, xp_banks, keep-alive)"""
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import GdnLayerWeights
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, XFeed
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import bank_tensor

    lw = GdnLayerWeights.load(Checkpoint(), L)
    b = MkBuilder(mesh, batch=1, rpb=3)
    xs = []

    def xfeed(name, K):
        xd = ttnn.from_torch(torch.zeros(1, 1, b.tr, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             tile=ttnn.Tile([b.tr, TILE]), device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        xs.append(xd)
        return b.add(XFeed(name, (4, 4), K, x_dram=xd))

    mv_in = b.add(Matvec("in_proj", lw.w_in, xfeed("xa", 2048), wdtype="bf8", out_dtype="bf16"))
    mv_out = b.add(Matvec("out_proj", lw.w_out, xfeed("xo", 1024), wdtype="bf8", out_dtype="bf16"))
    router = b.add(Matvec("router", lw.moe.wr, xfeed("xr", 2048), wdtype="bf16", out_dtype="fp32"))
    b.build()
    bank = bank_tensor(mesh, lw.moe.gu, lw.moe.dn)
    src = {L: dict(mv_in=mv_in, mv_out=mv_out, router=router, bank=bank, bank_experts=int(lw.moe.gu[0].shape[0]))}
    return src, {L: bank}, (b, xs)


def _merge(rec, L):
    """per-chunk record dicts -> one dict (tensors concatenated over tokens)"""
    parts = rec[L]
    out = {}
    for k in parts[0]:
        v = [p[k] for p in parts if k in p]
        out[k] = torch.cat(v) if isinstance(v[0], torch.Tensor) and v[0].dim() > 0 else v[-1]
    return out


if __name__ == "__main__":
    main()
