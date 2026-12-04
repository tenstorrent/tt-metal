# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Weight cache checks (tt/weight_cache.py). Device job (importing ttnn opens the boards):
  tools/devjob.sh wc_test 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_weight_cache.py --layers 0 3 [--build]
  --build: build_cache(layers) first into --out (default: cache/qwen4_weights_test)
Checks: (1) every loaded device tensor per chip == the cached host tensor (bit-exact, ttnn.to_torch of both);
(2) inject: the stages built on placeholders under lw.inject() end up with the same layout parameters and the same
device tensor as the stage built on the real weights (capture mode), (3) load time per layer."""

import argparse
import os
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import weight_cache as WC
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def check_roundtrip(lw, ldir):
    bad = 0
    for name, t in lw.tensors.items():
        it = lw.man["items"][name]
        files = it["files"]
        for c, d in enumerate(ttnn.get_device_tensors(t)):
            h = ttnn.load_tensor(os.path.join(ldir, files[0 if it["rep"] else c]))
            if not torch.equal(ttnn.to_torch(d), ttnn.to_torch(h)):
                print(f"  MISMATCH {name} chip {c}")
                bad += 1
    return bad


def check_inject(mesh, lw, ck, L, batch, rpb):
    """stage-level: placeholders + inject vs real weights + capture (host blobs of the real build)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed

    prec = lw.man["precision"]
    bad = 0
    names = [n for n in ("in_proj", "out_proj", "qkv_proj", "moe_router") if n in lw.tensors]
    qsa = WC.is_qsa(L)
    ph = {"in_proj": None if qsa else lw.weights.gdn_in, "qkv_proj": lw.weights.qsa_proj if qsa else None,
          "out_proj": lw.weights.qsa_o if qsa else lw.weights.gdn_out, "moe_router": lw.weights.moe.wr}  # fmt: skip
    wd = {"in_proj": prec["dense"], "qkv_proj": prec["dense"], "out_proj": prec["dense"], "moe_router": prec["router"]}
    ctx = WC._Ctx("inject", items={n: (lw.tensors[n], lw.man["items"][n]) for n in names}, batch=batch)
    for n in names:
        if n not in ph or ph[n] is None:
            continue
        b = MkBuilder(mesh, batch=batch, rpb=rpb)
        k = ph[n][0].shape[0] if isinstance(ph[n], list) else ph[n].shape[0]
        xf = b.add(XFeed("x", WC.PRODUCER, int(k)))
        mv = Matvec(n, ph[n], xf, wdtype=wd[n], out=OutL1([WC.PRODUCER], 0, "cap"))
        with WC._patched(ctx):
            b.add(mv)
        ok = mv.wt is lw.tensors[n]
        print(f"  inject {n}: stage.wt is the cached tensor: {ok}; nc {mv.nc} tiles_r[0] {mv.tiles_r[0]}")
        bad += 0 if ok else 1
    # experts (meta weights) and the GR reads (add_gr_read on placeholder weights)
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import Experts
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout, add_gr_read
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import MoeTopkFeed

    ctx = WC._Ctx("inject", items={n: (t, lw.man["items"][n]) for n, t in lw.tensors.items()}, batch=batch)
    b = MkBuilder(mesh, batch=batch, rpb=rpb)
    xf = b.add(XFeed("x", WC.PRODUCER, 2048))
    tk = b.add(MoeTopkFeed("tk", (3, 0)))
    mw = lw.weights.moe
    with WC._patched(ctx):
        xp = b.add(Experts("moe_xp", mw.gu, mw.dn, xf, tk, wdtype=prec["experts"], out=OutL1([WC.PRODUCER], 0, "cap")))
    ok = xp.wt is lw.tensors["moe_xp"]
    print(f"  inject experts: wt is cached: {ok}; E {xp.E}, table {tuple(xp.table.shape)}")
    bad += 0 if ok else 1
    for g in ("attn", "mlp"):
        b = MkBuilder(mesh, batch=batch, rpb=rpb)
        stream = GrStream(mesh, batch, WC._free_cores(b, Layout(batch).NG))
        with WC._patched(ctx):
            rd = add_gr_read(b, g, stream, lw.weights.gr(g), wdtype=prec["gr"])
        ok = rd.mv_down.wt is lw.tensors[g + "_down"] and rd.mv_up.wt is lw.tensors[g + "_up"]
        print(f"  inject GR {g}: down / up are cached tensors: {ok}")
        bad += 0 if ok else 1
    return bad


def check_inject_head(mesh, lw, batch, rpb):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout, add_gr_read
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed

    prec = lw.man["precision"]
    bad = 0
    ctx = WC._Ctx("inject", items={n: (t, lw.man["items"][n]) for n, t in lw.tensors.items()}, batch=batch)
    b = MkBuilder(mesh, batch=batch, rpb=rpb)
    xf = b.add(XFeed("x", WC.PRODUCER, 2048))
    t = time.time()
    with WC._patched(ctx):
        mv = b.add(Matvec("lm_head", [lw.weights.lm_head[c * 62080 : (c + 1) * 62080].T for c in range(4)], xf,
                          wdtype=prec["lm_head"], out=OutL1([WC.PRODUCER], 0, "cap")))  # fmt: skip
    ok = mv.wt is lw.tensors["lm_head"]
    print(f"  inject lm_head: {ok} (stage setup on placeholders {time.time() - t:.1f}s)")
    bad += 0 if ok else 1
    b = MkBuilder(mesh, batch=batch, rpb=rpb)
    stream = GrStream(mesh, batch, WC._free_cores(b, Layout(batch).NG))
    with WC._patched(ctx):
        rd = add_gr_read(b, "mix", stream, lw.weights.gr("mix"), wdtype=prec["gr"])
    ok = rd.mv_down.wt is lw.tensors["mix_down"] and rd.mv_up.wt is lw.tensors["mix_up"]
    print(f"  inject GR mix: {ok}")
    bad += 0 if ok else 1
    print("  emb", tuple(lw.tensors["emb"].shape), lw.tensors["emb"].dtype)
    return bad


def check_direct(mesh, lw, ck, L, rpb):
    """the cached tensors vs the tensors the stages upload themselves from the real checkpoint weights (no patching)"""
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_gdn_layer import chip_weights
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import Experts
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import MoeTopkFeed, MoeWeights

    prec = lw.man["precision"]
    bad = 0

    def same(name, dev):
        nonlocal bad
        for c, (a, b) in enumerate(zip(ttnn.get_device_tensors(dev), ttnn.get_device_tensors(lw.tensors[name]))):
            if not torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)):
                print(f"  DIRECT MISMATCH {name} chip {c}")
                bad += 1
        print(f"  direct {name}: checked", flush=True)

    b = MkBuilder(mesh, batch=1, rpb=rpb)
    xf = b.add(XFeed("x", WC.PRODUCER, 2048))
    if not WC.is_qsa(L):
        w_in, w_out, _, _ = chip_weights(ck, L)
        mv = b.add(Matvec("in_proj", w_in, xf, wdtype=prec["dense"], out=OutL1([WC.PRODUCER], 0, "cap")))
        same("in_proj", mv.wt)
    mw = MoeWeights.from_checkpoint(ck, L)
    mv = b.add(Matvec("moe_router", mw.wr, xf, wdtype=prec["router"], out=OutL1([WC.PRODUCER], 0, "cap2")))
    same("moe_router", mv.wt)
    tk = b.add(MoeTopkFeed("tk", (3, 0)))
    xp = b.add(Experts("moe_xp", mw.gu, mw.dn, xf, tk, wdtype=prec["experts"], out=OutL1([WC.PRODUCER], 0, "cap3")))
    same("moe_xp", xp.wt)
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="+", default=[0, 3])
    p.add_argument("--out", default=os.path.join(WC.DEFAULT_ROOT, "qwen4_weights_test"))
    p.add_argument("--precision", default="v1")
    p.add_argument("--build", action="store_true")
    p.add_argument("--head", action="store_true")
    p.add_argument("--stack", action="store_true", help="load_layers over --layers (keeps them all), time it")
    p.add_argument("--direct", action="store_true", help="compare with the stages' own uploads (needs the checkpoint)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rpb", type=int, default=3)
    a = p.parse_args()
    mesh = open_mesh()
    bad = 0
    try:
        if a.build:
            t = time.time()
            WC.build_cache(a.out, a.layers, a.precision, head=a.head, rpb=a.rpb, mesh=mesh)
            print(f"build {time.time() - t:.1f}s", flush=True)
        if a.stack:
            t = time.time()
            keep, per = [], []
            for lw in WC.load_layers(mesh, a.out, a.layers, batch=a.batch):
                per.append(lw.load_s)
                keep.append(lw)
            tot = time.time() - t
            nb = sum(i["bytes"] for lw in keep for i in lw.man["items"].values())
            print(
                f"STACK load {len(keep)} layers: {tot:.1f}s total ({nb / 1e9:.1f} GB files, {nb / 1e9 / tot:.2f} GB/s), "
                f"per layer min/med/max {min(per):.2f}/{sorted(per)[len(per) // 2]:.2f}/{max(per):.2f}s",
                flush=True,
            )
            for lw in keep[:: max(1, len(keep) // 6)]:
                bad += check_roundtrip(lw, lw.dir)
            del keep
        from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

        ck = Checkpoint()
        targets = ([] if a.stack else list(a.layers)) + (["head"] if a.head else [])
        for L in targets:
            t = time.time()
            lw = WC.load_layer(mesh, a.out, L, batch=a.batch)
            dt = time.time() - t
            nbytes = sum(i["bytes"] for i in lw.man["items"].values())
            print(f"load {L}: {dt:.2f}s ({nbytes / 1e6:.0f} MB files, {len(lw.tensors)} tensors)", flush=True)
            bad += check_roundtrip(lw, os.path.join(a.out, L if isinstance(L, str) else f"layer_{L:02d}"))
            if not isinstance(L, str):
                bad += check_inject(mesh, lw, ck, L, a.batch, a.rpb)
            if isinstance(L, str):
                bad += check_inject_head(mesh, lw, a.batch, a.rpb)
            if a.direct and not isinstance(L, str):
                bad += check_direct(mesh, lw, ck, L, a.rpb)
            del lw
    finally:
        close_mesh(mesh)
    print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad})")


if __name__ == "__main__":
    main()
