# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""qmk MoE block (tt/mk/moe_stage.py) in one program: x -> router -> top-k -> experts + shared -> all-reduce, vs the
fp32 goldens (decode P=200 T=8) and an fp32 reference of the same weights; per-stage device time vs DRAM floors.

  host math (no device):  python -m pytest models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_moe.py -q -k math
  device:  tools/devjob.sh mk_moe 1500 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_moe.py \
               --layers 0 3 --batches 1 8 32 [--wdtype bf8] [--json logs/moe.json]
B = 1: the 8 decode steps one after another (one program, x rewritten per step); B = 8: the 8 steps as 8 users;
B = 32: mlp_gr.x of layers 0-3 (8 steps each) as 32 users through this layer's weights (vs the fp32 reference only).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
KST = os.path.join(os.path.dirname(HERE), "kernels", "stages")
GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
PRODUCER, SINK = (4, 4), (6, 4)
H = 2048


# ---------------------------------------------------------------------------------------------------------------------
# host check of the integer router math (kernels/stages/moe_math.hpp)
# ---------------------------------------------------------------------------------------------------------------------
def _shim():
    d = tempfile.mkdtemp()
    src = os.path.join(d, "shim.cpp")
    with open(src, "w") as f:
        f.write('#include "moe_math.hpp"\n'
                'extern "C" void route(const uint32_t* lg, uint32_t n, uint32_t* ids, uint32_t* wts) {\n'
                '    qmk_moe::topk8([&](uint32_t s) { return lg + 16 * s; }, n / 16, ids, wts); }\n'
                'extern "C" uint32_t sig(uint32_t z) { return qmk_moe::sigmoid_bits(z); }\n'
                'extern "C" void route_split(const uint32_t* lg, uint32_t np, uint32_t* ids, uint32_t* wts) {\n'
                '    qmk_moe::Top8 part[16]; const uint32_t sp = 16 / np;\n'
                '    for (uint32_t p = 0; p < np; ++p) part[p].scan([&](uint32_t s) { return lg + 16 * s; }, p * sp, p * sp + sp);\n'
                '    qmk_moe::Top8 t; qmk_moe::merge8(np, [&](uint32_t p, uint32_t j) { return part[p].key[j]; },\n'
                '        [&](uint32_t p, uint32_t j) { return part[p].id[j]; }, t);\n'
                '    for (uint32_t j = 0; j < 8; ++j) ids[j] = t.id[j]; t.weights(wts); }\n')  # fmt: skip
    so = os.path.join(d, "shim.so")
    subprocess.check_call(["g++", "-O2", "-shared", "-fPIC", f"-I{KST}", src, "-o", so])
    lib = ctypes.CDLL(so)
    lib.sig.restype = ctypes.c_uint32
    return lib


def host_route(lib, lg: np.ndarray):
    lg = np.ascontiguousarray(lg, dtype=np.float32)
    ids, w = np.zeros(8, np.uint32), np.zeros(8, np.uint32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    lib.route(p(lg.view(np.uint32)), lg.size, p(ids), p(w))
    return ids.astype(np.int64), w.view(np.float32)


def test_router_math_host():
    lib = _shim()
    rng = np.random.default_rng(0)
    worst = 0.0
    for t in range(2000):
        lg = (rng.standard_normal(256) * [0.1, 1, 3, 10, 30][t % 5]).astype(np.float32)
        if t % 7 == 0:
            lg[rng.integers(0, 256, 20)] = lg[5]  # ties
        ids, w = host_route(lib, lg)
        for np_ in (2, 4, 8, 16):  # column-split scan + merge == the one-pass scan, bit for bit
            i2, w2 = np.zeros(8, np.uint32), np.zeros(8, np.uint32)
            p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
            lib.route_split(p(np.ascontiguousarray(lg).view(np.uint32)), np_, p(i2), p(w2))
            assert list(i2) == list(ids) and np.array_equal(w2.view(np.float32), w), (t, np_)
        order = sorted(range(256), key=lambda i: (-float(lg[i]), i))[:8]  # documented order: value desc, id asc
        assert list(ids) == order, (t, ids, order)
        v = lg[order].astype(np.float64)
        ref = np.exp(v - v.max())
        ref /= ref.sum()
        m = ref > 1e-12
        worst = max(worst, float(np.max(np.abs(w - ref)[m] / ref[m])))
    for z in np.linspace(-30, 30, 2001).astype(np.float32):
        got = np.array([lib.sig(int(np.array([z]).view(np.uint32)[0]))], np.uint32).view(np.float32)[0]
        ref = 1 / (1 + np.exp(-np.float64(z)))
        worst = max(worst, abs(got - ref) / ref)
    print(f"router math worst rel err {worst:.2e}")
    assert worst < 2e-6


# ---------------------------------------------------------------------------------------------------------------------
# fp32 reference of the block (reference/model.py moe, from the per-chip slices)
# ---------------------------------------------------------------------------------------------------------------------
def moe_ref(mw, x: torch.Tensor) -> dict:
    x = x.float()
    lg_all = x @ mw.wr
    logits, z = lg_all[:, :256], lg_all[:, 256]
    probs = torch.softmax(logits, dim=-1)
    tv, ti = torch.topk(probs, 8, dim=-1)
    tv = tv / tv.sum(-1, keepdim=True)
    sg = torch.sigmoid(z)
    B = x.shape[0]
    routed, shared = torch.zeros(B, H), torch.zeros(B, H)
    for gu, dn in zip(mw.gu, mw.dn):
        for r in range(B):
            for k in range(8):
                e = int(ti[r, k])
                h = x[r] @ gu[e].float()
                routed[r] += (torch.nn.functional.silu(h[:128]) * h[128:] * tv[r, k]) @ dn[e].float()
            h = x[r] @ gu[256].float()
            shared[r] += (torch.nn.functional.silu(h[:128]) * h[128:]) @ dn[256].float()
    return dict(router_logits=logits, topk_ids=ti, topk_w=tv, shared_gate=sg[:, None], routed=routed,
                shared=sg[:, None] * shared, y=routed + sg[:, None] * shared)  # fmt: skip


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()


def compare(dev: dict, ref: dict) -> dict:
    """per-stage errors of the device result vs a reference (goldens or the fp32 reference)"""
    B = dev["y"].shape[0]
    agree = [len(set(dev["ids"][r].tolist()) & set(ref["topk_ids"][r].tolist())) for r in range(B)]
    werr = 0.0
    for r in range(B):
        rw = {int(e): float(w) for e, w in zip(ref["topk_ids"][r], ref["topk_w"][r])}
        for e, w in zip(dev["ids"][r].tolist(), dev["wts"][r].tolist()):
            if e in rw:
                werr = max(werr, abs(w - rw[e]))
    y, yr = dev["y"], ref["y"]
    return dict(
        logits_pcc=pcc(dev["logits"], ref["router_logits"]),
        logits_max_err=(dev["logits"] - ref["router_logits"]).abs().max().item(),
        top8_agree=sum(agree) / (8 * B),
        rows_exact=sum(a == 8 for a in agree),
        rows=B,
        w_max_err=werr,
        sg_max_err=(dev["sg"] - ref["shared_gate"].reshape(-1)).abs().max().item(),
        y_pcc=pcc(y, yr),
        y_gain=(y * yr).sum().item() / (yr * yr).sum().item(),
        y_rel_err=((y - yr).norm() / yr.norm()).item(),
    )


# ---------------------------------------------------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------------------------------------------------
def build(mesh, mw, B, *, ids_stored=None, wdtype="bf8", probe=True, n_router=None, tiny=False):
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_matvec import x_tensor
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import ArOut, FarSink
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import XFeed
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import ROUTER_CORES, add_moe

    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    xt = x_tensor(mesh, torch.zeros(B, H), b.tr)
    xf = b.add(XFeed("x", PRODUCER, H, x_dram=xt))
    v = 2048 if B > 16 else 64 * B
    res = b.l1_sharded([SINK], [1, 64 * v // 4], "u32")
    m = add_moe(
        b,
        mw,
        xf,
        ArOut([SINK], res, sem_key="moe_res"),
        ids_stored=ids_stored,
        xp_wdtype=wdtype,
        router_cores=ROUTER_CORES[:n_router] if n_router else None,
    )
    sink = b.add(FarSink("sink", m.ar, SINK))
    prog = b.build()

    def set_x(x):
        xp = torch.zeros(1, 1, b.tr, H)
        xp[0, 0, : x.shape[0]] = x.float()
        host = ttnn.from_torch(xp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([b.tr, 32]),
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, xt)

    return b, prog, m, sink, res, set_x


def readback(m, res, B):
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import router_logits, topk_result

    out = []
    for chip in range(4):
        ids, wts, sg = topk_result(m, B, chip)
        lg = router_logits(m, B, chip)
        y = m.ar.unpack(ttnn.to_torch(ttnn.get_device_tensors(res)[chip]).reshape(-1), B)
        out.append(dict(ids=ids, wts=wts, sg=sg, logits=lg[:, :256], z=lg[:, 256], y=y))
    return out


def timing(b, prog, m, sink, mhz):
    """µs per stage on each chip (device marks): x landed -> router matvec -> select -> top-k landed -> experts
    (stream end / output end) -> all-reduce result at the sink"""
    marks = prog.marks()
    rd = b.readers.cores
    out = []
    for chip in range(4):
        rows = marks[chip]
        mk = lambda c, risc, s: int(rows[c][{"br": 0, "nc": 32}[risc] + s.index])  # noqa: E731
        t0 = min(int(rows[c][97]) for c in rd)
        xs = b.stages[0]
        feed_end = lambda st: max(mk(st.core, r, st) for r in st.groups)  # noqa: E731
        t_x = feed_end(xs)
        t_mv = max(mk(c, "nc", m.router) for c in rd)
        t_sel = max(mk(c, r, m.select) for c, r in m.select.active(b))
        t_tk = feed_end(m.topk)
        t_st = max(mk(c, "br", m.experts) for c in rd)
        t_xp = max(mk(c, "nc", m.experts) for c in rd)
        t_sk = mk(sink.core, "nc", sink)
        us = lambda a, z: (z - a) / mhz  # noqa: E731
        if os.environ.get("QMK_MOE_DBG"):
            c0, r0 = m.select.active(b)[0]
            dbg = [us(t_mv, int(rows[c0][{"br": 0, "nc": 32}[r0] + i])) for i in (20, 23, 21, 22)]
            print(f"  chip{chip}: t0 {t0} x {us(t0, t_x):.1f} mv {us(t0, t_mv):.1f} sel {us(t0, t_sel):.1f} "
                  f"(worker0 after mv: landed {dbg[0]:.1f} scan {dbg[1]:.1f} top8 {dbg[2]:.1f} sig {dbg[3]:.1f}) topk {us(t0, t_tk):.1f} "
                  f"stream {us(t0, t_st):.1f} xp {us(t0, t_xp):.1f} sink {us(t0, t_sk):.1f}", flush=True)  # fmt: skip
        out.append(dict(x=us(t0, t_x), router=us(t_x, t_mv), select=us(t_mv, t_sel), topk=us(t_sel, t_tk),
                        stream=us(t_tk, t_st), experts=us(t_tk, t_xp), ar=us(t_xp, t_sk), total=us(t0, t_sk),
                        x_to_out=us(t_x, t_sk)))  # fmt: skip
    return out


def gold(layer):
    d = torch.load(f"{GOLD}/layer_{layer:02d}.pt", map_location="cpu")
    return d.get("decode", d)


def run(mesh, layer, batches, *, wdtype, mhz, iters, n_router=None, tiny=False):
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import MoeWeights

    ck = Checkpoint()
    mw = MoeWeights.from_checkpoint(ck, layer)
    g = gold(layer)
    gx = g["mlp_gr.x"].float()
    gref = {k.split(".", 1)[1]: v for k, v in g.items() if k.startswith("moe.")}
    ref8 = moe_ref(mw, gx)
    sanity = dict(y_pcc=pcc(ref8["y"], gref["y"]), y_max_err=(ref8["y"] - gref["y"]).abs().max().item())
    print(f"layer {layer}: fp32 reference vs goldens {sanity}", flush=True)
    results = []
    for B in batches:
        if B == 32:
            xs = torch.cat([gold(l)["mlp_gr.x"].float() for l in range(4)], 0)
            ids_stored = None
            refs = [("fp32_ref", None, moe_ref(mw, xs), xs)]
        else:
            # the stored experts: every row's top 12 by golden logits (covers the router's boundary choices)
            ids_stored = sorted(set(torch.topk(gref["router_logits"], 12, -1).indices.reshape(-1).tolist()))
            sl = lambda d, s: {k: v[s : s + 1] for k, v in d.items()}  # noqa: E731
            if B == 1:
                refs = [(f"step{s}", sl(gref, s), sl(ref8, s), gx[s : s + 1]) for s in range(8)]
            else:
                refs = [("8users", gref, ref8, gx)]
        b, prog, m, sink, res, set_x = build(
            mesh, mw, B, ids_stored=ids_stored, wdtype=wdtype, n_router=n_router, tiny=tiny
        )
        per = []
        for tag, gr, rf, x in refs:
            set_x(x)
            ts = []
            for it in range(iters + 1):  # the first launch of a program is a warm-up (chips start far apart)
                prog.run()
                ttnn.synchronize_device(mesh)
                if it:
                    ts.append(timing(b, prog, m, sink, mhz))
            dev = readback(m, res, B)
            same = all(torch.equal(dev[0][k], dev[c][k]) for c in (1, 2, 3) for k in ("ids", "wts", "sg", "y"))
            err = compare(dev[0], gr if gr is not None else rf)  # vs the goldens (B 1 / 8) or the fp32 reference
            n_union = m.experts.n_union(dev[0]["ids"])
            # device model: the same top-k through the quantized weights, summed over chips, vs the device output
            xb = x.bfloat16().float()
            model = sum(m.experts.reference(xb, dev[0]["ids"], dev[0]["wts"], dev[0]["sg"], c) for c in range(4))
            err["y_pcc_vs_devmodel"] = pcc(dev[0]["y"], model)
            if gr is not None:
                err["y_pcc_vs_fp32ref"] = compare(dev[0], rf)["y_pcc"]
            # per stage: median over launches and chips; the all-reduce on the LAST chip to finish its experts (the
            # others wait for it: their own experts-end -> result includes the launch skew between chips)
            med = {k: statistics.median(t[c][k] for t in ts for c in range(4)) for k in ts[0][0]}
            med["ar"] = statistics.median(min(t[c]["ar"] for c in range(4)) for t in ts)
            med["x_to_out"] = statistics.median(min(t[c]["x_to_out"] for c in range(4)) for t in ts)
            per.append(dict(tag=tag, chips_identical=same, n_union=n_union, err=err, us=med))
            print(f"L{layer} B{B} {tag}: identical {same} union {n_union} | " +
                  " ".join(f"{k} {v:.5f}" if isinstance(v, float) else f"{k} {v}" for k, v in err.items()) +
                  " | us " + " ".join(f"{k} {v:.1f}" for k, v in med.items()), flush=True)  # fmt: skip
        tb = m.experts.tb
        rb = m.router.dram_bytes
        nu = statistics.median(p["n_union"] for p in per)
        xb = nu * 96 * 8 * tb
        summary = dict(layer=layer, B=B, wdtype=wdtype, n_router=len(m.cores), parts=m.select.P, router_bytes=rb, router_floor_us=rb / 512e3,
                       xp_bytes_median=xb, xp_floor_us=xb / 512e3,
                       us={k: statistics.median(p["us"][k] for p in per) for k in per[0]["us"]},
                       xp_stream_gbps=statistics.median(p["n_union"] * 96 * 8 * tb / p["us"]["stream"] / 1e3
                                                        for p in per),
                       cases=per)  # fmt: skip
        print(f"SUMMARY L{layer} B{B}: router {summary['us']['router']:.1f} us (floor {rb / 512e3:.1f}), select "
              f"{summary['us']['select']:.1f}, topk {summary['us']['topk']:.1f}, experts {summary['us']['experts']:.1f} "
              f"(stream {summary['us']['stream']:.1f}, floor {xb / 512e3:.1f} for {nu:.0f} experts, "
              f"{summary['xp_stream_gbps']:.0f} GB/s), all-reduce {summary['us']['ar']:.1f}; x->out "
              f"{summary['us']['x_to_out']:.1f} us", flush=True)  # fmt: skip
        results.append(summary)
        del b, prog, m, sink, res
        gc.collect()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 3])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--wdtype", default="bf8")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--mhz", type=float, default=1350.0)
    ap.add_argument("--json", default=None)
    ap.add_argument(
        "--n-router", type=int, default=None, help="router cores (2 workers each; default 8 / 16 for B > 8)"
    )
    ap.add_argument("--tiny", action="store_true", help="tiny [TR, 32] activation tiles")
    a = ap.parse_args()
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    mesh = open_mesh("torus")
    out = []
    try:
        for layer in a.layers:
            out += run(
                mesh, layer, a.batches, wdtype=a.wdtype, mhz=a.mhz, iters=a.iters, n_router=a.n_router, tiny=a.tiny
            )
            gc.collect()
    finally:
        close_mesh(mesh)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
