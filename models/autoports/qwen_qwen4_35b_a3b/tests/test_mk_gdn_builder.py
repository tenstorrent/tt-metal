# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN stage inside one fused builder program (tt/mk/builder.py) on the 1x4 mesh:
  x [B, 2048] -> in_proj Matvec (2048 x 3088, bf8, OutL1 -> L1 buffer on the producer core) -> GdnMk (polls the
  OutL1 semaphore; o rows -> out buffer on the producer, semaphore) -> XFeed of that buffer -> out_proj Matvec
  (1024 x 2048) -> DRAM.
Checks per chip and step (state carried on device and in the oracle): GDN output vs tt/mk/gdn_ref.py fed with the
device's own in_proj output (so the GDN check is exact up to the stage's precision), the out_proj result vs its
reference from the device GDN output; at the end the state. Real layer-0 GDN constants, random projections.
  tools/devjob.sh gdn_mk 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_gdn_builder.py [--B 1 4 32]
      [--steps 3] [--time]
"""

import argparse
import sys
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_gdn import metrics
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_matvec import PRODUCER, x_tensor
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import in_proj_perm
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnMk, GdnStage, floor_us, gdn_input
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed


def build(
    mesh,
    B,
    params,
    layer_seed=0,
    probe=False,
    tiny=False,
    inmode="bf16",
    gdn_cores=None,
    rect=False,
    inactive=(),
    holders=1,
):
    torch.manual_seed(layer_seed)
    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    tr = b.tr
    x = torch.randn(B, 2048).bfloat16().float()
    w_in = [torch.randn(2048, R.WIDTH) / 2048**0.5 * 1.5 for _ in range(b.chips)]
    w_out = [torch.randn(1024, 2048) / 1024**0.5 for _ in range(b.chips)]
    nt_in = -(-R.WIDTH // TILE)
    # inmode: bf16 / fp32 in_proj output tiles, or perm (fp32, columns permuted by gdn_layout.in_proj_perm)
    in_dt = "bf16" if inmode == "bf16" else "fp32"
    perm = in_proj_perm() if inmode == "perm" else None
    out_buf = b.l1_sharded([PRODUCER], [tr, 1024], "bf16", tile_rows=tr)
    xf = b.add(XFeed("x", PRODUCER, 2048, x_dram=x_tensor(mesh, x, tr)))
    workers = gdn_workers(b, gdn_cores, rect)
    if holders > 1:  # the in_proj output split over the first GDN cores (GdnMk IN_MODE 2)
        hold = workers[:holders]
        in_buf, o_in = gdn_input(b, hold, in_dt)
        hold = list(o_in.cores)  # the holders gdn_input used
    else:
        hold = [PRODUCER]
        in_buf = b.l1_sharded([PRODUCER], [tr, nt_in * TILE], in_dt, tile_rows=tr)
        o_in = OutL1([PRODUCER], in_buf, "gdn_in")
    w_mv = [w[:, perm] for w in w_in] if perm is not None else w_in
    mv_in = b.add(Matvec("in_proj", w_mv, xf, out=o_in, out_dtype=in_dt))
    gdn = GdnStage(mesh, params)
    gen = torch.Generator().manual_seed(1000 + B)
    conv = torch.randn(b.chips, B, R.CONV_CH, 3, generator=gen).bfloat16().float() * 2.0
    S = torch.randn(b.chips, B, R.NV, 128, 128, generator=gen) * 0.02
    rec_t, s_t = gdn.make_state(conv, S)
    pos_t = None
    if inactive:  # rows at position -1 keep their state / conv record
        pos = torch.zeros(1, 32, dtype=torch.int32)
        pos[0, list(inactive)] = -1
        pos_t = ttnn.from_torch(
            pos,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
    st = b.add(GdnMk(gdn, workers, rec_t=rec_t, s_t=s_t, in_buf=in_buf, in_core=hold, in_key="gdn_in",
                     in_target=o_in.targets[hold[0]], out_buf=out_buf, out_core=PRODUCER, out_key="gdn_out",
                     in_perm=perm is not None, pos_t=pos_t))  # fmt: skip
    xf2 = b.add(XFeed("o", PRODUCER, 1024, buf=out_buf, in_key="gdn_out", in_target=st.out_target))
    mv_out = b.add(Matvec("out_proj", w_out, xf2))
    prog = b.build()
    return prog, dict(x=x, mv_in=mv_in, mv_out=mv_out, st=st, gdn=gdn, in_buf=in_buf, out_buf=out_buf, rec_t=rec_t,
                      s_t=s_t, conv=conv, S=S, nt_in=nt_in, perm=perm)  # fmt: skip


def gdn_workers(b, gdn_cores=None, rect=False):
    """the GDN cores: outside the reader rectangles and other roles (capped at gdn_cores), + (rect) the rectangles'
    non-reader cores"""
    used = set(b.rect_cores) | {c for cs in b.roles.values() for c in cs}
    gx, gy = b.grid
    workers = [(x_, y_) for y_ in range(gy) for x_ in range(gx) if (x_, y_) not in used]
    if gdn_cores is not None:  # the layer's budget (outside the reader rectangles)
        workers = workers[:gdn_cores]
    if rect:  # + the reader rectangles' non-reader cores (idle while GDN runs: x feeds land there before / after)
        busy = set(b.readers.cores) | {c for cs in b.roles.values() for c in cs} | {PRODUCER}
        workers += [c for c in b.rect_cores if tuple(c) not in busy]
    return workers


def in_rows(t, chip, rows, cols):
    """the in_proj output rows from in_buf: one holder's shard [TR, P 32], or the holders' shards side by side"""
    full = ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float()
    tr, w = int(t.memory_config().shard_spec.shape[0]), full.shape[-1]
    h = full.shape[0] // tr
    return full.reshape(h, tr, w).permute(1, 0, 2).reshape(tr, h * w)[:rows, :cols]


def shard(t, chip, rows, cols):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float().reshape(-1, t.shape[-1])[:rows, :cols]


def spans(prog, T, B, aiclk_mhz=1350.0):
    """stage ends from the probe marks (NCRISC words 32 + stage index; µs from the in_proj end, chip 0)"""
    m = prog.marks()[0]
    b = prog.b
    st, mv_in, mv_out = T["st"], T["mv_in"], T["mv_out"]
    rd = b.readers.cores
    in_end = max(int(m[c][32 + mv_in.index]) for c in rd)
    g_end = [int(m[c][32 + st.index]) for c in st.cores]
    out_end = max(int(m[c][32 + mv_out.index]) for c in rd)
    us = lambda t: (t - in_end) / aiclk_mhz  # noqa: E731
    print(f"SPAN B={B}: from in_proj end: GDN writers done {us(min(g_end)):.1f}..{us(max(g_end)):.1f} us, out_proj "
          f"done {us(out_end):.1f} us (GDN floor {floor_us(B)['dram_us']:.2f} us DRAM)", flush=True)  # fmt: skip
    ph = []  # the first item's phases per GDN core (gdn.hpp builder-probe marks), min..max over the cores
    for nm, risc, i in (("in", "br", 104), ("scat", "br", 105), ("st", "br", 106), ("W1", "tr", 108), ("W25", "tr", 109),
                        ("W6", "tr", 110), ("wr", "nc", 112)):  # fmt: skip
        v = [int(m[c][prog.mark_word(risc, i)]) for c in st.cores]
        v = [us(t) for t in v if t and abs(t - in_end) < 1 << 28]
        ph.append(f"{nm} {min(v):.1f}..{max(v):.1f}" if v else f"{nm} -")
    print(f"PHASES B={B} (us from the in_proj end, first item, over GDN cores): {', '.join(ph)}", flush=True)


def run(args):
    ck = Checkpoint()
    layer = {n: ck.text(f"layers.{args.layer}.linear_attn.{n}")
             for n in ("conv1d.weight", "A_log", "dt_bias", "norm.weight")}  # fmt: skip
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    ok = True
    try:
        params = [R.chip_slice(layer, c) for c in range(4)]
        for B in args.B:
            prog, T = build(mesh, B, params, probe=args.time, tiny=args.tiny, inmode=args.inmode,
                            gdn_cores=args.gdn_cores, rect=args.rect, inactive=args.inactive, holders=args.holders)  # fmt: skip
            act = [r for r in range(B) if r not in args.inactive]
            inv = torch.argsort(T["perm"]) if T["perm"] is not None else None
            st = T["st"]
            print(f"B={B}: GDN on {st.n} cores, split {st.sp}, tile rows {prog.b.tr}", flush=True)
            conv_r = [T["conv"][c].clone() for c in range(4)]
            S_r = [T["S"][c].clone() for c in range(4)]
            worst = dict(err=0.0, pcc=1.0, gain=0.0, opcc=1.0)
            for t in range(args.steps):
                prog.run()
                for c in range(4):
                    raw = in_rows(T["in_buf"], c, B, R.WIDTH)
                    xin = raw[:, inv] if inv is not None else raw
                    o_dev = shard(T["out_buf"], c, B, 1024)
                    c0, s0 = conv_r[c].clone(), S_r[c].clone()
                    o_ref, conv_r[c], S_r[c], _ = R.gdn_decode_ref(xin, conv_r[c], S_r[c], **params[c])
                    for r in args.inactive:  # inactive rows: state and conv record unchanged
                        if r < B:
                            conv_r[c][r], S_r[c][r] = c0[r], s0[r]
                    assert torch.isfinite(o_dev).all(), "GDN output not finite"
                    err, pcc, gain, _ = metrics(o_dev[act], o_ref[act])
                    y = T["mv_out"].result(c, B)
                    _, opcc, _, _ = metrics(y, T["mv_out"].reference(o_dev, c))
                    _, ipcc, _, _ = metrics(raw, T["mv_in"].reference(T["x"], c)[:, : R.WIDTH])
                    worst["err"] = max(worst["err"], err)
                    worst["pcc"] = min(worst["pcc"], pcc)
                    worst["gain"] = max(worst["gain"], abs(gain - 1))
                    worst["opcc"] = min(worst["opcc"], opcc, ipcc)
                    if c in (0, 3):
                        print(f"B={B} step {t} chip {c}: gdn out max|err| {err:.4g} pcc {pcc:.6f} gain {gain:.5f}; "
                              f"in_proj pcc {ipcc:.6f} out_proj pcc {opcc:.6f}", flush=True)  # fmt: skip
            se = 0.0
            spcc = 1.0
            ce = 0.0
            for c in range(4):
                conv_d, S_d = T["gdn"].read_state(T["rec_t"], T["s_t"], B, dev=c)
                e, p, _, _ = metrics(S_d, S_r[c])
                se, spcc = max(se, e), min(spcc, p)
                ce = max(ce, (conv_d - conv_r[c]).abs().max().item())
            good = worst["pcc"] > 0.9995 and worst["gain"] < 2e-3 and worst["opcc"] > 0.999 and spcc > 0.99999 \
                and ce == 0.0  # fmt: skip
            print(f"B={B}: worst gdn max|err| {worst['err']:.4g} pcc {worst['pcc']:.6f} |gain-1| {worst['gain']:.2e}; "
                  f"matvec pcc {worst['opcc']:.6f}; state max|err| {se:.3g} pcc {spcc:.8f}; conv max|err| {ce:.3g} "
                  f"-> {'PASS' if good else 'FAIL'}", flush=True)  # fmt: skip
            ok &= good
            if args.time:
                for _ in range(3):
                    prog.run()
                ttnn.synchronize_device(mesh)
                n = 20
                t0 = time.perf_counter()
                for _ in range(n):
                    prog.run()
                ttnn.synchronize_device(mesh)
                spans(prog, T, B)
                print(f"TIME B={B}: whole program (in_proj + GDN + out_proj) {(time.perf_counter() - t0) / n * 1e6:.1f} "
                      f"us/launch (host loop, includes dispatch)", flush=True)  # fmt: skip
    finally:
        ttnn.close_mesh_device(mesh)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, nargs="+", default=[1, 4, 32])
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--time", action="store_true")
    p.add_argument("--tiny", action="store_true", help="tiny tiles (B 1: [1, 32] bf16 in_proj rows)")
    p.add_argument("--inactive", type=int, nargs="*", default=[], help="rows at position -1 (state must not change)")
    p.add_argument("--gdn-cores", type=int, default=None, help="cap the cores outside the reader rectangles")
    p.add_argument("--rect", action="store_true", help="+ the reader rectangles' non-reader cores")
    p.add_argument("--holders", type=int, default=1, help="in_proj output split over this many GDN cores (IN_MODE 2)")
    p.add_argument("--inmode", default="bf16", choices=["bf16", "fp32", "perm"], help="in_proj output format")
    args = p.parse_args()
    ok = run(args)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
