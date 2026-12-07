# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The attention half of a GDN layer as ONE fused program per chip (1x4 mesh, fabric torus):
  GR read (attn hyper-connection) -> in_proj -> GDN -> out_proj (FarMatvec) -> fabric all-reduce -> GR write
vs the fp32 per-layer goldens (decode_P200_T8): r <- stream_in[t] each step, GDN state from cache_after_prefill and
carried on device over the 8 steps. B users = the golden user replicated. Per step and stage: PCC, max abs, gain
(x, GDN gated-norm output per chip, all-reduced y, stream_mid; state at the end); stage end times from probe marks.
  tools/devjob.sh gdn_layer 1200 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_gdn_layer.py --layer 0 2 --B 1 4
"""

import argparse
import gc
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_gr import GOLD, fmt, metrics, worker_cores
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES, ArOut, FabricAllReduceStage, FarMatvec
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnMk, GdnStage, floor_us
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, GrWeights, add_gr_read, add_gr_write
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

PRODUCER = (4, 4)
AICLK = 1350.0


def chip_weights(ck, L):
    p = f"layers.{L}.linear_attn."
    qkv, z = ck.text(p + "in_proj_qkv.weight"), ck.text(p + "in_proj_z.weight")
    a, bb, o = ck.text(p + "in_proj_a.weight"), ck.text(p + "in_proj_b.weight"), ck.text(p + "out_proj.weight")
    w_in, w_out = [], []
    for c in range(4):
        rows = torch.cat([qkv[512 * c : 512 * c + 512], qkv[2048 + 512 * c : 2048 + 512 * c + 512],
                          qkv[4096 + 1024 * c : 4096 + 1024 * c + 1024], z[1024 * c : 1024 * c + 1024],
                          a[8 * c : 8 * c + 8], bb[8 * c : 8 * c + 8]])  # fmt: skip
        w_in.append(rows.T.contiguous())  # [2048, 3088]
        w_out.append(o[:, 1024 * c : 1024 * c + 1024].T.contiguous())  # [1024, 2048]
    layer = {n: ck.text(p + n) for n in ("conv1d.weight", "A_log", "dt_bias", "norm.weight")}
    return w_in, w_out, [R.chip_slice(layer, c) for c in range(4)], layer


def chip_channels(c):
    return torch.cat([torch.arange(512 * c, 512 * c + 512), torch.arange(2048 + 512 * c, 2048 + 512 * c + 512),
                      torch.arange(4096 + 1024 * c, 4096 + 1024 * c + 1024)])  # fmt: skip


def unpack_ar(buf: torch.Tensor, B: int) -> torch.Tensor:
    """packed all-reduce result (bf16 bytes, tile n at n V) -> [B, 2048]"""
    raw = buf.flatten().view(torch.uint8) if buf.dtype != torch.uint8 else buf.flatten()
    if B <= 16:
        v = raw[: 64 * 64 * B].view(torch.bfloat16).float().reshape(64, 2, B, 16)  # tile, face, row, col
        return v.permute(2, 0, 1, 3).reshape(B, 2048)
    v = raw[: 64 * 2048].view(torch.bfloat16).float().reshape(64, 4, 16, 16)  # tile, face, r, c
    t = torch.zeros(32, 2048)
    for n in range(64):
        for f in range(4):
            t[(f // 2) * 16 : (f // 2) * 16 + 16, n * 32 + (f % 2) * 16 : n * 32 + (f % 2) * 16 + 16] = v[n, f]
    return t[:B]


def gated_norm_ref(core, z, norm_w, eps=1e-6):
    """golden core_out [S, 4096], z [S, 4096] -> the gated RMSNorm output [S, 4096] (out_proj input)"""
    hs = core.reshape(-1, 128)
    hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + eps) * norm_w
    return (hs * torch.sigmoid(z.reshape(-1, 128))).reshape(core.shape)


def build(mesh, ck, L, B, gold, wdtype, fid=None):
    b = MkBuilder(mesh, batch=B, probe=True)
    tr = b.tr
    w_in, w_out, params, layer = chip_weights(ck, L)
    lanes = [tuple(l) for l in DEFAULT_LANES]
    workers = worker_cores(b, [PRODUCER] + lanes)
    stream = GrStream(mesh, B, workers[:16])
    wgr = GrWeights.from_checkpoint(ck, f"layers.{L}.attn_hyper_connection.")
    rd = add_gr_read(b, "attn", stream, wgr, fidelity="hifi4")
    in_buf = b.l1_sharded([PRODUCER], [tr, 97 * TILE], "bf16", tile_rows=tr)
    out_buf = b.l1_sharded([PRODUCER], [tr, 1024], "bf16", tile_rows=tr)
    o_in = OutL1([PRODUCER], in_buf, "gdn_in")
    mv_in = b.add(Matvec("in_proj", w_in, rd.xfeed, wdtype=wdtype, out=o_in, fidelity=fid))
    gdn = GdnStage(mesh, params)
    cache = torch.load(f"{GOLD}/cache_after_prefill/layer_{L:02d}.pt")
    conv = torch.stack([cache["gdn.conv_state"][chip_channels(c), 1:4] for c in range(4)])  # [4, 2048, 3]
    S = torch.stack([cache["gdn.rec_state"][8 * c : 8 * c + 8] for c in range(4)])  # [4, 8, 128, 128]
    rec_t, s_t = gdn.make_state(conv[:, None].expand(-1, B, -1, -1).contiguous(),
                                S[:, None].expand(-1, B, -1, -1, -1).contiguous())  # fmt: skip
    st = b.add(GdnMk(gdn, workers[16:], rec_t=rec_t, s_t=s_t, in_buf=in_buf, in_core=PRODUCER, in_key="gdn_in",
                     in_target=o_in.targets[PRODUCER], out_buf=out_buf, out_core=PRODUCER, out_key="gdn_out"))  # fmt: skip
    xo = b.add(XFeed("o", PRODUCER, 1024, buf=out_buf, in_key="gdn_out", in_target=st.out_target))
    brows = B if B <= 16 else 32
    vbytes = 64 * brows if brows < 32 else 2048
    ybuf = b.l1_sharded(stream.cores, [1, 64 * vbytes // 4], "u32")
    ar = FabricAllReduceStage("ar", ArOut(list(stream.cores), ybuf, sem_key="gr_y"))
    mv_out = b.add(FarMatvec("out_proj", w_out, xo, ar, wdtype=wdtype, fidelity=fid))
    b.add(ar)
    add_gr_write(b, rd, ar_out=ar.out)
    prog = b.build()
    return prog, dict(stream=stream, rd=rd, in_buf=in_buf, out_buf=out_buf, gdn=gdn, rec_t=rec_t, s_t=s_t, st=st,
                      ybuf=ybuf, params=params, layer=layer, mv_in=mv_in, mv_out=mv_out, ar=ar)  # fmt: skip


def spans(prog, T, B):
    """per stage: end (max over cores of its marks), µs from the GR norm's first mark; chip 0"""
    m = prog.marks()[0]
    st_list = prog.b.stages
    t0 = None
    rows = []
    for s in st_list:
        ends = [int(v[o + s.index]) for v in m.values() for o in (0, 32, 64) if int(v[o + s.index]) > 0]
        if not ends:
            continue
        e = max(ends)
        t0 = min(ends) if t0 is None else t0
        rows.append((s.name, e))
    prev = t0
    out = []
    for n, e in rows:
        out.append(f"{n} {(e - t0) / AICLK:.1f} (+{(e - prev) / AICLK:.1f})")
        prev = max(prev, e)
    print(f"SPANS B={B} (stage end µs from the first GR mark (+ after the previous end)): " + "; ".join(out),
          flush=True)  # fmt: skip


def run(args):
    ck = Checkpoint()
    mesh = open_mesh("torus")
    ok = True
    try:
        for L in args.layer:
            gold = torch.load(f"{GOLD}/layer_{L:02d}.pt")
            for B in args.B:
                prog, T = build(mesh, ck, L, B, gold, args.wdtype, args.fidelity)
                stream, rd = T["stream"], T["rd"]
                worst = {}

                def acc(k, mtr):
                    w = worst.setdefault(k, [0.0, 1.0, 0.0])
                    w[0], w[1], w[2] = (
                        max(w[0], mtr[0]),
                        min(w[1], mtr[1] if mtr[1] == mtr[1] else -1.0),
                        max(w[2], abs(mtr[2] - 1)),
                    )
                    return mtr

                for t in range(args.steps):
                    rep = lambda v: v[t : t + 1].expand(B, *v.shape[1:])  # noqa: E731
                    stream.set(rep(gold["stream_in"]))
                    prog.run()
                    # x: in the readers' landing buffer; the o feed (K 1024) overwrote columns 0..1023 since
                    land = ttnn.to_torch(ttnn.get_device_tensors(prog.b.state["x"]["land"])[0]).float()
                    mx = acc("x", metrics(land[:B, 1024:2048], rep(gold["attn_gr.x"])[:, 1024:]))
                    on_ref = gated_norm_ref(gold["gdn.core_out"][t : t + 1], gold["gdn.z"][t : t + 1],
                                            T["layer"]["norm.weight"])  # fmt: skip
                    mo = None
                    for c in range(4):
                        od = ttnn.to_torch(ttnn.get_device_tensors(T["out_buf"])[c]).float()[:B]
                        mo = acc("gdn_out", metrics(od, on_ref[:, 1024 * c : 1024 * c + 1024].expand(B, -1)))
                    yd = unpack_ar(ttnn.to_torch(ttnn.get_device_tensors(T["ybuf"])[0]), B)
                    my = acc("y", metrics(yd, rep(gold["gdn.y"])))
                    mid = stream.get(0)
                    mm = acc("stream_mid", metrics(mid, rep(gold["stream_mid"])))
                    dm = max((stream.get(c) - mid).abs().max().item() for c in range(1, 4))
                    print(f"L{L} B={B} t={t}: {fmt('x', mx)} | {fmt('gdn_out', mo)} | {fmt('y', my)} | "
                          f"{fmt('stream_mid', mm)} | chips differ {dm:.3g}", flush=True)  # fmt: skip
                for c in range(4):
                    _, S_d = T["gdn"].read_state(T["rec_t"], T["s_t"], B, dev=c)
                    acc("state", metrics(S_d[0], gold["gdn.rec_after"][args.steps - 1, 8 * c : 8 * c + 8]))
                for k, v in worst.items():
                    print(f"L{L} B={B} WORST {k}: max|err| {v[0]:.4g} pcc {v[1]:.7f} |gain-1| {v[2]:.2e}", flush=True)
                good = worst["stream_mid"][1] > 0.99999 and worst["y"][1] > 0.999 and worst["x"][1] > 0.999
                print(f"L{L} B={B}: {'PASS' if good else 'FAIL'}", flush=True)
                ok &= good
                spans(prog, T, B)
                print(f"FLOOR B={B}: GDN state {floor_us(B)['dram_us']:.2f} us", flush=True)
                del prog, T, stream, rd
                gc.collect()
    finally:
        close_mesh(mesh)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, nargs="+", default=[0, 2])
    p.add_argument("--B", type=int, nargs="+", default=[1, 4])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--wdtype", default="bf16")
    p.add_argument("--fidelity", default=None, help="in_proj / out_proj math fidelity (default: matvec DEFAULT_FID)")
    ok = run(p.parse_args())
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
