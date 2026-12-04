# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Gated-residual stages (tt/mk/gr_stage.py) in one builder program vs the fp32 per-layer goldens:
GR read (attention hyper-connection of layer L) -> x, then GR write with y = the golden block output (gdn.y, a DRAM
stub for the all-reduce) -> stream_mid. Per step t: r <- golden stream_in[t].
  tools/devjob.sh gr_test 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_gr.py [--layer 0] [--B 1 4]
"""

import argparse
import gc
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import (
    GrStream,
    GrWeights,
    add_gr_read,
    add_gr_write,
    gr_reference,
)

GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
PRODUCER = (4, 4)


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain


def fmt(name, m):
    return f"{name}: max|err| {m[0]:.4g} pcc {m[1]:.7f} gain {m[2]:.5f}"


def worker_cores(b, exclude=()):
    used = set(b.rect_cores) | {c for cs in b.roles.values() for c in cs} | set(exclude)
    gx, gy = b.grid
    return [(x, y) for x in range(gx) for y in range(gy) if (x, y) not in used]


def y_tensor(mesh, y, tr):
    yp = torch.zeros(1, 1, tr, 2048)
    yp[0, 0, : y.shape[0]] = y
    return ttnn.from_torch(yp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([tr, TILE]), device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def run(args):
    ck = Checkpoint()
    gold = torch.load(f"{GOLD}/layer_{args.layer:02d}.pt")
    w = GrWeights.from_checkpoint(ck, f"layers.{args.layer}.attn_hyper_connection.")
    # host check of the reference transcription
    n, m, x, c = gr_reference(gold["stream_in"], w)
    print("host ref vs golden:", fmt("x", metrics(x, gold["attn_gr.x"])), "|", fmt("c", metrics(c, gold["attn_gr.c"])))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    ok = True
    try:
        for B in args.B:
            b = MkBuilder(mesh, batch=B, probe=True)
            tr = b.tr
            stream = GrStream(mesh, B, worker_cores(b, [PRODUCER]))
            rd = add_gr_read(b, "attn", stream, w, PRODUCER, wdtype=args.wdtype, debug=args.debug)
            ydev = y_tensor(mesh, torch.zeros(B, 2048), tr)
            add_gr_write(b, rd, y=ydev)
            prog = b.build()
            worst = dict(x=1.0, mid=1.0, xg=0.0, mg=0.0)
            for t in range(args.steps):
                rep = lambda v: v[t : t + 1].expand(B, -1)  # noqa: E731
                stream.set(rep(gold["stream_in"]))
                hy = ttnn.from_torch(y_tensor_host(rep(gold["gdn.y"]), tr), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     tile=ttnn.Tile([tr, TILE]), mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(hy, ydev)
                if args.debug and t == 0:
                    back = stream.get(0)
                    print("DEBUG set/get round trip:", fmt("r", metrics(back, rep(gold["stream_in"]))), flush=True)
                prog.run()
                if args.debug and t == 0:
                    debug(rd, gold, w, B, tr)
                xd = ttnn.to_torch(ttnn.get_device_tensors(rd.xbuf)[0]).float()[:B]
                mx = metrics(xd, rep(gold["attn_gr.x"]))
                # the write used y rounded to bf16: compare with the golden mid and with r + c * bf16(y)
                mid = stream.get(0)
                mm = metrics(mid, rep(gold["stream_mid"]))
                yb = rep(gold["gdn.y"]).bfloat16().float()
                mid_b = rep(gold["stream_in"]) + (yb[:, None, :] * rep(gold["attn_gr.c"])[:, :, None]).reshape(B, -1)
                mb = metrics(mid, mid_b)
                floor = metrics(mid_b, rep(gold["stream_mid"]))  # bf16(y) alone
                chips = max(metrics(stream.get(cc), mid)[0] for cc in range(1, 4))
                print(f"B={B} step {t}: {fmt('x', mx)} | {fmt('stream_mid', mm)} | vs r + c bf16(y): max|err| "
                      f"{mb[0]:.3g} | bf16(y) floor: {fmt('mid', floor)} | chips differ by {chips:.3g}", flush=True)  # fmt: skip
                nz = lambda v: v if v == v else -1.0  # noqa: E731 (nan -> fail)
                worst["x"], worst["mid"] = min(worst["x"], nz(mx[1])), min(worst["mid"], nz(mm[1]))
                worst["xg"], worst["mg"] = max(worst["xg"], abs(mx[2] - 1)), max(worst["mg"], abs(mm[2] - 1))
            # stream_mid: y arrives in bf16 (the all-reduce) and c comes from a bf16 matvec of bf16 n -> ~1e-3 gain
            good = worst["x"] > 0.999 and worst["mid"] > 0.99999 and worst["xg"] < 5e-3 and worst["mg"] < 3e-3
            print(f"B={B}: worst x pcc {worst['x']:.6f} |gain-1| {worst['xg']:.2e}; stream_mid pcc {worst['mid']:.8f} "
                  f"|gain-1| {worst['mg']:.2e} -> {'PASS' if good else 'FAIL'}", flush=True)  # fmt: skip
            ok &= good
            spans(prog, rd)
            del prog, b, stream, rd, ydev
            gc.collect()
    finally:
        ttnn.close_mesh_device(mesh)
    return ok


def debug(rd, gold, w, B, tr):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import NG, NT, _up_perm

    rin = gold["stream_in"][0:1].expand(B, -1)
    n, m, x, c = gr_reference(rin, w)
    dev = lambda tt: ttnn.to_torch(ttnn.get_device_tensors(tt)[0]).float()  # noqa: E731
    nd = dev(rd.nbuf)[:B]
    print("DEBUG", fmt("n", metrics(nd, n)), flush=True)
    d_ref = torch.cat([nd @ w.down.T, nd @ w.inject.T], 1)
    dd = dev(rd.dbuf).reshape(NG, tr, 288)[:, :B, :260]
    print("DEBUG", fmt("d core0", metrics(dd[0], d_ref)), "| cores differ", (dd - dd[0]).abs().max().item(), flush=True)
    h_ref = torch.nn.functional.silu(d_ref[:, :256] / 4)
    print("DEBUG", fmt("h", metrics(dev(rd.hbuf)[:B], h_ref)), flush=True)
    u_ref = (dev(rd.hbuf)[:B] @ w.up.T)[:, _up_perm()]
    ud = dev(rd.ubuf).reshape(NG, tr, NT * 32)[:, :B].permute(1, 0, 2).reshape(B, -1)
    print("DEBUG", fmt("u (core-major)", metrics(ud, u_ref)), flush=True)
    print("DEBUG", fmt("x", metrics(dev(rd.xbuf)[:B], x)), flush=True)
    # norm intermediates of core 0: PT (packed: branch v at face 2 (r/16) + v/2, parity v%2), rs packed, rs_b0, n[b0,t0]
    dd = dev(rd.dbg).reshape(NG, 8, 32, 32)[0]
    rr = rin[0].reshape(4, 2048)
    ss_core0 = (rr[:, :128] ** 2).sum(1)
    print("DEBUG PT row0 cols 0,1,16,17", [dd[0, 0, c].item() for c in (0, 1, 16, 17)], "ref", ss_core0.tolist())
    rs = torch.rsqrt((rr**2).mean(1) + 1e-6)
    print("DEBUG rs row0 cols 0,1,16,17", [dd[1, 0, c].item() for c in (0, 1, 16, 17)], "ref", rs.tolist())
    print("DEBUG rs_b0 row0[:4]", dd[2, 0, :4].tolist(), "ref", rs[0].item())
    print("DEBUG n[b0,t0] row0[:4]", dd[3, 0, :4].tolist(), "ref", n[0, :4].tolist())


def y_tensor_host(y, tr):
    yp = torch.zeros(1, 1, tr, 2048)
    yp[0, 0, : y.shape[0]] = y
    return yp


def spans(prog, rd, aiclk=1350.0):
    """stage end times (µs after the GR norm's start mark ... approximated by the earliest mark), chip 0"""
    m = prog.marks()[0]
    t0 = min(int(v[:96][v[:96] > 0].min()) for v in m.values() if (v[:96] > 0).any())  # word 127 = NoC id
    out = []
    for s in prog.b.stages:
        ends = [int(v[o + s.index]) for v in m.values() for o in (0, 32, 64) if int(v[o + s.index]) > 0]
        if ends:
            out.append(f"{s.name}:{(max(ends) - t0) / aiclk:.1f}")
    print("SPANS (stage end, µs from first mark):", " ".join(out), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--B", type=int, nargs="+", default=[1, 4])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--wdtype", default="bf16")
    p.add_argument("--debug", action="store_true")
    ok = run(p.parse_args())
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
