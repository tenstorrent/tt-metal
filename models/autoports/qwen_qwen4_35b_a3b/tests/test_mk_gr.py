# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Gated-residual stages (tt/mk/gr_stage.py) in one builder program vs the fp32 per-layer goldens:
GR read (attention hyper-connection of layer L) -> x, then GR write with y = the golden block output (gdn.y, an L1
stub for the all-reduce) -> stream_mid. Per step t: r <- golden stream_in[t]. --chain N: N read -> write pairs on the
same stream (reads after the first find their weights prefetched: the steady-state latency); checked vs the host.
  tools/devjob.sh gr_test 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_gr.py [--layer 0] [--B 1 4]
"""

import argparse
import gc
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import (
    GrStream,
    GrWeights,
    _mat_to_stream,
    add_gr_read,
    add_gr_write,
    gr_reference,
    y_packed,
)

GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
AICLK = 1350.0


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


def x_landed(b, B, k=2048):
    """the x landing buffer of the first reader rectangle core: [B, k] (the last epoch written there)"""
    t = ttnn.to_torch(ttnn.get_device_tensors(b.state["x"]["land"])[0]).float()
    return t[:B, :k], t


def set_y(mesh, ybuf, y, ng):
    h = ttnn.from_torch(y_packed(y).expand(ng, -1).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    ttnn.copy_host_to_device_tensor(h, ybuf)


def spans(prog, b, label=""):
    """stage ends (µs after the kernels' start, max over cores and RISCs), chip 0"""
    m = prog.marks()[0]
    starts = [int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0]
    t0 = min(starts)
    out, ends = [], {}
    for s in b.stages:
        e = [int(v[o + s.index]) for v in m.values() for o in (0, 32, 64) if int(v[o + s.index]) > 0]
        if e:
            ends[s.name] = (max(e) - t0) / AICLK
            out.append(f"{s.name}:{ends[s.name]:.1f}")
    print(f"SPANS{label} (stage end, µs from kernel start):", " ".join(out), flush=True)
    sub = []
    for w in range(20, 32):
        for ri, rn in ((0, "br"), (1, "nc"), (2, "tr")):
            vals = [int(v[32 * ri + w]) for v in m.values() if int(v[32 * ri + w]) > 0]
            if vals:
                sub.append(f"{w}{rn}:{(min(vals) - t0) / AICLK:.1f}-{(max(vals) - t0) / AICLK:.1f}")
    print(f"SUBMARKS{label} (word risc: min-max over cores, µs):", " ".join(sub), flush=True)
    return ends


def run(args):
    ck = Checkpoint()
    gold = torch.load(f"{GOLD}/layer_{args.layer:02d}.pt")
    w = GrWeights.from_checkpoint(ck, f"layers.{args.layer}.attn_hyper_connection.")
    n, m, x, c = gr_reference(gold["stream_in"], w)
    print("host ref vs golden:", fmt("x", metrics(x, gold["attn_gr.x"])), "|", fmt("c", metrics(c, gold["attn_gr.c"])))
    if args.sharded:  # the branch-sharded GR all-reduces over the fabric
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import open_mesh

        mesh = open_mesh()
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    ok = True
    try:
        for B in args.B:
            b = MkBuilder(mesh, batch=B, probe=True, tiny=args.tiny, ring_kb=args.ring_kb)
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES

            stream = GrStream(mesh, B, worker_cores(b, exclude=DEFAULT_LANES), sharded=args.sharded)
            ybuf = b.l1_sharded(stream.cores, [1, 64 * 16 * B], "u32")
            rds = []
            for i in range(args.chain):
                wait = (("gr_test_wait",), 0) if args.wait else None  # compiles / runs the wait gate (target 0)
                rd = add_gr_read(b, f"g{i}", stream, w, wdtype=args.wdtype, debug=args.debug and i == 0, wait=wait)
                add_gr_write(b, rd, y=ybuf)
                rds.append(rd)
            prog = b.build()
            worst = dict(x=1.0, mid=1.0, xg=0.0, mg=0.0)
            nz = lambda v: v if v == v else -1.0  # noqa: E731 (nan -> fail)
            for t in range(args.steps):
                rep = lambda v: v[t : t + 1].expand(B, -1)  # noqa: E731
                r0, y = rep(gold["stream_in"]), rep(gold["gdn.y"])
                stream.set(r0)
                set_y(mesh, ybuf, y, stream.lay.NG)
                if args.debug and t == 0:
                    print("DEBUG set/get round trip:", fmt("r", metrics(stream.get(0), r0)), flush=True)
                prog.run()
                yb = y.bfloat16().float()
                rr = r0.clone()
                for i in range(args.chain):  # host: the chain on the device's inputs (y rounded to bf16)
                    _, _, xi, ci = gr_reference(rr, w)
                    rr = rr + (yb[:, None, :] * ci[:, :, None]).reshape(B, -1)
                xd, _ = x_landed(b, B)
                mid = stream.get(0)
                if args.sharded:  # x on every chip's readers must be identical
                    xs = [ttnn.to_torch(t).float()[:B, :2048] for t in ttnn.get_device_tensors(b.state["x"]["land"])]
                    chips = max((xx - xs[0]).abs().max().item() for xx in xs[1:])
                else:
                    chips = max(metrics(stream.get(cc), mid)[0] for cc in range(1, 4))
                if args.chain == 1:
                    mx = metrics(xd, rep(gold["attn_gr.x"]))
                    mm = metrics(mid, rep(gold["stream_mid"]))
                    floor = metrics(rr, rep(gold["stream_mid"]))  # bf16(y) alone
                    extra = f"bf16(y) floor: {fmt('mid', floor)}"
                else:
                    mx, mm = metrics(xd, xi), metrics(mid, rr)
                    extra = f"(chain {args.chain}: vs the host chain)"
                print(f"B={B} step {t}: {fmt('x', mx)} | {fmt('stream_mid', mm)} | {extra} | chips differ by "
                      f"{chips:.3g}", flush=True)  # fmt: skip
                if args.debug and t == 0:
                    debug(b, rds[0], r0, w, B)
                worst["x"], worst["mid"] = min(worst["x"], nz(mx[1])), min(worst["mid"], nz(mm[1]))
                worst["xg"], worst["mg"] = max(worst["xg"], abs(mx[2] - 1)), max(worst["mg"], abs(mm[2] - 1))
            # stream_mid: y arrives in bf16 (the all-reduce) and c comes from a bf16 matvec of bf16 n -> ~1e-3 gain
            good = worst["x"] > 0.999 and worst["mid"] > 0.99999 and worst["xg"] < 5e-3 and worst["mg"] < 3e-3
            print(f"B={B}: worst x pcc {worst['x']:.6f} |gain-1| {worst['xg']:.2e}; stream_mid pcc {worst['mid']:.8f} "
                  f"|gain-1| {worst['mg']:.2e} -> {'PASS' if good else 'FAIL'}", flush=True)  # fmt: skip
            ok &= good
            ends = spans(prog, b, f" B={B}")
            if args.sharded:  # the all-reduce lanes per chip: end of each RISC's call (µs from the chip's kernel start)
                for chip, m in prog.marks().items():
                    t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)
                    out = []
                    for s in b.stages:
                        if s.name.endswith(("_ar1", "_ar2")):
                            e = [max(int(m[l][o + s.index]) for l in s.lanes) for o in (0, 32, 64)]
                            out.append(f"{s.name} br/nc/tr " + "/".join(f"{(x - t0) / AICLK:.1f}" for x in e))
                    print(f"LANES B={B} chip {chip}:", " | ".join(out), flush=True)
            prev = 0.0
            for i, rd in enumerate(rds):
                xr = ends.get(f"gr_x_{rd.name}", 0.0)
                print(
                    f"GR READ B={B} {rd.name}: r ready {prev:.1f} -> x ready {xr:.1f}: {xr - prev:.1f} µs", flush=True
                )
                prev = ends.get(f"gr_write_{rd.name}", 0.0)
            del prog, b, stream, rds, ybuf
            gc.collect()
    finally:
        ttnn.close_mesh_device(mesh)
    return ok


def plane(st, p):
    """values of DST plane p (lanes 0..31) of a [32, 32] page given as its flat stream"""
    out = []
    for lane in range(32):
        f, pp = p // 8, p % 8
        row, col = (pp // 2) * 4 + lane // 8, 2 * (lane % 8) + pp % 2
        out.append(st[256 * f + 16 * row + col].item())
    return out


def debug(b, rd, r0, w, B):
    lay = rd.stream.lay
    n, _, x, c = gr_reference(r0, w)
    dev = lambda tt: ttnn.to_torch(ttnn.get_device_tensors(tt)[0]).float()  # noqa: E731
    dd = _mat_to_stream(dev(rd.dbg)).reshape(lay.NG, 8, 1024)[0]  # core 0 dump: partials, S, n page 0
    rr = r0.reshape(B, 4, 2048)
    T = lay.T
    ss0 = (rr[0, :, : T * 32] ** 2).sum(-1)  # core 0, batch row 0
    p0 = plane(dd[0], 0)
    print("DEBUG partials plane 0 (lane 8g + b):", [round(v, 6) for v in p0], "ref per branch", ss0.tolist())
    rs = torch.rsqrt((rr[0] ** 2).mean(-1) + 1e-6)
    print("DEBUG S planes 0..3 lane 0:", [plane(dd[1], v)[0] for v in range(4)], "ref", rs.tolist())
    nf = lay.to_flat(n)[0, :1024]
    print("DEBUG", fmt("n page 0 (core 0)", metrics(dd[2], nf)), flush=True)
    _, land = x_landed(b, B)
    print("DEBUG", fmt("n branches 1-3 (x landing)", metrics(land[:B, 2048:8192], n[:, 2048:])), flush=True)
    tr = b.tr
    dl = dev(rd.dland)[:tr]  # core 0
    d_ref = torch.cat([n.bfloat16().float() @ w.down.T, n.bfloat16().float() @ w.inject.T], 1)
    print("DEBUG", fmt("d core 0", metrics(dl[:B, :260], d_ref)), flush=True)
    print("DEBUG", fmt("x", metrics(x_landed(b, B)[0], x)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--B", type=int, nargs="+", default=[1, 4])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--wdtype", default="bf16")
    p.add_argument("--chain", type=int, default=1)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--sharded", action="store_true", help="branch-sharded GR (GrStream(sharded=True))")
    p.add_argument("--ring-kb", type=int, default=400)  # B > 16: x_land [32, 8192] needs 512 KB next to the rings
    ok = run(p.parse_args())
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
