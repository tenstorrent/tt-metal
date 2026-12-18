"""Which operand bits the streamer's matvec multiplies at LoFi and HiFi2 (custom_mm / custom_mm_hifi2.h), and the
bias of a realistic matvec with BF16-checkpoint-like weights.

One streamer job, y[256] = W[256, 3072] x (B = 1, fp32 out), weights bf16 or bfp8:
  rows   0..63 : W = I on the first 64 columns, x[k] = 1 + (2k - 1)/128 -> y = x as SrcB holds it
  rows  64..191: W[n, 0] = 1 + (n - 64)/128, x[0] = 1              -> y = W as SrcA holds it
  rows 192..255: random N(0, 1) weights over all of K, x random rounded to 1+6 bits -> gain vs fp64
    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.probe_fidelity
"""
import os

import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import (
    KERNEL_DIR, NO_SEM, FusedProgram, Role, Variant, cb_addr, tile_bytes)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import (
    Dest, Job, Streamers, dram_bank_cores, gain, noc_xy, round_srcb)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    bfp8_roundtrip, l1_tensor, to_rtiles)

N, K = 256, 3072


def probe_inputs():
    torch.manual_seed(3)
    W = torch.zeros(N, K)
    x = round_srcb(torch.randn(1, K))
    x[0, 0] = 1.0
    for k in range(1, 64):
        x[0, k] = 1 + (2 * k - 1) / 128
    for n in range(64):
        W[n, n] = 1.0
    for j in range(128):
        W[64 + j, 0] = 1 + j / 128
    W[192:] = torch.randn(64, K).bfloat16().float()
    return W, x


def run(mesh, W, x, wdtype, hifi):
    R, RT = 1, 1
    prog = FusedProgram(mesh, f"probe_{'bf16' if wdtype == ttnn.bfloat16 else 'bfp8'}_{int(hifi)}")
    placement = dram_bank_cores(mesh, 1)
    S = len(placement)
    st = Streamers(prog, "p", placement, rows=R, row_tiles=RT, block_tiles=8, wdtype=wdtype)
    scores = st.cores
    grid = mesh.compute_with_storage_grid_size()
    used = {(c.x, c.y) for c in scores}
    free = [ttnn.CoreCoord(xx, yy) for yy in range(grid.y) for xx in range(grid.x) if (xx, yy) not in used]
    feeder, sink = free[0], free[1]
    allc = scores + [feeder, sink]
    xs, ys = [c.x for c in allc], [c.y for c in allc]
    box = [ttnn.CoreCoord(a, b) for b in range(min(ys), max(ys) + 1) for a in range(min(xs), max(xs) + 1)]
    bx0, by0 = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
    bx1, by1 = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
    kt = K // 32
    act = prog.cb("act", box, ttnn.bfloat16, kt, tile=(R, 32))
    out = prog.cb("out", scores, ttnn.float32, 4, tile=(R, 32))
    s_act = prog.sem("act", box)
    s_sink = prog.sem("sink", box)
    nt = (N // 32) // S
    tb_act, tb_out = tile_bytes(ttnn.bfloat16, R), tile_bytes(ttnn.float32, R)
    sink_t = l1_tensor(mesh, sink, ((N // 32) * R, 32), ttnn.float32)
    prog.io_tensors.append(sink_t)
    sx, sy = noc_xy(mesh, sink)
    TP = int(mesh.shape[1])
    st.add_job(Job("p", [W] * TP, act, s_act, 1, out, ct=1, hifi=hifi,
                   dests=lambda chip, ci, core: [Dest(0, sx, sy, sx, sy, sink_t.buffer_address() + ci * nt * tb_out,
                                                      s_sink, 1, 0, 0, nt, 0)]))
    st.build_weights()
    st.role()
    xin = to_rtiles(x.to(torch.bfloat16), R, RT).reshape(-1, 32)
    feed_t = l1_tensor(mesh, feeder, tuple(xin.shape), ttnn.bfloat16, xin)
    prog.io_tensors.append(feed_t)
    d = Dest(1, bx0, by0, bx1, by1, cb_addr(act), s_act, len(box), 1, 0, 0, kt * tb_act)
    prog.add_role(Role("feeder", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([feeder])],
                       per_core={"brisc": lambda chip, c: [1, NO_SEM, 0, feed_t.buffer_address(), RT, kt * tb_act, 1]
                                 + d.words(), "ncrisc": lambda chip, c: [0]}))
    prog.add_role(Role("sink", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([sink])],
                       per_core={"brisc": lambda chip, c: [0], "ncrisc": lambda chip, c: [1, s_sink, S]}))
    prog.run()
    ttnn.synchronize_device(mesh)
    flat = ttnn.to_torch(ttnn.get_device_tensors(sink_t)[0]).float().reshape(-1)
    # [R=1,32] fp32 tiles: face0 16 values then face1 16 values
    return flat.reshape(N // 32, 2, 16).reshape(N)


def variant_inputs(xmode):
    """8 row tiles of 32 rows, each a different random-weight pattern (see VARIANTS)."""
    torch.manual_seed(5)
    W = torch.zeros(N, K)
    r = lambda n=32, k=K: torch.randn(n, k).bfloat16().float()  # noqa: E731
    W[0:32] = r()
    W[32:64, 0:32] = r(32, 32)
    W[64:96, 0:256] = r(32, 256)
    W[96:128] = r().abs()
    t = r()
    W[128:160] = (t.view(torch.int32) & ~((1 << 19) - 1)).view(torch.float32)  # 1+4 mantissa bits (LoFi-exact)
    W[160:192] = r()
    W[192:224] = r() * (torch.arange(K) % 32 < 16).float()
    W[224:256] = r() * ((torch.arange(K) // 32) % 2 == 0).float()
    if xmode == "pm1":
        x = torch.sign(torch.randn(1, K))
    else:
        x = round_srcb(torch.randn(1, K))
    return W, x


VARIANTS = ["all K", "k-tile 0", "first k-block", "W>0", "W 1+4 bits", "all K (2)", "k-face 0 only", "even k-tiles"]


def main_variants(mesh):
    for xmode in ("rand", "pm1"):
        W, x = variant_inputs(xmode)
        for wdtype, mode in [(ttnn.bfloat16, "0"), (ttnn.bfloat16, "1"), (ttnn.bfloat16, "2"), (ttnn.bfloat8_b, "1")]:
            tag = f"{'bf16' if wdtype == ttnn.bfloat16 else 'bfp8'} {['LoFi', 'HiFi2', 'HiFi2pair'][int(mode)]} x={xmode}"
            os.environ["NCF_HIFI"] = mode
            try:
                y = run(mesh, W, x, wdtype, False).double()
            except Exception as e:  # noqa: BLE001
                print(f"RES V {tag} ERROR {e}", flush=True)
                continue
            finally:
                del os.environ["NCF_HIFI"]
            ref = W.double() @ x[0].double()
            for i, name in enumerate(VARIANTS):
                a, b = y[32 * i:32 * (i + 1)], ref[32 * i:32 * (i + 1)]
                print(f"RES V {tag:22s} {name:14s} gain {gain(a, b):.5f} rel {float((a - b).norm() / b.norm()):.3e}",
                      flush=True)


def main():
    if os.environ.get("PROBE_VARIANTS"):
        mesh = fmesh.open_mesh()
        try:
            main_variants(mesh)
        finally:
            fmesh.close_mesh(mesh)
        return
    W, x = probe_inputs()
    mesh = fmesh.open_mesh()
    try:
        variants = [(ttnn.bfloat16, False), (ttnn.bfloat16, True), (ttnn.bfloat8_b, False), (ttnn.bfloat8_b, True)]
        if os.environ.get("PROBE_ONLY"):
            variants = variants[int(os.environ["PROBE_ONLY"]):int(os.environ["PROBE_ONLY"]) + 1]
        for wdtype, hifi in variants:
            tag = f"{'bf16' if wdtype == ttnn.bfloat16 else 'bfp8'} {'HiFi2' if hifi else 'LoFi'}"
            Wd = W if wdtype == ttnn.bfloat16 else bfp8_roundtrip(W)
            try:
                y = run(mesh, W, x, wdtype, hifi)
            except Exception as e:  # noqa: BLE001
                print(f"RES {tag} ERROR {e}", flush=True)
                continue
            # activation probe: y[n] = x[n] for n < 64 -> how many fraction bits of x survive
            xa = x[0, 1:64].double()
            ya = y[1:64].double()
            print(f"RES {tag} act probe: exact {int((ya == xa).sum())}/63; frac*128 dev "
                  f"{[int(v) for v in ((ya - 1) * 128).round()[:16].tolist()]} ref "
                  f"{[int(v) for v in ((xa - 1) * 128).round()[:16].tolist()]}", flush=True)
            wa = Wd[64:192, 0].double()
            yw = y[64:192].double()
            print(f"RES {tag} weight probe: exact {int((yw == wa).sum())}/128; frac*128 dev "
                  f"{[int(v) for v in ((yw - 1) * 128).round()[:32].tolist()]} ref "
                  f"{[int(v) for v in ((wa - 1) * 128).round()[:32].tolist()]}", flush=True)
            ref = (Wd[192:].double() @ x[0].double())
            yr = y[192:].double()
            rel = float((yr - ref).norm() / ref.norm())
            print(f"RES {tag} random K={K}: gain {gain(yr, ref):.6f} rel err {rel:.3e} "
                  f"max|err| {float((yr - ref).abs().max()):.3g} |y| {float(ref.abs().max()):.3g}", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    main()
