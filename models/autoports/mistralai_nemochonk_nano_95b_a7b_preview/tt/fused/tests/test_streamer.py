"""Streamer-only program: feeder -> w1 job (epilogue) -> all-gather into every streamer -> w2 job -> sink.

The dense-FFN data path without the hub and all-reduce: checks the job table, ring, multicast hand-off and output
writes against torch, and times the program (traced) against its DRAM floor.
    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer [B] [per_bank]
"""
import sys
import time

import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import (
    FusedProgram, Role, Variant, KERNEL_DIR, NO_SEM, crs, tile_bytes, cb_addr)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import (
    Streamers, Job, Dest, dram_bank_cores, noc_xy, EPI_CLAMPED_SQ_RELU, EPI_NONE, EPI_ROUND, GAIN_TOL, gain,
    round_srcb)

K1, N1 = 3072, 3072  # per chip: w1 slice [3072 -> 3072], w2 slice [3072 -> 3072]


def exit_on_fail(main, *args):
    """Run a test's main and exit 1 if it printed a `RES ... FAIL` / `RES ... ERROR` line or returned False (the
    tests print verdicts and catch exceptions to close the mesh: without this a FAIL ended with rc 0)."""
    import builtins
    import re

    bad, orig = [False], builtins.print

    def p(*a, **k):
        line = " ".join(str(x) for x in a)
        if line.startswith("RES") and re.search(r"\b(FAIL|ERROR)\b", line):
            bad[0] = True
        orig(*a, **k)

    builtins.print = p
    try:
        r = main(*args)
    finally:
        builtins.print = orig
    if bad[0] or r is False:
        orig("RES verdict FAIL (exit 1)", flush=True)
        sys.exit(1)


def rows_for(B):
    R = 1
    while R < min(B, 8):
        R *= 2
    return R, (B + 7) // 8 if B > 8 else 1


def to_rtiles(x, R, RT):
    """[B, K] -> flat bytes order of RT row tiles x (K/32) [R,32] tiles: per tile face0 (R x 16) then face1."""
    B, K = x.shape
    xp = torch.zeros(RT * R, K, dtype=x.dtype)
    xp[:B] = x
    out = []
    for rt in range(RT):
        blk = xp[rt * R:(rt + 1) * R]  # [R, K]
        t = blk.reshape(R, K // 32, 2, 16).permute(1, 2, 0, 3)  # [kt, face, R, 16]
        out.append(t.reshape(-1))
    return torch.cat(out)


def from_rtiles(flat, R, RT, K, B):
    out = []
    per = flat.reshape(RT, K // 32, 2, R, 16)
    for rt in range(RT):
        out.append(per[rt].permute(2, 0, 1, 3).reshape(R, K))
    return torch.cat(out)[:B]


def l1_tensor(mesh, core, nbytes_rows, dtype, torch_data=None):
    """An L1 tensor on one core: [rows, 32*?] row-major uint/bf16 holding raw bytes."""
    shard = ttnn.ShardSpec(crs([core]), list(nbytes_rows), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    if torch_data is None:
        return ttnn.allocate_tensor_on_device(ttnn.Shape(list(nbytes_rows)), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    return ttnn.from_torch(torch_data, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def build(mesh, B, per_bank, w1, w2, x, trace=True, experts=None, e_sel=0):
    R, RT = rows_for(B)
    prog = FusedProgram(mesh, "streamer_test")
    placement = dram_bank_cores(mesh, per_bank)
    S = len(placement)
    import os

    tune = {}
    for env, key in (("NCF_BLOCK", "block_tiles"), ("NCF_RING", "ring_blocks"), ("NCF_INFLIGHT", "max_inflight")):
        if env in os.environ:
            tune[key] = int(os.environ[env])
    print("RES tuning", tune, flush=True)
    st = Streamers(prog, "ffn", placement, rows=R, row_tiles=RT, **tune)
    scores = st.cores
    grid = mesh.compute_with_storage_grid_size()
    used = {(c.x, c.y) for c in scores}
    free = [ttnn.CoreCoord(xx, yy) for yy in range(grid.y) for xx in range(grid.x) if (xx, yy) not in used]
    feeder, sink = free[0], free[1]
    xs = [c.x for c in scores + [feeder, sink]]
    ys = [c.y for c in scores + [feeder, sink]]
    box = [ttnn.CoreCoord(xx, yy) for yy in range(min(ys), max(ys) + 1) for xx in range(min(xs), max(xs) + 1)]
    bx0, by0 = noc_xy(mesh, ttnn.CoreCoord(min(xs), min(ys)))
    bx1, by1 = noc_xy(mesh, ttnn.CoreCoord(max(xs), max(ys)))
    kt1, kt2 = K1 // 32, N1 // 32
    act_tile = (R, 32)
    act1 = prog.cb("act1", box, ttnn.bfloat16, RT * kt1, tile=act_tile)
    act2 = prog.cb("act2", box, ttnn.bfloat16, RT * kt2, tile=act_tile)
    out1 = prog.cb("out1", scores, ttnn.bfloat16, 2 * RT * 2, tile=act_tile)
    out2 = prog.cb("out2", scores, ttnn.float32, 2 * RT * 2, tile=act_tile)
    s_act1 = prog.sem("act1", box)
    s_act2 = prog.sem("act2", box)
    s_sink = prog.sem("sink", box)
    nt1 = (N1 // 32) // S
    nt2 = (3072 // 32) // S
    tb_act = tile_bytes(ttnn.bfloat16, R)
    tb_out = tile_bytes(ttnn.float32, R)
    # sink landing: fp32 [RT][96] tiles of [R,32]
    sink_t = l1_tensor(mesh, sink, (RT * 96 * R, 32), ttnn.float32)
    prog.io_tensors.append(sink_t)
    nbox = len(box)
    ct = 2 if nt1 % 2 == 0 and RT == 1 else 1

    # w1 outputs gather on the feeder core (unicast), which multicasts the whole act2 once (one multicast per
    # producer serialises: measured 1.5 us each, 64 of them ~ 95 us)
    s_relay = prog.sem("relay", box)
    fx, fy = noc_xy(mesh, feeder)

    def dests1(chip, ci, core):
        return [Dest(0, fx, fy, fx, fy, cb_addr(act2, ci * nt1 * tb_act), s_relay, 1, 0, 0, nt1, kt2 * tb_act)]

    def dests2(chip, ci, core):
        sx, sy = noc_xy(mesh, sink)
        return [Dest(0, sx, sy, sx, sy, sink_t.buffer_address() + ci * nt2 * tb_out, s_sink, 1, 0, 0, nt2,
                     96 * tb_out)]

    if experts is None:
        st.add_job(Job("w1", w1, act1, s_act1, 1, out1, w1_epi(), True, ct, dests1))
    else:
        # routed-expert path: the reader takes the expert number from an L1 word on each streamer core
        idx = torch.full((S, 8), e_sel, dtype=torch.int32)
        shard = ttnn.ShardSpec(crs(scores), [1, 8], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        idx_t = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        prog.io_tensors.append(idx_t)
        s_idx = prog.sem("idx", scores, initial=1)
        st.add_job(Job("w1", experts[0], act1, s_act1, 1, out1, w1_epi(), True, ct, dests1,
                       experts=len(experts), expert_weight=lambda chip, e: experts[e], index_sem=s_idx,
                       index_addr=idx_t.buffer_address()))
    st.add_job(Job("w2", w2, act2, s_act2, 1, out2, EPI_NONE, True, ct, dests2))
    st.build_weights()
    st.role()
    # feeder: activation in an L1 tensor, multicast to the box
    xin = to_rtiles(x.to(torch.bfloat16), R, RT).reshape(-1, 32)
    feed_t = l1_tensor(mesh, feeder, tuple(xin.shape), ttnn.bfloat16, xin)
    prog.io_tensors.append(feed_t)

    def feeder_brisc(chip, core):
        d = Dest(1, bx0, by0, bx1, by1, cb_addr(act1), s_act1, nbox, 1, 0, 0, kt1 * tb_act)
        d2 = Dest(1, bx0, by0, bx1, by1, cb_addr(act2), s_act2, nbox, 1, 0, 0, kt2 * tb_act)
        return ([2, NO_SEM, 0, feed_t.buffer_address(), RT, kt1 * tb_act, 1] + d.words()
                + [s_relay, S, cb_addr(act2), RT, kt2 * tb_act, 1] + d2.words())

    prog.add_role(Role("feeder", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([feeder])],
                       per_core={"brisc": feeder_brisc, "ncrisc": lambda chip, core: [0]}))
    prog.add_role(Role("sink", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([sink])],
                       per_core={"brisc": lambda chip, core: [0], "ncrisc": lambda chip, core: [1, s_sink, S]}))
    if trace:
        prog.enable_trace()
    return prog, st, sink_t, R, RT




def bfp8_roundtrip(w):
    t = ttnn.from_torch(w.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float()


def keep_bits(w, k):
    """Round w (bfp8-representable after) to k magnitude bits of a 7-bit bfp8 field per 16 elements along K."""
    o, i = w.shape
    g = w.reshape(o, i // 16, 16).double()
    e = torch.floor(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-300)))
    q = 2.0 ** (e - 6) * 2 ** (7 - k)
    return (torch.round(g / q) * q).reshape(o, i).float()


def w1_epi():
    """NCF_EPI=none: the w1 job only rounds (isolates the matvec from the SFPU activation)."""
    import os

    return EPI_ROUND if os.environ.get("NCF_EPI") == "none" else EPI_CLAMPED_SQ_RELU | EPI_ROUND


def csr(x):
    import os

    if os.environ.get("NCF_EPI") == "none":
        return x
    return torch.relu(16 * torch.tanh(x / 16)) ** 2


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def time_program(mesh, prog, reps=20, iters=10):
    d = prog.descriptor()
    prog.run(descriptor=d)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(reps):
            prog.run(descriptor=d)
    finally:
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t) / (reps * iters)
    ttnn.release_trace(mesh, tid)
    return dt * 1e6


def gap_report(p0, p1):
    """Per chip, from the last replay of ... p0, p1 (each program's own trace buffer): p0's span, the gap from p0's
    last mark to p1's first mark, p1's span (us; the first/last marks are the kernels' own first/last events, so
    'gap' includes launch, the kernels' prologue before their first mark and the epilogue after their last)."""
    out = []
    for (c0, t0), (c1, t1) in zip(p0.read_trace().items(), p1.read_trace().items()):
        a = [t for core in t0.values() for ev in core.values() for _, t in ev if t]
        b = [t for core in t1.values() for ev in core.values() for _, t in ev if t]
        if a and b:
            out.append((round((max(a) - min(a)) / 1350, 1), round((min(b) - max(a)) / 1350, 1),
                        round((max(b) - min(b)) / 1350, 1)))
    return out


def span_cycles(prog):
    """Per chip: last event - first event of the program's last run (wall clock cycles, AICLK)."""
    out = []
    for ci, tr in prog.read_trace().items():
        ts = [t for core in tr.values() for ev in core.values() for _, t in ev if t]
        out.append(max(ts) - min(ts) if ts else 0)
    return out


def summarize_trace(prog, st):
    tr = prog.read_trace()[0]
    t0 = min(t for core in tr.values() for ev in core.values() for _, t in ev if t)
    rows = []
    for (x, y), risks in tr.items():
        for risc, ev in risks.items():
            for e, t in ev:
                rows.append((t - t0, x, y, risc, hex(e)))
    rows.sort()
    # per event: min/median/max over cores, in us (Tracer.mark stores AICLK cycles at 1.35 GHz)
    by = {}
    for t, x, y, risc, e in rows:
        by.setdefault((risc, e), []).append(t)
    for k in sorted(by, key=lambda k: sorted(by[k])[len(by[k]) // 2]):
        v = sorted(by[k])
        us = lambda c: c / 1350  # noqa: E731
        print(f"RES trace {k[0]:7s} {k[1]:6s} n={len(v):3d} us min={us(v[0]):8.2f} med={us(v[len(v)//2]):8.2f} "
              f"max={us(v[-1]):8.2f}")


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    per_bank = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn import fp8_like

    torch.manual_seed(0)
    # deployed-like weights (fp8 e4m3 values) and an activation as its producer rounds it (sfpu_round.h)
    w1 = fp8_like(torch.randn(N1, K1) * K1 ** -0.5 * 4)
    w2 = fp8_like(torch.randn(3072, N1) * N1 ** -0.5 * 0.05)
    x = round_srcb(torch.randn(B, K1))
    import os

    # precision experiments: NCF_W_KEEP=k rounds every weight to k magnitude bits of its bfp8 field (relative to the
    # 16-element block max); NCF_W2_EYE=1 makes w2 an identity on the first N1 outputs (y = the w1 output);
    # NCF_X_RAW=1 feeds an unrounded bf16 activation
    keep = int(os.environ.get("NCF_W_KEEP", "0"))
    if keep:
        w1, w2 = keep_bits(w1, keep), keep_bits(w2, keep)
    if os.environ.get("NCF_W2_EYE"):
        w2 = torch.zeros(3072, N1)
        w2[:N1, :N1] = torch.eye(N1)
    if os.environ.get("NCF_X_RAW"):
        x = torch.randn(B, K1).bfloat16().float()
    print(f"RES precision experiment keep={keep} w2_eye={bool(os.environ.get('NCF_W2_EYE'))} "
          f"x_raw={bool(os.environ.get('NCF_X_RAW'))}", flush=True)
    E = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    experts, e_sel = None, 0
    if E:
        experts = [fp8_like(torch.randn(N1, K1) * K1 ** -0.5 * 4) for _ in range(E)]
        e_sel = E - 2 if E > 1 else 0
        w1 = experts[e_sel]
    mesh = fmesh.open_mesh()
    try:
        prog, st, sink_t, R, RT = build(mesh, B, per_bank, w1, w2, x, trace=True, experts=experts, e_sel=e_sel)
        if E:
            print(f"RES experts {E} selected {e_sel}", flush=True)
        print("RES placement", [(b, c.x, c.y) for b, c in st.placement], flush=True)
        wb = st.weight_bytes_per_chip()
        print("RES weight MB/chip", wb / 1e6, "floor us @512", wb / 512e3, flush=True)
        prog.run()
        ttnn.synchronize_device(mesh)
        out = ttnn.to_torch(ttnn.get_device_tensors(sink_t)[0]).float().reshape(-1)
        y = from_rtiles(out, R, RT, 3072, B)
        w1q, w2q = bfp8_roundtrip(w1), bfp8_roundtrip(w2)
        for nm, a, b in (("w1", w1q, w1), ("w2", w2q, w2)):
            print(f"RES {nm} bfp8 exact share {float((a == b).float().mean()):.4f}", flush=True)
        xd, w1d, w2d = x.double(), w1q.double(), w2q.double()
        h = round_srcb(csr(xd @ w1d.T).float()).double()
        yq = h @ w2d.T  # fp64 golden of the device's arithmetic (inputs as the device holds them)
        yf = csr(x.double() @ w1.double().T) @ w2.double().T
        print(f"RES B={B} pcc_vs_bfp8golden={pcc(y, yq):.6f} maxerr={float((y-yq).abs().max()):.4g} "
              f"pcc_vs_fp32={pcc(y, yf):.6f} maxerr={float((y-yf).abs().max()):.4g} |y|max={float(yf.abs().max()):.3g}",
              flush=True)
        if os.environ.get("NCF_W2_EYE"):  # y[:, :N1] = round(csr(x w1)): per-matvec gain = sqrt(gain of csr)
            hq = csr(xd @ w1d.T)
            gh = gain(y[:, :N1], hq)
            print(f"RES w1 out gain {gh:.5f} (matvec gain {gh if os.environ.get('NCF_EPI') == 'none' else gh ** 0.5:.5f})", flush=True)
        g, gf = gain(y, yq), gain(y, yf)
        ok = abs(g - 1) <= GAIN_TOL and abs(gf - 1) <= GAIN_TOL
        print(f"RES gain(ls) vs fp64 golden={g:.5f} vs fp64 model={gf:.5f} tol {GAIN_TOL} -> {'PASS' if ok else 'FAIL'}",
              flush=True)
        summarize_trace(prog, st)
        us = time_program(mesh, prog)
        sp = span_cycles(prog)
        print(f"RES steady-state kernel span (last replay) cycles {sp} = us@1.35GHz {[round(v / 1350, 1) for v in sp]}",
              flush=True)
        print(f"RES time us/program={us:.2f} GB/s={wb/us/1e3:.1f} floor_ratio={us/(wb/512e3):.3f}", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        print("RES ERROR", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    exit_on_fail(main)
