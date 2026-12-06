# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qmk matvec stage vs torch on the layer's per-chip shapes, a chain of matvecs in one program, and the speed harness.

Run (device jobs only through tools/devjob.sh):
  tools/devjob.sh mk_mv 900 python -m pytest models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_matvec.py -x -q
  tools/devjob.sh mk_mv_speed 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_matvec.py speed
"""

from __future__ import annotations

import gc
import os
import sys
import time

import pytest
import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import KERNEL_CONFIG_KB, worker_l1_size

SHAPES = [(8192, 256), (256, 8192), (2048, 3088), (1024, 2048), (2048, 2048), (2048, 256), (2048, 640)]
PRODUCER = (4, 4)
AICLK_MHZ = float(os.environ.get("QMK_AICLK_MHZ", "1350"))


def open_mesh(trace_region_size: int = 0):
    # the kernel config window of tt/mk/mesh.py (96 KB): a 12-matvec chain program is ~72 KB
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=trace_region_size,
                                 worker_l1_size=worker_l1_size(KERNEL_CONFIG_KB))  # fmt: skip


def trace_time(prog, mesh, iters=50, n=None):
    """µs per program of a trace holding n back-to-back launches (QMK_TRACE_N, default 1), replayed (the served path:
    no host dispatch)"""
    n = n or int(os.environ.get("QMK_TRACE_N", "1"))
    prog.run()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(n):
            prog.run()
    finally:
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / iters / n * 1e6
    ttnn.release_trace(mesh, tid)
    return us


@pytest.fixture(scope="module")
def mesh():
    m = open_mesh()
    yield m
    ttnn.close_mesh_device(m)


@pytest.fixture(autouse=True)
def _free_l1():
    """drop the previous test's program tensors (the L1 allocator is lockstep: a leaked landing shifts every later one)"""
    yield
    gc.collect()


def x_tensor(mesh, x: torch.Tensor, tr: int):
    """x [B, K] -> DRAM [1, 1, TR, K] bf16 tile [TR, 32] (rows >= B zero), replicated"""
    xp = torch.zeros(1, 1, tr, x.shape[1])
    xp[0, 0, : x.shape[0]] = x
    return ttnn.from_torch(xp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([tr, TILE]), device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def check(name, y, ref, atol_rel=0.02):
    err = (y - ref).abs().max().item()
    scale = ref.abs().max().item() + 1e-6
    pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
    print(f"CHECK {name}: pcc {pcc:.6f} max_abs_err/max {err / scale:.4f}", flush=True)
    assert pcc > 0.9995 and err / scale < atol_rel, (name, pcc, err / scale)


def build_single(mesh, K, N, B, *, wdtype="bf8", out_dtype="bf16", seed=0, rpb=3, **kw):
    torch.manual_seed(seed)
    b = MkBuilder(mesh, batch=B, rpb=rpb, **kw)
    x = torch.randn(B, K).bfloat16().float()
    w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
    xf = b.add(XFeed("x", PRODUCER, K, x_dram=x_tensor(mesh, x, b.tr)))
    mv = b.add(Matvec("mv", w, xf, wdtype=wdtype, out_dtype=out_dtype))
    return b, x, mv


@pytest.mark.parametrize("K,N", SHAPES)
@pytest.mark.parametrize("B,tiny", [(1, False), (1, True), (5, True), (32, False)])
def test_matvec_shapes(mesh, K, N, B, tiny):
    b, x, mv = build_single(mesh, K, N, B, tiny=tiny)
    prog = b.build()
    prog.run()
    for chip in range(b.chips):
        check(f"{K}x{N} B{B} chip{chip}", mv.result(chip, B), mv.reference(x, chip))


@pytest.mark.parametrize("K,N,G", [(8192, 260, 4), (2048, 2048, 2)])
@pytest.mark.parametrize("B,tiny", [(1, True), (5, True), (32, False)])
def test_matvec_kgroups(mesh, K, N, G, B, tiny):
    """one partial output per K group (W_down with the norm scale applied after the matvec)"""
    torch.manual_seed(3)
    b = MkBuilder(mesh, batch=B, rpb=3, tiny=tiny)
    x = torch.randn(B, K).bfloat16().float()
    w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
    xf = b.add(XFeed("x", PRODUCER, K, x_dram=x_tensor(mesh, x, b.tr)))
    mv = b.add(Matvec("mv", w, xf, wdtype="bf16", out_dtype="fp32", kgroups=G))
    b.build().run()
    for chip in (0, b.chips - 1):
        check(f"kgroups {K}x{N} G{G} B{B} chip{chip}", mv.result(chip, B), mv.reference(x, chip))
        # the group partials sum to the full product
        nt = -(-N // TILE)
        y = mv.result(chip, B).reshape(B, G, nt * TILE)[:, :, :N].sum(1)
        full = x @ torch.cat([mv.wq[chip][:, g * nt * TILE : g * nt * TILE + N] for g in range(G)], 0)
        check(f"kgroups sum {K}x{N} G{G} B{B} chip{chip}", y, full)


@pytest.mark.parametrize("form", ["list", "grouped"])
@pytest.mark.parametrize("B,tiny", [(1, True), (32, False)])
def test_matvec_kgroups_multidest(mesh, B, tiny, form):
    """OutL1.dests with a list of ranges per core: the producer core takes partial tiles s and NT - 1 of every K group
    (W_down 8192 x 260, G 4: the GR glue's tiles), absolute, in one fp32 L1 buffer. grouped: one word (s, NT, True, G)
    = tiles s..NT-1 of every group"""
    K, N, G = 8192, 260, 4
    torch.manual_seed(5)
    b = MkBuilder(mesh, batch=B, rpb=3, tiny=tiny)
    x = torch.randn(B, K).bfloat16().float()
    w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
    nt = -(-N // TILE)
    buf = b.l1_sharded([PRODUCER], [b.tr, G * nt * TILE], "fp32", tile_rows=b.tr)
    s0 = 2
    if form == "list":
        rng = [(g * nt + n, g * nt + n + 1, True) for g in range(G) for n in (s0, nt - 1)]
        out = OutL1([PRODUCER], buf, "md", dests=[rng])
    else:
        rng = [(g * nt + n, 0, 0) for g in range(G) for n in range(s0, nt)]
        out = OutL1([PRODUCER], buf, "md", dests=[(s0, nt, True, G)])
    xf = b.add(XFeed("x", PRODUCER, K, x_dram=x_tensor(mesh, x, b.tr)))
    mv = b.add(Matvec("mv", w, xf, wdtype="bf16", out_dtype="fp32", kgroups=G, out=out))
    b.build().run()
    ttnn.synchronize_device(mesh)
    for chip in (0, b.chips - 1):
        got = ttnn.to_torch(ttnn.get_device_tensors(buf)[chip]).float()[:B]
        ref = mv.reference(x, chip)
        cols = [c for n0, _, _ in rng for c in range(n0 * TILE, n0 * TILE + TILE) if c < ref.shape[1]]
        check(f"kgroups multidest {form} B{B} chip{chip}", got[:, cols], ref[:, cols])


@pytest.mark.parametrize("wdtype,out_dtype", [("bf16", "fp32"), ("bf4", "bf16"), ("bf8", "fp32")])
def test_matvec_dtypes(mesh, wdtype, out_dtype):
    b, x, mv = build_single(mesh, 2048, 2048, 8, wdtype=wdtype, out_dtype=out_dtype)
    b.build().run()
    check(f"{wdtype}->{out_dtype}", mv.result(0, 8), mv.reference(x, 0), atol_rel=0.05 if wdtype == "bf4" else 0.02)


def build_chain(mesh, B, shapes, *, dependent=False, seed=1, wdtype="bf8", **kw):
    """matvecs back to back in one program. dependent=False: one x for all (q/k/v-like); True: matvec i's bf16 output
    lands on the producer core, which broadcasts it as matvec i+1's x (K_{i+1} == N_i)."""
    torch.manual_seed(seed)
    b = MkBuilder(mesh, batch=B, **kw)
    K0 = shapes[0][0]
    x = torch.randn(B, K0).bfloat16().float()
    xf = b.add(XFeed("x0", PRODUCER, K0, x_dram=x_tensor(mesh, x, b.tr)))
    mvs = []
    for i, (K, N) in enumerate(shapes):
        w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
        last = i == len(shapes) - 1
        if dependent and not last:
            buf = b.l1_sharded([PRODUCER], [b.tr, N], "bf16", tile_rows=b.tr)
            out = OutL1([PRODUCER], buf, ("relay", i))
            mv = b.add(Matvec(f"mv{i}", w, xf, wdtype=wdtype, out=out))
            tgt = out.targets[PRODUCER]
            xf = b.add(XFeed(f"x{i + 1}", PRODUCER, N, buf=buf, in_key=("relay", i), in_target=tgt))
        else:
            mv = b.add(Matvec(f"mv{i}", w, xf, wdtype=wdtype))
        mvs.append(mv)
    return b, x, mvs


def chain_reference(x, mvs, dependent):
    outs = []
    h = x
    for mv in mvs:
        y = mv.reference(h if dependent else x, 0)
        outs.append(y)
        if dependent:
            h = y.bfloat16().float()
    return outs


@pytest.mark.parametrize("tiny", [False, True])
@pytest.mark.parametrize("dependent", [False, True])
def test_matvec_chain(mesh, dependent, tiny):
    shapes = [(2048, 2048), (2048, 1024), (1024, 2048), (2048, 640)] if dependent else \
        [(2048, 3088), (2048, 2048), (2048, 256), (2048, 640)]  # fmt: skip
    b, x, mvs = build_chain(mesh, 4, shapes, dependent=dependent, tiny=tiny)
    b.build().run()
    refs = chain_reference(x, mvs, dependent)
    for i, (mv, ref) in enumerate(zip(mvs, refs)):
        check(f"chain dep={dependent} {i}", mv.result(0, 4), ref)


OWNER_CHAIN = [(2048, 288, "bf16", "fp32"), (2048, 1024, "bf16", "fp32"), (2048, 3088, "bf8", "fp32")]


def build_owner_chain(mesh, B, rpb, *, seed=2, tiny=True, shapes=OWNER_CHAIN):
    """rpb 4 regression (owner state): one shared x, A = a stream-K split with owners (2048 x 288: 9 groups of kt 64,
    owners floor(64 g / 18) at rpb 4, the layer's attn_down owner set), B = complete-only on every reader (bf16), C =
    the in_proj shape in bf8 (its own split). The layer's failure: C (and later stages) garbage on A's owners."""
    torch.manual_seed(seed)
    b = MkBuilder(mesh, batch=B, rpb=rpb, tiny=tiny)
    x = torch.randn(B, shapes[0][0]).bfloat16().float()
    xf = b.add(XFeed("x", PRODUCER, shapes[0][0], x_dram=x_tensor(mesh, x, b.tr)))
    mvs = []
    for i, (K, N, wd, od) in enumerate(shapes):
        assert K == shapes[0][0]
        w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
        mvs.append(b.add(Matvec(f"oc{i}", w, xf, wdtype=wd, out_dtype=od)))
    return b, x, mvs


def owner_chain_report(x, mvs, B):
    """per matvec: max rel err per column tile, the bad tiles and the readers whose stream-K units touch them"""
    out = []
    for mv in mvs:
        y, ref = mv.result(0, B).float(), mv.reference(x, 0).float()
        ce = (y - ref).abs().nan_to_num(1e30).amax(0) / (ref.abs().amax() + 1e-6)
        ce = torch.nn.functional.pad(ce, (0, (-ce.numel()) % 32)).reshape(-1, 32).amax(1)
        bad = [i for i, v in enumerate(ce.tolist()) if not v < 0.02]
        rdr = sorted({r for n in bad for r, (u0, u1) in enumerate(mv.ranges)
                      if u0 < (n // mv.nc + 1) * mv.kt and u1 > (n // mv.nc) * mv.kt})  # fmt: skip
        out.append((mv, ce.max().item(), bad, rdr))
    return out


@pytest.mark.parametrize("rpb", [3, 4])
def test_matvec_owner_chain(mesh, rpb):
    b, x, mvs = build_owner_chain(mesh, 1, rpb)
    assert mvs[0].split and mvs[0].owner, "A must have stream-K owners"
    b.build().run()
    rep = owner_chain_report(x, mvs, 1)
    for mv, err, bad, rdr in rep:
        print(f"OWNER_CHAIN rpb={rpb} reinit={os.environ.get('QMK_MV_REINIT', '0')} {mv.name} {mv.K}x{mv.N}: "
              f"nc {mv.nc} split {mv.split} owners {sorted(mv.owner)[:12]} max rel {err:.3g} bad tiles {bad[:16]} "
              f"(n {len(bad)}) readers {rdr[:16]}", flush=True)  # fmt: skip
    assert all(not bad for _, _, bad, _ in rep), [(mv.name, bad[:8]) for mv, _, bad, _ in rep]


RELAY_CHAINS = {
    # the layer's GR read at B=1 (attn_down 8192 x 260 -> 9 groups of kt 256, owners floor(32 g / 9) at rpb 4; attn_up
    # complete-only nc 4 at rpb 4) -> a bf8 matvec; each x relayed through the producer (an x epoch per matvec)
    "gr": [(8192, 288, "bf16"), (288, 8192, "bf16"), (8192, 3088, "bf8")],
    "gr2048": [(8192, 288, "bf16"), (288, 2048, "bf16"), (2048, 3088, "bf8")],
    "nogr": [(8192, 256, "bf16"), (256, 8192, "bf16"), (8192, 3088, "bf8")],  # A 8 groups (owners every 4th rank)
    # rpb 4 bisect (mv_relay: gr / nogr bad on the first C segment of A's owners, gr2048 clean)
    "gr_bnc1": [(8192, 288, "bf16"), (288, 8192, "bf16", 1), (8192, 3088, "bf8")],  # B nc 1 instead of 4
    "acomp": [(2048, 1024, "bf16"), (1024, 8192, "bf16"), (8192, 3088, "bf8")],  # A complete-only, B nc 4
    "a_c": [(8192, 288, "bf16"), (288, 3088, "bf8")],  # owners -> bf8, no B
    "gr_c2048nc4": [(8192, 288, "bf16"), (288, 2048, "bf16", 2), (2048, 8192, "bf16"), (8192, 3088, "bf8")],
}


def build_relay_chain(mesh, B, rpb, shapes, *, seed=3, tiny=True):
    """matvec i's bf16 output lands on the producer, which feeds it as matvec i+1's x (its own x epoch), as the layer's
    glue does; the last one goes to DRAM (fp32)"""
    torch.manual_seed(seed)
    b = MkBuilder(mesh, batch=B, rpb=rpb, tiny=tiny)
    x = torch.randn(B, shapes[0][0]).bfloat16().float()
    xf = b.add(XFeed("x0", PRODUCER, shapes[0][0], x_dram=x_tensor(mesh, x, b.tr)))
    mvs = []
    for i, (K, N, wd, *nc) in enumerate(shapes):
        w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
        kw = dict(nc=nc[0]) if nc else {}
        if i < len(shapes) - 1:
            assert shapes[i + 1][0] == N
            buf = b.l1_sharded([PRODUCER], [b.tr, N], "bf16", tile_rows=b.tr)
            out = OutL1([PRODUCER], buf, ("rc", i))
            mvs.append(b.add(Matvec(f"rc{i}", w, xf, wdtype=wd, out=out, **kw)))
            xf = b.add(XFeed(f"x{i + 1}", PRODUCER, N, buf=buf, in_key=("rc", i), in_target=out.targets[PRODUCER]))
        else:
            mvs.append(b.add(Matvec(f"rc{i}", w, xf, wdtype=wd, out_dtype="fp32", **kw)))
    return b, x, mvs


def relay_chain_check(mesh, B, rpb, name):
    b, x, mvs = build_relay_chain(mesh, B, rpb, RELAY_CHAINS[name])
    b.build().run()
    # each matvec against its reference on the DEVICE's own input (the previous matvec's bf16 output)
    h, rep = x, []
    for i, mv in enumerate(mvs):
        if i < len(mvs) - 1:
            y = ttnn.to_torch(ttnn.get_device_tensors(mv.out.addr)[0]).float().reshape(b.tr, mv.N)[:B]
        else:
            y = mv.result(0, B).float()
        ref = mv.reference(h, 0).float()[:, : mv.N]
        ce = (y - ref).abs().nan_to_num(1e30).amax(0) / (ref.abs().amax() + 1e-6)
        ce = torch.nn.functional.pad(ce, (0, (-ce.numel()) % 32)).reshape(-1, 32).amax(1)
        bad = [t for t, v in enumerate(ce.tolist()) if not v < 0.02]
        rdr = sorted({r for n in bad for r, (u0, u1) in enumerate(mv.ranges)
                      if u0 < (n // mv.nc + 1) * mv.kt and u1 > (n // mv.nc) * mv.kt})  # fmt: skip
        rep.append((mv, ce.max().item(), bad, rdr))
        print(f"RELAY_CHAIN {name} rpb={rpb} B={B} reinit={os.environ.get('QMK_MV_REINIT', '0')} {mv.name} "
              f"{mv.K}x{mv.N}: nc {mv.nc} split {mv.split} owners {sorted(mv.owner)[:12]} max rel "
              f"{ce.max().item():.3g} bad tiles {bad[:16]} (n {len(bad)}) readers {rdr[:16]}", flush=True)  # fmt: skip
        h = y.bfloat16().float()
    return rep


@pytest.mark.parametrize("name", list(RELAY_CHAINS))
@pytest.mark.parametrize("rpb", [3, 4])
def test_matvec_relay_chain(mesh, rpb, name):
    if rpb == 3 and name == "gr_c2048nc4":  # the forced nc 2 of [288, 2048] splits at 24 readers (Matvec.setup raises)
        pytest.skip("forced nc 2 with split groups at rpb 3")
    rep = relay_chain_check(mesh, 1, rpb, name)
    assert all(not bad for _, _, bad, _ in rep), [(mv.name, bad[:8]) for mv, _, bad, _ in rep]


# ---------------------------------------------------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------------------------------------------------
def host_time(prog, mesh, iters=20):
    prog.run()
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(iters):
        prog.run()
    ttnn.synchronize_device(mesh)
    return (time.perf_counter() - t0) / iters * 1e6


def speed(mesh, B=1, rpb=3, layout="contig", reps=3):
    """a ~20 MB chain (one layer's dense matvecs, bf8) in one program: per stage µs vs its DRAM floor, GB/s per chip"""
    layer = [(8192, 256), (256, 8192), (2048, 3088), (1024, 2048), (8192, 256), (256, 8192), (2048, 2048),
             (2048, 256), (2048, 256), (2048, 640), (1024, 2048), (2048, 256)]  # fmt: skip
    torch.manual_seed(0)
    b = MkBuilder(mesh, batch=B, rpb=rpb, probe=True, tiny=os.environ.get("QMK_TINY", "1") == "1")
    feeds, mvs = [], []
    # x from the producer's L1 (as in the fused layer, where the previous stage writes it there), one epoch per matvec
    # (an epoch's users must be consecutive stages); contents are irrelevant for timing
    # (at TR 32 an L1 x buffer [32, 8192] next to the 512 KB x landing does not fit: the L1 allocator is lockstep, so
    # x comes from DRAM through the producer's staging CB there)
    kmax = max(K for K, _ in layer)
    xbuf = b.l1_sharded([PRODUCER], [b.tr, kmax], "bf16", tile_rows=b.tr) if b.tr < 32 else None
    xd = {}
    for i, (K, N) in enumerate(layer):
        if xbuf is None and K not in xd:
            xd[K] = x_tensor(mesh, torch.randn(B, K), b.tr)
        feeds.append(b.add(XFeed(f"x{i}", PRODUCER, K, buf=xbuf) if xbuf is not None else
                           XFeed(f"x{i}", PRODUCER, K, x_dram=xd[K])))  # fmt: skip
    # all x epochs first (the producer multicasts them back to back; for timing only: later epochs overwrite x_land)
    for i, (K, N) in enumerate(layer):
        w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
        mvs.append(b.add(Matvec(f"mv{i}", w, feeds[i], layout=layout)))
    prog = b.build()
    us = min(host_time(prog, mesh) for _ in range(reps))
    print(f"HOST B={B} rpb={rpb}: {us:.1f} us/program", flush=True)
    tus = min(trace_time(prog, mesh) for _ in range(reps)) if os.environ.get("QMK_TRACE", "1") == "1" else us
    total = sum(mv.dram_bytes for mv in mvs)
    print(
        f"SPEED B={B} rpb={rpb} layout={layout}: {len(mvs)} matvecs {total / 1e6:.2f} MB/chip (floor {total / 512e3:.1f} us):"
        f" host {us:.1f} us/program, trace {tus:.1f} us/replay -> {total / tus / 1e3:.1f} GB/s/chip",
        flush=True,
    )
    prog.run()
    ttnn.synchronize_device(mesh)
    marks = prog.marks()
    rd = b.readers
    for chip in (0, 3):
        rows = marks[chip]
        rc = [rows[c] for c in rd.cores]
        t0 = min(int(a[97]) for a in rc)  # reader NCRISC kernel start (program start reference)
        t_prev = None
        line = []
        for mv in mvs:
            io_end = max(int(a[32 + mv.index]) for a in rc)
            br_end = max(int(a[mv.index]) for a in rc)
            if t_prev is None:
                t_prev = t0
            dt = (io_end - t_prev) / AICLK_MHZ
            floor = mv.dram_bytes / 512e3
            line.append(f"{mv.K}x{mv.N}: {dt:.1f}us (floor {floor:.1f}, stream end {(br_end - t0) / AICLK_MHZ:.1f})")
            t_prev = io_end
        end = max(int(a[32 + mvs[-1].index]) for a in rc)
        dev = (end - t0) / AICLK_MHZ
        print(
            f"DEVICE chip{chip}: start -> last output {dev:.1f} us = {total / dev / 1e3:.1f} GB/s/chip"
            f" ({total / 512e3 / dev * 100:.0f}% of 512)",
            flush=True,
        )
        print(f"STAGES chip{chip}: " + " | ".join(line), flush=True)
        fw = {"br": 0, "nc": 32}
        fe = [(max(int(rows[PRODUCER][fw[r] + f.index]) for r in f.groups) - t0) / AICLK_MHZ for f in feeds]
        print(f"FEEDS chip{chip} (end, us from start): " + " ".join(f"{v:.1f}" for v in fe), flush=True)
    return us


if __name__ == "__main__":
    m = open_mesh(trace_region_size=1 << 20)
    try:
        if sys.argv[1:2] == ["speed"]:
            for B in [int(v) for v in os.environ.get("QMK_BS", "1,32").split(",")]:
                for rpb in [int(v) for v in os.environ.get("QMK_RPBS", "2,3,4").split(",")]:
                    for layout in os.environ.get("QMK_LAYOUTS", "contig").split(","):
                        speed(m, B=B, rpb=rpb, layout=layout)
                        gc.collect()  # free the program's L1 tensors before the next build
        else:
            b, x, mv = build_single(
                m, int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), tiny=os.environ.get("QMK_TINY") == "1"
            )
            prog = b.build()
            if os.environ.get("QMK_DUMP"):
                for k, v in b.sources.items():
                    print(f"===== {k}\n{v}")
            prog.run()
            y, ref = mv.result(0, int(sys.argv[3])), mv.reference(x, 0)
            if os.environ.get("QMK_DIAG"):
                colerr = ((y - ref).abs().amax(0) / (ref.abs().amax(0) + 1e-6)).reshape(-1, 32).amax(1)
                print(
                    "DIAG nc",
                    mv.nc,
                    "ranges",
                    mv.ranges[:6],
                    "contrib",
                    list(mv.contrib.items())[:6],
                    "owner",
                    list(mv.owner.items())[:6],
                )
                print("DIAG col-tile rel err", [round(v, 3) for v in colerr.tolist()])
                print("DIAG y[0,:8]", y[0, :8].tolist(), "ref", ref[0, :8].tolist())
                k1 = 42 * 32
                c = slice(64, 96)
                xo = x.float()
                own = xo[:, :k1] @ mv.wq[0][:k1, c]
                con = xo[:, k1:] @ mv.wq[0][k1:, c]
                yc = y[:, c]
                for nm, cand in (("own", own), ("own+con", own + con), ("con", con), ("own+2con", own + 2 * con)):
                    print("DIAG col2", nm, ((yc - cand).abs().max() / cand.abs().max()).item())
                print("DIAG col2 y", yc[0, :6].tolist(), "own", own[0, :6].tolist(), "con", con[0, :6].tolist())
                print("DIAG col2 err by column", [round(v, 2) for v in (yc - own - con)[0].tolist()])
            check("single", y, ref)
    finally:
        ttnn.close_mesh_device(m)
