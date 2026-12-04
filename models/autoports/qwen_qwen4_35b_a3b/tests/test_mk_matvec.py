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

SHAPES = [(8192, 256), (256, 8192), (2048, 3088), (1024, 2048), (2048, 2048), (2048, 256), (2048, 640)]
PRODUCER = (4, 4)
AICLK_MHZ = float(os.environ.get("QMK_AICLK_MHZ", "1350"))


def open_mesh():
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 4))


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
@pytest.mark.parametrize("B", [1, 32])
def test_matvec_shapes(mesh, K, N, B):
    b, x, mv = build_single(mesh, K, N, B)
    prog = b.build()
    prog.run()
    for chip in range(b.chips):
        check(f"{K}x{N} B{B} chip{chip}", mv.result(chip, B), mv.reference(x, chip))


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


@pytest.mark.parametrize("dependent", [False, True])
def test_matvec_chain(mesh, dependent):
    shapes = [(2048, 2048), (2048, 1024), (1024, 2048), (2048, 640)] if dependent else \
        [(2048, 3088), (2048, 2048), (2048, 256), (2048, 640)]  # fmt: skip
    b, x, mvs = build_chain(mesh, 4, shapes, dependent=dependent)
    b.build().run()
    refs = chain_reference(x, mvs, dependent)
    for i, (mv, ref) in enumerate(zip(mvs, refs)):
        check(f"chain dep={dependent} {i}", mv.result(0, 4), ref)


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
    b = MkBuilder(mesh, batch=B, rpb=rpb, probe=True)
    xs = {}
    mvs = []
    for i, (K, N) in enumerate(layer):
        if K not in xs:
            xs[K] = b.add(XFeed(f"x{K}", PRODUCER, K, x_dram=x_tensor(mesh, torch.randn(B, K), b.tr)))
    # all x epochs first (the producer multicasts them back to back; for timing only: later epochs overwrite x_land)
    for i, (K, N) in enumerate(layer):
        w = [torch.randn(K, N) / K**0.5 for _ in range(b.chips)]
        mvs.append(b.add(Matvec(f"mv{i}", w, xs[K], layout=layout)))
    prog = b.build()
    us = min(host_time(prog, mesh) for _ in range(reps))
    total = sum(mv.dram_bytes for mv in mvs)
    print(
        f"SPEED B={B} rpb={rpb} layout={layout}: {len(mvs)} matvecs {total / 1e6:.2f} MB/chip: host {us:.1f} us/program"
        f" -> {total / us / 1e3:.1f} GB/s/chip (floor {total / 512e3:.1f} us)",
        flush=True,
    )
    prog.run()
    ttnn.synchronize_device(mesh)
    marks = prog.marks()
    rd = b.readers
    for chip in (0, 3):
        rows = marks[chip]
        rc = [rows[c] for c in rd.cores]
        feeds = [s for s in b.stages if isinstance(s, XFeed)]
        t0 = min(int(rows[PRODUCER][f.index]) for f in feeds) - 0  # first feed end ~ start reference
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
        print(f"STAGES chip{chip}: " + " | ".join(line), flush=True)
    return us


if __name__ == "__main__":
    m = open_mesh()
    try:
        if sys.argv[1:2] == ["speed"]:
            for B in (1, 32):
                for rpb in (2, 3, 4):
                    for layout in ("contig", "ilv"):
                        speed(m, B=B, rpb=rpb, layout=layout)
        else:
            b, x, mv = build_single(m, int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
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
