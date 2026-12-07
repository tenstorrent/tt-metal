# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qmk routed-experts stage vs torch (random routes, B = 1 and 32) and its speed vs the DRAM floor.

  tools/devjob.sh mk_xp 900 python -m pytest models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_experts.py -x -q
  tools/devjob.sh mk_xp_speed 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_experts.py speed
"""

from __future__ import annotations

import gc
import os
import sys

import pytest
import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_matvec import (
    PRODUCER,
    check,
    host_time,
    open_mesh,
    trace_time,
    x_tensor,
)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import TOPK, Experts, H, TopkFeed
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import XFeed

TOPK_PRODUCER = (4, 5)
AICLK_MHZ = float(os.environ.get("QMK_AICLK_MHZ", "1350"))


@pytest.fixture(scope="module")
def mesh():
    m = open_mesh()
    yield m
    ttnn.close_mesh_device(m)


def routes(B, *, skew=1.0, seed=0, E=256):
    """top-8 ids / softmax-renormalised weights per row; skew > 1 concentrates the routes (fewer distinct experts)"""
    g = torch.Generator().manual_seed(seed)
    pop = torch.rand(E, generator=g) ** skew
    logits = torch.randn(B, E, generator=g) + 3.0 * pop
    v, ids = torch.topk(logits, TOPK, dim=-1)
    w = torch.softmax(v, dim=-1)
    return ids, w


def build(mesh, B, *, skew=1.0, seed=0, rpb=3, probe=False, tiny=False, **kw):
    torch.manual_seed(seed)
    ids, wts = routes(B, skew=skew, seed=seed)
    used = sorted(set(ids.reshape(-1).tolist()))
    E = len(used)
    gu = torch.randn(E, H, 256) / H**0.5
    dn = torch.randn(E, 128, H) / 128**0.5
    b = MkBuilder(mesh, batch=B, rpb=rpb, probe=probe, tiny=tiny)
    x = torch.randn(B, H).bfloat16().float()
    xf = b.add(XFeed("x", PRODUCER, H, x_dram=x_tensor(mesh, x, b.tr)))
    tf = b.add(TopkFeed("topk", TOPK_PRODUCER, src=TopkFeed.tensor(mesh, ids, wts)))
    xp = b.add(Experts("xp", gu, dn, xf, tf, ids_stored=used, **kw))
    return b, x, ids, wts, xp, len(used)


@pytest.mark.parametrize("ks,block", [(2, 4), (8, 2), (2, 1)])
@pytest.mark.parametrize("B,tiny", [(1, True), (1, False), (32, False)])
def test_experts(mesh, B, tiny, ks, block):
    b, x, ids, wts, xp, n = build(mesh, B, skew=2.0 if B > 1 else 1.0, tiny=tiny, ks=ks, block=block)
    b.build().run()
    for chip in (0, 3):
        check(f"experts B{B} union {n} chip{chip}", xp.result(chip, B), xp.reference(x, ids, wts, chip))


def speed(mesh, B, skew, rpb=3, **kw):
    b, x, ids, wts, xp, n = build(mesh, B, skew=skew, rpb=rpb, probe=True, tiny=True, **kw)
    prog = b.build()
    us = sorted(host_time(prog, mesh) for _ in range(5))[2]
    tus = min(trace_time(prog, mesh) for _ in range(3))
    byt = xp.dram_bytes(n)
    marks = prog.marks()
    rd = b.readers
    lines = []
    for chip in (0, 3):
        rows = marks[chip]
        st = [int(rows[c][0 + xp.index]) for c in rd.cores]  # BRISC (stream) end per reader
        io = [int(rows[c][32 + xp.index]) for c in rd.cores]  # NCRISC end
        t0 = min(int(rows[c][97]) for c in rd.cores)  # reader kernel start
        feed = int(rows[TOPK_PRODUCER][b.stages[1].index])  # topk broadcast end on the producer
        ph = {}
        for nm, w in (("gu", 64 + 20), ("red", 64 + 21), ("d", 64 + 22), ("hpr", 32 + 24), ("acr", 32 + 25),
                      ("yg", 32 + 26), ("out", 32 + 27), ("r_cp", 64 + 28), ("r_silu", 64 + 29), ("r_end", 64 + 30), ("hp", 32 + 28), ("io0", 32 + 29), ("x", 32 + 0)):  # fmt: skip
            v = [int(rows[c][w]) - t0 for c in rd.cores if int(rows[c][w]) > t0 and int(rows[c][w]) - t0 < 1 << 28]
            ph[nm] = f"{max(v) / AICLK_MHZ:.1f}" if v else "-"
        lines.append(f"phases(max) {ph}")
        lines.append(
            f"chip{chip}: start->end {(max(io) - t0) / AICLK_MHZ:.1f} us (topk at {(feed - t0) / AICLK_MHZ:.1f},"
            f" stream end {(max(st) - t0) / AICLK_MHZ:.1f}, min {(min(st) - t0) / AICLK_MHZ:.1f})"
        )
    print(
        f"XSPEED B={B} rpb={rpb} {kw} union={n}: {byt / 1e6:.2f} MB/chip, floor {byt / 512e3:.1f} us; host {us:.1f} us/program, trace {tus:.1f} us/replay;"
        f" {' | '.join(lines)}",
        flush=True,
    )


if __name__ == "__main__":
    m = open_mesh(trace_region_size=1 << 20)
    try:
        if sys.argv[1:2] == ["fidcmp"]:  # the same routes / weights at each fidelity: bitwise vs HiFi4, error vs fp32
            for B in (1, 32):
                res = {}
                for fid in ("hifi4", "hifi3", "hifi2", "lofi"):
                    b, x, ids, wts, xp, n = build(m, B, skew=2.0 if B > 1 else 1.0, rpb=4, tiny=True, fidelity=fid)
                    b.build().run()
                    y, ref = xp.result(0, B).float(), xp.reference(x, ids, wts, 0).float()
                    res[fid] = y
                    d = (y - ref).abs()
                    print(f"FIDCMP B={B} {fid}: vs fp32 max|err|/max {d.max().item() / ref.abs().max().item():.5f} rel rms"
                          f" {(d.pow(2).mean() / ref.pow(2).mean()).sqrt().item():.6f}; vs hifi4 identical"
                          f" {torch.equal(y, res['hifi4'])} max|diff| {(y - res['hifi4']).abs().max().item():.3e}",
                          flush=True)  # fmt: skip
                    gc.collect()
        elif sys.argv[1:2] == ["speed"]:
            variants = [tuple(int(v) for v in x.split(":")) for x in os.environ.get("QMK_XV", "2:4,8:4,8:1").split(",")]
            cases = {"1": (1, 1.0), "32": (32, 2.0), "32u": (32, 1.0)}
            for B, skew in [cases[c] for c in os.environ.get("QMK_XB", "1,32,32u").split(",")]:
                for rpb in [int(v) for v in os.environ.get("QMK_RPBS", "3,4").split(",")]:
                    for ks, block in variants:
                        for fid in os.environ.get("QMK_XFID", "hifi4").split(","):
                            speed(m, B, skew, rpb=rpb, ks=ks, block=block, fidelity=fid)
                            gc.collect()
        else:
            B = int(sys.argv[1])
            ks, block = (int(v) for v in os.environ.get("QMK_XV", "2:4").split(":"))
            b, x, ids, wts, xp, n = build(m, B, skew=2.0 if B > 1 else 1.0, tiny=True, ks=ks, block=block)
            b.build().run()
            check(f"experts B{B} union {n}", xp.result(0, B), xp.reference(x, ids, wts, 0))
    finally:
        ttnn.close_mesh_device(m)
