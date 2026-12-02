# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WA.2 (op-level probe on the mesh, no model load): wo_a's ttnn.bringup.grouped_matmul as the model calls it today
(8 groups x [rows, 4096] @ [4096, 1024], bfp8 x and weights, the model's output dtype, ATTN_FIDELITY / fp32 DEST, the
tuned knobs mm.gmm_knobs) at 256 and 160 rows a chip.

Step 0 (WOA_BANK_DESIGN.md section 7, OV-76): today's op with the diagnostic stubs (no weight reads, no compute, no x
read / multicast): if no-weight-reads runs >= 0.9 x today at 256 rows, wo_a is not weight-read bound and the bank layout
cannot pay (KILL). Records woa_us_today_<rows>, woa_repeat_diff_today_<rows> (today's output, two runs on fresh
buffers, max abs diff), woa_host_us_today_<rows> and woa_stub_us_<stub>_<rows>.

Steps 1 and 2 (the bank path and its knob sweep, run through the prepared-program route on the pre-port Python
program, NC.1's grouped_matmul_ttnn/generic) were removed with that route (P1.8 / CL.1); their numbers stand in
results/WA.2*.md. tests/woa/test_qbob_bank_probe.py uses this file's helpers.

Device us a call: the real-time profiler (slowest chip, ITERS calls a section); host us: ITERS warm calls back to
back, perf_counter, no sync between them.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/woa/test_woa_probe.py"
"""

from __future__ import annotations

import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.core.metrics import record
from models.demos.common.bringup.testing import profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tt import mm_configs as mm
from models.demos.deepseek_v41_flash_d_p.tt.common import attn_compute_config, bf16_activations, gemm_dtype
from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid

BATCH_SHARED = True  # (a mesh-only op probe: the resident runner's held mesh, 0 model loads)
G, K, N = 8, 4096, 1024
ROWS = (256, 160)
ITERS = 20
STUBS = ("no_w", "no_compute", "no_x")
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _rep(mesh, t, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chips(t) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _maxdiff(a, b) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(_chips(a), _chips(b)))


class Case:
    """One row count: fixed-seed x and w on the mesh, the model's dtypes, config and knobs."""

    def __init__(self, mesh, rows: int):
        self.mesh, self.rows = mesh, rows
        g = torch.Generator().manual_seed(rows)
        self.xt = torch.randn(1, G, rows, K, generator=g)
        self.wt = torch.randn(1, G, K, N, generator=g) / K**0.5
        self.x = _rep(mesh, self.xt, gemm_dtype())  # (GEMM_INPUTS: wo_a's input)
        self.w = _rep(mesh, self.wt, ttnn.bfloat8_b)  # (DENSE_WEIGHTS: the fp8 checkpoint's bfp8)
        self.ydt = gemm_dtype() if bf16_activations() else ttnn.float32  # (attention._out_wo, glue on)
        self.ckc = attn_compute_config(mesh)
        self.grid = max_grid(mesh)
        self.bw, self.depth, self.rt = mm.gmm_knobs(tuple(self.x.shape), tuple(self.w.shape))

    def today(self, diag=(), **kw):
        a = dict(block_w=self.bw, depth=self.depth, rt=self.rt)
        a.update(kw)
        return ttnn.bringup.grouped_matmul(
            self.x, self.w, dtype=self.ydt, compute_kernel_config=self.ckc, max_grid=self.grid, diag=diag, **a
        )


def time_us(mesh, cands: list) -> dict:
    """cands: [(tag, fn)], fn() -> an output tensor (freed here). Device us a call of each (rt profiler, slowest chip,
    ITERS calls in one section) and the per-chip us ({tag: (us, {chip: us})})."""
    for _, fn in cands:  # (warm: every program built before the profiler starts)
        ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh)
    profiler.enable(mesh, rt=True)
    try:
        for tag, fn in cands:
            profiler.signpost(tag)
            outs = [fn() for _ in range(ITERS)]
            profiler.signpost("gap")
            ttnn.synchronize_device(mesh)
            for o in outs:
                ttnn.deallocate(o)
        profiler.signpost("end")
        profiler.finish_rt()
        prof = profiler.result()
    finally:
        profiler.disable()
    res = {}
    for tag, _ in cands:
        per = {c: ns / ITERS / 1e3 for c, ns in prof["kernel_ns_dev"].get(tag, {}).items()}
        res[tag] = (prof["kernel_ns"].get(tag, float("nan")) / ITERS / 1e3, per)
    return res


def host_us(mesh, fn) -> float:
    ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    outs = [fn() for _ in range(ITERS)]
    t1 = time.perf_counter()
    ttnn.synchronize_device(mesh)
    for o in outs:
        ttnn.deallocate(o)
    return (t1 - t0) / ITERS * 1e6


_CASES = {}


def cases(mesh) -> dict:
    """The row counts' inputs, built once a mesh (the tests share them)."""
    if mesh is None:
        pytest.skip("device probe")
    if _CASES.get("mesh") is not mesh:
        _CASES.clear()
        _CASES.update(mesh=mesh, rows={r: Case(mesh, r) for r in ROWS})
    return _CASES["rows"]


@mesh_parametrize
def test_woa_today_and_stubs(mesh_device):
    """Step 0: today's call, its repeat, and the three diagnostic stubs at 256 and 160 rows."""
    mesh = mesh_device
    for rows, c in cases(mesh).items():
        a, b = c.today(), c.today()
        rep = _maxdiff(a, b)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        record(f"woa_repeat_diff_today_{rows}", rep)
        cands = [("today", c.today)] + [(s, lambda s=s, c=c: c.today(diag=(s,))) for s in STUBS]
        t = time_us(mesh, [(f"r{rows}/{tag}", fn) for tag, fn in cands])
        us_today = t[f"r{rows}/today"][0]
        record(f"woa_us_today_{rows}", round(us_today, 2), knobs=[c.bw, c.depth, c.rt])
        record(f"woa_host_us_today_{rows}", round(host_us(mesh, c.today), 1))
        print(f"[wa2] rows {rows} knobs bw{c.bw} d{c.depth} rt{c.rt}: today {us_today:.2f} us, repeat diff {rep}")
        for s in STUBS:
            us = t[f"r{rows}/{s}"][0]
            record(f"woa_stub_us_{s}_{rows}", round(us, 2))
            print(f"[wa2]   stub {s}: {us:.2f} us ({us / us_today:.3f} x today)")
        per = t[f"r{rows}/today"][1]
        if per:
            print(f"[wa2]   today per chip: min {min(per.values()):.2f} max {max(per.values()):.2f} us")
        assert rep == 0.0, f"today's grouped_matmul not repeatable at {rows} rows: {rep}"
