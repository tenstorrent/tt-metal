# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""AS.1 (overseer, WD.1 pick 3): the attention matmuls re-swept on the Galaxy up to 110 matmul cores, op level, no model.

The four calls as the model runs them (ATTN_SP32_PROJ, replicated weights, attn_compute_config: HiFi2, fp32 DEST), at
256 (8192 chunk, single and packed 4x2k) and 160 (5120 chunk) rows a chip:
  wq_b  x [rows, 1280] bfp8 @ [1280, 32768] bfp8 -> bf16: shipped = the G = 1 bank path (WQB_BANK_KNOBS, 88 cores)
  wo_a  x [8, rows, 4096] bfp8 @ 8 x [4096, 1024] bfp8 -> bfp8 (concat_out): shipped = bank band 10 (80 cores)
  wo_b  x [rows, 8192] bfp8 @ [8192, 5120] bfp8 -> bf16: shipped = mm_configs (GALAXY256 1D / GALAXY160 1D, 80 cores)
  q_a   x [rows, 5120] bfp8 @ [5120, 1792] bfp8 -> bf16: shipped = mm_configs (GALAXY256 2D 10x8 / GALAXY160 1D)
Candidates: the bank paths with ``fill`` (gmm_bank.plan: the grid rows the bank rows leave free as extra clusters, up
to MAX_WORKER_CORES = 110 matmul cores; the same block_w = the same K order), and stock program configs that use more
than 88 cores for wo_b / q_a. Each candidate: device us a call (rt profiler, slowest chip, 20 calls), the wall a call
(50 calls queued back to back, one sync: the clock-drop-proof number, DS41-505), max |diff| vs the shipped config on
every chip (bit-identity, P.23's method), and its repeat (must be 0).

Records as1_us_<site>_<rows>_<cand>, as1_wall_us_<site>_<rows>_<cand>, as1_diff_<site>_<rows>_<cand>,
as1_best_<site>_<rows> (the fastest bit-identical candidate by wall, cfg in the record).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_as1_attn_mm_probe.py"
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from ttnn.bringup.ds41.host import gmm_bank as bank

import ttnn
from models.demos.common.bringup.core.metrics import record
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.deepseek_v41_flash_d_p.tests.woa.probe_common import _maxdiff, _rep, time_us
from models.demos.deepseek_v41_flash_d_p.tt import mm_configs as mm
from models.demos.deepseek_v41_flash_d_p.tt.common import act_dtype, attn_compute_config, gemm_dtype
from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

BATCH_SHARED = True  # (a mesh-only op probe: the resident runner's held mesh, 0 model loads)
BATCH_LAYERS = "none"
DRAM = ttnn.DRAM_MEMORY_CONFIG
ROWS = tuple(int(r) for r in os.environ.get("AS1_ROWS", "256,160").split(","))
SITES = tuple(os.environ.get("AS1_SITES", "wq_b,wo_a,wo_b,q_a").split(","))
WALL_CALLS = 50


def _wall_us(mesh, fn, n=WALL_CALLS) -> float:
    ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    outs = [fn() for _ in range(n)]
    ttnn.synchronize_device(mesh)
    t = (time.perf_counter() - t0) / n * 1e6
    for o in outs:
        ttnn.deallocate(o)
    return t


def _fill_plan(mesh, G, K, N, cap, shape, grid):
    """gmm_bank.plan(fill=True), or None in a tree without the option (AS.1's no_gain revert removes it; the shipped
    rows and the stock candidates still run)."""
    try:
        return bank.plan(mesh, G, K, N, cap, 11, shape=shape, grid=grid, fill=True)
    except TypeError:
        return None


def _ok(fn) -> str | None:
    try:
        ttnn.deallocate(fn())
        return None
    except Exception as ex:  # (a refusal or an L1 overflow of one candidate: reported, not fatal)
        return str(ex).splitlines()[0][:200]


class Site:
    """One call's inputs and its candidates {name: fn}; ``cands['shipped']`` is today's call."""

    def __init__(self, mesh, name: str, rows: int):
        self.mesh, self.name, self.rows = mesh, name, rows
        self.ckc = attn_compute_config(mesh)
        self.grid = max_grid(mesh)
        self.cap = self.grid.x * self.grid.y if self.grid is not None else 10**9
        g = torch.Generator().manual_seed(rows * 7 + len(name))
        self.keep = []
        self.cands = {}
        getattr(self, "_" + name)(g)

    def _t(self, t, dtype):
        r = _rep(self.mesh, t, dtype)
        self.keep.append(r)
        return r

    # ---------------------------------------------------------------- wq_b (G = 1 bank path)
    def _wq_b(self, g):
        K, N = 1280, 32768
        wt = torch.randn(1, 1, K, N, generator=g) / K**0.5
        x = self._t(torch.randn(1, 1, self.rows, K, generator=g), gemm_dtype())
        sh, cores, bw, depth, wi, xa = mm.wqb_bank_knobs(self.rows)
        lays = {"shipped": bank.plan(self.mesh, 1, K, N, self.cap, cores, shape=sh, grid=self.grid)}
        for s in ("rect", "row"):
            lays[f"fill_{s}"] = _fill_plan(self.mesh, 1, K, N, self.cap, s, self.grid)
        for ln, lay in lays.items():
            if lay is None:
                print(f"[as1] wq_b {self.rows}: no layout {ln}")
                continue
            wb = bank.upload(wt, lay, self.mesh)
            self.keep.append(wb)
            print(f"[as1] wq_b {self.rows}: {ln} {len(lay.slots)} cores, pn max {lay.pn_max}, {len(lay.rect)} clusters")
            knobs = [(bw, depth, wi, xa)] if ln == "shipped" else [
                (b, d, w_, 1) for b in (bw, 8) for d in (3, 4) for w_ in (1, 2) if w_ <= d
            ]  # fmt: skip
            for b, d, w_, a in knobs:
                nm = "shipped" if ln == "shipped" else f"{ln}_bw{b}_d{d}_wi{w_}"
                self.cands[nm] = lambda x=x, wb=wb, lay=lay, b=b, d=d, w_=w_, a=a: ttnn.bringup.ds41.grouped_matmul(
                    x, wb, w_layout=lay, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, max_grid=self.grid,
                    block_w=b, depth=d, w_inflight=w_, x_ahead=a, one_group=True,
                )  # fmt: skip

    # ---------------------------------------------------------------- wo_a (G = 8 bank path, concat_out)
    def _wo_a(self, g):
        G, K, N = 8, 4096, 1024
        wt = torch.randn(1, G, K, N, generator=g) / K**0.5
        x = self._t(torch.randn(1, G, self.rows, K, generator=g), gemm_dtype())
        bw, _, rt = mm.gmm_knobs((1, G, self.rows, K), (1, G, K, N))
        bd, wi, xa = mm.woa_bank_knobs((1, G, self.rows, K))
        lays = {
            "shipped": bank.plan(
                self.mesh, G, K, N, self.cap, settings.get("WOA_BANK_CORES"), shape=settings.get("WOA_BANK_SHAPE"),
                grid=self.grid,
            )
        }  # fmt: skip
        for s in ("rect", "row"):
            lays[f"fill_{s}"] = _fill_plan(self.mesh, G, K, N, self.cap, s, self.grid)
        ydt = gemm_dtype()
        for ln, lay in lays.items():
            if lay is None:
                print(f"[as1] wo_a {self.rows}: no layout {ln}")
                continue
            wb = bank.upload(wt, lay, self.mesh)
            self.keep.append(wb)
            print(f"[as1] wo_a {self.rows}: {ln} {len(lay.slots)} cores, pn max {lay.pn_max}, {len(lay.rect)} clusters")
            knobs = [(bd, wi, xa)] if ln == "shipped" else [(d, w_, 1) for d in (2, 4) for w_ in (1, 2) if w_ <= d]
            for d, w_, a in knobs:
                nm = "shipped" if ln == "shipped" else f"{ln}_d{d}_wi{w_}"
                self.cands[nm] = lambda x=x, wb=wb, lay=lay, d=d, w_=w_, a=a: ttnn.bringup.ds41.grouped_matmul(
                    x, wb, w_layout=lay, dtype=ydt, compute_kernel_config=self.ckc, max_grid=self.grid, block_w=bw,
                    depth=d, rt=rt, w_inflight=w_, x_ahead=a, one_group=True, concat_out=True,
                )  # fmt: skip

    # ---------------------------------------------------------------- wo_b / q_a (stock configs)
    def _stock(self, g, K, N, ydt, extra):
        w = self._t(torch.randn(1, 1, K, N, generator=g) / K**0.5, ttnn.bfloat8_b)
        x = self._t(torch.randn(1, 1, self.rows, K, generator=g), gemm_dtype())
        pc = mm.program_config(x, w, ydt, self.ckc)
        print(f"[as1] {self.name} {self.rows}: shipped {pc}")
        self.cands["shipped"] = lambda: mm._run(ttnn.linear, x, w, pc, ydt, self.ckc, DRAM)
        for nm, spec in extra:
            cfg = mm.build(spec)
            self.cands[nm] = lambda cfg=cfg: mm._run(ttnn.linear, x, w, cfg, ydt, self.ckc, DRAM)

    def _wo_b(self, g):
        Mt = self.rows // 32
        gx, gy = self.grid.x, self.grid.y
        extra = []
        # minimal_matmul on the whole 11 x 10 matmul grid (110 cores)
        for mb, kb, nb, sh, sw in ((Mt, 8, 2, 1, 2), (Mt // 2, 8, 4, 1, 4), (Mt // 2, 16, 2, 2, 2), (1, 8, 8, 1, 4)):
            if mb >= 1 and Mt % mb == 0:
                extra.append((f"min_M{mb}K{kb}N{nb}", ("minimal", dict(grid=(gx, gy), M_block_size=mb, K_block_size=kb,
                              N_block_size=nb, subblock_h=sh, subblock_w=sw))))  # fmt: skip
        # 2D: M over rows (Mt), N over all 11 columns (pn 15: 88 cores at 256 rows; 55 at 160)
        for bw in (8, 16):
            extra.append((f"2d_{gx}x{Mt}_bw{bw}", ("2d", dict(grid=(gx, Mt), in0_block_w=bw, out_subblock_h=1,
                          out_subblock_w=5, out_block_h=1, out_block_w=15, per_core_M=1, per_core_N=15,
                          transpose_mcast=False, fuse_batch=True))))  # fmt: skip
        self._stock(g, 8192, 5120, act_dtype(), extra)

    def _q_a(self, g):
        Mt = self.rows // 32
        gx, gy = self.grid.x, self.grid.y
        extra = []
        for mb, kb, nb, sh, sw in ((Mt, 8, 1, 1, 1), (Mt // 2, 8, 1, 2, 1), (1, 16, 4, 1, 4), (2, 16, 2, 2, 2)):
            if mb >= 1 and Mt % mb == 0:
                extra.append((f"min_M{mb}K{kb}N{nb}", ("minimal", dict(grid=(gx, gy), M_block_size=mb, K_block_size=kb,
                              N_block_size=nb, subblock_h=sh, subblock_w=sw))))  # fmt: skip
        # 2D on 11 columns: pn 6 -> 10 columns used; on 7 columns pn 8 (56 cores; the narrow end, for the record)
        if Mt <= gy:
            for gxx, pn in ((gx, 6), (7, 8), (gx, 5)):
                if gxx * pn >= 56 and (gxx - 1) * pn < 56:
                    extra.append((f"2d_{gxx}x{Mt}_pn{pn}", ("2d", dict(grid=(gxx, Mt), in0_block_w=32,
                                  out_subblock_h=1, out_subblock_w=pn // 2 if pn % 2 == 0 else 1, out_block_h=1,
                                  out_block_w=pn, per_core_M=1, per_core_N=pn, transpose_mcast=False,
                                  fuse_batch=True))))  # fmt: skip
        self._stock(g, 5120, 1792, ttnn.bfloat16, extra)

    def free(self):
        for t in self.keep:
            ttnn.deallocate(t)


@mesh_parametrize(timeout_s=3600)
def test_as1_attn_mm_probe(mesh_device):
    mesh = mesh_device
    if mesh is None:
        pytest.skip("device probe")
    summary = []
    for name in SITES:
        for rows in ROWS:
            s = Site(mesh, name, rows)
            tag = f"{name}_{rows}"
            cands = {}
            for nm, fn in s.cands.items():
                err = _ok(fn)
                if err is None:
                    cands[nm] = fn
                else:
                    print(f"[as1] {tag}: {nm} refused: {err}")
            assert "shipped" in cands, f"{tag}: the shipped call did not run"
            ref = cands["shipped"]()
            diffs, reps = {}, {}
            for nm, fn in cands.items():
                a, b = fn(), fn()
                diffs[nm] = _maxdiff(a, ref)
                reps[nm] = _maxdiff(a, b)
                ttnn.deallocate(a)
                ttnn.deallocate(b)
            ttnn.deallocate(ref)
            dev = {}
            for _ in range(2):  # (twice, the min: one noisy section does not decide)
                got = time_us(mesh, [(f"{tag}/{k}", fn) for k, fn in cands.items()])
                for k, v in got.items():
                    k = k[len(tag) + 1 :]
                    dev[k] = min(dev.get(k, float("inf")), v[0])
            wall = {}
            for _ in range(2):
                for nm, fn in cands.items():
                    wall[nm] = min(wall.get(nm, float("inf")), _wall_us(mesh, fn))
            for nm in sorted(cands, key=lambda k: wall[k]):
                record(f"as1_us_{tag}_{nm}", round(dev[nm], 2))
                record(f"as1_wall_us_{tag}_{nm}", round(wall[nm], 2))
                record(f"as1_diff_{tag}_{nm}", diffs[nm])
                print(
                    f"[as1] {tag}: {nm:24s} dev {dev[nm]:8.2f} us ({dev[nm] / dev['shipped']:.3f}x)  wall "
                    f"{wall[nm]:8.2f} us ({wall[nm] / wall['shipped']:.3f}x)  diff vs shipped {diffs[nm]:.3g}  "
                    f"repeat {reps[nm]:.3g}"
                )
            ok = [k for k in cands if reps[k] == 0.0]
            best = min(ok, key=lambda k: wall[k])
            record(f"as1_best_{tag}", round(wall[best], 2), cfg=best, dev_us=round(dev[best], 2),
                   shipped_wall=round(wall["shipped"], 2), shipped_dev=round(dev["shipped"], 2),
                   bit_identical=diffs[best] == 0.0)  # fmt: skip
            summary.append((tag, best, wall[best], wall["shipped"], dev[best], dev["shipped"], diffs[best]))
            assert reps["shipped"] == 0.0, f"{tag}: the shipped call is not repeatable"
            s.free()
    print("[as1] == summary (best repeatable candidate by wall)")
    for tag, best, wb, ws, db, ds, df in summary:
        print(
            f"[as1] {tag}: {best} wall {wb:.2f} vs {ws:.2f} us ({wb - ws:+.2f}); dev {db:.2f} vs {ds:.2f}; diff {df:.3g}"
        )
