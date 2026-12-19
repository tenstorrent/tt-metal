# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Temporary (not for the PR): the refiner's dense linears alone at the full-size shapes, lossless (bf16 weights,
HiFi2) and low precision (bf8 weights, LoFi), fp32 accumulation either way. Per test id:
- bounds: the all-gather and the reduce-scatter alone, the plain matmuls (no collective) at the fused ops' blockings
  and grids, the fused ops as the model calls them, on a row chunk (32768 rows) and on the whole shard (65536);
- qkv / upgate / proj / down: a blocking sweep of the fused op at a row chunk; the best ones checked against the
  current blocking's output.
Times are the mean wall time of ITERS back-to-back calls (device bound)."""

from __future__ import annotations

import itertools
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.layers_magi2 import linear_compute, reduce_scatter
from models.tt_dit.tests.models.magi2.common import GALAXY, mesh_layout
from models.tt_dit.utils.matmul import get_agmm_config, get_fused_mmrs_config

ROWS = 32768  # a row chunk of the full-size shard (65,536 rows)
ITERS = int(os.environ.get("RLIN_ITERS", "12"))
MUX = 16  # AG_MUX_BUFFERS
DRAM = ttnn.DRAM_MEMORY_CONFIG
GLU = ttnn.experimental.SwigluMode.Oai
# (K local, N) of each linear, per device: qkv + gate (all-gather matmul, two outputs), up_gate (all-gather matmul,
# fused swiglu7), proj and down (matmul + reduce-scatter)
QKV = (1024, 1568)
UPGATE = (1024, 5504)
PROJ = (1024, 4096)
DOWN = (2752, 4096)


def compute_cfg(dev, precision):
    if precision == "lossless":
        return linear_compute(dev)
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                  math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)  # fmt: skip


class Bench:
    def __init__(self, mesh_device, precision):
        self.dev, self.precision = mesh_device, precision
        self.lay = mesh_layout(mesh_device)
        self.ccl = self.lay.ccl_manager
        self.compute = compute_cfg(mesh_device, precision)
        self.wdtype = ttnn.bfloat16 if precision == "lossless" else ttnn.bfloat8_b
        self.gen = torch.Generator().manual_seed(11)
        self.grid = mesh_device.compute_with_storage_grid_size()

    def tensor(self, rows, cols, dtype=ttnn.bfloat16, scale=1.0):
        t = torch.randn(1, 1, rows, cols, generator=self.gen) * scale
        return ttnn.from_torch(t, device=self.dev, layout=ttnn.TILE_LAYOUT, dtype=dtype,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev))  # fmt: skip

    def weight(self, k, n):
        w = self.tensor(k, n, self.wdtype, scale=k**-0.5)
        return ttnn.reshape(w, [k, n])

    def timed(self, fn, iters=ITERS):
        out = fn()
        self.free(out)
        ttnn.synchronize_device(self.dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            self.free(fn())
        ttnn.synchronize_device(self.dev)
        return (time.perf_counter() - t0) / iters * 1e3

    @staticmethod
    def free(out):
        for t in out if isinstance(out, (list, tuple)) else [out]:
            ttnn.deallocate(t)

    def log(self, name, ms, extra=""):
        logger.info(f"RLIN {self.precision} {name}: {ms:.3f} ms {extra}")

    # ---- ops
    def agmm(self, x, w, cfg, workers, *, glu=False, chunk_sizes=None, mcast=False):
        ccl, lay = self.ccl, self.lay
        buf = ccl.get_ag_ping_pong_buffer(x.shape, -1, lay.tp_axis, dtype=x.dtype)
        outs = ttnn.experimental.all_gather_minimal_matmul_async(
            input_tensor=x, weight_tensor=w, bias_tensor=None, config=cfg, compute_kernel_config=self.compute,
            persistent_output_buffer=buf, multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(lay.tp_axis),
            num_links=ccl.num_links, topology=ccl.topology, cluster_axis=lay.tp_axis, barrier_semaphore=None,
            force_transpose=True, num_workers_per_link=workers, num_buffers_per_channel=MUX,
            chunks=len(chunk_sizes) if chunk_sizes else 1, chunk_sizes=chunk_sizes or [],
            swiglu_mode=GLU if glu else ttnn.experimental.SwigluMode.Off, dtype=ttnn.bfloat16, use_mcast=mcast)  # fmt: skip
        return list(outs)

    def agmm_cfg(self, m, k, n, glu):
        return get_agmm_config(m, k, n, full_grid=self.grid, cluster_size=self.lay.tp, num_links=self.ccl.num_links,
                               fuse_swiglu=glu, force_transpose=True)  # fmt: skip

    def mmrs(self, x, w, params):
        ccl, lay = self.ccl, self.lay
        l1 = params["mm_window_blocks"] is not None
        mm, out = ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
            input_tensor=x, weight_tensor=w, dim=3, multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(
                lay.tp_axis), **params, memory_config_mm=ttnn.L1_MEMORY_CONFIG if l1 else DRAM,
            rs_intermediate_mem_config=DRAM, rs_output_mem_config=DRAM, topology=ccl.topology,
            cluster_axis=lay.tp_axis, compute_kernel_config=self.compute,
            barrier_semaphore=ccl.get_barrier_semaphore(lay.tp_axis), using_persistent_buffers=False,
            dtype=ttnn.bfloat16, mm_progress_counters=ccl.get_mm_progress_counters_buffer(),
            mm_credit_counters=ccl.get_mm_credit_counters_buffer() if l1 else None,
        )  # fmt: skip
        ttnn.deallocate(mm)
        return out

    def mm(self, x, w, cfg, glu=False):
        return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg,
                                                compute_kernel_config=self.compute, dtype=ttnn.bfloat16,
                                                swiglu_mode=GLU if glu else ttnn.experimental.SwigluMode.Off)  # fmt: skip


def mm_config(m, k, n, sh, sw, gx, gy):
    return ttnn.MinimalMatmulConfig(M_block_size=m, K_block_size=k, N_block_size=n, subblock_h=sh, subblock_w=sw,
                                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))  # fmt: skip


def subblock(m, n):
    """The largest output subblock (h * w <= 4 with fp32 accumulation) dividing the block."""
    best = (1, 1)
    for h, w in itertools.product((2, 1, 4), (2, 1, 4)):
        if h * w <= 4 and m % h == 0 and n % w == 0 and h * w > best[0] * best[1]:
            best = (h, w)
    return best


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def dev0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


@GALAXY
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("precision", ["lossless", "low"])
def test_rlin_bounds(mesh_device, precision):
    b = Bench(mesh_device, precision)
    lay, ccl = b.lay, b.ccl
    for rows in (ROWS, 2 * ROWS):
        x = b.tensor(rows, 1024)
        b.log(f"all_gather [{rows}, 1024] -> 4096",
              b.timed(lambda: ccl.all_gather(x, dim=3, mesh_axis=lay.tp_axis, use_hyperparams=True)))  # fmt: skip
        y = b.tensor(rows, 4096)
        b.log(f"reduce_scatter [{rows}, 4096] -> 1024",
              b.timed(lambda: reduce_scatter(ccl, y, dim=3, mesh_axis=lay.tp_axis)))  # fmt: skip
        ttnn.deallocate(y)
        # the fused all-gather matmuls at their current blockings
        for name, (kl, n), glu, cs in (("qkv", QKV, False, [1536, 32]), ("upgate", UPGATE, True, None)):
            w = b.weight(4 * kl, n)
            grid, cfg, workers = b.agmm_cfg(ROWS, 4 * kl, n, glu)  # the model takes the chunk's blocking
            ms = b.timed(lambda: b.agmm(x, w, cfg, workers, glu=glu, chunk_sizes=cs))
            b.log(f"agmm {name} M {rows} blocks ({cfg.M_block_size},{cfg.K_block_size},{cfg.N_block_size}) grid "
                  f"{grid.x}x{grid.y} workers {workers}", ms)  # fmt: skip
            ms = b.timed(lambda: b.agmm(x, w, cfg, workers, glu=glu, chunk_sizes=cs, mcast=True))
            b.log(f"agmm {name} M {rows} mcast", ms)
            xf = b.tensor(rows, 4 * kl)
            for gy in (grid.y, 10):
                c = mm_config(cfg.M_block_size, cfg.K_block_size, cfg.N_block_size, cfg.subblock_h, cfg.subblock_w,
                              grid.x, gy)  # fmt: skip
                try:
                    ms = b.timed(lambda: b.mm(xf, w, c, glu))
                    b.log(f"minimal_matmul {name} M {rows} (no gather) grid {grid.x}x{gy}", ms)
                except Exception as e:  # noqa: BLE001
                    b.log(f"minimal_matmul {name} M {rows} grid {grid.x}x{gy} FAILED {str(e)[:120]}", 0)
            ttnn.deallocate(xf)
            ttnn.deallocate(w)
        ttnn.deallocate(x)
        for name, (kl, n) in (("proj", PROJ), ("down", DOWN)):
            xk = b.tensor(rows, kl)
            w = b.weight(kl, n)
            params = get_fused_mmrs_config(rows, kl, n, b.grid, ccl.num_links)
            cfg = params["config"]
            ms = b.timed(lambda: b.mmrs(xk, w, params))
            b.log(f"mmrs {name} M {rows} blocks ({cfg.M_block_size},{cfg.K_block_size},{cfg.N_block_size}) window "
                  f"{params['mm_window_blocks']}", ms)  # fmt: skip
            gx, gy = cfg.compute_with_storage_grid_size.x, cfg.compute_with_storage_grid_size.y
            for g in (gy, 10):
                c = mm_config(cfg.M_block_size, cfg.K_block_size, cfg.N_block_size, cfg.subblock_h, cfg.subblock_w,
                              gx, g)  # fmt: skip
                try:
                    ms = b.timed(lambda: b.mm(xk, w, c))
                    b.log(f"minimal_matmul {name} M {rows} (no reduce-scatter) grid {gx}x{g}", ms)
                except Exception as e:  # noqa: BLE001
                    b.log(f"minimal_matmul {name} M {rows} grid {gx}x{g} FAILED {str(e)[:120]}", 0)
            ttnn.deallocate(xk)
            ttnn.deallocate(w)
        # the row chunking's copies: two row slices of the input, a concat of two outputs
        if rows == ROWS:
            xs = b.tensor(2 * ROWS, 1024)
            b.log("slice [65536, 1024] -> 2 x 32768",
                  b.timed(lambda: [ttnn.slice(xs, [0, 0, a, 0], [1, 1, a + ROWS, 1024]) for a in (0, ROWS)]))  # fmt: skip
            parts = [b.tensor(ROWS, 1536), b.tensor(ROWS, 1536)]
            b.log("concat 2 x [32768, 1536]", b.timed(lambda: ttnn.concat(parts, dim=2)))
            b.free(parts)
            ttnn.deallocate(xs)


def _agmm_sweep(b, name, kl, n, glu, cs, candidates):
    x = b.tensor(ROWS, 1024)
    w = b.weight(4 * kl, n)
    grid, base_cfg, workers = b.agmm_cfg(ROWS, 4 * kl, n, glu)
    ref = b.agmm(x, w, base_cfg, workers, glu=glu, chunk_sizes=cs)
    ref0 = [dev0(t) for t in ref]
    b.free(ref)
    results = []
    for mb, kb, nb, mcast, gy, *sub in candidates:
        sh, sw = sub[0] if sub else subblock(mb, nb)
        cfg = mm_config(mb, kb, nb, sh, sw, grid.x, gy)
        tag = f"agmm {name} blocks ({mb},{kb},{nb}) sub ({sh},{sw}) grid {grid.x}x{gy} mcast {mcast}"
        try:
            ms = b.timed(lambda: b.agmm(x, w, cfg, workers, glu=glu, chunk_sizes=cs, mcast=mcast))
        except Exception as e:  # noqa: BLE001 -- a blocking that does not fit is skipped
            b.log(f"{tag} FAILED {str(e).splitlines()[0][:160]}", 0)
            continue
        b.log(tag, ms)
        results.append((ms, tag, cfg, mcast))
    results.sort(key=lambda r: r[0])
    for ms, tag, cfg, mcast in results[:6]:
        out = b.agmm(x, w, cfg, workers, glu=glu, chunk_sizes=cs, mcast=mcast)
        p = min(pcc(dev0(t), r) for t, r in zip(out, ref0))
        b.free(out)
        b.log(f"BEST {tag}", ms, f"pcc vs current {p:.6f}")


def _mmrs_sweep(b, name, kl, n, candidates):
    xk = b.tensor(ROWS, kl)
    w = b.weight(kl, n)
    base = get_fused_mmrs_config(ROWS, kl, n, b.grid, b.ccl.num_links)
    ref = b.mmrs(xk, w, base)
    ref0 = dev0(ref)
    ttnn.deallocate(ref)
    results = []
    for gy, workers, mb, kb, nb, cw, window in candidates:
        sh, sw = subblock(mb, nb)
        params = {
            "reduce_scatter_core_grid_offset": ttnn.CoreCoord(0, gy),
            "num_links": b.ccl.num_links,
            "config": mm_config(mb, kb, nb, sh, sw, 12, gy),
            "num_buffers_per_channel": None,
            "chunk_width_in_mm_blocks": cw,
            "num_workers_per_link": workers or (10 - gy) * 12 // (2 * b.ccl.num_links) - 1,  # get_params' default
            "mm_window_blocks": window,
        }
        tag = f"mmrs {name} grid 12x{gy} workers {workers} blocks ({mb},{kb},{nb}) sub ({sh},{sw}) cw {cw} window {window}"
        try:
            ms = b.timed(lambda: b.mmrs(xk, w, params))
        except Exception as e:  # noqa: BLE001
            b.log(f"{tag} FAILED {str(e).splitlines()[0][:160]}", 0)
            continue
        b.log(tag, ms)
        results.append((ms, tag, params))
    results.sort(key=lambda r: r[0])
    for ms, tag, params in results[:6]:
        out = b.mmrs(xk, w, params)
        p = pcc(dev0(out), ref0)
        ttnn.deallocate(out)
        b.log(f"BEST {tag}", ms, f"pcc vs current {p:.6f}")


@GALAXY
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("precision", ["lossless", "low"])
@pytest.mark.parametrize("linear", ["qkv", "upgate"])
def test_rlin_agmm_sweep(mesh_device, precision, linear):
    b = Bench(mesh_device, precision)
    if linear == "qkv":  # 49 N tiles: 6 a core on 9 rows
        cands = [(mb, kb, nb, mc, 9) for mb in (4, 8, 10, 16) for kb in (4, 8, 16) for nb in (3, 6) for mc in (False, True)]
        _agmm_sweep(b, "qkv", *QKV, False, [1536, 32], cands)
    else:  # 172 N tiles (86 swiglu pairs): 20 a core on 9 rows
        # a core's whole N width (20) in one block: in0 read once (first sweep: (8, 8, 20) sub (1, 4) best)
        cands = [(mb, kb, 20, mc, 9, sub) for mb in (8, 10, 12, 16) for kb in (4, 8) for mc in (False, True)
                 for sub in ((1, 4), (2, 2))]  # fmt: skip
        _agmm_sweep(b, "upgate", *UPGATE, True, None, cands)


@GALAXY
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("precision", ["lossless", "low"])
@pytest.mark.parametrize("linear", ["proj", "down", "down88"])
def test_rlin_mmrs_sweep(mesh_device, precision, linear):
    b = Bench(mesh_device, precision)
    kl, n = {"proj": PROJ, "down": DOWN, "down88": (2816, 4096)}[linear]
    kbs = (2, 4, 8) if linear != "down" else (1, 2)
    cands = [(8, None, mb, kb, nb, cw, win) for mb in (4, 6, 8) for kb in kbs for nb in (4, 8, 16)
             for cw, win in ((1, 2), (2, 2))]  # fmt: skip
    cands += [(gy, None, mb, kbs[-1], nb, 1, win) for gy in (7, 8) for mb in (6, 8) for nb in (8, 16) for win in (5, None)]
    _mmrs_sweep(b, linear, kl, n, cands)
