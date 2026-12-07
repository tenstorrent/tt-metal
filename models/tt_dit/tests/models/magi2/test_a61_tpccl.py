# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a61 (stage 4): the preview's TP collectives on the row-split residual at full size (14,592 rows per SP device,
TP 4), isolated, random data. Current path vs alternatives, timed in one session, outputs compared:

  out side (row-parallel linear + reduce-scatter along the rows):
    cur  : matmul [R, Kl] @ W_t [Kl, 3072] -> ttnn.reduce_scatter dim 2
    a2a  : all-to-all of the input (rows split, columns gathered) -> [R / 4, 4 Kl] @ W_full (W_t stacked in TP order)
  in side (all-gather along the rows + column-parallel linear):
    cur  : all_gather rows [R / 4, 3072] -> [R, 3072] -> matmul @ W_t [3072, N]
    agmm : all-to-all rows -> columns ([R / 4, 3072] -> [R, 768]) -> all_gather_minimal_matmul_async (K gather)

Writes a61_tpccl.json."""

import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH, _pcc

R, D = 14592, 3072


def _layout(mesh_device):
    from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout
    from models.tt_dit.parallel.manager import CCLManager

    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, 1, 0)


def _tp_tensor(mesh_device, t: torch.Tensor) -> ttnn.Tensor:
    """t [4, 1, r, c] -> TP device i holds t[i] (replicated over SP)."""
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None)))  # fmt: skip


def _per_tp(t: ttnn.Tensor) -> list[torch.Tensor]:
    """device tensors of SP column 0, TP order."""
    devs = ttnn.get_device_tensors(t)
    cols = tuple(t.device().shape)[1]
    return [ttnn.to_torch(devs[i * cols]).float() for i in range(len(devs) // cols)]


def _drop(y):
    for t in y if isinstance(y, (list, tuple)) else [y]:
        if isinstance(t, ttnn.Tensor) and t.is_allocated():
            ttnn.deallocate(t)


@MESH
@pytest.mark.timeout(900)
def test_tpccl(mesh_device):
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.utils.matmul import get_agmm_config

    lay = _layout(mesh_device)
    ccl = lay.ccl_manager
    tp = lay.tp
    compute = lm.hifi4(mesh_device)
    reps = int(os.environ.get("MAGI2_A61_REPS", "10"))
    grid = mesh_device.compute_with_storage_grid_size()
    out = {}

    def timed(fn):
        y = fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            _drop(y)
            y = fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) / reps * 1000, 4), y

    a2a = lay.tp_all_to_all  # (x, split_dim, cat_dim)

    gen = torch.Generator().manual_seed(0)
    mm_cfgs = [None, ("mm", 12, 10, 8, 8, 8, 2, 2), ("mm", 12, 10, 8, 8, 4, 1, 4), ("mm", 12, 10, 16, 8, 4, 1, 4),
               ("mm", 12, 10, 4, 8, 8, 2, 2)]  # fmt: skip

    def mm(x, w, cfg):
        return lm.matmul(x, w, compute=compute, dtype=ttnn.bfloat16) if cfg is None else \
            lm.run_mm_cfg(x, w, cfg, compute, ttnn.bfloat16)  # fmt: skip

    def chain(first, second):
        """second(first()), first's output freed."""
        def run():
            a = first()
            b = second(a)
            ttnn.deallocate(a)
            return b
        return run

    # ---- out side: attention proj (Kl 768) and MoE output K-concat (Kl 2048)
    for name, kl in (("attn_proj", 768), ("moe_out", 2048)):
        res = {}
        xt = torch.randn(tp, 1, R, kl, generator=gen)
        wt = torch.randn(tp, 1, kl, D, generator=gen) / (tp * kl) ** 0.5
        x, w = _tp_tensor(mesh_device, xt), _tp_tensor(mesh_device, wt)
        w_full = lay.full_k_weight(w)
        res["w_full_ok"] = bool(torch.equal(_per_tp(w_full)[1].reshape(-1, D), wt.reshape(tp * kl, D).bfloat16().float()))
        ref = (xt.double() @ wt.double()).sum(0)[0]  # [R, D]
        res["mm_only"], y = timed(lambda: mm(x, w, None))
        res["rs_only"], yr = timed(lambda: lm.reduce_scatter(ccl, y, dim=2, mesh_axis=lay.tp_axis))
        _drop(yr)
        _drop(y)
        res["cur"], y_cur = timed(chain(lambda: mm(x, w, None),
                                        lambda a: lm.reduce_scatter(ccl, a, dim=2, mesh_axis=lay.tp_axis)))
        got = _per_tp(y_cur)
        res["cur_pcc_vs_fp64"] = [round(_pcc(g, ref[i * R // tp:(i + 1) * R // tp].float()), 7) for i, g in enumerate(got)]
        try:
            res["a2a_only"], ya = timed(lambda: a2a(x, 2, 3))
            res["a2a_shape"] = list(ya.shape)
            for cfg in mm_cfgs:
                try:
                    ms, yn = timed(lambda cfg=cfg: mm(ya, w_full, cfg))
                    res[f"fullk_mm {cfg}"] = ms
                    _drop(yn)
                except Exception as e:  # noqa: BLE001
                    res[f"fullk_mm {cfg}"] = f"err {type(e).__name__}: {str(e)[:120]}"
            _drop(ya)
            res["new"], y_new = timed(chain(lambda: a2a(x, 2, 3), lambda a: mm(a, w_full, None)))
            new = _per_tp(y_new)
            res["new_pcc_vs_fp64"] = [round(_pcc(g, ref[i * R // tp:(i + 1) * R // tp].float()), 7) for i, g in enumerate(new)]
            res["new_pcc_vs_cur"] = [round(_pcc(a, b), 7) for a, b in zip(new, got)]
            _drop(y_new)
            # layout path (matmul_sum with TP_A2A)
            lm.TP_A2A["on"], lay.rs_only, lay.rs_rows = True, True, True
            res["matmul_sum"], y_new = timed(lambda: lay.matmul_sum(x, w, compute))
            res["matmul_sum_pcc_vs_cur"] = [round(_pcc(a, b), 7) for a, b in zip(_per_tp(y_new), got)]
            _drop(y_new)
        except Exception as e:  # noqa: BLE001
            res["a2a_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        lay.rs_only, lay.rs_rows = False, False
        # MMRS (reduce-scatter along the columns, fused) + all-to-all columns -> rows
        try:
            from models.tt_dit.utils.matmul import get_fused_mmrs_config

            w2 = ttnn.reshape(w, [kl, D])
            params = get_fused_mmrs_config(R, kl, D, grid, ccl.num_links)
            res["mmrs_params"] = str(params)

            def mmrs():
                l1 = params.get("mm_window_blocks") is not None
                return ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
                    input_tensor=x, weight_tensor=w2, dim=3,
                    multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(lay.tp_axis), **params,
                    memory_config_mm=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED,
                                                       ttnn.BufferType.L1 if l1 else ttnn.BufferType.DRAM),
                    rs_intermediate_mem_config=ttnn.DRAM_MEMORY_CONFIG, rs_output_mem_config=ttnn.DRAM_MEMORY_CONFIG,
                    topology=ccl.topology, cluster_axis=lay.tp_axis, compute_kernel_config=compute,
                    barrier_semaphore=ccl.get_barrier_semaphore(lay.tp_axis), using_persistent_buffers=False,
                    dtype=ttnn.bfloat16, mm_progress_counters=ccl.get_mm_progress_counters_buffer(),
                    mm_credit_counters=ccl.get_mm_credit_counters_buffer() if l1 else None)[1]  # fmt: skip

            res["mmrs_only"], ym = timed(mmrs)
            _drop(ym)
            res["mmrs_a2a"], ym = timed(chain(mmrs, lambda a: a2a(a, 2, 3)))
            res["mmrs_a2a_shape"] = list(ym.shape)
            res["mmrs_a2a_pcc_vs_cur"] = [round(_pcc(a, b), 7) for a, b in zip(_per_tp(ym), got)]
            _drop(ym)
        except Exception as e:  # noqa: BLE001
            res["mmrs_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        _drop(y_cur)
        for t in (x, w):
            ttnn.deallocate(t)
        out[name] = res
        logger.info(f"A61 {name} {json.dumps(res, default=str)}")

    # ---- in side: qkv (N 2304), qkv + gate head (N 2432), MoE split (N 768)
    for name, n in (("qkv", 2304), ("moe_in", 768)):
        res = {}
        xt = torch.randn(tp, 1, R // tp, D, generator=gen)
        wt = torch.randn(tp, 1, D, n, generator=gen) / D**0.5
        x, w = _tp_tensor(mesh_device, xt), _tp_tensor(mesh_device, wt)
        xf = xt.reshape(R, D).double()
        refs = [(xf @ wt[i, 0].double()).float() for i in range(tp)]
        res["ag_only"], y = timed(lambda: lay.rows_full(x))
        _drop(y)
        xg = lay.rows_full(x)
        res["mm_only"], y = timed(lambda: mm(xg, w, None))
        _drop(y)
        ttnn.deallocate(xg)
        res["cur"], y = timed(chain(lambda: lay.rows_full(x), lambda a: mm(a, w, None)))
        got = _per_tp(y)
        res["cur_pcc_vs_fp64"] = [round(_pcc(g, r), 7) for g, r in zip(got, refs)]
        _drop(y)
        try:
            res["a2a_only"], xc = timed(lambda: a2a(x, 3, 2))
            res["a2a_shape"] = list(xc.shape)
            m, k = xc.padded_shape[-2], D
            for mode in ("rules", "rules_nt"):
                ft = mode == "rules"
                try:
                    core_grid, mcfg, nw = get_agmm_config(m, k, n, full_grid=grid, cluster_size=tp,
                                                          num_links=ccl.num_links, force_transpose=ft)  # fmt: skip
                    res[f"agmm_cfg_{mode}"] = str(mcfg)

                    last = {}

                    def agmm(ft=ft, mcfg=mcfg, nw=nw, last=last):
                        buf = last["buf"] = ccl.get_ag_ping_pong_buffer(xc.shape, -1, lay.tp_axis, dtype=xc.get_dtype())
                        return ttnn.experimental.all_gather_minimal_matmul_async(
                            input_tensor=xc, weight_tensor=w, bias_tensor=None, config=mcfg, compute_kernel_config=compute,
                            persistent_output_buffer=buf, multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(lay.tp_axis),
                            num_links=ccl.num_links, topology=ccl.topology, cluster_axis=lay.tp_axis, barrier_semaphore=None,
                            force_transpose=ft, num_workers_per_link=nw, num_buffers_per_channel=24, chunks=1,
                            dtype=ttnn.bfloat16)[0]  # fmt: skip

                    res[f"agmm_{mode}"], ya = timed(agmm)
                    new = _per_tp(ya)
                    res[f"agmm_{mode}_pcc_vs_cur"] = [round(_pcc(a, b), 7) for a, b in zip(new, got)]
                    res[f"agmm_{mode}_gathered_is_x_full"] = [
                        bool(torch.equal(g.reshape(R, D), xt.reshape(R, D).bfloat16().float())) for g in _per_tp(last["buf"])]
                    _drop(ya)
                except Exception as e:  # noqa: BLE001
                    res[f"agmm_{mode}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            _drop(xc)

            def full_new(ft=True):
                xcc = a2a(x, 3, 2)
                core_grid, mcfg, nw = get_agmm_config(xcc.padded_shape[-2], D, n, full_grid=grid, cluster_size=tp,
                                                      num_links=ccl.num_links, force_transpose=ft)  # fmt: skip
                buf = ccl.get_ag_ping_pong_buffer(xcc.shape, -1, lay.tp_axis, dtype=xcc.get_dtype())
                y = ttnn.experimental.all_gather_minimal_matmul_async(
                    input_tensor=xcc, weight_tensor=w, bias_tensor=None, config=mcfg, compute_kernel_config=compute,
                    persistent_output_buffer=buf, multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(lay.tp_axis),
                    num_links=ccl.num_links, topology=ccl.topology, cluster_axis=lay.tp_axis, barrier_semaphore=None,
                    force_transpose=ft, num_workers_per_link=nw, num_buffers_per_channel=24, chunks=1,
                    dtype=ttnn.bfloat16)[0]  # fmt: skip
                ttnn.deallocate(xcc)
                return y

            for ft in (True, False):
                try:
                    res[f"new_a2a_agmm_ft{int(ft)}"], ya = timed(lambda ft=ft: full_new(ft))
                    _drop(ya)
                except Exception as e:  # noqa: BLE001
                    res[f"new_a2a_agmm_ft{int(ft)}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        except Exception as e:  # noqa: BLE001
            res["a2a_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        for t in (x, w):
            ttnn.deallocate(t)
        out[name] = res
        logger.info(f"A61 {name} {json.dumps(res, default=str)}")

    # ---- linear_g path of rows_full_mm: local rows @ the side-by-side shards, all-to-all columns -> rows
    res = {}
    xt = torch.randn(tp, 1, R // tp, D, generator=gen)
    wt = torch.randn(tp, 1, D, 32, generator=gen) / D**0.5
    x, w = _tp_tensor(mesh_device, xt), _tp_tensor(mesh_device, wt)
    xf = xt.reshape(R, D).double()
    refs = [(xf @ wt[i, 0].double()).float() for i in range(tp)]
    xg = lay.rows_full(x)
    got = _per_tp(mm(xg, w, None))
    wn = lay.full_n_weight(w)
    res["w_full_n_shape"] = list(wn.shape)

    def gpath():
        gl = mm(x, wn, None)
        y = a2a(gl, 3, 2)
        ttnn.deallocate(gl)
        return y

    res["cur_mm"], y = timed(lambda: mm(xg, w, None))
    _drop(y)
    res["gpath"], y = timed(gpath)
    new = _per_tp(y)
    res["shape"] = list(y.shape)
    res["pcc_vs_cur"] = [round(_pcc(a, b), 7) for a, b in zip(new, got)]
    res["pcc_vs_fp64"] = [round(_pcc(a, b), 7) for a, b in zip(new, refs)]
    out["gate"] = res
    logger.info(f"A61 gate {json.dumps(res, default=str)}")

    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a61_tpccl.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    logger.info(f"A61 SUMMARY {json.dumps(out, default=str)}")
