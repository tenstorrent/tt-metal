# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a67 (stage 4): the ring2 MoE block's collectives and layout ops at the full preview size (3 local heads, d 256,
115,712 rows over SP 8), isolated, random data, timed in one session (host-synchronized loops):

  x all-gather over SP (tiled [1, 3, R, 256]): links 1-4, workers per link, hyperparameters; row-major 4 rows / page
  untilize of the gathered x ([3 n, 256]) vs untilize of the local rows only
  reduce-scatter over SP ([1, 3, n, 256] -> rows): links 1-4, workers per link

Outputs compared bitwise with the default configuration. Writes a67_moedata.json."""

import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH

HL, D = 3, 256
N = int(os.environ.get("MAGI2_A67_N", "115712"))


def _drop(y):
    for t in y if isinstance(y, (list, tuple)) else [y]:
        if isinstance(t, ttnn.Tensor) and t.is_allocated():
            ttnn.deallocate(t)


def _dev0(t: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


@MESH
@pytest.mark.timeout(900)
def test_a67_moedata(mesh_device):
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.parallel.manager import CCLManager

    sa = 1
    sp = tuple(mesh_device.shape)[sa]
    r = N // sp
    reps = int(os.environ.get("MAGI2_A67_REPS", "10"))
    out = {"n": N, "rows_per_device": r}

    def timed(fn):
        y = fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            _drop(y)
            y = fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) / reps * 1000, 4), y

    def record(name, fn, ref=None):
        try:
            ms, y = timed(fn)
            out[name] = ms
            if ref is not None:
                out[f"{name}_exact"] = bool(torch.equal(_dev0(y), ref))
            logger.info(f"A67 {name}: {ms} ms {out.get(f'{name}_exact', '')}")
            return y
        except Exception as e:  # noqa: BLE001
            out[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            logger.warning(f"A67 {name}: {out[f'{name}_error']}")
            return None

    gen = torch.Generator().manual_seed(0)
    xt = torch.randn(1, HL, N, D, generator=gen).bfloat16()
    x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape),
                                                           dims=(None, 2)))  # fmt: skip
    ccls = {}
    for links in (1, 2, 3, 4):
        try:
            ccls[links] = CCLManager(mesh_device=mesh_device, num_links=links, topology=ttnn.Topology.Ring)
        except Exception as e:  # noqa: BLE001
            out[f"ccl{links}_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    # ---- x all-gather (the tip: ccl.all_gather with hyperparameters, num_links 2)
    ref = xt
    y = record("ag_tip", lambda: lm.all_gather(ccls[2], x, dim=2, mesh_axis=sa, use_hyperparams=True), ref)
    _drop(y)
    def ag_sweep(link_list):
      for links in link_list:
        ccl = ccls.get(links)
        if ccl is None:
            continue
        for hyper in (True, False):
            y = record(f"ag_l{links}_h{int(hyper)}",
                       lambda ccl=ccl, hyper=hyper: ccl.all_gather(x, dim=2, mesh_axis=sa, use_hyperparams=hyper), ref)
            _drop(y)
        for w in (1, 2, 4, 8):
            y = record(f"ag_l{links}_w{w}", lambda ccl=ccl, w=w: ccl.all_gather(
                x, dim=2, mesh_axis=sa, use_hyperparams=True, num_workers_per_link=w), ref)  # fmt: skip
            _drop(y)
        y = record(f"ag_ttnn_l{links}", lambda links=links: ttnn.all_gather(
            x, 2, cluster_axis=sa, memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=links,
            topology=ttnn.Topology.Ring), ref)  # fmt: skip
        _drop(y)

    ag_sweep((2, 1))

    # ---- untilize: the gathered x (the tip) vs the local rows only + a row-major all-gather (4 rows / 2 KB page)
    xg = lm.all_gather(ccls[2], x, dim=2, mesh_axis=sa, use_hyperparams=True)
    ref_rm = xt.reshape(HL * N, D)
    y = record("untilize_all", lambda: ttnn.to_layout(ttnn.reshape(xg, [HL * N, D]), ttnn.ROW_MAJOR_LAYOUT), ref_rm)
    _drop(y)
    _drop(xg)
    y = record("untilize_local", lambda: ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT))
    _drop(y)
    xr = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), [1, HL, r // 4, 4 * D])
    ref_r4 = xt.reshape(1, HL, N // 4, 4 * D)
    for links in (2, 1):
        ccl = ccls[links]
        for hyper in (True, False):
            y = record(f"agrm4_l{links}_h{int(hyper)}",
                       lambda ccl=ccl, hyper=hyper: ccl.all_gather(xr, dim=2, mesh_axis=sa, use_hyperparams=hyper),
                       ref_r4)  # fmt: skip
            _drop(y)
    xr1 = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    y = record("agrm1_l2_h1", lambda: ccls[2].all_gather(xr1, dim=2, mesh_axis=sa, use_hyperparams=True), xt)
    _drop(y)
    for t in (xr, xr1):
        _drop(t)

    # ---- reduce-scatter of the combined rows [1, 3, n, 256] over SP (the tip: ttnn.reduce_scatter, links 2)
    ct = torch.randn(1, HL, N, D, generator=gen).bfloat16()
    c = ttnn.from_torch(ct, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    y = record("rs_tip", lambda: lm.reduce_scatter(ccls[2], c, dim=2, mesh_axis=sa))
    rs_ref = _dev0(y) if y is not None else None
    _drop(y)
    def rs_sweep(link_list):
      for links in link_list:
        if links not in ccls:
            continue
        for w in (None, 1, 2, 4, 8):
            y = record(f"rs_l{links}_w{w}", lambda links=links, w=w: ttnn.reduce_scatter(
                c, 2, cluster_axis=sa, memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=links,
                topology=ccls[2].reduce_scatter_topology, num_workers_per_link=w), rs_ref)  # fmt: skip
            _drop(y)

    rs_sweep((2, 1))
    logger.info(f"A67 SUMMARY {json.dumps(out, default=str)}")
    ag_sweep((3, 4))  # (last: more links than the fabric has may hang)
    rs_sweep((3, 4))
    _drop(c)
    _drop(x)

    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a67_moedata.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    logger.info(f"A67 SUMMARY {json.dumps(out, default=str)}")
