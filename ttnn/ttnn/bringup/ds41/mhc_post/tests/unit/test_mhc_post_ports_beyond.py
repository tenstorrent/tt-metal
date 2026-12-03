# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.mhc_post(..., feed_output=, feed_ports_beyond=True) (deepseek_v41_flash_d_p PM.1, setting
FFN_FEED_PORTS=beyond) against feed_ports_beyond=False (the ports inside max_grid), fast + v2 as the model calls it:
  * every output bit-identical: X', stats, hc and feed_output (the ports only move to the grid's first column past
    max_grid; the units split over the whole max_grid; every value and sum order is the same);
  * repeat determinism: three beyond calls on the same inputs give the same bytes (the semaphores re-arm);
  * shapes: [160, 5120] (the 8x4 own rows: W segments + landing), [256, 5120] (packed 8192: two units a core), the
    ragged [64, 640], [640, 1280].
The global semaphores cover the whole compute grid (the ports may sit past the cap). Off a capped grid (no column past
max_grid) beyond is the grid placement and the test still checks the bytes.
`check_beyond` is shared with models/demos/deepseek_v41_flash_d_p/tests/test_mhc_post_ports_beyond.py."""

import pytest
import torch

import ttnn

import importlib.util as _ilu
from pathlib import Path as _Path


def _sibling(name):
    """A sibling test module, loaded by path (the folder is no package: ttnn.bringup.ds41.mhc_post is the op)."""
    spec = _ilu.spec_from_file_location(f"ds41_mhc_post_unit_{name}", _Path(__file__).with_name(f"{name}.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fast = _sibling("test_mhc_post_fast")
CFG, N, NG, _dev, _grid = _fast.CFG, _fast.N, _fast.NG, _fast._dev, _fast._grid
_v2 = _sibling("test_mhc_post_v2")
_same = _v2._same

CASES = [(64, 640), (160, 5120), (256, 5120), (640, 1280)]
IDS = ["small_ragged_feed", "ds41_8x4_feed", "packed8k_feed", "640x1280_feed"]

_SEMS = {}


def _sems_full(mesh):
    """[ready, arrival] over the whole compute grid (the ports may sit past max_grid)."""
    if id(mesh) not in _SEMS:
        g = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        handles = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]
        ttnn.synchronize_device(mesh)
        _SEMS[id(mesh)] = (handles, [int(ttnn.get_global_semaphore_address(h)) for h in handles])
    return _SEMS[id(mesh)][1]


def check_beyond(mesh, T, C, seed=0, repeats=3):
    nd = mesh.get_num_devices()
    G = tuple(mesh.shape)[1]
    g = torch.Generator().manual_seed(seed + T + C)
    f = _dev(torch.randn(nd, 1, T, C, generator=g), mesh, ttnn.bfloat16)
    x = _dev(torch.randn(nd, 1, T, N * C, generator=g) * 3, mesh, ttnn.bfloat16)
    mix = torch.rand(nd, 1, T, NG, generator=g)
    mix[..., N : 2 * N] *= 2
    md = _dev(mix, mesh)
    w = _dev(torch.randn(1, 1, N * C, 32, generator=g) * (N * C) ** -0.5, mesh, shard=False)
    gamma = _dev(torch.randn(1, 1, 1, C, generator=g) * 0.2 + 1.0, mesh, shard=False)
    hc = dict(
        hc_scale=[float(v) for v in (torch.rand(3, generator=g) * 0.5 + 0.1)],
        hc_base=[float(v) for v in torch.randn(NG, generator=g) * 0.5],
        hc_norm_width=float(N * C),
        hc_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
    )
    kw = dict(
        stats_weight=w,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(**CFG),
        max_grid=_grid(mesh),
        post_col=N,
        comb_col=2 * N,
        norm_weight=gamma,
        norm_eps=1e-6,
        feed_semaphores=_sems_full(mesh),
        feed_num_links=2,
        feed_cluster_axis=1,
        fast=True,
        v2=True,
    )

    def call(beyond, fill):
        fo = _dev(torch.full((nd, 1, G * T, C // G), fill), mesh, ttnn.bfloat16)
        got = ttnn.bringup.ds41.mhc_post(
            f, x, md, md, collapse_pre=md, feed_output=fo, feed_ports_beyond=beyond, **kw, **hc
        )
        return [got[0], got[1], got[2], fo]

    names = ["X'", "stats", "hc", "feed_output"]
    ref = call(False, -7.0e3)
    outs = [call(True, 7.0e3 + i) for i in range(repeats)]
    for i, got in enumerate(outs):
        for name, a, b in zip(names, ref, got):
            _same(a, b, f"{name} (beyond call {i} vs grid)")


@pytest.fixture(scope="module")
def mesh():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
    shape = ttnn.MeshShape(8, 4) if ttnn.get_num_devices() == 32 else None
    m = ttnn.open_mesh_device(mesh_shape=shape, l1_small_size=24576) if shape else ttnn.open_mesh_device()
    yield m
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.mark.parametrize("T, C", CASES, ids=IDS)
def test_ports_beyond(mesh, T, C):
    check_beyond(mesh, T, C)
