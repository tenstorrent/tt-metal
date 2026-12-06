# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MP.2 (MHC_POST_TAIL): ttnn.bringup.ds41.mhc_post(..., fast=True, v2=True, tail_v2=True[, roots_beyond=True]) against
the same call without tail_v2 (PM.1's program) on the model's mesh (resident runner, no model load):
  * every output bit-identical: X', stats (all columns), hc, y (without the feed) and feed_output (with it): tail_v2
    computes y from the SFPU's own bf16 rounding of X' (the packer's: nearest, ties away), moves the units / roots and
    the partials (L1 landing), sums the partials in the same block order and sends the rstd in the units' layout;
  * repeat determinism: three tail_v2 calls on the same inputs give the same bytes (the flags / arm semaphore re-arm);
  * shapes, smallest first: ragged [64, 640], the 8x4 own rows [160, 5120] (one unit a core, spare-core roots),
    [256, 5120] (the packed 8192 chunk: two units a core, L1 landing, roots past the cap with roots_beyond),
    [640, 1280] feed, the 2x2's [1280, 5120] (several rows a root: the DRAM partials path).
MHCTAIL_CASES (a comma list of case ids) picks some. Helpers from the fork's unit tests (test_mhc_post_fast.py,
test_mhc_post_ports_beyond.py)."""

import importlib.util as _ilu
import os
from pathlib import Path as _Path

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize


def _sibling(name):
    """A module of the fork's unit tests, loaded by path (the folder is no package: ttnn.bringup.ds41.mhc_post is the
    op)."""
    path = _Path(__file__).resolve().parents[4] / f"ttnn/ttnn/bringup/ds41/mhc_post/tests/unit/{name}.py"
    spec = _ilu.spec_from_file_location(f"ds41_mhc_post_unit_{name}", path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fast = _sibling("test_mhc_post_fast")
_beyond = _sibling("test_mhc_post_ports_beyond")  # (feed semaphores over the whole grid: the ports past the cap)
CFG, N, NG, _bits, _chips, _dev, _grid = (
    _fast.CFG,
    _fast.N,
    _fast.NG,
    _fast._bits,
    _fast._chips,
    _fast._dev,
    _fast._grid,
)

CASES = [
    # (T, C, feed, roots_beyond)
    (64, 640, False, False),
    (64, 640, True, True),
    (160, 5120, False, True),
    (160, 5120, True, True),
    (256, 5120, False, False),
    (256, 5120, False, True),
    (256, 5120, True, False),
    (256, 5120, True, True),
    (640, 1280, True, True),
    (1280, 5120, False, True),
]
IDS = [
    "small_ragged",
    "small_ragged_feed_beyond",
    "ds41_8x4_beyond",
    "ds41_8x4_feed_beyond",
    "packed8k",
    "packed8k_beyond",
    "packed8k_feed",
    "packed8k_feed_beyond",
    "640x1280_feed_beyond",
    "2x2_beyond",
]


def _diff(a, b):
    return sum(int((_bits(x) != _bits(y)).sum()) for x, y in zip(_chips(a), _chips(b)))


def check_tail(mesh, T, C, feed, beyond, seed=0, repeats=3):
    """tail_v2 (and roots_beyond) vs the call without it, every output; returns {output: differing elements} of the
    first tail call (all zero when it passes)."""
    nd = mesh.get_num_devices()
    g = torch.Generator().manual_seed(seed + T + C)
    f = _dev(torch.randn(nd, 1, T, C, generator=g), mesh, ttnn.bfloat16)
    x = _dev(torch.randn(nd, 1, T, N * C, generator=g) * 3, mesh, ttnn.bfloat16)
    mix = torch.rand(nd, 1, T, NG, generator=g)
    mix[..., N : 2 * N] *= 2
    w = _dev(torch.randn(1, 1, N * C, 32, generator=g) * (N * C) ** -0.5, mesh, shard=False)
    hc = dict(
        hc_scale=[float(v) for v in (torch.rand(3, generator=g) * 0.5 + 0.1)],
        hc_base=[float(v) for v in torch.randn(NG, generator=g) * 0.5],
        hc_norm_width=float(N * C),
        hc_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
    )
    md = _dev(mix, mesh)
    gamma = _dev(torch.randn(1, 1, 1, C, generator=g) * 0.2 + 1.0, mesh, shard=False)
    kw = dict(
        stats_weight=w,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(**CFG),
        max_grid=_grid(mesh),
        post_col=N,
        comb_col=2 * N,
        norm_weight=gamma,
        norm_eps=1e-6,
        fast=True,
        v2=True,
    )

    def call(tail, fill):
        fo = None
        k2 = dict(kw)
        if feed:
            G = tuple(mesh.shape)[1]
            fo = _dev(torch.full((nd, 1, G * T, C // G), fill), mesh, ttnn.bfloat16)
            k2.update(
                feed_output=fo,
                feed_semaphores=_beyond._sems_full(mesh),
                feed_num_links=2,
                feed_cluster_axis=1,
                feed_ports_beyond=True,
            )
        if tail:
            k2.update(tail_v2=True, roots_beyond=beyond)
        got = ttnn.bringup.ds41.mhc_post(f, x, md, md, collapse_pre=md, **k2, **hc)
        return [got[0], got[1], got[2]] + ([fo] if feed else [got[3]])

    names = ["X'", "stats", "hc", "feed_output" if feed else "y"]
    ref = call(False, -7.0e3)
    outs = [call(True, 7.0e3 + i) for i in range(repeats)]
    first = {name: _diff(a, b) for name, a, b in zip(names, ref, outs[0])}
    for i, got in enumerate(outs):
        for name, a, b in zip(names, ref, got):
            d = _diff(a, b)
            assert d == 0, f"{name} (tail_v2 call {i} vs v1): {d} elements differ (first call: {first})"
    return first


BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("MHCTAIL_CASES",)


@mesh_parametrize(timeout_s=900)
def test_mhc_post_tail(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    pick = [c for c in os.environ.get("MHCTAIL_CASES", "").split(",") if c]
    for case, name in zip(CASES, IDS):
        if pick and name not in pick:
            continue
        check_tail(mesh_device, *case)
        print(f"MP.2 tail_v2 == v1: {name} ok", flush=True)


@mesh_parametrize
def test_mhc_post_tail_refusal(mesh_device, expect_error):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    nd = mesh.get_num_devices()
    f = _dev(torch.randn(nd, 1, 64, 640), mesh, ttnn.bfloat16)
    x = _dev(torch.randn(nd, 1, 64, 4 * 640), mesh, ttnn.bfloat16)
    md = _dev(torch.rand(nd, 1, 64, NG), mesh)
    w = _dev(torch.randn(1, 1, 4 * 640, 32), mesh, shard=False)
    hc = dict(hc_scale=[0.1, 0.1, 0.1], hc_base=[0.0] * NG, hc_norm_width=4 * 640.0)
    with expect_error(Exception, "mhc_post: tail_v2 needs fast, v2 and norm_weight"):
        ttnn.bringup.ds41.mhc_post(
            f,
            x,
            md,
            md,
            stats_weight=w,
            post_col=N,
            comb_col=2 * N,
            collapse_pre=md,
            fast=True,
            v2=True,
            tail_v2=True,
            **hc,
        )
