# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""arrival_inc_coarse correctness: the copy (one landing increment per R rows per link) must be bit-identical to the
real op for every R, every shape, and deterministic across calls (persistent counters / acks re-armed to zero).

    scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/arrival_inc_coarse/test_coarse_correctness.py
"""
import os
import sys

import pytest
import torch
import ttnn

sys.path.insert(0, os.path.dirname(__file__))
from _coarse import load  # noqa: E402

from eval.golden_tests.all_gather_rms_norm.helpers import (  # noqa: E402
    create_ttnn_gamma,
    create_ttnn_input_tensor,
    random_gamma,
    random_stacked,
)
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm as real_op  # noqa: E402

coarse = load()


def _router():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
    return cfg


_DEVICE_PARAMS = [
    {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "fabric_router_config": _router(),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
]
_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
VARIANTS = [(2, 0), (1, 0), (4, 0), (3, 0), (1, 1), (2, 1), (4, 1), (3, 1)]  # (rows per inc, packed)


def _cfg():
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    return cfg


def _bits(t):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _run_case(mesh_device, shape, dtype, gamma_spec, num_links, cluster_axis):
    G = tuple(mesh_device.shape)[cluster_axis]
    x = random_stacked(mesh_device, shape, _TORCH[dtype], seed=3)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tg = None
    if gamma_spec is not None:
        gd, gl = gamma_spec
        tg = create_ttnn_gamma(random_gamma(G * shape[-1], _TORCH[gd], seed=4), mesh_device, dtype=gd, layout=gl)
    kw = dict(
        cluster_axis=cluster_axis,
        gamma=tg,
        epsilon=1e-5,
        topology=ttnn.Topology.Linear,
        num_links=num_links,
        compute_kernel_config=_cfg(),
    )
    ref = _bits(real_op(tx, **kw))
    for R, pack in VARIANTS:
        os.environ["AGRMS_INC_ROWS"] = str(R)
        os.environ["AGRMS_PACK"] = str(pack)
        for call in range(2):
            got = _bits(coarse.all_gather_rms_norm(tx, **kw))
            diffs = [int((a.view(torch.int16) != b.view(torch.int16)).sum()) for a, b in zip(got, ref)]
            assert all(d == 0 for d in diffs), f"R={R} pack={pack} call {call}: differs from the real op {diffs}"
    os.environ.pop("AGRMS_INC_ROWS", None)
    os.environ.pop("AGRMS_PACK", None)
    # the real op after the copy (shared nothing but the device): still the same
    again = _bits(real_op(tx, **kw))
    assert all(torch.equal(a, b) for a, b in zip(again, ref))


CASES_1x4 = [
    ((1, 1, 640, 1408), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2),  # focus
    ((1, 1, 640, 1408), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 1),  # focus, 1 link
    ((1, 1, 96, 128), ttnn.bfloat16, (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 2),  # Mt=3: partial groups
    ((1, 1, 96, 32), ttnn.bfloat16, None, 2),  # Wt=1 < links: links alternate per row
    ((1, 1, 32, 32), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 1),  # single tile
    ((1, 1, 32, 256), ttnn.float32, (ttnn.float32, ttnn.TILE_LAYOUT), 2),  # fp32
    ((1, 1, 11520, 64), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2),  # Mt=360: rows_per_stats > 1
    ((2, 2, 64, 64), ttnn.bfloat16, None, 2),  # batch
]


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "shape,dtype,gamma_spec,num_links", CASES_1x4, ids=[f"{'x'.join(map(str, c[0]))}-L{c[3]}" for c in CASES_1x4]
)
def test_coarse_vs_real_1x4(mesh_device, shape, dtype, gamma_spec, num_links):
    _run_case(mesh_device, shape, dtype, gamma_spec, num_links, cluster_axis=1)


CASES_AX0 = [
    ((1, 1, 640, 1408), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2),
    ((1, 1, 96, 32), ttnn.bfloat16, None, 2),
]


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 1)], indirect=True)
@pytest.mark.parametrize(
    "shape,dtype,gamma_spec,num_links", CASES_AX0, ids=[f"{'x'.join(map(str, c[0]))}-L{c[3]}" for c in CASES_AX0]
)
def test_coarse_vs_real_4x1_axis0(mesh_device, shape, dtype, gamma_spec, num_links):
    _run_case(mesh_device, shape, dtype, gamma_spec, num_links, cluster_axis=0)


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("shape", [(1, 1, 640, 1408), (1, 1, 96, 32)], ids=["640x1408", "96x32"])
def test_coarse_vs_real_G2(mesh_device, shape):
    sub = mesh_device.create_submesh(ttnn.MeshShape(1, 2))  # fabric spans the whole system mesh: G=2 as a submesh
    _run_case(sub, shape, ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2, cluster_axis=1)


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("R,pack", [(2, 0), (4, 0), (1, 1), (2, 1)], ids=["r2", "r4", "p1", "p2"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_coarse_bit_exact_vs_stock(mesh_device, seed, R, pack):
    """Perf-focus case: the copy equals stock ttnn.all_gather + ttnn.rms_norm bit for bit on every chip."""
    os.environ["AGRMS_INC_ROWS"] = str(R)
    os.environ["AGRMS_PACK"] = str(pack)
    shape, eps = (1, 1, 640, 1408), 1e-5
    G = tuple(mesh_device.shape)[1]
    x = random_stacked(mesh_device, shape, torch.bfloat16, seed=seed)
    gamma = random_gamma(G * shape[-1], torch.bfloat16, seed=seed + 1)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(gamma, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    stock_cfg = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    full = ttnn.all_gather(tx, dim=3, cluster_axis=1, num_links=2, topology=ttnn.Topology.Linear)
    stock = ttnn.rms_norm(full, epsilon=eps, weight=tg, compute_kernel_config=stock_cfg)
    out = coarse.all_gather_rms_norm(
        tx,
        cluster_axis=1,
        gamma=tg,
        epsilon=eps,
        topology=ttnn.Topology.Linear,
        num_links=2,
        compute_kernel_config=_cfg(),
    )
    os.environ.pop("AGRMS_INC_ROWS", None)
    os.environ.pop("AGRMS_PACK", None)
    diffs = [int((a.view(torch.int16) != b.view(torch.int16)).sum()) for a, b in zip(_bits(out), _bits(stock))]
    print(f"R={R} pack={pack} seed {seed}: differing elements per chip vs stock: {diffs}")
    assert all(d == 0 for d in diffs), f"not bit-exact with stock: {diffs}"
