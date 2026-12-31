# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Values and time of 4-chip collectives on a 1x4 mesh, under Linear and Ring fabric, with 1 and 2 links."""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import from_torch

AXIS = 1  # the mesh axis with the 4 chips
CHIPS = 4
ROWS, WIDTH = 768, 4096
CHECKED_ITERS = 50
TIMED_ITERS = 100
NUM_INPUTS = 5  # distinct inputs, cycled; odd, so each one meets both ping-pong buffers

pytestmark = [
    pytest.mark.parametrize("mesh_device", [(1, CHIPS)], ids=["1x4"], indirect=True),
    pytest.mark.parametrize(
        ("device_params", "topology"),
        [
            pytest.param({"fabric_config": ttnn.FabricConfig.FABRIC_1D}, ttnn.Topology.Linear, id="linear"),
            pytest.param({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}, ttnn.Topology.Ring, id="ring"),
        ],
        indirect=["device_params"],
    ),
    pytest.mark.parametrize("num_links", [1, 2], ids=["1link", "2links"]),
]


def _per_chip(x: torch.Tensor, mesh_device) -> ttnn.Tensor:
    """x[i] goes to chip i."""
    return from_torch(x, device=mesh_device, mesh_axes=[AXIS, None, None, None])


def _chips(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(chip).float() for chip in ttnn.get_device_tensors(t)]


def _mismatches(t: ttnn.Tensor, expected: list[torch.Tensor]) -> list[int]:
    """Wrong elements on each chip."""
    got = _chips(t)
    assert len(got) == len(expected) == CHIPS
    return [int((g != e).sum()) for g, e in zip(got, expected)]


def _manager(mesh_device, topology, num_links, monkeypatch) -> CCLManager:
    if not hasattr(ttnn, "get_axis_topology"):
        # The ttnn 0.85.0 wheel lacks this binding. Its get_usable_topology makes the same check, that the axis's last
        # and first chips are linked, so an axis that does not wrap still makes CCLManager raise.
        logger.warning("ttnn has no get_axis_topology: asking get_usable_topology instead")
        probe = _per_chip(torch.zeros(CHIPS, 1, 32, 32), mesh_device)

        def get_axis_topology(mesh_device, fabric_config, axis):
            if fabric_config != ttnn.FabricConfig.FABRIC_1D_RING:
                return ttnn.Topology.Linear
            return ttnn.get_usable_topology(probe, ttnn.Topology.Ring, axis)

        monkeypatch.setattr(ttnn, "get_axis_topology", get_axis_topology, raising=False)
    manager = CCLManager(mesh_device, num_links=num_links, topology=topology)
    logger.info(f"chips {mesh_device.get_device_ids()}, fabric {ttnn.get_fabric_config(mesh_device)}")
    # The ops demote a Ring they cannot run to Linear without raising.
    assert manager.get_topology(AXIS) == topology
    return manager


def _reduce_scatter(manager, x):
    # What reduce_scatter_persistent_buffer calls; that wrapper drops the result.
    return manager.reduce_scatter(x, dim=3, mesh_axis=AXIS, use_persistent_buffer=True)


def _all_gather(manager, x):
    return manager.all_gather_persistent_buffer(x, dim=3, mesh_axis=AXIS, use_hyperparams=True)


def _warm_ms(mesh_device, op, inputs):
    """Host-timed mean over a loop of op calls that ends in one device sync, and the last two outputs."""
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for i in range(TIMED_ITERS):
        previous, out = (out if i else None), op(inputs[i % NUM_INPUTS])
    ttnn.synchronize_device(mesh_device)
    return (time.perf_counter() - start) * 1e3 / TIMED_ITERS, (previous, out)


def _check_timed(outputs, expected) -> list[list[int]]:
    """The timed loop leaves its last two outputs in the two ping-pong buffers."""
    return [_mismatches(out, expected[(TIMED_ITERS - 2 + k) % NUM_INPUTS]) for k, out in enumerate(outputs)]


def test_all_reduce(mesh_device, topology, num_links, monkeypatch):
    manager = _manager(mesh_device, topology, num_links, monkeypatch)
    label = f"RESULT {topology} {num_links} link(s) all_reduce [1,1,{ROWS},{WIDTH}]"
    torch.manual_seed(0)

    # Sums of 4 integers up to 31 are exact in bf16.
    ints = [torch.randint(-31, 32, (CHIPS, 1, ROWS, WIDTH)).float() for _ in range(NUM_INPUTS)]
    sums = [x.sum(0, keepdim=True) for x in ints]
    slices = [list(s.chunk(CHIPS, dim=3)) for s in sums]
    copies = [[s] * CHIPS for s in sums]
    tt_ints = [_per_chip(x, mesh_device) for x in ints]
    bad_rs, bad_ar = [], []
    for i in range(CHECKED_ITERS):
        k = i % NUM_INPUTS
        scattered = _reduce_scatter(manager, tt_ints[k])
        gathered = _all_gather(manager, scattered)
        bad_rs.append(_mismatches(scattered, slices[k]))
        bad_ar.append(_mismatches(gathered, copies[k]))
    for name, bad in (("reduce_scatter", bad_rs), ("all_reduce", bad_ar)):
        wrong = {i: b for i, b in enumerate(bad) if any(b)}
        logger.info(
            f"{label} {name} integers: {len(wrong)}/{CHECKED_ITERS} iterations wrong, "
            f"worst chip {max(map(max, bad))} elements; per chip {dict(list(wrong.items())[:10])}"
        )

    worst_pcc, worst_rmse = 1.0, 0.0
    for _ in range(NUM_INPUTS):
        x = torch.randn(CHIPS, 1, ROWS, WIDTH).bfloat16().float()
        expected = x.double().sum(0).flatten()
        for chip in _chips(_all_gather(manager, _reduce_scatter(manager, _per_chip(x, mesh_device)))):
            got = chip.double().flatten()
            worst_pcc = min(worst_pcc, torch.corrcoef(torch.stack([got, expected]))[0, 1].item())
            worst_rmse = max(worst_rmse, ((got - expected).square().mean().sqrt() / expected.std()).item())
    logger.info(f"{label} normal: worst PCC {worst_pcc:.8f}, worst RMSE/std {worst_rmse:.4%}")

    rs_ms, outputs = _warm_ms(mesh_device, lambda x: _reduce_scatter(manager, x), tt_ints)
    bad_timed = _check_timed(outputs, slices)
    ar_ms, outputs = _warm_ms(mesh_device, lambda x: _all_gather(manager, _reduce_scatter(manager, x)), tt_ints)
    bad_timed += _check_timed(outputs, copies)
    logger.info(
        f"{label} host-timed loop of {TIMED_ITERS}: reduce_scatter {rs_ms:.3f} ms, "
        f"reduce_scatter + all_gather {ar_ms:.3f} ms; wrong elements in last outputs {bad_timed}"
    )

    assert not any(map(any, bad_rs + bad_ar + bad_timed))
    assert worst_pcc >= 0.9999 and worst_rmse <= 0.01


def test_all_gather(mesh_device, topology, num_links, monkeypatch):
    manager = _manager(mesh_device, topology, num_links, monkeypatch)
    label = f"RESULT {topology} {num_links} link(s) all_gather [1,1,{ROWS},{WIDTH // CHIPS}]"
    torch.manual_seed(1)

    inputs = [torch.randn(CHIPS, 1, ROWS, WIDTH // CHIPS).bfloat16().float() for _ in range(NUM_INPUTS)]
    copies = [[torch.cat(list(x.split(1)), dim=3)] * CHIPS for x in inputs]
    tt_inputs = [_per_chip(x, mesh_device) for x in inputs]
    bad = []
    for i in range(CHECKED_ITERS):
        bad.append(_mismatches(_all_gather(manager, tt_inputs[i % NUM_INPUTS]), copies[i % NUM_INPUTS]))
    wrong = {i: b for i, b in enumerate(bad) if any(b)}
    logger.info(
        f"{label}: {len(wrong)}/{CHECKED_ITERS} iterations wrong, worst chip {max(map(max, bad))} elements; "
        f"per chip {dict(list(wrong.items())[:10])}"
    )

    ms, outputs = _warm_ms(mesh_device, lambda x: _all_gather(manager, x), tt_inputs)
    bad_timed = _check_timed(outputs, copies)
    logger.info(
        f"{label} host-timed loop of {TIMED_ITERS}: {ms:.3f} ms; wrong elements in last outputs {bad_timed}"
    )

    assert not any(map(any, bad + bad_timed))
