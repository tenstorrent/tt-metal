# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

from ...layers.linear import RowParallelLinear
from ...parallel.manager import CCLManager, CCLOp
from ...utils import tensor
from ...utils.check import assert_quality

Ring, Linear = ttnn.Topology.Ring, ttnn.Topology.Linear


def _manager(topologies: list) -> CCLManager:
    """No device: the per-axis topologies stand for what the init probe resolved."""
    manager = CCLManager.__new__(CCLManager)
    manager._topologies, manager._op_topologies = list(topologies), {}
    return manager


def test_get_topology_takes_the_axis_unless_the_op_is_set() -> None:
    manager = _manager([Ring, Linear])
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]
    manager.set_topology(CCLOp.REDUCE_SCATTER, Linear)
    assert [manager.get_topology(axis, CCLOp.REDUCE_SCATTER) for axis in (0, 1)] == [Linear, Linear]
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]


def test_set_topology_takes_only_linear(expect_error) -> None:
    with expect_error(ValueError, "can only be forced to Linear"):
        _manager([Ring, Ring]).set_topology(CCLOp.REDUCE_SCATTER, Ring)


@pytest.mark.parametrize(
    ("mesh_axis", "reduce_scatter_linear"), [(1, False), (0, True)], ids=["line_axis", "linear_reduce_scatter"]
)
def test_fused_addcmul_on_a_line_axis_runs_matmul_reduce_scatter_then_addcmul(
    monkeypatch, mesh_axis, reduce_scatter_linear
) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the line-axis branch only routes the call
    linear.ccl_manager = _manager([Ring, Linear])
    if reduce_scatter_linear:
        linear.ccl_manager.set_topology(CCLOp.REDUCE_SCATTER, Linear)
    linear.mesh_axis = mesh_axis
    calls = []
    linear.forward = lambda x, **kwargs: calls.append(("forward", x, kwargs["dtype"])) or "rs"

    def fused(**kwargs):
        raise AssertionError("the Ring-only fused op ran on a line axis")

    monkeypatch.setattr(ttnn.experimental, "minimal_matmul_strided_reduce_scatter_async", fused)
    monkeypatch.setattr(ttnn, "addcmul", lambda a, t1, t2, value: calls.append(("addcmul", a, t1, t2, value)) or "out")
    assert linear.forward_fused_addcmul(["prefix", "suffix"], "a", "b", 0.5, dtype="bf16") == "out"
    assert calls == [("forward", ["prefix", "suffix"], "bf16"), ("addcmul", "a", "rs", "b", 0.5)]


# A Galaxy and its submeshes, each axis longer than one chip. (4, 4) and (2, 4) axis 1 are 4 of the 8 Galaxy columns:
# no wrap link, so both answer Linear; a 2-chip axis never rings (ccl_common.cpp is_genuine_torus_dim).
_SUBMESHES = [(4, 8), (4, 4), (4, 2), (2, 8), (2, 4), (2, 2), (1, 8)]
_CELLS = [
    pytest.param(shape, axis, id=f"{shape[0]}x{shape[1]}-axis{axis}")
    for shape in _SUBMESHES
    for axis in (0, 1)
    if shape[axis] > 1
]


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}], indirect=True)
@pytest.mark.parametrize(("submesh_shape", "axis"), _CELLS)
def test_get_topology_matches_the_ops(mesh_device: ttnn.MeshDevice, submesh_shape, axis) -> None:
    """The manager's topology on `axis` is the one the CCL ops resolve (`ttnn.get_usable_topology`), and a
    reduce-scatter through the persistent buffers it sizes sums correctly there."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    manager = CCLManager(submesh, num_links=1, topology=Ring)
    n = submesh_shape[axis]
    x = torch.randn(1, 1, 32, 32 * n)
    tt_x = tensor.from_torch(x, device=submesh)
    ours, ops = manager.get_topology(axis), ttnn.get_usable_topology(tt_x, Ring, axis)
    assert ours == ops, f"{submesh_shape} axis {axis}: get_topology {ours}, the ops {ops}"
    out = manager.reduce_scatter(tt_x, dim=3, mesh_axis=axis, use_persistent_buffer=True)
    expected = n * x.bfloat16().float()
    for i, chip in enumerate(ttnn.get_device_tensors(out)):  # row-major over the submesh: slice k on coordinate k
        k = divmod(i, submesh_shape[1])[axis]
        assert_quality(expected[..., 32 * k : 32 * (k + 1)], ttnn.to_torch(chip).float(), pcc=0.999)


@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 8)], indirect=True)
def test_manager_without_fabric(mesh_device: ttnn.MeshDevice) -> None:
    """With fabric off the init probe still answers, from the static mesh graph, as the ops would."""
    manager = CCLManager(mesh_device, topology=Ring)
    probe = tensor.from_torch(torch.zeros(32, 32), device=mesh_device)
    assert [manager.get_topology(axis) for axis in (0, 1)] == [
        ttnn.get_usable_topology(probe, Ring, axis) for axis in (0, 1)
    ]
