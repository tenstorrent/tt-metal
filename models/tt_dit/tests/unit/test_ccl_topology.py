# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import ttnn

from ...layers.linear import RowParallelLinear
from ...models.transformers.ltx.transformer_ltx import LTXTransformerBlock
from ...parallel.manager import CCLManager, CCLOp
from ...utils import tensor
from ...utils.check import assert_quality

Ring, Linear = ttnn.Topology.Ring, ttnn.Topology.Linear


def _manager(ring: list) -> CCLManager:
    """No device: `ring` is what the fabric resolves Ring to per axis (Linear on a 2-chip axis); Linear stays Linear."""
    manager = CCLManager.__new__(CCLManager)
    manager._usable = lambda topology: list(ring) if topology == Ring else [topology] * len(ring)
    manager._topologies, manager._op_topologies = manager._usable(Ring), {}
    return manager


def test_set_topology_overrides_one_op_on_one_axis() -> None:
    manager = _manager([Ring, Linear])
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]
    manager.set_topology(CCLOp.REDUCE_SCATTER, Linear, 0)
    assert [manager.get_topology(axis, CCLOp.REDUCE_SCATTER) for axis in (0, 1)] == [Linear, Linear]
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]


def test_set_topology_refuses_a_topology_the_axis_cannot_run(expect_error) -> None:
    manager = _manager([Ring, Linear])
    with expect_error(ValueError, "can't run"):
        manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    assert manager.get_topology(1, CCLOp.REDUCE_SCATTER) == Linear


@pytest.mark.parametrize("topology", [ttnn.Topology.Torus, ttnn.Topology.Mesh], ids=["torus", "mesh"])
def test_manager_refuses_a_2d_topology(expect_error, topology) -> None:
    with expect_error(ValueError, "must be None, Ring or Linear"):
        CCLManager._usable(CCLManager.__new__(CCLManager), topology)


@pytest.mark.parametrize(
    ("mesh_axis", "reduce_scatter"), [(1, None), (0, Linear)], ids=["line_axis", "linear_reduce_scatter"]
)
def test_fused_addcmul_raises_on_a_linear_axis(expect_error, mesh_axis, reduce_scatter) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: it raises before any op
    linear.ccl_manager = _manager([Ring, Linear])
    if reduce_scatter is not None:
        linear.ccl_manager.set_topology(CCLOp.REDUCE_SCATTER, reduce_scatter, mesh_axis)
    linear.mesh_axis = mesh_axis
    with expect_error(ValueError, "runs Ring only"):
        linear.forward_fused_addcmul(["prefix", "suffix"], "a", "b", 0.5)


class _FeedForward:
    def __call__(self, x, **kwargs):
        return "unfused"

    def forward_fused_addcmul(self, *args, **kwargs):
        return "fused"


@pytest.mark.parametrize(("reduce_scatter", "path"), [(None, "fused"), (Linear, "unfused")], ids=["ring", "linear"])
def test_block_takes_the_unfused_path_on_a_linear_reduce_scatter(monkeypatch, reduce_scatter, path) -> None:
    """A block picks fusion from its tensor-parallel axis's reduce-scatter topology, not the global Ring."""
    block = LTXTransformerBlock.__new__(LTXTransformerBlock)  # no device: the ops are stubs
    block.ccl_manager = _manager([Ring, Linear])
    block.ccl_manager.topology = Ring
    if reduce_scatter is not None:
        block.ccl_manager.set_topology(CCLOp.REDUCE_SCATTER, reduce_scatter, 0)
    block.parallel_config = SimpleNamespace(tensor_parallel=SimpleNamespace(mesh_axis=0, factor=1))
    block.ff_compute_kernel_config = None
    monkeypatch.setattr(ttnn, "addcmul", lambda a, b, c: b)
    assert block._modulated_ffn(_FeedForward(), lambda x: x, "x", "shift", "scale", "gate") == path


# A Galaxy and its submeshes, each axis longer than one chip. An axis rings only where it spans the whole Galaxy axis:
# (4, 4) and (2, 4) axis 1 are 4 of the 8 Galaxy columns, no wrap link, so both answer Linear; a 2-chip axis never
# rings (ccl_common.cpp is_genuine_torus_dim).
_GALAXY = (4, 8)
_SUBMESHES = [(4, 8), (4, 4), (4, 2), (2, 8), (2, 4), (2, 2), (1, 8)]
_CELLS = [
    pytest.param(shape, axis, Ring if shape[axis] == _GALAXY[axis] else Linear, id=f"{shape[0]}x{shape[1]}-axis{axis}")
    for shape in _SUBMESHES
    for axis in (0, 1)
    if shape[axis] > 1
]


@pytest.mark.parametrize("mesh_device", [_GALAXY], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}], indirect=True)
@pytest.mark.parametrize(("submesh_shape", "axis", "topology"), _CELLS)
def test_get_topology_matches_the_ops(
    mesh_device: ttnn.MeshDevice, submesh_shape, axis, topology, expect_error
) -> None:
    """The manager's topology on `axis` is `topology`, set_topology takes Ring only where that is Ring, and a
    reduce-scatter through the persistent buffers it sizes sums correctly."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    manager = CCLManager(submesh, num_links=1, topology=Ring)
    n = submesh_shape[axis]
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 32 * n)
    tt_x = tensor.from_torch(x, device=submesh)
    assert manager.get_topology(axis) == topology
    if topology == Ring:
        manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, axis)
    else:
        with expect_error(ValueError, "can't run"):
            manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, axis)
    out = manager.reduce_scatter(tt_x, dim=3, mesh_axis=axis, use_persistent_buffer=True)
    expected = n * x.bfloat16().float()
    for i, chip in enumerate(ttnn.get_device_tensors(out)):  # row-major over the submesh: slice k on coordinate k
        k = divmod(i, submesh_shape[1])[axis]
        assert_quality(expected[..., 32 * k : 32 * (k + 1)], ttnn.to_torch(chip).float(), pcc=0.999, ccc=0.999)


# The fabric axes each config wraps: axis 0 runs north/south (TORUS_Y), axis 1 east/west (TORUS_X).
_WRAPS = {
    ttnn.FabricConfig.FABRIC_1D: (),
    ttnn.FabricConfig.FABRIC_2D: (),
    ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
}


@pytest.mark.parametrize("mesh_device", [(4, 8), (8, 4)], ids=["4x8", "8x4"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": fabric} for fabric in _WRAPS],
    ids=["fabric_1d", "fabric_2d", "torus_x", "torus_y", "torus_xy"],
    indirect=True,
)
def test_default_topology_is_the_fabric_one(mesh_device: ttnn.MeshDevice) -> None:
    """With no topology the manager takes the fabric's per axis: Ring only on an axis the fabric wraps, so FABRIC_1D
    runs Linear even on the ring-wired 8-chip axis. A view shaped as the fabric transposed swaps the two axes."""
    rotated = tuple(mesh_device.shape) != tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    wraps = _WRAPS[ttnn.get_fabric_config(mesh_device)]
    expected = [Ring if (1 - axis if rotated else axis) in wraps else Linear for axis in (0, 1)]
    assert [CCLManager(mesh_device).get_topology(axis) for axis in (0, 1)] == expected


@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 8)], indirect=True)
@pytest.mark.parametrize("topology", [None, Ring], ids=["default", "ring"])
def test_manager_without_fabric(mesh_device: ttnn.MeshDevice, topology) -> None:
    """With fabric off nothing wraps: every axis runs Linear, even where the mesh is ring-wired."""
    manager = CCLManager(mesh_device, topology=topology)
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Linear, Linear]


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_axis_topology_refuses_an_axis_the_mesh_lacks(mesh_device: ttnn.MeshDevice, expect_error) -> None:
    with expect_error(RuntimeError, "out of range"):
        ttnn.get_axis_topology(mesh_device, ttnn.get_fabric_config(mesh_device), 2)


def test_wrap_check_refuses_a_1d_mesh(expect_error) -> None:
    if ttnn.get_num_devices() < 8:
        pytest.skip("needs 8 chips")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(8))
    try:
        with expect_error(RuntimeError, "needs a 2-D mesh"):
            ttnn.get_axis_topology(mesh_device, ttnn.FabricConfig.FABRIC_1D_RING, 0)
    finally:
        ttnn.close_mesh_device(mesh_device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
