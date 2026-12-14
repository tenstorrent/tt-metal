# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn

from ...layers import linear as linear_module
from ...layers.linear import RowParallelLinear
from ...models.transformers.ltx.transformer_ltx import LTXTransformerBlock
from ...parallel.manager import CCLManager, CCLOp
from ...utils import tensor
from ...utils.check import assert_quality

Ring, Linear = ttnn.Topology.Ring, ttnn.Topology.Linear


def _manager(ring: list, shape: tuple = (4, 8), topology=None) -> CCLManager:
    """No device: `ring` is what the fabric resolves per axis (Linear on a 2-chip axis); Linear stays Linear."""
    manager = CCLManager.__new__(CCLManager)
    manager.mesh_device, manager.topology, manager.num_links = SimpleNamespace(shape=shape), topology, 2
    manager._pair_link_counts = {}
    manager._usable = lambda topology: list(ring) if topology is None else [topology] * len(ring)
    manager._topologies, manager._op_topologies = manager._usable(None), {}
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


def test_reduce_scatter_rings_on_a_device_pair_on_request(monkeypatch, expect_error) -> None:
    """A 2-chip axis runs Linear; set_topology can make its reduce-scatter (the strided and fused matmul ones) Ring,
    which runs half the pair's links each way, so a pair with fewer than two refuses it. Every other op stays Linear,
    and so does the manager's own reduce_scatter_minimal_async."""
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device: ttnn.FabricConfig.FABRIC_1D_RING)
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 2)
    manager = _manager([Ring, Linear], shape=(4, 2))
    assert [manager.get_topology(1), manager.get_topology(1, CCLOp.REDUCE_SCATTER)] == [Linear, Linear]
    assert manager.get_num_links(1, CCLOp.REDUCE_SCATTER) == 2
    manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    assert [manager.get_topology(1), manager.get_topology(1, CCLOp.REDUCE_SCATTER)] == [Linear, Ring]
    assert manager._minimal_rs_topology(1) == Linear
    assert [manager.get_num_links(1), manager.get_num_links(1, CCLOp.REDUCE_SCATTER)] == [2, 1]
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 4)
    wide = _manager([Ring, Linear], shape=(4, 2))
    wide.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    assert wide.get_num_links(1, CCLOp.REDUCE_SCATTER) == 2
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 1)
    with expect_error(ValueError, "can't run"):
        _manager([Ring, Linear], shape=(4, 2)).set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)


def test_reduce_scatter_buffers_fill_an_output_only_entry(monkeypatch) -> None:
    """The fused matmul + reduce-scatter caches output buffers only; a plain reduce-scatter on the same shape and axis
    then gets intermediates added to that entry, keeping its outputs."""
    allocated = []
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh_device: None)
    monkeypatch.setattr(
        ttnn, "allocate_tensor_on_device", lambda shape, *args: allocated.append(list(shape)) or object()
    )
    manager = _manager([Ring, Linear], shape=(4, 2))
    manager._ping_pong_buffer_cache, manager._ping_pong_buffer_indices = {}, {}
    shape = (1, 1, 64, 256)
    fused = [manager.get_rs_ping_pong_buffer(shape, 3, 1, return_intermediate=False) for _ in range(2)]
    fused_outputs = [pair[1] for pair in fused]
    assert [pair[0] for pair in fused] == [None, None]
    assert allocated == [[1, 1, 64, 128]] * 2
    plain = [manager.get_rs_ping_pong_buffer(shape, 3, 1) for _ in range(2)]
    assert allocated == [[1, 1, 64, 128]] * 2 + [[2, 1, 64, 256]] * 2  # Linear on the pair: two slices on dim 0
    assert all(pair[0] is not None for pair in plain)
    assert all(pair[1] is output for pair, output in zip(plain, fused_outputs))


@pytest.mark.parametrize("topology", ["ring", ttnn.FabricType.TORUS_X], ids=["str", "fabric_type"])
def test_manager_refuses_an_unknown_topology(expect_error, topology) -> None:
    with expect_error(ValueError, "can't take topology"):
        CCLManager._usable(CCLManager.__new__(CCLManager), topology)


def test_fused_addcmul_on_a_device_pair_runs_half_its_links(monkeypatch) -> None:
    """A 2-link pair set to a Ring reduce-scatter runs the fused op with one link each way, though the manager has
    two."""
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the ops are stubs
    linear.ccl_manager = _manager([Ring, Linear], shape=(4, 2))
    for name in ("get_rs_ping_pong_semaphore", "get_barrier_semaphore", "get_mm_progress_counters_buffer"):
        setattr(linear.ccl_manager, name, lambda *args: None)
    linear.mesh_axis, linear.fsdp_mesh_axis, linear.bias = 1, None, None
    linear.mm_memory_config = linear.compute_config = None
    linear.weight = SimpleNamespace(data=SimpleNamespace(padded_shape=(64, 128)))
    linear.mesh_device = SimpleNamespace(compute_with_storage_grid_size=lambda: ttnn.CoreCoord(12, 10))
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device: ttnn.FabricConfig.FABRIC_1D_RING)
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 2)
    linear.ccl_manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    monkeypatch.setattr(
        linear_module, "get_fused_mmrs_config", lambda *args: {"mm_window_blocks": None, "num_links": args[-1]}
    )
    calls = []
    monkeypatch.setattr(
        ttnn.experimental, "minimal_matmul_strided_reduce_scatter_async", lambda **kw: calls.append(kw) or (None, "out")
    )
    x = SimpleNamespace(shape=(1, 1, 32, 64), padded_shape=(1, 1, 32, 64))
    assert linear.forward_fused_addcmul(x, "a", "b", 0.5, use_persistent_buffer=False) == "out"
    assert [(call["topology"], call["num_links"]) for call in calls] == [(Ring, 1)]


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
    """The manager's topology on `axis` is `topology`, set_topology takes a reduce-scatter Ring only where that is Ring
    or the axis is a 2-chip pair, a Ring request warns about an axis that doesn't ring and raises when none does, and a
    reduce-scatter through the persistent buffers it sizes sums correctly."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    if any(n == g for n, g in zip(submesh_shape, _GALAXY)):
        warnings = []
        sink = logger.add(warnings.append, level="WARNING")
        try:
            manager = CCLManager(submesh, num_links=1, topology=Ring)
        finally:
            logger.remove(sink)
        assert CCLManager(submesh, num_links=1).topology == Ring  # None: Ring for ops taking one, as an axis rings
        open_axis = any(n > 1 and n != g for n, g in zip(submesh_shape, _GALAXY))
        assert any("doesn't wrap" in warning for warning in warnings) == open_axis
    else:
        with expect_error(ValueError, "no axis"):
            CCLManager(submesh, topology=Ring)
        manager = CCLManager(submesh, num_links=1)
        assert manager.topology == Linear
    n = submesh_shape[axis]
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 32 * n)
    tt_x = tensor.from_torch(x, device=submesh)
    assert manager.get_topology(axis) == topology
    if topology == Ring or n == 2:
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
    ttnn.FabricConfig.FABRIC_1D_RING: (0, 1),
    ttnn.FabricConfig.FABRIC_2D: (),
    ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
}
_REQUESTS = {"default": None, "linear": Linear, "ring": Ring, "mesh": ttnn.Topology.Mesh, "torus": ttnn.Topology.Torus}


@pytest.mark.parametrize("mesh_device", [(4, 8), (8, 4)], ids=["4x8", "8x4"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": fabric} for fabric in _WRAPS],
    ids=["fabric_1d", "fabric_1d_ring", "fabric_2d", "torus_x", "torus_y", "torus_xy"],
    indirect=True,
)
def test_topology_request(mesh_device: ttnn.MeshDevice) -> None:
    """Each request gets its topology or raises: Ring and Torus ring each axis the fabric wraps and raise if it wraps
    none, Mesh and Torus need a 2-D fabric. A view shaped as the fabric transposed swaps the two axes."""
    rotated = tuple(mesh_device.shape) != tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    fabric = ttnn.get_fabric_config(mesh_device)
    wraps = [Ring if (1 - axis if rotated else axis) in _WRAPS[fabric] else Linear for axis in (0, 1)]
    is_1d = fabric in (ttnn.FabricConfig.FABRIC_1D, ttnn.FabricConfig.FABRIC_1D_RING)
    expected = {
        "default": wraps,
        "linear": [Linear, Linear],
        "ring": wraps if Ring in wraps else "raises",
        "mesh": "raises" if is_1d else [Linear, Linear],
        "torus": "raises" if is_1d or Ring not in wraps else wraps,
    }
    got = {}
    for name, topology in _REQUESTS.items():
        try:
            got[name] = CCLManager._usable(SimpleNamespace(mesh_device=mesh_device), topology)
        except ValueError:
            got[name] = "raises"
    assert got == expected


@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 2), (1, 8)], indirect=True)
def test_manager_without_fabric(mesh_device: ttnn.MeshDevice, expect_error) -> None:
    """With fabric off nothing wraps: every axis runs Linear, even where the mesh is ring-wired, and a 2-chip
    reduce-scatter can't be set to Ring, so Ring raises on a mesh longer than one chip."""
    manager = CCLManager(mesh_device)
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Linear, Linear]
    assert manager.get_topology(1, CCLOp.REDUCE_SCATTER) == Linear
    if mesh_device.shape[1] == 2:
        with expect_error(ValueError, "can't run"):
            manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    if mesh_device.shape[1] > 1:
        with expect_error(ValueError, "no axis"):
            CCLManager(mesh_device, topology=Ring)


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_axis_topology_refuses_an_axis_the_mesh_lacks(mesh_device: ttnn.MeshDevice, expect_error) -> None:
    with expect_error(RuntimeError, "out of range"):
        ttnn.get_axis_topology(mesh_device, ttnn.get_fabric_config(mesh_device), 2)


@pytest.mark.parametrize(
    "fabric_config",
    [ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricConfig.FABRIC_2D],
    ids=["fabric_1d_ring", "fabric_2d"],
)
def test_wrap_check_refuses_a_1d_mesh(expect_error, fabric_config) -> None:
    if ttnn.get_num_devices() < 8:
        pytest.skip("needs 8 chips")
    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape([8]))  # fabric off: the rank check runs before any link query
    try:
        with expect_error(RuntimeError, "needs a 2-D mesh"):
            ttnn.get_axis_topology(mesh_device, fabric_config, 0)
    finally:
        ttnn.close_mesh_device(mesh_device)
