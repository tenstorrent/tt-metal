# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import ttnn

from ...layers.linear import RowParallelLinear
from ...parallel.manager import CCLManager, CCLOp
from ...utils import tensor
from ...utils.check import assert_quality

Ring, Linear = ttnn.Topology.Ring, ttnn.Topology.Linear


def _manager(mesh_shape: tuple[int, int], topologies: list) -> CCLManager:
    """No device: `topologies` is what the probe resolves Ring to per axis (Linear on a 2-chip axis); Linear stays."""
    manager = CCLManager.__new__(CCLManager)
    manager.mesh_device = SimpleNamespace(shape=mesh_shape)
    manager.topology = Ring
    manager._usable = lambda topology: list(topologies) if topology == Ring else [topology] * len(topologies)
    manager._topologies, manager._op_topologies = manager._usable(Ring), {}
    return manager


def _ccl_manager(mesh_shape: tuple[int, int], topologies: list, monkeypatch) -> tuple[CCLManager, dict]:
    """A manager whose all-gather / reduce-scatter ops only record the topology they are given."""
    manager = _manager(mesh_shape, topologies)
    manager.num_links = 1
    for name in ("get_barrier_semaphore", "get_ag_ping_pong_semaphore", "get_rs_ping_pong_semaphore"):
        setattr(manager, name, lambda mesh_axis: None)
    calls = {}

    def record(op):
        def run(tensor, **kwargs):
            calls[op] = kwargs["topology"]
            return tensor

        return run

    monkeypatch.setattr(ttnn.experimental, "all_gather_async", record("all_gather"))
    monkeypatch.setattr(ttnn.experimental, "reduce_scatter_minimal_async", record("reduce_scatter"))
    return manager, calls


def test_set_topology_overrides_one_op_on_one_axis() -> None:
    manager = _manager((4, 2), [Ring, Linear])
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]
    manager.set_topology(CCLOp.REDUCE_SCATTER, Linear, 0)
    assert [manager.get_topology(axis, CCLOp.REDUCE_SCATTER) for axis in (0, 1)] == [Linear, Linear]
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]


def test_set_topology_refuses_a_topology_the_axis_cannot_run(expect_error) -> None:
    manager = _manager((4, 2), [Ring, Linear])
    with expect_error(ValueError, "can't run"):
        manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    assert manager.get_topology(1, CCLOp.REDUCE_SCATTER) == Linear


@pytest.mark.parametrize(
    ("mesh_axis", "reduce_scatter_linear", "expected"),
    [(0, False, (Ring, Ring)), (1, False, (Linear, Linear)), (0, True, (Ring, Linear))],
    ids=["ring_axis", "line_axis", "linear_reduce_scatter"],
)
def test_all_gather_and_reduce_scatter_take_the_axis_topology(
    monkeypatch, mesh_axis, reduce_scatter_linear, expected
) -> None:
    manager, calls = _ccl_manager((4, 2), [Ring, Linear], monkeypatch)
    if reduce_scatter_linear:
        manager.set_topology(CCLOp.REDUCE_SCATTER, Linear, mesh_axis)
    x = SimpleNamespace(shape=[1, 1, 64, 64])
    manager.all_gather(x, dim=3, mesh_axis=mesh_axis, use_hyperparams=False)
    manager.reduce_scatter(x, dim=3, mesh_axis=mesh_axis)
    assert (calls["all_gather"], calls["reduce_scatter"]) == expected


@pytest.mark.parametrize(("mesh_axis", "intermediate_rows"), [(0, 1), (1, 2)])
def test_reduce_scatter_intermediate_holds_two_slices_on_a_line_axis(monkeypatch, mesh_axis, intermediate_rows) -> None:
    manager = _manager((4, 2), [Ring, Linear])
    manager._ping_pong_buffer_cache, manager._ping_pong_buffer_indices = {}, {}
    manager._used_ping_pong_keys = set()
    shapes = []
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *args: shapes.append(list(shape)))
    manager.get_rs_ping_pong_buffer([1, 1, 64, 128], 3, mesh_axis, device_synchronize=False)
    intermediate = [1, 1, 64, 128]
    intermediate[0] *= intermediate_rows
    assert shapes[0] == intermediate


@pytest.mark.parametrize(
    ("mesh_axis", "reduce_scatter"), [(1, None), (0, Linear)], ids=["line_axis", "linear_reduce_scatter"]
)
def test_fused_addcmul_on_a_line_axis_runs_matmul_reduce_scatter_then_addcmul(
    monkeypatch, mesh_axis, reduce_scatter
) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the line-axis branch only routes the call
    linear.ccl_manager = _manager((4, 2), [Ring, Linear])
    if reduce_scatter is not None:
        linear.ccl_manager.set_topology(CCLOp.REDUCE_SCATTER, reduce_scatter, mesh_axis)
    linear.mesh_axis = mesh_axis
    calls = []
    linear.forward = lambda x, **kwargs: calls.append(("forward", x, kwargs["dtype"])) or "rs"

    def fused(**kwargs):
        raise AssertionError("the Ring-only fused op ran on a line axis")

    monkeypatch.setattr(ttnn.experimental, "minimal_matmul_strided_reduce_scatter_async", fused)
    monkeypatch.setattr(ttnn, "addcmul", lambda a, t1, t2, value: calls.append(("addcmul", a, t1, t2, value)) or "out")
    assert linear.forward_fused_addcmul(["prefix", "suffix"], "a", "b", 0.5, dtype="bf16") == "out"
    assert calls == [("forward", ["prefix", "suffix"], "bf16"), ("addcmul", "a", "rs", "b", 0.5)]


def test_fused_addcmul_on_a_ring_axis_runs_the_fused_op(monkeypatch) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the fused op only records its arguments
    linear.ccl_manager = manager = _manager((4, 8), [Ring, Ring])
    manager.num_links = 2
    manager.get_rs_ping_pong_buffer = lambda *args, **kwargs: (None, "rs out")
    manager.get_rs_ping_pong_semaphore = lambda mesh_axis: None
    manager.get_mm_progress_counters_buffer = lambda: None
    linear.mesh_axis, linear.fsdp_mesh_axis, linear.bias = 0, None, None
    linear.weight = SimpleNamespace(data=SimpleNamespace(padded_shape=(128, 128)))
    linear.mesh_device = SimpleNamespace(compute_with_storage_grid_size=lambda: ttnn.CoreCoord(12, 10))
    linear.compute_config = linear.mm_memory_config = None
    links, calls = [], {}
    config = SimpleNamespace(
        get_params=lambda grid, num_links, M: links.append(num_links) or {"mm_window_blocks": None}
    )
    monkeypatch.setattr(
        ttnn.experimental,
        "minimal_matmul_strided_reduce_scatter_async",
        lambda **kwargs: calls.update(kwargs) or (None, "out"),
    )
    x = SimpleNamespace(shape=[1, 1, 64, 128], padded_shape=[1, 1, 64, 128])
    out = linear.forward_fused_addcmul(x, "a", "b", mmrs_config=config)
    assert (out, calls["topology"], calls["cluster_axis"], links) == ("out", ttnn.Topology.Ring, 0, [2])


# The mesh FLUX 3 Klein serves (4 x 8, Ring) and its data-parallel submeshes, each axis longer than one chip.
_SUBMESHES = [(4, 8), (4, 4), (4, 2), (2, 8), (2, 4), (2, 2), (1, 8)]
# (4, 4) and (2, 4) axis 1 are 4 of the 8 Galaxy columns: no wrap link, so both answer Linear.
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
    """The manager's topology on `axis` is the one the CCL ops resolve (`ttnn.get_usable_topology`; a 2-chip axis
    never rings, ccl_common.cpp:179), set_topology takes Ring only where that is Ring, and a reduce-scatter through
    the persistent buffers it sizes sums correctly."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    manager = CCLManager(submesh, num_links=1, topology=ttnn.Topology.Ring)
    n = submesh_shape[axis]
    x = torch.randn(1, 1, 32, 32 * n)
    tt_x = tensor.from_torch(x, device=submesh)
    ours, ops = manager.get_topology(axis), ttnn.get_usable_topology(tt_x, Ring, axis)
    assert ours == ops, f"{submesh_shape} axis {axis}: get_topology {ours}, the ops {ops}"
    if ops == Ring:
        manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, axis)
    else:
        with pytest.raises(ValueError, match="can't run"):
            manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, axis)
    out = manager.reduce_scatter(tt_x, dim=3, mesh_axis=axis, use_persistent_buffer=True)
    expected = n * x.bfloat16().float()
    for i, chip in enumerate(ttnn.get_device_tensors(out)):  # row-major over the submesh: slice k on coordinate k
        k = divmod(i, submesh_shape[1])[axis]
        assert_quality(expected[..., 32 * k : 32 * (k + 1)], ttnn.to_torch(chip).float(), pcc=0.999)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_default_topology_is_the_fabric_one(mesh_device: ttnn.MeshDevice) -> None:
    """With no topology the manager takes the fabric's: FABRIC_1D runs Linear, even on the ring-wired 8-chip axis."""
    manager = CCLManager(mesh_device)
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Linear, Linear]


@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 8)], indirect=True)
def test_manager_without_fabric(mesh_device: ttnn.MeshDevice) -> None:
    """With fabric off the init probe still answers, from the static mesh graph, as the ops would."""
    manager = CCLManager(mesh_device, topology=Ring)
    probe = tensor.from_torch(torch.zeros(32, 32), device=mesh_device)
    assert [manager.get_topology(axis) for axis in (0, 1)] == [
        ttnn.get_usable_topology(probe, Ring, axis) for axis in (0, 1)
    ]
