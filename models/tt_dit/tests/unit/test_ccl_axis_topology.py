# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

import ttnn

from ...layers.linear import RowParallelLinear
from ...parallel.manager import CCLManager

LINE_AXIS_1 = {1: ttnn.Topology.Linear}


def _manager(mesh_shape: tuple[int, int], topology: ttnn.Topology, axis_topologies=None) -> CCLManager:
    manager = CCLManager.__new__(CCLManager)  # no device: axis_topology reads only the mesh shape and the topologies
    manager.mesh_device = SimpleNamespace(shape=mesh_shape)
    manager.topology = manager.reduce_scatter_topology = topology
    manager.axis_topologies = axis_topologies or {}
    return manager


def _ccl_manager(mesh_shape: tuple[int, int], monkeypatch, axis_topologies=None) -> tuple[CCLManager, dict]:
    """A Ring-mesh manager whose all-gather / reduce-scatter ops only record the topology they are given."""
    manager = _manager(mesh_shape, ttnn.Topology.Ring, axis_topologies)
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


@pytest.mark.parametrize(
    ("mesh_shape", "topology", "axis_topologies", "mesh_axis", "expected"),
    [
        ((4, 8), ttnn.Topology.Ring, None, 0, ttnn.Topology.Ring),
        ((4, 8), ttnn.Topology.Ring, None, 1, ttnn.Topology.Ring),
        ((2, 8), ttnn.Topology.Ring, None, 0, ttnn.Topology.Linear),
        ((2, 8), ttnn.Topology.Ring, None, 1, ttnn.Topology.Ring),
        ((4, 2), ttnn.Topology.Ring, None, 0, ttnn.Topology.Ring),
        ((4, 2), ttnn.Topology.Ring, None, 1, ttnn.Topology.Linear),
        ((4, 2), ttnn.Topology.Linear, None, 0, ttnn.Topology.Linear),
        ((4, 2), ttnn.Topology.Ring, None, None, ttnn.Topology.Ring),
        ((4, 4), ttnn.Topology.Ring, None, 1, ttnn.Topology.Ring),
        ((4, 4), ttnn.Topology.Ring, LINE_AXIS_1, 0, ttnn.Topology.Ring),
        ((4, 4), ttnn.Topology.Ring, LINE_AXIS_1, 1, ttnn.Topology.Linear),
    ],
)
def test_axis_topology(mesh_shape, topology, axis_topologies, mesh_axis, expected) -> None:
    assert _manager(mesh_shape, topology, axis_topologies).axis_topology(mesh_axis) == expected


@pytest.mark.parametrize(
    ("mesh_shape", "axis_topologies", "mesh_axis", "expected"),
    [
        ((4, 2), None, 0, ttnn.Topology.Ring),
        ((4, 2), None, 1, ttnn.Topology.Linear),
        ((4, 4), LINE_AXIS_1, 0, ttnn.Topology.Ring),
        ((4, 4), LINE_AXIS_1, 1, ttnn.Topology.Linear),
    ],
)
def test_all_gather_and_reduce_scatter_take_the_axis_topology(
    monkeypatch, mesh_shape, axis_topologies, mesh_axis, expected
) -> None:
    manager, calls = _ccl_manager(mesh_shape, monkeypatch, axis_topologies)
    x = SimpleNamespace(shape=[1, 1, 64, 64])
    manager.all_gather(x, dim=3, mesh_axis=mesh_axis, use_hyperparams=False)
    manager.reduce_scatter(x, dim=3, mesh_axis=mesh_axis)
    assert calls == {"all_gather": expected, "reduce_scatter": expected}


@pytest.mark.parametrize(
    ("mesh_shape", "axis_topologies", "mesh_axis", "intermediate_rows"),
    [((4, 2), None, 0, 1), ((4, 2), None, 1, 2), ((4, 4), LINE_AXIS_1, 0, 1), ((4, 4), LINE_AXIS_1, 1, 2)],
)
def test_reduce_scatter_intermediate_holds_two_slices_on_a_line_axis(
    monkeypatch, mesh_shape, axis_topologies, mesh_axis, intermediate_rows
) -> None:
    manager = _manager(mesh_shape, ttnn.Topology.Ring, axis_topologies)
    manager._ping_pong_buffer_cache, manager._ping_pong_buffer_indices = {}, {}
    manager._used_ping_pong_keys = set()
    shapes = []
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *args: shapes.append(list(shape)))
    manager.get_rs_ping_pong_buffer([1, 1, 64, 128], 3, mesh_axis, device_synchronize=False)
    intermediate = [1, 1, 64, 128]
    intermediate[0] *= intermediate_rows
    assert shapes[0] == intermediate


def test_fused_addcmul_on_a_2_chip_axis_runs_matmul_reduce_scatter_then_addcmul(monkeypatch) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the line-axis branch only routes the call
    linear.ccl_manager = _manager((4, 2), ttnn.Topology.Ring)
    linear.mesh_axis = 1
    calls = []
    linear.forward = lambda x, **kwargs: calls.append(("forward", x, kwargs["dtype"])) or "rs"

    def fused(**kwargs):
        raise AssertionError("the Ring-only fused op ran on a line axis")

    monkeypatch.setattr(ttnn.experimental, "minimal_matmul_strided_reduce_scatter_async", fused)
    monkeypatch.setattr(ttnn, "addcmul", lambda a, t1, t2, value: calls.append(("addcmul", a, t1, t2, value)) or "out")
    assert linear.forward_fused_addcmul(["prefix", "suffix"], "a", "b", 0.5, dtype="bf16") == "out"
    assert calls == [("forward", ["prefix", "suffix"], "bf16"), ("addcmul", "a", "rs", "b", 0.5)]


def test_fused_addcmul_on_a_2_chip_axis_run_as_a_ring_takes_the_fused_op_with_its_links(monkeypatch) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the fused op only records its arguments
    linear.ccl_manager = manager = _manager((4, 2), ttnn.Topology.Ring)
    manager.num_links = 2
    manager.get_rs_ping_pong_buffer = lambda *args, **kwargs: (None, "rs out")
    manager.get_rs_ping_pong_semaphore = lambda mesh_axis: None
    manager.get_mm_progress_counters_buffer = lambda: None
    linear.mesh_axis, linear.fsdp_mesh_axis, linear.bias = 1, None, None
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
    out = linear.forward_fused_addcmul(x, "a", "b", mmrs_config=config, topology=ttnn.Topology.Ring, num_links=1)
    assert (out, calls["topology"], calls["cluster_axis"], links) == ("out", ttnn.Topology.Ring, 1, [1])
