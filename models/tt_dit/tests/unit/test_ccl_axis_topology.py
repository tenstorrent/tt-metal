# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import ttnn

from ...layers.linear import RowParallelLinear
from ...parallel.manager import CCLManager
from ...utils import tensor
from ...utils.check import assert_quality


def _manager(mesh_shape: tuple[int, int], topology: ttnn.Topology, ring_axes: tuple[bool, ...] | None = None):
    """No device: axis_topology reads only the mesh shape, the topologies and which axes close a ring (by default every
    axis longer than 2 chips, as on a whole Galaxy)."""
    manager = CCLManager.__new__(CCLManager)
    manager.mesh_device = SimpleNamespace(shape=mesh_shape)
    manager.topology = manager.reduce_scatter_topology = topology
    manager.ring_axes = tuple(n > 2 for n in mesh_shape) if ring_axes is None else ring_axes
    return manager


def _ccl_manager(mesh_shape: tuple[int, int], monkeypatch) -> tuple[CCLManager, dict]:
    """A Ring-mesh manager whose all-gather / reduce-scatter ops only record the topology they are given."""
    manager = _manager(mesh_shape, ttnn.Topology.Ring)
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
    ("mesh_shape", "topology", "mesh_axis", "expected"),
    [
        ((4, 8), ttnn.Topology.Ring, 0, ttnn.Topology.Ring),
        ((4, 8), ttnn.Topology.Ring, 1, ttnn.Topology.Ring),
        ((2, 8), ttnn.Topology.Ring, 0, ttnn.Topology.Linear),
        ((2, 8), ttnn.Topology.Ring, 1, ttnn.Topology.Ring),
        ((4, 2), ttnn.Topology.Ring, 0, ttnn.Topology.Ring),
        ((4, 2), ttnn.Topology.Ring, 1, ttnn.Topology.Linear),
        ((4, 2), ttnn.Topology.Linear, 0, ttnn.Topology.Linear),
        ((4, 2), ttnn.Topology.Ring, None, ttnn.Topology.Ring),
    ],
)
def test_axis_topology(mesh_shape, topology, mesh_axis, expected) -> None:
    assert _manager(mesh_shape, topology).axis_topology(mesh_axis) == expected


@pytest.mark.parametrize(
    ("mesh_shape", "topology", "fabric", "hosts", "probed"),
    [
        ((4, 8), ttnn.Topology.Ring, ttnn.FabricConfig.FABRIC_1D_RING, 1, True),
        ((4, 8), ttnn.Topology.Linear, ttnn.FabricConfig.FABRIC_1D_RING, 1, False),
        ((4, 8), ttnn.Topology.Ring, ttnn.FabricConfig.DISABLED, 1, False),
        ((2, 2), ttnn.Topology.Ring, ttnn.FabricConfig.FABRIC_1D_RING, 1, False),
        ((8,), ttnn.Topology.Ring, ttnn.FabricConfig.FABRIC_1D_RING, 1, False),
        ((4, 32), ttnn.Topology.Ring, ttnn.FabricConfig.FABRIC_1D_RING, 4, False),
    ],
    ids=["ring", "linear_manager", "no_fabric", "short_axes", "1d_mesh", "multihost"],
)
def test_ring_axes_probe_only_a_ring_manager_on_a_single_host_2d_fabric_mesh(
    monkeypatch, mesh_shape, topology, fabric, hosts, probed
):
    """The probe asks the ops' rule (axis 1 unwired here); without it an axis longer than 2 chips counts as a ring."""
    manager = _manager(mesh_shape, topology)
    asked, freed = [], []
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: hosts > 1)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: hosts)
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device: fabric)
    monkeypatch.setattr(ttnn, "from_torch", lambda *args, **kwargs: "probe")
    monkeypatch.setattr(ttnn, "deallocate", freed.append)
    unwired = {0: ttnn.Topology.Ring, 1: ttnn.Topology.Linear}
    monkeypatch.setattr(ttnn, "get_usable_topology", lambda probe, topology, axis: asked.append(axis) or unwired[axis])
    rings = manager._ring_axes()
    assert (rings, asked, freed) == (
        ((True, False), [0, 1], ["probe"]) if probed else (tuple(n > 2 for n in mesh_shape), [], [])
    )


def test_axis_topology_is_linear_on_a_partial_ring() -> None:
    Ring, Linear = ttnn.Topology.Ring, ttnn.Topology.Linear
    manager = _manager((4, 4), ttnn.Topology.Ring, ring_axes=(True, False))  # 4 of the 8 Galaxy columns
    assert [manager.axis_topology(axis) for axis in (0, 1, None)] == [Ring, Linear, Ring]


@pytest.mark.parametrize(
    ("mesh_shape", "mesh_axis", "expected"),
    [((4, 2), 0, ttnn.Topology.Ring), ((4, 2), 1, ttnn.Topology.Linear)],
)
def test_all_gather_and_reduce_scatter_take_the_axis_topology(monkeypatch, mesh_shape, mesh_axis, expected) -> None:
    manager, calls = _ccl_manager(mesh_shape, monkeypatch)
    x = SimpleNamespace(shape=[1, 1, 64, 64])
    manager.all_gather(x, dim=3, mesh_axis=mesh_axis, use_hyperparams=False)
    manager.reduce_scatter(x, dim=3, mesh_axis=mesh_axis)
    assert calls == {"all_gather": expected, "reduce_scatter": expected}


@pytest.mark.parametrize(("mesh_shape", "mesh_axis", "intermediate_rows"), [((4, 2), 0, 1), ((4, 2), 1, 2)])
def test_reduce_scatter_intermediate_holds_two_slices_on_a_line_axis(
    monkeypatch, mesh_shape, mesh_axis, intermediate_rows
) -> None:
    manager = _manager(mesh_shape, ttnn.Topology.Ring)
    manager._ping_pong_buffer_cache, manager._ping_pong_buffer_indices = {}, {}
    manager._used_ping_pong_keys = set()
    shapes = []
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *args: shapes.append(list(shape)))
    manager.get_rs_ping_pong_buffer([1, 1, 64, 128], 3, mesh_axis, device_synchronize=False)
    intermediate = [1, 1, 64, 128]
    intermediate[0] *= intermediate_rows
    assert shapes[0] == intermediate


@pytest.mark.parametrize(
    ("mesh_shape", "mesh_axis", "reduce_scatter_topology"),
    [((4, 2), 1, ttnn.Topology.Ring), ((4, 8), 0, ttnn.Topology.Linear)],
    ids=["2_chip_axis", "linear_reduce_scatter"],
)
def test_fused_addcmul_on_a_line_axis_runs_matmul_reduce_scatter_then_addcmul(
    monkeypatch, mesh_shape, mesh_axis, reduce_scatter_topology
) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the line-axis branch only routes the call
    linear.ccl_manager = _manager(mesh_shape, ttnn.Topology.Ring)
    linear.ccl_manager.reduce_scatter_topology = reduce_scatter_topology
    linear.mesh_axis = mesh_axis
    calls = []
    linear.forward = lambda x, **kwargs: calls.append(("forward", x, kwargs["dtype"])) or "rs"

    def fused(**kwargs):
        raise AssertionError("the Ring-only fused op ran on a line axis")

    monkeypatch.setattr(ttnn.experimental, "minimal_matmul_strided_reduce_scatter_async", fused)
    monkeypatch.setattr(ttnn, "addcmul", lambda a, t1, t2, value: calls.append(("addcmul", a, t1, t2, value)) or "out")
    assert linear.forward_fused_addcmul(["prefix", "suffix"], "a", "b", 0.5, dtype="bf16") == "out"
    assert calls == [("forward", ["prefix", "suffix"], "bf16"), ("addcmul", "a", "rs", "b", 0.5)]


def _fused_op_linear(monkeypatch, mesh_shape: tuple[int, int], mesh_axis: int):
    """A Ring-manager RowParallelLinear without a device whose fused op only records its arguments and num_links."""
    linear = RowParallelLinear.__new__(RowParallelLinear)
    linear.ccl_manager = manager = _manager(mesh_shape, ttnn.Topology.Ring)
    manager.num_links = 2
    manager.get_rs_ping_pong_buffer = lambda *args, **kwargs: (None, "rs out")
    manager.get_rs_ping_pong_semaphore = lambda mesh_axis: None
    manager.get_mm_progress_counters_buffer = lambda: None
    linear.mesh_axis, linear.fsdp_mesh_axis, linear.bias = mesh_axis, None, None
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
    return linear, x, config, calls, links


@pytest.mark.parametrize(
    "overrides",
    [{"num_links": 1}, {"topology": ttnn.Topology.Ring, "num_links": 1}],
    ids=["num_links", "ring_restated"],
)
def test_fused_addcmul_overrides_on_a_ring_axis_reach_the_fused_op(monkeypatch, overrides) -> None:
    linear, x, config, calls, links = _fused_op_linear(monkeypatch, (4, 8), 0)
    out = linear.forward_fused_addcmul(x, "a", "b", mmrs_config=config, **overrides)
    assert (out, calls["topology"], calls["cluster_axis"], links) == ("out", ttnn.Topology.Ring, 0, [1])


@pytest.mark.parametrize(("num_links", "links"), [(None, 2), (1, 1)], ids=["ring", "ring_1_link"])
def test_fused_addcmul_ring_on_a_ring_managers_2_chip_axis_reaches_the_fused_op(monkeypatch, num_links, links) -> None:
    linear, x, config, calls, used = _fused_op_linear(monkeypatch, (4, 2), 1)
    out = linear.forward_fused_addcmul(
        x, "a", "b", mmrs_config=config, topology=ttnn.Topology.Ring, num_links=num_links
    )
    assert (out, calls["topology"], calls["cluster_axis"], used) == ("out", ttnn.Topology.Ring, 1, [links])


@pytest.mark.parametrize(
    "overrides",
    [{"topology": ttnn.Topology.Ring}, {"topology": ttnn.Topology.Ring, "num_links": 1}],
    ids=["ring", "ring_1_link"],
)
def test_fused_addcmul_ring_on_a_linear_managers_2_chip_axis_is_refused(expect_error, overrides) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the refusal comes before any op
    linear.ccl_manager = _manager((4, 2), ttnn.Topology.Linear)
    linear.mesh_axis = 1
    with expect_error(ValueError, "the fused op runs a 2-chip axis as Ring only under a Ring manager"):
        linear.forward_fused_addcmul("x", "a", "b", **overrides)


@pytest.mark.parametrize(
    "overrides",
    [{"topology": ttnn.Topology.Linear}, {"num_links": 1}, {"topology": ttnn.Topology.Linear, "num_links": 1}],
    ids=["topology", "num_links", "both"],
)
def test_fused_addcmul_overrides_on_a_line_axis_are_refused(expect_error, overrides) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the refusal comes before any op
    linear.ccl_manager = _manager((4, 2), ttnn.Topology.Ring)
    linear.mesh_axis = 1
    with expect_error(ValueError, "override the fused op only, which is Ring only"):
        linear.forward_fused_addcmul("x", "a", "b", **overrides)


@pytest.mark.parametrize(
    "overrides",
    [{"topology": ttnn.Topology.Ring}, {"topology": ttnn.Topology.Ring, "num_links": 1}],
    ids=["ring", "ring_1_link"],
)
@pytest.mark.parametrize("mesh_axis", [0, None], ids=["axis0", "no_axis"])
def test_fused_addcmul_ring_on_a_longer_line_axis_is_refused(expect_error, overrides, mesh_axis) -> None:
    linear = RowParallelLinear.__new__(RowParallelLinear)  # no device: the refusal comes before any op
    linear.ccl_manager = _manager((4, 8), ttnn.Topology.Linear)
    linear.mesh_axis = mesh_axis
    with expect_error(ValueError, "override the fused op only, which is Ring only"):
        linear.forward_fused_addcmul("x", "a", "b", **overrides)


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
def test_axis_topology_matches_the_ops(mesh_device: ttnn.MeshDevice, submesh_shape, axis) -> None:
    """`axis_topology` gives the topology the CCL ops resolve (`ttnn.get_usable_topology`) on `axis`, and a
    reduce-scatter through the persistent buffers it sizes sums correctly there."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    manager = CCLManager(submesh, num_links=1, topology=ttnn.Topology.Ring)
    n = submesh_shape[axis]
    x = torch.randn(1, 1, 32, 32 * n)
    tt_x = tensor.from_torch(x, device=submesh)
    ours, ops = manager.axis_topology(axis), ttnn.get_usable_topology(tt_x, ttnn.Topology.Ring, axis)
    assert ours == ops, f"{submesh_shape} axis {axis}: axis_topology {ours}, the ops {ops}"
    out = manager.reduce_scatter(tt_x, dim=3, mesh_axis=axis, use_persistent_buffer=True)
    expected = n * x.bfloat16().float()
    for i, chip in enumerate(ttnn.get_device_tensors(out)):  # row-major over the submesh: slice k on coordinate k
        k = divmod(i, submesh_shape[1])[axis]
        assert_quality(expected[..., 32 * k : 32 * (k + 1)], ttnn.to_torch(chip).float(), pcc=0.999)
