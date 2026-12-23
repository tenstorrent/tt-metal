# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn

from ...layers.linear import RowParallelLinear
from ...models.transformers.ltx.transformer_ltx import LTXTransformerBlock
from ...models.transformers.minimax_h3 import attention_minimax_h3
from ...models.transformers.wan2_2 import attention_wan
from ...parallel.config import DiTParallelConfig
from ...parallel.manager import _2D_FABRICS, CCLManager, CCLOp
from ...utils import tensor
from ...utils.check import assert_quality

Ring, Linear = ttnn.Topology.Ring, ttnn.Topology.Linear


def _manager(ring: list, shape: tuple = (4, 8), topology=None) -> CCLManager:
    """A manager without a device. `ring` is the per-axis topology for a None request; any other request applies to
    every axis."""
    manager = CCLManager.__new__(CCLManager)
    manager.mesh_device, manager.topology = SimpleNamespace(shape=shape), topology
    manager._usable = lambda topology: list(ring) if topology is None else [topology] * len(ring)
    manager._topologies, manager._op_topologies = manager._usable(None), {}
    manager._used_ping_pong_keys = set()
    return manager


def test_set_topology_overrides_one_op_on_one_axis() -> None:
    manager = _manager([Ring, Linear])
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]
    manager.set_topology(CCLOp.REDUCE_SCATTER, Linear, 0)
    assert [manager.get_topology(axis, CCLOp.REDUCE_SCATTER) for axis in (0, 1)] == [Linear, Linear]
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Ring, Linear]


@pytest.mark.parametrize(("op", "axis"), [("reduce_scatter", 0), (CCLOp.REDUCE_SCATTER, -1), (CCLOp.REDUCE_SCATTER, 2)])
def test_set_topology_refuses_an_op_or_axis_it_does_not_know(expect_error, op, axis) -> None:
    with expect_error(ValueError, "takes a CCLOp and a mesh axis"):
        _manager([Ring, Linear]).set_topology(op, Linear, axis)


@pytest.mark.parametrize("topology", [ttnn.Topology.Mesh, ttnn.Topology.Torus, "ring"], ids=["mesh", "torus", "str"])
def test_set_topology_takes_only_ring_or_linear(expect_error, topology) -> None:
    with expect_error(ValueError, "takes Ring or Linear"):
        _manager([Ring, Linear]).set_topology(CCLOp.REDUCE_SCATTER, topology, 0)


def test_set_topology_refuses_a_topology_the_axis_cannot_run(expect_error) -> None:
    manager = _manager([Ring, Linear])
    with expect_error(ValueError, "can't run"):
        manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, 1)
    assert manager.get_topology(1, CCLOp.REDUCE_SCATTER) == Linear


@pytest.mark.parametrize("fused_first", [True, False], ids=["fused_first", "plain_first"])
def test_reduce_scatter_buffers_keep_output_only_pairs_apart(monkeypatch, fused_first) -> None:
    """The fused matmul + reduce-scatter's output-only pair and a plain reduce-scatter's full pair of the same shape and
    axis are separate entries in either order: the plain one has intermediates, and no output buffer is shared."""
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh_device: None)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *args: object())
    manager = _manager([Ring, Linear])
    manager._ping_pong_buffer_cache, manager._ping_pong_buffer_indices = {}, {}
    shape = (1, 1, 64, 256)
    calls = [{"return_intermediate": False}, {}]
    pairs = [manager.get_rs_ping_pong_buffer(shape, 3, 0, **kw) for kw in (calls if fused_first else calls[::-1])]
    fused, plain = pairs if fused_first else pairs[::-1]
    assert fused[0] is None and plain[0] is not None
    assert fused[1] is not plain[1]
    assert len(manager._ping_pong_buffer_cache) == 2


@pytest.mark.parametrize(
    ("fabric", "is_2d"),
    [
        (ttnn.FabricConfig.FABRIC_1D, False),
        (ttnn.FabricConfig.FABRIC_1D_RING, False),
        (ttnn.FabricConfig.FABRIC_2D, True),
        (ttnn.FabricConfig.FABRIC_2D_TORUS_X, True),
        (ttnn.FabricConfig.MGD_DEFAULT, True),
    ],
    ids=["fabric_1d", "fabric_1d_ring", "fabric_2d", "torus_x", "mgd_default"],
)
def test_fabric_is_2d(monkeypatch, fabric, is_2d) -> None:
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device: fabric)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh_device: None)
    monkeypatch.setattr(CCLManager, "_usable", lambda self, topology: [Ring, Linear])
    for name in ("_init_subdevice", "_init_semaphores"):
        monkeypatch.setattr(CCLManager, name, lambda self: None)
    assert CCLManager(SimpleNamespace()).fabric_is_2d == is_2d


def test_2d_fabrics_match_the_fabric_layer() -> None:
    """The manager's 2-D set is is_2d_fabric_config's (fabric.cpp): every FABRIC_2D* config and MGD_DEFAULT."""
    configs = ttnn.FabricConfig.__members__
    assert _2D_FABRICS == {f for name, f in configs.items() if name.startswith("FABRIC_2D") or name == "MGD_DEFAULT"}


@pytest.mark.parametrize("topology", ["ring", ttnn.FabricType.TORUS_X], ids=["str", "fabric_type"])
def test_manager_refuses_an_unknown_topology(expect_error, topology) -> None:
    with expect_error(ValueError, "can't take topology"):
        CCLManager._usable(CCLManager.__new__(CCLManager), topology)


@pytest.mark.parametrize(
    ("mesh_axis", "reduce_scatter"), [(1, None), (0, Linear)], ids=["line_axis", "linear_reduce_scatter"]
)
def test_fused_addcmul_raises_on_a_linear_axis(expect_error, mesh_axis, reduce_scatter) -> None:
    # No device needed: it raises before running any op.
    linear = RowParallelLinear.__new__(RowParallelLinear)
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
    # No device needed: the ops are stubs.
    block = LTXTransformerBlock.__new__(LTXTransformerBlock)
    block.ccl_manager = _manager([Ring, Linear])
    block.ccl_manager.topology = Ring
    if reduce_scatter is not None:
        block.ccl_manager.set_topology(CCLOp.REDUCE_SCATTER, reduce_scatter, 0)
    block.parallel_config = SimpleNamespace(tensor_parallel=SimpleNamespace(mesh_axis=0, factor=1))
    block.ff_compute_kernel_config = None
    monkeypatch.setattr(ttnn, "addcmul", lambda a, b, c: b)
    assert block._modulated_ffn(_FeedForward(), lambda x: x, "x", "shift", "scale", "gate") == path


@pytest.mark.parametrize(("sp_axis", "use_exp"), [(Ring, True), (Linear, False)], ids=["ring", "linear"])
@pytest.mark.parametrize("module", [attention_wan, attention_minimax_h3], ids=["wan", "minimax_h3"])
def test_exp_ring_sdpa_needs_a_ring_sequence_parallel_axis(monkeypatch, module, sp_axis, use_exp) -> None:
    """TP 4 x SP 32 takes the exp ring SDPA only when its sequence-parallel axis rings, since that op runs Ring only."""
    # No device needed: the layers, tensors and configs the constructors build are stubs.
    stubs = ["ColParallelLinear", "DistributedRMSNorm", "bf16_tensor"]
    if module is attention_wan:
        stubs.append("LoRAColParallelLinear")
    for name in stubs:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "is_blackhole", lambda: True)
    monkeypatch.setattr(ttnn, "SDPAProgramConfig", lambda **kwargs: object())
    monkeypatch.setattr(ttnn, "init_device_compute_kernel_config", lambda *args, **kwargs: object())
    mesh_device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=12, y=10), arch=lambda: None)
    kwargs = dict(
        mesh_device=mesh_device,
        ccl_manager=_manager([Ring, sp_axis], shape=(4, 32), topology=Ring),
        parallel_config=DiTParallelConfig.from_tuples(cfg=(1, 0), sp=(32, 1), tp=(4, 0)),
    )
    if module is attention_wan:
        attention = attention_wan.WanAttention(dim=5120, num_heads=40, **kwargs)
    else:
        attention = attention_minimax_h3.MiniMaxH3Attention(hidden_size=7168, num_heads=56, head_dim=128, **kwargs)
    assert attention.use_exp_ring_sdpa is use_exp


# A Galaxy and its submeshes. An axis rings only if it spans the whole Galaxy axis, since only then is the wrap link
# there. So axis 1 of (4, 4) and (2, 4) is Linear, and a 2-chip axis is always Linear.
_GALAXY = (4, 8)
_SUBMESHES = [(4, 8), (4, 4), (4, 2), (2, 8), (2, 4), (2, 2), (1, 8)]
_CELLS = [
    pytest.param(shape, axis, Ring if shape[axis] == _GALAXY[axis] else Linear, id=f"{shape[0]}x{shape[1]}-axis{axis}")
    for shape in _SUBMESHES
    for axis in (0, 1)
    if shape[axis] > 1
]


@pytest.mark.parametrize("mesh_device", [_GALAXY], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "require_exact_physical_num_devices": True}],
    indirect=True,
)
@pytest.mark.parametrize(("submesh_shape", "axis", "topology"), _CELLS)
def test_get_topology_matches_the_ops(
    mesh_device: ttnn.MeshDevice, submesh_shape, axis, topology, expect_error
) -> None:
    """Checks, on each submesh:
    - the manager resolves `axis` to `topology`;
    - set_topology accepts Ring only on an axis that rings;
    - a Ring request warns about an axis that doesn't ring, and raises if none does;
    - a reduce-scatter through the manager's persistent buffers sums correctly."""
    submesh = mesh_device.create_submesh(ttnn.MeshShape(*submesh_shape))
    if any(n == g for n, g in zip(submesh_shape, _GALAXY)):
        warnings = []
        sink = logger.add(warnings.append, level="WARNING")
        try:
            manager = CCLManager(submesh, num_links=1, topology=Ring)
        finally:
            logger.remove(sink)
        # Some axis rings, so a None request gives Ring to ops that take a single topology.
        assert CCLManager(submesh, num_links=1).topology == Ring
        open_axis = any(n > 1 and n != g for n, g in zip(submesh_shape, _GALAXY))
        assert any("no wrap-around link" in warning for warning in warnings) == open_axis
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
    if topology == Ring:
        manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, axis)
    else:
        with expect_error(ValueError, "can't run"):
            manager.set_topology(CCLOp.REDUCE_SCATTER, Ring, axis)
    out = manager.reduce_scatter(tt_x, dim=3, mesh_axis=axis, use_persistent_buffer=True)
    expected = n * x.bfloat16().float()
    # Chips come row-major; the chip at coordinate k along `axis` holds slice k.
    for i, chip in enumerate(ttnn.get_device_tensors(out)):
        k = divmod(i, submesh_shape[1])[axis]
        assert_quality(expected[..., 32 * k : 32 * (k + 1)], ttnn.to_torch(chip).float(), pcc=0.999, ccc=0.999)


# The fabric dims each config wraps: TORUS_Y rings dim 0, TORUS_X dim 1.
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
    [{"fabric_config": fabric, "require_exact_physical_num_devices": True} for fabric in _WRAPS],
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


@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 8)], indirect=True)
def test_manager_without_fabric(mesh_device: ttnn.MeshDevice, expect_error) -> None:
    """With fabric off nothing wraps: every axis runs Linear, even where the mesh is ring-wired, so Ring raises on a
    mesh longer than one chip."""
    manager = CCLManager(mesh_device)
    assert [manager.get_topology(axis) for axis in (0, 1)] == [Linear, Linear]
    if mesh_device.shape[1] > 1:
        with expect_error(ValueError, "no axis"):
            CCLManager(mesh_device, topology=Ring)


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_axis_topology_refuses_an_axis_the_mesh_lacks(mesh_device: ttnn.MeshDevice, expect_error) -> None:
    with expect_error(RuntimeError, "out of range"):
        ttnn.get_axis_topology(mesh_device, ttnn.get_fabric_config(mesh_device), 2)


@pytest.mark.parametrize(
    "fabric_config",
    [ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricConfig.FABRIC_2D_TORUS_X, ttnn.FabricConfig.FABRIC_2D],
    ids=["fabric_1d_ring", "torus_x", "fabric_2d"],
)
def test_wrap_check_refuses_a_1d_mesh(expect_error, fabric_config) -> None:
    """A wrapping config refuses a 1-D mesh; one that never wraps answers Linear without looking at it."""
    try:
        chips = ttnn.get_num_devices()
    except RuntimeError:
        # With no chips at all, the count itself raises.
        chips = 0
    if chips < 8:
        pytest.skip("needs 8 chips")
    # Fabric is off; the mesh-rank check runs before any link query.
    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape([8]))
    try:
        if fabric_config == ttnn.FabricConfig.FABRIC_2D:
            assert ttnn.get_axis_topology(mesh_device, fabric_config, 0) == Linear
        else:
            with expect_error(RuntimeError, "needs a 2-D mesh"):
                ttnn.get_axis_topology(mesh_device, fabric_config, 0)
    finally:
        ttnn.close_mesh_device(mesh_device)
