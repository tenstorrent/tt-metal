# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Klein on DP4 groups ((4, 2) submeshes of a Ring Galaxy, SP4 over axis 0, TP2 over axis 1), host only."""

from types import SimpleNamespace

import pytest

import ttnn

from ....layers.module import Module
from ....models.transformers.flux3_klein import transformer_flux3_klein
from ....models.transformers.flux3_klein.transformer_block_flux3_klein import (
    FUSED_QKV_MLP_IN_GRID_Y,
    Flux3KleinTransformerBlock,
)
from ....models.transformers.flux3_klein.matmul_configs_flux3_klein import (
    SP4_TP2_LOCAL_ROWS,
    register_split_matmul_configs,
)
from ....models.transformers.flux3_klein.transformer_flux3_klein import Flux3KleinSequenceLayout
from ....parallel.manager import CCLManager
from ....pipelines.flux3_klein.packing import TEXT_BUCKETS, TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH
from ....pipelines.flux3_klein.pipeline_flux3_klein import (
    _FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE,
    REFERENCE_TOKEN_BUCKETS,
    SIZES,
    Flux3KleinPipeline,
    dit_ccl_manager,
)
from ....utils import matmul

SP = 4


@pytest.fixture
def ccl(monkeypatch):
    """Builds the DiT's CCLManager per mesh shape as Flux3KleinPipeline does (DP8's (2, 2) groups ask for Linear), with
    no device: every axis longer than 2 chips rings, and each pair has 2 forwarding links."""
    monkeypatch.setattr(CCLManager, "_init_subdevice", lambda self: None)
    monkeypatch.setattr(CCLManager, "_init_semaphores", lambda self: None)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh_device: None)
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device=None: ttnn.FabricConfig.FABRIC_1D_RING)
    monkeypatch.setattr(
        ttnn,
        "get_axis_topology",
        lambda mesh_device, fabric, axis: ttnn.Topology.Ring if mesh_device.shape[axis] > 2 else ttnn.Topology.Linear,
    )
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 2)

    def make(mesh_shape: tuple[int, int], tp_axis: int) -> CCLManager:
        topology = ttnn.Topology.Linear if mesh_shape == (2, 2) else None
        mesh = SimpleNamespace(shape=ttnn.MeshShape(*mesh_shape))
        return dit_ccl_manager(mesh, num_links=2, topology=topology, tp_axis=tp_axis)

    return make


def _parallel(mesh_shape: tuple[int, int], tp_axis: int) -> SimpleNamespace:
    return SimpleNamespace(
        tensor_parallel=SimpleNamespace(mesh_axis=tp_axis, factor=mesh_shape[tp_axis]),
        sequence_parallel=SimpleNamespace(factor=mesh_shape[1 - tp_axis]),
    )


def _block(ccl, mesh_shape: tuple[int, int], tp_axis: int) -> Flux3KleinTransformerBlock:
    return Flux3KleinTransformerBlock(
        device=SimpleNamespace(compute_with_storage_grid_size=lambda: ttnn.CoreCoord(12, FUSED_QKV_MLP_IN_GRID_Y - 1)),
        ccl_manager=ccl(mesh_shape, tp_axis),
        parallel_config=_parallel(mesh_shape, tp_axis),
        fuse_qkv_mlp_in=True,
    )


def test_fused_qkv_mlp_in_rejects_a_two_chip_tp_axis(ccl, expect_error) -> None:
    with expect_error(ValueError, "fuse_qkv_mlp_in needs a ring TP axis"):
        _block(ccl, (4, 2), tp_axis=1)


def test_fused_qkv_mlp_in_takes_a_ring_tp_axis(ccl, expect_error) -> None:
    # past the topology check: the stub grid, one row short of FUSED_QKV_MLP_IN_GRID_Y, stops it at the core-count check
    with expect_error(ValueError, "rows of cores"):
        _block(ccl, (4, 8), tp_axis=0)


@pytest.mark.parametrize(
    ("mesh_shape", "tp_axis", "path"),
    [((4, 8), 0, "fused"), ((4, 2), 1, "addcmul"), ((2, 2), 1, "pair fused")],
)
def test_proj_out_fuses_its_reduce_scatter_on_a_ring_tp_axis_or_a_tabled_pair(
    monkeypatch, ccl, mesh_shape, tp_axis, path
) -> None:
    used = []

    class ProjOut:
        def __call__(self, parts):
            return "out"

        def forward_fused_addcmul(self, *args, **kwargs):
            used.append("fused" if kwargs.get("mmrs_config") is None else "pair fused")

    parallel = _parallel(mesh_shape, tp_axis)

    block = SimpleNamespace(
        norm=lambda x, **kwargs: x,
        attn=SimpleNamespace(forward=lambda **kwargs: ("attn", None)),
        proj_mlp=lambda x, **kwargs: "mlp",
        proj_out=ProjOut(),
        _ccl_manager=ccl(mesh_shape, tp_axis),
        _parallel_config=parallel,
        _mesh_device=SimpleNamespace(compute_with_storage_grid_size=lambda: ttnn.CoreCoord(12, 10)),
        _precomputed_qkv_mlp=lambda x_norm: None,
        proj_out_mmrs_config=Flux3KleinTransformerBlock.proj_out_mmrs_config.fget(
            SimpleNamespace(_parallel_config=parallel)
        ),
    )
    block.fuses_proj_out = Flux3KleinTransformerBlock.fuses_proj_out.fget(block)
    monkeypatch.setattr(ttnn, "unsqueeze", lambda x, dim: x)
    monkeypatch.setattr(ttnn, "squeeze", lambda x, dim: x)
    monkeypatch.setattr(ttnn, "addcmul", lambda *args: used.append("addcmul"))
    x = SimpleNamespace(padded_shape=(1, 1024, 768), shape=(1, 1024, 768))
    Flux3KleinTransformerBlock.forward(block, x, rope=None, mod=("shift", "scale", "gate"), logical_length=1024)
    assert used == [path]


@pytest.mark.parametrize(("mesh_shape", "tp_axis", "fused"), [((4, 8), 0, True), ((4, 2), 1, False), ((2, 2), 1, True)])
def test_mode_blocks_clone_only_after_a_fused_proj_out(monkeypatch, ccl, mesh_shape, tp_axis, fused) -> None:
    class Block(Module):
        fuses_proj_out = Flux3KleinTransformerBlock.fuses_proj_out
        proj_out_mmrs_config = Flux3KleinTransformerBlock.proj_out_mmrs_config

        def __init__(self, *, ccl_manager, parallel_config, **kwargs) -> None:
            super().__init__()
            self._ccl_manager, self._parallel_config = ccl_manager, parallel_config

        def forward(self, x, **kwargs):
            return x

    monkeypatch.setattr(transformer_flux3_klein, "Flux3KleinTransformerBlock", Block)
    monkeypatch.setattr(ttnn, "clone", lambda x: ("clone", x))
    stacks = transformer_flux3_klein.Flux3KleinModeBlocks(
        device=None,
        ccl_manager=ccl(mesh_shape, tp_axis),
        parallel_config=_parallel(mesh_shape, tp_axis),
        is_fsdp=False,
        fuse_qkv_mlp_in=False,
    )
    assert stacks.forward("image", "x") == (("clone", "x") if fused else "x")


def test_dp4_mlp_rows_are_the_served_layouts() -> None:
    rows = set()
    for size in SIZES:
        for ref in (0, *REFERENCE_TOKEN_BUCKETS):
            for text in TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH.get((size, ref), TEXT_BUCKETS):
                layout = Flux3KleinSequenceLayout(
                    SP, {"image": (size // 16) ** 2, "image_cond": ref, "text": text}, 1, ref
                )
                rows |= {sum(layout.local_rows.values()), layout.local_rows["image"]}
    assert tuple(sorted(m for m in rows if m >= 2048)) == SP4_TP2_LOCAL_ROWS


def test_dp4_mlp_rows_have_blockings(monkeypatch) -> None:
    grid = dict(matmul.grid_12_9_configs)
    monkeypatch.setattr(matmul, "agmm_shape_configs", {})
    monkeypatch.setattr(matmul, "matmul_shape_configs", {})
    try:
        register_split_matmul_configs(4, 2)
        for m in SP4_TP2_LOCAL_ROWS:
            assert (m, 3072, 9216) in matmul.grid_12_9_configs, m
            if m not in (2048, 2304):
                assert (m, 3072, 4608) in matmul.grid_12_9_configs, m
    finally:
        matmul.grid_12_9_configs.clear()
        matmul.grid_12_9_configs.update(grid)
        matmul._clear_config_caches()


def test_claim_pairs_frees_only_pairs_other_largest_size_layouts_used(monkeypatch) -> None:
    monkeypatch.setattr(ttnn, "synchronize_device", lambda device: None)
    small, r0, r1 = ("distilled", 1024, 0, 1024), ("distilled", 4096, 0, 1024), ("distilled", 4096, 4096, 2048)
    ccl, freed = SimpleNamespace(live=set(), used=set()), []

    def take_used():
        used, ccl.used = ccl.used, set()
        return used

    def free(keys):
        freed.extend(keys)
        ccl.live.difference_update(keys)

    ccl.ping_pong_keys = lambda: set(ccl.live)
    ccl.take_used_ping_pong_keys = take_used
    ccl.free_ping_pong_buffers = free
    pipe = Flux3KleinPipeline.__new__(Flux3KleinPipeline)
    pipe._device, pipe._ccl_managers, pipe._ccl_buffer_users, pipe._last_request_shape = None, (ccl,), {}, None

    def render(layout, *keys):
        pipe._free_unused_ccl_buffers(layout, free_others=layout[1] == 4096)
        ccl.live.update(keys)
        ccl.used.update(keys)

    render(small, "small ring")
    render(r0, "vae", "r0 ring")  # the smaller size's pair stays
    assert freed == []
    render(r1, "vae", "r1 ring")  # r1 has used nothing yet: every 4096 pair goes, this once
    render(r0, "vae", "r0 ring")
    render(r1, "vae", "r1 ring")  # from here on only the layout's own pairs churn; the shared pair stays
    assert sorted(freed) == sorted(["vae", "r0 ring", "r1 ring", "r0 ring"])
    assert ccl.live == {"small ring", "vae", "r1 ring"}


def test_a_size_switch_frees_only_pairs_other_sizes_used(monkeypatch) -> None:
    monkeypatch.setattr(ttnn, "synchronize_device", lambda device: None)
    k1, k1t = ("distilled", 1024, 0, 1024), ("distilled", 1024, 0, 2048)
    k2, k4 = ("distilled", 2048, 0, 1024), ("distilled", 4096, 0, 1024)
    ccl, freed = SimpleNamespace(live=set(), used=set()), []

    def take_used():
        used, ccl.used = ccl.used, set()
        return used

    def free(keys):
        freed.extend(keys)
        ccl.live.difference_update(keys)

    ccl.ping_pong_keys = lambda: set(ccl.live)
    ccl.take_used_ping_pong_keys = take_used
    ccl.free_ping_pong_buffers = free
    pipe = Flux3KleinPipeline.__new__(Flux3KleinPipeline)
    pipe._device, pipe._ccl_managers, pipe._ccl_buffer_users, pipe._last_request_shape = None, (ccl,), {}, None

    def render(layout, *keys):
        switched = pipe._last_request_shape is not None and pipe._last_request_shape[1] != layout[1]
        pipe._free_unused_ccl_buffers(layout, free_others=False, free_other_sizes=switched)
        ccl.live.update(keys)
        ccl.used.update(keys)

    render(k1, "shared", "1k ring")
    render(k1t, "shared", "1k text")  # same size: nothing goes
    assert freed == []
    render(k2, "shared", "2k ring")  # every pair only 1024 used goes, re-created if 2048 needs it
    assert sorted(freed) == ["1k ring", "1k text", "shared"]
    render(k4, "4k ring")
    render(k1, "1k ring")
    assert sorted(freed) == sorted(["1k ring", "1k text", "shared", "shared", "2k ring", "4k ring"])
    assert ccl.live == {"1k ring"}


def test_pairs_are_freed_from_4096_on_dp4_and_from_2048_on_dp8() -> None:
    assert _FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE == {(4, 2): max(SIZES), (2, 2): 2048}


@pytest.mark.parametrize(
    ("mesh_shape", "tp_axis", "topology", "fabric", "ring_axes", "requested", "tp_rs"),
    [
        # DP8's (2, 2) group on FABRIC_1D: proj_out's reduce-scatter runs the fused 2-device Ring
        ((2, 2), 1, "Linear", "FABRIC_1D", (), "Linear", "Ring"),
        ((4, 8), 0, "Linear", "FABRIC_1D", (), "Linear", "Linear"),  # a 4-chip TP axis: a Linear request stays Linear
        # DP4's (4, 2) group on FABRIC_1D_RING: the SP axis rings, so the default request reads Ring (what the fused
        # all-gather matmul gate takes) and the pair rule rings the TP pair's reduce-scatter
        ((4, 2), 1, None, "FABRIC_1D_RING", (0,), "Ring", "Ring"),
    ],
    ids=["dp8_pair", "linear_4x8", "dp4_default"],
)
def test_dit_ccl_manager_rings_the_reduce_scatter_on_a_linear_tp_pair(
    monkeypatch, mesh_shape, tp_axis, topology, fabric, ring_axes, requested, tp_rs
):
    """A real CCLManager without a device: no sub-device or semaphores, `fabric` wrapping only `ring_axes`, and 2
    forwarding links per pair."""
    import ttnn

    from ....parallel.manager import CCLManager, CCLOp

    monkeypatch.setattr(CCLManager, "_init_subdevice", lambda self: None)
    monkeypatch.setattr(CCLManager, "_init_semaphores", lambda self: None)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh_device: None)
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device=None: getattr(ttnn.FabricConfig, fabric))
    monkeypatch.setattr(
        ttnn,
        "get_axis_topology",
        lambda mesh_device, fabric, axis: ttnn.Topology.Ring if axis in ring_axes else ttnn.Topology.Linear,
    )
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 2)
    mesh = SimpleNamespace(shape=ttnn.MeshShape(*mesh_shape))
    ccl = dit_ccl_manager(
        mesh, num_links=2, topology=None if topology is None else getattr(ttnn.Topology, topology), tp_axis=tp_axis
    )
    assert ccl.topology == getattr(ttnn.Topology, requested)  # what ColParallelLinear's fused all-gather gate reads
    assert ccl.get_topology(tp_axis, CCLOp.REDUCE_SCATTER) == getattr(ttnn.Topology, tp_rs)
    assert ccl.get_topology(tp_axis) == ttnn.Topology.Linear  # every other op on the TP axis stays a line
    if tp_rs == "Ring":
        assert ccl.get_num_links(tp_axis, CCLOp.REDUCE_SCATTER) == 1  # half the pair's 2 links
