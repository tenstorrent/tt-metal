# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""What the all_gather_minimal_matmul_async call sites hand the op, with the op mocked: the minimal_matmul exact-shape
rows never reach it, and an all-gather-matmul row's buffer count does."""

from types import SimpleNamespace

import pytest

import ttnn

from ...blocks.attention_opt import Attention
from ...layers.linear import ColParallelLinear
from ...models.transformers.ltx.attention_ltx import LTXAttention
from ...models.transformers.wan2_2.attention_wan import WanAttention
from ...utils import device_constants, matmul

# Off every table (and every fabric-bound strided entry), so only the exact rows registered here can match.
M, K, N, TP = 32 * 1005, 32 * 13, 32 * 17, 4
FULL_GRID = ttnn.CoreCoord(12, 10)
PARALLEL = SimpleNamespace(tensor_parallel=SimpleNamespace(factor=TP, mesh_axis=0))


@pytest.fixture
def exact_rows():
    yield
    for table in (matmul.matmul_shape_configs, matmul.agmm_shape_configs):
        for key in [key for key in table if key[:3] == (M, K, N)]:
            del table[key]
    matmul._clear_config_caches()


def _blocks(config):
    return config.M_block_size, config.K_block_size, config.N_block_size, config.subblock_h, config.subblock_w


def _ccl_manager():
    return SimpleNamespace(
        num_links=1,
        topology=ttnn.Topology.Ring,
        get_topology=lambda mesh_axis, op=None: ttnn.Topology.Ring,
        get_ag_ping_pong_buffer=lambda *args, **kwargs: None,
        get_ag_ping_pong_semaphore=lambda mesh_axis: None,
        get_barrier_semaphore=lambda mesh_axis: None,
    )


def _weight():
    return SimpleNamespace(data=SimpleNamespace(padded_shape=[K, N]))


def _input(k: int):
    return SimpleNamespace(shape=[1, 1, M, k], padded_shape=[1, 1, M, k], get_dtype=lambda: ttnn.bfloat16)


def _to_out_site(cls):
    """`cls` with the attributes its `_to_out_fused_addcmul` reads, and a call into it."""
    site = cls.__new__(cls)  # no device: the op is mocked
    site.mesh_device = SimpleNamespace(compute_with_storage_grid_size=lambda: FULL_GRID)
    site.ccl_manager = _ccl_manager()
    site.parallel_config = PARALLEL
    site.mm_compute_kernel_config = None
    site.to_out = SimpleNamespace(
        fsdp_mesh_axis=None,
        weight=_weight(),
        bias=None,
        compute_config=None,
        activation_dtype=None,
        pin_output_bf16=False,
    )
    if cls is Attention:
        return lambda: site._to_out_fused_addcmul(_input(K), "residual", "gate", site.to_out, parallel_config=PARALLEL)
    return lambda: site._to_out_fused_addcmul(_input(K), "residual", "gate", parallel_config=PARALLEL)


def _record(monkeypatch, fabric=ttnn.FabricConfig.FABRIC_1D_RING) -> list[dict]:
    calls = []
    monkeypatch.setattr(
        ttnn.experimental, "all_gather_minimal_matmul_async", lambda **kwargs: calls.append(kwargs) or ["out"]
    )
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device: fabric)
    return calls


@pytest.mark.parametrize("cls", [Attention, WanAttention, LTXAttention])
def test_to_out_fused_addcmul_skips_the_matmul_rows(monkeypatch, exact_rows, cls) -> None:
    calls = _record(monkeypatch)
    call = _to_out_site(cls)
    call()
    grid = calls[0]["config"].compute_with_storage_grid_size

    matmul.register_shape_configs(matmul={(M, K, N, grid.x, grid.y): (1, 1, 1, (1, 1))})
    call()

    assert _blocks(calls[0]["config"]) != (1, 1, 1, 1, 1)
    assert _blocks(calls[1]["config"]) == _blocks(calls[0]["config"])


def _col_parallel_linear():
    """A ColParallelLinear with the attributes its forward reads."""
    linear = ColParallelLinear.__new__(ColParallelLinear)  # no device: the op is mocked
    linear.activation_dtype, linear.pin_output_bf16, linear.fsdp_mesh_axis = None, False, None
    linear.weight, linear.bias = _weight(), None
    linear.mesh_device = SimpleNamespace(compute_with_storage_grid_size=lambda: FULL_GRID)
    linear.ccl_manager = _ccl_manager()
    linear.chunks = linear.chunk_sizes = linear.fused_activation_fn = linear.activation_fn = None
    linear.compute_config, linear.fuse_swiglu = None, False
    return linear


def _linear_site():
    linear = _col_parallel_linear()
    return lambda: linear.forward(_input(K // TP), parallel_config=PARALLEL)


def test_col_parallel_linear_takes_the_rows_buffer_count(monkeypatch, exact_rows) -> None:
    call = _linear_site()
    calls = _record(monkeypatch)
    matmul.register_shape_configs(agmm={(M, K, N, TP): ((12, 9), (2, 1, 1, (1, 1)), 7)})

    assert call() == "out"

    assert calls[0]["num_buffers_per_channel"] == 7
    assert _blocks(calls[0]["config"]) == (2, 1, 1, 1, 1)


@pytest.mark.parametrize(("blackhole", "buffers"), [(True, 24), (False, 48)], ids=["blackhole", "wormhole"])
@pytest.mark.parametrize("cls", [ColParallelLinear, Attention, WanAttention, LTXAttention])
def test_call_sites_take_the_chips_default_buffer_count(monkeypatch, cls, blackhole: bool, buffers: int) -> None:
    monkeypatch.setattr(device_constants, "is_blackhole", lambda: blackhole)
    call = _linear_site() if cls is ColParallelLinear else _to_out_site(cls)
    calls = _record(monkeypatch)

    call()

    assert calls[0]["num_buffers_per_channel"] == buffers


@pytest.mark.parametrize(("config_grid", "buffers"), [((12, 9), 7), ((11, 9), None)], ids=["rows_grid", "other_grid"])
def test_col_parallel_linear_with_its_own_config_takes_the_rows_buffers_on_its_grid(
    monkeypatch, exact_rows, config_grid, buffers
) -> None:
    linear = _col_parallel_linear()
    calls = _record(monkeypatch)
    matmul.register_shape_configs(agmm={(M, K, N, TP): ((12, 9), (2, 1, 1, (1, 1)), 7)})
    config = ttnn.MinimalMatmulConfig(
        M_block_size=2,
        K_block_size=1,
        N_block_size=1,
        subblock_h=1,
        subblock_w=1,
        compute_with_storage_grid_size=ttnn.CoreCoord(*config_grid),
    )

    linear.forward(_input(K // TP), parallel_config=PARALLEL, matmul_config=config, num_workers_per_link=9)

    assert calls[0]["num_buffers_per_channel"] == (buffers or device_constants.agmm_num_buffers_per_channel())


@pytest.mark.parametrize(
    ("fabric", "transpose_core_grid"),
    [(ttnn.FabricConfig.FABRIC_2D, None), (ttnn.FabricConfig.FABRIC_1D_RING, True)],
    ids=["fabric_2d", "pinned_orientation"],
)
def test_col_parallel_linear_skips_the_row_when_the_op_may_orient_the_grid_otherwise(
    monkeypatch, exact_rows, fabric, transpose_core_grid
) -> None:
    # A row has no orientation; on a 2-D fabric or with a pinned transpose_core_grid the op may not orient the grid as
    # force_transpose or M > N, so neither the row's grid nor its buffer count may reach the op.
    linear = _col_parallel_linear()
    calls = _record(monkeypatch, fabric)
    matmul.register_shape_configs(agmm={(M, K, N, TP): ((12, 9), (2, 1, 1, (1, 1)), 7)})

    linear.forward(_input(K // TP), parallel_config=PARALLEL, transpose_core_grid=transpose_core_grid)

    assert _blocks(calls[0]["config"]) != (2, 1, 1, 1, 1)
    assert calls[0]["num_buffers_per_channel"] == device_constants.agmm_num_buffers_per_channel()
