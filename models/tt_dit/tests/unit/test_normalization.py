# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import pytest
import torch
from loguru import logger

import ttnn

from ...layers.normalization import (
    DistributedGroupNorm,
    DistributedLayerNorm,
    DistributedRMSNorm,
    GroupNorm,
    LayerNorm,
    RMSNorm,
    dram_group_norm_core_grid,
)
from ...parallel.manager import CCLManager
from ...utils.check import assert_quality
from ...utils.tensor import bf16_tensor


class TorchRMSNorm(torch.nn.Module):
    def __init__(self, embedding_dim, norm_eps=1e-5, norm_elementwise_affine=True, bias=True):
        super().__init__()
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.use_bias = bias
        if norm_elementwise_affine:
            self.weight = torch.nn.Parameter(torch.randn(embedding_dim))
            if bias:
                self.bias = torch.nn.Parameter(torch.randn(embedding_dim))

    def forward(self, x):
        x = x / torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.norm_eps)
        if self.norm_elementwise_affine:
            x = x * self.weight
            if self.use_bias:
                x = x + self.bias
        return x


class TorchLayerNorm(torch.nn.Module):
    def __init__(self, embedding_dim, norm_eps=1e-5, norm_elementwise_affine=True, bias=True):
        super().__init__()
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.use_bias = bias
        if norm_elementwise_affine:
            self.weight = torch.nn.Parameter(torch.randn(embedding_dim))
            if bias:
                self.bias = torch.nn.Parameter(torch.randn(embedding_dim))

    def forward(self, x):
        mean = torch.mean(x, dim=-1, keepdim=True)
        variance = torch.var(x, dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(variance + self.norm_eps)
        if self.norm_elementwise_affine:
            x = x * self.weight
            if self.use_bias:
                x = x + self.bias
        return x


@pytest.mark.parametrize(
    "mesh_device",
    [(1, 1), (1, 2), (2, 1)],
    indirect=True,
)
@pytest.mark.parametrize(
    ("input_shape"),
    [
        (1, 38, 4096, 64),  # Q, K spatial norm
        (1, 38, 333, 64),  # Q, K prompt norm
    ],
)
@pytest.mark.parametrize(
    ("norm_eltwise_affine, bias"),
    [
        (True, False),
    ],
)
def test_rmsnorm(
    mesh_device: ttnn.MeshDevice,
    input_shape: tuple[int, int, int, int],
    norm_eltwise_affine: bool,
    bias: bool,
) -> None:
    torch_dtype = torch.bfloat16
    torch_model = TorchRMSNorm(
        embedding_dim=input_shape[-1], norm_elementwise_affine=norm_eltwise_affine, bias=bias
    ).to(dtype=torch_dtype)
    torch_model.eval()

    tt_model = RMSNorm(
        embedding_dim=input_shape[-1], norm_elementwise_affine=norm_eltwise_affine, bias=bias, mesh_device=mesh_device
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    torch_input_tensor = torch.randn(input_shape, dtype=torch_dtype) * 2 + 4

    tt_input_tensor = bf16_tensor(torch_input_tensor, device=mesh_device)

    with torch.no_grad():
        torch_output = torch_model(torch_input_tensor)

    tt_output = tt_model(tt_input_tensor)

    for t in ttnn.get_device_tensors(tt_output):
        t = ttnn.to_torch(t)
        assert_quality(torch_output, t, pcc=0.999_500)


@pytest.mark.parametrize(
    "mesh_device",
    [(1, 1), (1, 2), (2, 1)],
    indirect=True,
)
@pytest.mark.parametrize(
    ("input_shape", "use_row_major_workaround"),
    [
        ((1, 1, 4096, 2432), False),  # spatial norm
        ((1, 1, 333, 2432), False),  # prompt norm
        ((1, 1, 22528, 3072), True),  # Mochi large layernorm
    ],
)
@pytest.mark.parametrize(
    ("norm_eltwise_affine, bias"),
    [
        (True, False),
    ],
)
def test_layernorm(
    mesh_device: ttnn.MeshDevice,
    input_shape: tuple[int, int, int, int],
    norm_eltwise_affine: bool,
    bias: bool,
    use_row_major_workaround: bool,
) -> None:
    MIN_PCC = 0.982_000 if input_shape[-2] < 20000 else 0.961_000
    torch_dtype = torch.bfloat16
    torch_model = TorchLayerNorm(
        embedding_dim=input_shape[-1], norm_elementwise_affine=norm_eltwise_affine, bias=bias
    ).to(dtype=torch_dtype)
    torch_model.eval()

    tt_model = LayerNorm(
        embedding_dim=input_shape[-1],
        norm_elementwise_affine=norm_eltwise_affine,
        bias=bias,
        mesh_device=mesh_device,
        use_row_major_workaround=use_row_major_workaround,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    torch_input_tensor = torch.randn(input_shape, dtype=torch_dtype) * 2 + 4

    tt_input_tensor = bf16_tensor(torch_input_tensor, device=mesh_device)

    logger.info(f"Running torch model with input shape {torch_input_tensor.shape}")
    with torch.no_grad():
        torch_output = torch_model(torch_input_tensor)

    logger.info(f"Running TT model with input shape {tt_input_tensor.shape}")
    tt_output = tt_model(tt_input_tensor)

    for t in ttnn.get_device_tensors(tt_output):
        t = ttnn.to_torch(t)
        assert_quality(torch_output, t, pcc=MIN_PCC)


@pytest.mark.parametrize(
    "mesh_device, mesh_axis",
    [
        [(1, 2), 1],
        [(2, 1), 0],
        [(2, 2), 0],
        [(2, 2), 1],
        [(2, 4), 0],
        [(4, 2), 1],
    ],
    ids=[
        "1x2_1",
        "2x1_0",
        "2x2_0",
        "2x2_1",
        "2x4_0",
        "4x2_1",
    ],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    ("input_shape"),
    [
        (1, 1, 4096, 2432),  # spatial norm
        (1, 1, 333, 2432),  # prompt norm
        (1, 1, 32768, 384),
    ],
    ids=["shape1", "shape2", "shape3"],
)
@pytest.mark.parametrize(
    ("norm_eltwise_affine, bias"),
    [
        (True, False),
        (False, False),
    ],
    ids=["yes_eltwise_no_bias", "no_eltwise_no_bias"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["fabric1d"],
    indirect=True,
)
def test_distributed_rms_norm(
    mesh_device: ttnn.MeshDevice,
    mesh_axis: int,
    input_shape: tuple[int, int, int, int],
    norm_eltwise_affine: bool,
    bias: bool,
) -> None:
    torch_dtype = torch.bfloat16
    torch_model = TorchRMSNorm(
        embedding_dim=input_shape[-1], norm_elementwise_affine=norm_eltwise_affine, bias=bias
    ).to(dtype=torch_dtype)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)

    tt_model = DistributedRMSNorm(
        embedding_dim=input_shape[-1],
        norm_elementwise_affine=norm_eltwise_affine,
        bias=bias,
        mesh_device=mesh_device,
        mesh_axis=mesh_axis,
        ccl_manager=ccl_manager,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    torch_input_tensor = torch.randn(input_shape, dtype=torch_dtype) * 2 + 4

    tt_input_tensor = bf16_tensor(torch_input_tensor, device=mesh_device, mesh_axis=mesh_axis, shard_dim=-1)

    with torch.no_grad():
        torch_output = torch_model(torch_input_tensor)

    tt_output = tt_model(tt_input_tensor)

    shard_dims = [None, None]
    shard_dims[mesh_axis] = -1
    shard_dims[1 - mesh_axis] = 0
    tt_output = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=tuple(mesh_device.shape)),
    )
    for i in range(tt_output.shape[0]):
        assert_quality(torch_output.squeeze(), tt_output[i].squeeze(), pcc=0.999_300)


TP_SWEEP = [
    pytest.param((1, 1), 0, {"fabric_config": None, "require_exact_physical_num_devices": False}, id="tp1_axis0"),
    pytest.param(
        (1, 2),
        1,
        {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
        id="tp2_axis1",
    ),
    pytest.param(
        (1, 4),
        1,
        {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
        id="tp4_axis1",
    ),
]


@pytest.mark.parametrize(
    "embedding_dim",
    [1920, 2048, 2432, 3072, 5120],
    ids=["dim_motif", "dim0", "dim1", "dim2", "dim3"],
)
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 512),
        (1, 2048),
        (1, 4096),
        (1, 9472),
        (2, 334),  # Motif prompt
        (2, 4100),  # Motif spatial
    ],
    ids=["b1_len0", "b1_len1", "b1_len2", "b1_len3", "motif_prompt", "motif_spatial"],
)
@pytest.mark.parametrize(
    "affine_parameters, affine_dynamic",
    [
        (False, False),
        (True, False),
        (False, True),
    ],
    ids=["no_affine", "static_affine", "dynamic_affine"],
)
@pytest.mark.parametrize("mesh_device, mesh_axis, device_params", TP_SWEEP, indirect=["mesh_device", "device_params"])
def test_distributed_layernorm(
    mesh_device: ttnn.MeshDevice,
    mesh_axis: int,
    embedding_dim: int,
    batch_size: int,
    seq_len: int,
    affine_parameters: bool,
    affine_dynamic: bool,
) -> None:
    """Covers all DistributedLayerNorm instantiations seen in tt_dit models."""
    torch_dtype = torch.bfloat16

    torch_model = TorchLayerNorm(
        embedding_dim=embedding_dim, norm_elementwise_affine=affine_parameters, bias=affine_parameters
    ).to(dtype=torch_dtype)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)

    tt_model = DistributedLayerNorm(
        embedding_dim=embedding_dim,
        norm_elementwise_affine=affine_parameters,
        bias=affine_parameters,
        mesh_device=mesh_device,
        mesh_axis=mesh_axis,
        ccl_manager=ccl_manager,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    torch_input_tensor = torch.randn((1, batch_size, seq_len, embedding_dim), dtype=torch_dtype) * 2 + 4
    tt_input_tensor = bf16_tensor(torch_input_tensor, device=mesh_device, mesh_axis=mesh_axis, shard_dim=-1)

    if affine_dynamic:
        torch_model.norm_elementwise_affine = True
        torch_model.use_bias = True
        # Note: Use batch_size if using dynamic affine since Motif dynamics include batch dim
        torch_model.weight = torch.nn.Parameter(torch.randn((batch_size, 1, embedding_dim), dtype=torch_dtype))
        torch_model.bias = torch.nn.Parameter(torch.randn((batch_size, 1, embedding_dim), dtype=torch_dtype))
        # Tilized weights and bias for dynamic affine
        tt_dynamic_weight_tensor = bf16_tensor(
            torch_model.weight.data, device=mesh_device, mesh_axis=mesh_axis, shard_dim=-1
        )
        tt_dynamic_bias_tensor = bf16_tensor(
            torch_model.bias.data, device=mesh_device, mesh_axis=mesh_axis, shard_dim=-1
        )
    else:
        tt_dynamic_weight_tensor = None
        tt_dynamic_bias_tensor = None

    with torch.no_grad():
        torch_output = torch_model(torch_input_tensor)

    tt_output = tt_model(tt_input_tensor, dynamic_weight=tt_dynamic_weight_tensor, dynamic_bias=tt_dynamic_bias_tensor)

    shard_dims = [None, None]
    shard_dims[mesh_axis] = -1
    shard_dims[1 - mesh_axis] = 0
    tt_output = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=tuple(mesh_device.shape)),
    )

    for i in range(tt_output.shape[0]):
        assert_quality(torch_output.squeeze(), tt_output[i].squeeze(), pcc=0.999_300)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["fabric1d"],
    indirect=True,
)
@pytest.mark.parametrize(
    "mesh_axis",
    [1, None],
)
@pytest.mark.parametrize(
    ("group_count", "input_shape"),
    [
        (32, (1, 512, 128, 128)),
        (32, (1, 512, 256, 256)),
        (32, (1, 512, 512, 512)),
        (32, (1, 256, 512, 512)),
        (32, (1, 256, 1024, 1024)),
        (8, (1, 64, 1024, 1024)),
        (32, (1, 512, 169, 96)),  # Ht = 507: the 8x8 grid is not valid, a smaller one is picked
        (32, (2, 256, 35, 96)),  # 2 batches, Ht = 210: the virtual rows must split evenly per batch
    ],
)
def test_group_norm(
    *,
    mesh_device: ttnn.MeshDevice,
    input_shape: tuple[int, int, int, int],
    group_count: int,
    mesh_axis: int,
) -> None:
    torch_dtype = torch.bfloat16
    ttnn_dtype = ttnn.bfloat16
    torch.manual_seed(0)

    torch_model = torch.nn.GroupNorm(num_groups=group_count, num_channels=input_shape[1])
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    torch_input_tensor = torch.randn(input_shape, dtype=torch_dtype)

    tt_model = GroupNorm.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        mesh_axis=mesh_axis,
        core_grid=ttnn.CoreGrid(x=8, y=8),
    )

    with torch.no_grad():
        torch_output = torch_model(torch_input_tensor)

    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor.permute(0, 2, 3, 1),
        dtype=ttnn_dtype,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1) if mesh_axis is not None else None,
        layout=ttnn.TILE_LAYOUT,
    )

    tt_output = tt_model(tt_input_tensor)

    tt_torch = ttnn.to_torch(
        tt_output if mesh_axis is not None else ttnn.get_device_tensors(tt_output)[0],
        mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=-1) if mesh_axis is not None else None,
    )

    tt_torch = tt_torch.permute(0, 3, 1, 2)

    assert_quality(torch_output, tt_torch, pcc=0.999_300)


# Ideogram 4 VAE decoder norms at TP4 (8 groups per device): Ht = ceil(H * W / 32) per stage.
@pytest.mark.parametrize(
    ("max_grid", "num_channels", "ht", "expected"),
    [
        ((8, 8), 128, 512, (8, 8)),  # 1024x1024 mid block: 8x8 stays when valid
        ((8, 8), 128, 507, (4, 3)),  # 1248x832 mid block: 8x8 would need 16 | 507
        ((8, 8), 128, 2028, (8, 6)),  # 1248x832 up_blocks[1]
        ((8, 8), 64, 8112, (8, 6)),  # 1248x832 up_blocks[2]
        ((8, 8), 128, 450, (8, 5)),  # 1280x720 mid block
        ((8, 8), 128, 486, (8, 3)),  # 1152x864 mid block
        ((12, 10), 128, 450, (12, 10)),  # 1280x720 mid block on the full Blackhole grid
        ((12, 10), 128, 512, (8, 8)),  # 12 columns give 3 rows per y, which never divides 2^k
    ],
)
def test_dram_group_norm_core_grid(
    max_grid: tuple[int, int], num_channels: int, ht: int, expected: tuple[int, int]
) -> None:
    num_groups = 8
    bound = ttnn.CoreGrid(x=max_grid[0], y=max_grid[1])
    nvc = ttnn.operations.normalization.dram_group_norm_virtual_columns(bound, num_channels, num_groups)

    grid = dram_group_norm_core_grid(
        bound, num_channels=num_channels, num_groups=num_groups, num_virtual_cols=nvc, nhw=ht * ttnn.TILE_SIZE
    )

    assert (grid.x, grid.y) == expected
    assert ttnn.operations.normalization.dram_group_norm_virtual_columns(grid, num_channels, num_groups) == nvc


# 256 channels, 8 groups: 8 virtual columns, so only 8-wide grids and one virtual row per grid row.
@pytest.mark.parametrize(
    ("ht", "num_batches", "expected"),
    [
        (210, 1, (8, 7)),
        (210, 2, (8, 6)),  # 7 virtual rows would split the 2 batches unevenly
        (420, 4, (8, 4)),
        (420, 1, (8, 7)),
    ],
)
def test_dram_group_norm_core_grid_batches(ht: int, num_batches: int, expected: tuple[int, int]) -> None:
    grid = dram_group_norm_core_grid(
        ttnn.CoreGrid(x=8, y=8),
        num_channels=256,
        num_groups=8,
        num_virtual_cols=8,
        nhw=ht * ttnn.TILE_SIZE,
        num_batches=num_batches,
    )

    assert (grid.x, grid.y) == expected


def test_dram_group_norm_core_grid_none() -> None:
    # The weight layout needs 8 virtual columns, but no grid at most 4 wide has them.
    grid = dram_group_norm_core_grid(
        ttnn.CoreGrid(x=4, y=8), num_channels=256, num_groups=8, num_virtual_cols=8, nhw=512 * ttnn.TILE_SIZE
    )

    assert grid is None


@pytest.mark.parametrize(
    "mesh_device, cluster_axis, device_params",
    [
        pytest.param(
            (1, 1),
            1,
            {"fabric_config": None, "require_exact_physical_num_devices": False},
            id="local_1x1",
        ),
        pytest.param(
            (1, 2),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="sp2_axis1",
        ),
        pytest.param(
            (1, 4),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="sp4_axis1",
        ),
        pytest.param(
            (2, 1),
            0,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="sp2_axis0",
        ),
        # 8 devices: the only width that clears require_exact_physical_num_devices on a t3k, so the
        # only config that compiles GN_DISTRIBUTED_AG there.
        pytest.param(
            (1, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="sp8_axis1",
        ),
        pytest.param(
            (4, 8),
            0,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh4x8_axis0",
        ),
        pytest.param(
            (4, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh4x8_axis1",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("group_count", "input_shape", "offset"),
    [
        # NCHW; H must be divisible by cluster width. C % 32 == 0 for fused v1.
        (32, (1, 128, 64, 64), 0.0),
        (32, (1, 256, 128, 128), 0.0),
        (8, (1, 64, 64, 64), 0.0),
        # Each device's H*W is not whole tiles, so the last tile row holds
        # padding rows, 23 of 64 rows on 8 devices (1 x 41), 24 of 352 on one.
        # The offset makes padding counted as data shift the statistics well
        # beyond the bfloat16 error.
        (32, (1, 128, 8, 41), 1.0),
    ],
    ids=["c128_h64", "c256_h128", "c64_g8", "c128_h8w41_padded"],
)
@pytest.mark.parametrize("activation_fn", [None, "silu"], ids=["no_act", "silu"])
def test_distributed_group_norm(
    *,
    mesh_device: ttnn.MeshDevice,
    cluster_axis: int,
    input_shape: tuple[int, int, int, int],
    group_count: int,
    offset: float,
    activation_fn: str | None,
) -> None:
    """Spatially shard H on cluster_axis; match torch GroupNorm on the full tensor."""
    torch_dtype = torch.bfloat16
    torch.manual_seed(0)

    cluster_size = tuple(mesh_device.shape)[cluster_axis]
    n, c, h, w = input_shape
    assert h % cluster_size == 0, f"H={h} must be divisible by cluster_size={cluster_size}"

    torch_model = torch.nn.GroupNorm(num_groups=group_count, num_channels=c)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    torch_input = torch.randn(input_shape, dtype=torch_dtype) + offset
    with torch.no_grad():
        torch_output = torch_model(torch_input)
        if activation_fn == "silu":
            torch_output = torch.nn.functional.silu(torch_output)

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
    tt_model = DistributedGroupNorm.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        cluster_axes=[cluster_axis],
        mesh_axis=None,
        ccl_manager=ccl_manager,
        activation_fn=activation_fn,
    )

    # NHWC, shard height (dim 1) across cluster_axis.
    nhwc = torch_input.permute(0, 2, 3, 1).contiguous()
    tt_input = bf16_tensor(nhwc, device=mesh_device, mesh_axis=cluster_axis, shard_dim=1)

    tt_output = tt_model(tt_input)

    tt_torch = _gather_group_norm_output(tt_output, mesh_device, cluster_axis, torch_output.shape[0])

    assert_quality(torch_output, tt_torch, pcc=0.999_300)


@pytest.mark.parametrize(
    "mesh_device, h_axis, device_params",
    [
        pytest.param(
            (2, 4),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh2x4_h1w0",
        ),
        pytest.param(
            (2, 4),
            0,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh2x4_h0w1",
        ),
        pytest.param(
            (4, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh4x8_h1w0",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("group_count", "input_shape", "offset"),
    [
        (32, (1, 128, 64, 64), 0.0),
        (32, (1, 512, 128, 96), 0.0),
        # Each device's H*W is not whole tiles, 2 x 42 or 4 x 21 (12 of 96 rows
        # padding) on 2x4, 1 x 21 (11 of 32) on 4x8.
        (32, (1, 128, 8, 84), 1.0),
    ],
    ids=["c128_h64w64", "c512_h128w96", "c128_h8w84_padded"],
)
@pytest.mark.parametrize("activation_fn", [None, "silu"], ids=["no_act", "silu"])
def test_distributed_group_norm_2d(
    *,
    mesh_device: ttnn.MeshDevice,
    h_axis: int,
    input_shape: tuple[int, int, int, int],
    group_count: int,
    offset: float,
    activation_fn: str | None,
) -> None:
    """Shard H on h_axis and W on the other mesh axis; match torch GroupNorm on
    the full tensor."""
    torch.manual_seed(0)
    w_axis = 1 - h_axis

    torch_model = torch.nn.GroupNorm(num_groups=group_count, num_channels=input_shape[1])
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    torch_input = torch.randn(input_shape, dtype=torch.bfloat16) + offset
    with torch.no_grad():
        torch_output = torch_model(torch_input)
        if activation_fn == "silu":
            torch_output = torch.nn.functional.silu(torch_output)

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
    tt_model = DistributedGroupNorm.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        cluster_axes=[h_axis, w_axis],
        mesh_axis=None,
        ccl_manager=ccl_manager,
        activation_fn=activation_fn,
    )

    # The tensor is NHWC. Mesh axis h_axis shards H (dim 1), and w_axis shards W
    # (dim 2).
    dims = [None, None]
    dims[h_axis] = 1
    dims[w_axis] = 2
    nhwc = torch_input.permute(0, 2, 3, 1).contiguous()
    tt_input = ttnn.from_torch(
        nhwc,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )

    tt_output = tt_model(tt_input)
    tt_torch = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape)),
    ).permute(0, 3, 1, 2)

    assert_quality(torch_output, tt_torch, pcc=0.999_300)


def _gather_group_norm_output(
    tt_output: ttnn.Tensor,
    mesh_device: ttnn.MeshDevice,
    cluster_axis: int,
    batch: int,
) -> torch.Tensor:
    """Gather the H-sharded NHWC output back to a torch NCHW tensor."""
    shard_dims = [None, None]
    shard_dims[cluster_axis] = 1  # gather H
    shard_dims[1 - cluster_axis] = 0
    tt_torch = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=tuple(mesh_device.shape)),
    )
    # ConcatMesh2dToTensor may introduce a leading mesh-replica dim when the other axis is used as batch.
    if tt_torch.ndim == 5:
        tt_torch = tt_torch[0]
    # The non-cluster mesh axis holds identical replicas of the (replicated) input; keep one so the
    # batch matches torch's. The meaningful distributed comparison (H gathered over cluster_axis)
    # is preserved by the retained replica.
    if tt_torch.shape[0] != batch:
        tt_torch = tt_torch[:batch]
    return tt_torch.permute(0, 3, 1, 2)


@pytest.mark.parametrize(
    "mesh_device, cluster_axis, device_params",
    [
        pytest.param(
            (4, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh4x8_axis1",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_distributed_group_norm_fused_vs_unfused_silu(
    *,
    mesh_device: ttnn.MeshDevice,
    cluster_axis: int,
) -> None:
    """Fused SiLU vs unfused GroupNorm + ``ttnn.silu``, both in one session.

    Two things under test:
      1. Both paths match the torch golden. The fused path applies SiLU to the fp32 DEST value
         while the unfused path applies it to the bf16-rounded GroupNorm output, so the two are
         NOT bit-exact — fused is expected to score equal or better against torch. Only a PCC
         bound is asserted between them.
      2. The program cache distinguishes them: identical shapes/tensors with the activation as
         the only differing attribute, launched in the same session. If ``activation_fn``
         were missing from ``compute_program_hash``, the second launch would reuse the first
         one's compiled program and one of the golden checks would fail.
    """
    torch_dtype = torch.bfloat16
    torch.manual_seed(0)

    input_shape = (1, 128, 64, 64)
    group_count = 32
    n, c = input_shape[0], input_shape[1]

    torch_model = torch.nn.GroupNorm(num_groups=group_count, num_channels=c)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    torch_input = torch.randn(input_shape, dtype=torch_dtype)
    with torch.no_grad():
        torch_gn = torch_model(torch_input)
        torch_silu = torch.nn.functional.silu(torch_gn)

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
    nhwc = torch_input.permute(0, 2, 3, 1).contiguous()

    def build(activation_fn: str | None) -> DistributedGroupNorm:
        return DistributedGroupNorm.from_torch(
            torch_ref=torch_model,
            mesh_device=mesh_device,
            cluster_axes=[cluster_axis],
            mesh_axis=None,
            ccl_manager=ccl_manager,
            activation_fn=activation_fn,
        )

    # Unfused: GroupNorm, then a separate ttnn.silu (what the model did before fusion).
    tt_input = bf16_tensor(nhwc, device=mesh_device, mesh_axis=cluster_axis, shard_dim=1)
    unfused_out = build(None)(tt_input)
    unfused_out = ttnn.silu(unfused_out, output_tensor=unfused_out)
    unfused = _gather_group_norm_output(unfused_out, mesh_device, cluster_axis, n)

    # Fused: same shapes, activation is the only differing op attribute.
    tt_input = bf16_tensor(nhwc, device=mesh_device, mesh_axis=cluster_axis, shard_dim=1)
    fused = _gather_group_norm_output(build("silu")(tt_input), mesh_device, cluster_axis, n)

    logger.info("unfused vs torch:")
    assert_quality(torch_silu, unfused, pcc=0.999_300)
    logger.info("fused vs torch:")
    assert_quality(torch_silu, fused, pcc=0.999_300)
    logger.info("fused vs unfused:")
    assert_quality(unfused, fused, pcc=0.999_500)


@pytest.mark.parametrize(
    "mesh_device, cluster_axis, device_params",
    [
        pytest.param(
            (1, 4),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="sp4_axis1",
        ),
        pytest.param(
            (1, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="sp8_axis1",
        ),
        pytest.param(
            (4, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh4x8_axis1",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_distributed_group_norm_program_cache_hit(
    *,
    mesh_device: ttnn.MeshDevice,
    cluster_axis: int,
) -> None:
    """Two launches with identical attributes but different buffers must both be correct.

    The second launch hits the program cache, so it runs ``override_runtime_arguments`` instead of
    rebuilding the program. That override patches the input/output/gamma/beta/mask/stats addresses
    and, on the master readers, the per-core stats-DRAM arg index. Nothing else in this file
    exercises it: ``test_distributed_group_norm`` gets a fresh device per parametrization, and the
    fused-vs-unfused test deliberately varies the activation to force a cache miss.
    """
    torch_dtype = torch.bfloat16
    torch.manual_seed(0)

    input_shape = (1, 128, 64, 64)
    group_count = 32
    n, c = input_shape[0], input_shape[1]

    torch_model = torch.nn.GroupNorm(num_groups=group_count, num_channels=c)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
    tt_model = DistributedGroupNorm.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        cluster_axes=[cluster_axis],
        mesh_axis=None,
        ccl_manager=ccl_manager,
    )

    # Distinct data per launch, and the first input stays alive so the second lands at a
    # different address -- otherwise the override could be a no-op and still look correct.
    torch_inputs = [torch.randn(input_shape, dtype=torch_dtype) for _ in range(2)]
    tt_inputs = [
        bf16_tensor(t.permute(0, 2, 3, 1).contiguous(), device=mesh_device, mesh_axis=cluster_axis, shard_dim=1)
        for t in torch_inputs
    ]

    outputs = []
    outputs.append(_gather_group_norm_output(tt_model(tt_inputs[0]), mesh_device, cluster_axis, n))
    entries_after_first = mesh_device.num_program_cache_entries()
    outputs.append(_gather_group_norm_output(tt_model(tt_inputs[1]), mesh_device, cluster_axis, n))
    entries_after_second = mesh_device.num_program_cache_entries()

    logger.info(f"program cache entries: {entries_after_first} after first launch, {entries_after_second} after second")
    assert entries_after_second == entries_after_first, (
        f"second launch added {entries_after_second - entries_after_first} program cache entries; it must reuse "
        "the cached program so that override_runtime_arguments is what patches the buffer addresses"
    )

    with torch.no_grad():
        for i, (torch_input, tt_out) in enumerate(zip(torch_inputs, outputs)):
            logger.info(f"launch {i} vs torch:")
            assert_quality(torch_model(torch_input), tt_out, pcc=0.999_300)


def _full_grid_semaphores(device):
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return [ttnn.create_global_semaphore(device, cores, 0)]


def _tile(device, shape):
    return ttnn.from_torch(torch.randn(shape).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.parametrize(
    "channels, num_groups, message",
    [(64, 0, "num_groups must be >= 1"), (16, 1, r"C \(16\) must be divisible by TILE_WIDTH")],
    ids=["zero_groups", "channels_not_tile_aligned"],
)
def test_dit_fused_distributed_groupnorm_rejects_zero_virtual_cols(device, expect_error, channels, num_groups, message):
    x = _tile(device, (1, 1, 32, channels))
    with expect_error(RuntimeError, message):
        ttnn.experimental.dit_fused_distributed_groupnorm(
            x,
            num_groups=num_groups,
            cluster_axes=[1],
            mesh_device=device,
            multi_device_global_semaphore=_full_grid_semaphores(device),
            topology=ttnn.Topology.Linear,
        )


# With more than one virtual column the factory wraps the gamma/beta and mask tile offsets modulo their tile counts.
@pytest.mark.parametrize(
    "mask_shape, weight_shape, message",
    [
        ((0, 2, 32, 32), None, "input_mask must be non-empty"),
        ((1, 2, 32, 32), (1, 1, 0, 32), "Weight must be non-empty"),
    ],
    ids=["empty_mask", "empty_weight"],
)
def test_dit_fused_distributed_groupnorm_rejects_empty_mask_and_affine(
    device, expect_error, mask_shape, weight_shape, message
):
    x = _tile(device, (1, 1, 32, 64))
    mask = _tile(device, mask_shape)
    weight = None
    if weight_shape is not None:
        weight = ttnn.from_torch(torch.ones(weight_shape).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.experimental.dit_fused_distributed_groupnorm(
            x,
            num_groups=2,
            cluster_axes=[1],
            mesh_device=device,
            multi_device_global_semaphore=_full_grid_semaphores(device),
            topology=ttnn.Topology.Linear,
            input_mask=mask,
            weight=weight,
        )


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    ("leading", "embedding_dim"),
    [((1,), 5120), ((1, 16), 128), ((1, 2), 128), ((2, 16), 128)],
    ids=["hidden", "q_heads", "k_heads", "batched"],
)
def test_rmsnorm_row_capacity(
    mesh_device: ttnn.MeshDevice, leading: tuple[int, ...], embedding_dim: int, expect_error
) -> None:
    """`row_capacity` runs one program for every row count up to it and tracks the default program's result."""
    torch.manual_seed(0)
    row_capacity = 640
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )

    torch_model = TorchRMSNorm(embedding_dim, norm_eps=1e-6, bias=False).to(dtype=torch.bfloat16)
    tt_model = RMSNorm(embedding_dim, norm_eps=1e-6, bias=False, mesh_device=mesh_device)
    tt_model.load_torch_state_dict(torch_model.state_dict())

    added = 0
    for rows in (320, 32, row_capacity):
        x = torch.randn(*leading, rows, embedding_dim, dtype=torch.bfloat16) * 2 + 4
        tt_x = bf16_tensor(x, device=mesh_device)
        default = ttnn.to_torch(tt_model(tt_x, compute_kernel_config=compute_kernel_config))
        entries = mesh_device.num_program_cache_entries()
        actual = ttnn.to_torch(tt_model(tt_x, compute_kernel_config=compute_kernel_config, row_capacity=row_capacity))
        added += mesh_device.num_program_cache_entries() - entries
        assert actual.shape == default.shape
        assert_quality(default, actual, pcc=0.99999)
        with torch.no_grad():
            assert_quality(torch_model(x), actual, pcc=0.9995)
    assert added == 1, f"{added} row-capacity norm programs"
    with expect_error(ValueError, "program_config"):
        tt_model(tt_x, program_config=ttnn.LayerNormDefaultProgramConfig(), row_capacity=row_capacity)


def _spatial_chunks_to_mesh(x: torch.Tensor, mesh_device: ttnn.MeshDevice, h_axis: int) -> ttnn.Tensor:
    """Split an NCHW tensor into one flattened [1, 1, h*w, C] chunk per device,
    with H split over h_axis and W over the other mesh axis."""
    mesh_shape = tuple(mesh_device.shape)
    h_parts, w_parts = mesh_shape[h_axis], mesh_shape[1 - h_axis]
    nhwc = x.permute(0, 2, 3, 1)[0]
    rows = []
    for r in range(mesh_shape[0]):
        cols = []
        for c in range(mesh_shape[1]):
            hi, wi = (c, r) if h_axis == 1 else (r, c)
            chunk = nhwc.tensor_split(h_parts, dim=0)[hi].tensor_split(w_parts, dim=1)[wi]
            cols.append(chunk.reshape(-1, chunk.shape[-1]))
        rows.append(torch.stack(cols))
    return ttnn.from_torch(
        torch.stack(rows),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(0, 1)),
    )


def _mesh_to_spatial(t: ttnn.Tensor, mesh_device: ttnn.MeshDevice, h_axis: int, h: int, w: int) -> torch.Tensor:
    """Invert _spatial_chunks_to_mesh and return an NCHW tensor."""
    mesh_shape = tuple(mesh_device.shape)
    h_parts, w_parts = mesh_shape[h_axis], mesh_shape[1 - h_axis]
    stacked = ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=mesh_shape)
    ).float()
    hc, wc = h // h_parts, w // w_parts
    out = torch.empty(h, w, stacked.shape[-1])
    for r in range(mesh_shape[0]):
        for c in range(mesh_shape[1]):
            hi, wi = (c, r) if h_axis == 1 else (r, c)
            out[hi * hc : (hi + 1) * hc, wi * wc : (wi + 1) * wc] = stacked[r, c, : hc * wc].reshape(hc, wc, -1)
    return out.permute(2, 0, 1).unsqueeze(0)


@pytest.mark.parametrize(
    "mesh_device, h_axis, device_params",
    [
        pytest.param(
            (1, 1),
            1,
            {"fabric_config": None, "require_exact_physical_num_devices": False},
            id="local_1x1",
        ),
        pytest.param(
            (2, 4),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh2x4_h1w0",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("channels", "sizes", "small_sizes"),
    [
        # On a Wormhole grid with two forwarders, 128 channels take 14 cores per
        # group column and 512 channels 7. The sizes give tile rows per device
        # that the column does not divide evenly, including ones that are not
        # whole tiles (28 of 448 rows padding at 40x84, 28 of 928 at 72x100 on
        # 2x4). small_sizes have fewer tile rows per device than a column has
        # cores.
        (128, [(64, 64), (96, 80), (40, 84), (128, 128), (72, 100), (64, 64)], [(16, 64), (8, 84)]),
        (512, [(64, 64), (56, 60), (96, 80)], [(32, 48)]),
    ],
    ids=["c128", "c512"],
)
def test_distributed_group_norm_sizes_one_program(
    *,
    mesh_device: ttnn.MeshDevice,
    h_axis: int,
    channels: int,
    sizes: list[tuple[int, int]],
    small_sizes: list[tuple[int, int]],
) -> None:
    """One program serves every spatial size. After the first size no program
    cache entry is added.

    Each device gets its spatial chunk already flattened to [1, 1, h*w, C], so
    the layer's reshape is a view and the group norm is the only op that could
    add entries.
    """
    torch.manual_seed(0)
    w_axis = 1 - h_axis
    two_axes = tuple(mesh_device.shape)[w_axis] > 1

    torch_model = torch.nn.GroupNorm(num_groups=32, num_channels=channels)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
    tt_model = DistributedGroupNorm.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        cluster_axes=[h_axis, w_axis] if two_axes else [h_axis],
        mesh_axis=None,
        ccl_manager=ccl_manager,
        activation_fn="silu",
    )

    def run(h: int, w: int) -> int:
        """Check the output against torch and return the program cache entries
        the group norm added."""
        # The offset makes padding rows counted as data shift the statistics
        # well beyond the bfloat16 error.
        torch_input = torch.randn((1, channels, h, w), dtype=torch.bfloat16) + 1.0
        with torch.no_grad():
            torch_output = torch.nn.functional.silu(torch_model(torch_input.float()))
        tt_input = _spatial_chunks_to_mesh(torch_input, mesh_device, h_axis)
        entries_before = mesh_device.num_program_cache_entries()
        tt_output = tt_model(tt_input)
        added = mesh_device.num_program_cache_entries() - entries_before
        logger.info(f"{h}x{w}, {tt_input.shape[2]} rows per device, {added} program cache entries added:")
        assert_quality(torch_output, _mesh_to_spatial(tt_output, mesh_device, h_axis, h, w), pcc=0.999_300)
        return added

    added = [run(h, w) for h, w in sizes]
    assert added[0] >= 1 and all(a == 0 for a in added[1:]), f"program cache entries added per size: {added}"

    for h, w in small_sizes:
        run(h, w)


@pytest.mark.parametrize(
    "mesh_device, h_axis, device_params",
    [
        pytest.param(
            (1, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh1x8_h1",
        ),
        pytest.param(
            (2, 2),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh2x2_h1w0",
        ),
        pytest.param(
            (2, 4),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh2x4_h1w0",
        ),
        pytest.param(
            (4, 8),
            1,
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True},
            id="mesh4x8_h1w0",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_distributed_group_norm_image_padding(*, mesh_device: ttnn.MeshDevice, h_axis: int) -> None:
    """An image extended with zeros to split over the devices gives the
    statistics of the real image with `padded_to_real_ratio`. On 1x8 only the
    rows pad, and one merge covers them. On 2x4 and 4x8 (a Galaxy, as FLUX.2
    maps it) the sizes pad the rows, the columns or both, and the correction
    follows the second merge."""
    torch.manual_seed(0)
    channels = 128
    w_axis = 1 - h_axis
    mesh_shape = tuple(mesh_device.shape)
    h_parts, w_parts = mesh_shape[h_axis], mesh_shape[w_axis]
    two_axes = w_parts > 1

    torch_model = torch.nn.GroupNorm(num_groups=32, num_channels=channels)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
    tt_model = DistributedGroupNorm.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        cluster_axes=[h_axis, w_axis] if two_axes else [h_axis],
        mesh_axis=None,
        ccl_manager=ccl_manager,
        activation_fn="silu",
    )

    # (real H, real W). On 1x8, 15% and 6% of the rows are padding. On 2x4 the
    # sizes pad 6% of the rows, 6% of the columns, and both; on 4x8, 15% of the
    # rows, 6% of the columns, and both. A column of padding is a share well
    # above the bfloat16 error only in a narrow image.
    if not two_axes:
        sizes = [(34, 64), (60, 48)]
    elif h_parts == 2:
        # On 2x2 each axis pads at most one row or column, so the sizes are
        # small enough for it to be 7%.
        sizes = [(15, 64), (64, 15), (15, 15)]
    else:
        sizes = [(34, 64), (64, 15), (62, 15)]
    for h, w in sizes:
        padded_h, padded_w = -(-h // h_parts) * h_parts, -(-w // w_parts) * w_parts
        ratio = (padded_h * padded_w) / (h * w)
        # The offset makes padding counted as data shift the statistics well
        # beyond the bfloat16 error.
        torch_input = torch.randn((1, channels, h, w), dtype=torch.bfloat16) + 1.0
        with torch.no_grad():
            torch_output = torch.nn.functional.silu(torch_model(torch_input.float()))
        padded = torch.nn.functional.pad(torch_input, (0, padded_w - w, 0, padded_h - h))
        tt_input = _spatial_chunks_to_mesh(padded, mesh_device, h_axis)

        def real(tt_output: ttnn.Tensor) -> torch.Tensor:
            return _mesh_to_spatial(tt_output, mesh_device, h_axis, padded_h, padded_w)[:, :, :h, :w]

        uncorrected = real(tt_model(tt_input))
        corrected = real(tt_model(tt_input, padded_to_real_ratio=ratio))
        error = (corrected - torch_output).abs().mean().item()
        uncorrected_error = (uncorrected - torch_output).abs().mean().item()
        logger.info(
            f"{h}x{w} padded to {padded_h}x{padded_w} (ratio {ratio:.3f}): mean error {error:.4f}, "
            f"{uncorrected_error:.4f} without the ratio"
        )
        assert_quality(torch_output, corrected, pcc=0.999_300)
        assert error < uncorrected_error / 4, "the padding still shifts the statistics"

    # Padded sizes with more tile rows per device than a group column has cores
    # share one program; the ratio is a runtime arg. Smaller sizes, as above,
    # get a program each, as test_distributed_group_norm_sizes_one_program
    # shows. The caller may pad past what the split needs, so the two sizes
    # here carry ratios far apart, and the hit's output shows whether it took
    # its own ratio.
    added = []
    # (real H, real W, padded H, padded W), the padded sizes rounded up to the split.
    # On 4x8 the H split is 8 ways, so the 2x4 sizes leave 17 and 19 tile rows per
    # device. A group column on a Blackhole Galaxy can have more cores than that
    # (gn_choose_grid), so each size would pick its own grid; there the sizes are
    # taller, 34 and 38 tile rows per device.
    if not two_axes:
        big_sizes = [(100, 64, 136, 64), (150, 64, 152, 64)]
    elif h_parts < 8:
        big_sizes = [(100, 96, 136, 128), (150, 126, 152, 126)]
    else:
        big_sizes = [(180, 96, 272, 128), (300, 126, 304, 126)]
    for h, w, padded_h, padded_w in big_sizes:
        padded_h, padded_w = -(-padded_h // h_parts) * h_parts, -(-padded_w // w_parts) * w_parts
        ratio = (padded_h * padded_w) / (h * w)
        torch_input = torch.randn((1, channels, h, w), dtype=torch.bfloat16) + 1.0
        with torch.no_grad():
            torch_output = torch.nn.functional.silu(torch_model(torch_input.float()))
        padded = torch.nn.functional.pad(torch_input, (0, padded_w - w, 0, padded_h - h))
        tt_input = _spatial_chunks_to_mesh(padded, mesh_device, h_axis)
        entries_before = mesh_device.num_program_cache_entries()
        tt_output = tt_model(tt_input, padded_to_real_ratio=ratio)
        added.append(mesh_device.num_program_cache_entries() - entries_before)
        corrected = _mesh_to_spatial(tt_output, mesh_device, h_axis, padded_h, padded_w)[:, :, :h, :w]
        error = (corrected - torch_output).abs().mean().item()
        logger.info(f"{h}x{w} padded to {padded_h}x{padded_w} (ratio {ratio:.3f}): mean error {error:.4f}")
        assert_quality(torch_output, corrected, pcc=0.999_300)
        # The other size's ratio would shift the statistics by a third.
        assert error < 0.015, "the statistics don't follow this call's ratio"
    assert added[1] == 0, f"program cache entries added per size: {added}"
