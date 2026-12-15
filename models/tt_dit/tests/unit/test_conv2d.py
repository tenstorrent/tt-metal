# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

from ...layers.conv2d import Conv2d, configure_conv2d
from ...parallel.config import vae_all_gather
from ...parallel.manager import CCLManager
from ...utils.check import assert_quality


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768, "trace_region_size": 20000000}],
    indirect=True,
)
@pytest.mark.parametrize(
    (
        "batch",
        "height",
        "width",
        "in_channels",
        "out_channels",
        "kernel",
        "padding",
        "stride",
        "shard_input",
        "mesh_axis",
    ),
    [
        (1, 128, 128, 16, 512, 3, 1, 1, False, 1),
        (1, 128, 128, 512, 512, 3, 1, 1, True, 1),
        (1, 256, 256, 512, 512, 3, 1, 1, True, 1),
        (1, 512, 512, 512, 512, 3, 1, 1, True, 1),
        (1, 512, 512, 512, 256, 3, 1, 1, True, 1),
        (1, 512, 512, 256, 256, 3, 1, 1, True, 1),
        (1, 1024, 1024, 256, 256, 3, 1, 1, True, 1),
        (1, 1024, 1024, 256, 128, 3, 1, 1, True, 1),
        (1, 1024, 1024, 128, 128, 3, 1, 1, True, 1),
        (1, 1024, 1024, 128, 3, 3, 1, 1, False, None),
    ],
)
def test_conv2d(
    *,
    mesh_device: ttnn.Device,
    batch: int,
    height: int,
    width: int,
    in_channels: int,
    out_channels: int,
    kernel: int,
    padding: int,
    stride: int,
    shard_input: bool,
    mesh_axis: int,
) -> None:
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)

    # models
    torch_model = torch.nn.Conv2d(
        in_channels=in_channels, out_channels=out_channels, kernel_size=kernel, padding=padding, stride=stride
    )
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    tt_model = Conv2d.from_torch(
        torch_ref=torch_model, mesh_device=mesh_device, out_mesh_axis=mesh_axis, ccl_manager=ccl_manager
    )

    torch_input = torch.randn(batch, in_channels, height, width)

    tt_input_tensor = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1),
        dtype=ttnn.bfloat16,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1) if shard_input else None,
        layout=ttnn.TILE_LAYOUT,
    )

    with torch.no_grad():
        torch_output = torch_model(torch_input)

    tt_out = tt_model(tt_input_tensor)

    if mesh_axis is not None:
        tt_out = vae_all_gather(ccl_manager, tt_out)

    tt_final_out_torch = ttnn.to_torch(ttnn.get_device_tensors(tt_out)[0]).permute(0, 3, 1, 2)
    assert_quality(torch_output, tt_final_out_torch, pcc=0.999_500)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768, "trace_region_size": 20000000}],
    indirect=True,
)
@pytest.mark.parametrize(
    (
        "batch",
        "height",
        "width",
        "in_channels",
        "out_channels",
        "kernel",
        "padding",
        "stride",
        "mesh_axis",
    ),
    [
        (1, 128, 128, 16, 512, 3, 1, 1, 1),
        (1, 128, 128, 512, 512, 3, 1, 1, 1),
        (1, 256, 256, 512, 512, 3, 1, 1, 1),
        (1, 512, 512, 512, 512, 3, 1, 1, 1),
        (1, 512, 512, 512, 256, 3, 1, 1, 1),
        (1, 512, 512, 256, 256, 3, 1, 1, 1),
        (1, 1024, 1024, 256, 256, 3, 1, 1, 1),
        (1, 1024, 1024, 256, 128, 3, 1, 1, 1),
        (1, 1024, 1024, 128, 128, 3, 1, 1, 1),
    ],
)
def test_conv2d_input_parallel(
    *,
    mesh_device: ttnn.Device,
    batch: int,
    height: int,
    width: int,
    in_channels: int,
    out_channels: int,
    kernel: int,
    padding: int,
    stride: int,
    mesh_axis: int,
) -> None:
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)

    # models
    torch_model = torch.nn.Conv2d(
        in_channels=in_channels, out_channels=out_channels, kernel_size=kernel, padding=padding, stride=stride
    )
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    tt_model = Conv2d.from_torch(
        torch_ref=torch_model, mesh_device=mesh_device, in_mesh_axis=mesh_axis, ccl_manager=ccl_manager
    )

    torch_input = torch.randn(batch, in_channels, height, width)

    tt_input_tensor = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1),
        dtype=ttnn.bfloat16,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
        layout=ttnn.TILE_LAYOUT,
    )

    with torch.no_grad():
        torch_output = torch_model(torch_input)

    tt_out = tt_model(tt_input_tensor)

    tt_out = vae_all_gather(ccl_manager, tt_out)

    tt_final_out_torch = ttnn.to_torch(ttnn.get_device_tensors(tt_out)[0]).permute(0, 3, 1, 2)
    assert_quality(torch_output, tt_final_out_torch, pcc=0.999_500)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768, "trace_region_size": 20000000}],
    indirect=True,
)
@pytest.mark.parametrize(
    ("in_channels", "out_channels", "size_a", "size_b", "extra_slices"),
    [
        # 16 slices at 1024x1024 (shared table), 40 at 720x1280 (added for this instance). Weights
        # prepared for 1024x1024 give NaN at 720x1280 (job 171948).
        (256, 128, (1024, 1024), (720, 1280), 40),
        # Shared table at both sizes: 4 then 8 slices.
        (512, 512, (128, 128), (256, 256), None),
    ],
    ids=["instance_table", "shared_table"],
)
def test_conv2d_input_size_change(
    *,
    mesh_device: ttnn.Device,
    in_channels: int,
    out_channels: int,
    size_a: tuple[int, int],
    size_b: tuple[int, int],
    extra_slices: int | None,
) -> None:
    """One Conv2d instance run at size A, then B, then A again, with a different slice count at
    each size. Weights prepared for one size can give wrong results at another (on the Ideogram 4
    VAE, 32 px output stripes), so every output must still match torch, and returning to A must
    reuse A's prepared weights."""
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)

    torch_model = torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    tt_model = Conv2d.from_torch(
        torch_ref=torch_model, mesh_device=mesh_device, out_mesh_axis=1, ccl_manager=ccl_manager
    )
    if extra_slices is not None:
        mesh_shape = tuple(mesh_device.shape)
        configure_conv2d(tt_model, slice_params={mesh_shape: {(*size_b, in_channels, out_channels): extra_slices}})

    for height, width in (size_a, size_b, size_a):
        torch_input = torch.randn(1, in_channels, height, width)
        tt_input = ttnn.from_torch(
            torch_input.permute(0, 2, 3, 1),
            dtype=ttnn.bfloat16,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
            layout=ttnn.TILE_LAYOUT,
        )

        with torch.no_grad():
            torch_output = torch_model(torch_input)

        tt_out = vae_all_gather(ccl_manager, tt_model(tt_input))
        tt_out_torch = ttnn.to_torch(ttnn.get_device_tensors(tt_out)[0]).permute(0, 3, 1, 2)
        assert_quality(torch_output, tt_out_torch, pcc=0.999_500)

    assert len(tt_model._prepared) == 2


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768, "trace_region_size": 20000000}],
    indirect=True,
)
@pytest.mark.parametrize(
    ("height", "width", "conv_config", "out_channel_splits", "fixed_slice_hw"),
    [
        (130, 258, {"act_block_h_override": 128}, None, None),
        (
            258,
            514,
            {
                "act_block_h_override": 64,
                "enable_act_double_buffer": True,
                "enable_weights_double_buffer": True,
                "full_inner_dim": True,
                "shard_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            },
            8,
            None,
        ),
        (128, 256, {"act_block_h_override": 64}, None, (32, 32)),
    ],
    ids=["conv_config", "out_channel_splits", "fixed_slices"],
)
def test_conv2d_shape_params(
    *,
    mesh_device: ttnn.Device,
    height: int,
    width: int,
    conv_config: dict,
    out_channel_splits: int | None,
    fixed_slice_hw: tuple[int, int] | None,
) -> None:
    """One 512-channel conv instance run plain, then with tables that name another shape, then with tables for its
    own shape. Each output matches torch. Each configure releases the prepared weights. The other shape's tables
    build no programs; its own run the configured conv: output-channel slices are prepared per part, and with fixed
    slices the prepared weights are keyed by size."""
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    mesh_shape = tuple(mesh_device.shape)
    channels = 512
    shape = (height, width, channels, channels)

    torch_model = torch.nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    torch_input = torch.randn(1, channels, height, width)
    with torch.no_grad():
        torch_output = torch_model(torch_input)
    tt_input = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1), dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.TILE_LAYOUT
    )

    tt_model = Conv2d.from_torch(torch_ref=torch_model, mesh_device=mesh_device, ccl_manager=ccl_manager)
    if fixed_slice_hw is not None:
        configure_conv2d(tt_model, fixed_slice_hw=fixed_slice_hw)
    slices = ("fixed", *fixed_slice_hw) if fixed_slice_hw is not None else None

    def run() -> None:
        tt_out = ttnn.to_torch(ttnn.get_device_tensors(tt_model(tt_input, flat_output=True))[0])
        assert_quality(torch_output, tt_out.reshape(1, height, width, channels).permute(0, 3, 1, 2), pcc=0.999_500)

    def configure(key: tuple[int, int, int, int]) -> None:
        configure_conv2d(
            tt_model,
            conv_config_params={mesh_shape: {key: conv_config}},
            out_channel_split_params={mesh_shape: {key: out_channel_splits}} if out_channel_splits else None,
        )
        assert not tt_model._prepared

    run()
    assert list(tt_model._prepared) == [(1, slices) if fixed_slice_hw is not None else (1, height, width, slices)]
    programs = mesh_device.num_program_cache_entries()

    configure((height + 2, width, channels, channels))
    run()
    assert mesh_device.num_program_cache_entries() == programs

    configure(shape)
    run()
    assert mesh_device.num_program_cache_entries() > programs
    parts = [(p, out_channel_splits) for p in range(out_channel_splits)] if out_channel_splits else [()]
    assert sorted(tt_model._prepared) == sorted((1, height, width, slices, *part) for part in parts)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768, "trace_region_size": 20000000}],
    indirect=True,
)
@pytest.mark.parametrize(
    ("in_mesh_axis", "out_mesh_axis", "out_channel_splits"),
    [(None, 1, 8), (1, None, 8), (None, None, 3)],
    ids=["out_sharded", "in_sharded", "indivisible"],
)
def test_conv2d_out_channel_splits_refused(
    *,
    mesh_device: ttnn.Device,
    in_mesh_axis: int | None,
    out_mesh_axis: int | None,
    out_channel_splits: int,
    expect_error,
) -> None:
    """Output-channel slices need replicated weights whose output channels divide evenly; otherwise the forward
    raises before any conv runs."""
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    channels, size = 512, 32

    torch_model = torch.nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
    tt_model = Conv2d.from_torch(
        torch_ref=torch_model,
        mesh_device=mesh_device,
        in_mesh_axis=in_mesh_axis,
        out_mesh_axis=out_mesh_axis,
        ccl_manager=ccl_manager,
    )
    configure_conv2d(
        tt_model,
        out_channel_split_params={tuple(mesh_device.shape): {(size, size, channels, channels): out_channel_splits}},
    )
    in_channels = channels // mesh_device.shape[in_mesh_axis] if in_mesh_axis is not None else channels
    tt_input = ttnn.from_torch(
        torch.randn(1, size, size, in_channels), dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.TILE_LAYOUT
    )
    programs = mesh_device.num_program_cache_entries()

    with expect_error(ValueError, "output-channel slices need replicated weights"):
        tt_model(tt_input)
    assert mesh_device.num_program_cache_entries() == programs
