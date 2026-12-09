# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import ttnn

from ...layers.conv2d import Conv2d, Conv2dBlocking, configure_conv2d
from ...parallel.config import vae_all_gather
from ...parallel.manager import CCLManager
from ...utils.check import assert_quality

_HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED


def _conv_config_fields(blocking: Conv2dBlocking) -> tuple:
    return (
        blocking.act_block_h_override,
        blocking.double_buffer,
        blocking.double_buffer,
        blocking.full_inner_dim,
        blocking.shard_layout,
    )


def _record_conv_configs(tt_model: Conv2d) -> list[tuple]:
    """The blocking fields of the `Conv2dConfig` each conv of `tt_model`'s next forwards runs with."""
    configs = []
    conv = tt_model._conv

    def record(x, weight, bias, out_channels, prepared_key, conv_config, slice_config):
        c = conv_config
        configs.append(
            (
                c.act_block_h_override,
                c.enable_act_double_buffer,
                c.enable_weights_double_buffer,
                c.full_inner_dim,
                c.shard_layout,
            )
        )
        return conv(x, weight, bias, out_channels, prepared_key, conv_config, slice_config)

    tt_model._conv = record
    return configs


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
    ("height", "width", "in_channels", "out_channels", "blocking"),
    [
        (128, 256, 256, 128, Conv2dBlocking(64, double_buffer=True, full_inner_dim=True, shard_layout=_HEIGHT)),
        (256, 256, 128, 128, Conv2dBlocking(64, double_buffer=True, full_inner_dim=True, shard_layout=_HEIGHT)),
        (128, 256, 256, 128, Conv2dBlocking(64, full_inner_dim=True, shard_layout=_HEIGHT)),
        (64, 128, 512, 512, Conv2dBlocking(64, double_buffer=True, shard_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED)),
        (
            128,
            128,
            512,
            512,
            Conv2dBlocking(64, double_buffer=True, full_inner_dim=True, shard_layout=_HEIGHT, out_channel_splits=8),
        ),
    ],
    ids=["height_sharded", "height_sharded_c128", "single_buffer", "block_sharded", "out_channel_splits"],
)
def test_conv2d_blocking(
    *,
    mesh_device: ttnn.Device,
    height: int,
    width: int,
    in_channels: int,
    out_channels: int,
    blocking: Conv2dBlocking,
) -> None:
    """`blocking` matches torch and the default blocking to PCC; a `shape_blocking` entry naming the default for this
    shape matches the default exactly."""
    torch_model = torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_model.eval()

    torch_input = torch.randn(1, in_channels, height, width)
    with torch.no_grad():
        torch_output = torch_model(torch_input)

    shape = (height, width, in_channels, out_channels)
    outputs = []
    for kwargs, expected in (
        ({"blocking": blocking}, blocking),
        ({"blocking": blocking, "shape_blocking": {shape: Conv2dBlocking()}}, Conv2dBlocking()),
        ({}, Conv2dBlocking()),
    ):
        tt_model = Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            **kwargs,
        )
        tt_model.load_torch_state_dict(torch_model.state_dict())
        tt_input = ttnn.from_torch(
            torch_input.permute(0, 2, 3, 1), dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.TILE_LAYOUT
        )
        configs = _record_conv_configs(tt_model)
        outputs.append(ttnn.to_torch(ttnn.get_device_tensors(tt_model(tt_input))[0]))
        assert configs == [_conv_config_fields(expected)] * expected.out_channel_splits

    tuned, per_shape_default, default = outputs
    assert_quality(torch_output, tuned.permute(0, 3, 1, 2), pcc=0.999_500)
    assert torch.equal(per_shape_default, default)
    assert_quality(default, tuned, pcc=0.999_500)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768}], indirect=True
)
@pytest.mark.parametrize(("parts", "slices"), [(2, None), (4, None), (2, 2)], ids=["2", "4", "2_dram_sliced"])
def test_conv2d_out_channel_splits_match_one_conv(*, mesh_device: ttnn.Device, parts: int, slices: int | None) -> None:
    """A conv split into `parts` output-channel slices is byte-identical to the same blocking as one conv: each output
    channel sums the same whole inner dimension in the same order. With `slices` DRAM slices, every part is sliced."""
    height, width, in_channels, out_channels = 64, 64, 256, 256
    torch_model = torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_input = torch.randn(1, height, width, in_channels)
    with torch.no_grad():
        torch_output = torch_model(torch_input.permute(0, 3, 1, 2))

    outputs = []
    for splits in (1, parts):
        tt_model = Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            blocking=Conv2dBlocking(
                64, double_buffer=True, full_inner_dim=True, shard_layout=_HEIGHT, out_channel_splits=splits
            ),
        )
        tt_model.load_torch_state_dict(torch_model.state_dict())
        if slices is not None:
            shape = (height, width, in_channels, out_channels)
            configure_conv2d(tt_model, slice_params={tuple(mesh_device.shape): {shape: slices}})
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.TILE_LAYOUT)
        outputs.append(ttnn.to_torch(ttnn.get_device_tensors(tt_model(tt_input))[0]))
        if splits > 1:
            assert set(tt_model._weight_parts) == {(part, splits) for part in range(splits)}
            assert sorted(key[-2:] for key in tt_model._prepared) == [(part, splits) for part in range(splits)]
        if slices is not None:
            assert {key[3] for key in tt_model._prepared} == {slices}

    assert torch.equal(*outputs)
    assert_quality(torch_output, outputs[1].permute(0, 3, 1, 2), pcc=0.999_500)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768}], indirect=True
)
@pytest.mark.parametrize("mesh_axis_kwarg", ["out_mesh_axis", "in_mesh_axis"])
def test_conv2d_blocking_tensor_parallel(*, mesh_device: ttnn.Device, mesh_axis_kwarg: str) -> None:
    """A tensor-parallel conv runs `blocking` on its local channels and matches torch."""
    height, width, in_channels, out_channels = 128, 128, 512, 512
    blocking = Conv2dBlocking(64, double_buffer=True, full_inner_dim=True, shard_layout=_HEIGHT)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    torch_model = torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_input = torch.randn(1, in_channels, height, width)
    with torch.no_grad():
        torch_output = torch_model(torch_input)

    tt_model = Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        blocking=blocking,
        **{mesh_axis_kwarg: 1},
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())
    tt_input = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1),
        dtype=ttnn.bfloat16,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
        layout=ttnn.TILE_LAYOUT,
    )
    configs = _record_conv_configs(tt_model)
    tt_out = vae_all_gather(ccl_manager, tt_model(tt_input))
    assert configs == [_conv_config_fields(blocking)]
    tt_out_torch = ttnn.to_torch(ttnn.get_device_tensors(tt_out)[0]).permute(0, 3, 1, 2)
    assert_quality(torch_output, tt_out_torch, pcc=0.999_500)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768}], indirect=True
)
@pytest.mark.parametrize("argument", ["blocking", "shape_blocking"])
def test_configure_conv2d_blocking_releases_the_prepared_weights(*, mesh_device: ttnn.Device, argument: str) -> None:
    """A blocking change drops the weights prepared under the old blocking: the next forward equals a fresh instance
    built with the new blocking."""
    height, width, in_channels, out_channels = 64, 64, 256, 256
    old = Conv2dBlocking(64, double_buffer=True, full_inner_dim=True, shard_layout=_HEIGHT, out_channel_splits=2)
    new = Conv2dBlocking(64, full_inner_dim=True, shard_layout=_HEIGHT)
    torch_model = torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
    torch.nn.init.normal_(torch_model.weight)
    torch.nn.init.normal_(torch_model.bias)
    torch_input = torch.randn(1, height, width, in_channels)

    def build(blocking: Conv2dBlocking) -> Conv2d:
        tt_model = Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, mesh_device=mesh_device, blocking=blocking
        )
        tt_model.load_torch_state_dict(torch_model.state_dict())
        return tt_model

    def run(tt_model: Conv2d) -> torch.Tensor:
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.TILE_LAYOUT)
        return ttnn.to_torch(ttnn.get_device_tensors(tt_model(tt_input))[0])

    tt_model = build(old)
    run(tt_model)
    assert tt_model._prepared and tt_model._weight_parts

    shape = (height, width, in_channels, out_channels)
    configure_conv2d(tt_model, **{argument: new if argument == "blocking" else {shape: new}})
    assert tt_model._prepared == {} and tt_model._weight_parts == {}

    assert torch.equal(run(tt_model), run(build(new)))


def test_out_channel_splits_need_replicated_weights_and_divisible_channels(expect_error) -> None:
    def conv(out_channels: int, in_mesh_axis: int | None, out_mesh_axis: int | None = None) -> Conv2d:
        tt_model = Conv2d.__new__(Conv2d)  # no device: the refusal comes before any device op
        tt_model.in_channels, tt_model.out_channels = 64, out_channels
        tt_model.in_mesh_axis, tt_model.in_mesh_axis_size = in_mesh_axis, 1 if in_mesh_axis is None else 2
        tt_model.out_mesh_axis, tt_model.out_mesh_axis_size = out_mesh_axis, 1 if out_mesh_axis is None else 2
        tt_model.mesh_device = SimpleNamespace(shape=(1, 2))
        tt_model.slice_params, tt_model.slice_default = {}, {}
        tt_model.weight = SimpleNamespace(data=SimpleNamespace(shape=(out_channels, 64, 3, 3)), dtype=ttnn.bfloat16)
        tt_model.config_tensors_in_dram = False
        tt_model.blocking, tt_model.shape_blocking = Conv2dBlocking(out_channel_splits=4), {}
        return tt_model

    with expect_error(ValueError, "out_channel_splits 4 needs replicated weights and divisible out_channels 6"):
        conv(6, None).forward(SimpleNamespace(shape=(1, 8, 8, 64)))
    with expect_error(ValueError, "out_channel_splits 4 needs replicated weights and divisible out_channels 8"):
        conv(8, 0).forward(SimpleNamespace(shape=(1, 8, 8, 32)))
    with expect_error(ValueError, "out_channel_splits 4 needs replicated weights and divisible out_channels 8"):
        conv(8, None, out_mesh_axis=1).forward(SimpleNamespace(shape=(1, 8, 8, 64)))  # replicated input, no gather
