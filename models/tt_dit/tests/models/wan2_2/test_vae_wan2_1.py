# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import time
from collections import defaultdict

import pytest
import torch
from diffusers import AutoencoderKLWan
from loguru import logger

import ttnn

from ....layers.normalization import RMSNorm
from ....models.vae.vae_wan2_1 import (
    WanAttentionBlock,
    WanCausalConv3d,
    WanDecoder,
    WanDecoder3d,
    WanEncoder,
    WanEncoder3D,
    WanMidBlock,
    WanResample,
    WanResidualBlock,
    WanUpBlock,
    set_runtime_shape,
)
from ....parallel.config import ParallelFactor, VaeHWParallelConfig
from ....parallel.manager import CCLManager
from ....utils.check import assert_quality
from ....utils.conv3d import conv_pad_height, conv_pad_in_channels, conv_pad_width, conv_unpad_height, count_convs
from ....utils.golden import golden_path, load_golden, save_golden
from ....utils.hf_local_mirror import ensure_cached
from ....utils.tensor import typed_tensor_2dshard
from ....utils.test import skip_if_unsupported_num_links

VAE_CHECKPOINT_NAME = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
VAE_COMMIT_HASH_PLACEHOLDER = "local"

# Canonical mesh configurations shared across component-level VAE tests.
MESH_CONFIGS_WITH_LINKS = [
    ((1, 1), 0, 1, 1),
    ((2, 4), 0, 1, 1),
    ((2, 4), 1, 0, 1),
    ((1, 8), 0, 1, 1),
    ((1, 4), 1, 0, 1),
    ((4, 8), 0, 1, 4),
    ((4, 8), 0, 1, 2),
]
MESH_CONFIG_IDS = [
    "1x1h0w1nl1",
    "2x4h0w1nl1",
    "2x4h1w0nl1",
    "1x8h0w1nl1",
    "1x4h1w0nl1",
    "4x8h0w1nl4",  # WH (ring) on 4x8 uses more links
    "4x8h0w1nl2",  # BH (linear) on 4x8 uses fewer links
]


def setup_hooks(model):
    """
    Set up forward and pre-forward hooks to track input/output shapes for all modules.

    Returns:
        tuple: (hook_handles, shapes_info) where shapes_info contains input/output shape data
    """
    shapes_info = defaultdict(dict)
    hook_handles = []

    def create_pre_forward_hook(name):
        def pre_forward_hook(module, input):
            if isinstance(input, tuple):
                input_shapes = [list(x.shape) if hasattr(x, "shape") else str(type(x)) for x in input]
            else:
                input_shapes = [list(input.shape)] if hasattr(input, "shape") else [str(type(input))]

            shapes_info[name]["input_shapes"] = input_shapes
            shapes_info[name]["input_dtypes"] = [
                str(x.dtype) if hasattr(x, "dtype") else str(type(x))
                for x in (input if isinstance(input, tuple) else [input])
            ]

        return pre_forward_hook

    def create_forward_hook(name):
        def forward_hook(module, input, output):
            if isinstance(output, tuple):
                output_shapes = [list(x.shape) if hasattr(x, "shape") else str(type(x)) for x in output]
                output_dtypes = [str(x.dtype) if hasattr(x, "dtype") else str(type(x)) for x in output]
            else:
                output_shapes = [list(output.shape)] if hasattr(output, "shape") else [str(type(output))]
                output_dtypes = [str(output.dtype)] if hasattr(output, "dtype") else [str(type(output))]

            shapes_info[name]["output_shapes"] = output_shapes
            shapes_info[name]["output_dtypes"] = output_dtypes

        return forward_hook

    # Register hooks for all named modules
    for name, module in model.named_modules():
        if name:  # Skip the root module (empty name)
            # Register pre-forward hook
            pre_handle = module.register_forward_pre_hook(create_pre_forward_hook(name))
            hook_handles.append(pre_handle)

            # Register forward hook
            handle = module.register_forward_hook(create_forward_hook(name))
            hook_handles.append(handle)

    return hook_handles, shapes_info


def print_shapes_info(shapes_info):
    """
    Print the collected input/output shape information in a formatted way.
    """
    print("\n" + "=" * 100)
    print("MODULE INPUT/OUTPUT SHAPES ANALYSIS")
    print("=" * 100)

    for module_name, info in shapes_info.items():
        print(f"\nModule: {module_name}")
        print("-" * (len(module_name) + 8))

        if "input_shapes" in info:
            print(f"  Input shapes:  {info['input_shapes']}")
            print(f"  Input dtypes:  {info['input_dtypes']}")

        if "output_shapes" in info:
            print(f"  Output shapes: {info['output_shapes']}")
            print(f"  Output dtypes: {info['output_dtypes']}")

    print("=" * 100)


def defrag_feat_cache(tt_feat_cache, mesh_device, concat_dims, h_axis, w_axis, dtype=ttnn.bfloat16):
    """Move feature cache tensors to host and back to device to defragment device memory."""
    tt_feat_cache_host = []
    for j in range(len(tt_feat_cache)):
        if tt_feat_cache[j] is None:
            tt_feat_cache_host.append(None)
        elif isinstance(tt_feat_cache[j], str) and tt_feat_cache[j] == "Rep":
            tt_feat_cache_host.append(tt_feat_cache[j])
        else:
            tt_feat_cache_host.append(
                ttnn.to_torch(
                    tt_feat_cache[j],
                    mesh_composer=ttnn.ConcatMesh2dToTensor(
                        mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims
                    ),
                )
            )
            ttnn.deallocate(tt_feat_cache[j])
    for j in range(len(tt_feat_cache)):
        if tt_feat_cache_host[j] is None:
            continue
        elif isinstance(tt_feat_cache[j], str) and tt_feat_cache[j] == "Rep":
            tt_feat_cache[j] = tt_feat_cache_host[j]
        else:
            tt_feat_cache[j] = typed_tensor_2dshard(
                tt_feat_cache_host[j],
                mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                shard_mapping={h_axis: 2, w_axis: 3},
                dtype=dtype,
            )


def compare_tt_torch_feat_cache(tt_feat_cache, torch_feat_cache, mesh_device, concat_dims, MIN_PCC, MAX_RMSE):
    for cache_idx in range(len(tt_feat_cache)):
        logger.info(f"checking feat_cache {cache_idx}")
        if tt_feat_cache[cache_idx] is None:
            logger.info(f"feat_cache {cache_idx} is None, skipping")
            assert torch_feat_cache[cache_idx] is None
            continue
        if isinstance(tt_feat_cache[cache_idx], str) and tt_feat_cache[cache_idx] == "Rep":
            logger.info(f"feat_cache {cache_idx} is Rep")
            assert torch_feat_cache[cache_idx] == "Rep"
            continue
        tt_feat_cache_back = ttnn.to_torch(
            tt_feat_cache[cache_idx],
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims),
        )
        tt_feat_cache_back = tt_feat_cache_back.permute(0, 4, 1, 2, 3)
        if tt_feat_cache_back.shape[1] != torch_feat_cache[cache_idx].shape[1]:
            tt_feat_cache_back = tt_feat_cache_back[:, : torch_feat_cache[cache_idx].shape[1]]
            logger.warning(f"Trimmed tt_feat_cache_back to {tt_feat_cache_back.shape}")
        if tt_feat_cache_back.shape[3] != torch_feat_cache[cache_idx].shape[3]:
            tt_feat_cache_back = tt_feat_cache_back[:, :, :, : torch_feat_cache[cache_idx].shape[3]]
            logger.warning(f"Trimmed tt_feat_cache_back to {tt_feat_cache_back.shape}")
        logger.info(f"feat_cache {cache_idx} shape: {torch_feat_cache[cache_idx].shape}, {tt_feat_cache_back.shape}")
        try:
            assert_quality(torch_feat_cache[cache_idx], tt_feat_cache_back, pcc=MIN_PCC, relative_rmse=MAX_RMSE)
        except Exception as e:
            logger.error(
                f"Error checking feat_cache {cache_idx}: {e}. Known issue where when T=2 in cache, T=0 is corrupted after cache is updated."
            )
            # breakpoint()
            raise e


def trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w):
    if tt_output_torch.shape[1] != torch_output.shape[1]:
        tt_output_torch = tt_output_torch[:, : torch_output.shape[1]]
        logger.warning(f"Trimmed tt_output_torch channels to {tt_output_torch.shape}")
    if new_logical_h != tt_output_torch.shape[3]:
        tt_output_torch = tt_output_torch[:, :, :, :new_logical_h, :]
        logger.warning(f"Trimmed tt_output_torch height to {tt_output_torch.shape}")
    if new_logical_w != tt_output_torch.shape[4]:
        tt_output_torch = tt_output_torch[:, :, :, :, :new_logical_w]
        logger.warning(f"Trimmed tt_output_torch width to {tt_output_torch.shape}")
    return tt_output_torch


def torch_to_tt_input(
    torch_tensor,
    *,
    mesh_device,
    parallel_config,
    h_axis,
    w_axis,
    dtype=ttnn.bfloat16,
    pad_channels=False,
    pad_width=False,
    height_factor_multiplier=1,
    width_factor_multiplier=1,
    tile_layout=False,
):
    """Convert a torch BCTHW tensor to a sharded tt BTHWC tensor on device.

    Returns:
        (tt_tensor, logical_h, logical_w) — logical_w is None when pad_width=False.
    """
    tt_tensor = torch_tensor.permute(0, 2, 3, 4, 1)

    if pad_channels:
        tt_tensor = conv_pad_in_channels(tt_tensor)

    height_factor = parallel_config.height_parallel.factor * height_factor_multiplier
    tt_tensor, logical_h = conv_pad_height(tt_tensor, height_factor)
    if logical_h != tt_tensor.shape[2]:
        logger.info(f"padding from {logical_h} to {tt_tensor.shape[2]}")

    logical_w = None
    if pad_width:
        width_factor = parallel_config.width_parallel.factor * width_factor_multiplier
        tt_tensor, logical_w = conv_pad_width(tt_tensor, width_factor)
        if logical_w != tt_tensor.shape[3]:
            logger.info(f"width padding from {logical_w} to {tt_tensor.shape[3]}")

    tt_tensor = typed_tensor_2dshard(
        tt_tensor,
        mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        shard_mapping={h_axis: 2, w_axis: 3},
        dtype=dtype,
    )

    if tile_layout:
        tt_tensor = ttnn.to_layout(tt_tensor, ttnn.TILE_LAYOUT)

    return tt_tensor, logical_h, logical_w


def get_concat_dims(h_axis, w_axis, is_channels_last):
    concat_dims = [None, None]

    if is_channels_last:  # BTHWC
        h_idx = 2
        w_idx = 3
    else:  # BCTHW
        h_idx = 3
        w_idx = 4

    concat_dims[h_axis] = h_idx
    concat_dims[w_axis] = w_idx
    return concat_dims


# TODO: Use this maybe instead of get_concat_dims
def tensor_shard_mapping(h_axis, w_axis, tensor_type="channels_first"):
    assert tensor_type in ["channels_first", "channels_last"]
    if tensor_type == "channels_first":
        return {h_axis: 3, w_axis: 4}
    else:
        return {h_axis: 2, w_axis: 3}


def convert_to_torch_channels_first(tt_tensor, concat_dims, mesh_device, is_channels_last, logical_h):
    tt_output_torch = ttnn.to_torch(
        tt_tensor,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims),
    )
    # These checks/unpadding manipulations are only relevant for outputs of the conv3d components,
    # in other words one should think of channels last == output from conv3ds.
    if is_channels_last:
        if logical_h != tt_output_torch.shape[2]:  # H is at 2 for channels last (BTHWC)
            logger.info(f"Checking that output padded portion is zeros")
            padding = tt_output_torch[:, :, logical_h:, :, :]
            if not torch.all(padding == 0.0):
                logger.warning(f"Padding is not zero, but {padding}")

        tt_output_torch = conv_unpad_height(tt_output_torch, logical_h)
        tt_output_torch = tt_output_torch.permute(0, 4, 1, 2, 3)

    return tt_output_torch


def test_autoencoder_kl_wan():
    """
    Test to construct a pretrained AutoencoderKLWan for wan2.2 14B t2v model and print it.
    """

    logger.info("Loading AutoencoderKLWan model for Wan2.2 14B T2V...")

    # Load the pretrained AutoencoderKLWan model for Wan2.2 14B T2V
    ensure_cached(VAE_CHECKPOINT_NAME)
    torch_dtype = torch.float32

    # Load VAE component from the Wan2.2 model
    vae = AutoencoderKLWan.from_pretrained(
        VAE_CHECKPOINT_NAME, subfolder="vae", torch_dtype=torch_dtype, trust_remote_code=True
    )
    vae.eval()

    logger.info("Successfully loaded AutoencoderKLWan model")

    # Print the model architecture
    print("\n" + "=" * 80)
    print("AutoencoderKLWan Model Architecture:")
    print("=" * 80)
    print(vae)
    print("=" * 80)

    # Print model configuration
    print(f"\nModel Configuration:")
    print(f"Checkpoint: {VAE_CHECKPOINT_NAME}")
    print(f"Torch dtype: {torch_dtype}")
    print(f"Model type: {type(vae)}")
    print(f"Training mode: {vae.training}")
    print(f"vae.use_tiling: {vae.use_tiling}")

    # Verify model is the correct type
    assert isinstance(vae, AutoencoderKLWan), f"Expected AutoencoderKLWan, got {type(vae)}"
    assert not vae.training, "Model should be in evaluation mode"

    # Set up hooks to track input/output shapes
    logger.info("Setting up forward hooks to track input/output shapes...")
    hook_handles, shapes_info = setup_hooks(vae)

    vae.to("meta")

    # Create a sample input tensor to test the model
    # Typical VAE input shape for video: (batch, channels, frames, height, width)
    # Using smaller dimensions for testing
    B, C, T, H, W = 1, 16, 21, 90, 160
    sample_input = torch.randn(B, C, T, H, W, dtype=torch_dtype, device="meta")  # Small test input
    logger.info(f"Running forward pass with input shape: {sample_input.shape}")

    # Run forward pass through the encoder
    with torch.no_grad():
        # Run forward pass through the decoder

        decoded = vae.decode(sample_input)
        if hasattr(decoded, "sample"):
            reconstruction = decoded.sample
        else:
            reconstruction = decoded

        logger.info(f"Decoded reconstruction shape: {reconstruction.shape}")

    # Print the collected shape information
    print_shapes_info(shapes_info)


@pytest.mark.parametrize(
    ("B, C, T, H, W, images"),
    [
        (1, 384, 1, 90, 160, False),  # decoder.mid_block.resnets.0.norm1
        (1, 192, 2, 180, 320, False),  # decoder.up_blocks.1.resnets.0.norm1
        (1, 384, 2, 180, 320, False),  # decoder.up_blocks.1.resnets.0.norm2
        (1, 192, 4, 360, 640, False),  # decoder.up_blocks.2.resnets.0.norm1
        (1, 96, 4, 720, 1280, False),  # decoder.up_blocks.3.resnets.0.norm1
        (1, 384, 1, 90, 160, True),  # decoder.mid_block.attentions.0.norm
    ],
    ids=[
        "input_0",
        "input_1",
        "input_2",
        "input_3",
        "input_4",
        "input_5",
    ],
)
@pytest.mark.parametrize("mean, std", [(0, 1), (2, 3), (-2, -3)])
@pytest.mark.parametrize(
    "fused_activation", [None, (ttnn.UnaryOpType.SILU, torch.nn.functional.silu)], ids=["none", "silu"]
)
def test_wan_rmsnorm(device, B, C, T, H, W, images, mean, std, fused_activation, request):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    torch_activation = None
    ttnn_activation = None
    if fused_activation is not None:
        (ttnn_activation, torch_activation) = fused_activation

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_rmsnorm", param_id)

    torch_dtype = torch.float32
    bias = False
    torch.manual_seed(0)
    torch_model = WanRMS_norm(dim=C, images=images, bias=bias)
    torch_model.eval()

    tt_model = RMSNorm(
        embedding_dim=C,
        norm_eps=1e-6,
        norm_elementwise_affine=True,
        bias=bias,
        mesh_device=device,
        fused_activation=ttnn_activation,
    )
    state_dict = torch_model.state_dict()
    state_dict["weight"] = state_dict["gamma"].squeeze()  # remove broadcasting dimensions
    del state_dict["gamma"]
    tt_model.load_torch_state_dict(state_dict)

    if golden is not None:
        raw_input = golden["raw_input"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_rmsnorm).")
        raw_input = torch.randn(B, C, T, H, W, dtype=torch_dtype) * std + mean

    torch_input_tensor = raw_input.clone()
    tt_input_tensor = torch_input_tensor.permute(0, 2, 3, 4, 1)
    if images:
        torch_input_tensor = torch_input_tensor.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        tt_input_tensor = torch_input_tensor.permute(0, 2, 3, 1)

    tt_input_tensor = ttnn.from_torch(tt_input_tensor, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    if golden is None:
        with torch.no_grad():
            torch_output = torch_model(torch_input_tensor)
            if torch_activation is not None:
                torch_output = torch_activation(torch_output)
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_rmsnorm",
            param_id,
            {"raw_input": raw_input, "torch_output": torch_output},
        )

    tt_output = tt_model(tt_input_tensor)

    tt_output_torch = ttnn.to_torch(tt_output)
    if images:
        tt_output_torch = tt_output_torch.permute(0, 3, 1, 2)
    else:
        tt_output_torch = tt_output_torch.permute(0, 4, 1, 2, 3)

    assert_quality(torch_output, tt_output_torch, pcc=0.999_500)


@pytest.mark.parametrize(
    ("B, C, T, H, W"),
    [
        (1, 384, 1, 90, 160),  # decoder.mid_block.resnets.0.norm1
        (1, 384, 3, 90, 160),
        (1, 384, 8, 90, 160),
        (1, 384, 1, 60, 104),  # decoder.mid_block.resnets.0.norm1
        (1, 384, 3, 60, 104),
        (1, 384, 8, 60, 104),
    ],
    ids=[
        "Tdim1-720p",
        "Tdim3-720p",
        "Tdim8-720p",
        "Tdim1-480p",
        "Tdim3-480p",
        "Tdim8-480p",
    ],
)
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32],
    ids=["bf16", "f32"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_attention(mesh_device, B, C, T, H, W, mean, std, h_axis, w_axis, num_links, dtype, reset_seeds, request):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanAttentionBlock as TorchWanAttentionBlock

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_attention", param_id)

    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32
    torch_dtype = torch.float32
    torch_model = TorchWanAttentionBlock(dim=C)
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )

    tt_model = WanAttentionBlock(
        dim=C,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        ccl_manager=ccl_manager,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_attention).")
        torch_input_tensor = torch.randn(B, C, T, H, W, dtype=torch_dtype) * std + mean
        with torch.no_grad():
            torch_output = torch_model(torch_input_tensor)
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_attention",
            param_id,
            {"torch_input_tensor": torch_input_tensor, "torch_output": torch_output},
        )

    tt_input_tensor, logical_h, _ = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        dtype=tt_input_dtype,
        tile_layout=True,
    )

    tt_output = tt_model(tt_input_tensor, logical_h=logical_h)
    tt_output = ttnn.to_layout(tt_output, ttnn.ROW_MAJOR_LAYOUT)

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=logical_h
    )
    assert_quality(torch_output, tt_output_torch, pcc=0.999_980, relative_rmse=0.007)


@pytest.mark.parametrize(
    ("B, C_in, C_out, T, H, W, kernel_size, stride, padding"),
    [
        (1, 16, 384, 1, 90, 160, 3, 1, 1),  # decoder.conv_in
        (1, 384, 384, 1, 90, 160, 3, 1, 1),  # decoder.mid_block.resnets.0.conv1
        (1, 192, 384, 2, 180, 320, 3, 1, 1),  # decoder.up_blocks.1.resnets.0.conv1
        (1, 384, 384, 2, 180, 320, 3, 1, 1),  # decoder.up_blocks.1.resnets.0.conv2
        (1, 192, 192, 4, 360, 640, 3, 1, 1),  # decoder.up_blocks.2.resnets.0.conv1
        (1, 96, 96, 4, 720, 1280, 3, 1, 1),  # decoder.up_blocks.3.resnets.0.conv1
        (1, 96, 3, 4, 720, 1280, 3, 1, 1),  # decoder.conv_out
        (1, 384, 768, 1, 90, 160, (3, 1, 1), 1, (1, 0, 0)),  # decoder.up_blocks.0.upsamplers.0.time_conv
        (1, 384, 768, 2, 180, 320, (3, 1, 1), 1, (1, 0, 0)),  # decoder.up_blocks.0.upsamplers.0.time_conv
    ],
    ids=[
        "conv_0",
        "conv_1",
        "conv_2",
        "conv_3",
        "conv_4",
        "conv_5",
        "conv_6",
        "conv_7",
        "conv_8",
    ],
)
@pytest.mark.parametrize("cache_len", [None, 1, 2], ids=["cache_none", "cache_1", "cache_2"])
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32],
    ids=["bf16", "f32"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_conv3d(
    mesh_device,
    B,
    C_in,
    C_out,
    T,
    H,
    W,
    kernel_size,
    stride,
    padding,
    cache_len,
    mean,
    std,
    h_axis,
    w_axis,
    num_links,
    dtype,
    request,
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d as TorchWanCausalConv3d

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_conv3d", param_id)

    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32
    torch_dtype = torch.float32
    torch.manual_seed(0)
    torch_model = TorchWanCausalConv3d(
        in_channels=C_in, out_channels=C_out, kernel_size=kernel_size, stride=stride, padding=padding
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanCausalConv3d(
        in_channels=C_in,
        out_channels=C_out,
        kernel_size=kernel_size,
        mesh_device=mesh_device,
        stride=stride,
        padding=padding,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_cache_tensor = golden.get("torch_cache_tensor")
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_conv3d).")
        torch_input_tensor = torch.randn(B, C_in, T, H, W, dtype=torch_dtype) * std + mean
        if cache_len is not None:
            torch_cache_tensor = torch.randn(B, C_in, cache_len, H, W, dtype=torch_dtype) * std + mean
        else:
            torch_cache_tensor = None

    tt_input_tensor, logical_h, _ = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        dtype=tt_input_dtype,
        pad_channels=True,
    )
    logger.info(f"torch_input_tensor.shape: {torch_input_tensor.shape}")
    logger.info(f"tt_input_tensor.shape: {tt_input_tensor.shape}")

    if torch_cache_tensor is not None:
        tt_cache_tensor, _, _ = torch_to_tt_input(
            torch_cache_tensor,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=tt_input_dtype,
            pad_channels=True,
        )
    else:
        tt_cache_tensor = None

    if golden is None:
        with torch.no_grad():
            torch_output = torch_model(torch_input_tensor, cache_x=torch_cache_tensor)
        golden_data = {"torch_input_tensor": torch_input_tensor, "torch_output": torch_output}
        if torch_cache_tensor is not None:
            golden_data["torch_cache_tensor"] = torch_cache_tensor
        save_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_conv3d", param_id, golden_data)

    tt_output = tt_model(tt_input_tensor, cache_x_BTHWC=tt_cache_tensor, logical_h=logical_h)

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=logical_h
    )

    if tt_output_torch.shape != torch_output.shape:
        logger.warning(
            f"tt_output_torch.shape != torch_output.shape, got {tt_output_torch.shape} != {torch_output.shape}"
        )
        tt_output_torch = tt_output_torch[:, :C_out]
        logger.warning(f"Trimmed tt_output_torch to {tt_output_torch.shape}")
    assert_quality(torch_output, tt_output_torch, pcc=0.999_980, relative_rmse=0.007)


@pytest.mark.parametrize(
    ("B, in_dim, out_dim, T, H, W"),
    [
        (1, 384, 384, 1, 90, 160),  # decoder.mid_block.resnets.0
        (1, 192, 384, 2, 180, 320),  # decoder.up_blocks.1.resnets.0
        (1, 384, 384, 2, 180, 320),  # decoder.up_blocks.1.resnets.1
        (1, 192, 192, 4, 360, 640),  # decoder.up_blocks.2.resnets.0
        (1, 96, 96, 4, 720, 1280),  # decoder.up_blocks.3.resnets.0
    ],
    ids=[
        "conv_0",
        "conv_1",
        "conv_2",
        "conv_3",
        "conv_4",
    ],
)
@pytest.mark.parametrize("cache_len", [None, 1, 2], ids=["cache_none", "cache_1", "cache_2"])
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32],
    ids=["bf16", "f32"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_residual_block(
    mesh_device, B, in_dim, out_dim, T, H, W, cache_len, mean, std, h_axis, w_axis, num_links, dtype, request
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResidualBlock as TorchWanResidualBlock

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_residual_block", param_id)

    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32
    torch_dtype = torch.float32
    torch.manual_seed(0)
    torch_model = TorchWanResidualBlock(
        in_dim=in_dim,
        out_dim=out_dim,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanResidualBlock(
        in_dim=in_dim,
        out_dim=out_dim,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_cache_tensor_1 = golden.get("torch_cache_tensor_1")
        torch_cache_tensor_2 = golden.get("torch_cache_tensor_2")
        torch_output = golden["torch_output"]
        torch_feat_cache_out = golden.get("torch_feat_cache")
    else:
        logger.warning("Computing reference results from scratch (wan_residual_block).")
        torch_input_tensor = torch.randn(B, in_dim, T, H, W, dtype=torch_dtype) * std + mean
        if cache_len is not None:
            torch_cache_tensor_1 = torch.randn(B, in_dim, cache_len, H, W, dtype=torch_dtype) * std + mean
            torch_cache_tensor_2 = torch.randn(B, out_dim, cache_len, H, W, dtype=torch_dtype) * std + mean
        else:
            torch_cache_tensor_1 = None
            torch_cache_tensor_2 = None

    tt_input_tensor, logical_h, _ = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        dtype=tt_input_dtype,
        tile_layout=True,
    )
    logger.info(f"torch_input_tensor.shape: {torch_input_tensor.shape}")
    logger.info(f"tt_input_tensor.shape: {tt_input_tensor.shape}")

    if torch_cache_tensor_1 is not None:
        torch_feat_cache = [torch_cache_tensor_1, torch_cache_tensor_2]
        torch_feat_idx = [0]

        tt_cache_tensor_1, _, _ = torch_to_tt_input(
            torch_cache_tensor_1,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=tt_input_dtype,
        )
        tt_cache_tensor_2, _, _ = torch_to_tt_input(
            torch_cache_tensor_2,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=tt_input_dtype,
        )
        tt_feat_cache = [tt_cache_tensor_1, tt_cache_tensor_2]
        tt_feat_idx = [0]
    else:
        torch_feat_cache = [None, None]
        torch_feat_idx = [0]
        tt_feat_cache = [None, None]
        tt_feat_idx = [0]

    if golden is None:
        with torch.no_grad():
            torch_output = torch_model(
                torch_input_tensor,
                feat_cache=torch_feat_cache,
                feat_idx=torch_feat_idx,
            )
        golden_data = {
            "torch_input_tensor": torch_input_tensor,
            "torch_output": torch_output,
            "torch_feat_cache": torch_feat_cache,
        }
        if torch_cache_tensor_1 is not None:
            golden_data["torch_cache_tensor_1"] = torch_cache_tensor_1
            golden_data["torch_cache_tensor_2"] = torch_cache_tensor_2
        save_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_residual_block", param_id, golden_data)
        torch_feat_cache_out = torch_feat_cache
    else:
        torch_feat_cache = torch_feat_cache_out

    tt_output = tt_model(
        tt_input_tensor,
        logical_h,
        feat_cache=tt_feat_cache,
        feat_idx=tt_feat_idx,
    )

    tt_output = ttnn.to_layout(tt_output, ttnn.ROW_MAJOR_LAYOUT)

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=logical_h
    )

    logger.info(f"checking output")
    assert_quality(torch_output, tt_output_torch, pcc=0.999_900, relative_rmse=0.012)

    for i in range(len(tt_feat_cache)):
        if tt_feat_cache[i] is None:
            continue
        tt_feat_cache[i] = convert_to_torch_channels_first(
            tt_feat_cache[i], concat_dims, mesh_device, is_channels_last=True, logical_h=logical_h
        )
        logger.info(f"checking feat_cache {i}")
        assert_quality(torch_feat_cache[i], tt_feat_cache[i], pcc=0.999_000, relative_rmse=0.04)


@pytest.mark.parametrize(
    ("B, dim, T, H, W"),
    [
        # (1, 384, 1, 90, 160),  # decoder.mid_block.resnets.0
        (1, 384, 4, 60, 104),  # decoder.mid_block.resnets.0
    ],
    ids=[
        "mid_block",
    ],
)
@pytest.mark.parametrize("cache_len", [None, 1, 2], ids=["cache_none", "cache_1", "cache_2"])
@pytest.mark.parametrize(
    "mean, std, MIN_PCC, MAX_RMSE",
    [
        (0, 1, 0.999_900, 0.008),
        (0, 0.1, 0.999_900, 0.014),
    ],
    ids=["std=1", "std=0.1"],
)
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32],
    ids=["bf16", "f32"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_mid_block(
    mesh_device, B, dim, T, H, W, cache_len, mean, std, h_axis, w_axis, num_links, dtype, MIN_PCC, MAX_RMSE, request
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanMidBlock as TorchWanMidBlock

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_mid_block", param_id)

    torch.manual_seed(0)
    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32
    torch_dtype = torch.float32
    torch_model = TorchWanMidBlock(
        dim=dim,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanMidBlock(
        dim=dim,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    num_convs = count_convs(tt_model)

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
        torch_feat_cache_golden = golden["torch_feat_cache"]
        torch_cache_tensors = golden.get("torch_cache_tensors")
    else:
        logger.warning("Computing reference results from scratch (wan_mid_block).")
        torch_input_tensor = torch.randn(B, dim, T, H, W, dtype=torch_dtype) * std + mean
        torch_cache_tensors = []
        for i in range(num_convs):
            torch.manual_seed(0)
            if cache_len is not None:
                torch_cache_tensors.append(torch.randn(B, dim, cache_len, H, W, dtype=torch_dtype) * std + mean)
            else:
                torch_cache_tensors.append(None)

    tt_input_tensor, logical_h, _ = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        dtype=tt_input_dtype,
        tile_layout=True,
    )

    torch_feat_cache = []
    tt_feat_cache = []
    torch_feat_idx = [0]
    tt_feat_idx = [0]
    for i in range(num_convs):
        if torch_cache_tensors[i] is not None:
            torch_feat_cache.append(torch_cache_tensors[i])
            tt_cache_tensor, _, _ = torch_to_tt_input(
                torch_cache_tensors[i],
                mesh_device=mesh_device,
                parallel_config=parallel_config,
                h_axis=h_axis,
                w_axis=w_axis,
                dtype=tt_input_dtype,
            )
            tt_feat_cache.append(tt_cache_tensor)
        else:
            torch_feat_cache.append(None)
            tt_feat_cache.append(None)

    if golden is None:
        with torch.no_grad():
            torch_output = torch_model(
                torch_input_tensor,
                feat_cache=torch_feat_cache,
                feat_idx=torch_feat_idx,
            )
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_mid_block",
            param_id,
            {
                "torch_input_tensor": torch_input_tensor,
                "torch_output": torch_output,
                "torch_feat_cache": torch_feat_cache,
                "torch_cache_tensors": torch_cache_tensors,
            },
        )
        torch_feat_cache_golden = torch_feat_cache
    else:
        torch_feat_cache = torch_feat_cache_golden

    tt_output = tt_model(
        tt_input_tensor,
        logical_h,
        feat_cache=tt_feat_cache,
        feat_idx=tt_feat_idx,
    )

    tt_output = ttnn.to_layout(tt_output, ttnn.ROW_MAJOR_LAYOUT)
    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=logical_h
    )

    logger.info(f"checking output")
    assert_quality(torch_output, tt_output_torch, pcc=MIN_PCC, relative_rmse=MAX_RMSE)

    for i in range(len(tt_feat_cache)):
        if tt_feat_cache[i] is None:
            continue
        tt_feat_cache[i] = convert_to_torch_channels_first(
            tt_feat_cache[i], concat_dims, mesh_device, is_channels_last=True, logical_h=logical_h
        )
        logger.info(f"checking feat_cache {i}")
        assert_quality(torch_feat_cache[i], tt_feat_cache[i], pcc=0.999_000, relative_rmse=0.016)


@pytest.mark.parametrize(
    ("B, dim, T, H, W, mode, resample_out_dim"),
    [
        (1, 384, 1, 90, 160, "upsample3d", None),  # decoder.up_blocks.0.upsamplers.0
        (1, 384, 2, 180, 320, "upsample3d", None),  # decoder.up_blocks.1.upsamplers.0
        (1, 192, 4, 360, 640, "upsample2d", None),  # decoder.up_blocks.2.upsamplers.0
        (1, 96, 1, 720, 1280, "downsample2d", None),  # encoder.downsample 1 720p
        (1, 192, 2, 360, 640, "downsample3d", None),  # encoder.downsample 2 720p
        (1, 384, 4, 180, 320, "downsample3d", None),  # encoder.downsample 3 720p
        (1, 96, 1, 480, 832, "downsample2d", None),  # encoder.downsample 1 480p
        (1, 192, 2, 240, 416, "downsample3d", None),  # encoder.downsample 2 480p
        (1, 384, 4, 120, 208, "downsample3d", None),  # encoder.downsample 3 480p
    ],
    ids=[
        "upsample_0",
        "upsample_1",
        "upsample_2",
        "downsample_1_720p",
        "downsample_2_720p",
        "downsample_3_720p",
        "downsample_1_480p",
        "downsample_2_480p",
        "downsample_3_480p",
    ],
)
# cache_len=0: empty cache, first iteration (list of Nones); 1,2: populated from previous passes.
# NOTE: Here we deliberately always test with a cache (i.e. a cache of len=0 is not the same thing
# as cache=None). Even though feat_cache of None is valid in HF's module API, it is never executed
# by HF's end-to-end encoder/decoder, which always pass a list. In fact, in our implementation of
# WanResample, feat_cache=None in the downsample3d branch reproduces the cached path's arithmetic in
# a single pass, so our result there will differ from HF's anyways (HF would do a no-op if
# feat_cache=None).
@pytest.mark.parametrize("cache_len", [0, 1, 2], ids=["cache_0", "cache_1", "cache_2"])
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_resample(
    mesh_device, B, dim, T, H, W, mode, resample_out_dim, cache_len, mean, std, h_axis, w_axis, num_links, request
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample as TorchWanResample

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_resample", param_id)

    torch_dtype = torch.float32
    torch.manual_seed(0)
    torch_model = TorchWanResample(
        dim=dim,
        mode=mode,
        upsample_out_dim=resample_out_dim,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanResample(
        dim=dim,
        mode=mode,
        resample_out_dim=resample_out_dim,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    num_convs = count_convs(tt_model)
    pad_factor_multiplier = (
        2 if "downsample" in mode else 1
    )  # We have to ensure each device have multiple of 2 after shadding and downsampling per downsample layer (2 * 2^num_layers).
    cache_divisor = 2 if "downsample" in mode else 1  # Divisor for cache w,h dimensions.

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
        torch_feat_cache_golden = golden["torch_feat_cache"]
        torch_cache_tensors = golden.get("torch_cache_tensors")
    else:
        logger.warning("Computing reference results from scratch (wan_resample).")
        torch_input_tensor = torch.randn(B, dim, T, H, W, dtype=torch_dtype) * std + mean
        torch_cache_tensors = []
        for i in range(num_convs):
            if cache_len == 0:
                torch_cache_tensors.append(None)
            else:
                torch_cache_tensors.append(
                    torch.randn(B, dim, cache_len, H // cache_divisor, W // cache_divisor, dtype=torch_dtype) * std
                    + mean
                )

    tt_input_tensor, logical_h, _ = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        height_factor_multiplier=pad_factor_multiplier,
    )

    torch_feat_cache = []
    tt_feat_cache = []
    torch_feat_idx = [0]
    tt_feat_idx = [0]
    for i in range(num_convs):
        if torch_cache_tensors[i] is not None:
            torch_feat_cache.append(torch_cache_tensors[i])
            tt_cache_tensor, _, _ = torch_to_tt_input(
                torch_cache_tensors[i],
                mesh_device=mesh_device,
                parallel_config=parallel_config,
                h_axis=h_axis,
                w_axis=w_axis,
            )
            tt_feat_cache.append(tt_cache_tensor)
        else:
            torch_feat_cache.append(None)
            tt_feat_cache.append(None)

    if golden is None:
        with torch.no_grad():
            torch_output = torch_model(
                torch_input_tensor,
                feat_cache=torch_feat_cache,
                feat_idx=torch_feat_idx,
            )
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_resample",
            param_id,
            {
                "torch_input_tensor": torch_input_tensor,
                "torch_output": torch_output,
                "torch_feat_cache": torch_feat_cache,
                "torch_cache_tensors": torch_cache_tensors,
            },
        )
        torch_feat_cache_golden = torch_feat_cache
    else:
        torch_feat_cache = torch_feat_cache_golden

    tt_output, new_logical_h, new_logical_w = tt_model(
        tt_input_tensor,
        logical_h,
        feat_cache=tt_feat_cache,
        feat_idx=tt_feat_idx,
    )

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=new_logical_h
    )

    logger.info(f"checking output")
    logger.info(f"torch_output_shape={torch_output.shape}")
    logger.info(f"tt_output_shape={tt_output_torch.shape}")
    assert_quality(torch_output, tt_output_torch, pcc=0.999_900, relative_rmse=0.008)

    if tt_feat_cache is not None:
        for i in range(len(tt_feat_cache)):
            logger.info(f"checking feat_cache {i}")
            if isinstance(tt_feat_cache[i], str) and tt_feat_cache[i] == "Rep":
                logger.info(f"feat_cache {i} is Rep")
                assert torch_feat_cache[i] == "Rep"
                continue
            if tt_feat_cache[i] is None:
                continue
            tt_feat_cache[i] = ttnn.to_torch(
                tt_feat_cache[i],
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims
                ),
            )
            tt_feat_cache[i] = tt_feat_cache[i][:, :, : torch_feat_cache[i].shape[3], :, :]
            tt_feat_cache[i] = tt_feat_cache[i].permute(0, 4, 1, 2, 3)
            assert_quality(torch_feat_cache[i], tt_feat_cache[i], pcc=0.999_000, relative_rmse=0.016)


@pytest.mark.parametrize(
    ("B, in_dim, out_dim, T, H, W, mode, num_res_blocks"),
    [
        (1, 384, 384, 1, 90, 160, "upsample3d", 2),  # decoder.up_blocks.0
        (1, 192, 384, 2, 180, 320, "upsample3d", 2),  # decoder.up_blocks.1
        (1, 192, 192, 4, 360, 640, "upsample2d", 2),  # decoder.up_blocks.2
        (1, 96, 96, 4, 720, 1280, None, 2),  # decoder.up_blocks.3 on 720p input
        (1, 96, 96, 4, 480, 832, None, 2),  # decoder.up_blocks.3 on 480p input
    ],
    ids=[
        "upblock_0",
        "upblock_1",
        "upblock_2",
        "upblock_3",
        "upblock_3_480p",
    ],
)
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32],
    ids=["bf16", "f32"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_upblock(
    mesh_device, B, in_dim, out_dim, T, H, W, mode, num_res_blocks, mean, std, h_axis, w_axis, num_links, dtype, request
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanUpBlock as TorchWanUpBlock

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_upblock", param_id)

    torch.manual_seed(0)
    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32
    torch_dtype = torch.float32
    torch_model = TorchWanUpBlock(
        in_dim=in_dim,
        out_dim=out_dim,
        num_res_blocks=num_res_blocks,
        upsample_mode=mode,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanUpBlock(
        in_dim=in_dim,
        out_dim=out_dim,
        num_res_blocks=num_res_blocks,
        upsample_mode=mode,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    num_convs = count_convs(tt_model)

    torch_feat_cache = [None for _ in range(num_convs)]
    tt_feat_cache = [None for _ in range(num_convs)]

    # Without TT_DIT_TEST_GOLDEN_CACHE_DIR, save_golden() does nothing, and keeping every iteration's input, output
    # and cloned caches costs about 14 GB of host memory per iteration on upblock_3.
    record_golden = golden is None and golden_path(VAE_COMMIT_HASH_PLACEHOLDER, "wan_upblock", param_id) is not None
    if golden is None:
        logger.warning("Computing reference results from scratch (wan_upblock).")
    golden_iterations = []

    # Run 4 times to get models to create their own caches
    for iter_idx in range(4):
        torch_feat_idx = [0]
        tt_feat_idx = [0]
        logger.info(f"running test iteration {iter_idx}")

        if golden is not None:
            torch_input_tensor = golden["iterations"][iter_idx]["torch_input_tensor"]
            torch_output = golden["iterations"][iter_idx]["torch_output"]
            torch_feat_cache = golden["iterations"][iter_idx]["torch_feat_cache"]
        else:
            torch_input_tensor = torch.randn(B, in_dim, T, H, W, dtype=torch_dtype) * std + mean

        logger.info(f"Torch input shape {torch_input_tensor.shape}")

        tt_input_tensor, logical_h, _ = torch_to_tt_input(
            torch_input_tensor,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=tt_input_dtype,
            tile_layout=True,
        )

        if golden is None:
            logger.info(f"running torch model")
            with torch.no_grad():
                torch_output = torch_model(
                    torch_input_tensor,
                    feat_cache=torch_feat_cache,
                    feat_idx=torch_feat_idx,
                )
            if record_golden:
                golden_iterations.append(
                    {
                        "torch_input_tensor": torch_input_tensor,
                        "torch_output": torch_output,
                        "torch_feat_cache": [t.clone() if isinstance(t, torch.Tensor) else t for t in torch_feat_cache],
                    }
                )

        logger.info(f"torch_output shape {torch_output.shape}")

        logger.info(f"running tt model")
        tt_output, new_logical_h, new_logical_w = tt_model(
            tt_input_tensor,
            logical_h,
            feat_cache=tt_feat_cache,
            feat_idx=tt_feat_idx,
        )

        concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
        tt_output_torch = convert_to_torch_channels_first(
            tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=new_logical_h
        )

        logger.info(f"checking output")
        assert_quality(torch_output, tt_output_torch, pcc=0.999_000, relative_rmse=0.02)

        # Log feat_cache comparison
        logger.info(f"feat_cache lengths: torch={len(torch_feat_cache)}, tt={len(tt_feat_cache)}")
        for i in range(max(len(torch_feat_cache), len(tt_feat_cache))):
            torch_entry = torch_feat_cache[i] if i < len(torch_feat_cache) else "<missing>"
            tt_entry = tt_feat_cache[i] if i < len(tt_feat_cache) else "<missing>"

            if torch_entry is None:
                torch_desc = "None"
            elif isinstance(torch_entry, str):
                torch_desc = f'str("{torch_entry}")'
            elif isinstance(torch_entry, torch.Tensor):
                torch_desc = f"Tensor(shape={list(torch_entry.shape)}, dtype={torch_entry.dtype})"
            else:
                torch_desc = f"{type(torch_entry).__name__}"

            if tt_entry is None:
                tt_desc = "None"
            elif isinstance(tt_entry, str):
                tt_desc = f'str("{tt_entry}")'
            elif hasattr(tt_entry, "shape"):
                tt_desc = f"ttnn.Tensor(shape={list(tt_entry.shape)})"
            else:
                tt_desc = f"{type(tt_entry).__name__}"

            logger.info(f"  feat_cache[{i}]: torch={torch_desc}, tt={tt_desc}")

        for i in range(len(tt_feat_cache)):
            logger.info(f"checking feat_cache {i}")
            if isinstance(tt_feat_cache[i], str) and tt_feat_cache[i] == "Rep":
                logger.info(f"feat_cache {i} is Rep")
                assert torch_feat_cache[i] == "Rep"
                continue
            if tt_feat_cache[i] is None:
                assert torch_feat_cache[i] is None
                continue
            tt_feat_cache_back = ttnn.to_torch(
                tt_feat_cache[i],
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims
                ),
            )
            tt_feat_cache_back = tt_feat_cache_back[:, :, : torch_feat_cache[i].shape[3], :, :]
            tt_feat_cache_back = tt_feat_cache_back.permute(0, 4, 1, 2, 3)
            assert_quality(torch_feat_cache[i], tt_feat_cache_back, pcc=0.999_000, relative_rmse=0.03)

        defrag_feat_cache(tt_feat_cache, mesh_device, concat_dims, h_axis, w_axis, dtype=tt_input_dtype)

    if record_golden:
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_upblock",
            param_id,
            {"iterations": golden_iterations},
        )


@pytest.mark.parametrize(
    ("B, C, T, H, W"),
    [
        (1, 16, 1, 60, 104),  # 480p
        (1, 16, 1, 90, 160),  # 720p
    ],
    ids=[
        "480p",
        "720p",
    ],
)
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "dtype, MIN_PCC, MAX_RMSE",
    [
        (ttnn.DataType.FLOAT32, 0.999_905, 0.014),
        (ttnn.DataType.BFLOAT16, 0.999_410, 0.035),
    ],
    ids=["f32", "bf16"],
)
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    [
        ((2, 4), 0, 1, 1),
        ((2, 4), 1, 0, 1),
        ((1, 8), 0, 1, 1),
        ((1, 4), 1, 0, 1),
        ((4, 8), 0, 1, 4),
        ((4, 32), 0, 1, 2),
    ],
    ids=[
        "2x4h0w1nl1",
        "2x4h1w0nl1",
        "1x8h0w1nl1",
        "1x4h1w0nl1",
        "4x8h0w1nl4",
        "4x32h0w1nl2",
    ],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_decoder3d(
    mesh_device, B, C, T, H, W, mean, std, h_axis, w_axis, num_links, dtype, MIN_PCC, MAX_RMSE, request
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanDecoder3d as TorchWanDecoder3d

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_decoder3d", param_id)

    torch.manual_seed(0)
    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32

    torch_dtype = torch.float32
    base_dim = 96
    z_dim = 16
    dim_mult = [1, 2, 4, 4]
    num_res_blocks = 2
    attn_scales = []
    temperal_downsample = [False, True, True]
    temperal_upsample = temperal_downsample[::-1]
    dropout = 0.0
    out_channels = 3
    is_residual = False

    torch_model = TorchWanDecoder3d(
        dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_upsample=temperal_upsample,
        dropout=dropout,
        out_channels=out_channels,
        is_residual=is_residual,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )

    tt_model = WanDecoder3d(
        dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_upsample=temperal_upsample,
        out_channels=out_channels,
        is_residual=is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    num_convs = count_convs(tt_model)

    torch_feat_cache = [None for _ in range(num_convs)]
    tt_feat_cache = [None for _ in range(num_convs)]

    if golden is None:
        logger.warning("Computing reference results from scratch (wan_decoder3d).")
        golden_iterations = []

    # Run 4 times to get models to create their own caches
    for iter_idx in range(3):
        torch.manual_seed(0)

        torch_feat_idx = [0]
        tt_feat_idx = [0]
        logger.info(f"running test iteration {iter_idx}")

        if golden is not None:
            torch_input_tensor = golden["iterations"][iter_idx]["torch_input_tensor"]
            torch_output = golden["iterations"][iter_idx]["torch_output"]
            torch_feat_cache = golden["iterations"][iter_idx]["torch_feat_cache"]
        else:
            torch_input_tensor = torch.randn(B, C, T, H, W, dtype=torch_dtype) * std + mean

        tt_input_tensor, logical_h, _ = torch_to_tt_input(
            torch_input_tensor,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=tt_input_dtype,
            pad_channels=True,
        )

        if golden is None:
            logger.info(f"running torch model")
            with torch.no_grad():
                torch_output = torch_model(
                    torch_input_tensor,
                    feat_cache=torch_feat_cache,
                    feat_idx=torch_feat_idx,
                )
            logger.info(f"torch output shape: {torch_output.shape}")
            golden_iterations.append(
                {
                    "torch_input_tensor": torch_input_tensor,
                    "torch_output": torch_output,
                    "torch_feat_cache": [t.clone() if isinstance(t, torch.Tensor) else t for t in torch_feat_cache],
                }
            )

        logger.info(f"running tt model")
        tt_output, new_logical_h, new_logical_w = tt_model(
            tt_input_tensor,
            logical_h,
            feat_cache=tt_feat_cache,
            feat_idx=tt_feat_idx,
        )

        concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
        tt_output_torch = convert_to_torch_channels_first(
            tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=new_logical_h
        )

        logger.info(f"checking output")
        assert_quality(torch_output, tt_output_torch, pcc=MIN_PCC, relative_rmse=MAX_RMSE)
        compare_tt_torch_feat_cache(tt_feat_cache, torch_feat_cache, mesh_device, concat_dims, MIN_PCC, MAX_RMSE)
        defrag_feat_cache(tt_feat_cache, mesh_device, concat_dims, h_axis, w_axis, dtype=tt_input_dtype)

    if golden is None:
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_decoder3d",
            param_id,
            {"iterations": golden_iterations},
        )


@pytest.mark.parametrize(
    ("B, C, H, W"),
    [
        (1, 16, 60, 104),  # 480p, 10 frames
        (1, 16, 90, 160),  # 720p, 10 frames
    ],
    ids=[
        "480p",
        "720p",
    ],
)
# @pytest.mark.parametrize("T", [1, 10, 81], ids=["_1f", "10f", "81f"])
@pytest.mark.parametrize("T", [1, 10], ids=["_1f", "10f"])
# @pytest.mark.parametrize("mean, std", [(0, 1), (2, 3), (-2, 3)])
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize("t_chunk_size", [1, 4, None], ids=["chunk_1", "chunk_4", "no_cache_fullT"])
@pytest.mark.parametrize(
    "dtype, MIN_PCC, MAX_RMSE",
    [
        (ttnn.DataType.FLOAT32, 0.999_945, 0.012),
        (ttnn.DataType.BFLOAT16, 0.999_000, 0.046),
    ],
    ids=["f32", "bf16"],
)
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_decoder(
    mesh_device,
    B,
    C,
    T,
    H,
    W,
    mean,
    std,
    h_axis,
    w_axis,
    num_links,
    t_chunk_size,
    dtype,
    MIN_PCC,
    MAX_RMSE,
    request,
):
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    torch.manual_seed(0)
    tt_input_dtype = ttnn.bfloat16 if dtype == ttnn.DataType.BFLOAT16 else ttnn.float32

    ensure_cached(VAE_CHECKPOINT_NAME)
    _, commit_hash = TorchAutoencoderKLWan.load_config(VAE_CHECKPOINT_NAME, subfolder="vae", return_commit_hash=True)
    logger.info(f"Loaded {VAE_CHECKPOINT_NAME} (subfolder=vae) at commit: {commit_hash}")
    param_id = request.node.name
    golden = load_golden(commit_hash, "wan_decoder", param_id)

    torch_dtype = torch.float32
    torch_model = TorchAutoencoderKLWan.from_pretrained(VAE_CHECKPOINT_NAME, subfolder="vae")
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanDecoder(
        base_dim=torch_model.config.base_dim,
        z_dim=torch_model.config.z_dim,
        dim_mult=torch_model.config.dim_mult,
        num_res_blocks=torch_model.config.num_res_blocks,
        attn_scales=torch_model.config.attn_scales,
        temperal_downsample=torch_model.config.temperal_downsample,
        out_channels=torch_model.config.out_channels,
        is_residual=torch_model.config.is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_decoder).")
        torch_input_tensor = torch.randn(B, C, T, H, W, dtype=torch_dtype) * std + mean

    tt_input_tensor, logical_h, logical_w = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        dtype=tt_input_dtype,
        pad_channels=True,
        pad_width=True,
    )

    logger.info(f"running tt model (t_chunk_size={t_chunk_size})")
    start = time.time()
    tt_output, new_logical_h, new_logical_w = tt_model(
        tt_input_tensor, logical_h, t_chunk_size=t_chunk_size, logical_w=logical_w
    )

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=False)
    tt_output_torch = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims),
    )
    logger.info(f"tt time taken: {time.time() - start}")
    logger.info(f"tt output shape: {tt_output_torch.shape}")

    if golden is None:
        logger.info(f"running torch model")
        start = time.time()
        with torch.no_grad():
            torch_output = torch_model.decode(torch_input_tensor, return_dict=False)[0]
        logger.info(f"torch time taken: {time.time() - start}")
        logger.info(f"torch output shape: {torch_output.shape}")
        save_golden(
            commit_hash,
            "wan_decoder",
            param_id,
            {"torch_input_tensor": torch_input_tensor, "torch_output": torch_output},
        )

    logger.info(f"checking output")
    tt_output_torch = trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w)
    assert_quality(torch_output, tt_output_torch, pcc=MIN_PCC, relative_rmse=MAX_RMSE)


@pytest.mark.parametrize(
    "B, C, T, H, W, height, width, t_chunk_size, cached",
    [
        (1, 16, 7, 60, 104, 480, 832, 7, True),
        (1, 16, 21, 90, 160, 720, 1280, 21, False),
    ],
    ids=["480p_t7_cached", "720p_t21_fullT"],
)
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    [
        ((2, 4), 0, 1, 1),
        ((4, 8), 0, 1, 2),
    ],
    ids=["2x4h0w1nl1", "4x8h0w1nl2"],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_decoder_production_blocking(
    mesh_device,
    B,
    C,
    T,
    H,
    W,
    height,
    width,
    t_chunk_size,
    cached,
    h_axis,
    w_axis,
    num_links,
    request,
):
    """Verify that the VAE decoder runs end-to-end with production blocking configs.

    Uses the exact (height, width, t_chunk_size) values
    from the pipeline so that WanDecoder -> compute_decoder_dims -> _BLOCKINGS
    exercises the optimized per-layer blocking table rather than the fallback.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_decoder_production_blocking", param_id)

    torch.manual_seed(0)
    dtype = ttnn.DataType.BFLOAT16
    MIN_PCC = 0.999_000
    MAX_RMSE = 0.046

    torch_dtype = torch.float32
    base_dim = 96
    z_dim = 16
    dim_mult = [1, 2, 4, 4]
    num_res_blocks = 2
    attn_scales = []
    temperal_downsample = [False, True, True]
    out_channels = 3
    is_residual = False

    torch_model = TorchAutoencoderKLWan(
        base_dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        dropout=0.0,
        out_channels=out_channels,
        is_residual=is_residual,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanDecoder(
        base_dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        out_channels=out_channels,
        is_residual=is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
        height=height,
        width=width,
        t_chunk_size=t_chunk_size,
        cached=cached,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_decoder_production_blocking).")
        torch_input_tensor = torch.randn(B, C, T, H, W, dtype=torch_dtype)

    tt_input_tensor, logical_h, logical_w = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        pad_channels=True,
        pad_width=True,
    )

    logger.info(f"running tt model with production blocking (t_chunk_size={t_chunk_size})")
    start = time.time()
    tt_output, new_logical_h, new_logical_w = tt_model(
        tt_input_tensor, logical_h, t_chunk_size=t_chunk_size, logical_w=logical_w
    )

    tt_output_torch = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims={h_axis: 3, w_axis: 4}
        ),
    )
    logger.info(f"tt time taken: {time.time() - start}")
    logger.info(f"tt output shape: {tt_output_torch.shape}")

    if golden is None:
        logger.info("running torch model")
        start = time.time()
        with torch.no_grad():
            torch_output = torch_model.decode(torch_input_tensor, return_dict=False)[0]
        logger.info(f"torch time taken: {time.time() - start}")
        logger.info(f"torch output shape: {torch_output.shape}")
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_decoder_production_blocking",
            param_id,
            {"torch_input_tensor": torch_input_tensor, "torch_output": torch_output},
        )

    logger.info("checking output")
    tt_output_torch = trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w)
    assert_quality(torch_output, tt_output_torch, pcc=MIN_PCC, relative_rmse=MAX_RMSE)


@pytest.mark.parametrize(
    "B, C, T, height, width, encoder_t_chunk_size",
    [
        (1, 3, 33, 720, 1280, 33),
        (1, 3, 33, 720, 1280, 16),
    ],
    ids=["720p_t33_fullT", "720p_t33_chunked16"],
)
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    [
        ((4, 8), 0, 1, 2),
    ],
    ids=["4x8h0w1nl2"],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_encoder_production_blocking(
    mesh_device,
    B,
    C,
    T,
    height,
    width,
    encoder_t_chunk_size,
    h_axis,
    w_axis,
    num_links,
    request,
):
    """Verify that the VAE encoder runs end-to-end with production blocking configs.

    Uses the exact (height, width, encoder_t_chunk_size) values from the I2V
    pipeline so that WanEncoder -> compute_encoder_dims -> _BLOCKINGS exercises
    the optimized per-layer blocking table rather than the fallback.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_encoder_production_blocking", param_id)

    torch.manual_seed(0)
    MIN_PCC = 0.993
    MAX_RMSE = 0.12

    torch_dtype = torch.float32
    base_dim = 96
    z_dim = 16
    dim_mult = [1, 2, 4, 4]
    num_res_blocks = 2
    attn_scales = []
    temperal_downsample = [False, True, True]
    in_channels = out_channels = 3
    is_residual = False

    torch_model = TorchAutoencoderKLWan(
        base_dim=base_dim,
        in_channels=in_channels,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        dropout=0.0,
        out_channels=out_channels,
        is_residual=is_residual,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )

    # Forward-mode controls chunking; constructor encoder_t_chunk_size
    # selects which blocking table entries compute_encoder_dims will hit.
    forward_chunk = None if encoder_t_chunk_size == T else encoder_t_chunk_size

    tt_model = WanEncoder(
        base_dim=base_dim,
        in_channels=in_channels,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        is_residual=is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=ttnn.bfloat16,
        height=height,
        width=width,
        encoder_t_chunk_size=encoder_t_chunk_size,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_encoder_production_blocking).")
        torch_input_tensor = torch.randn(B, C, T, height, width, dtype=torch_dtype)

    tt_input_tensor, logical_h, logical_w = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        pad_channels=True,
        pad_width=True,
        height_factor_multiplier=8,
        width_factor_multiplier=8,
    )

    logger.info(f"running tt encoder (encoder_t_chunk_size={encoder_t_chunk_size}, forward_chunk={forward_chunk})")
    start = time.time()
    tt_output, new_logical_h, new_logical_w = tt_model(
        tt_input_tensor, logical_h, encoder_t_chunk_size=forward_chunk, logical_w=logical_w
    )
    logger.info(f"tt time taken: {time.time() - start}")

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=False)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=False, logical_h=new_logical_h
    )
    logger.info(f"tt output shape: {tt_output_torch.shape}")

    if golden is None:
        logger.info("running torch model")
        start = time.time()
        with torch.no_grad():
            torch_output = torch_model.encode(torch_input_tensor, return_dict=False)[0].mode()
        logger.info(f"torch time taken: {time.time() - start}")
        logger.info(f"torch output shape: {torch_output.shape}")
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_encoder_production_blocking",
            param_id,
            {"torch_input_tensor": torch_input_tensor, "torch_output": torch_output},
        )

    logger.info("checking output")
    tt_output_torch = trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w)
    assert_quality(torch_output, tt_output_torch, pcc=MIN_PCC, relative_rmse=MAX_RMSE)


@pytest.mark.parametrize(
    ("B, C, H, W"),
    [
        (1, 16, 60, 104),  # 480p
        # (1, 16, 90, 160),  # 720p
    ],
    # ids=["480p", "720p"],
    ids=["480p"],
)
# @pytest.mark.parametrize("T", [5, 21, 32], ids=["5f", "21f", "32f"])
@pytest.mark.parametrize("T", [5, 10], ids=["5f", "10f"])
@pytest.mark.parametrize(
    "dtype",
    [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32],
    ids=["bf16", "f32"],
)
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    [
        ((2, 4), 0, 1, 1),
        ((4, 8), 0, 1, 2),
    ],
    ids=[
        "2x4h0w1nl1",
        "4x8h0w1nl2",
    ],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_decoder_chunked_consistency(
    mesh_device,
    B,
    C,
    T,
    H,
    W,
    h_axis,
    w_axis,
    num_links,
    dtype,
):
    """
    Verify that VAE decoding with t_chunk_size=(2, 4, 8, 16, T) produces the same output as with t_chunk_size=1
    """
    # Currently broken on Wormhole; skip until fixed.
    # Tracking issue: https://github.com/tenstorrent/tt-metal/issues/49418
    if not ttnn.device.is_blackhole():
        pytest.skip("Chunked consistency test is broken on Wormhole (see #49418)")

    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    torch.manual_seed(0)

    base_dim = 96
    z_dim = 16
    dim_mult = [1, 2, 4, 4]
    num_res_blocks = 2
    attn_scales = []
    temperal_downsample = [False, True, True]
    out_channels = 3

    torch_model = TorchAutoencoderKLWan(
        base_dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        dropout=0.0,
        out_channels=out_channels,
        is_residual=False,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanDecoder(
        base_dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        out_channels=out_channels,
        is_residual=False,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=dtype,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    # Prepare input
    torch_input = torch.randn(B, C, T, H, W, dtype=torch.float32)
    tt_input_host = torch_input.permute(0, 2, 3, 4, 1)
    tt_input_host = conv_pad_in_channels(tt_input_host)
    tt_input_host, logical_h = conv_pad_height(tt_input_host, parallel_config.height_parallel.factor)
    tt_input_host, logical_w = conv_pad_width(tt_input_host, parallel_config.width_parallel.factor)

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=False)

    def run_decoder(t_chunk_size):
        tt_input_tensor = typed_tensor_2dshard(
            tt_input_host,
            mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            shard_mapping={h_axis: 2, w_axis: 3},
            dtype=ttnn.float32 if dtype == ttnn.DataType.FLOAT32 else ttnn.bfloat16,
        )
        tt_output, new_logical_h, new_logical_w = tt_model(
            tt_input_tensor, logical_h, t_chunk_size=t_chunk_size, logical_w=logical_w
        )
        return ttnn.to_torch(
            tt_output,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims),
        )

    # Run baseline: per-frame cached decode
    logger.info("Running baseline (t_chunk_size=1)")
    baseline = run_decoder(t_chunk_size=1)
    logger.info(f"Baseline output shape: {baseline.shape}")

    # Compare each chunk size against the baseline
    for t_chunk_size in [2, 4, 8, 16, T]:
        if t_chunk_size > T:
            continue
        logger.info(f"Running t_chunk_size={t_chunk_size} (T={T})")
        chunked = run_decoder(t_chunk_size=t_chunk_size)
        logger.info(f"  chunked output shape: {chunked.shape}")

        assert baseline.shape == chunked.shape, (
            f"Shape mismatch for t_chunk_size={t_chunk_size}: " f"baseline {baseline.shape} vs chunked {chunked.shape}"
        )
        diff = (baseline - chunked).abs()
        try:
            torch.testing.assert_close(baseline, chunked, rtol=1e-3, atol=1e-3)
        except AssertionError as exc:
            logger.error(
                f"  t_chunk_size={t_chunk_size} MISMATCH: "
                f"max_abs_diff={diff.max().item()}, "
                f"mean_abs_diff={diff.mean().item()}, "
                f"num_outside_atol={(diff > 1e-3).sum().item()}/{diff.numel()}"
            )
            raise AssertionError(
                f"Mismatch for t_chunk_size={t_chunk_size}: "
                f"max_abs_diff={diff.max().item()}, "
                f"mean_abs_diff={diff.mean().item()}"
            ) from exc
        logger.info(f"  t_chunk_size={t_chunk_size} PASSED (within tolerance)")


@pytest.mark.parametrize(
    ("B, C, T, H, W"),
    [
        (1, 3, 4, 480, 832),  # 480p
        (1, 3, 4, 720, 1280),  # 720p
    ],
    ids=[
        "480p",
        "720p",
    ],
)
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    [
        ((2, 4), 0, 1, 1),
        ((1, 8), 0, 1, 1),
        ((1, 4), 1, 0, 1),
        ((4, 8), 0, 1, 4),
    ],
    ids=[
        "2x4h0w1nl1",
        "1x8h0w1nl1",
        "1x4h1w0nl1",
        "4x8h0w1nl4",
    ],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_encoder3d(mesh_device, B, C, T, H, W, mean, std, h_axis, w_axis, num_links, request):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanEncoder3d as TorchWanEncoder3D

    param_id = request.node.name
    golden = load_golden(VAE_COMMIT_HASH_PLACEHOLDER, "wan_encoder3d", param_id)

    in_channels = C
    torch_dtype = torch.float32
    base_dim = 96
    z_dim = 16
    dim_mult = [1, 2, 4, 4]
    num_res_blocks = 2
    attn_scales = []
    temperal_downsample = [True, True, False]
    is_residual = False
    out_channels = z_dim

    MIN_PCC = 0.99 if tuple(mesh_device.shape)[h_axis] == 4 else 0.997
    MAX_RMSE = 0.12 if tuple(mesh_device.shape)[h_axis] == 4 else 0.08

    torch.manual_seed(0)
    torch_model = TorchWanEncoder3D(
        in_channels=in_channels,
        dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        is_residual=is_residual,
    )
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )

    tt_model = WanEncoder3D(
        in_channels=in_channels,
        dim=base_dim,
        z_dim=z_dim,
        dim_mult=dim_mult,
        num_res_blocks=num_res_blocks,
        attn_scales=attn_scales,
        temperal_downsample=temperal_downsample,
        is_residual=is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=ttnn.bfloat16,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    num_convs = count_convs(tt_model)

    torch_feat_cache = [None for _ in range(num_convs)]
    tt_feat_cache = [None for _ in range(num_convs)]

    if golden is None:
        logger.warning("Computing reference results from scratch (wan_encoder3d).")
        golden_iterations = []

    # Run 4 times to get models to create their own caches
    for iter_idx in range(3):
        torch_feat_idx = [0]
        tt_feat_idx = [0]
        logger.info(f"running test iteration {iter_idx}")

        if golden is not None:
            torch_input_tensor = golden["iterations"][iter_idx]["torch_input_tensor"]
            torch_output = golden["iterations"][iter_idx]["torch_output"]
            torch_feat_cache = golden["iterations"][iter_idx]["torch_feat_cache"]
        else:
            torch_input_tensor = torch.randn(B, C, (1 if iter_idx == 0 else T), H, W, dtype=torch_dtype) * std + mean

        tt_input_tensor, logical_h, _ = torch_to_tt_input(
            torch_input_tensor,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            pad_channels=True,
            height_factor_multiplier=8,
        )

        if golden is None:
            logger.info(f"running torch model")
            with torch.no_grad():
                torch_output = torch_model(
                    torch_input_tensor,
                    feat_cache=torch_feat_cache,
                    feat_idx=torch_feat_idx,
                )
            logger.info(f"torch output shape: {torch_output.shape}")
            golden_iterations.append(
                {
                    "torch_input_tensor": torch_input_tensor,
                    "torch_output": torch_output,
                    "torch_feat_cache": [t.clone() if isinstance(t, torch.Tensor) else t for t in torch_feat_cache],
                }
            )

        logger.info(f"running tt model")
        tt_output, new_logical_h, new_logical_w = tt_model(
            tt_input_tensor,
            logical_h,
            feat_cache=tt_feat_cache,
            feat_idx=tt_feat_idx,
        )

        concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
        tt_output_torch = convert_to_torch_channels_first(
            tt_output, concat_dims, mesh_device, is_channels_last=True, logical_h=new_logical_h
        )

        logger.info(f"checking output")
        assert_quality(torch_output, tt_output_torch, pcc=MIN_PCC, relative_rmse=MAX_RMSE)
        compare_tt_torch_feat_cache(tt_feat_cache, torch_feat_cache, mesh_device, concat_dims, MIN_PCC, MAX_RMSE)
        defrag_feat_cache(tt_feat_cache, mesh_device, concat_dims, h_axis, w_axis)

    if golden is None:
        save_golden(
            VAE_COMMIT_HASH_PLACEHOLDER,
            "wan_encoder3d",
            param_id,
            {"iterations": golden_iterations},
        )


@pytest.mark.parametrize(
    ("B, C, H, W"),
    [
        (1, 3, 480, 832),  # 480p, 10 frames
        (1, 3, 720, 1280),  # 720p, 10 frames
    ],
    ids=[
        "480p",
        "720p",
    ],
)
# @pytest.mark.parametrize("T", [1, 10, 81], ids=["_1f", "10f", "81f"]) # This is not feasible, the 81f takes 4 hours on wormhole
@pytest.mark.parametrize("T", [1, 10], ids=["_1f", "10f"])
# @pytest.mark.parametrize("mean, std", [(0, 1), (2, 3), (-2, 3)])
@pytest.mark.parametrize("mean, std", [(0, 1)])
@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links", MESH_CONFIGS_WITH_LINKS, ids=MESH_CONFIG_IDS, indirect=["mesh_device"]
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
def test_wan_encoder(mesh_device, B, C, T, H, W, mean, std, h_axis, w_axis, num_links, request):
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    torch.manual_seed(0)
    ensure_cached(VAE_CHECKPOINT_NAME)
    _, commit_hash = TorchAutoencoderKLWan.load_config(VAE_CHECKPOINT_NAME, subfolder="vae", return_commit_hash=True)
    logger.info(f"Loaded {VAE_CHECKPOINT_NAME} (subfolder=vae) at commit: {commit_hash}")
    param_id = request.node.name
    golden = load_golden(commit_hash, "wan_encoder", param_id)

    torch_dtype = torch.float32
    torch_model = TorchAutoencoderKLWan.from_pretrained(VAE_CHECKPOINT_NAME, subfolder="vae")
    torch_model.eval()

    skip_if_unsupported_num_links(mesh_device, num_links)
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanEncoder(
        base_dim=torch_model.config.base_dim,
        in_channels=torch_model.config.in_channels,
        z_dim=torch_model.config.z_dim,
        dim_mult=torch_model.config.dim_mult,
        num_res_blocks=torch_model.config.num_res_blocks,
        attn_scales=torch_model.config.attn_scales,
        temperal_downsample=torch_model.config.temperal_downsample,
        is_residual=torch_model.config.is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=ttnn.bfloat16,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    if golden is not None:
        torch_input_tensor = golden["torch_input_tensor"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch (wan_encoder).")
        torch_input_tensor = torch.randn(B, C, T, H, W, dtype=torch_dtype) * std + mean

    tt_input_tensor, logical_h, logical_w = torch_to_tt_input(
        torch_input_tensor,
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        h_axis=h_axis,
        w_axis=w_axis,
        pad_channels=True,
        pad_width=True,
        height_factor_multiplier=8,
        width_factor_multiplier=8,
    )

    logger.info(f"running tt model")
    start = time.time()
    tt_output, new_logical_h, new_logical_w = tt_model(
        tt_input_tensor,
        logical_h,
        logical_w=logical_w,
    )

    concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=False)
    tt_output_torch = convert_to_torch_channels_first(
        tt_output, concat_dims, mesh_device, is_channels_last=False, logical_h=new_logical_h
    )

    logger.info(f"tt time taken: {time.time() - start}")
    logger.info(f"tt output shape: {tt_output_torch.shape}")

    if golden is None:
        logger.info(f"running torch model")
        start = time.time()
        with torch.no_grad():
            torch_output = torch_model.encode(
                torch_input_tensor,
                return_dict=False,
            )[0].mode()
        logger.info(f"torch time taken: {time.time() - start}")
        logger.info(f"torch output shape: {torch_output.shape}")
        save_golden(
            commit_hash,
            "wan_encoder",
            param_id,
            {"torch_input_tensor": torch_input_tensor, "torch_output": torch_output},
        )

    logger.info(f"checking output")
    tt_output_torch = trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w)
    assert_quality(torch_output, tt_output_torch, pcc=0.995_000, relative_rmse=0.1)


@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    # 2x4h0w1 splits the width over 4 devices, so 624x624 needs width padding.
    [((2, 4), 1, 0, 1), ((2, 4), 0, 1, 1), ((2, 2), 1, 0, 1)],
    ids=["2x4h1w0nl1", "2x4h0w1nl1", "2x2h1w0nl1"],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
@pytest.mark.parametrize("t_chunk_size", [1, 2, 3], ids=["chunk_1", "chunk_2", "chunk_3"])
def test_wan_decoder_runtime_shape(mesh_device, h_axis, w_axis, num_links, t_chunk_size):
    """Checks that with runtime_shape the chunked decoder matches diffusers, at latent sizes whose tokens
    split evenly over the mesh and at sizes that need padding, and that later sizes build no programs.
    The frame counts reach the ops only at run time, but the causal padding a conv adds in front of its
    frames depends on how many frames the cache holds: none for frame 0, which runs alone, fewer than the
    kernel needs for the chunk after it, and enough from the third chunk on. So the first size has 5
    frames, which gives every chunk size up to 3 a third chunk, and the second warms a cached chunk of one
    frame, which takes other ops than a longer one. Later sizes must add nothing, including the 4-frame
    case, whose last chunk at chunk 2 is a single frame after a full cache. The input is converted to
    bfloat16 on the host, as a device conversion would build programs per size."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    ensure_cached(VAE_CHECKPOINT_NAME)
    torch_model = TorchAutoencoderKLWan.from_pretrained(VAE_CHECKPOINT_NAME, subfolder="vae")
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanDecoder(
        base_dim=torch_model.config.base_dim,
        z_dim=torch_model.config.z_dim,
        dim_mult=torch_model.config.dim_mult,
        num_res_blocks=torch_model.config.num_res_blocks,
        attn_scales=torch_model.config.attn_scales,
        temperal_downsample=torch_model.config.temperal_downsample,
        out_channels=torch_model.config.out_channels,
        is_residual=torch_model.config.is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=ttnn.DataType.BFLOAT16,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())
    set_runtime_shape(tt_model, True)

    # (T, H, W) of the latents for 480x832, 544x960 and 624x624. The 78 latent rows of 624x624 need
    # padding with a height factor of 4.
    entries = []
    for T, H, W in [(5, 60, 104), (2, 68, 120), (3, 78, 78), (2, 78, 78), (4, 60, 104)]:
        torch.manual_seed(0)
        torch_input = torch.randn(1, 16, T, H, W).bfloat16()
        tt_input, logical_h, logical_w = torch_to_tt_input(
            torch_input,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=ttnn.bfloat16,
            pad_channels=True,
            pad_width=True,
        )
        concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
        composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims)
        chunks = []
        for tt_chunk, new_logical_h, new_logical_w in tt_model.forward_chunks(
            tt_input, logical_h, t_chunk_size=t_chunk_size, logical_w=logical_w
        ):
            chunks.append(ttnn.to_torch(tt_chunk, mesh_composer=composer))
        tt_output_torch = torch.cat(chunks, dim=1).permute(0, 4, 1, 2, 3).float()
        entries.append(mesh_device.num_program_cache_entries())
        with torch.no_grad():
            torch_output = torch_model.decode(torch_input.float(), return_dict=False)[0]
        tt_output_torch = trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w)
        logger.info(f"latents {T}x{H}x{W}: {entries[-1]} programs")
        assert_quality(torch_output, tt_output_torch, pcc=0.999, relative_rmse=0.046)
    assert entries[2:] == entries[1:2] * (len(entries) - 2), f"program cache entries after each size: {entries}"


@pytest.mark.parametrize(
    "mesh_device, h_axis, w_axis, num_links",
    # 2x4h0w1 splits the width over 4 devices, so 624x624 needs width padding.
    [((2, 4), 1, 0, 1), ((2, 4), 0, 1, 1), ((2, 2), 1, 0, 1)],
    ids=["2x4h1w0nl1", "2x4h0w1nl1", "2x2h1w0nl1"],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "require_exact_physical_num_devices": True}],
    ids=["line"],
    indirect=True,
)
@pytest.mark.parametrize("encoder_t_chunk_size", [4, None], ids=["chunk_4", "full_t"])
def test_wan_encoder_runtime_shape(mesh_device, h_axis, w_axis, num_links, encoder_t_chunk_size):
    """Checks that with runtime_shape the chunked encoder matches diffusers, at video sizes whose rows
    split evenly over the mesh and at sizes that need padding, and that sizes after the first build no
    programs. The input is converted to bfloat16 on the host, as a device conversion would build
    programs per size."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan as TorchAutoencoderKLWan

    ensure_cached(VAE_CHECKPOINT_NAME)
    torch_model = TorchAutoencoderKLWan.from_pretrained(VAE_CHECKPOINT_NAME, subfolder="vae")
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=num_links)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[h_axis], mesh_axis=h_axis),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[w_axis], mesh_axis=w_axis),
    )
    tt_model = WanEncoder(
        base_dim=torch_model.config.base_dim,
        in_channels=torch_model.config.in_channels,
        z_dim=torch_model.config.z_dim,
        dim_mult=torch_model.config.dim_mult,
        num_res_blocks=torch_model.config.num_res_blocks,
        attn_scales=torch_model.config.attn_scales,
        temperal_downsample=torch_model.config.temperal_downsample,
        is_residual=torch_model.config.is_residual,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        dtype=ttnn.bfloat16,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())
    set_runtime_shape(tt_model, True)

    # (T, H, W) of the videos 480x832, 544x960 and 624x624. The 624 rows of 624x624 need padding with
    # a height factor of 4.
    entries = []
    for T, H, W in [(5, 480, 832), (5, 544, 960), (5, 624, 624)]:
        torch.manual_seed(0)
        torch_input = torch.randn(1, 3, T, H, W).bfloat16()
        tt_input, logical_h, logical_w = torch_to_tt_input(
            torch_input,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            h_axis=h_axis,
            w_axis=w_axis,
            dtype=ttnn.bfloat16,
            pad_channels=True,
            pad_width=True,
            height_factor_multiplier=8,
            width_factor_multiplier=8,
        )
        tt_output, new_logical_h, new_logical_w = tt_model(
            tt_input, logical_h, logical_w=logical_w, encoder_t_chunk_size=encoder_t_chunk_size
        )
        concat_dims = get_concat_dims(h_axis, w_axis, is_channels_last=True)
        composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=concat_dims)
        tt_output_torch = ttnn.to_torch(tt_output, mesh_composer=composer).permute(0, 4, 1, 2, 3).float()
        entries.append(mesh_device.num_program_cache_entries())
        with torch.no_grad():
            torch_output = torch_model.encode(torch_input.float(), return_dict=False)[0].mode()
        tt_output_torch = trim_tensors_with_warnings(tt_output_torch, torch_output, new_logical_h, new_logical_w)
        logger.info(f"video {T}x{H}x{W}: {entries[-1]} programs")
        assert_quality(torch_output, tt_output_torch, pcc=0.999, relative_rmse=0.05)
    assert entries[1:] == entries[:1] * (len(entries) - 1), f"program cache entries after each size: {entries}"
