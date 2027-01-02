# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import time

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.wan2_2.block_io import (
    LAYOUTS,
    MeshLayout,
    block_inputs_to_device,
    block_kwargs,
    gather_block_output,
    load_torch_transformer,
    random_block_inputs,
    torch_block_reference,
)
from ....models.transformers.wan2_2.transformer_wan import WanTransformer3DModel, WanTransformerBlock
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....utils.check import assert_quality
from ....utils.golden import load_golden, save_golden
from ....utils.tensor import bf16_tensor, float32_tensor, from_torch, local_device_to_torch
from ....utils.test import skip_if_unsupported_num_links

# ---------------------------------------------------------------------------
# Wan2.2-T2V-14B model configuration
# ---------------------------------------------------------------------------
CHECKPOINT_NAME = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
DIM = 5120
FFN_DIM = 13824
NUM_HEADS = 40
HEAD_DIM = DIM // NUM_HEADS
IN_CHANNELS = 16
OUT_CHANNELS = 16
TEXT_DIM = 4096
FREQ_DIM = 256
NUM_LAYERS = 40
PATCH_SIZE = (1, 2, 2)
CROSS_ATTN_NORM = True
EPS = 1e-6
ROPE_MAX_SEQ_LEN = 1024


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_model_and_golden(test_name, param_id):
    """Resolve and log the model commit hash, retrieve cached golden data, and load the model.

    Returns ``(commit_hash, golden, torch_model)`` where ``golden`` is None if no cached
    golden data exists for this commit/test/param.
    """
    torch_model, commit_hash = load_torch_transformer(CHECKPOINT_NAME)
    golden = load_golden(commit_hash, test_name, param_id)
    return commit_hash, golden, torch_model


def _register_block_hooks(model):
    """Register forward hooks on each transformer block to log when it is called."""
    hooks = []
    logger.info(type(model))
    for idx, block in enumerate(model.blocks):

        def _make_hook(block_idx):
            def hook(module, input, output):
                logger.info(f"Torch transformer block {block_idx} called")

            return hook

        hooks.append(block.register_forward_hook(_make_hook(idx)))
    return hooks


def _make_parallel_config(mesh_device, sp_axis, tp_axis):
    return DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tuple(mesh_device.shape)[tp_axis]),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=tuple(mesh_device.shape)[sp_axis]),
        cfg_parallel=None,
    )


def _make_ccl_manager(mesh_device, num_links, topology):
    return CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)


def _make_wan_transformer(*, mesh_device, ccl_manager, parallel_config, is_fsdp, num_layers=NUM_LAYERS):
    return WanTransformer3DModel(
        patch_size=PATCH_SIZE,
        num_heads=NUM_HEADS,
        dim=DIM,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        text_dim=TEXT_DIM,
        freq_dim=FREQ_DIM,
        ffn_dim=FFN_DIM,
        num_layers=num_layers,
        cross_attn_norm=CROSS_ATTN_NORM,
        eps=EPS,
        rope_max_seq_len=ROPE_MAX_SEQ_LEN,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def _mesh_params(*layout_ids: str) -> list:
    """pytest rows for the layouts in models/transformers/wan2_2/block_io.py, with their ids (CI selects by them)."""

    def row(layout: MeshLayout):
        return pytest.param(
            layout.mesh_shape,
            layout.sp_axis,
            layout.tp_axis,
            layout.num_links,
            layout.device_params(),
            layout.topology,
            layout.is_fsdp,
            id=layout.id,
        )

    return [row(LAYOUTS[layout_id]) for layout_id in layout_ids]


COMMON_MESH_PARAMS = _mesh_params(
    "2x2sp0tp1nl2_line_is_fsdp0",
    "2x4sp0tp1nl1_line_is_fsdp1",
    "2x4sp1tp0nl1_line_is_fsdp1",
    "4x8sp1tp0nl4_ring_is_fsdp1",  # WH (ring) on 4x8
    "4x8sp1tp0nl2_ring_is_fsdp0",  # BH (ring) on 4x8
)


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    COMMON_MESH_PARAMS + _mesh_params("4x8sp1tp0nl2_line_is_fsdp0", "4x32sp1tp0nl2_ring_is_fsdp0"),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("B", "T", "H", "W", "prompt_seq_len"),
    [
        pytest.param(1, 31, 40, 80, 512, id="5b-720p"),
        pytest.param(1, 21, 60, 104, 512, id="14b-480p"),
        pytest.param(1, 21, 90, 160, 512, id="14b-720p"),
    ],
)
def test_wan_transformer_block(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    B: int,
    T: int,
    H: int,
    W: int,
    prompt_seq_len: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
    request,
) -> None:
    MIN_PCC = 0.999_500
    MAX_RMSE = 0.032

    skip_if_unsupported_num_links(mesh_device, num_links)

    parallel_config = _make_parallel_config(mesh_device, sp_axis, tp_axis)
    ccl_manager = _make_ccl_manager(mesh_device, num_links, topology)

    # The torch reference is cached in the golden cache (TT_DIT_TEST_GOLDEN_CACHE_DIR) under the shape and
    # seed, not this mesh, so every mesh shares one entry; unset, it is computed inline.
    parent_torch_model, commit_hash = load_torch_transformer(CHECKPOINT_NAME)
    hooks = _register_block_hooks(parent_torch_model)
    torch_model = parent_torch_model.blocks[0]
    torch_model.eval()
    inputs = random_block_inputs(parent_torch_model.config, B=B, T=T, H=H, W=W, prompt_seq_len=prompt_seq_len)
    torch_spatial_out = torch_block_reference(torch_model, inputs, commit_hash=commit_hash, block_index=0)
    state_dict = torch_model.state_dict()
    config = parent_torch_model.config

    for h in hooks:
        h.remove()
    del parent_torch_model, torch_model

    # Create TT model
    tt_model = WanTransformerBlock(
        **block_kwargs(config),
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
    )
    logger.info(f"Loading TT model from torch state dict...")
    start = time.time()
    tt_model.load_torch_state_dict(state_dict)
    end = time.time()
    logger.info(f"Time taken to load state dict: {end - start} seconds")

    tt_inputs = block_inputs_to_device(inputs, mesh_device, sp_axis=sp_axis, tp_axis=tp_axis)
    logger.info(f"Running TT model with spatial shape {tt_inputs['spatial_1BND'].shape}")
    tt_spatial_out = tt_model(**tt_inputs)
    tt_spatial_out = gather_block_output(tt_spatial_out, mesh_device, sp_axis=sp_axis, tp_axis=tp_axis, n=inputs.n)

    assert_quality(torch_spatial_out, tt_spatial_out, pcc=MIN_PCC, relative_rmse=MAX_RMSE)


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    COMMON_MESH_PARAMS + _mesh_params("4x8sp1tp0nl2_line_is_fsdp0"),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("B", "T", "H", "W", "prompt_seq_len"),
    [
        pytest.param(1, 8, 40, 50, 118, id="short_seq"),
        pytest.param(1, 31, 40, 80, 118, id="5b-720p"),
        pytest.param(1, 21, 60, 104, 118, id="14b-480p"),
        pytest.param(1, 21, 90, 160, 118, id="14b-720p"),
    ],
)
def test_wan_transformer_model(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    B: int,
    T: int,
    H: int,
    W: int,
    prompt_seq_len: int,
    topology: ttnn.Topology,
    is_fsdp: bool,
    reset_seeds,
    request,
) -> None:
    MIN_PCC = 0.992_000
    MAX_RMSE = 0.15
    num_layers = 1

    skip_if_unsupported_num_links(mesh_device, num_links)

    parallel_config = _make_parallel_config(mesh_device, sp_axis, tp_axis)
    ccl_manager = _make_ccl_manager(mesh_device, num_links, topology)

    param_id = request.node.name
    commit_hash, golden, torch_model = _load_model_and_golden("wan_transformer_model", param_id)

    # Truncate to 1 layer
    torch_model.blocks = torch.nn.ModuleList([torch_model.blocks[0]])
    torch_model.eval()
    hooks = _register_block_hooks(torch_model)
    state_dict = torch_model.state_dict()

    if golden is not None:
        spatial_input = golden["spatial_input"]
        prompt_input = golden["prompt_input"]
        timestep_input = golden["timestep_input"]
        torch_spatial_out = golden["torch_spatial_out"]
    else:
        logger.warning("Computing reference results from scratch; this will be VERY SLOW.")
        # Generate inputs with fixed seed
        torch.manual_seed(0)
        spatial_input = torch.randn((B, IN_CHANNELS, T, H, W), dtype=torch.float32)
        prompt_input = torch.randn((B, prompt_seq_len, TEXT_DIM), dtype=torch.float32)
        timestep_input = torch.randint(0, 1000, (B,), dtype=torch.float32)

        logger.info(f"Running torch model with spatial shape {spatial_input.shape}, prompt shape {prompt_input.shape}")
        with torch.no_grad():
            torch_spatial_out = torch_model(
                hidden_states=spatial_input,
                encoder_hidden_states=prompt_input,
                timestep=timestep_input,
                return_dict=False,
            )
        torch_spatial_out = torch_spatial_out[0]
        for h in hooks:
            h.remove()
        del torch_model

        save_golden(
            commit_hash,
            "wan_transformer_model",
            param_id,
            {
                "spatial_input": spatial_input,
                "prompt_input": prompt_input,
                "timestep_input": timestep_input,
                "torch_spatial_out": torch_spatial_out,
            },
        )

    tt_prompt = bf16_tensor(prompt_input.unsqueeze(0), device=mesh_device)

    # TODO: This conversion looks sus
    tt_timestep = float32_tensor(timestep_input.unsqueeze(1).unsqueeze(1).unsqueeze(1), device=mesh_device)

    tt_model = _make_wan_transformer(
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        num_layers=num_layers,
    )

    logger.info(f"Loading TT model from torch state dict...")
    start = time.time()
    tt_model.load_torch_state_dict(state_dict)
    end = time.time()
    logger.info(f"Time taken to load state dict: {end - start} seconds")

    # Run TT model
    logger.info(
        f"Running TT model with spatial shape {spatial_input.shape}, prompt shape {prompt_input.shape}, timestep shape {timestep_input.shape}"
    )
    tt_spatial_out = tt_model(
        spatial=spatial_input,
        prompt=tt_prompt,
        timestep=tt_timestep,
    )
    del tt_model

    assert_quality(torch_spatial_out, tt_spatial_out, pcc=MIN_PCC, relative_rmse=MAX_RMSE)


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    COMMON_MESH_PARAMS,
    indirect=["mesh_device", "device_params"],
)
def test_wan_transformer_inner_step(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    request,
) -> None:
    """Test inner_step against the torch reference, mimicking the pipeline denoising loop."""
    B = 1
    T, H, W = 8, 40, 50
    prompt_seq_len = 118
    num_layers = 1
    MIN_PCC = 0.992_000
    MAX_RMSE = 0.15

    skip_if_unsupported_num_links(mesh_device, num_links)

    parallel_config = _make_parallel_config(mesh_device, sp_axis, tp_axis)
    ccl_manager = _make_ccl_manager(mesh_device, num_links, topology)

    param_id = request.node.name
    commit_hash, golden, torch_model = _load_model_and_golden("wan_transformer_inner_step", param_id)

    # Truncate to 1 layer
    torch_model.blocks = torch.nn.ModuleList([torch_model.blocks[0]])
    torch_model.eval()
    hooks = _register_block_hooks(torch_model)
    state_dict = torch_model.state_dict()

    if golden is not None:
        spatial_input = golden["spatial_input"]
        prompt_input = golden["prompt_input"]
        timestep_input = golden["timestep_input"]
        torch_output = golden["torch_output"]
    else:
        logger.warning("Computing reference results from scratch; this will be VERY SLOW.")
        # Generate inputs with fixed seed
        torch.manual_seed(0)
        spatial_input = torch.randn((B, IN_CHANNELS, T, H, W), dtype=torch.float32)
        prompt_input = torch.randn((B, prompt_seq_len, TEXT_DIM), dtype=torch.float32)
        timestep_input = torch.randint(0, 1000, (B,), dtype=torch.float32)

        logger.info(f"Running torch reference with spatial shape {spatial_input.shape}")
        with torch.no_grad():
            torch_output = torch_model(
                hidden_states=spatial_input,
                encoder_hidden_states=prompt_input,
                timestep=timestep_input,
                return_dict=False,
            )
        torch_output = torch_output[0]

        save_golden(
            commit_hash,
            "wan_transformer_inner_step",
            param_id,
            {
                "spatial_input": spatial_input,
                "prompt_input": prompt_input,
                "timestep_input": timestep_input,
                "torch_output": torch_output,
            },
        )

    for h in hooks:
        h.remove()
    del torch_model

    # Create 1-layer TT model with matching weights
    tt_model = _make_wan_transformer(
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        num_layers=num_layers,
    )

    logger.info(f"Loading TT model from torch state dict...")
    start = time.time()
    tt_model.load_torch_state_dict(state_dict)
    end = time.time()
    logger.info(f"Time taken to load state dict: {end - start} seconds")

    # Prepare cached inputs on device (like the pipeline does once before the denoising loop)
    spatial_host, N = tt_model.preprocess_spatial_input_host(spatial_input)
    rope_cos_1HND, rope_sin_1HND, trans_mat = tt_model.prepare_rope_features(spatial_input)
    tt_prompt = bf16_tensor(prompt_input.unsqueeze(0), device=mesh_device)
    prompt_1BLP = tt_model.prepare_text_conditioning(tt_prompt)

    # TODO: This conversion looks sus
    tt_timestep = float32_tensor(timestep_input.unsqueeze(1).unsqueeze(1).unsqueeze(1), device=mesh_device)

    spatial_device = from_torch(
        spatial_host, device=mesh_device, mesh_axes=[None, None, parallel_config.sequence_parallel.mesh_axis, None]
    )

    # Run TT inner_step (returns on-device tensor)
    logger.info(f"Running TT inner_step with spatial_device shape {spatial_device.shape}, N={N}")
    tt_output_1BNI_tt = tt_model.inner_step(
        spatial_1BNI=spatial_device,
        prompt_1BLP=prompt_1BLP,
        rope_cos_1HND=rope_cos_1HND,
        rope_sin_1HND=rope_sin_1HND,
        trans_mat=trans_mat,
        N=N,
        timestep=tt_timestep,
    )
    tt_output_1BNI = local_device_to_torch(tt_output_1BNI_tt)
    tt_output = tt_model.postprocess_spatial_output_host(tt_output_1BNI, T, H, W, N)
    del tt_model

    assert_quality(torch_output, tt_output, pcc=MIN_PCC, relative_rmse=MAX_RMSE)
