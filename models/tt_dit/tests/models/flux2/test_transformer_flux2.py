# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import os
from typing import Protocol

import diffusers
import diffusers.models.transformers.transformer_flux2
import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn

from ....models.transformers.transformer_flux2 import Flux2Transformer
from ....parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.flux2.pipeline_flux2 import _ROW_INDEPENDENT_MATMUL_WIDTHS
from ....utils import cache, tensor
from ....utils.check import assert_quality
from ....utils.padding import PaddingConfig
from .device_params import line_params_flux2_transformer, ring_params_8k_flux2, ring_params_8k_flux2_req_exact


class ModelLocationGenerator(Protocol):
    def __call__(
        self,
        model_version: str,
        *,
        model_subdir: str = "",
        download_if_ci_v2: bool = False,
        ci_v2_timeout_in_s: int = 300,
        endpoint_prefix: str = "",
        download_dir_suffix: str = "",
    ) -> str:
        ...


@pytest.mark.parametrize(
    "mesh_device, sp_axis, tp_axis, topology, num_links, fsdp, shard_prompt, device_params",
    [
        [(2, 2), 0, 1, ttnn.Topology.Linear, 2, True, False, line_params_flux2_transformer],
        [(1, 8), 0, 1, ttnn.Topology.Linear, 1, False, False, line_params_flux2_transformer],
        [(2, 4), 0, 1, ttnn.Topology.Linear, 1, False, False, line_params_flux2_transformer],
        # shard_prompt=True on 4x8. With it False the prompt is replicated across the sp axis
        # while the spatial stream is sharded, and the joint attention PCC in the single blocks
        # degrades as sp increases.
        #
        # In practice, for sp=1/2, PCC is not sufficiently degraded to matter, but it's terrible
        # for sp=4 (way below PCC thresholds), which is why we _must_ set shard_prompt=True for this mesh.
        # True is also what the pipeline and test_performance_flux2.py use.
        [(4, 8), 0, 1, ttnn.Topology.Ring, 2, False, True, ring_params_8k_flux2_req_exact],
    ],
    ids=[
        "bh_2x2_linear",
        "1x8_linear",
        "wh_2x4_linear",
        "bh_4x8_ring",
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("batch_size", "height", "width", "prompt_seq_len"),
    [
        (1, 1024, 1024, 512),
    ],
)
# single_blocks keeps one dual-stream block and one single block.
@pytest.mark.parametrize("single_blocks", [False, True], ids=["all_blocks", "single_blocks"])
# pinned_rows builds the programs for twice the rows the input has, which
# take the row count at run time.
@pytest.mark.parametrize("pinned_rows", [False, True], ids=["input_rows", "pinned_rows"])
def test_transformer(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    topology: ttnn.Topology,
    num_links: int,
    fsdp: bool,
    shard_prompt: bool,
    batch_size: int,
    height: int,
    width: int,
    prompt_seq_len: int,
    single_blocks: bool,
    pinned_rows: bool,
    model_location_generator: ModelLocationGenerator,
) -> None:
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]

    spatial_seq_len = height * width // 16**2

    # The single blocks' rows per device, the most any stream has.
    rows = spatial_seq_len // sp_factor + (prompt_seq_len // sp_factor if shard_prompt else prompt_seq_len)
    row_capacity = -(-2 * rows // 32) * 32 if pinned_rows else None

    logger.info(
        f"test_transformer: mesh={tuple(mesh_device.shape)}, sp={sp_factor}, tp={tp_factor}, "
        f"topology={topology}, num_links={num_links}, fsdp={fsdp}"
    )

    # The check that a second image size adds no program runs on FLUX.2 klein
    # 4B. Its linear layers have one measured matmul config for every row
    # count, and the test sets the matmul flag as the pipeline does. FLUX.2-dev
    # has no such configs, so its matmuls compile a program per row count. The
    # other cases run FLUX.2-dev. All of klein's blocks together stay below the
    # PCC threshold of this test, also without row capacity and matmul flag,
    # so the all_blocks case keeps FLUX.2-dev. On a Ring topology the single
    # block's proj_mlp runs an all-gather matmul, which picks its config per
    # row count and ignores the flag, so the check does not run there.
    second_size = pinned_rows and single_blocks and topology != ttnn.Topology.Ring
    checkpoint = "black-forest-labs/FLUX.2-klein-4B" if second_size else "black-forest-labs/FLUX.2-dev"
    model_name = model_location_generator(checkpoint, model_subdir="transformer")
    config = diffusers.Flux2Transformer2DModel.load_config(model_name, subfolder="transformer")

    num_layers = 1 if single_blocks else config["num_layers"]
    num_single_layers = 1 if single_blocks else config["num_single_layers"]

    # Load the reference in the checkpoint's own dtype and only the blocks under test to save on memory.
    torch_model = diffusers.Flux2Transformer2DModel.from_pretrained(
        model_name,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        num_layers=num_layers,
        num_single_layers=num_single_layers,
    )
    assert isinstance(torch_model, diffusers.Flux2Transformer2DModel)
    torch_model.eval()

    assert len(torch_model.transformer_blocks) == num_layers, (
        f"from_pretrained built {len(torch_model.transformer_blocks)} double blocks, expected {num_layers}: "
        "the num_layers config override was not applied"
    )
    assert len(torch_model.single_transformer_blocks) == num_single_layers, (
        f"from_pretrained built {len(torch_model.single_transformer_blocks)} single blocks, expected "
        f"{num_single_layers}: the num_single_layers config override was not applied"
    )

    head_dim = torch_model.config.attention_head_dim
    num_heads = torch_model.config.num_attention_heads
    in_channels = torch_model.in_channels
    joint_attention_dim = torch_model.config.joint_attention_dim
    guidance_embeds = torch_model.config.guidance_embeds

    ccl_manager = CCLManager(
        mesh_device=mesh_device,
        num_links=num_links,
        topology=topology,
    )

    parallel_config = DiTGParallelConfigNoCFG(
        tensor_parallel=ParallelFactor(factor=tp_factor, mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=sp_factor, mesh_axis=sp_axis),
    )

    if num_heads % tp_factor != 0:
        padding_config = PaddingConfig.from_tensor_parallel_factor(num_heads, head_dim, tp_factor)
    else:
        padding_config = None

    # HACK: The cache subfolder name modification is to ensure the cache contains all tensors for both the
    # all_blocks and single_blocks test variants. Without this, we would get invalid caches for one or the other.
    # The pipeline's subfolder name changes with the weight layout, so a cache of an older layout is rebuilt.
    cache_subfolder = Flux2Transformer.WEIGHT_CACHE_SUBFOLDER
    if single_blocks:
        cache_subfolder += f"_L{num_layers}_S{num_single_layers}"

    tt_model = Flux2Transformer(
        in_channels=in_channels,
        num_layers=num_layers,
        num_single_layers=num_single_layers,
        attention_head_dim=head_dim,
        num_attention_heads=num_heads,
        joint_attention_dim=joint_attention_dim,
        out_channels=torch_model.out_channels,
        device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        padding_config=padding_config,
        is_fsdp=fsdp,
        shard_prompt=shard_prompt,
        guidance_embeds=guidance_embeds,
        row_capacity=row_capacity,
        row_independent_matmul_config=num_heads * head_dim in _ROW_INDEPENDENT_MATMUL_WIDTHS,
    )

    cache.load_model(
        tt_model,
        get_torch_state_dict=torch_model.state_dict,
        model_name=os.path.basename(checkpoint),
        subfolder=cache_subfolder,
        parallel_config=parallel_config,
        mesh_shape=tuple(mesh_device.shape),
        mesh_device=mesh_device,
        is_fsdp=fsdp,
    )

    def run(height: int, width: int) -> int:
        """Run the model at an image size, check it against torch, and return
        the program cache entries the run added."""
        spatial_seq_len = height * width // 16**2
        torch.manual_seed(0)
        spatial = torch.randn([batch_size, spatial_seq_len, in_channels])
        prompt = torch.randn([batch_size, prompt_seq_len, joint_attention_dim])
        timestep = torch.full([batch_size], fill_value=500)
        guidance = torch.full([batch_size], fill_value=3) if guidance_embeds else None

        # prepare for ROPE
        text_ids = _prepare_ids(text_sequence_length=prompt_seq_len)
        image_ids = _prepare_ids(height=height // 16, width=width // 16)
        prompt_rope_cos, prompt_rope_sin = torch_model.pos_embed.forward(text_ids)
        spatial_rope_cos, spatial_rope_sin = torch_model.pos_embed.forward(image_ids)

        tt_spatial = tensor.from_torch(spatial, device=mesh_device, mesh_axes=[None, sp_axis, None])
        # The prompt and its RoPE follow shard_prompt, the same pairing test_transformer_profile uses.
        prompt_mesh_axes = [None, sp_axis, None] if shard_prompt else None
        prompt_rope_mesh_axes = [None, None, sp_axis, None] if shard_prompt else None
        tt_prompt = tensor.from_torch(prompt, device=mesh_device, mesh_axes=prompt_mesh_axes)
        tt_embedded_prompt = tt_model.context_embedder(tt_prompt)
        tt_timestep = tensor.from_torch(timestep.unsqueeze(-1), dtype=ttnn.float32, device=mesh_device)
        tt_guidance = None if guidance is None else tensor.from_torch(guidance.unsqueeze(-1), device=mesh_device)

        tt_spatial_rope_cos = tensor.from_torch(
            spatial_rope_cos.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=[None, None, sp_axis, None]
        )
        tt_spatial_rope_sin = tensor.from_torch(
            spatial_rope_sin.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=[None, None, sp_axis, None]
        )
        tt_prompt_rope_cos = tensor.from_torch(
            prompt_rope_cos.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=prompt_rope_mesh_axes
        )
        tt_prompt_rope_sin = tensor.from_torch(
            prompt_rope_sin.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=prompt_rope_mesh_axes
        )
        tt_combined_rope = (
            ttnn.concat(
                [tt_prompt_rope_cos, tt_spatial_rope_cos]
                if tt_model.prompt_first
                else [tt_spatial_rope_cos, tt_prompt_rope_cos],
                dim=2,
            ),
            ttnn.concat(
                [tt_prompt_rope_sin, tt_spatial_rope_sin]
                if tt_model.prompt_first
                else [tt_spatial_rope_sin, tt_prompt_rope_sin],
                dim=2,
            ),
        )

        logger.info("running Torch model...")
        with torch.no_grad():
            torch_output = torch_model.forward(
                hidden_states=spatial.to(torch.bfloat16),
                encoder_hidden_states=prompt.to(torch.bfloat16),
                timestep=timestep / 1000,
                guidance=guidance,
                img_ids=image_ids,
                txt_ids=text_ids,
            ).sample.float()

        logger.info("running TT model...")
        entries_before = mesh_device.num_program_cache_entries()

        signpost("t_start")
        tt_output = tt_model.forward(
            spatial=tt_spatial,
            embedded_prompt=tt_embedded_prompt,
            timestep=tt_timestep,
            guidance=tt_guidance,
            spatial_rope=(tt_spatial_rope_cos, tt_spatial_rope_sin),
            prompt_rope=(tt_prompt_rope_cos, tt_prompt_rope_sin),
            combined_rope=tt_combined_rope,
            spatial_sequence_length=spatial_seq_len,
            prompt_sequence_length=prompt_seq_len,
        )
        signpost("t_end")
        tt_output_torch = tensor.to_torch(tt_output, mesh_axes=[None, sp_axis, None])
        assert_quality(torch_output, tt_output_torch, pcc=0.996, relative_rmse=0.09)
        return mesh_device.num_program_cache_entries() - entries_before

    run(height, width)
    if second_size:
        # The programs take the row count at run time, so a smaller image adds
        # none, except that without a sharded prompt the ring attention builds
        # its program per size, one for the dual-stream block and one for the
        # single block. Only the single_blocks case runs it, to keep the
        # all_blocks run within its timeout.
        added = run(height * 3 // 4, width)
        allowed = 0 if shard_prompt else 2
        assert added == allowed, f"a second image size added {added} program cache entries, expected {allowed}"


@pytest.mark.parametrize(
    "mesh_device, sp_axis, tp_axis, topology, num_links, fsdp, device_params",
    [
        [(4, 8), 0, 1, ttnn.Topology.Ring, 2, False, ring_params_8k_flux2],
        [(4, 8), 1, 0, ttnn.Topology.Ring, 2, False, ring_params_8k_flux2],
        [(4, 8), 0, 1, ttnn.Topology.Ring, 2, True, ring_params_8k_flux2],
    ],
    ids=[
        "bh_4x8_ring_nofsdp",
        "bh_4x8_ring_sp1tp0_nofsdp",
        "bh_4x8_ring_fsdp",
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("batch_size", "height", "width", "prompt_seq_len"),
    [
        (1, 1024, 1024, 512),
        (1, 2048, 2048, 512),
        (1, 4096, 4096, 512),
    ],
    ids=[
        "1024",
        "2048",
        "4096",
    ],
)
@pytest.mark.parametrize("xformer_idx", [0, 1, 3, 4], ids=["x_single", "x_double", "x_both", "x_all"])
@pytest.mark.parametrize("shard_prompt", [False, True], ids=["no_shard_prompt", "yes_shard_prompt"])
def test_transformer_profile(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    topology: ttnn.Topology,
    num_links: int,
    fsdp: bool,
    batch_size: int,
    height: int,
    width: int,
    prompt_seq_len: int,
    xformer_idx: int,
    shard_prompt: bool,
) -> None:
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]

    logger.info(
        f"test_transformer: mesh={tuple(mesh_device.shape)}, sp={sp_factor}, tp={tp_factor}, "
        f"topology={topology}, num_links={num_links}"
    )

    model_name = "black-forest-labs/FLUX.2-dev"
    torch_model = diffusers.Flux2Transformer2DModel.from_pretrained(
        model_name, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    torch_model.eval()
    logger.info(f"single transformer blocks: {len(torch_model.single_transformer_blocks)}")
    logger.info(f"transformer blocks: {len(torch_model.transformer_blocks)}")
    if xformer_idx != 4:
        torch_model.transformer_blocks = torch.nn.ModuleList(
            [torch_model.transformer_blocks[0]] if xformer_idx > 0 else []
        )
        torch_model.single_transformer_blocks = torch.nn.ModuleList(
            [torch_model.single_transformer_blocks[0]] if xformer_idx != 1 else []
        )

    ccl_manager = CCLManager(
        mesh_device=mesh_device,
        num_links=num_links,
        topology=topology,
    )

    parallel_config = DiTGParallelConfigNoCFG(
        tensor_parallel=ParallelFactor(factor=tp_factor, mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=sp_factor, mesh_axis=sp_axis),
    )

    pos_embed = torch_model.pos_embed
    head_dim = 128
    num_heads = 48
    in_channels = 128
    joint_attention_dim = 15360
    num_channels_latents = 128  # after patchify

    if num_heads % parallel_config.tensor_parallel.factor != 0:
        padding_config = PaddingConfig.from_tensor_parallel_factor(
            num_heads,
            head_dim,
            parallel_config.tensor_parallel.factor,
        )
    else:
        padding_config = None

    tt_model = Flux2Transformer(
        in_channels=in_channels,
        num_layers=torch_model.config.num_layers if xformer_idx == 4 else 1 if xformer_idx > 0 else 0,
        num_single_layers=torch_model.config.num_single_layers if xformer_idx == 4 else 1 if xformer_idx != 1 else 0,
        attention_head_dim=head_dim,
        num_attention_heads=num_heads,
        joint_attention_dim=joint_attention_dim,
        out_channels=128,
        device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        padding_config=padding_config,
        is_fsdp=fsdp,
        shard_prompt=shard_prompt,
    )

    cache.load_model(
        tt_model,
        get_torch_state_dict=torch_model.state_dict,
        model_name=os.path.basename(model_name),
        subfolder=Flux2Transformer.WEIGHT_CACHE_SUBFOLDER,
        parallel_config=parallel_config,
        mesh_shape=tuple(mesh_device.shape),
        is_fsdp=fsdp,
    )

    spatial_seq_len = height * width // 16**2

    torch.manual_seed(0)
    spatial = torch.randn([batch_size, spatial_seq_len, num_channels_latents])
    prompt = torch.randn([batch_size, prompt_seq_len, joint_attention_dim])
    timestep = torch.full([batch_size], fill_value=500)
    guidance = torch.full([batch_size], fill_value=3)

    # prepare for ROPE
    text_ids = _prepare_ids(text_sequence_length=prompt_seq_len)
    image_ids = _prepare_ids(height=height // 16, width=width // 16)
    prompt_rope_cos, prompt_rope_sin = pos_embed.forward(text_ids)
    spatial_rope_cos, spatial_rope_sin = pos_embed.forward(image_ids)

    prompt_mesh_axes = [None, sp_axis, None] if shard_prompt else None
    prompt_rope_mesh_axes = [None, None, sp_axis, None] if shard_prompt else None

    tt_spatial = tensor.from_torch(spatial, device=mesh_device, mesh_axes=[None, sp_axis, None])
    tt_prompt = tensor.from_torch(prompt, device=mesh_device, mesh_axes=prompt_mesh_axes)
    tt_embedded_prompt = tt_model.context_embedder(tt_prompt)
    tt_timestep = tensor.from_torch(timestep.unsqueeze(-1), dtype=ttnn.float32, device=mesh_device)
    tt_guidance = tensor.from_torch(guidance.unsqueeze(-1), device=mesh_device)

    tt_spatial_rope_cos = tensor.from_torch(
        spatial_rope_cos.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=[None, None, sp_axis, None]
    )
    tt_spatial_rope_sin = tensor.from_torch(
        spatial_rope_sin.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=[None, None, sp_axis, None]
    )
    tt_prompt_rope_cos = tensor.from_torch(
        prompt_rope_cos.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=prompt_rope_mesh_axes
    )
    tt_prompt_rope_sin = tensor.from_torch(
        prompt_rope_sin.unsqueeze(0).unsqueeze(0), device=mesh_device, mesh_axes=prompt_rope_mesh_axes
    )
    tt_combined_rope = (
        ttnn.concat(
            [tt_prompt_rope_cos, tt_spatial_rope_cos]
            if tt_model.prompt_first
            else [tt_spatial_rope_cos, tt_prompt_rope_cos],
            dim=2,
        ),
        ttnn.concat(
            [tt_prompt_rope_sin, tt_spatial_rope_sin]
            if tt_model.prompt_first
            else [tt_spatial_rope_sin, tt_prompt_rope_sin],
            dim=2,
        ),
    )

    # warmup
    tt_model.forward(
        spatial=tt_spatial,
        embedded_prompt=tt_embedded_prompt,
        timestep=tt_timestep,
        guidance=tt_guidance,
        spatial_rope=(tt_spatial_rope_cos, tt_spatial_rope_sin),
        prompt_rope=(tt_prompt_rope_cos, tt_prompt_rope_sin),
        combined_rope=tt_combined_rope,
        spatial_sequence_length=spatial_seq_len,
        prompt_sequence_length=prompt_seq_len,
        compute_prompt_output=(xformer_idx in [0, 3]),  # force computing eveything
    )
    ttnn.synchronize_device(mesh_device)
    signpost("t_start")
    tt_output = tt_model.forward(
        spatial=tt_spatial,
        embedded_prompt=tt_embedded_prompt,
        timestep=tt_timestep,
        guidance=tt_guidance,
        spatial_rope=(tt_spatial_rope_cos, tt_spatial_rope_sin),
        prompt_rope=(tt_prompt_rope_cos, tt_prompt_rope_sin),
        combined_rope=tt_combined_rope,
        spatial_sequence_length=spatial_seq_len,
        prompt_sequence_length=prompt_seq_len,
        compute_prompt_output=(xformer_idx in [0, 3]),  # force computing eveything
    )
    ttnn.synchronize_device(mesh_device)
    signpost("t_end")


def _prepare_ids(*, height: int = 1, width: int = 1, text_sequence_length: int = 1) -> torch.Tensor:
    t = torch.arange(1)
    h = torch.arange(height)
    w = torch.arange(width)
    s = torch.arange(text_sequence_length)

    return torch.cartesian_prod(t, h, w, s)
