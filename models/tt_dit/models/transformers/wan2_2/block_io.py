# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Running one Wan2.2 transformer block against its torch reference, shared by
`tests/models/wan2_2/test_transformer_wan.py` and the perf harness (`perf/runners/wan2_2.py`).

- `MeshLayout` / `LAYOUTS`: the mesh layouts the transformer tests are parametrized with, and
  `MACHINE_LAYOUTS`, the one the perf harness runs on each machine.
- `random_block_inputs`: seeded random inputs; `block_inputs_to_device` and `gather_block_output` move
  them to a mesh and the output back.
- `torch_block_reference`: the torch block's output, read from or written to the golden cache
  (`utils.golden`) under a key without the mesh, since the reference does not depend on it.
- `load_torch_transformer` and `block_kwargs`: the torch checkpoint and the `WanTransformerBlock`
  arguments its config gives.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from loguru import logger

import ttnn

CHECKPOINT_NAME = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
GOLDEN_TEST_NAME = "wan_transformer_block"


# ----------------------------------------------------------------------------- mesh layouts


@dataclass(frozen=True)
class MeshLayout:
    mesh_shape: tuple[int, int]
    sp_axis: int
    tp_axis: int
    num_links: int
    fabric: str  # "line" or "ring"
    is_fsdp: bool

    @property
    def id(self) -> str:
        """The pytest id, e.g. ``4x8sp1tp0nl4_ring_is_fsdp1``. CI selects tests by it with ``-k``."""
        rows, cols = self.mesh_shape
        return (
            f"{rows}x{cols}sp{self.sp_axis}tp{self.tp_axis}nl{self.num_links}_{self.fabric}_is_fsdp{int(self.is_fsdp)}"
        )

    @property
    def topology(self) -> ttnn.Topology:
        return ttnn.Topology.Linear if self.fabric == "line" else ttnn.Topology.Ring

    def device_params(self) -> dict[str, Any]:
        from models.tt_dit.utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

        return dict(line_params_req_exact_devices if self.fabric == "line" else ring_params_req_exact_devices)


LAYOUTS = {
    layout.id: layout
    for layout in (
        MeshLayout((2, 2), 0, 1, 2, "line", False),
        MeshLayout((2, 4), 0, 1, 1, "line", True),
        MeshLayout((2, 4), 1, 0, 1, "line", True),
        MeshLayout((4, 8), 1, 0, 4, "ring", True),  # WH
        MeshLayout((4, 8), 1, 0, 2, "ring", False),  # BH
        MeshLayout((4, 8), 1, 0, 2, "line", False),
        MeshLayout((4, 32), 1, 0, 2, "ring", False),
    )
}

# The layout the perf harness runs a block on, per machine (perf_specs/machines.json). A machine left
# out has no block layout yet: a 2x4 system runs both 2x4 rows in the tests, so neither is its default.
MACHINE_LAYOUTS = {
    "bh-qb-2x2": "2x2sp0tp1nl2_line_is_fsdp0",
    "wh-galaxy-4x8": "4x8sp1tp0nl4_ring_is_fsdp1",
    "bh-galaxy-4x8": "4x8sp1tp0nl2_ring_is_fsdp0",
    "bh-galaxy-4x8-line": "4x8sp1tp0nl2_line_is_fsdp0",
    "bh-quad-4x32": "4x32sp1tp0nl2_ring_is_fsdp0",
}


def layout_for_machine(machine_name: str) -> MeshLayout:
    if machine_name not in MACHINE_LAYOUTS:
        raise KeyError(f"no Wan2.2 block layout for machine {machine_name!r}; machines: {sorted(MACHINE_LAYOUTS)}")
    return LAYOUTS[MACHINE_LAYOUTS[machine_name]]


# ----------------------------------------------------------------------------- the torch model


def load_torch_transformer(checkpoint_name: str = CHECKPOINT_NAME):
    """The fp32 torch transformer and the checkpoint commit it was loaded at (the golden cache's key)."""
    from diffusers import WanTransformer3DModel as TorchWanTransformer3DModel
    from huggingface_hub import constants as hf_constants

    from models.tt_dit.utils.hf_local_mirror import ensure_cached

    ensure_cached(checkpoint_name)
    _, commit_hash = TorchWanTransformer3DModel.load_config(
        checkpoint_name, subfolder="transformer", return_commit_hash=True
    )
    logger.info(f"Loaded {checkpoint_name} (subfolder=transformer) at commit: {commit_hash}")
    model = TorchWanTransformer3DModel.from_pretrained(
        checkpoint_name,
        subfolder="transformer",
        torch_dtype=torch.float32,
        trust_remote_code=True,
        local_files_only=hf_constants.HF_HUB_OFFLINE,  # diffusers ignores HF_HUB_OFFLINE for sharded checkpoints
    )
    return model, commit_hash


def block_kwargs(config) -> dict[str, Any]:
    """`WanTransformerBlock` arguments from a diffusers `WanTransformer3DModel` config."""
    return dict(
        dim=config.num_attention_heads * config.attention_head_dim,
        ffn_dim=config.ffn_dim,
        num_heads=config.num_attention_heads,
        cross_attention_norm=config.cross_attn_norm,
        eps=config.eps,
    )


# ----------------------------------------------------------------------------- inputs


@dataclass
class BlockInputs:
    spatial: torch.Tensor  # (B, N, D)
    prompt: torch.Tensor  # (B, L, D)
    temb: torch.Tensor  # (B, 6, D)
    rope_cos: torch.Tensor  # (B, N, 1, head_dim / 2), before stack_cos_sin
    rope_sin: torch.Tensor
    key: str  # the shape and seed, without the mesh

    @property
    def n(self) -> int:
        return self.spatial.shape[1]

    def torch_rope(self) -> tuple[torch.Tensor, torch.Tensor]:
        from models.tt_dit.utils.mochi import stack_cos_sin

        return stack_cos_sin(self.rope_cos, self.rope_sin)

    def digest(self) -> str:
        """sha256 of every input tensor, so a cached reference is never compared against other inputs."""
        sha = hashlib.sha256()
        for tensor in (self.spatial, self.prompt, self.temb, self.rope_cos, self.rope_sin):
            sha.update(tensor.contiguous().numpy().tobytes())
        return sha.hexdigest()


def random_block_inputs(
    config, *, B: int = 1, T: int, H: int, W: int, prompt_seq_len: int, seed: int = 0
) -> BlockInputs:
    """Random fp32 block inputs for a (T, H, W) latent, drawn in a fixed order from `seed`."""
    p_t, p_h, p_w = config.patch_size
    n = (T // p_t) * (H // p_h) * (W // p_w)
    dim = config.num_attention_heads * config.attention_head_dim
    half_head = config.attention_head_dim // 2
    generator = torch.Generator().manual_seed(seed)
    return BlockInputs(
        spatial=torch.randn((B, n, dim), generator=generator),
        prompt=torch.randn((B, prompt_seq_len, dim), generator=generator),
        temb=torch.randn((B, 6, dim), generator=generator),
        rope_cos=torch.randn(B, n, 1, half_head, generator=generator),
        rope_sin=torch.randn(B, n, 1, half_head, generator=generator),
        key=f"B{B}_T{T}_H{H}_W{W}_L{prompt_seq_len}_seed{seed}",
    )


def block_inputs_to_device(inputs: BlockInputs, mesh_device, *, sp_axis: int, tp_axis: int) -> dict[str, Any]:
    """`WanTransformerBlock.__call__` keyword arguments: the inputs padded and sharded as the pipeline does."""
    from models.tt_dit.utils.mochi import get_rot_transformation_mat
    from models.tt_dit.utils.padding import pad_vision_seq_parallel
    from models.tt_dit.utils.tensor import bf16_tensor, bf16_tensor_2dshard, from_torch

    sp_factor = tuple(mesh_device.shape)[sp_axis]
    torch_rope_cos, torch_rope_sin = inputs.torch_rope()
    rope_cos = pad_vision_seq_parallel(torch_rope_cos.permute(0, 2, 1, 3), num_devices=sp_factor)
    rope_sin = pad_vision_seq_parallel(torch_rope_sin.permute(0, 2, 1, 3), num_devices=sp_factor)
    spatial = pad_vision_seq_parallel(inputs.spatial.unsqueeze(0), num_devices=sp_factor)
    return dict(
        spatial_1BND=bf16_tensor_2dshard(spatial, device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 3}),
        prompt_1BLP=bf16_tensor(inputs.prompt.unsqueeze(0), device=mesh_device),
        temb_1BTD=from_torch(
            inputs.temb.unsqueeze(0), device=mesh_device, dtype=ttnn.float32, mesh_axes=[..., tp_axis]
        ),
        N=inputs.n,
        rope_cos=from_torch(rope_cos, device=mesh_device, dtype=ttnn.float32, mesh_axes=[..., sp_axis, None]),
        rope_sin=from_torch(rope_sin, device=mesh_device, dtype=ttnn.float32, mesh_axes=[..., sp_axis, None]),
        trans_mat=bf16_tensor(get_rot_transformation_mat(), device=mesh_device),
    )


def gather_block_output(output, mesh_device, *, sp_axis: int, tp_axis: int, n: int) -> torch.Tensor:
    """The block's sharded (1, B, N_padded, D) output on the host as (1, B, N, D)."""
    concat_dims = [None, None]
    concat_dims[sp_axis], concat_dims[tp_axis] = 2, 3
    output = ttnn.to_torch(
        output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=tuple(mesh_device.shape)),
    )
    return output[:, :, :n, :]


# ----------------------------------------------------------------------------- the torch reference


def torch_block_reference(
    block, inputs: BlockInputs, *, commit_hash: str, block_index: int, golden_dir: Path | None = None
) -> torch.Tensor:
    """The torch block's (B, N, D) output, from the golden cache if it holds one for these inputs.

    The cache is `utils.golden`'s: TT_DIT_TEST_GOLDEN_CACHE_DIR, else `golden_dir` (None: no cache, as the
    tests run by default). An entry holds the output and the inputs' digest, not the inputs, which
    `random_block_inputs` regenerates from the seed. `block_index` is the block's index in the transformer:
    the key names it (block 0's entries keep the key they had before blocks were told apart).
    """
    from models.tt_dit.utils.golden import load_golden, save_golden

    dtype = next(block.parameters()).dtype
    key = f"{inputs.key}_{str(dtype).removeprefix('torch.')}" + (f"_block{block_index}" if block_index else "")
    digest = inputs.digest()
    cached = load_golden(commit_hash, GOLDEN_TEST_NAME, key, default_dir=golden_dir)
    if cached is not None:
        if cached.get("inputs_sha256") == digest:
            return cached["torch_spatial_out"]
        logger.warning(f"golden {key} was made from other inputs; recomputing it")
    logger.warning("Computing the torch block reference; this is slow at 720p.")
    torch_rope_cos, torch_rope_sin = inputs.torch_rope()
    with torch.no_grad():
        output = block(
            hidden_states=inputs.spatial.to(dtype),
            encoder_hidden_states=inputs.prompt.to(dtype),
            temb=inputs.temb.to(dtype),
            rotary_emb=[torch_rope_cos.to(dtype), torch_rope_sin.to(dtype)],
        ).float()
    save_golden(
        commit_hash,
        GOLDEN_TEST_NAME,
        key,
        {"torch_spatial_out": output, "inputs_sha256": digest},
        default_dir=golden_dir,
    )
    return output
