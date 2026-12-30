# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image DiT (`DiffusionTransformer` of github.com/inclusionAI/Ming-Image, `diffusion/transformer.py`).

Single-stream S3-DiT: dim 3840, 30 heads of 128, SwiGLU 10240, 2 noise-refiner blocks (image tokens, modulated),
2 context-refiner blocks (caption tokens, not modulated) and 30 main blocks over the unified [image ; caption]
sequence. Each block is

    scale_msa, gate_msa, scale_mlp, gate_mlp = adaLN_modulation(t_emb).chunk(4); gates tanh, scales 1 + s
    x = x + gate_msa * attention_norm2(attention(attention_norm1(x) * scale_msa))
    x = x + gate_mlp * ffn_norm2(feed_forward(ffn_norm1(x) * scale_mlp))

(unmodulated blocks drop the scales and gates). That is Ideogram 4's block, so its layers, parallel layout, attention,
precision and modulated forward are used as they are: the residual stream is [1, N / sp, dim / tp] (sequence on the SP
axis, hidden on the TP axis). Heads are padded 30 -> 32 with zero heads.

Ming's RoPE is already the interleaved (complex pair) convention, so no channel permutation is needed.

Caption padding (`zero_masked`) only masks keys at the tail of a sequence:
- noise refiner: the image tokens on the ring, no padding;
- context refiner: caption only, replicated on the SP axis, plain SDPA with an additive key-padding bias; it does
  not depend on the timestep, so it runs once per image (`prepare_caption`);
- main blocks: the unified sequence [image ; caption] is the ring sequence and its logical length,
  image_len + caption_len, masks the caption padding. The unified sequence is built once per forward by gathering the
  SP-sharded image rows, appending the caption rows and re-partitioning along SP.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import torch
from diffusers.models.embeddings import get_timestep_embedding
from diffusers.models.transformers.transformer_flux import FluxPosEmbed
from safetensors.torch import load_file

import ttnn

from ....encoders.transformer import MASK_VALUE
from ....layers.linear import ColParallelLinear, Linear
from ....layers.module import Module, ModuleList
from ....layers.normalization import RMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils import tensor as tensor_utils
from ....utils.padding import PaddingConfig, torch_pad
from ....utils.substate import rename_substate
from ..transformer_ideogram4 import Ideogram4TransformerBlock, _FinalLayer, rope_halfsplit_to_interleaved_perm

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32  # the reference pads the caption to a multiple of 32


class MingImageTransformerBlock(Ideogram4TransformerBlock):
    """Ideogram 4's block with Ming's weight names and an unmodulated variant.

    `modulation=True`: sequence sharded on the SP axis, ring SDPA masked by `spatial_sequence_length`.
    `modulation=False` (context refiner): sequence replicated on the SP axis, plain SDPA with an additive `attn_mask`.
    """

    def __init__(self, *, modulation: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self.modulation = modulation
        if modulation:
            # without SP, Ideogram 4's attention ignores spatial_sequence_length and the caption padding goes unmasked
            assert self.sp_factor > 1, "ring blocks need sequence parallelism"
        else:
            self.adaln_modulation = None
            # read only by Ideogram 4's forward and _attention: the sequence is not sharded, so K and V are complete
            self.sp_factor = 1

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        """Rename Ming's keys to Ideogram 4's. Its loader permutes the q/k head dims from half-split to interleaved
        RoPE; Ming's are already interleaved, so the inverse permutation is applied first and the two cancel."""
        to_halfsplit = torch.argsort(rope_halfsplit_to_interleaved_perm(self.head_dim))
        qkv = [state.pop(f"attention.to_{n}.weight", None) for n in "qkv"]
        if all(w is not None for w in qkv):
            q, k, v = (w.unflatten(0, (self.num_heads, self.head_dim)) for w in qkv)
            qkv = torch.cat([q[:, to_halfsplit], k[:, to_halfsplit], v])
            state["attention.qkv.weight"] = qkv.flatten(0, 1)
        for name in ("attention.norm_q.weight", "attention.norm_k.weight"):
            if name in state:
                state[name] = state[name][to_halfsplit]
        rename_substate(state, "attention.to_out.0", "attention.o")
        rename_substate(state, "adaLN_modulation.0", "adaln_modulation")
        super()._prepare_torch_state(state)

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        adaln_input: ttnn.Tensor | None = None,
        attn_mask: ttnn.Tensor | None = None,
        spatial_sequence_length: ttnn.Tensor | int | None = None,
    ) -> ttnn.Tensor:
        """x [1, N / sp (ring) or N, dim / tp]; cos/sin [1, 1, N / sp or N, head_dim]; adaln_input [1, 1, 256]."""
        attn_kwargs = dict(cos=cos, sin=sin, attn_mask=attn_mask, spatial_sequence_length=spatial_sequence_length)
        if self.modulation:
            return super().forward(x, adaln_input=adaln_input, **attn_kwargs)

        h = self._attention(self._block_norm(self.attention_norm1, x), **attn_kwargs)
        x = ttnn.add(x, self._block_norm(self.attention_norm2, h))
        h = self._all_gather_hidden(self._block_norm(self.ffn_norm1, x))
        h = self._all_gather_hidden(self.ff1(h, compute_kernel_config=self.matmul_compute_kernel_config))
        h = self.ff2(h, compute_kernel_config=self.matmul_compute_kernel_config)
        return ttnn.add(x, self._block_norm(self.ffn_norm2, h))


class MingImageTransformer(Module):
    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        num_layers: int,
        num_refiner_layers: int,
        in_channels: int,
        patch_size: int,
        cap_feat_dim: int,
        norm_eps: float,
        axes_dims: tuple[int, ...],
        rope_theta: float,
        t_scale: float,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.rope = FluxPosEmbed(theta=rope_theta, axes_dim=axes_dims)
        self.t_scale = t_scale
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.sp_axis = parallel_config.sequence_parallel.mesh_axis

        tp_factor = parallel_config.tensor_parallel.factor
        padding_config = (
            PaddingConfig.from_tensor_parallel_factor(num_heads, dim // num_heads, tp_factor)
            if num_heads % tp_factor
            else None
        )
        tp = dict(mesh_device=mesh_device, mesh_axis=self.tp_axis, ccl_manager=ccl_manager)

        self.t_linear1 = Linear(ADALN_EMBED_DIM, 1024, bias=True, mesh_device=mesh_device)
        self.t_linear2 = Linear(1024, ADALN_EMBED_DIM, bias=True, mesh_device=mesh_device)
        self.x_embedder = ColParallelLinear(patch_size * patch_size * in_channels, dim, bias=True, **tp)
        self.cap_norm = RMSNorm(cap_feat_dim, norm_eps=norm_eps, bias=False, mesh_device=mesh_device)
        self.cap_linear = ColParallelLinear(cap_feat_dim, dim, bias=True, **tp)

        block = partial(
            MingImageTransformerBlock,
            hidden_size=dim,
            intermediate_size=int(dim / 3 * 8),
            num_heads=num_heads,
            norm_eps=norm_eps,
            adaln_dim=ADALN_EMBED_DIM,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            padding_config=padding_config,
        )
        self.noise_refiner = ModuleList(block(modulation=True) for _ in range(num_refiner_layers))
        self.context_refiner = ModuleList(block(modulation=False) for _ in range(num_refiner_layers))
        self.layers = ModuleList(block(modulation=True) for _ in range(num_layers))
        self.final_layer = _FinalLayer(
            dim, patch_size * patch_size * in_channels, ADALN_EMBED_DIM, mesh_device=mesh_device
        )
        # the once-per-forward projections keep HiFi4, as Ideogram 4's do
        self.ckc = self.final_layer.hifi4_config

    @classmethod
    def from_config(cls, config: dict, **kwargs) -> MingImageTransformer:
        assert config.get("alignment_padding_mode") == "zero_masked", config.get("alignment_padding_mode")
        assert list(config["all_patch_size"]) == [2] and list(config["all_f_patch_size"]) == [1]
        assert config["n_kv_heads"] == config["n_heads"] and config["qk_norm"]
        return cls(
            dim=config["dim"],
            num_heads=config["n_heads"],
            num_layers=config["n_layers"],
            num_refiner_layers=config["n_refiner_layers"],
            in_channels=config["in_channels"],
            patch_size=config["all_patch_size"][0],
            cap_feat_dim=config["cap_feat_dim"],
            norm_eps=config["norm_eps"],
            axes_dims=tuple(config["axes_dims"]),
            rope_theta=config["rope_theta"],
            t_scale=config["t_scale"],
            **kwargs,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "all_x_embedder.2-1", "x_embedder")
        rename_substate(state, "all_final_layer.2-1", "final_layer")
        rename_substate(state, "final_layer.adaLN_modulation.1", "final_layer.adaln_modulation")
        rename_substate(state, "cap_embedder.0", "cap_norm")
        rename_substate(state, "cap_embedder.1", "cap_linear")
        rename_substate(state, "t_embedder.mlp.0", "t_linear1")
        rename_substate(state, "t_embedder.mlp.2", "t_linear2")

    @staticmethod
    def caption_lengths(text_len: int, num_query_tokens: int = 256) -> tuple[int, int]:
        caption_len = num_query_tokens + text_len
        return caption_len, -(-caption_len // SEQ_MULTI_OF) * SEQ_MULTI_OF

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """[1, C, H, W] -> [1, (H/2)(W/2), 4C], order (ph pw c) as the reference (F = 1)."""
        b, c, h, w = latents.shape
        p = self.patch_size
        x = latents.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(b, (h // p) * (w // p), p * p * c)

    def unpatchify(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """[1, (H/2)(W/2), 4C] -> [1, C, H, W]."""
        p, c = self.patch_size, self.in_channels
        x = x.reshape(1, h // p, w // p, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(1, c, h, w)

    def prepare_geometry(self, *, latent_h: int, latent_w: int, text_len: int, caption_bucket: int = 128) -> dict:
        """Per-resolution / caption-length device constants: RoPE tables, caption bias, lengths.

        The caption rows on device are the caption length rounded up to `caption_bucket`, and the main layers' logical
        length is a device tensor, so every caption length in a bucket has the same shapes and compiled programs. The
        rows past the caption are padding the model never sees: they are masked keys, their query rows are dropped, and
        the RoPE positions stay the reference's (caption padded to 32, image tokens at caption_padded + 1)."""
        gh, gw = latent_h // self.patch_size, latent_w // self.patch_size
        image_len = gh * gw
        caption_len, caption_padded = self.caption_lengths(text_len)
        caption_rows = -(-caption_len // caption_bucket) * caption_bucket
        # both parts are whole tiles on every SP device, so the unified sequence needs no padding of its own
        shard_multiple = ttnn.TILE_SIZE * self.sp_factor
        assert image_len % shard_multiple == 0 and caption_bucket % shard_multiple == 0, (image_len, caption_bucket)

        img_ids = torch.cartesian_prod(torch.tensor([caption_padded + 1]), torch.arange(gh), torch.arange(gw))
        cap_ids = torch.zeros(caption_rows, 3, dtype=torch.int64)
        cap_ids[:, 0] = torch.arange(1, caption_rows + 1)
        caption_bias = torch.zeros(1, 1, caption_rows, caption_rows)
        caption_bias[..., caption_len:] = MASK_VALUE

        def rope(ids: torch.Tensor, seq_axis: int | None) -> tuple[ttnn.Tensor, ...]:
            axes = [None, None, seq_axis, None]
            return tuple(
                tensor_utils.from_torch(t[None, None], device=self.mesh_device, mesh_axes=axes) for t in self.rope(ids)
            )

        return dict(
            image_len=image_len,
            caption_len=caption_len,
            caption_rows=caption_rows,
            image_rope=rope(img_ids, self.sp_axis),
            caption_rope=rope(cap_ids, None),
            unified_rope=rope(torch.cat([img_ids, cap_ids]), self.sp_axis),
            caption_bias=tensor_utils.from_torch(caption_bias, device=self.mesh_device),
            logical_n=tensor_utils.logical_length_tensor(image_len + caption_len, device=self.mesh_device),
        )

    def upload_timestep(self, timestep: torch.Tensor) -> ttnn.Tensor:
        """[1, 1, 256] sinusoid of t * t_scale ([cos, sin], fp32 as in the reference), cast to bf16 there."""
        t = timestep.float().reshape(-1) * self.t_scale
        freq = get_timestep_embedding(t, ADALN_EMBED_DIM, flip_sin_to_cos=True, downscale_freq_shift=0)
        return tensor_utils.from_torch(freq.reshape(1, 1, -1), device=self.mesh_device)

    def prepare_caption(self, cap_feats: torch.Tensor, cap_feats_2: torch.Tensor, geometry: dict) -> ttnn.Tensor:
        """Caption embedding + context refiner (once per image) -> the unified sequence's caption rows [1,
        caption_rows, dim / tp], replicated on SP. The refiner's input is [cap_embedder(connector features) ;
        direct-VLM features ; zero padding], from cap_feats [1, 256, 2560] and cap_feats_2 [1, L_text, dim]."""
        c = tensor_utils.from_torch(cap_feats, device=self.mesh_device)
        c = self.cap_linear(self.cap_norm(c, compute_kernel_config=self.ckc), compute_kernel_config=self.ckc)
        c = tensor_utils.to_torch(c, mesh_axes=[None, None, self.tp_axis])  # [1, 256, dim]
        cap = torch.cat([c.float(), cap_feats_2.float()], dim=1)
        assert cap.shape[1] == geometry["caption_len"], (cap.shape, geometry["caption_len"])
        cap = torch_pad(cap, geometry["caption_rows"] - cap.shape[1], dim=1)
        cap = tensor_utils.from_torch(cap, device=self.mesh_device, mesh_axes=[None, None, self.tp_axis])
        cos, sin = geometry["caption_rope"]
        for blk in self.context_refiner:
            cap = blk(cap, cos=cos, sin=sin, attn_mask=geometry["caption_bias"])
        return cap

    def forward(self, latents: ttnn.Tensor, t_freq: ttnn.Tensor, caption: ttnn.Tensor, geometry: dict) -> ttnn.Tensor:
        """One denoising forward on device-resident latents [1, image_len, 64] fp32 patchified, replicated ->
        model output rows [1, image_len, 64] bf16, replicated (before the pipeline's negation). The latents are cast
        to bf16 for the transformer as in the reference; the caller keeps them in fp32 for the Euler step."""
        adaln = ttnn.silu(self.t_linear1(t_freq, compute_kernel_config=self.ckc))
        adaln = self.t_linear2(adaln, compute_kernel_config=self.ckc)

        x = ttnn.typecast(ttnn.mesh_partition(latents, dim=1, cluster_axis=self.sp_axis), ttnn.bfloat16)
        x = self.x_embedder(x, compute_kernel_config=self.ckc)
        cos, sin = geometry["image_rope"]
        for blk in self.noise_refiner:
            x = blk(x, cos=cos, sin=sin, adaln_input=adaln, spatial_sequence_length=geometry["image_len"])

        x = ttnn.concat([self._gather_sequence(x), caption], dim=1)
        x = ttnn.mesh_partition(x, dim=1, cluster_axis=self.sp_axis)
        cos, sin = geometry["unified_rope"]
        for blk in self.layers:
            x = blk(x, cos=cos, sin=sin, adaln_input=adaln, spatial_sequence_length=geometry["logical_n"])

        x = self.ccl_manager.all_gather_persistent_buffer(x, dim=2, mesh_axis=self.tp_axis, use_hyperparams=True)
        out = self._gather_sequence(self.final_layer(x, adaln))
        return ttnn.slice(out, [0, 0, 0], [1, geometry["image_len"], out.shape[-1]])

    velocity = forward

    def _gather_sequence(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self.ccl_manager.all_gather(x, dim=1, mesh_axis=self.sp_axis, use_hyperparams=False)


def load_ming_dit_state_dict(transformer_dir: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """(config, bf16 state dict) of the checkpoint's `transformer/` folder (safetensors)."""
    folder = Path(transformer_dir)
    config = json.loads((folder / "config.json").read_text())
    state = {}
    for f in sorted(folder.glob("*.safetensors")):
        state.update(load_file(str(f)))
    return config, {k: v.to(torch.bfloat16) for k, v in state.items()}
