# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image MLLM text encoder (BailingMoeV2, 20 layers) prefill and proj_directvlm on a mesh.

The text-to-image prefill sequence is [chat-template text (L tokens), <image_start>, 256 query tokens,
<image_end>]: S = L + 258. The query tokens are learned embeddings (`query_tokens_dict.16x16` in the checkpoint's
mlp/ folder) placed at the <image_patch> positions. Outputs:

- the final-norm hidden states of the 256 query tokens (the connector's input, before proj_in);
- proj_directvlm(cat(hidden_states[5], [12], [20]) at the L text positions): RMSNorm(eps 1e-5) + Linear
  6144 -> 3840, the DiT's second caption input.

Layout: the hidden states are replicated on every device as [1, S_pad, 2048] bf16 (S_pad = S rounded up to a
tile; the padding rows sit after the sequence, so causal attention keeps them out of the real rows). Attention and
the dense layer-0 MLP run replicated (the MLLM runs once per image at ~330 tokens, where collectives would cost more
than they save); the 256 routed experts of each MoE layer are sharded 8 per device (`ops.MingMoe`), with
one all-reduce per MoE layer. The routing stays on the device, so a prefill has no host round trip and no shape that
depends on the routing or on the prompt length within a tile bucket.

Attention, norms and dense MLPs are those of the other tt_dit text encoders (`encoders/transformer.py`), at their
precision but with bf16 weights; only the routing and the combine of the experts (`ops.MingMoeGate`, `ops.MingMoe`) keep
fp32, because in bf16 the router picks other experts. Partial rotary (first 64 of 128 head dims) is applied as
full-width rotate_half under a head-dim permutation folded into the q/k projection and q/k-norm weights
(`ops.partial_rope_head_permutation`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn

from ...layers.linear import Linear
from ...layers.module import ModuleList
from ...parallel.manager import CCLManager
from ...utils import tensor as tensor_utils
from ..transformer import TransformerRmsNorm
from . import ops

TILE = 32
# proj_directvlm runs on the first L rows rounded up to this, so its shapes do not change with the prompt length
TEXT_BUCKET = 128


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


@dataclass(frozen=True, kw_only=True)
class MingMllmConfig:
    hidden_size: int = 2048
    num_layers: int = 20
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 5120
    moe_intermediate_size: int = 512
    num_experts: int = 256
    num_shared_experts: int = 1
    top_k: int = 8
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5
    first_k_dense_replace: int = 1
    norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.5
    rope_theta: float = 600000.0
    mrope_section: tuple[int, ...] = (8, 12, 12)
    image_start_token: int = 157158
    image_end_token: int = 157159
    num_query_tokens: int = 256
    selected_layers: tuple[int, ...] = (5, 12, 20)
    directvlm_dim: int = 3840
    directvlm_eps: float = 1e-5

    @property
    def rope_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_checkpoint(cls, root: str | Path) -> MingMllmConfig:
        root = Path(root)
        llm = json.loads((root / "mllm" / "config.json").read_text())["llm_config"]
        mlp = json.loads((root / "mlp" / "config.json").read_text())
        if llm["rope_scaling"]["type"] != "video_rope" or llm["router_type"] != "MultiRouter":
            msg = f"unsupported rope {llm['rope_scaling']} / router {llm['router_type']}"
            raise ValueError(msg)
        same_name = (
            "hidden_size head_dim intermediate_size moe_intermediate_size num_experts num_shared_experts n_group "
            "topk_group routed_scaling_factor first_k_dense_replace partial_rotary_factor rope_theta "
            "image_start_token image_end_token"
        )
        return cls(
            **{name: llm[name] for name in same_name.split()},
            num_layers=llm["num_hidden_layers"],
            num_heads=llm["num_attention_heads"],
            num_kv_heads=llm["num_key_value_heads"],
            top_k=llm["num_experts_per_tok"],
            norm_eps=llm["rms_norm_eps"],
            num_query_tokens=mlp["img_gen_scales"][-1] ** 2,
            selected_layers=tuple(mlp["selected_hidden_states_layers"]),
            directvlm_dim=mlp["diffusion_inner_dim"],
        )


class MingMllmLayer(ops.MingEncoderLayer):
    """BailingMoeV2 decoder layer: causal GQA with q/k RMSNorm and partial video_rope, then a dense or MoE MLP."""

    def __init__(
        self, config: MingMllmConfig, *, moe: bool, mesh_device: ttnn.MeshDevice, ccl_manager: CCLManager
    ) -> None:
        super().__init__(config, qkv_bias=False, qk_norm=True, mesh_device=mesh_device)
        self.config = config
        if moe:
            self.ff = ops.MingMoe(config, mesh_device=mesh_device, ccl_manager=ccl_manager)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        super()._prepare_torch_state(state)
        cfg = self.config
        perm = ops.partial_rope_head_permutation(cfg.head_dim, cfg.rope_dim)
        qkv = state.pop("attn.query_key_value.weight", None)
        if qkv is not None:
            heads = qkv.unflatten(0, [-1, cfg.head_dim]).split([cfg.num_heads, cfg.num_kv_heads, cfg.num_kv_heads])
            for name, w in zip("qkv", heads, strict=True):
                state[f"attn.{name}_proj.weight"] = (w if name == "v" else w[:, perm]).flatten(0, 1)
        for name in ("attn.q_norm.weight", "attn.k_norm.weight"):
            if name in state:
                state[name] = state[name][perm]

    def forward(
        self, x: ttnn.Tensor, *, pos_embeds: tuple[ttnn.Tensor, ttnn.Tensor], image_mask: ttnn.Tensor
    ) -> ttnn.Tensor:
        """x [1, S_pad, H] → [1, S_pad, H]. `image_mask` picks each token's gate in a MoE layer."""
        x = x + self.attn.forward(self.attn_norm.forward(x), attn_bias=None, pos_embeds=pos_embeds)
        h = self.ff_norm.forward(x)
        return x + (self.ff.forward(h, image_mask) if isinstance(self.ff, ops.MingMoe) else self.ff.forward(h))


@dataclass
class MingMllmOutput:
    """Device outputs (all replicated on every device, bf16, tile layout).

    query_states: [1, 256, H] final-norm states of the query tokens (connector input, before proj_in).
    directvlm_padded: [1, L_pad, 3840] proj_directvlm output at the first L_pad rows (L_pad = L rounded up
        to TEXT_BUCKET, so its shape does not depend on the prompt length); rows >= L are not text. The DiT's
        cap_feats_2 is its first L rows.
    """

    query_states: ttnn.Tensor
    directvlm_padded: ttnn.Tensor
    text_len: int


class MingMllm:
    """BailingMoeV2 prefill for Ming-Image text-to-image conditioning, plus proj_directvlm.

    Entry points: `MingMllm.from_checkpoint(root, mesh_device=..., ccl_manager=...)`, then
    `encode(text_ids)` (host token ids of the chat-templated prompt, [L]) → MingMllmOutput.
    """

    def __init__(self, cfg: MingMllmConfig, *, mesh_device: ttnn.MeshDevice, ccl_manager: CCLManager) -> None:
        self.cfg = cfg
        self.mesh_device = mesh_device
        ctx = ops.replicated_context(mesh_device)
        self.layers = ModuleList(
            MingMllmLayer(cfg, moe=i >= cfg.first_k_dense_replace, mesh_device=mesh_device, ccl_manager=ccl_manager)
            for i in range(cfg.num_layers)
        )
        self.norm = TransformerRmsNorm(cfg.hidden_size, eps=cfg.norm_eps, ctx=ctx)
        directvlm_in = cfg.hidden_size * len(cfg.selected_layers)
        self.proj_directvlm = ModuleList(
            [
                TransformerRmsNorm(directvlm_in, eps=cfg.directvlm_eps, ctx=ctx),
                Linear(directvlm_in, cfg.directvlm_dim, mesh_device=mesh_device),
            ]
        )
        # on the host, bf16: the token lookup runs there
        self.word_embeddings: torch.Tensor | None = None  # [V, H]
        self.query_tokens: torch.Tensor | None = None  # [256, H]

    @classmethod
    def from_checkpoint(cls, root: str | Path, *, mesh_device: ttnn.MeshDevice, ccl_manager: CCLManager) -> MingMllm:
        cfg = MingMllmConfig.from_checkpoint(root)
        model = cls(cfg, mesh_device=mesh_device, ccl_manager=ccl_manager)

        def read(folder: str, prefix: str) -> dict[str, torch.Tensor]:
            return ops.read_safetensors(Path(root) / folder, prefix, strip=prefix)

        # one layer at a time: the experts are too large to hold them all on the host
        for i, layer in enumerate(model.layers):
            layer.load_torch_state_dict(read("mllm", f"model.model.layers.{i}."))
        model.norm.load_torch_state_dict(read("mllm", "model.model.norm."))
        # the reference casts these fp32 weights to bf16
        directvlm = {key: value.bfloat16() for key, value in read("mlp", "proj_directvlm.").items()}
        model.proj_directvlm.load_torch_state_dict(directvlm)
        model.word_embeddings = read("mllm", "model.model.word_embeddings.")["weight"].bfloat16()
        side = math.isqrt(cfg.num_query_tokens)
        model.query_tokens = read("mlp", "query_tokens_dict.")[f"{side}x{side}"].bfloat16()
        return model

    def prepare_inputs(
        self, text_ids: torch.Tensor
    ) -> tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]:
        """Chat-templated text ids [L] → the prefill's embeddings [1, S_pad, H] bf16, rotary cos/sin
        [1, S_pad, head_dim] and image mask [1, 1, S_pad, num_experts] fp32 (1 at the query tokens), on device."""
        cfg = self.cfg
        text_len, nq = len(text_ids), cfg.num_query_tokens
        seq_len = text_len + nq + 2
        padding = _round_up(seq_len, TILE) - seq_len

        def pad(rows: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.pad(rows, (0, 0, 0, padding))

        start, end = self.word_embeddings[[cfg.image_start_token, cfg.image_end_token]].split(1)
        embeds = torch.cat([self.word_embeddings[text_ids], start, self.query_tokens, end])
        angles = ops.video_rope_angles(
            ops.video_rope_position_ids(text_len, nq),
            head_dim=cfg.head_dim,
            rope_dim=cfg.rope_dim,
            theta=cfg.rope_theta,
            mrope_section=cfg.mrope_section,
        )
        image_mask = torch.zeros(seq_len, cfg.num_experts)
        image_mask[text_len + 1 : text_len + 1 + nq] = 1.0
        return (
            tensor_utils.from_torch(pad(embeds).unsqueeze(0), device=self.mesh_device),
            ops.rope_tables(pad(angles), device=self.mesh_device),
            tensor_utils.from_torch(pad(image_mask)[None, None], device=self.mesh_device, dtype=ttnn.float32),
        )

    def text_rows_padded(self, text_len: int, padded_len: int) -> int:
        """Rows of the directvlm input: L rounded up to TEXT_BUCKET (row-wise ops, so rows < L are unchanged)."""
        return min(_round_up(text_len, TEXT_BUCKET), padded_len)

    def _query_rows(self, x: ttnn.Tensor, text_len: int) -> ttnn.Tensor:
        """The query tokens' rows (L + 1 ...) of x [1, S_pad, H]. A lookup with the row numbers as an input tensor, so
        the program does not depend on the prompt length; a slice would also need a tile-aligned start."""
        rows = torch.arange(text_len + 1, text_len + 1 + self.cfg.num_query_tokens, dtype=torch.int32).reshape(1, -1)
        rows = tensor_utils.from_torch(rows, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        table = ttnn.to_layout(ttnn.reshape(x, tuple(x.shape)[1:]), ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.embedding(rows, table, layout=ttnn.TILE_LAYOUT)

    def encode(self, text_ids: torch.Tensor) -> MingMllmOutput:
        """Full prefill: chat-templated text ids [L] → query states (connector input) and directvlm (DiT caption 2)."""
        text_ids = text_ids.reshape(-1).long()
        text_len = len(text_ids)
        x, pos_embeds, image_mask = self.prepare_inputs(text_ids)
        rows = self.text_rows_padded(text_len, x.shape[1])

        # hidden_states[i] of the reference is the output of layer i - 1, and the last one that of the final norm
        selected = {}
        for i in range(1, self.cfg.num_layers + 1):
            x = self.layers[i - 1].forward(x, pos_embeds=pos_embeds, image_mask=image_mask)
            if i == self.cfg.num_layers:
                x = self.norm.forward(x)
            if i in self.cfg.selected_layers:
                selected[i] = x[:, :rows, :]

        norm, linear = self.proj_directvlm[0], self.proj_directvlm[1]
        directvlm = linear.forward(norm.forward(ttnn.concat([selected[i] for i in self.cfg.selected_layers], dim=-1)))
        return MingMllmOutput(self._query_rows(x, text_len), directvlm, text_len)
