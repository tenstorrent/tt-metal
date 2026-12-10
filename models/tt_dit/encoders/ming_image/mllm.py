# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image MLLM text encoder (BailingMoeV2, 20 layers) prefill and proj_directvlm on a mesh.

The text-to-image prefill sequence is [chat-template text (L tokens), <image_start>, 256 query tokens,
<image_end>]: S = L + 258. The query tokens are learned embeddings (`query_tokens_dict.16x16` in the checkpoint's
mlp/ folder) placed at the <image_patch> positions. Outputs:

- the final-norm hidden states of the 256 query tokens (the connector's input, before proj_in);
- proj_directvlm(cat(hidden_states[5], [12], [20]) at the L text positions): RMSNorm(eps 1e-5) + Linear
  6144 -> 3840, the DiT's second caption input.

Layout: the hidden states are replicated on every device as [1, 1, S_pad, 2048] bf16 (S_pad = S rounded up to a
tile; the padding rows sit after the sequence, so causal attention keeps them out of the real rows). Attention and
the dense layer-0 MLP run replicated (the MLLM runs once per image at ~330 tokens, where collectives would cost more
than they save); the 256 routed experts of each MoE layer are sharded 8 per device (`ops.MingSparseExperts`), with
one all-reduce per MoE layer. The routing stays on the device: each device runs its 8 experts on every row and
combines them with the routing weights (`forward_dense`), so a prefill has no host round trip and no shape that
depends on the routing or the prompt length within a tile bucket (a new prompt hits the program cache). The 1c path
(routing read back per layer, experts on their gathered tokens) gives bit-identical results and is kept behind
`host_routing` (MING_MLLM_HOST_ROUTING=1).

Precision follows the reference: bf16 weights and activations, fp32 router (`ops.MingMoeGate`), HiFi4 matmuls
with fp32 accumulation. Partial rotary (first 64 of 128 head dims) is applied as full-width rotate_half under a
head-dim permutation folded into the q/k projection and q/k-norm weights (`ops.partial_rope_head_permutation`).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn

from ...layers.linear import Linear
from ...layers.module import Module
from ...layers.normalization import RMSNorm
from ...parallel.manager import CCLManager
from ...utils import tensor as tensor_utils
from . import ops

TILE = 32
# proj_directvlm runs on the first L rows rounded up to this, so its shapes do not change with the prompt length
TEXT_BUCKET = 128


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _hifi4(mesh_device: ttnn.MeshDevice) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


# ---------------------------------------------------------------------------------------------------
# config and checkpoint
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MingMllmConfig:
    hidden_size: int = 2048
    num_layers: int = 20
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 5120
    moe_intermediate_size: int = 512
    num_experts: int = 256
    top_k: int = 8
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5
    first_k_dense_replace: int = 1
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.5
    rope_theta: float = 600000.0
    mrope_section: tuple[int, ...] = (8, 12, 12)
    image_patch_token: int = 157157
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
        scale = mlp["img_gen_scales"][-1]
        if llm["rope_scaling"]["type"] != "video_rope" or llm["router_type"] != "MultiRouter":
            msg = f"unsupported rope {llm['rope_scaling']} / router {llm['router_type']}"
            raise ValueError(msg)
        return cls(
            hidden_size=llm["hidden_size"],
            num_layers=llm["num_hidden_layers"],
            num_heads=llm["num_attention_heads"],
            num_kv_heads=llm["num_key_value_heads"],
            head_dim=llm["head_dim"],
            intermediate_size=llm["intermediate_size"],
            moe_intermediate_size=llm["moe_intermediate_size"],
            num_experts=llm["num_experts"],
            top_k=llm["num_experts_per_tok"],
            n_group=llm["n_group"],
            topk_group=llm["topk_group"],
            routed_scaling_factor=llm["routed_scaling_factor"],
            first_k_dense_replace=llm["first_k_dense_replace"],
            rms_norm_eps=llm["rms_norm_eps"],
            partial_rotary_factor=llm["partial_rotary_factor"],
            rope_theta=float(llm["rope_theta"]),
            image_patch_token=llm["image_patch_token"],
            image_start_token=llm["image_start_token"],
            image_end_token=llm["image_end_token"],
            num_query_tokens=scale * scale,
            selected_layers=tuple(mlp["selected_hidden_states_layers"]),
            directvlm_dim=mlp["diffusion_inner_dim"],
        )


class MingCheckpoint:
    """Reads tensors of the Ming-Image-0.2-Design checkpoint (mllm/ shards and mlp/model.safetensors)."""

    MLLM_PREFIX = "model.model."

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.mllm_index = json.loads((self.root / "mllm" / "model.safetensors.index.json").read_text())["weight_map"]

    def mllm(self, prefix: str) -> dict[str, torch.Tensor]:
        """All mllm tensors under `model.model.{prefix}`, keyed without that prefix."""
        from safetensors import safe_open  # noqa: PLC0415

        full = self.MLLM_PREFIX + prefix
        by_file: dict[str, list[str]] = {}
        for key, filename in self.mllm_index.items():
            if key.startswith(full):
                by_file.setdefault(filename, []).append(key)
        out = {}
        for filename, keys in by_file.items():
            with safe_open(str(self.root / "mllm" / filename), framework="pt") as f:
                for key in keys:
                    out[key[len(full) :]] = f.get_tensor(key)
        return out

    def mlp(self, keys: list[str]) -> dict[str, torch.Tensor]:
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(str(self.root / "mlp" / "model.safetensors"), framework="pt") as f:
            return {key: f.get_tensor(key) for key in keys}


# ---------------------------------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------------------------------


class MingMllmAttention(Module):
    """Causal GQA (16 q / 4 kv heads) with q/k RMSNorm and partial video_rope; weights replicated."""

    def __init__(self, cfg: MingMllmConfig, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.cfg = cfg
        self.mesh_device = mesh_device
        self.compute_kernel_config = _hifi4(mesh_device)
        qkv_out = (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim
        self.query_key_value = Linear(
            cfg.hidden_size, qkv_out, bias=False, mesh_device=mesh_device, compute_kernel_config=self.compute_kernel_config
        )
        self.q_norm = RMSNorm(cfg.head_dim, norm_eps=cfg.rms_norm_eps, bias=False, mesh_device=mesh_device)
        self.k_norm = RMSNorm(cfg.head_dim, norm_eps=cfg.rms_norm_eps, bias=False, mesh_device=mesh_device)
        self.dense = Linear(
            cfg.num_heads * cfg.head_dim,
            cfg.hidden_size,
            bias=False,
            mesh_device=mesh_device,
            compute_kernel_config=self.compute_kernel_config,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        cfg = self.cfg
        perm = ops.partial_rope_head_permutation(cfg.head_dim, cfg.rope_dim)
        if "query_key_value.weight" in state:
            w = state["query_key_value.weight"].reshape(cfg.num_heads + 2 * cfg.num_kv_heads, cfg.head_dim, -1)
            qk = cfg.num_heads + cfg.num_kv_heads
            w = torch.cat([w[:qk, perm], w[qk:]], dim=0)
            state["query_key_value.weight"] = w.reshape(-1, w.shape[-1])
        for name in ("q_norm.weight", "k_norm.weight"):
            if name in state:
                state[name] = state[name][perm]

    def forward(self, x: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, S, H] → [1, 1, S, H]; cos/sin [1, 1, S, head_dim] in the permuted head-dim order."""
        cfg = self.cfg
        seq_len = x.shape[2]
        qkv = self.query_key_value.forward(x)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        q = self.q_norm.forward(q, compute_kernel_config=self.compute_kernel_config)
        k = self.k_norm.forward(k, compute_kernel_config=self.compute_kernel_config)
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
        k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)

        chunk = next(c for c in (128, 64, 32) if seq_len % c == 0)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
            q_chunk_size=chunk,
            k_chunk_size=chunk,
            exp_approx_mode=False,
        )
        out = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=1.0 / math.sqrt(cfg.head_dim),
            program_config=program_config,
            compute_kernel_config=self.compute_kernel_config,
        )
        out = ttnn.transformer.concatenate_heads(out)  # [1, S, heads * head_dim]
        out = ttnn.reshape(out, (1, 1, seq_len, cfg.num_heads * cfg.head_dim))
        return self.dense.forward(out)


class MingMllmDenseMlp(Module):
    """SwiGLU MLP (layer 0), weights replicated."""

    def __init__(self, cfg: MingMllmConfig, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        ckc = _hifi4(mesh_device)
        h, i = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = Linear(h, i, bias=False, mesh_device=mesh_device, compute_kernel_config=ckc)
        self.up_proj = Linear(h, i, bias=False, mesh_device=mesh_device, compute_kernel_config=ckc)
        self.down_proj = Linear(i, h, bias=False, mesh_device=mesh_device, compute_kernel_config=ckc)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self.down_proj.forward(ttnn.mul(ttnn.silu(self.gate_proj.forward(x)), self.up_proj.forward(x)))


class _LayerNorms(Module):
    def __init__(self, cfg: MingMllmConfig, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, norm_eps=cfg.rms_norm_eps, bias=False, mesh_device=mesh_device)
        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size, norm_eps=cfg.rms_norm_eps, bias=False, mesh_device=mesh_device
        )

    def forward(self) -> None:  # holder of the two norms; the decoder layer calls them
        raise NotImplementedError


class MingRouting:
    """Routing of one MoE layer as used: expert ids [S, top_k] and weights [S, top_k] (real tokens only).

    With device routing the ids and weights stay on the device ([1, 1, S_pad, top_k]) and are read back only
    when `indices` / `weights` is asked for (tests, diagnostics).
    """

    def __init__(
        self,
        *,
        indices: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        tt_indices: ttnn.Tensor | None = None,
        tt_weights: ttnn.Tensor | None = None,
        seq_len: int | None = None,
        stats: dict | None = None,
    ) -> None:
        self._indices = indices
        self._weights = weights
        self.tt_indices = tt_indices
        self.tt_weights = tt_weights
        self.seq_len = seq_len
        self.stats = stats or {}

    @property
    def indices(self) -> torch.Tensor:
        if self._indices is None:
            t = tensor_utils.to_torch(self.tt_indices)
            self._indices = t.reshape(-1, t.shape[-1])[: self.seq_len].long()
        return self._indices

    @property
    def weights(self) -> torch.Tensor:
        if self._weights is None:
            t = tensor_utils.to_torch(self.tt_weights).float()
            self._weights = t.reshape(-1, t.shape[-1])[: self.seq_len]
        return self._weights


class MingMllmDecoderLayer:
    """One BailingMoeV2 decoder layer: attention + (dense MLP for layer < first_k_dense_replace, else MoE)."""

    def __init__(
        self,
        cfg: MingMllmConfig,
        layer_idx: int,
        state: dict[str, torch.Tensor],
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
    ) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.mesh_device = mesh_device
        self.compute_kernel_config = _hifi4(mesh_device)
        self.is_moe = layer_idx >= cfg.first_k_dense_replace

        self.attention = MingMllmAttention(cfg, mesh_device=mesh_device)
        self.attention.load_torch_state_dict({k[len("attention.") :]: v for k, v in state.items() if k.startswith("attention.")})
        self.norms = _LayerNorms(cfg, mesh_device=mesh_device)
        self.norms.load_torch_state_dict(
            {k: v for k, v in state.items() if k.startswith(("input_layernorm.", "post_attention_layernorm."))}
        )
        if self.is_moe:
            self.gate = ops.MingMoeGate(
                mesh_device=mesh_device,
                text_weight=state["mlp.gate.weight"],
                text_bias=state["mlp.gate.expert_bias"],
                image_weight=state["mlp.image_gate.weight"],
                image_bias=state["mlp.image_gate.expert_bias"],
                n_group=cfg.n_group,
                topk_group=cfg.topk_group,
                top_k=cfg.top_k,
                routed_scaling_factor=cfg.routed_scaling_factor,
            )
            experts = ops.expert_weights_from_state_dict(state, "mlp.", cfg.num_experts)
            self.experts = ops.MingSparseExperts(mesh_device=mesh_device, ccl_manager=ccl_manager, **experts)
            self.mlp = None
        else:
            self.mlp = MingMllmDenseMlp(cfg, mesh_device=mesh_device)
            self.mlp.load_torch_state_dict({k[len("mlp.") :]: v for k, v in state.items() if k.startswith("mlp.")})

    def _route(
        self, h: ttnn.Tensor, image_mask: ttnn.Tensor, seq_len: int, forced_indices: torch.Tensor | None
    ) -> MingRouting:
        """Router on device; indices and weights read back to the host (one round trip)."""
        cfg = self.cfg
        padded = h.shape[2]
        if forced_indices is None:
            tt_w, tt_idx = self.gate.forward(h, image_mask)
            idx = tensor_utils.to_torch(tt_idx).reshape(padded, cfg.top_k)[:seq_len].long()
            w = tensor_utils.to_torch(tt_w).float().reshape(padded, cfg.top_k)[:seq_len]
            return MingRouting(indices=idx, weights=w)
        # diagnostic: the given expert sets, weighted by this layer's own (device) router scores
        logits, _ = self.gate.select_logits_and_bias(h, image_mask)
        scores = torch.sigmoid(tensor_utils.to_torch(logits).float().reshape(padded, -1)[:seq_len])
        idx = forced_indices.long()
        w = scores.gather(-1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
        return MingRouting(indices=idx, weights=w)

    def _route_on_device(
        self, h: ttnn.Tensor, image_mask: ttnn.Tensor, seq_len: int, forced_indices: torch.Tensor | None
    ) -> MingRouting:
        """Router on device, routing kept on device (forced expert sets are uploaded with their weights)."""
        if forced_indices is None:
            tt_w, tt_idx = self.gate.forward(h, image_mask)
            return MingRouting(tt_indices=tt_idx, tt_weights=tt_w, seq_len=seq_len)
        r = self._route(h, image_mask, seq_len, forced_indices)
        padded = h.shape[2]
        pad = (0, 0, 0, padded - seq_len)
        idx = torch.nn.functional.pad(r.indices.float(), pad).reshape(1, 1, padded, -1)
        w = torch.nn.functional.pad(r.weights.float(), pad).reshape(1, 1, padded, -1)  # padding rows: weight 0
        tt_idx = tensor_utils.from_torch(idx, device=self.mesh_device, dtype=ttnn.float32)
        tt_w = tensor_utils.from_torch(w, device=self.mesh_device, dtype=ttnn.float32)
        return MingRouting(indices=r.indices, weights=r.weights, tt_indices=tt_idx, tt_weights=tt_w, seq_len=seq_len)

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        image_mask: ttnn.Tensor | None,
        seq_len: int,
        forced_indices: torch.Tensor | None = None,
        host_routing: bool = False,
    ) -> tuple[ttnn.Tensor, MingRouting | None]:
        """x [1, 1, S_pad, H] → (x, routing); seq_len is the number of real rows.

        By default the routing stays on the device (every local expert runs on every row, combined by the
        routing weights: no host round trip, no routing-dependent shapes). host_routing=True reads the routing
        back and runs each expert only on its gathered tokens (the 1c path; same results).
        """
        ckc = self.compute_kernel_config
        h = self.norms.input_layernorm.forward(x, compute_kernel_config=ckc)
        x = ttnn.add(x, self.attention.forward(h, cos, sin))
        h = self.norms.post_attention_layernorm.forward(x, compute_kernel_config=ckc)
        if not self.is_moe:
            return ttnn.add(x, self.mlp.forward(h)), None
        if not host_routing:
            routing = self._route_on_device(h, image_mask, seq_len, forced_indices)
            return ttnn.add(x, self.experts.forward_dense(h, routing.tt_weights, routing.tt_indices)), routing
        t0 = time.perf_counter()
        routing = self._route(h, image_mask, seq_len, forced_indices)  # waits for the device up to the router
        t1 = time.perf_counter()
        plan = self.experts.plan(routing.indices, routing.weights, h.shape[2])
        routing.stats = dict(plan.stats, route_wait_s=t1 - t0, plan_s=time.perf_counter() - t1)
        return ttnn.add(x, self.experts.forward(h, plan)), routing


class MingDirectVlmProjection(Module):
    """proj_directvlm: RMSNorm(eps 1e-5, affine) + Linear(6144 -> 3840, bias), bf16 weights."""

    def __init__(self, in_dim: int, out_dim: int, *, eps: float, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.compute_kernel_config = _hifi4(mesh_device)
        self.norm = RMSNorm(in_dim, norm_eps=eps, bias=False, mesh_device=mesh_device)
        self.linear = Linear(in_dim, out_dim, bias=True, mesh_device=mesh_device, compute_kernel_config=self.compute_kernel_config)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # nn.Sequential(RMSNorm, Linear) keys; the reference casts the fp32 checkpoint to bf16
        for src, dst in (("0.weight", "norm.weight"), ("1.weight", "linear.weight"), ("1.bias", "linear.bias")):
            if src in state:
                state[dst] = state.pop(src).bfloat16()

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self.linear.forward(self.norm.forward(x, compute_kernel_config=self.compute_kernel_config))


# ---------------------------------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------------------------------


@dataclass
class MingMllmInputs:
    """Host-prepared prefill inputs for one prompt."""

    input_ids: torch.Tensor  # [S] text ids + <start> + 256 x <patch> + <end>
    inputs_embeds: torch.Tensor  # [S, H] bf16, query tokens at the <patch> rows
    image_mask: torch.Tensor  # [S] bool, True at the query tokens (image gate)
    position_ids: torch.Tensor  # [3, S] video_rope positions
    text_len: int


@dataclass
class MingMllmOutput:
    """Device outputs (all replicated on every device, bf16, tile layout).

    query_states: [1, 1, 256, H] final-norm states of the query tokens (connector input, before proj_in).
    directvlm_padded: [1, 1, L_pad, 3840] proj_directvlm output at the first L_pad rows (L_pad = L rounded up
        to TEXT_BUCKET, so its shape does not depend on the prompt length); rows >= L are not text. The DiT's
        cap_feats_2 is its first L rows (`directvlm`, a device slice; the pipeline slices on the host).
    hidden_states: {i: [1, 1, S_pad, H]} the kept entries of the reference's hidden_states tuple
        ([0] embeddings, [i] output of layer i-1, [num_layers] final norm); rows >= seq_len are padding.
    routing: {layer: MingRouting} for the MoE layers run.
    """

    query_states: ttnn.Tensor | None
    directvlm_padded: ttnn.Tensor | None
    hidden_states: dict[int, ttnn.Tensor]
    routing: dict[int, MingRouting]
    seq_len: int
    text_len: int
    _directvlm: ttnn.Tensor | None = None

    @property
    def directvlm(self) -> ttnn.Tensor | None:
        """[1, 1, L, 3840] proj_directvlm at the L text positions (DiT cap_feats_2), or None."""
        if self._directvlm is None and self.directvlm_padded is not None:
            self._directvlm = MingMllm._rows(self.directvlm_padded, 0, self.text_len)
        return self._directvlm


class MingMllm:
    """BailingMoeV2 prefill for Ming-Image text-to-image conditioning, plus proj_directvlm.

    Entry points: `MingMllm.from_checkpoint(root, mesh_device=..., ccl_manager=...)`, then
    `encode(text_ids)` (host token ids of the chat-templated prompt, [L]) → MingMllmOutput.
    `layers` restricts which decoder layers are loaded (for per-layer tests); `forward_layers` runs a
    subset from given hidden states.
    """

    def __init__(
        self,
        cfg: MingMllmConfig,
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        layers: dict[int, MingMllmDecoderLayer],
        word_embeddings: torch.Tensor | None,
        query_tokens: torch.Tensor | None,
        final_norm: RMSNorm | None,
        directvlm: MingDirectVlmProjection | None,
    ) -> None:
        self.cfg = cfg
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.layers = layers
        self.word_embeddings = word_embeddings  # host [V, H] bf16: the lookup runs on the host
        self.query_tokens = query_tokens  # host [256, H] bf16
        self.final_norm = final_norm
        self.directvlm = directvlm
        self.compute_kernel_config = _hifi4(mesh_device)
        # True: read each MoE layer's routing back and run the experts on their gathered tokens (the 1c path,
        # 19 host round trips); False: routing stays on the device (same results)
        self.host_routing = os.environ.get("MING_MLLM_HOST_ROUTING", "0") == "1"

    @classmethod
    def from_checkpoint(
        cls,
        root: str | Path,
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        layers: list[int] | None = None,
        with_embeddings: bool = True,
        with_final_norm: bool = True,
        with_directvlm: bool = True,
    ) -> MingMllm:
        cfg = MingMllmConfig.from_checkpoint(root)
        ckpt = MingCheckpoint(root)
        layer_ids = list(range(cfg.num_layers)) if layers is None else list(layers)
        decoder = {}
        for i in layer_ids:
            state = ckpt.mllm(f"layers.{i}.")
            decoder[i] = MingMllmDecoderLayer(cfg, i, state, mesh_device=mesh_device, ccl_manager=ccl_manager)
            del state
        word_embeddings = query_tokens = None
        if with_embeddings:
            word_embeddings = ckpt.mllm("word_embeddings.")["weight"]
            key = f"query_tokens_dict.{int(math.isqrt(cfg.num_query_tokens))}x{int(math.isqrt(cfg.num_query_tokens))}"
            query_tokens = ckpt.mlp([key])[key].bfloat16()
        final_norm = None
        if with_final_norm:
            final_norm = RMSNorm(cfg.hidden_size, norm_eps=cfg.rms_norm_eps, bias=False, mesh_device=mesh_device)
            final_norm.load_torch_state_dict(ckpt.mllm("norm."))
        directvlm = None
        if with_directvlm:
            directvlm = MingDirectVlmProjection(
                cfg.hidden_size * len(cfg.selected_layers), cfg.directvlm_dim, eps=cfg.directvlm_eps, mesh_device=mesh_device
            )
            directvlm.load_torch_state_dict(
                {k[len("proj_directvlm.") :]: v for k, v in ckpt.mlp(["proj_directvlm.0.weight", "proj_directvlm.1.weight", "proj_directvlm.1.bias"]).items()}
            )
        return cls(
            cfg,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            layers=decoder,
            word_embeddings=word_embeddings,
            query_tokens=query_tokens,
            final_norm=final_norm,
            directvlm=directvlm,
        )

    # --------------------------------------------------------------------------------------------
    # host-side input preparation
    # --------------------------------------------------------------------------------------------

    def prepare_inputs(self, text_ids: torch.Tensor) -> MingMllmInputs:
        """Chat-templated text ids [L] (or [1, L]) → the prefill sequence and its embeddings (host)."""
        cfg = self.cfg
        text_ids = text_ids.reshape(-1).long()
        text_len = text_ids.shape[0]
        nq = cfg.num_query_tokens
        input_ids = torch.cat(
            [
                text_ids,
                torch.tensor([cfg.image_start_token]),
                torch.full((nq,), cfg.image_patch_token),
                torch.tensor([cfg.image_end_token]),
            ]
        )
        image_mask = input_ids == cfg.image_patch_token
        embeds = None
        if self.word_embeddings is not None:
            embeds = self.word_embeddings[input_ids.clamp(0, self.word_embeddings.shape[0] - 1)].clone()
            embeds[image_mask] = self.query_tokens.to(embeds.dtype)
        position_ids = ops.video_rope_position_ids(text_len, nq)
        return MingMllmInputs(
            input_ids=input_ids, inputs_embeds=embeds, image_mask=image_mask, position_ids=position_ids, text_len=text_len
        )

    def device_tables(self, inputs: MingMllmInputs) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, int]:
        """Rope cos/sin [1, 1, S_pad, head_dim] (permuted order) and the image mask, uploaded once per prompt."""
        cfg = self.cfg
        seq_len = inputs.input_ids.shape[0]
        padded = _round_up(seq_len, TILE)
        cos, sin = ops.video_rope_cos_sin(
            inputs.position_ids,
            head_dim=cfg.head_dim,
            partial_rotary_factor=cfg.partial_rotary_factor,
            theta=cfg.rope_theta,
            mrope_section=cfg.mrope_section,
        )
        cos = torch.cat([cos, torch.ones(padded - seq_len, cfg.rope_dim, dtype=cos.dtype)])
        sin = torch.cat([sin, torch.zeros(padded - seq_len, cfg.rope_dim, dtype=sin.dtype)])
        cos, sin = ops.permuted_full_cos_sin(cos, sin, cfg.head_dim)
        tt_cos, tt_sin = ops.rope_tables_to_device(cos, sin, device=self.mesh_device)
        mask = torch.zeros(padded, dtype=torch.bool)
        mask[:seq_len] = inputs.image_mask
        tt_mask = ops.image_mask_to_device(mask, cfg.num_experts, device=self.mesh_device)
        return tt_cos, tt_sin, tt_mask, padded

    def hidden_to_device(self, x: torch.Tensor) -> ttnn.Tensor:
        """Host [S, H] → replicated [1, 1, S_pad, H] bf16 (zero padding rows)."""
        seq_len, hidden = x.shape
        padded = _round_up(seq_len, TILE)
        x = torch.nn.functional.pad(x.bfloat16(), (0, 0, 0, padded - seq_len))
        return tensor_utils.from_torch(x.reshape(1, 1, padded, hidden), device=self.mesh_device, dtype=ttnn.bfloat16)

    # --------------------------------------------------------------------------------------------
    # device forward
    # --------------------------------------------------------------------------------------------

    def forward_layers(
        self,
        x: ttnn.Tensor,
        inputs: MingMllmInputs,
        *,
        layers: list[int] | None = None,
        keep: set[int] | None = None,
        tables: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, int] | None = None,
        forced_routing: dict[int, torch.Tensor] | None = None,
    ) -> tuple[ttnn.Tensor, dict[int, ttnn.Tensor], dict[int, MingRouting]]:
        """Run decoder layers (default: all loaded, in order) on x [1, 1, S_pad, H].

        Returns the output, the kept hidden states (reference numbering: entry i is the input of layer i, so the
        output of layer i is entry i + 1) and the routing of each MoE layer. forced_routing maps a layer to
        expert ids [S, top_k] to use in place of the device router's choice (diagnostics).
        """
        seq_len = inputs.input_ids.shape[0]
        tt_cos, tt_sin, tt_mask, _ = tables if tables is not None else self.device_tables(inputs)
        layer_ids = sorted(self.layers) if layers is None else layers
        keep = keep or set()
        kept: dict[int, ttnn.Tensor] = {}
        routing: dict[int, MingRouting] = {}
        for i in layer_ids:
            if i in keep:
                kept[i] = x
            x, r = self.layers[i].forward(
                x,
                cos=tt_cos,
                sin=tt_sin,
                image_mask=tt_mask,
                seq_len=seq_len,
                forced_indices=None if forced_routing is None else forced_routing.get(i),
                host_routing=self.host_routing,
            )
            if r is not None:
                routing[i] = r
        if layer_ids and layer_ids[-1] + 1 in keep:
            kept[layer_ids[-1] + 1] = x
        return x, kept, routing

    @staticmethod
    def _rows(x: ttnn.Tensor, start: int, end: int) -> ttnn.Tensor:
        """Rows [start, end) of a [1, 1, S, D] tile tensor (exact copy)."""
        if start % TILE == 0:
            return ttnn.slice(x, [0, 0, start, 0], [1, 1, end, x.shape[3]])
        rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        rm = ttnn.slice(rm, [0, 0, start, 0], [1, 1, end, x.shape[3]])
        return ttnn.to_layout(rm, ttnn.TILE_LAYOUT)

    def project_directvlm(self, hidden_states: dict[int, ttnn.Tensor], text_len: int) -> ttnn.Tensor:
        """proj_directvlm(cat(hs[5], hs[12], hs[20])[:L]) → [1, 1, L, 3840]."""
        parts = [self._rows(hidden_states[i], 0, text_len) for i in self.cfg.selected_layers]
        return self.directvlm.forward(ttnn.concat(parts, dim=-1))

    def text_rows_padded(self, text_len: int, padded_len: int) -> int:
        """Rows of the directvlm input: L rounded up to TEXT_BUCKET (row-wise ops, so rows < L are unchanged)."""
        return min(_round_up(text_len, TEXT_BUCKET), padded_len)

    def query_rows(self, text_len: int) -> ttnn.Tensor:
        """Row indices [1, 256] uint32 of the query tokens (L + 1 ...), uploaded per prompt (fixed shape)."""
        start = text_len + 1
        rows = torch.arange(start, start + self.cfg.num_query_tokens, dtype=torch.int32).reshape(1, -1)
        return tensor_utils.from_torch(rows, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    @staticmethod
    def gather_rows(x: ttnn.Tensor, rows: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, S, D] tile, rows [1, N] uint32 → [1, 1, N, D] (exact copies; shape independent of the rows)."""
        _, _, seq_len, dim = x.shape
        table = ttnn.to_layout(ttnn.reshape(x, (seq_len, dim)), ttnn.ROW_MAJOR_LAYOUT)
        out = ttnn.embedding(rows, table, layout=ttnn.TILE_LAYOUT)  # [1, N, D]
        return ttnn.reshape(out, (1, 1, rows.shape[-1], dim))

    def device_inputs(self, inputs: MingMllmInputs) -> tuple[ttnn.Tensor, ...]:
        """The per-prompt device inputs of `prefill_device` (shapes fixed for a sequence bucket): embeddings
        [1, 1, S_pad, H], rope cos / sin, image mask, query row indices."""
        cos, sin, mask, _ = self.device_tables(inputs)
        return self.hidden_to_device(inputs.inputs_embeds), cos, sin, mask, self.query_rows(inputs.text_len)

    def prefill_device(
        self,
        x: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        image_mask: ttnn.Tensor,
        query_rows: ttnn.Tensor,
        *,
        directvlm_rows: int,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """The prefill as device ops only (traceable; device routing): `device_inputs` → (query states
        [1, 1, 256, H], proj_directvlm of the first directvlm_rows rows [1, 1, directvlm_rows, 3840]).
        Same ops as `encode`."""
        if self.host_routing:
            msg = "prefill_device needs device routing"
            raise RuntimeError(msg)
        cfg = self.cfg
        kept = {}
        for i in sorted(self.layers):
            if i in cfg.selected_layers:
                kept[i] = x
            x, _ = self.layers[i].forward(x, cos=cos, sin=sin, image_mask=image_mask, seq_len=x.shape[2])
        x = self.final_norm.forward(x, compute_kernel_config=self.compute_kernel_config)
        kept[cfg.num_layers] = x
        query_states = self.gather_rows(x, query_rows)
        parts = [self._rows(kept[i], 0, directvlm_rows) for i in cfg.selected_layers]
        return query_states, self.directvlm.forward(ttnn.concat(parts, dim=-1))

    def encode(
        self,
        text_ids: torch.Tensor | None = None,
        *,
        inputs: MingMllmInputs | None = None,
        inputs_embeds: torch.Tensor | None = None,
        forced_routing: dict[int, torch.Tensor] | None = None,
        keep_hidden_states: set[int] | None = None,
    ) -> MingMllmOutput:
        """Full prefill: text ids [L] → query states (connector input) and directvlm (DiT caption 2).

        inputs_embeds [S, H] overrides the host embedding lookup (tests feed the reference's).
        """
        cfg = self.cfg
        if inputs is None:
            inputs = self.prepare_inputs(text_ids)
        embeds = inputs.inputs_embeds if inputs_embeds is None else inputs_embeds
        seq_len = inputs.input_ids.shape[0]
        text_len = inputs.text_len
        keep = set(cfg.selected_layers) | set(keep_hidden_states or ())
        last = cfg.num_layers

        x = self.hidden_to_device(embeds)
        x, kept, routing = self.forward_layers(
            x, inputs, keep={k for k in keep if k < last}, forced_routing=forced_routing
        )
        x = self.final_norm.forward(x, compute_kernel_config=self.compute_kernel_config)
        kept[last] = x

        query_states = self.gather_rows(x, self.query_rows(text_len))
        directvlm = None
        if self.directvlm is not None:
            rows = self.text_rows_padded(text_len, x.shape[2])
            directvlm = self.directvlm.forward(ttnn.concat([self._rows(kept[i], 0, rows) for i in cfg.selected_layers], dim=-1))
        return MingMllmOutput(
            query_states=query_states,
            directvlm_padded=directvlm,
            hidden_states=kept,
            routing=routing,
            seq_len=seq_len,
            text_len=text_len,
        )


__all__ = [
    "MingCheckpoint",
    "MingDirectVlmProjection",
    "MingMllm",
    "MingMllmAttention",
    "MingMllmConfig",
    "MingMllmDecoderLayer",
    "MingMllmInputs",
    "MingMllmOutput",
    "MingRouting",
]
