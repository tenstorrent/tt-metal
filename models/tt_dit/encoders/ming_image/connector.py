# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image connector path, run once per image.

    MLLM final states at the 256 query tokens [1, 256, 2048]
      -> proj_in (Linear + bias, 2048 -> 1536)
      -> connector Qwen2 (28 decoder layers, hidden 1536, 12 q / 2 kv heads of 128 with QKV bias, 1D RoPE
         theta 1e6, SwiGLU 1536 -> 8960, RMSNorm eps 1e-6, bidirectional attention), final norm
      -> proj_out (Linear + bias, 1536 -> 2560)                 = the DiT's cap_embedder input

Reference: `BailingMM2NativeForConditionalGeneration.get_condition_embeds_for_image_gen` (Ming-Image
modeling_bailingmm2.py). `connector_norm` is false for 0.2-Design (no L2 normalize) and the
ConditionedTransformer mlp is Identity, so proj_out's output goes to the DiT as is.

The connector is small (1.3B parameters, 256 tokens), so every device of the mesh holds the whole model and
runs it redundantly: no collectives, and the output is replicated, ready for any DiT layout. Its attention
logits reach |logit| ~ 7400 (no qk-norm), beyond what the SDPA kernels hold in their bf16 score stage, so it
uses the dense fp32 composite `dense_attention_fp32` (stage 1b).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import torch

import ttnn

from ...layers.linear import Linear
from ...layers.module import Module, ModuleList
from ...layers.normalization import RMSNorm
from ...models.transformers.ming_image.ops import dense_attention_fp32
from ...utils import tensor as tensor_utils
from .ops import rope_tables_to_device

NUM_QUERY_TOKENS = 256  # img_gen_scales [16] -> 16 x 16 learned query tokens


@dataclass(frozen=True, kw_only=True)
class MingConnectorConfig:
    llm_hidden_size: int = 2048
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_layers: int = 28
    num_heads: int = 12
    num_kv_heads: int = 2
    head_dim: int = 128
    rope_theta: float = 1e6
    norm_eps: float = 1e-6
    out_size: int = 2560
    # Precision options. The reference runs in bf16 throughout; on device an fp32 residual stream (adds and the
    # o/down projections' outputs) and HiFi4 linears halve the error vs an fp32 reference (28 layers: 0.53% ->
    # 0.33% RMSE/std at the connector output) for ~2 ms (46 -> 48 ms), so they are the default.
    residual_fp32: bool = True
    linear_fidelity: str = "hifi4"  # math fidelity of every linear (bf16 weights, fp32 accumulation)

    @classmethod
    def from_checkpoint(cls, weights_dir: str | Path, **overrides) -> MingConnectorConfig:
        weights_dir = Path(weights_dir)
        c = json.loads((weights_dir / "connector" / "config.json").read_text())
        m = json.loads((weights_dir / "mlp" / "config.json").read_text())
        top = json.loads((weights_dir / "config.json").read_text())
        if m.get("connector_norm", True):
            msg = "connector_norm (L2 normalize after proj_out) is not implemented"
            raise NotImplementedError(msg)
        if m.get("img_gen_scales") != [16]:
            msg = f"only img_gen_scales [16] is supported, got {m.get('img_gen_scales')}"
            raise NotImplementedError(msg)
        kwargs = dict(
            llm_hidden_size=top["llm_config"]["hidden_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rope_theta=c["rope_theta"],
            norm_eps=c["rms_norm_eps"],
            out_size=m["diffusion_c_input_dim"],
        )
        return cls(**{**kwargs, **overrides})


def _compute_config(mesh_device: ttnn.MeshDevice, fidelity: str) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity={"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[fidelity],
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def connector_rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen2 1D rotary tables (seq_len, head_dim), positions 0..seq_len-1: fp32 angles, cast to bf16 as the
    reference does (cos/sin take the hidden-state dtype)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len).float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


class _RmsNorm(RMSNorm):
    """RMSNorm (no bias) that accepts a bf16 or fp32 input and returns bf16."""

    def __init__(self, dim: int, *, eps: float, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__(dim, norm_eps=eps, bias=False, mesh_device=mesh_device)
        self._ckc = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        out = ttnn.rms_norm(x, epsilon=self.norm_eps, weight=self.weight.data, compute_kernel_config=self._ckc)
        return out if out.dtype == ttnn.bfloat16 else ttnn.typecast(out, ttnn.bfloat16)


class ConnectorAttention(Module):
    def __init__(self, config: MingConnectorConfig, *, mesh_device: ttnn.MeshDevice, ckc) -> None:
        super().__init__()
        self._heads = config.num_heads
        self._kv_heads = config.num_kv_heads
        self._head_dim = config.head_dim
        self._ckc = ckc
        qkv_size = (config.num_heads + 2 * config.num_kv_heads) * config.head_dim
        self.qkv_proj = Linear(config.hidden_size, qkv_size, bias=True, mesh_device=mesh_device, compute_kernel_config=ckc)
        self.o_proj = Linear(
            config.num_heads * config.head_dim, config.hidden_size, bias=False, mesh_device=mesh_device,
            compute_kernel_config=ckc,
        )  # fmt: skip

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # [q heads | k heads | v heads], the layout nlp_create_qkv_heads splits
        for t in ("weight", "bias"):
            names = [f"{n}_proj.{t}" for n in ("q", "k", "v")]
            if all(n in state for n in names):
                state[f"qkv_proj.{t}"] = torch.cat([state.pop(n) for n in names], dim=0)

    def forward(self, x: ttnn.Tensor, *, cos: ttnn.Tensor, sin: ttnn.Tensor, out_dtype) -> ttnn.Tensor:
        qkv = self.qkv_proj.forward(x)  # [1, S, (12 + 2 + 2) * 128]
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            ttnn.unsqueeze(qkv, 1),
            num_heads=self._heads,
            num_kv_heads=self._kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
        k = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
        out = dense_attention_fp32(q, k, v)  # bidirectional: no mask
        out = ttnn.transformer.concatenate_heads(out)  # [1, S, 12 * 128]
        return self.o_proj.forward(out, dtype=out_dtype)


class ConnectorMlp(Module):
    def __init__(self, config: MingConnectorConfig, *, mesh_device: ttnn.MeshDevice, ckc) -> None:
        super().__init__()
        d, f = config.hidden_size, config.intermediate_size
        self.gate_proj = Linear(d, f, bias=False, mesh_device=mesh_device, compute_kernel_config=ckc)
        self.up_proj = Linear(d, f, bias=False, mesh_device=mesh_device, compute_kernel_config=ckc)
        self.down_proj = Linear(f, d, bias=False, mesh_device=mesh_device, compute_kernel_config=ckc)

    def forward(self, x: ttnn.Tensor, *, out_dtype) -> ttnn.Tensor:
        h = ttnn.multiply(ttnn.silu(self.gate_proj.forward(x)), self.up_proj.forward(x))
        return self.down_proj.forward(h, dtype=out_dtype)


class ConnectorLayer(Module):
    """Qwen2DecoderLayer with bidirectional attention."""

    def __init__(self, config: MingConnectorConfig, *, mesh_device: ttnn.MeshDevice, ckc) -> None:
        super().__init__()
        self.input_layernorm = _RmsNorm(config.hidden_size, eps=config.norm_eps, mesh_device=mesh_device)
        self.self_attn = ConnectorAttention(config, mesh_device=mesh_device, ckc=ckc)
        self.post_attention_layernorm = _RmsNorm(config.hidden_size, eps=config.norm_eps, mesh_device=mesh_device)
        self.mlp = ConnectorMlp(config, mesh_device=mesh_device, ckc=ckc)
        self._residual_dtype = ttnn.float32 if config.residual_fp32 else ttnn.bfloat16

    def forward(self, x: ttnn.Tensor, *, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, S, hidden] in the residual dtype (bf16, or fp32 with residual_fp32)."""
        h = self.self_attn.forward(self.input_layernorm.forward(x), cos=cos, sin=sin, out_dtype=self._residual_dtype)
        x = ttnn.add(x, h)
        ttnn.deallocate(h)
        h = self.mlp.forward(self.post_attention_layernorm.forward(x), out_dtype=self._residual_dtype)
        x = ttnn.add(x, h)
        ttnn.deallocate(h)
        return x


class MingConnector(Module):
    """proj_in -> connector Qwen2 (28 bidirectional layers, final norm) -> proj_out, replicated on every device.

    forward(query_states [1, 256, 2048] bf16 replicated) -> [1, 256, 2560] bf16 replicated.
    """

    def __init__(self, config: MingConnectorConfig, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.config = config
        self._device = mesh_device
        ckc = _compute_config(mesh_device, config.linear_fidelity)
        self.proj_in = Linear(config.llm_hidden_size, config.hidden_size, bias=True, mesh_device=mesh_device, compute_kernel_config=ckc)
        self.layers = ModuleList(
            ConnectorLayer(config, mesh_device=mesh_device, ckc=ckc) for _ in range(config.num_layers)
        )
        self.norm = _RmsNorm(config.hidden_size, eps=config.norm_eps, mesh_device=mesh_device)
        self.proj_out = Linear(config.hidden_size, config.out_size, bias=True, mesh_device=mesh_device, compute_kernel_config=ckc)
        self._rope_cache: dict[int, tuple[ttnn.Tensor, ttnn.Tensor]] = {}

    def set_precision(self, *, residual_fp32: bool, linear_fidelity: str) -> None:
        """Switch the precision options without reloading the weights."""
        ckc = _compute_config(self._device, linear_fidelity)
        for linear in (self.proj_in, self.proj_out):
            linear.compute_config = ckc
        for layer in self.layers:
            layer._residual_dtype = ttnn.float32 if residual_fp32 else ttnn.bfloat16  # noqa: SLF001
            for linear in (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                linear.compute_config = ckc
        self.config = replace(self.config, residual_fp32=residual_fp32, linear_fidelity=linear_fidelity)

    def _rope(self, seq_len: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        if seq_len not in self._rope_cache:
            cos, sin = connector_rope_cos_sin(seq_len, self.config.head_dim, self.config.rope_theta)
            self._rope_cache[seq_len] = rope_tables_to_device(cos, sin, device=self._device)
        return self._rope_cache[seq_len]

    def forward(self, query_states: ttnn.Tensor, *, output_intermediates: bool = False):
        """query_states: [1, 256, llm_hidden] bf16. Returns [1, 256, out_size] bf16, or with
        output_intermediates (proj_in_out, connector_out, proj_out_out)."""
        _, seq_len, _ = query_states.shape
        cos, sin = self._rope(seq_len)
        x = self.proj_in.forward(query_states)
        proj_in_out = x
        if self.config.residual_fp32:
            x = ttnn.typecast(x, ttnn.float32)
        for layer in self.layers:
            x = layer.forward(x, cos=cos, sin=sin)
        connector_out = self.norm.forward(x)  # hidden_states[-1] = final norm output
        out = self.proj_out.forward(connector_out)
        if output_intermediates:
            return proj_in_out, connector_out, out
        return out

    def forward_layer(self, index: int, x: ttnn.Tensor) -> ttnn.Tensor:
        """One decoder layer on x [1, S, hidden] bf16 (for tests); returns bf16."""
        cos, sin = self._rope(x.shape[1])
        if self.config.residual_fp32:
            x = ttnn.typecast(x, ttnn.float32)
        out = self.layers[index].forward(x, cos=cos, sin=sin)
        return out if out.dtype == ttnn.bfloat16 else ttnn.typecast(out, ttnn.bfloat16)


def select_query_states(hidden_states: ttnn.Tensor, start: int, num_tokens: int = NUM_QUERY_TOKENS) -> ttnn.Tensor:
    """The query-token rows [1, num_tokens, D] of the MLLM's final states [1, S, D] (the gen mask of the reference:
    the query tokens are contiguous, right after <image_start>, i.e. start = L_text + 1)."""
    _, _, dim = hidden_states.shape
    return ttnn.slice(hidden_states, [0, start, 0], [1, start + num_tokens, dim])


def query_token_start(mllm_input_ids: torch.Tensor, image_patch_token: int, num_tokens: int = NUM_QUERY_TOKENS) -> int:
    """Index of the first query token in the MLLM input ids [1, S]; checks the block is contiguous."""
    idx = (mllm_input_ids[0] == image_patch_token).nonzero().flatten()
    if idx.numel() != num_tokens or int(idx[-1] - idx[0]) != num_tokens - 1:
        msg = f"expected {num_tokens} contiguous query tokens, got {idx.numel()}"
        raise ValueError(msg)
    return int(idx[0])


def load_connector_state_dict(weights_dir: str | Path) -> dict[str, torch.Tensor]:
    """The MingConnector state dict from the checkpoint: connector/ (Qwen2, minus embed_tokens / lm_head, which
    the connector path never uses: it is fed inputs_embeds and returns hidden states) and proj_in / proj_out from
    mlp/model.safetensors."""
    from safetensors import safe_open

    weights_dir = Path(weights_dir)
    state = {}
    folder = weights_dir / "connector"
    weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for key, file in weight_map.items():
        if key.startswith("model.") and not key.startswith("model.embed_tokens."):
            by_file.setdefault(file, []).append(key)
        elif not key.startswith(("model.embed_tokens.", "lm_head.")):
            msg = f"unexpected connector weight {key}"
            raise ValueError(msg)
    for file, keys in by_file.items():
        with safe_open(folder / file, "pt") as f:
            for key in keys:
                state[key.removeprefix("model.")] = f.get_tensor(key)
    with safe_open(weights_dir / "mlp" / "model.safetensors", "pt") as f:
        for key in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"):
            state[key] = f.get_tensor(key)
    return state


def query_states_to_device(query_states: torch.Tensor, *, device: ttnn.MeshDevice) -> ttnn.Tensor:
    """[1, 256, 2048] host states as the replicated bf16 tile tensor MingConnector.forward takes."""
    return tensor_utils.from_torch(query_states, device=device, dtype=ttnn.bfloat16)
