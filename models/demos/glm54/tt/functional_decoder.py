# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 decoder layer and the damp gate on one chip, for prefill and decode of one user.

This is the correctness path: plain ttnn ops, no tuned program configs. It covers contexts up to ``index_topk`` (2048)
tokens. Up to there the top-k holds every causal position, so attention over the whole cache is exact and needs no indexer.

Both passes of a loop layer use one ``FunctionalLayer``. Cycle 1 attends the keys ``[cycle-0 cache | cycle-1 cache]`` in one
softmax: every causal position of the first, the last ``loop_swa_window`` positions of the second.

    q      [1, 64, S, 576]   absorbed query (512) | rotated query (64)
    cache  [1, 1, max_seq, 576]   normed latent (512) | rotated key (64), one row per token
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.glm53_flash.tt.mesh import single_chip
from models.demos.glm53_flash.tt.moe import TtRouter
from models.demos.glm54.tt.config import GLM54Config

TILE = 32
LATENT_NORM_EPS = 1e-6  # the epsilon of the two norms inside the attention; the layer norms use cfg.rms_norm_eps


def rotary_table(cfg: GLM54Config, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) of text positions, each [1, 1, S, qk_rope_head_dim]. Each frequency fills two neighbour columns."""
    dim = cfg.qk_rope_head_dim
    freqs = 1.0 / cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    angles = (positions.double()[:, None] * freqs).repeat_interleave(2, dim=-1)[None, None]
    return angles.cos().float(), angles.sin().float()


def attention_masks(cfg: GLM54Config, positions: torch.Tensor, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Additive masks [1, 1, S, max_seq]: (every causal position, the causal window of cycle 1)."""
    age = positions[:, None] - torch.arange(max_seq)[None]
    masks = [(age >= 0), (age >= 0) & (age < cfg.loop_swa_window)]
    return tuple(torch.where(keep, 0.0, float("-inf"))[None, None] for keep in masks)


@dataclass
class StepInputs:
    """Device inputs that depend only on the positions of a step. All layers share them."""

    start: int
    length: int
    cos: ttnn.Tensor
    sin: ttnn.Tensor
    mask: ttnn.Tensor
    mask_cycle1: ttnn.Tensor

    @classmethod
    def build(cls, device, cfg: GLM54Config, start: int, length: int, max_seq: int) -> "StepInputs":
        if start + length > max_seq:
            raise ValueError(f"positions {start}..{start + length - 1} do not fit a cache of {max_seq}")
        positions = torch.arange(start, start + length)
        cos, sin = rotary_table(cfg, positions)
        mask, window = attention_masks(cfg, positions, max_seq)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        return cls(start, length, up(cos), up(sin), up(mask), up(torch.cat([mask, window], dim=-1)))


class FunctionalLayer(LightweightModule):
    """``weights`` holds the layer's checkpoint tensors without the ``model.language_model.layers.N.`` prefix."""

    def __init__(
        self,
        device,
        cfg: GLM54Config,
        layer: int,
        weights: dict[str, torch.Tensor],
        *,
        max_seq: int,
        dense_dtype=ttnn.bfloat16,
        expert_dtype=ttnn.bfloat8_b,
    ):
        if max_seq > cfg.index_topk or max_seq % TILE:
            raise ValueError(f"max_seq must be a multiple of {TILE} and at most index_topk ({cfg.index_topk})")
        self.device, self.cfg, self.layer, self.max_seq = device, cfg, layer, max_seq
        self.sparse = cfg.is_sparse(layer)
        self.in_loop = layer in cfg.loop_range
        self.fp32 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        def up(t: torch.Tensor, dtype=dense_dtype) -> ttnn.Tensor:
            return ttnn.from_torch(
                t.float().reshape((1,) * (4 - t.dim()) + tuple(t.shape)).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        norm = lambda name: up(weights[name], ttnn.bfloat16)
        linear = lambda name: up(weights[name].t())
        self.attn_norm, self.ffn_norm = norm("input_layernorm.weight"), norm("post_attention_layernorm.weight")
        self.q_a, self.q_a_norm = linear("self_attn.q_a_proj.weight"), norm("self_attn.q_a_layernorm.weight")
        self.q_b = linear("self_attn.q_b_proj.weight")
        self.kv_a, self.kv_a_norm = linear("self_attn.kv_a_proj_with_mqa.weight"), norm(
            "self_attn.kv_a_layernorm.weight"
        )
        self.o = linear("self_attn.o_proj.weight")
        # [64, 192 + 256, 512]: the first rows absorb the query into the latent space, the others read the value out of it
        kv_b = weights["self_attn.kv_b_proj.weight"].reshape(cfg.num_attention_heads, -1, cfg.kv_lora_rank)
        self.w_uk = up(kv_b[:, : cfg.qk_nope_head_dim])
        self.w_uv = up(kv_b[:, cfg.qk_nope_head_dim :].transpose(1, 2))
        # interleaved rotation: (a, b) -> (-b, a) on each pair of columns
        swap = torch.zeros(cfg.qk_rope_head_dim, cfg.qk_rope_head_dim)
        even = torch.arange(0, cfg.qk_rope_head_dim, 2)
        swap[even + 1, even], swap[even, even + 1] = -1.0, 1.0
        self.swap = up(swap, ttnn.bfloat16)

        if self.sparse:
            self.router = TtRouter(
                device,
                cfg,
                weights["mlp.gate.weight"],
                weights["mlp.gate.e_score_correction_bias"],
                mesh=single_chip(device),
            )
            stacked = lambda part: torch.stack(
                [weights[f"mlp.experts.{e}.{part}.weight"].t() for e in range(cfg.n_routed_experts)]
            )
            self.experts = tuple(up(stacked(part), expert_dtype) for part in ("gate_proj", "up_proj", "down_proj"))
            self.mlp = tuple(
                linear(f"mlp.shared_experts.{part}.weight") for part in ("gate_proj", "up_proj", "down_proj")
            )
        else:
            self.router = None
            self.mlp = tuple(linear(f"mlp.{part}.weight") for part in ("gate_proj", "up_proj", "down_proj"))

        empty = lambda: up(torch.zeros(1, 1, max_seq, cfg.kvpe_dim), ttnn.bfloat16)
        self.cache = [empty() for _ in range(cfg.loop_cycles if self.in_loop else 1)]

    def _linear(self, x: ttnn.Tensor, w: ttnn.Tensor, **kwargs) -> ttnn.Tensor:
        return ttnn.linear(x, w, compute_kernel_config=self.fp32, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)

    def _norm(self, x: ttnn.Tensor, weight: ttnn.Tensor, eps: float) -> ttnn.Tensor:
        return ttnn.rms_norm(x, weight=weight, epsilon=eps, compute_kernel_config=self.fp32)

    def _rotate(self, x: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        return ttnn.add(ttnn.multiply(x, step.cos), ttnn.multiply(self._linear(x, self.swap), step.sin))

    def _write(self, cache: ttnn.Tensor, rows: ttnn.Tensor, step: StepInputs) -> None:
        if step.start == 0:
            ttnn.fill_cache(cache, rows, 0)
        elif step.length == 1:
            one_core = ttnn.create_sharded_memory_config(
                (TILE, self.cfg.kvpe_dim),
                ttnn.CoreGrid(x=1, y=1),
                ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            )
            ttnn.experimental.paged_update_cache(cache, ttnn.to_memory_config(rows, one_core), update_idxs=[step.start])
        else:
            raise ValueError("a step is a prefill from position 0 or one decode token")

    def _attention(self, x: ttnn.Tensor, step: StepInputs, cycle: int) -> ttnn.Tensor:
        cfg, s, heads = self.cfg, step.length, self.cfg.num_attention_heads
        latent, head_dim = cfg.kv_lora_rank, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim

        kv = self._linear(x, self.kv_a)
        value = self._norm(kv[:, :, :, :latent], self.kv_a_norm, LATENT_NORM_EPS)
        rows = ttnn.concat([value, self._rotate(kv[:, :, :, latent:], step)], dim=-1)
        self._write(self.cache[cycle], rows, step)

        q = self._linear(self._norm(self._linear(x, self.q_a), self.q_a_norm, LATENT_NORM_EPS), self.q_b)
        q = ttnn.permute(ttnn.reshape(q, (1, s, heads, head_dim)), (0, 2, 1, 3))
        q_latent = self._linear(q[:, :, :, : cfg.qk_nope_head_dim], self.w_uk)
        q = ttnn.concat([q_latent, self._rotate(q[:, :, :, cfg.qk_nope_head_dim :], step)], dim=-1)

        keys = self.cache[0] if cycle == 0 else ttnn.concat(self.cache[:2], dim=2)
        scores = self._linear(q, ttnn.transpose(keys, -2, -1), dtype=ttnn.float32)
        scores = ttnn.add(ttnn.multiply(scores, head_dim**-0.5), step.mask if cycle == 0 else step.mask_cycle1)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=self.fp32)
        out = self._linear(probs, keys[:, :, :, :latent], dtype=ttnn.bfloat16)
        out = ttnn.permute(self._linear(out, self.w_uv), (0, 2, 1, 3))
        return self._linear(ttnn.reshape(out, (1, 1, s, heads * cfg.v_head_dim)), self.o)

    def _swiglu(self, x: ttnn.Tensor, weights: tuple[ttnn.Tensor, ...]) -> ttnn.Tensor:
        gate, up, down = weights
        return self._linear(ttnn.multiply(ttnn.silu(self._linear(x, gate)), self._linear(x, up)), down)

    def _experts(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Every expert on every token, then the routing weights. Not fast, but exact and without a data-dependent shape."""
        n = self.cfg.n_routed_experts
        _, _, routing = self.router.forward(x, dense_only=True, prefill=True)  # [1, 1, S, E]
        routing = ttnn.permute(routing, (0, 3, 2, 1))  # [1, E, S, 1]
        y = self._swiglu(ttnn.repeat(x, (1, n, 1, 1)), self.experts)  # [1, E, S, H]
        return ttnn.typecast(
            ttnn.sum(ttnn.multiply(y, routing, dtype=ttnn.float32), dim=1, keepdim=True), ttnn.bfloat16
        )

    def forward(self, x: ttnn.Tensor, step: StepInputs, cycle: int = 0) -> ttnn.Tensor:
        """x [1, 1, S, hidden] -> [1, 1, S, hidden]. ``cycle`` 1 is the second pass of a loop layer."""
        if cycle and not self.in_loop:
            raise ValueError(f"layer {self.layer} is not in the loop")
        x = ttnn.add(x, self._attention(self._norm(x, self.attn_norm, self.cfg.rms_norm_eps), step, cycle))
        h = self._norm(x, self.ffn_norm, self.cfg.rms_norm_eps)
        y = self._swiglu(h, self.mlp)
        return ttnn.add(x, ttnn.add(y, self._experts(h)) if self.sparse else y)


class DampGate(LightweightModule):
    """Closes a loop cycle: ``x = x_in + beta * (x_out - x_in)``, ``beta = sigmoid(w . rms_norm(x_in) + b)`` per token."""

    def __init__(self, device, weight: torch.Tensor, bias: torch.Tensor):
        up = lambda t: ttnn.from_torch(
            t.float().reshape(1, 1, -1, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
        )
        self.weight, self.bias = up(weight), up(bias)
        self.eps = torch.finfo(torch.float32).eps
        self.fp32 = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    def beta(self, x_in: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, S, 1] fp32"""
        normed = ttnn.rms_norm(ttnn.typecast(x_in, ttnn.float32), epsilon=self.eps, compute_kernel_config=self.fp32)
        logit = ttnn.linear(normed, self.weight, dtype=ttnn.float32, compute_kernel_config=self.fp32)
        return ttnn.sigmoid(ttnn.add(logit, self.bias))

    def forward(self, x_in: ttnn.Tensor, x_out: ttnn.Tensor) -> ttnn.Tensor:
        delta = ttnn.subtract(x_out, x_in, dtype=ttnn.float32)
        return ttnn.typecast(ttnn.add(x_in, ttnn.multiply(delta, self.beta(x_in)), dtype=ttnn.float32), x_out.dtype)
