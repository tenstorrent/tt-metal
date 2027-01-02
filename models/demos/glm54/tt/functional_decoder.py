# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 decoder layer and the damp gate on one chip or a mesh, for prefill and decode of one user.

This is the correctness path: plain ttnn ops, no tuned program configs. Attention runs over the whole cache with an additive
mask. Up to ``index_topk`` (2048) tokens the mask keeps every causal position, because the top-k holds all of them. Above
that, ``FunctionalIndexer`` computes the mask in the layers that have an indexer, and the layers behind them reuse it.

Both passes of a loop layer use one ``FunctionalLayer``. Cycle 1 attends the keys ``[cycle-0 cache | cycle-1 cache]`` in one
softmax: the top-k that cycle 0 used in the first, the last ``loop_swa_window`` positions of the second.

    q      [1, 64, S, 576]   absorbed query (512) | rotated query (64)
    cache  [1, 1, max_seq, 576]   normed latent (512) | rotated key (64), one row per token

On a mesh of D chips the hidden states and the caches are the same on every chip, and each large weight exists once:

    down projections (q_a, kv_a)   1/D of the output columns per chip, then a gather
    q_b, w_uk, w_uv, o             64/D heads per chip; the outputs of o are partial sums
    MLP and shared expert          1/D of the intermediate width per chip; partial sums
    routed experts                 256/D experts per chip; partial sums

So one layer pass has three collectives: the gather, the sum after o, and one sum for the MLP and the experts together. The
copied caches limit this path to short contexts.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.glm53_flash.tt.mesh import GLMMesh
from models.demos.glm53_flash.tt.moe import TtRouter
from models.demos.glm54.tt.config import GLM54Config

TILE = 32
LATENT_NORM_EPS = 1e-6  # the epsilon of the norms inside the attention; the layer norms use cfg.rms_norm_eps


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
    mask: ttnn.Tensor  # every causal position
    window: ttnn.Tensor  # the causal window of cycle 1

    @classmethod
    def build(cls, device, cfg: GLM54Config, start: int, length: int, max_seq: int) -> "StepInputs":
        if start + length > max_seq:
            raise ValueError(f"positions {start}..{start + length - 1} do not fit a cache of {max_seq}")
        if start % TILE and length > 1:
            raise ValueError(f"a prefill chunk starts at a multiple of {TILE}, got {start}")
        positions = torch.arange(start, start + length)
        cos, sin = rotary_table(cfg, positions)
        mask, window = attention_masks(cfg, positions, max_seq)
        up = lambda t: ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
        )
        return cls(start, length, up(cos), up(sin), up(mask), up(window))


class Ops(LightweightModule):
    """What the layer and the indexer share: uploads, collectives, fp32 matmuls and norms, the rotation, the cache write."""

    def __init__(self, device, cfg: GLM54Config, dense_dtype, cache: Path | None):
        """``cache``: a folder for the converted weights. A file that exists there is used and its source is not read."""
        self.device, self.cfg, self.dense_dtype, self.weight_cache = device, cfg, dense_dtype, cache
        self.shape = tuple(device.shape)
        self.chips = self.shape[0] * self.shape[1]
        self.fp32 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        # interleaved rotation: (a, b) -> (-b, a) on each pair of columns
        swap = torch.zeros(cfg.qk_rope_head_dim, cfg.qk_rope_head_dim)
        even = torch.arange(0, cfg.qk_rope_head_dim, 2)
        swap[even + 1, even], swap[even, even + 1] = -1.0, 1.0
        self.swap = self.up(swap, ttnn.bfloat16)

    def up(self, t: torch.Tensor, dtype=None, shard: int | None = None, device=True) -> ttnn.Tensor:
        """``shard``: the dimension (of 4) that is split over the chips, row by row. None: a copy on every chip."""
        mesh = self.device
        return ttnn.from_torch(
            t.float().reshape((1,) * (4 - t.dim()) + tuple(t.shape)).contiguous(),
            dtype=dtype or self.dense_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh if device else None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if device else None,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh) if shard is None else ttnn.ShardTensorToMesh(mesh, dim=shard),
        )

    def weight(self, name: str, make: Callable[[], torch.Tensor], dtype=None, shard: int | None = None) -> ttnn.Tensor:
        """``up(make())``, through the weight cache."""
        if self.weight_cache is None:
            return self.up(make(), dtype, shard)
        kind = str(dtype or self.dense_dtype).split(".")[-1].lower()
        place = "copy" if shard is None else f"split{shard}"
        file = self.weight_cache / f"{name}.{kind}.{self.shape[0]}x{self.shape[1]}.{place}.tensorbin"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            part = file.with_name(f"part{os.getpid()}.{file.name}")
            ttnn.dump_tensor(str(part), self.up(make(), dtype, shard, device=False))
            part.rename(file)  # a stopped run leaves no file that looks complete
        return ttnn.to_device(ttnn.load_tensor(str(file)), self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def gather(self, x: ttnn.Tensor, dim: int) -> ttnn.Tensor:
        """The inverse of ``shard=dim``: columns first, because the shards go over the chips row by row."""
        for axis in (1, 0):
            if self.shape[axis] > 1:
                x = ttnn.all_gather(x, dim=dim, cluster_axis=axis)
        return x

    def local(self, x: ttnn.Tensor, dim: int) -> ttnn.Tensor:
        """Each chip's own part of a copied tensor, as ``shard=dim`` places it."""
        for axis in (0, 1):
            if self.shape[axis] > 1:
                x = ttnn.mesh_partition(x, dim=dim, cluster_axis=axis)
        return x

    def sum(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """The fp32 partial sums of all chips -> bf16"""
        return ttnn.typecast(ttnn.all_reduce(x) if self.chips > 1 else x, ttnn.bfloat16)

    def linear(self, x: ttnn.Tensor, w: ttnn.Tensor, **kwargs) -> ttnn.Tensor:
        return ttnn.linear(x, w, compute_kernel_config=self.fp32, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)

    def norm(self, x: ttnn.Tensor, weight: ttnn.Tensor, eps: float) -> ttnn.Tensor:
        return ttnn.rms_norm(x, weight=weight, epsilon=eps, compute_kernel_config=self.fp32)

    def rotate(self, x: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        return ttnn.add(ttnn.multiply(x, step.cos), ttnn.multiply(self.linear(x, self.swap), step.sin))

    def split_heads(self, x: ttnn.Tensor, heads: int) -> ttnn.Tensor:
        """[1, 1, S, heads * d] -> [1, heads, S, d]"""
        return ttnn.permute(ttnn.reshape(x, (1, x.shape[2], heads, x.shape[3] // heads)), (0, 2, 1, 3))

    def write(self, cache: ttnn.Tensor, rows: ttnn.Tensor, step: StepInputs) -> None:
        if step.start % TILE == 0 and step.length > 1:
            ttnn.fill_cache(cache, rows, 0, update_idx=step.start)
            return
        one_core = ttnn.create_sharded_memory_config(
            (TILE, rows.shape[-1]),
            ttnn.CoreGrid(x=1, y=1),
            ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
        ttnn.experimental.paged_update_cache(cache, ttnn.to_memory_config(rows, one_core), update_idxs=[step.start])


class FunctionalIndexer(Ops):
    """Scores every cached token for each query row and keeps the best ``index_topk``: ``sum_h w_h * relu(q_h . k)``."""

    def __init__(self, device, cfg: GLM54Config, weights: Mapping[str, torch.Tensor], max_seq: int, dense_dtype, cache):
        super().__init__(device, cfg, dense_dtype, cache)
        at = "self_attn.indexer."
        self.heads = cfg.index_n_heads // self.chips  # per chip
        self.w_q = self.weight("indexer.q", lambda: weights[at + "wq_b.weight"].t(), shard=3)
        self.w_k = self.weight("indexer.k", lambda: weights[at + "wk.weight"].t())
        self.w_head = self.weight(
            "indexer.head", lambda: weights[at + "weights_proj.weight"].t(), ttnn.float32, shard=3
        )
        self.k_norm = [
            self.weight(f"indexer.k_norm_{part}", lambda: weights[f"{at}k_norm.{part}"], ttnn.bfloat16)
            for part in ("weight", "bias")
        ]
        self.keys = self.up(torch.zeros(max_seq, cfg.index_head_dim), ttnn.bfloat16)
        self.scale = (cfg.index_n_heads * cfg.index_head_dim) ** -0.5

    def _rotate_front(self, x: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        """The first ``qk_rope_head_dim`` columns are rotated, the others stay."""
        n = self.cfg.qk_rope_head_dim
        return ttnn.concat([self.rotate(x[:, :, :, :n], step), x[:, :, :, n:]], dim=-1)

    def forward(self, x: ttnn.Tensor, q_latent: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        """x [1, 1, S, hidden] (normed), q_latent [1, 1, S, q_lora_rank] -> additive mask [1, 1, S, max_seq]."""
        cfg = self.cfg
        weight, bias = self.k_norm
        k = ttnn.layer_norm(
            self.linear(x, self.w_k), weight=weight, bias=bias, epsilon=LATENT_NORM_EPS, compute_kernel_config=self.fp32
        )
        self.write(self.keys, self._rotate_front(k, step), step)
        q = self._rotate_front(self.split_heads(self.linear(q_latent, self.w_q), self.heads), step)
        dots = ttnn.relu(
            self.linear(q, ttnn.transpose(self.keys, -2, -1), dtype=ttnn.float32)
        )  # [1, heads, S, max_seq]
        head = ttnn.multiply(self.linear(x, self.w_head, dtype=ttnn.float32), self.scale)
        scores = ttnn.sum(ttnn.multiply(dots, ttnn.permute(head, (0, 3, 2, 1))), dim=1, keepdim=True)
        scores = ttnn.add(ttnn.all_reduce(scores) if self.chips > 1 else scores, step.mask)
        scores = ttnn.typecast(scores, ttnn.bfloat16)
        picks = ttnn.experimental.topk_large_indices(ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT), k=cfg.index_topk)
        like = dict(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        rest = ttnn.full(tuple(scores.shape), float("-inf"), **like)
        keep = ttnn.scatter(rest, -1, picks, ttnn.full(tuple(picks.shape), 0.0, **like))
        # a row with fewer causal tokens than index_topk also picks later ones
        return ttnn.add(ttnn.to_layout(keep, ttnn.TILE_LAYOUT), step.mask)


class FunctionalLayer(Ops):
    """``weights``: the layer's checkpoint tensors without the ``model.language_model.layers.N.`` prefix, read on demand."""

    def __init__(
        self,
        device,
        cfg: GLM54Config,
        layer: int,
        weights: Mapping[str, torch.Tensor],
        *,
        max_seq: int,
        dense_dtype=ttnn.bfloat16,
        expert_dtype=ttnn.bfloat8_b,
        cache: Path | None = None,
    ):
        if max_seq % TILE:
            raise ValueError(f"max_seq must be a multiple of {TILE}")
        super().__init__(device, cfg, dense_dtype, cache)
        self.layer, self.max_seq = layer, max_seq
        self.sparse = cfg.is_sparse(layer)
        self.in_loop = layer in cfg.loop_range
        self.needs_topk = max_seq > cfg.index_topk
        self.indexer = None
        if self.needs_topk and cfg.has_indexer(layer):
            self.indexer = FunctionalIndexer(device, cfg, weights, max_seq, dense_dtype, cache)
        self.topk_mask = None  # the mask of the last cycle-0 step: the layers that share this top-k read it
        load = self.weight

        norm = lambda name, source: load(name, lambda: weights[source], ttnn.bfloat16)
        # gate and up: 1/D of the intermediate width per chip; down takes the same part as its input
        mlp = lambda at: tuple(
            load(f"mlp.{part}", lambda: weights[f"{at}{part}_proj.weight"].t(), shard=dim)
            for part, dim in (("gate", 3), ("up", 3), ("down", 2))
        )
        self.attn_norm = norm("attn_norm", "input_layernorm.weight")
        self.ffn_norm = norm("ffn_norm", "post_attention_layernorm.weight")
        self.q_a_norm = norm("q_a_norm", "self_attn.q_a_layernorm.weight")
        self.kv_a_norm = norm("kv_a_norm", "self_attn.kv_a_layernorm.weight")

        def down() -> torch.Tensor:
            """[q_a | kv_a] as one weight, so one gather brings both; zero columns fill it up to whole tiles per chip"""
            both = [weights["self_attn.q_a_proj.weight"], weights["self_attn.kv_a_proj_with_mqa.weight"]]
            both = torch.cat(both).t()
            return torch.nn.functional.pad(both, (0, -both.shape[1] % (TILE * self.chips)))

        # [64, 192 + 256, 512]: the first rows absorb the query into the latent space, the others read the value out of it
        kv_b = lambda: weights["self_attn.kv_b_proj.weight"].reshape(cfg.num_attention_heads, -1, cfg.kv_lora_rank)
        nope = cfg.qk_nope_head_dim
        self.heads = cfg.num_attention_heads // self.chips  # per chip
        self.down = load("down", down, shard=3)
        self.q_b = load("q_b", lambda: weights["self_attn.q_b_proj.weight"].t(), shard=3)
        self.o = load("o", lambda: weights["self_attn.o_proj.weight"].t(), shard=2)
        self.w_uk = load("w_uk", lambda: kv_b()[:, :nope], shard=1)
        self.w_uv = load("w_uv", lambda: kv_b()[:, nope:].transpose(1, 2), shard=1)
        if self.sparse:
            self.router = TtRouter(
                device,
                cfg,
                weights["mlp.gate.weight"],
                weights["mlp.gate.e_score_correction_bias"],
                mesh=GLMMesh(device, *self.shape),
            )
            stacked = lambda part: torch.stack(
                [weights[f"mlp.experts.{e}.{part}_proj.weight"].t() for e in range(cfg.n_routed_experts)]
            )
            self.experts = tuple(
                load(f"experts.{part}", lambda: stacked(part), expert_dtype, shard=1) for part in ("gate", "up", "down")
            )
            self.mlp = mlp("mlp.shared_experts.")
        else:
            self.router = None
            self.mlp = mlp("mlp.")

        empty = lambda: self.up(torch.zeros(max_seq, cfg.kvpe_dim), ttnn.bfloat16)
        self.cache = [empty() for _ in range(cfg.loop_cycles if self.in_loop else 1)]

    def _mask(self, x: ttnn.Tensor, q_latent: ttnn.Tensor, step: StepInputs, cycle: int, topk_mask) -> ttnn.Tensor:
        if cycle == 0:
            if not self.needs_topk:
                topk_mask = step.mask
            elif self.indexer is not None:
                topk_mask = self.indexer.forward(x, q_latent, step)
            elif topk_mask is None:
                raise ValueError(
                    f"layer {self.layer} shares a top-k: pass the mask of layer {self.cfg.topk_layer(self.layer)}"
                )
            self.topk_mask = topk_mask
            return topk_mask
        return ttnn.concat([self.topk_mask, step.window], dim=-1)

    def _attention(self, x: ttnn.Tensor, step: StepInputs, cycle: int, topk_mask) -> ttnn.Tensor:
        cfg, latent, nope = self.cfg, self.cfg.kv_lora_rank, self.cfg.qk_nope_head_dim
        both = self.gather(self.linear(x, self.down), dim=3)
        q_latent = self.norm(both[:, :, :, : cfg.q_lora_rank], self.q_a_norm, LATENT_NORM_EPS)
        kv = both[:, :, :, cfg.q_lora_rank : cfg.q_lora_rank + cfg.kvpe_dim]
        value = self.norm(kv[:, :, :, :latent], self.kv_a_norm, LATENT_NORM_EPS)
        self.write(self.cache[cycle], ttnn.concat([value, self.rotate(kv[:, :, :, latent:], step)], dim=-1), step)

        mask = self._mask(x, q_latent, step, cycle, topk_mask)
        q = self.split_heads(self.linear(q_latent, self.q_b), self.heads)
        absorbed = self.linear(q[:, :, :, :nope], self.w_uk)
        q = ttnn.concat([absorbed, self.rotate(q[:, :, :, nope:], step)], dim=-1)

        keys = self.cache[0] if cycle == 0 else ttnn.concat(self.cache[:2], dim=2)
        scores = self.linear(q, ttnn.transpose(keys, -2, -1), dtype=ttnn.float32)
        scores = ttnn.add(ttnn.multiply(scores, (nope + cfg.qk_rope_head_dim) ** -0.5), mask)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=self.fp32)
        out = self.linear(probs, keys[:, :, :, :latent], dtype=ttnn.bfloat16)
        out = ttnn.permute(self.linear(out, self.w_uv), (0, 2, 1, 3))
        out = ttnn.reshape(out, (1, 1, step.length, self.heads * cfg.v_head_dim))
        return self.sum(self.linear(out, self.o, dtype=ttnn.float32))

    def _swiglu(self, x: ttnn.Tensor, weights: tuple[ttnn.Tensor, ...]) -> ttnn.Tensor:
        gate, up, down = weights
        h = ttnn.multiply(ttnn.silu(self.linear(x, gate)), self.linear(x, up))
        return self.linear(h, down, dtype=ttnn.float32)

    def _experts(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Every expert of the chip on every token, then the routing weights: fp32 partial sums. Not fast, but exact and
        without a data-dependent shape."""
        n = self.cfg.n_routed_experts // self.chips
        _, _, routing = self.router.forward(x, dense_only=True, prefill=True)  # [1, 1, S, E]
        routing = self.local(ttnn.permute(routing, (0, 3, 2, 1)), dim=1)  # [1, n, S, 1]
        y = self._swiglu(ttnn.repeat(x, (1, n, 1, 1)), self.experts)  # [1, n, S, H]
        return ttnn.sum(ttnn.multiply(y, routing), dim=1, keepdim=True)

    def forward(
        self, x: ttnn.Tensor, step: StepInputs, cycle: int = 0, topk_mask: ttnn.Tensor | None = None
    ) -> ttnn.Tensor:
        """x [1, 1, S, hidden] -> [1, 1, S, hidden]. ``cycle`` 1 is the second pass of a loop layer, after cycle 0 of the same
        step. ``topk_mask``: the ``topk_mask`` of the layer whose top-k this one shares (above ``index_topk`` tokens).
        """
        if cycle and not self.in_loop:
            raise ValueError(f"layer {self.layer} is not in the loop")
        x = ttnn.add(x, self._attention(self.norm(x, self.attn_norm, self.cfg.rms_norm_eps), step, cycle, topk_mask))
        h = self.norm(x, self.ffn_norm, self.cfg.rms_norm_eps)
        y = self._swiglu(h, self.mlp)
        return ttnn.add(x, self.sum(ttnn.add(y, self._experts(h)) if self.sparse else y))


class DampGate(LightweightModule):
    """Closes a loop cycle: ``x = x_in + beta * (x_out - x_in)``, ``beta = sigmoid(w . rms_norm(x_in) + b)`` per token."""

    def __init__(self, device, weight: torch.Tensor, bias: torch.Tensor):
        up = lambda t: ttnn.from_torch(
            t.float().reshape(1, 1, -1, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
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
