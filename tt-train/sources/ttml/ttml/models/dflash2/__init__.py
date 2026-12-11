# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DFlash 2 drafter for training: forward, loss and tensor-parallel layout.

The model follows z-lab DFlash 2 (``dflash/model.py``) and blaze's torch reference
(``tests/blaze/dflash/dflash_drafter.py``): the concatenated target taps are projected by ``fc`` and normed by
``hidden_norm``; each decoder layer attends from a block's rows to that projected context plus the block's own rows,
with grouped dynamic causal convolutions around attention and the MLP; ``norm`` and the target's frozen LM head give
the logits.

One training micro-batch is ``num_blocks`` blocks of ``block_size`` rows from one sequence of ``context_len``
positions. Every block shares the sequence's context, so its keys and values are computed once per layer and the
attention of all blocks is one SDPA call: queries ``[1, H, num_blocks * block_size, D]`` against keys
``[1, G, context_len + num_blocks * block_size, D]`` under a ``[1, 1, rows, keys]`` mask (``DFlash2Batch``), with
the fused SDPA's arbitrary-mask path.

Tensor parallelism (mesh axis ``"tp"``): Q/K/V, gate and up are column-parallel and O and down row-parallel, so each
device holds ``num_heads / tp`` query heads and ``num_kv_heads / tp`` KV heads; ``fc`` is row-parallel over the taps'
features (each device uploads and holds only its ``1 / tp`` of the taps), its output all-reduced, the LM head column-parallel over the vocabulary feeding the vocab-parallel cross-entropy, and the
selector's codebooks sharded by vocabulary the same way (``CandidateSelector``).
Norms and convolutions run on replicated activations with replicated parameters, except the per-head
``q_norm``/``k_norm``: their gammas are replicated but each device applies them to its own heads, so their gradient is
all-reduced over TP (``DFlash2Attention._head_gamma``).

RoPE: ttml's rope pairs channels ``(2i, 2i+1)``; DFlash pairs ``(i, i + D/2)``. ``load_torch_state_dict`` permutes
``q_proj``/``k_proj`` rows and the ``q_norm``/``k_norm`` gammas within each head into ttml's order, which leaves the
attention scores unchanged.

``attention_mode="mla"`` replaces the GQA attention with DeepSeek-style multi-head latent attention, as in RadixArk's
Kimi-K3.1 DFlash2 drafter (TorchSpec ``K3DSparkMLAAttention``): Q from the block rows through ``q_a_proj``, an RMSNorm
and ``q_b_proj``; keys and values from the context and the block rows through ``kv_a_proj_with_mqa``, an RMSNorm on the
latent and ``kv_b_proj``, plus one rotary key shared by every head. Only the rotary part of each head is rotated, with
interleaved pairs (ttml's order, so no permutation). ``DFlash2Config.from_hf`` reads such a checkpoint's config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import os

import numpy as np

import ttnn
import ttml
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, LinearLayer, Parameter, RowParallelLinear

TILE = ttnn.Layout.TILE
BF16 = ttnn.DataType.BFLOAT16


@dataclass(frozen=True)
class DFlash2Config:
    hidden_size: int = 6144
    intermediate_size: int = 12288
    num_layers: int = 6
    num_heads: int = 64
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 154880
    num_taps: int = 5
    target_hidden_size: int = 6144
    block_size: int = 8
    sliding_window: int = 2048
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-5
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    mask_token_id: int = 0
    # Loss weight of block row t >= 1 is exp(-(t - 1) / loss_decay); row 0 (the anchor) carries no loss.
    loss_decay: float = 7.0
    # The fused SDPA (flash-style, no score matrix in DRAM) or the composite one (scores materialized).
    composite_sdpa: bool = False
    # Blocks per attention group (a multiple of 4, so a group is whole 32-row tiles): each group of consecutive blocks
    # attends only the context slice its windows cover plus its own rows. 0 attends every key under one dense mask.
    # Smaller groups skip more keys but add slice/concat/SDPA ops per group; 64 of 512 blocks attends ~26% of the
    # dense keys in 8 groups.
    attention_group_blocks: int = 64
    # One fused SDPA call per layer over all keys under the dense mask, visiting per query tile only the key tiles in
    # its window and its own blocks (kv_tile_ranges); exact, since visited tiles keep the mask. Overrides the groups.
    kv_tile_ranges: bool = True
    # Trainable parameters stored in fp32 (ops read their bf16 copy): AdamW then keeps fp32 moments and updates an fp32
    # master copy. False keeps bf16 parameters and bf16 optimizer state.
    fp32_master_weights: bool = True
    # Taps arrive tap-major, [N, num_taps, C, target_hidden] (as the tap transport delivers them): each TP device takes
    # the same 1/tp column slice of every tap and concatenates them, so fc's input features are permuted to match
    # (tap_major_permutation, applied by load_torch_state_dict).
    tap_major_features: bool = False
    # Under TP, each device convolves only its 1/TP of the channels (the groups are independent): the prepare conv
    # reads its slice of the replicated input and all-gathers its output; the finish conv takes the O / down
    # projection's reduce-scatter instead of its all-reduce and all-gathers after. False repeats the convs per device.
    shard_conv: bool = True
    # DFlash 2's grouped dynamic causal convolutions around attention and the MLP. False gives the original DFlash
    # layer (arXiv 2602.06036): pre-norm attention and SwiGLU MLP with plain residuals.
    use_conv: bool = True
    # DFlash2Drafter calls ttml.manual_seed(init_seed) before creating its parameters, so the same config gives the
    # same initial weights on every run (ttml.init's RNG is otherwise seeded from OS entropy). None leaves the RNGs as
    # they are.
    init_seed: int | None = 0
    # DFlash2Drafter turns on ttml's fp32 gradient accumulation (AutoContext.set_fp32_gradient_accumulation) when the
    # parameters are fp32: gradients summed over many device passes and over "dp" add in fp32, and AdamW receives them
    # rounded to bf16 once per step. False leaves the setting as it is.
    fp32_gradient_accumulation: bool = True
    # "gqa": q/k/v projections with per-head q/k norms. "mla": multi-head latent attention (the module docstring).
    attention_mode: str = "gqa"
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    # A block row attends only its own block's rows at or before it (DFlash2 is_causal); False: every row of its block.
    causal_block: bool = False
    # YaRN RoPE scaling (keys of a HF rope_parameters dict: factor, original_max_position_embeddings, beta_fast,
    # beta_slow, mscale, mscale_all_dim), or None for plain RoPE at rope_theta.
    rope_yarn: Optional[dict] = None
    # DFlash2's candidate selector (TorchSpec CandidateSelector): per block row t >= 1, the top selector_top_k tokens of
    # the logits are rescored as logit + <predecessor_codebook[token t-1] * hidden_projection(h_t),
    # successor_codebook[candidate]>, and trained with a cross-entropy over the candidates (the label swapped in for
    # the lowest one when missing) weighted like the token loss, times selector_loss_alpha.
    use_selector: bool = False
    selector_rank: int = 256
    selector_top_k: int = 32
    selector_loss_alpha: float = 1.0
    # Rows whose label is not among the top selector_top_k: False leaves the candidates as they are and gives those rows
    # no selector loss (SpecForge's DFlash2 objective); True swaps the label in for the lowest candidate (TorchSpec).
    selector_swap_label: bool = False
    # Trainable linear weights (and the selector's projection) start from Normal(0, init_std), as HF's post_init does
    # for z-lab's DFlash models (config initializer_range); None keeps ttml's uniform(+-1/sqrt(in)) default. Only
    # matters from scratch: loaded checkpoints overwrite it.
    init_std: Optional[float] = None
    # Distillation to the target's top-32 (make_batch(teacher_ids=, teacher_p=, distill=True)): per row, beta times
    # sum_j p_j * (z[y] - z[id_j]), y the hard label (the argmax, or the data token when it is in the top-32). Added to
    # the hard CE on y it gives (1 - beta) * CE(y) + beta * CE(renormalized top-32). 0 trains on the hard label only.
    distill_beta: float = 0.0
    # First-error focal term (with D-PACE): in each block, the first supervised row the drafter's top-1 gets wrong
    # (the chain breaker) gets extra row weight first_error_alpha * c, c the target's top-1 probability there (1 without
    # target labels). 0 leaves the D-PACE weights as they are.
    first_error_alpha: float = 0.0

    @property
    def target_feature_size(self) -> int:
        return self.num_taps * self.target_hidden_size

    @property
    def rope_dim(self) -> int:
        """Channels RoPE rotates per head: the rotary part under MLA, the whole head under GQA."""
        return self.qk_rope_head_dim if self.attention_mode == "mla" else self.head_dim

    def rope_inv_freq(self) -> Optional[list]:
        """The ``rope_dim / 2`` pair frequencies under YaRN (TorchSpec ``LlamaYarnRotaryEmbedding``), else None."""
        if self.rope_yarn is None:
            return None
        return yarn_inv_freq(self.rope_dim, self.rope_theta, self.rope_yarn).tolist()

    @property
    def q_scale(self) -> float:
        """Factor on Q so the fused SDPA's ``1/sqrt(qk_dim)`` becomes YaRN's ``mscale^2/sqrt(qk_dim)`` (1 without
        YaRN). With ``mscale == mscale_all_dim`` YaRN leaves the cos/sin tables unscaled."""
        if self.rope_yarn is None:
            return 1.0
        y = self.rope_yarn
        if y.get("mscale", 1.0) != y.get("mscale_all_dim", 0.0):
            raise ValueError(f"YaRN with mscale != mscale_all_dim scales the cos/sin tables, which is unsupported: {y}")
        return yarn_mscale(float(y["factor"]), float(y["mscale_all_dim"])) ** 2

    @classmethod
    def from_hf(cls, config: dict, **overrides) -> "DFlash2Config":
        """A DFlash2 checkpoint's ``config.json`` (e.g. RadixArk/Kimi-K3.1-Dflash2-Preview) as a DFlash2Config;
        ``overrides`` set the training-only fields."""
        d = config.get("dflash_config", {})
        layer_types = set(config.get("layer_types") or ["full_attention"])
        if layer_types != {"sliding_attention"}:
            raise ValueError(f"only all-sliding-window drafters are supported, got layer types {sorted(layer_types)}")
        rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
        mla = d.get("attention_mode", "gqa") == "mla"
        kw = dict(
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            num_layers=config["num_hidden_layers"],
            num_heads=config["num_attention_heads"],
            num_kv_heads=config["num_key_value_heads"],
            head_dim=(
                config.get("head_dim", 128) if not mla else config["qk_nope_head_dim"] + config["qk_rope_head_dim"]
            ),
            vocab_size=config["vocab_size"],
            num_taps=len(d["target_layer_ids"]),
            target_hidden_size=config["hidden_size"],
            block_size=d["block_size"],
            sliding_window=config["sliding_window"],
            rope_theta=float(rope.get("rope_theta", config.get("rope_theta", 10000.0))),
            rms_norm_eps=config["rms_norm_eps"],
            conv_kernel_size=d["conv_kernel_size"],
            conv_group_size=d["conv_group_size"],
            mask_token_id=d["mask_token_id"],
            attention_mode=d.get("attention_mode", "gqa"),
            causal_block=bool(config.get("is_causal", False)),
            rope_yarn=dict(rope) if rope.get("rope_type") == "yarn" else None,
            use_selector="selector_rank" in d,
            selector_rank=d.get("selector_rank", 256),
            selector_top_k=d.get("selector_top_k", 32),
            init_std=config.get("initializer_range"),
        )
        if mla:
            kw.update(
                {
                    k: config[k]
                    for k in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
                }
            )
        kw.update(overrides)
        return cls(**kw)


# --- helpers ---------------------------------------------------------------------------------------------------------


def yarn_mscale(factor: float, mscale: float) -> float:
    return 1.0 if factor <= 1 else 0.1 * mscale * math.log(factor) + 1.0


def yarn_inv_freq(dim: int, theta: float, yarn: dict) -> np.ndarray:
    """YaRN's ``dim / 2`` pair frequencies, computed as TorchSpec's ``LlamaYarnRotaryEmbedding`` does (fp32)."""
    factor, orig = float(yarn["factor"]), float(yarn["original_max_position_embeddings"])
    beta_fast, beta_slow = float(yarn.get("beta_fast", 32)), float(yarn.get("beta_slow", 1))
    ar = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    extra = (1.0 / np.float32(theta) ** ar).astype(np.float32)
    inter = (1.0 / (np.float32(factor) * np.float32(theta) ** ar)).astype(np.float32)
    corr = lambda rot: (dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(theta))
    low, high = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1).astype(np.float32)
    keep = (1.0 - ramp).astype(np.float32)
    return (inter * (1 - keep) + extra * keep).astype(np.float32)


def _tp_size() -> int:
    mesh = ttml.maybe_mesh()
    return mesh.axis_size("tp") if mesh is not None and mesh.has_axis("tp") else 1


def _dp_size() -> int:
    mesh = ttml.maybe_mesh()
    return mesh.axis_size("dp") if mesh is not None and mesh.has_axis("dp") else 1


def _init_from(array: np.ndarray, dtype=BF16):
    """An initializer that returns ``array`` (the full, unsharded value) through the caller's mapper, in ``dtype``."""

    def init(shape, mapper=None):
        a = np.ascontiguousarray(array, dtype=np.float32).reshape(shape)
        return ttml.autograd.Tensor.from_numpy(a, TILE, dtype, mapper)

    return init


def _native_dtype(param) -> ttnn.DataType:
    return param.tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype


def _halves_to_pairs(head_dim: int) -> np.ndarray:
    """Channel order that turns a rotate-half head (pairs ``(i, i + D/2)``) into an interleaved one (``(2i, 2i+1)``)."""
    half = head_dim // 2
    order = np.empty(head_dim, dtype=np.int64)
    order[0::2] = np.arange(half)
    order[1::2] = np.arange(half) + half
    return order


def _label_last_dim_sharded(value, axis):
    """Label ``value`` (a ttnn tensor whose last dim is already this device's slice over mesh ``axis``) as sharded
    along that dim, in place. ttnn ops such as matmul and slice do not carry the label through, and ttml's
    distributed layers and losses check it."""
    placements = list(ttml.core.distributed.placements_per_axis(value))
    placements[axis] = ttnn.PlacementShard(len(value.shape) - 1)
    ttml.core.distributed.set_placements_per_axis(value, placements)
    return value


class _FeatureShardedRowLinear(RowParallelLinear):
    """A row-parallel layer whose input is always this rank's slice of the features: the taps (fc), attention's
    fused heads (o_proj) and the packed SwiGLU (down_proj). ``RowParallelLinear`` reads the input's mesh label and
    scatters an input labelled replicated, but those ops do not carry ttnn's labels through, so the input is labelled
    sharded along its last dim first (its native value, which ``shard_features`` reads)."""

    def forward(self, x):
        _label_last_dim_sharded(x.get_value(ttml.autograd.PreferredPrecision.NATIVE), self.cluster_axis)
        return super().forward(x)


def _linear(in_f, out_f, kind: str, init=None):
    """``kind``: "col" (output sharded), "col_gather" (output gathered), "row" (input sharded), or a plain linear
    when no TP axis is open. ``init``: an initializer, or a float std for Normal(0, std)."""
    if isinstance(init, (int, float)):
        init = ttml.init.normal(0.0, float(init))
    if _tp_size() == 1:
        return LinearLayer(in_f, out_f, False, weight_init=init)
    if kind == "row":
        return _FeatureShardedRowLinear(in_f, out_f, has_bias=False, weight_init=init)
    return ColumnParallelLinear(in_f, out_f, has_bias=False, weight_init=init, gather_output=(kind == "col_gather"))


def _replicate(x):
    """Mark ``x`` as replicated over TP before column-parallel projections: identity forward, and backward sums the
    input gradients of every projection that reads it in one all-reduce (identity on one device). Several
    projections of one input share one call, rather than each ColumnParallelLinear broadcasting its own copy."""
    if _tp_size() == 1:
        return x
    return ttml.ops.distributed.broadcast(x, ttml.mesh().axis_index("tp"))


def _project(x, linear):
    """``linear`` applied to an input already passed through ``_replicate``, so the projection adds no broadcast."""
    return ttml.ops.linear.linear(x, linear.weight.tensor, None)


def _matmul_config():
    """ttml's matmul configuration (``core::ComputeKernelConfig::matmul``): HiFi4 with fp32 accumulation."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


def _core_grid(t):
    g = t.device().compute_with_storage_grid_size()
    return ttnn.CoreGrid(y=g.y, x=g.x)


class _FusedLinear(ttml.autograd.Function):
    """``x @ [W_1; ...; W_n]^T`` as one matmul over the weights concatenated along their output rows, split back
    into the n outputs: projections of one input (q/k/v, a conv's two kernel projections, the context's k/v) read
    it once, and their input gradient comes out of one matmul (summed over every output feature in fp32) instead of
    separate matmuls summed in bf16. Same matmul configuration and grid as ttml's linear; the weight gradients are
    the same per row."""

    @staticmethod
    def forward(ctx, x, *weights):
        xv = x.get_value()
        ws = [w.get_value() for w in weights]
        w = ttnn.concat(ws, 2) if len(ws) > 1 else ws[0]
        y = ttnn.linear(xv, w, transpose_b=True, compute_kernel_config=_matmul_config(), core_grid=_core_grid(xv))
        ctx.x, ctx.w, ctx.rows = xv, w, [t.shape[-2] for t in ws]
        lead = list(y.shape)[:-1]
        outs, start = [], 0
        for r in ctx.rows:
            outs.append(ttnn.slice(y, [0] * len(lead) + [start], lead + [start + r]))
            start += r
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        cfg, grid = _matmul_config(), _core_grid(ctx.x)
        h, n = ctx.x.shape[-1], sum(ctx.rows)
        m = int(np.prod(list(ctx.x.shape)[:-1]))
        g = ttnn.reshape(ttnn.concat(list(grads), 3) if len(grads) > 1 else grads[0], [m, n])
        g_w = ttnn.matmul(g, ttnn.reshape(ctx.x, [m, h]), transpose_a=True, compute_kernel_config=cfg, core_grid=grid)
        g_x = ttnn.reshape(ttnn.matmul(g, ctx.w, compute_kernel_config=cfg, core_grid=grid), list(ctx.x.shape))
        g_ws, start = [], 0
        for r in ctx.rows:
            g_ws.append(ttnn.reshape(ttnn.slice(g_w, [start, 0], [start + r, h]), [1, 1, r, h]))
            start += r
        return (g_x, *g_ws)


class _LMHead(ttml.autograd.Function):
    """This device's vocabulary-shard logits ``x @ W^T`` for the frozen LM head ``W`` ``[1, 1, V / tp, hidden]``, ``x``
    already through ``_replicate``. Forward against ``w_t``, ``W^T`` zero-padded to ``n_pad`` columns, under an explicit
    2D program config whose per-core width is a whole number of 4-tile subblocks (the 605 tiles of a GLM shard split
    into 51 per core otherwise, and the automatic config runs at under half the backward's rate), then sliced back to
    the shard; the products and their K order are unchanged, so the logits are the same bits. Backward ``g @ W`` as
    ttml's linear (no weight gradient)."""

    @staticmethod
    def forward(ctx, x, w, w_t, local_v):
        xv = x.get_value()
        grid = xv.device().compute_with_storage_grid_size()
        m_tiles = int(np.prod(list(xv.shape)[:-1])) // 32
        k_tiles, n_pad = xv.shape[-1] // 32, w_t.shape[-1] // 32
        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=4 if k_tiles % 4 == 0 else 1,
            out_subblock_h=1,
            out_subblock_w=4,
            out_block_h=-(-m_tiles // grid.y),
            out_block_w=4,
            per_core_M=-(-m_tiles // grid.y),
            per_core_N=n_pad // grid.x,
            transpose_mcast=False,
            fused_activation=None,
        )
        y = ttnn.matmul(xv, w_t, program_config=pc, compute_kernel_config=_matmul_config())
        ctx.w, ctx.shape = w, list(xv.shape)
        lead = list(y.shape)[:-1]
        y = ttnn.slice(y, [0] * len(lead) + [0], lead + [local_v]) if n_pad * 32 != local_v else y
        return _label_last_dim_sharded(y, ttml.mesh().axis_index("tp")) if _tp_size() > 1 else y

    @staticmethod
    def backward(ctx, grad):
        m = int(np.prod(ctx.shape[:-1]))
        g = ttnn.reshape(grad, [m, grad.shape[-1]])
        g_x = ttnn.matmul(g, ctx.w, compute_kernel_config=_matmul_config(), core_grid=_core_grid(grad))
        return ttnn.reshape(g_x, ctx.shape)


class _ReplicatePartition(ttml.autograd.Function):
    """``(x, this device's 1/tp column slice of x)`` for a TP-replicated ``x`` read both by column-parallel
    projections (the first output, whose gradient is each device's partial sum) and per channel slice (the second).
    Backward: the partial gradient reduce-scattered over TP plus the slice's own gradient, all-gathered. That is the
    sum of a ``_replicate`` all-reduce (reduce-scatter + all-gather) and a ``partition`` all-gather, element for
    element, with one all-gather fewer."""

    @staticmethod
    def forward(ctx, x, axis):
        v = x.get_value()
        ctx.axis = axis
        return v, ttnn.mesh_partition(v, 3, cluster_axis=axis)

    @staticmethod
    def backward(ctx, g_full, g_local):
        dist = ttml.core.distributed
        return dist.all_gather(ttnn.add(dist.reduce_scatter(g_full, 3, ctx.axis), g_local), 3, ctx.axis)


def pack_gate_up(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """``[I, hidden]`` gate and up weights -> the ``gate_up_proj`` weight ``[2I, hidden]``, whose TP shard ``i`` (rows
    ``[i * 2I/tp, (i + 1) * 2I/tp)``) is ``[gate_i | up_i]``: the packed ``[gate | up]`` layout ``swiglu_packed`` reads
    on each device."""
    tp = _tp_size()
    gate, up = np.asarray(gate), np.asarray(up)
    return np.concatenate([gate.reshape(tp, -1, gate.shape[-1]), up.reshape(tp, -1, up.shape[-1])], 1).reshape(
        -1, gate.shape[-1]
    )


def unpack_gate_up(packed: np.ndarray) -> tuple:
    """Inverse of ``pack_gate_up`` over the last two dims: ``[..., 2I, hidden]`` -> (gate, up), ``[..., I, hidden]``."""
    tp = _tp_size()
    lead, (rows, cols) = packed.shape[:-2], packed.shape[-2:]
    per = packed.reshape(*lead, tp, 2, rows // (2 * tp), cols)
    return per[..., 0, :, :].reshape(*lead, rows // 2, cols), per[..., 1, :, :].reshape(*lead, rows // 2, cols)


def tap_major_permutation(num_taps: int, target_hidden: int, tp: int) -> np.ndarray:
    """fc's input-feature order under ``tap_major_features``: device-order feature ``i`` is checkpoint (concatenated
    taps) feature ``P[i]``. TP device ``d`` holds columns ``[d h, (d + 1) h)`` of every tap (``h = target_hidden /
    tp``), concatenated over taps, so its local feature ``t h + j`` is ``t target_hidden + d h + j``. Same as
    ``dflash_taps.wire.drafter_fc_permutation``."""
    if target_hidden % tp or (target_hidden // tp) % 32:
        raise ValueError(f"{target_hidden} tap columns do not split into 32-wide tiles over TP {tp}")
    h = target_hidden // tp
    d, t, j = np.meshgrid(np.arange(tp), np.arange(num_taps), np.arange(h), indexing="ij")
    return (t * target_hidden + d * h + j).reshape(-1)


def fc_weight_to_checkpoint(cfg: "DFlash2Config", w: np.ndarray) -> np.ndarray:
    """Inverse of the load-time permutation: fc's ``[hidden, features]`` weight in device order -> checkpoint order."""
    if not cfg.tap_major_features:
        return w
    out = np.empty_like(w)
    out[..., tap_major_permutation(cfg.num_taps, cfg.target_hidden_size, _tp_size())] = w
    return out


def _reduce_partial(x):
    """Sum a row-parallel partial result over TP (identity on one device)."""
    if _tp_size() == 1:
        return x
    return ttml.ops.distributed.all_reduce(x, True, ttml.mesh().axis_index("tp"))


def _ones(shape):
    return Parameter(ttml.init.ones()(shape))


# --- modules ---------------------------------------------------------------------------------------------------------


class GroupedDynamicCausalConv(AbstractModuleBase):
    """DFlash 2's convolution pair. ``kernel_projection`` is held as its prepare and finish halves (rows ``[:K*G]`` and
    ``[K*G:]`` of upstream's weight).

    Replicated (one device, or ``shard_conv=False``): both halves and ``base_kernel`` are whole on every device, and
    the convs run on replicated activations. Sharded (``shard_conv`` under TP): device d owns channels
    ``[d*C/TP, (d+1)*C/TP)``, so groups ``[d*G/TP, (d+1)*G/TP)``; its projection rows are those groups' kernel values,
    ``[K, Gp]`` with the group axis padded to a multiple of 32 (zero rows), and its base kernel is its channel slice.
    """

    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.cfg = cfg
        tp = _tp_size()
        self.sharded = cfg.shard_conv and tp > 1
        groups = cfg.hidden_size // cfg.conv_group_size
        # TorchSpec DFlashGroupedConv init: a zero kernel projection and a base kernel of 1 at offset 0, so both convs
        # start as the identity (a random projection makes prepare/finish compound multiplicatively from scratch).
        base = np.zeros((cfg.conv_kernel_size, cfg.hidden_size), dtype=np.float32)
        base[0] = 1.0
        if self.sharded:
            if groups % tp:
                raise ValueError(f"{groups} conv groups do not split over TP {tp}")
            self.axis = ttml.mesh().axis_index("tp")
            self.local_groups = groups // tp
            self.padded_groups = -(-self.local_groups // 32) * 32
            rows = tp * cfg.conv_kernel_size * self.padded_groups
            mesh = ttml.mesh()
            proj_mapper, base_mapper = mesh.axis_mapper("tp", tdim=2), mesh.axis_mapper("tp", tdim=3)
            zeros, ident = ttml.init.zeros(), _init_from(base)
            self.prepare_projection = Parameter(zeros((1, 1, rows, cfg.hidden_size), mapper=proj_mapper))
            self.finish_projection = Parameter(zeros((1, 1, rows, cfg.hidden_size), mapper=proj_mapper))
            self.prepare_base = Parameter(ident((1, 1, cfg.conv_kernel_size, cfg.hidden_size), mapper=base_mapper))
            self.finish_base = Parameter(ident((1, 1, cfg.conv_kernel_size, cfg.hidden_size), mapper=base_mapper))
        else:
            half = cfg.conv_kernel_size * groups
            zeros, ident = ttml.init.zeros(), _init_from(base)
            self.prepare_projection = Parameter(zeros((1, 1, half, cfg.hidden_size)))
            self.finish_projection = Parameter(zeros((1, 1, half, cfg.hidden_size)))
            self.prepare_base = Parameter(ident((1, 1, cfg.conv_kernel_size, cfg.hidden_size)))
            self.finish_base = Parameter(ident((1, 1, cfg.conv_kernel_size, cfg.hidden_size)))

    def shard_projection(self, half: np.ndarray) -> np.ndarray:
        """Upstream's ``[K * G, C]`` projection half (rows ``o * G + g``) as the sharded layout: device d's block holds
        rows ``o * Gp + gl`` for its groups ``g = d * G/TP + gl``, zero for ``gl >= G/TP``."""
        kk, groups, tp = self.cfg.conv_kernel_size, self.cfg.hidden_size // self.cfg.conv_group_size, _tp_size()
        gl, gp = self.local_groups, self.padded_groups
        w = np.asarray(half, dtype=np.float32).reshape(kk, tp, gl, -1)
        out = np.zeros((tp, kk, gp, w.shape[-1]), dtype=np.float32)
        out[:, :, :gl] = w.transpose(1, 0, 2, 3)
        return out.reshape(tp * kk * gp, -1)

    def load(self, projection: np.ndarray, base: np.ndarray) -> None:
        """Upstream's ``kernel_projection.weight`` ``[2 K G, C]`` and ``base_kernel`` ``[2, K, C]``."""
        half = projection.shape[0] // 2
        halves = (projection[:half], projection[half:])
        mesh = ttml.maybe_mesh()
        for p, w in zip((self.prepare_projection, self.finish_projection), halves):
            if self.sharded:
                w = self.shard_projection(w)
            mapper = mesh.axis_mapper("tp", tdim=2) if self.sharded else None
            p.tensor.assign(_init_from(w, _native_dtype(p))((1, 1, *w.shape), mapper=mapper))
        for p, b in zip((self.prepare_base, self.finish_base), base):
            mapper = mesh.axis_mapper("tp", tdim=3) if self.sharded else None
            p.tensor.assign(_init_from(b, _native_dtype(p))((1, 1, *b.shape), mapper=mapper))

    def export(self, grad: bool = False) -> tuple:
        """Inverse of ``load``: upstream's ``kernel_projection.weight`` ``[2 K G, C]`` and ``base_kernel`` ``[2, K, C]``
        (their gradients with ``grad``)."""
        kk, groups, tp = self.cfg.conv_kernel_size, self.cfg.hidden_size // self.cfg.conv_group_size, _tp_size()
        halves, bases = [], []
        for p, b in ((self.prepare_projection, self.prepare_base), (self.finish_projection, self.finish_base)):
            ps = _replica0_shards(_param_value(p, grad))
            bs_ = _replica0_shards(_param_value(b, grad))
            if self.sharded:
                w = np.concatenate(ps, axis=2)[0, 0].reshape(tp, kk, self.padded_groups, -1)[:, :, : self.local_groups]
                halves.append(w.transpose(1, 0, 2, 3).reshape(kk * groups, -1))
                bases.append(np.concatenate(bs_, axis=3)[0, 0])
            else:
                halves.append(ps[0][0, 0])
                bases.append(bs_[0][0, 0])
        return np.concatenate(halves, 0), np.stack(bases)

    def _conv(self, x, dynamic, base):
        return ttml.ops.conv.grouped_dynamic_causal_conv(
            x, dynamic, base, self.cfg.block_size, self.cfg.conv_group_size
        )

    def prepare(self, x, column_parallel_readers: bool = False):
        """``x`` replicated -> (prepared ``x`` replicated, the finish half's dynamic kernel for ``finish``).

        Sharded, the prepared ``x`` is all-gathered from each device's channel slice. With ``column_parallel_readers``
        (it is read only by column-parallel projections, whose input gradients are per-device partial sums, and the
        caller does not ``_replicate`` it), the all-gather's backward reduce-scatters those partial sums: the slice of
        their all-reduce, with no all-gather. Otherwise its gradient arrives replicated and each device takes its
        slice. The input's own gradient (``_ReplicatePartition``) adds the kernel projections' reduce-scattered
        partial sums to the slice's gradient before one all-gather."""
        projections = (self.prepare_projection.tensor, self.finish_projection.tensor)
        if not self.sharded:
            dyn, fin = _FusedLinear.apply(x, *projections)
            return self._conv(x, dyn, self.prepare_base.tensor), fin
        dist = ttml.ops.distributed
        xb, x_local = _ReplicatePartition.apply(x, self.axis)
        dyn, fin = _FusedLinear.apply(xb, *projections)
        local = self._conv(x_local, dyn, self.prepare_base.tensor)
        grad_type = dist.GradOutputType.SHARDED if column_parallel_readers else dist.GradOutputType.REPLICATED
        return dist.all_gather(local, 3, self.axis, grad_type), fin

    def finish(self, x, dynamic):
        """Replicated: ``x`` is the reduced projection output. Sharded: ``x`` is each device's partial sum of it, which
        this reduce-scatters, convolves per channel slice and all-gathers back to replicated."""
        if not self.sharded:
            return self._conv(x, dynamic, self.finish_base.tensor)
        dist = ttml.ops.distributed
        local = self._conv(dist.reduce_scatter(x, 3, self.axis), dynamic, self.finish_base.tensor)
        return dist.all_gather(local, 3, self.axis, dist.GradOutputType.REPLICATED)


class DFlash2Attention(AbstractModuleBase):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        tp = _tp_size()
        if cfg.num_heads % tp or cfg.num_kv_heads % tp:
            raise ValueError(f"{cfg.num_heads} query / {cfg.num_kv_heads} KV heads do not split over TP {tp}")
        self.cfg = cfg
        self.local_heads = cfg.num_heads // tp
        self.local_kv_heads = cfg.num_kv_heads // tp
        h, d = cfg.hidden_size, cfg.head_dim
        std = cfg.init_std
        self.q_proj = _linear(h, cfg.num_heads * d, "col", std)
        self.k_proj = _linear(h, cfg.num_kv_heads * d, "col", std)
        self.v_proj = _linear(h, cfg.num_kv_heads * d, "col", std)
        self.o_proj = _linear(cfg.num_heads * d, h, "row", std)
        self.q_norm = _ones((1, 1, 1, d))
        self.k_norm = _ones((1, 1, 1, d))

    def _heads(self, x, n):
        return ttml.ops.multi_head_utils.split_heads(x, n) if n > 1 else x

    @staticmethod
    def _head_gamma(norm):
        """A per-head norm's gamma (``q_norm``/``k_norm``), replicated over TP but applied to each device's own heads:
        through ``_replicate``, whose backward all-reduces its gradient over TP so every device gets the sum over all
        heads."""
        return _replicate(norm.tensor)

    def context_kv(self, context, rope_ctx):
        """Keys and values of the projected context ``[1, 1, C, hidden]``, already passed through ``_replicate``:
        ``[1, G, C, D]`` each."""
        eps = self.cfg.rms_norm_eps
        k, v = self.project_kv(context)
        k = ttml.ops.rope.rope(ttml.ops.rmsnorm.rmsnorm(k, self._head_gamma(self.k_norm), eps), rope_ctx)
        return k, v

    def project_qkv(self, x):
        """Head-split q, k, v projections of ``x`` (one fused matmul), before the norms and RoPE."""
        q, k, v = _FusedLinear.apply(x, self.q_proj.weight.tensor, self.k_proj.weight.tensor, self.v_proj.weight.tensor)
        return (
            self._heads(q, self.local_heads),
            self._heads(k, self.local_kv_heads),
            self._heads(v, self.local_kv_heads),
        )

    def project_kv(self, x):
        """Head-split k, v projections of ``x`` (one fused matmul), before the norm and RoPE."""
        k, v = _FusedLinear.apply(x, self.k_proj.weight.tensor, self.v_proj.weight.tensor)
        return self._heads(k, self.local_kv_heads), self._heads(v, self.local_kv_heads)

    def forward(self, x, ctx_kv, rope_rows, mask, groups=None, kv_ranges=None, partial=False, replicate_input=True):
        """With ``partial``, the output projection's per-device partial sums, before its all-reduce. Without
        ``replicate_input``, ``x`` already sums its projections' partial input gradients over TP (a sharded conv's
        ``prepare(..., column_parallel_readers=True)``)."""
        eps = self.cfg.rms_norm_eps
        if replicate_input:
            x = _replicate(x)
        q, k, v = self.project_qkv(x)
        q = ttml.ops.rope.rope(ttml.ops.rmsnorm.rmsnorm(q, self._head_gamma(self.q_norm), eps), rope_rows)
        k = ttml.ops.rope.rope(ttml.ops.rmsnorm.rmsnorm(k, self._head_gamma(self.k_norm), eps), rope_rows)
        sdpa = (
            ttml.ops.attention.scaled_dot_product_attention_composite
            if self.cfg.composite_sdpa
            else ttml.ops.attention.scaled_dot_product_attention
        )
        if kv_ranges is not None:
            k_all = ttml.ops.reshape.concat([ctx_kv[0], k], 2)
            v_all = ttml.ops.reshape.concat([ctx_kv[1], v], 2)
            out = ttml.ops.attention.scaled_dot_product_attention(q, k_all, v_all, mask, kv_tile_ranges=kv_ranges)
        elif groups is None:
            k_all = ttml.ops.reshape.concat([ctx_kv[0], k], 2)
            v_all = ttml.ops.reshape.concat([ctx_kv[1], v], 2)
            out = sdpa(q, k_all, v_all, mask)
        else:
            sl = ttml.ops.reshape.slice
            outs = []
            for g in groups:
                k_g = ttml.ops.reshape.concat(
                    [sl(ctx_kv[0], 2, g.ctx_start, g.ctx_end), sl(k, 2, g.row_start, g.row_end)], 2
                )
                v_g = ttml.ops.reshape.concat(
                    [sl(ctx_kv[1], 2, g.ctx_start, g.ctx_end), sl(v, 2, g.row_start, g.row_end)], 2
                )
                outs.append(sdpa(sl(q, 2, g.row_start, g.row_end), k_g, v_g, g.mask))
            out = ttml.ops.reshape.concat(outs, 2)
        if self.local_heads > 1:
            out = ttml.ops.multi_head_utils.heads_fusion(out)
        if partial:
            return ttml.ops.linear.linear(out, self.o_proj.weight.tensor, None)
        return self.o_proj(out)


class DFlash2MLAAttention(AbstractModuleBase):
    """Multi-head latent attention over the context and the block rows (TorchSpec ``K3DSparkMLAAttention``).

    Under TP, ``q_b_proj`` and ``kv_b_proj`` are column-parallel over heads and ``o_proj`` row-parallel; ``q_a_proj``,
    ``kv_a_proj_with_mqa`` and both latent norms are replicated and run on replicated inputs. The latents and the
    shared rotary key pass through ``_replicate`` before the head-parallel part, so their backward all-reduces the
    per-device partial gradients and everything upstream (the replicated weights, the context, the block rows) gets
    the full gradient on every device.
    """

    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        tp = _tp_size()
        if cfg.num_heads % tp:
            raise ValueError(f"{cfg.num_heads} heads do not split over TP {tp}")
        self.cfg = cfg
        self.local_heads = cfg.num_heads // tp
        h, qk = cfg.hidden_size, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.q_a_proj = LinearLayer(h, cfg.q_lora_rank, False)
        self.q_a_layernorm = _ones((1, 1, 1, cfg.q_lora_rank))
        self.q_b_proj = _linear(cfg.q_lora_rank, cfg.num_heads * qk, "col")
        self.kv_a_proj_with_mqa = LinearLayer(h, cfg.kv_lora_rank + cfg.qk_rope_head_dim, False)
        self.kv_a_layernorm = _ones((1, 1, 1, cfg.kv_lora_rank))
        self.kv_b_proj = _linear(cfg.kv_lora_rank, cfg.num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), "col")
        self.o_proj = _linear(cfg.num_heads * cfg.v_head_dim, h, "row")

    def _kv(self, x, rope):
        """Keys ``[B, Hl, S, qk]`` and values ``[B, Hl, S, v]`` of rows ``x`` ``[B, 1, S, hidden]`` at ``rope``'s
        positions."""
        cfg, sl = self.cfg, ttml.ops.reshape.slice
        r = cfg.kv_lora_rank
        kv = ttml.ops.linear.linear(x, self.kv_a_proj_with_mqa.weight.tensor, None)
        latent = ttml.ops.rmsnorm.rmsnorm(sl(kv, 3, 0, r), self.kv_a_layernorm.tensor, cfg.rms_norm_eps)
        k_rope = ttml.ops.rope.rope(sl(kv, 3, r, r + cfg.qk_rope_head_dim), rope)
        kv_up = _project(_replicate(latent), self.kv_b_proj)
        return ttml.ops.mla.kv_assemble(
            kv_up, _replicate(k_rope), self.local_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
        )

    def context_kv(self, context, rope_ctx):
        return self._kv(context, rope_ctx)

    def forward(self, x, ctx_kv, rope_rows, mask, groups=None, kv_ranges=None, partial=False, replicate_input=True):
        """``x`` feeds replicated projections, so its gradient is replicated: ``replicate_input`` has no effect."""
        if groups is not None:
            raise ValueError("MLA attention runs as one call per layer (kv_tile_ranges or the dense mask), not groups")
        cfg = self.cfg
        latent = ttml.ops.rmsnorm.rmsnorm(
            ttml.ops.linear.linear(x, self.q_a_proj.weight.tensor, None), self.q_a_layernorm.tensor, cfg.rms_norm_eps
        )
        q = ttml.ops.rope.mla_q_rope(
            _project(_replicate(latent), self.q_b_proj), rope_rows, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
        )
        if cfg.q_scale != 1.0:
            q = ttml.ops.binary.mul(q, cfg.q_scale)
        k, v = self._kv(x, rope_rows)
        k_all = ttml.ops.reshape.concat([ctx_kv[0], k], 2)
        v_all = ttml.ops.reshape.concat([ctx_kv[1], v], 2)
        if kv_ranges is not None:
            out = ttml.ops.attention.scaled_dot_product_attention(q, k_all, v_all, mask, kv_tile_ranges=kv_ranges)
        else:
            sdpa = (
                ttml.ops.attention.scaled_dot_product_attention_composite
                if cfg.composite_sdpa
                else ttml.ops.attention.scaled_dot_product_attention
            )
            out = sdpa(q, k_all, v_all, mask)
        if self.local_heads > 1:
            out = ttml.ops.multi_head_utils.heads_fusion(out)
        if partial:
            return ttml.ops.linear.linear(out, self.o_proj.weight.tensor, None)
        return self.o_proj(out)


class DFlash2Layer(AbstractModuleBase):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.input_layernorm = _ones((1, 1, 1, h))
        self.post_attention_layernorm = _ones((1, 1, 1, h))
        self.self_attn = DFlash2MLAAttention(cfg) if cfg.attention_mode == "mla" else DFlash2Attention(cfg)
        if cfg.use_conv:
            self.attention_conv = GroupedDynamicCausalConv(cfg)
            self.mlp_conv = GroupedDynamicCausalConv(cfg)
        # gate and up in one column-parallel weight, packed per device (``pack_gate_up``) for ``swiglu_packed``
        self.gate_up_proj = _linear(h, 2 * cfg.intermediate_size, "col", cfg.init_std)
        self.down_proj = _linear(cfg.intermediate_size, h, "row", cfg.init_std)

    def forward(self, x, ctx_kv, rope_rows, mask, groups=None, kv_ranges=None):
        eps = self.cfg.rms_norm_eps
        if not self.cfg.use_conv:
            attn = self.self_attn(
                ttml.ops.rmsnorm.rmsnorm(x, self.input_layernorm.tensor, eps),
                ctx_kv,
                rope_rows,
                mask,
                groups,
                kv_ranges,
            )
            h = ttml.ops.binary.add(x, attn)
            normed = ttml.ops.rmsnorm.rmsnorm(h, self.post_attention_layernorm.tensor, eps)
            act = ttml.ops.swiglu_packed.swiglu_packed(_project(_replicate(normed), self.gate_up_proj))
            return ttml.ops.binary.add(h, self.down_proj(act))
        # Sharded convs: the finish convs take partial sums, before the reduction, and the prepared rows feed the
        # column-parallel projections directly (GQA q/k/v, gate/up), their input gradients reduce-scattered by the
        # prepare conv's all-gather (no _replicate).
        sharded = self.attention_conv.sharded
        gqa = self.cfg.attention_mode != "mla"
        normed, dyn = self.attention_conv.prepare(
            ttml.ops.rmsnorm.rmsnorm(x, self.input_layernorm.tensor, eps), column_parallel_readers=sharded and gqa
        )
        attn = self.self_attn(
            normed, ctx_kv, rope_rows, mask, groups, kv_ranges, partial=sharded, replicate_input=not (sharded and gqa)
        )
        h = ttml.ops.binary.add(x, self.attention_conv.finish(attn, dyn))
        normed, dyn = self.mlp_conv.prepare(
            ttml.ops.rmsnorm.rmsnorm(h, self.post_attention_layernorm.tensor, eps), column_parallel_readers=sharded
        )
        act = ttml.ops.swiglu_packed.swiglu_packed(
            _project(normed if sharded else _replicate(normed), self.gate_up_proj)
        )
        down = ttml.ops.linear.linear(act, self.down_proj.weight.tensor, None) if sharded else self.down_proj(act)
        return ttml.ops.binary.add(h, self.mlp_conv.finish(down, dyn))


class _VocabGather(ttml.autograd.Function):
    """``out[..., k] = logits[..., index[..., k]] * mask[..., k]`` on each device's vocabulary shard (``index`` local,
    ``mask`` 0 where the candidate lives on another device); backward scatter-adds the gradient back into the shard."""

    @staticmethod
    def forward(ctx, logits, index, mask):
        v = logits.get_value()
        ctx.shape, ctx.dtype, ctx.index, ctx.mask = list(v.shape), v.dtype, index, mask
        return ttnn.multiply(ttnn.gather(v, -1, index), mask)

    @staticmethod
    def backward(ctx, grad):
        zeros = ttnn.zeros(ctx.shape, dtype=ctx.dtype, layout=TILE, device=grad.device())
        return ttnn.scatter_add(zeros, -1, ctx.index, ttnn.multiply(grad, ctx.mask))


class _WeightedRowSum(ttml.autograd.Function):
    """``out[b, 0, r, 0] = sum_j x[b, 0, r, j] * w[b, 0, r, j]`` for a constant ``w`` (gradient flows to ``x`` only)."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return ttnn.sum(ttnn.multiply(x.get_value(), w), dim=-1, keepdim=True)

    @staticmethod
    def backward(ctx, grad):
        return ttnn.multiply(grad, ctx.w)


def _tp_axis():
    """The TP mesh axis index, or None on one TP device."""
    return ttml.mesh().axis_index("tp") if _tp_size() > 1 else None


def _rows_2d(t, width):
    """``[B, 1, R, width]`` -> ``[1, 1, B * R, width]`` (a free view for whole 32-row tiles)."""
    b, r = t.shape[0], t.shape[-2]
    return t if b == 1 else ttnn.reshape(t, [1, 1, b * r, width])


class _CodebookRows(ttml.autograd.Function):
    """``rows[b, 0, r, :] = table[0, 0, :, ids[b, r]]`` for a codebook held transposed and sharded by vocabulary over TP
    (``[1, 1, rank, V / tp]`` per device), as ``onehot @ table^T`` on each device's shard (``onehot`` ``[B, 1, R, V /
    tp]``, one 1.0 per row on the device owning its id, from ``scatter_to_dense``) all-reduced over TP. Every row has
    one non-zero product, so the rows are the table's bf16 values exactly. Backward: ``grad^T @ onehot``, the rows'
    gradients summed per id in fp32 on the owning device."""

    @staticmethod
    def forward(ctx, table, onehot):
        local = ttnn.matmul(onehot, table.get_value(), transpose_b=True, compute_kernel_config=_matmul_config())
        ctx.onehot = onehot
        return ttml.core.distributed.all_reduce(local, _tp_axis()) if _tp_size() > 1 else local

    @staticmethod
    def backward(ctx, grad):
        oh = _rows_2d(ctx.onehot, ctx.onehot.shape[-1])
        g = _rows_2d(grad, grad.shape[-1])
        return ttnn.matmul(g, oh, transpose_a=True, dtype=ttnn.DataType.FLOAT32, compute_kernel_config=_matmul_config())


class _SelectorScores(ttml.autograd.Function):
    """Each device's share of the candidate scores ``logit + <v_r, successor_codebook[candidate]>`` (``v`` ``[B, 1, R,
    rank]`` = predecessor row * hidden projection, replicated): ``z = logits + v @ succ`` over its vocabulary shard
    (``succ`` ``[1, 1, rank, V / tp]``), gathered at the candidates it owns (``index`` local column, ``mask`` 1 where
    owned), 0 for the others; the caller all-reduces over TP. Backward: the scores' gradient scattered back into a dense
    shard ``gz`` (``scatter_to_dense`` on the global ``cand_ids``), which is the logits' gradient; ``gz @ succ^T``
    all-reduced over TP in fp32 for ``v``; ``v^T @ gz`` for this device's codebook shard (products exact, fp32
    sums)."""

    @staticmethod
    def forward(ctx, logits, v, succ, index, mask, cand_ids, k):
        cfg = _matmul_config()
        vv, st = v.get_value(), succ.get_value()
        z = ttnn.add(logits.get_value(), ttnn.matmul(vv, st, compute_kernel_config=cfg))
        ctx.vv, ctx.st, ctx.cand_ids, ctx.k = vv, st, cand_ids, k
        return ttnn.multiply(ttnn.gather(z, -1, index), mask)

    @staticmethod
    def backward(ctx, grad):
        cfg, f32 = _matmul_config(), ttnn.DataType.FLOAT32
        local_v = ctx.st.shape[-1]
        gz = ttml.ops.metal.scatter_to_dense(ctx.cand_ids, ctx.k, local_v, grad, _tp_axis())
        g_v = ttnn.matmul(gz, ctx.st, transpose_b=True, dtype=f32, compute_kernel_config=cfg)
        if _tp_size() > 1:
            g_v = ttml.core.distributed.all_reduce(g_v, _tp_axis())
        rank = ctx.vv.shape[-1]
        g_s = ttnn.matmul(
            _rows_2d(ctx.vv, rank), _rows_2d(gz, local_v), transpose_a=True, dtype=f32, compute_kernel_config=cfg
        )
        return gz, ttnn.typecast(g_v, BF16), g_s


class CandidateSelector(AbstractModuleBase):
    """DFlash2's low-rank transition selector (TorchSpec ``CandidateSelector``). ``hidden_projection`` is replicated
    over TP; both codebooks are held transposed, ``[1, 1, rank, V]``, and sharded by vocabulary over TP like the LM
    head (each device ``[1, 1, rank, V / tp]``), so each device scores the candidates in its own vocabulary shard
    (``_SelectorScores``) and holds, sums and updates only its shard's gradient."""

    CODEBOOKS = ("predecessor_codebook", "successor_codebook")

    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.cfg = cfg
        r, tp = cfg.selector_rank, _tp_size()
        if cfg.vocab_size % (tp * 32):
            raise ValueError(f"vocabulary {cfg.vocab_size} does not split into 32-wide tiles over TP {tp}")
        init = None if cfg.init_std is None else ttml.init.normal(0.0, cfg.init_std)
        self.hidden_projection = LinearLayer(cfg.hidden_size, r, False, weight_init=init)
        rng = np.random.default_rng(0)
        for name in self.CODEBOOKS:
            table = rng.normal(0.0, 0.02, (cfg.vocab_size, r)).astype(np.float32)
            setattr(self, name, Parameter(_init_from(table.T)((1, 1, r, cfg.vocab_size), mapper=self._mapper())))

    @staticmethod
    def _mapper():
        return ttml.mesh().axis_mapper("tp", tdim=3) if _tp_size() > 1 else None

    def load_codebook(self, name: str, table: np.ndarray) -> None:
        """Assign a ``[vocab, rank]`` codebook (the checkpoint's layout)."""
        p = getattr(self, name)
        t = np.ascontiguousarray(np.asarray(table, dtype=np.float32).T)
        p.tensor.assign(_init_from(t, _native_dtype(p))((1, 1, *t.shape), mapper=self._mapper()))

    def codebook(self, name: str, grad: bool = False) -> np.ndarray:
        """A codebook (its gradient with ``grad``) in the checkpoint's ``[vocab, rank]`` layout, from replica 0."""
        shards = _replica0_shards(_param_value(getattr(self, name), grad))
        return np.ascontiguousarray(np.concatenate(shards, axis=3)[0, 0].T)

    def loss(self, hidden, logits, cand_index, cand_mask, cand_ids, pred_ids, targets):
        """Per-row selector cross-entropy ``[B, 1, rows, 1]``. ``hidden``: final-normed rows; ``logits``: this device's
        vocabulary shard; ``cand_index``/``cand_mask``: each candidate's local column and whether it is on this device;
        ``cand_ids`` ``[B, rows * K]`` global ids; ``pred_ids`` ``[B, rows]`` each row's predecessor token; ``targets``
        ``[B, rows]`` the label's candidate slot."""
        cfg, axis = self.cfg, _tp_axis()
        local_v = cfg.vocab_size // _tp_size()
        onehot = ttml.ops.metal.scatter_to_dense(pred_ids.get_value(), 1, local_v, None, axis)
        pred = _CodebookRows.apply(self.predecessor_codebook.tensor, onehot)
        h = ttml.ops.linear.linear(hidden, self.hidden_projection.weight.tensor, None)
        v = ttml.ops.binary.mul(pred, h)
        scores = _SelectorScores.apply(
            logits, v, self.successor_codebook.tensor, cand_index, cand_mask, cand_ids.get_value(), cfg.selector_top_k
        )
        if axis is not None:
            scores = ttml.ops.distributed.all_reduce(scores, True, axis)
        return ttml.ops.loss.cross_entropy_loss(scores, targets, ttml.ops.ReduceType.NONE)


def _host_shards(t) -> np.ndarray:
    """A device tensor -> host ``[devices, ...]`` in mesh row-major order (one entry without a mesh)."""
    mesh = ttml.maybe_mesh()
    if mesh is None:
        return ttnn.to_torch(t).float().numpy()[None]
    return np.stack([ttnn.to_torch(s).float().numpy() for s in ttnn.get_device_tensors(t)])


def select_candidates(cfg: DFlash2Config, logits, labels: np.ndarray):
    """TorchSpec's candidate set per row: the top K of the full-vocabulary logits (device top-k on each TP shard, merged
    on the host), with the label swapped in for the lowest candidate when it is missing (``cfg.selector_swap_label``;
    otherwise the candidates stay the top K).

    ``labels`` ``[N, rows]`` (all sequences, in "dp" order). Returns global ids ``[N, rows, K]``, the label's slot
    ``[N, rows]`` (0 where it is not a candidate) and whether it is a candidate ``[N, rows]`` (all True with the swap).
    """
    k, tp, dp = cfg.selector_top_k, _tp_size(), _dp_size()
    vals, idx = ttnn.topk(logits.get_value(), k, dim=-1)
    vals, idx = _host_shards(vals), _host_shards(idx).astype(np.int64)  # [dp*tp, n, 1, rows, k]
    local_vocab = cfg.vocab_size // tp
    n, rows = vals.shape[1], vals.shape[3]
    vals = vals.reshape(dp, tp, n, rows, k)
    gids = idx.reshape(dp, tp, n, rows, k) + (np.arange(tp) * local_vocab)[None, :, None, None, None]
    vals = vals.transpose(0, 2, 3, 1, 4).reshape(dp * n, rows, tp * k)
    gids = gids.transpose(0, 2, 3, 1, 4).reshape(dp * n, rows, tp * k)
    top = np.argsort(-vals, axis=-1, kind="stable")[..., :k]
    cand = np.take_along_axis(gids, top, -1)
    cval = np.take_along_axis(vals, top, -1)
    hit = cand == labels[..., None]
    missing = ~hit.any(-1)
    if cfg.selector_swap_label:
        lowest = cval.argmin(-1)
        nn_, rr = np.nonzero(missing)
        cand[nn_, rr, lowest[nn_, rr]] = labels[nn_, rr]
    hit = cand == labels[..., None]
    return cand, hit.argmax(-1), hit.any(-1)


def _exact_f32(a: np.ndarray, mapper=None) -> ttnn.Tensor:
    """Non-negative integers below 2^24 -> an exact FP32 TILE device tensor (uploaded as UINT32, typecast on device)."""
    t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.uint32), TILE, ttnn.DataType.UINT32, mapper)
    return ttnn.typecast(t.get_value(), ttnn.DataType.FLOAT32)


def select_candidates_device(cfg: DFlash2Config, logits, labels: ttnn.Tensor, consts: dict):
    """``select_candidates`` (without the label swap) on the device, with no host round trip: each TP device's top K
    of its vocabulary shard (the same ``ttnn.topk``), their global ids, both all-gathered over TP into ``tp * K``
    candidates per row in device order, then a stable top K of those, so equal logits keep the host merge's order
    (lowest device, then the shard's own top-k order). Ids are FP32 on the device, exact below 2^24.

    ``labels`` ``[B, 1, rows, 1]`` FP32 (``DFlash2Batch.labels``); ``consts`` holds ``offset`` (this device's first
    global vocabulary id, ``[1, 1, 1, 1]`` per device) and ``slots`` (``[1, 1, 1, K]`` 0..K-1). Returns global ids
    ``[B, 1, rows, K]`` FP32 (identical on every TP device), the label's slot ``[B, 1, rows, 1]`` FP32 (0 where it is
    not a candidate) and whether it is a candidate ``[B, 1, rows, 1]`` FP32 0/1."""
    k, tp = cfg.selector_top_k, _tp_size()
    f32 = ttnn.DataType.FLOAT32
    vals, idx = ttnn.topk(logits.get_value(), k, dim=-1)
    gids = ttnn.add(ttnn.typecast(idx, f32), consts["offset"])
    if tp > 1:
        axis = ttml.mesh().axis_index("tp")
        vals = ttml.core.distributed.all_gather(vals, 3, axis)
        gids = ttml.core.distributed.all_gather(gids, 3, axis)
    _, pos = ttnn.topk(vals, k, dim=-1, largest=True, sorted=True, stable=True)
    cand = ttnn.gather(gids, -1, pos)
    hit = ttnn.eq(cand, labels)
    slot = ttnn.sum(ttnn.multiply(hit, consts["slots"]), dim=-1, keepdim=True)
    return cand, slot, ttnn.max(hit, dim=-1, keepdim=True)


def _device_rows_to_host(t) -> np.ndarray:
    """A device tensor replicated over TP and sharded over DP on dim 0 -> host, replica-major along dim 0."""
    if ttml.maybe_mesh() is None:
        return ttnn.to_torch(t).numpy()
    devs = ttnn.get_device_tensors(t)
    return np.concatenate([ttnn.to_torch(devs[r * _tp_size()]).numpy() for r in range(_dp_size())])


class DFlash2Drafter(AbstractModuleBase):
    """The drafter plus the target's frozen embedding and LM head. ``trainable_parameters`` excludes the frozen ones."""

    FROZEN = ("lm_head",)

    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        if cfg.init_seed is not None:
            ttml.manual_seed(cfg.init_seed)
        if cfg.fp32_gradient_accumulation and cfg.fp32_master_weights:
            ttml.autograd.AutoContext.get_instance().set_fp32_gradient_accumulation(True)
        self.cfg = cfg
        h = cfg.hidden_size
        # Row-parallel: each device holds 1/tp of the taps' features (make_batch shards them), so the taps upload,
        # by far the largest per-step transfer, is not replicated over TP.
        self.fc = _linear(cfg.target_feature_size, h, "row", cfg.init_std)
        self.hidden_norm = _ones((1, 1, 1, h))
        self.layers = [DFlash2Layer(cfg) for _ in range(cfg.num_layers)]
        for i, layer in enumerate(self.layers):
            setattr(self, f"layer_{i}", layer)
        self.norm = _ones((1, 1, 1, h))
        # The target's embedding table: frozen, replicated and row-major, so a lookup reads only the block's rows.
        self.set_embedding(np.random.default_rng(0).standard_normal((cfg.vocab_size, h), dtype=np.float32) * 0.02)
        self.lm_head = _linear(h, cfg.vocab_size, "col")
        self.lm_head.weight.tensor.set_requires_grad(False)
        if cfg.use_selector:
            self.candidate_selector = CandidateSelector(cfg)
        self._last_candidates = None
        self._sel_consts = None
        self._lm_head_t = None
        self._apply_master_precision()

    def _apply_master_precision(self) -> None:
        """Store the trainable parameters in fp32 when ``fp32_master_weights`` (before the optimizer is built: its
        state takes each parameter's dtype)."""
        if not self.cfg.fp32_master_weights:
            return
        native = ttml.autograd.PreferredPrecision.NATIVE
        for p in self.trainable_parameters().values():
            value = p.get_value(native)
            if value.dtype != ttnn.DataType.FLOAT32:
                p.set_value(ttnn.typecast(value, ttnn.DataType.FLOAT32))

    def set_embedding(self, table: np.ndarray) -> None:
        """The target's ``[vocab, hidden]`` embedding table."""
        t = np.ascontiguousarray(table, dtype=np.float32).reshape(1, 1, *table.shape)
        self._embed = ttml.autograd.Tensor.from_numpy(t, ttnn.Layout.ROW_MAJOR, BF16).get_value()

    def embed(self, ids):
        """``ids`` ``[B, rows]`` uint32 -> ``[B, 1, rows, hidden]`` (no gradient)."""
        e = ttnn.embedding(ids.get_value(), self._embed, layout=TILE)
        batch, rows = e.shape[0], e.shape[-2]
        return ttml.autograd.create_tensor(ttnn.reshape(e, [batch, 1, rows, self.cfg.hidden_size]), False)

    def load_target(self, embed: np.ndarray, lm_head: np.ndarray) -> None:
        """The target's frozen ``embed`` and ``lm_head``, both ``[vocab, hidden]`` (``hidden`` must be this drafter's
        ``hidden_size``, since the drafter shares the target's embedding and LM head)."""
        want = (self.cfg.vocab_size, self.cfg.hidden_size)
        for name, w in (("embed", embed), ("lm_head", lm_head)):
            if tuple(w.shape) != want:
                raise ValueError(f"target {name} is {tuple(w.shape)}, the drafter needs {want}")
        self.set_embedding(embed)
        _assign_full(self.lm_head, lm_head)
        self._lm_head_t = None

    def _lm_head_transposed(self):
        """The frozen LM head shard transposed and zero-padded for ``_LMHead`` (``[1, 1, hidden, n_pad]``), built once
        per weight: n_pad is the shard's tiles rounded up to whole 4-tile subblocks per core column of the grid."""
        if self._lm_head_t is None:
            w = self.lm_head.weight.tensor.get_value()
            grid = w.device().compute_with_storage_grid_size()
            tiles = w.shape[-2] // 32
            per_core = -(-(-(-tiles // grid.x)) // 4) * 4
            pad = per_core * grid.x * 32 - w.shape[-2]
            w_t = ttnn.transpose(w, -2, -1)
            self._lm_head_t = ttnn.pad(w_t, [(0, 0), (0, 0), (0, 0), (0, pad)], 0.0) if pad else w_t
        return self._lm_head_t

    def logits(self, hidden):
        """This device's vocabulary-shard logits ``[B, 1, rows, vocab / tp]`` of final-normed rows (``_LMHead``)."""
        w = self.lm_head.weight.tensor.get_value()
        return _LMHead.apply(_replicate(hidden), w, self._lm_head_transposed(), w.shape[-2])

    def trainable_parameters(self):
        params = self.parameters()
        return {k: v for k, v in params.items() if not any(f in k for f in self.FROZEN)}

    def project_context(self, taps):
        """``taps``: ``[1, 1, C, num_taps * target_hidden]`` (no gradient) -> normed context ``[1, 1, C, hidden]``."""
        return ttml.ops.rmsnorm.rmsnorm(self.fc(taps), self.hidden_norm.tensor, self.cfg.rms_norm_eps)

    def hidden(self, batch: "DFlash2Batch"):
        """Final-normed block rows ``[B, 1, rows, hidden]`` (replicated over TP) for one micro-batch."""
        if batch.taps is not None:
            context = self.project_context(batch.taps)
        else:
            context = ttml.ops.rmsnorm.rmsnorm(batch.projected, self.hidden_norm.tensor, self.cfg.rms_norm_eps)
        if self.cfg.attention_mode != "mla":
            # One backward all-reduce for all layers' context keys and values. MLA's replicated kv_a_proj already
            # hands the context its full gradient (DFlash2MLAAttention).
            context = _replicate(context)
        x = self.embed(batch.block_ids)
        for layer in self.layers:
            ctx_kv = layer.self_attn.context_kv(context, batch.rope_context)
            x = layer(x, ctx_kv, batch.rope_rows, batch.mask, batch.groups, batch.kv_ranges)
        return ttml.ops.rmsnorm.rmsnorm(x, self.norm.tensor, self.cfg.rms_norm_eps)

    def forward(self, batch: "DFlash2Batch"):
        """Logits ``[1, 1, rows, vocab / tp]`` for one micro-batch."""
        return self.logits(self.hidden(batch))

    @property
    def last_candidates(self) -> np.ndarray:
        """The last ``selector_inputs`` call's candidates, ``[N, rows, K]`` int64 global ids (``[..., 0]`` the drafter's
        top-1); read from the device on first access."""
        if not isinstance(self._last_candidates, np.ndarray):
            ids, (n, rows, k) = self._last_candidates
            self._last_candidates = _device_rows_to_host(ids).astype(np.int64).reshape(n, rows, k)
        return self._last_candidates

    def _selector_consts(self) -> dict:
        """``select_candidates_device``'s per-run device constants, built once."""
        if self._sel_consts is None:
            tp, local_vocab = _tp_size(), self.cfg.vocab_size // _tp_size()
            offsets = (np.arange(tp) * local_vocab).reshape(1, 1, 1, tp)
            self._sel_consts = {
                "offset": _exact_f32(offsets, _taps_mapper(1)),  # device d of the TP axis: d * local_vocab
                "slots": _exact_f32(np.arange(self.cfg.selector_top_k).reshape(1, 1, 1, -1)),
            }
        return self._sel_consts

    def selector_inputs(self, batch: "DFlash2Batch", logits):
        """The selector's per-step device inputs: candidates from these logits, each one's local column and owner mask
        on every TP device, the candidates' global ids, the label slots, and (without the label swap) the per-row 0/1
        mask of rows whose label is a candidate, else None. Without the label swap they are computed on the device
        (``select_candidates_device``); with it, on the host (``select_candidates``)."""
        if not self.cfg.selector_swap_label:
            return self._selector_inputs_device(batch, logits)
        cfg, tp = self.cfg, _tp_size()
        cand, slot, covered = select_candidates(cfg, logits, batch.labels_host)
        self._last_candidates = cand
        n, rows, k = cand.shape
        local_vocab = cfg.vocab_size // tp
        owner = cand // local_vocab
        index = np.zeros((n, 1, rows, tp * k), dtype=np.uint32)
        mask = np.zeros((n, 1, rows, tp * k), dtype=np.float32)
        for d in range(tp):
            on = owner == d
            index[:, 0, :, d * k : (d + 1) * k] = np.where(on, cand - d * local_vocab, 0)
            mask[:, 0, :, d * k : (d + 1) * k] = on
        mapper = _taps_mapper(_dp_size())  # sequences over "dp", the per-device column blocks over "tp"
        index_t = ttml.autograd.Tensor.from_numpy(index, TILE, ttnn.DataType.UINT32, mapper).get_value()
        mask_t = ttml.autograd.Tensor.from_numpy(mask, TILE, BF16, mapper).get_value()
        rows_mapper = ttml.mesh().axis_mapper("dp", tdim=0) if _dp_size() > 1 else None

        def ids(a):
            t = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(a, dtype=np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, rows_mapper
            )
            t.set_requires_grad(False)
            return t

        return index_t, mask_t, ids(cand.reshape(n, rows * k)), ids(slot), None

    def _selector_inputs_device(self, batch: "DFlash2Batch", logits):
        """``selector_inputs`` without the label swap, from ``select_candidates_device``: the same tensors, built on the
        device (FP32 ids typecast to UINT32 exactly)."""
        cfg, u32 = self.cfg, ttnn.DataType.UINT32
        consts = self._selector_consts()
        cand, slot, covered = select_candidates_device(cfg, logits, batch.labels, consts)
        n, _, rows, k = cand.shape
        local = ttnn.subtract(cand, consts["offset"])  # this device's column, where it owns the candidate
        owned = ttnn.logical_and(ttnn.ge(local, 0.0), ttnn.lt(local, float(cfg.vocab_size // _tp_size())))
        index = ttnn.typecast(ttnn.multiply(local, owned), u32)
        mask = ttnn.typecast(owned, BF16)

        def ids(t, shape):
            return ttml.autograd.create_tensor(
                ttnn.reshape(ttnn.to_layout(ttnn.typecast(t, u32), ttnn.Layout.ROW_MAJOR), shape), False
            )

        cand_ids = ids(cand, [n, rows * k])
        self._last_candidates = (cand_ids.get_value(), (n * max(_dp_size(), 1), rows, k))
        covered_t = ttml.autograd.create_tensor(ttnn.typecast(covered, BF16), False)
        return index, mask, cand_ids, ids(slot, [n, rows]), covered_t

    def loss(self, batch: "DFlash2Batch", scale: float = 1.0, dpace_alpha: Optional[float] = None):
        """Weighted cross-entropy over the block rows (plus ``selector_loss_alpha`` times the selector's, with the same
        row weights), times ``scale`` (``1 / micro-batches`` when accumulating). With ``dpace_alpha``, row weights are
        computed from detached per-row token CE (TorchSpec ``loss_objective="dpace"``) and ``last_dpace_weight_sum``
        records the micro-batch's unnormalized weight sum for step-level token pooling."""
        hidden = self.hidden(batch)
        logits = self.logits(hidden)
        if _tp_size() == 1:
            per_row = ttml.ops.loss.cross_entropy_loss(logits, batch.targets, ttml.ops.ReduceType.NONE)
        else:
            per_row = ttml.ops.distributed.vocab_parallel_cross_entropy_loss(
                logits, batch.targets, cluster_axis=ttml.mesh().axis_index("tp"), reduce=ttml.ops.ReduceType.NONE
            )
        sel_inputs = self.selector_inputs(batch, logits) if self.cfg.use_selector else None
        if self.cfg.first_error_alpha and dpace_alpha is None:
            raise ValueError("first_error_alpha needs the D-PACE objective (dpace_alpha)")
        if dpace_alpha is not None:
            if batch.weights_host is None:
                raise ValueError("dpace_alpha requires host eligibility mask in batch.weights_host")
            from . import recipe as _recipe

            tp, dp = max(_tp_size(), 1), max(_dp_size(), 1)
            if ttml.maybe_mesh() is None:
                ce_host = ttnn.to_torch(per_row.get_value()).float().numpy()
            else:
                devs = ttnn.get_device_tensors(per_row.get_value())
                ce_host = np.stack([ttnn.to_torch(devs[r * tp]).float().numpy() for r in range(dp)])
            ce_host = ce_host.reshape(batch.weights_host.shape)
            w_np = _recipe.dpace_row_weights(ce_host, batch.weights_host, self.cfg.block_size, dpace_alpha).astype(
                np.float32
            )
            if self.cfg.first_error_alpha:
                if sel_inputs is None:
                    raise ValueError("first_error_alpha needs the selector's candidates (use_selector)")
                w_np = w_np + _recipe.first_error_weights(
                    self.last_candidates[..., 0],
                    batch.labels_host,
                    batch.weights_host,
                    self.cfg.block_size,
                    self.cfg.first_error_alpha,
                    batch.teacher_top1_host,
                ).astype(np.float32)
            self.last_dpace_weight_sum = float(w_np.sum())
            seqs, rows = w_np.shape
            mapper = ttml.mesh().axis_mapper("dp", tdim=0) if _dp_size() > 1 else None
            row_weights = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray((w_np * (seqs // dp)).reshape(seqs, 1, rows, 1), dtype=np.float32),
                TILE,
                BF16,
                mapper,
            )
            row_weights.set_requires_grad(False)
        else:
            row_weights = batch.weights
        if self.cfg.use_selector:
            index, mask, cand_ids, slots, covered = sel_inputs
            sel = self.candidate_selector.loss(hidden, logits, index, mask, cand_ids, batch.pred_ids, slots)
            if covered is not None:
                sel = ttml.ops.binary.mul(sel, covered)
            if self.cfg.selector_loss_alpha != 1.0:
                sel = ttml.ops.binary.mul(sel, self.cfg.selector_loss_alpha)
            per_row = ttml.ops.binary.add(per_row, sel)
        if self.cfg.distill_beta and batch.distill_w is not None:
            z = _VocabGather.apply(logits, batch.distill_index, batch.distill_mask)
            if _tp_size() > 1:
                z = ttml.ops.distributed.all_reduce(z, True, ttml.mesh().axis_index("tp"))
            kd = _WeightedRowSum.apply(z, batch.distill_w.get_value())
            per_row = ttml.ops.binary.add(per_row, ttml.ops.binary.mul(kd, self.cfg.distill_beta))
        weighted = ttml.ops.binary.mul(per_row, row_weights)
        loss = ttml.ops.unary.mean(weighted)
        return ttml.ops.binary.mul(loss, scale) if scale != 1.0 else loss

    # --- checkpoint loading -----------------------------------------------------------------------------------------

    def load_torch_state_dict(self, sd: dict, embed: np.ndarray, lm_head: np.ndarray) -> None:
        """Load an upstream DFlash 2 drafter (``layers.{i}.self_attn.q_proj.weight``, ...) plus the target's
        ``embed`` ``[vocab, hidden]`` and ``lm_head`` ``[vocab, hidden]``. Weights are re-created through their own
        mappers, so the layout (TP or not) follows this model."""
        cfg = self.cfg
        order = _halves_to_pairs(cfg.head_dim)

        def heads_permuted(w, n_heads):
            w = np.asarray(w, dtype=np.float32).reshape(n_heads, cfg.head_dim, -1)
            return w[:, order, :].reshape(n_heads * cfg.head_dim, -1)

        put = _assign_full
        g = lambda k: np.asarray(sd[k], dtype=np.float32)
        fc_w = g("fc.weight")
        if cfg.tap_major_features:
            fc_w = fc_w[:, tap_major_permutation(cfg.num_taps, cfg.target_hidden_size, _tp_size())]
        put(self.fc, fc_w)
        put(self.hidden_norm, g("hidden_norm.weight"))
        put(self.norm, g("norm.weight"))
        self.load_target(embed, lm_head)
        for i, layer in enumerate(self.layers):
            p = f"layers.{i}."
            a = layer.self_attn
            if cfg.attention_mode == "mla":
                for name in (
                    "q_a_proj",
                    "q_a_layernorm",
                    "q_b_proj",
                    "kv_a_proj_with_mqa",
                    "kv_a_layernorm",
                    "kv_b_proj",
                    "o_proj",
                ):
                    put(getattr(a, name), g(p + f"self_attn.{name}.weight"))
            else:
                put(a.q_proj, heads_permuted(g(p + "self_attn.q_proj.weight"), cfg.num_heads))
                put(a.k_proj, heads_permuted(g(p + "self_attn.k_proj.weight"), cfg.num_kv_heads))
                put(a.v_proj, g(p + "self_attn.v_proj.weight"))
                put(a.o_proj, g(p + "self_attn.o_proj.weight"))
                put(a.q_norm, g(p + "self_attn.q_norm.weight")[order])
                put(a.k_norm, g(p + "self_attn.k_norm.weight")[order])
            put(layer.input_layernorm, g(p + "input_layernorm.weight"))
            put(layer.post_attention_layernorm, g(p + "post_attention_layernorm.weight"))
            put(layer.gate_up_proj, pack_gate_up(g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")))
            put(layer.down_proj, g(p + "mlp.down_proj.weight"))
            for name, conv in (
                (("attention_conv", layer.attention_conv), ("mlp_conv", layer.mlp_conv)) if cfg.use_conv else ()
            ):
                conv.load(g(p + f"{name}.kernel_projection.weight"), g(p + f"{name}.base_kernel"))
        if cfg.use_selector:
            sel = self.candidate_selector
            put(sel.hidden_projection, g("candidate_selector.hidden_projection.weight"))
            for name in sel.CODEBOOKS:
                sel.load_codebook(name, g(f"candidate_selector.{name}"))
        self._apply_master_precision()

    def export_torch_state_dict(self, grad: bool = False) -> dict:
        """The drafter in the upstream checkpoint's keys and layout (the inverse of ``load_torch_state_dict``, without
        the target's embedding and LM head), fp32 numpy from replica 0. With ``grad``, the parameters' gradients in
        the same keys and layout."""
        cfg = self.cfg
        read = lambda m: _read_full(m, grad)
        sd = {
            "fc.weight": fc_weight_to_checkpoint(cfg, read(self.fc)),
            "hidden_norm.weight": read(self.hidden_norm),
            "norm.weight": read(self.norm),
        }
        order = _halves_to_pairs(cfg.head_dim)

        def heads_unpermuted(w, n_heads):  # inverse of load_torch_state_dict's heads_permuted
            w = np.asarray(w).reshape(n_heads, cfg.head_dim, -1)
            out = np.empty_like(w)
            out[:, order, :] = w
            return out.reshape(n_heads * cfg.head_dim, -1)

        for i, layer in enumerate(self.layers):
            p = f"layers.{i}."
            a = layer.self_attn
            if cfg.attention_mode == "mla":
                for name in (
                    "q_a_proj",
                    "q_a_layernorm",
                    "q_b_proj",
                    "kv_a_proj_with_mqa",
                    "kv_a_layernorm",
                    "kv_b_proj",
                    "o_proj",
                ):
                    sd[p + f"self_attn.{name}.weight"] = read(getattr(a, name))
            else:
                sd[p + "self_attn.q_proj.weight"] = heads_unpermuted(read(a.q_proj), cfg.num_heads)
                sd[p + "self_attn.k_proj.weight"] = heads_unpermuted(read(a.k_proj), cfg.num_kv_heads)
                sd[p + "self_attn.v_proj.weight"] = read(a.v_proj)
                sd[p + "self_attn.o_proj.weight"] = read(a.o_proj)
                for name in ("q_norm", "k_norm"):
                    g = np.empty(cfg.head_dim, dtype=np.float32)
                    g[order] = read(getattr(a, name))
                    sd[p + f"self_attn.{name}.weight"] = g
            sd[p + "input_layernorm.weight"] = read(layer.input_layernorm)
            sd[p + "post_attention_layernorm.weight"] = read(layer.post_attention_layernorm)
            gate, up = unpack_gate_up(read(layer.gate_up_proj))
            sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"] = gate, up
            sd[p + "mlp.down_proj.weight"] = read(layer.down_proj)
            if cfg.use_conv:
                for name, conv in (("attention_conv", layer.attention_conv), ("mlp_conv", layer.mlp_conv)):
                    sd[p + f"{name}.kernel_projection.weight"], sd[p + f"{name}.base_kernel"] = conv.export(grad)
        if cfg.use_selector:
            sel = self.candidate_selector
            sd["candidate_selector.hidden_projection.weight"] = read(sel.hidden_projection)
            for name in sel.CODEBOOKS:
                sd[f"candidate_selector.{name}"] = sel.codebook(name, grad)
        return sd

    def tp_sharded_names(self) -> set:
        """Names of the parameters held as TP shards: the weights of column- and row-parallel linears, every
        parameter of a sharded convolution and the selector's codebooks. Everything else is replicated over ``"tp"``."""
        if _tp_size() == 1:
            return set()
        pre = self.get_name()
        par = (ColumnParallelLinear, RowParallelLinear)
        out = set()
        if isinstance(self.fc, par):
            out.add(f"{pre}/fc/weight")
        for i, layer in enumerate(self.layers):
            lp = f"{pre}/layer_{i}"
            for name, m in vars(layer.self_attn).items():
                if isinstance(m, par):
                    out.add(f"{lp}/self_attn/{name}/weight")
            for name in ("gate_up_proj", "down_proj"):
                if isinstance(getattr(layer, name, None), par):
                    out.add(f"{lp}/{name}/weight")
            for name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, name, None)
                if conv is not None and conv.sharded:
                    out.update(
                        f"{lp}/{name}/{p}"
                        for p in ("prepare_projection", "finish_projection", "prepare_base", "finish_base")
                    )
        sel = getattr(self, "candidate_selector", None)
        if sel is not None:
            for name, m in vars(sel).items():
                if isinstance(m, par):
                    out.add(f"{pre}/candidate_selector/{name}/weight")
            out.update(f"{pre}/candidate_selector/{name}" for name in sel.CODEBOOKS)
        return out

    def device_shards(self, tensors: dict) -> dict:
        """``{name: ttml Tensor or ttnn tensor}`` -> ``{name + "/tp{d}": replica 0's TP device d local value}``, fp32: a
        layout-exact snapshot (parameters, optimizer moments) for resuming on the same mesh shape."""
        out = {}
        for k, t in tensors.items():
            v = t.get_value(ttml.autograd.PreferredPrecision.NATIVE) if hasattr(t, "get_value") else t
            for d, a in enumerate(_replica0_shards(v)):
                out[f"{k}/tp{d}"] = a
        return out

    @staticmethod
    def from_device_shards(shards: dict, name: str, dtype) -> ttnn.Tensor:
        """Inverse of ``device_shards`` for one tensor: TP device d gets shard d, every ``"dp"`` replica the same."""
        import torch

        tp = max(_tp_size(), 1)
        stack = np.stack([shards[f"{name}/tp{d}"] for d in range(tp)])  # [tp, *local]
        local = stack.shape[1:]
        device = ttml.autograd.AutoContext.get_instance().get_device()
        mesh = ttml.maybe_mesh()
        placements = [ttnn.PlacementReplicate() for _ in (mesh.shape if mesh is not None else ())]
        if mesh is not None and tp > 1:
            placements[mesh.axis_index("tp")] = ttnn.PlacementShard(0)
        mapper = ttnn.create_mesh_mapper(device, ttnn.MeshMapperConfig(placements)) if mesh is not None else None
        full = torch.from_numpy(np.ascontiguousarray(stack.reshape(tp * local[0], *local[1:]), dtype=np.float32))
        t = ttnn.from_torch(full, dtype=dtype, layout=TILE, device=device, mesh_mapper=mapper)  # exact: no bf16 detour
        if t.dtype != dtype:
            raise RuntimeError(f"{name}: restored as {t.dtype}, expected {dtype}")
        return t


def _replica0_shards(t) -> list:
    """Replica 0's TP devices' local values of a device tensor, as fp32 numpy arrays (device order along ``"tp"``)."""
    import torch

    devs = ttnn.get_device_tensors(t)[: max(_tp_size(), 1)]
    return [ttnn.to_torch(d).to(torch.float32).numpy() for d in devs]


def _param_value(p, grad: bool = False):
    """A Parameter's device value (native precision), or its gradient with ``grad``."""
    return p.tensor.get_grad() if grad else p.tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE)


def _read_full(param_or_linear, grad: bool = False) -> np.ndarray:
    """Inverse of ``_assign_full``: the full (unsharded) value of a parameter or a linear's weight, from replica 0 (its
    gradient with ``grad``)."""
    p = param_or_linear.weight if hasattr(param_or_linear, "weight") else param_or_linear
    shards = _replica0_shards(_param_value(p, grad))
    if isinstance(param_or_linear, ColumnParallelLinear):
        full = np.concatenate(shards, axis=2)
    elif isinstance(param_or_linear, RowParallelLinear):
        full = np.concatenate(shards, axis=3)
    else:
        full = shards[0]
    return full.reshape(full.shape[-2:]) if full.shape[-2] > 1 else full.reshape(-1)


def _assign_full(param_or_linear, value) -> None:
    """Assign the full (unsharded) ``value`` to a parameter or a linear's weight, through its own mapper and dtype."""
    p = param_or_linear.weight if hasattr(param_or_linear, "weight") else param_or_linear
    shape = tuple(p.tensor.shape())
    full = np.asarray(value, dtype=np.float32)
    p.tensor.assign(
        _init_from(full, _native_dtype(p))(
            _full_shape(param_or_linear, full, shape), mapper=_mapper_like(param_or_linear)
        )
    )


def _mapper_like(module_or_param):
    """The mapper a parameter was created with: TP shard for parallel linears, replicate otherwise."""
    mesh = ttml.maybe_mesh()
    if isinstance(module_or_param, ColumnParallelLinear):
        return mesh.axis_mapper(module_or_param.axis_name, tdim=2)
    if isinstance(module_or_param, RowParallelLinear):
        return mesh.axis_mapper(module_or_param.axis_name, tdim=3)
    return None


def _full_shape(module_or_param, full: np.ndarray, local_shape: Sequence[int]):
    if isinstance(module_or_param, (ColumnParallelLinear, RowParallelLinear, LinearLayer)):
        return (1, 1, *full.shape)
    return tuple(local_shape)


def data_parallel_size() -> int:
    """Replicas on the mesh axis ``"dp"`` (1 without one)."""
    return _dp_size()


def sum_data_parallel_gradients(params) -> None:
    """Sum each gradient over the ``"dp"`` replicas: one all-reduce per parameter and nothing else. Scale the loss by
    ``1 / (micro-batches * data_parallel_size())`` so the sum is the mean over every sequence of the step (rather than
    ``ttml.sync_gradients``, which averages with a multiply per parameter after its all-reduce)."""
    if _dp_size() == 1:
        return
    axis = ttml.mesh().axis_index("dp")
    device = ttml.autograd.AutoContext.get_instance().get_device()
    serialize = os.environ.get("DFLASH2_SERIAL_DP_ALLREDUCE", "0") == "1"
    for p in params.values():
        if p.is_grad_initialized():
            p.set_grad(ttml.core.distributed.all_reduce(p.get_grad(), cluster_axis=axis))
            if serialize:
                # Diagnostic only (DFLASH2_SERIAL_DP_ALLREDUCE=1): one dp collective in flight at a time. The dp hang
                # it was tried against came from tp and dp collectives sharing semaphores (fixed in CCLResources).
                ttnn.synchronize_device(device)


def tp_sharded_flags(params: dict, model=None) -> dict:
    """``{name: True}`` for TP-sharded parameters, False for TP-replicated ones. With ``model`` (a DFlash2Drafter) the
    split follows the module types (``DFlash2Drafter.tp_sharded_names``) and every replicated parameter is checked to
    hold bit-identical values on replica 0's TP devices; without it, by that value comparison alone (a sharded
    parameter whose shards happen to be equal, e.g. zero-initialized, then reads as replicated)."""
    if _tp_size() == 1:
        return {k: False for k in params}
    tp = _tp_size()
    names = model.tp_sharded_names() if model is not None else None
    if names is not None:
        unknown = names - set(model.parameters())
        if unknown:
            raise ValueError(f"tp_sharded_names lists parameters the model does not have: {sorted(unknown)[:5]}")
    out = {}
    for k, p in params.items():
        shards = ttnn.get_device_tensors(p.tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE))[:tp]
        first = ttnn.to_torch(shards[0])
        differ = any(
            tuple(s.shape) != tuple(shards[0].shape) or not torch_equal(ttnn.to_torch(s), first) for s in shards[1:]
        )
        if names is None:
            out[k] = differ
        else:
            out[k] = k in names
            if differ and not out[k]:
                raise ValueError(f"{k} is classed TP-replicated but its TP devices hold different values")
    return out


def torch_equal(a, b) -> bool:
    import torch

    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def clip_gradients(params: dict, sharded: dict, max_norm: float):
    """TorchSpec's ``clip_grad_norm_`` on the step's gradients (after the DP sum): the global L2 norm over every
    trainable parameter, TP shards' squares summed over ``"tp"`` and TP-replicated parameters counted once; every
    gradient scaled by ``min(1, max_norm / (norm + 1e-6))``. Returns ``(norm, finite)``; when the norm is not finite the
    gradients are left alone and the caller skips the optimizer update (TorchSpec's ``found_inf``)."""
    import torch

    keys = [k for k in params if params[k].is_grad_initialized()]
    sq = []
    for k in keys:
        g = ttnn.typecast(params[k].get_grad(), ttnn.DataType.FLOAT32)
        sq.append(ttnn.sum(ttnn.sum(ttnn.multiply(g, g), dim=-1, keepdim=True), dim=-2, keepdim=True))
    dev = ttnn.get_device_tensors(ttnn.concat(sq, dim=3))[: max(_tp_size(), 1)]  # replica 0's TP devices
    per = torch.stack([ttnn.to_torch(t).double().reshape(-1)[: len(keys)] for t in dev])  # [tp, params]
    total = sum(float(per[:, i].sum()) if sharded.get(k, False) else float(per[0, i]) for i, k in enumerate(keys))
    norm = total**0.5
    if not np.isfinite(norm):
        return norm, False
    coef = min(1.0, max_norm / (norm + 1e-6))
    if coef < 1.0:
        for k in keys:
            params[k].set_grad(ttnn.multiply(params[k].get_grad(), coef))
    return norm, True


def scale_gradients(params: dict, factor: float) -> None:
    """Multiply every initialized parameter gradient by ``factor`` (e.g. ``rows / total_dpace_weight``)."""
    if factor == 1.0:
        return
    f = float(factor)
    for p in params.values():
        if p.is_grad_initialized():
            p.set_grad(ttnn.multiply(p.get_grad(), f))


def adamw(
    params: dict,
    lr: float,
    weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    wd_2d_only: bool = False,
):
    """TorchSpec's optimizer (``BF16Optimizer``): ``torch.optim.AdamW`` defaults, betas ``(beta1, beta2)``, eps 1e-8.
    With ``wd_2d_only``, 1D norms, conv base kernels and sparse selector codebooks use ``weight_decay=0.0``."""
    cfg = ttml.optimizers.AdamWConfig.make(lr=lr, beta1=beta1, beta2=beta2, epsilon=1e-8, weight_decay=weight_decay)
    if not wd_2d_only or weight_decay == 0.0:
        return ttml.optimizers.AdamW(params, cfg)
    from . import recipe as _recipe

    skip = _recipe.no_weight_decay_names(params.keys())
    no_decay = sorted(k for k in params if k in skip)
    groups = [{"params": no_decay, "weight_decay": 0.0}] if no_decay else []
    return ttml.optimizers.AdamW(params, cfg, groups)


# --- batches ---------------------------------------------------------------------------------------------------------


@dataclass
class DFlash2Batch:
    """One training micro-batch on device.

    rows = num_blocks * block_size, in block-major order (block b's row t is the block's t-th token, at position
    ``anchors[b] + t``). ``mask[0, 0, r, j]`` is 1 where row r attends key j: context positions in
    ``(pos_r - sliding_window, anchor_b)`` and every row of its own block (with ``causal_block``, only those at or
    before row r).
    """

    taps: object  # [B, 1, C, num_taps * target_hidden] bf16, features sharded over TP; None when `projected` is given
    projected: object  # [1, 1, C, hidden] fc output (before hidden_norm), or None to project `taps`
    block_ids: object  # [1, rows] uint32 ids: each block's anchor token then mask tokens
    targets: object  # [1, rows] uint32 labels: token at pos_r (row 0 of a block carries weight 0)
    weights: object  # [1, 1, rows, 1] bf16 loss weights, normalized so their mean is 1
    mask: object  # [1, 1, rows, C + rows] bf16 0/1; None when attention runs in `groups`
    groups: object  # list of AttentionGroup, or None for one attention call per layer
    kv_ranges: object  # key-tile ranges per query tile for that call (kv_tile_ranges), or None for every key
    rope_context: object  # RotaryEmbeddingParams at positions 0..C-1
    rope_rows: object  # RotaryEmbeddingParams at each row's position
    labels_host: object = None  # [N, rows] int64 labels of all N sequences (the selector's candidate swap), or None
    labels: object = None  # [B, 1, rows, 1] FP32 labels (exact integers; the selector's label check), or None
    pred_ids: object = None  # [B, rows] uint32 each row's predecessor token (the selector), or None
    weights_host: object = None  # [N, rows] float32 host weights/eligibility mask when passed to make_batch
    distill_index: object = None  # [B, 1, rows, tp * 32] uint32 each teacher id's local column (as selector_inputs)
    distill_mask: object = None  # [B, 1, rows, tp * 32] bf16 1 where this TP device owns the teacher id
    distill_w: object = None  # [B, 1, rows, 32] bf16 e_r - p (r the hard label's column, p the renormalized teacher
    # probabilities), 0 on rows without a distillation term
    teacher_top1_host: object = None  # [N, rows] float32 the target's top-1 probability per row (0 where unlabeled)


@dataclass
class AttentionGroup:
    """Rows [row_start, row_end) attend context keys [ctx_start, ctx_end) and then their own rows, under ``mask``
    ``[1, 1, rows, (ctx_end - ctx_start) + rows]``. All bounds are multiples of 32."""

    row_start: int
    row_end: int
    ctx_start: int
    ctx_end: int
    mask: object


def kv_tile_ranges(cfg: DFlash2Config, anchors: np.ndarray, context_len: int) -> list:
    """Per query tile (32 rows), the key tiles its rows may see, as [start0, end0, start1, end1): the context tiles
    from the earliest window start to the latest anchor of the tile's blocks, then the tiles of those blocks' own rows
    (key rows ``context_len + row``). Flat list, 4 values per query tile.

    Per-replica ``anchors`` ``[R, num_blocks]``: the ranges are one list for every device, so each tile's context
    range is the union over replicas (the mask hides what a replica's rows may not see)."""
    bs = cfg.block_size
    anchors = np.asarray(anchors)
    per = anchors.reshape(-1, anchors.shape[-1])
    rows = per.shape[1] * bs
    if rows % 32 or context_len % 32:
        raise ValueError(f"{rows} rows and a context of {context_len} must be whole 32-row tiles")
    out = []
    for t in range(rows // 32):
        first, last = (32 * t) // bs, (32 * t + 31) // bs  # blocks with rows in this tile
        a = per[:, first : last + 1]
        lo = max(0, int(a.min()) + 1 - cfg.sliding_window)
        hi = int(a.max())  # context positions < anchor
        c0, c1 = (lo // 32, -(-hi // 32)) if hi > lo else (0, 0)
        k0 = (context_len + first * bs) // 32
        k1 = -(-(context_len + (last + 1) * bs) // 32)
        if c1 >= k0:  # touching: one range
            out += [c0, k1, k1, k1]
        else:
            out += [c0, c1, k0, k1] if c1 > c0 else [k0, k1, k1, k1]
    return out


def attention_groups(cfg: DFlash2Config, anchors: np.ndarray, context_len: int) -> list:
    """(row_start, row_end, ctx_start, ctx_end) of each group of ``attention_group_blocks`` consecutive blocks: the
    32-aligned context slice holding every key its rows may see."""
    gb, bs = cfg.attention_group_blocks, cfg.block_size
    if gb * bs % 32 or len(anchors) % gb:
        raise ValueError(f"{len(anchors)} blocks do not split into groups of {gb} whole 32-row tiles")
    out = []
    for i in range(0, len(anchors), gb):
        a = anchors[i : i + gb]
        lo = max(0, int(a.min()) + 1 - cfg.sliding_window)  # the smallest position any row of the group sees
        c0 = lo // 32 * 32
        c1 = min(context_len, -(-int(a.max()) // 32) * 32) if a.max() > 0 else 32
        out.append((i * bs, (i + gb) * bs, c0, max(c1, c0 + 32)))
    return out


def row_weights(cfg: DFlash2Config, num_blocks: int) -> np.ndarray:
    t = np.arange(cfg.block_size)
    w = np.where(t == 0, 0.0, np.exp(-(t - 1) / cfg.loss_decay))
    w = np.tile(w, num_blocks)
    return (w / w.mean()).astype(np.float32)


def attention_mask(cfg: DFlash2Config, anchors: np.ndarray, context_len: int, context_start: int = 0) -> np.ndarray:
    """Host reference of the mask ``build_mask`` makes on device: ``[rows, context_len + rows]`` of 0/1."""
    bs = cfg.block_size
    rows = len(anchors) * bs
    pos = (anchors[:, None] + np.arange(bs)[None, :]).reshape(-1)
    anchor = np.repeat(anchors, bs)
    j = np.arange(context_start, context_start + context_len)[None, :]
    ctx = (j < anchor[:, None]) & (j > pos[:, None] - cfg.sliding_window)
    blk = np.repeat(np.arange(len(anchors)), bs)
    own = blk[:, None] == blk[None, :]
    if cfg.causal_block:
        off = np.tile(np.arange(bs), len(anchors))
        own &= off[None, :] <= off[:, None]
    return np.concatenate([ctx, own], axis=1).astype(np.float32)


def _cached(cache: Optional[dict], key: tuple, build):
    """``build()``, memoized in the caller's ``cache`` (None: no caching). The caller owns the cache and drops it with
    the device; nothing is cached across devices."""
    if cache is None:
        return build()
    if key not in cache:
        cache[key] = build()
    return cache[key]


def build_mask(
    cfg: DFlash2Config, anchors: np.ndarray, context_len: int, context_start: int = 0, cache: Optional[dict] = None
):
    """The attention mask built on device from the anchors (rows x keys never cross the host), over context keys
    ``[context_start, context_start + context_len)`` and then the rows of these blocks.

    Positions and block indices are compared as two base-256 digits (``high * 256 + low``): the device compares at
    bf16 precision, where integers above 256 are not all representable (a position near 8192 rounds to a multiple of
    32, which hid the keys just before each anchor), while every digit is below 256 and exact. Positions must stay
    below 65536.

    Per-replica ``anchors`` ``[R, num_blocks]`` (R the ``"dp"`` size): replica r's mask is built from its own row
    anchors."""
    bs = cfg.block_size
    anchors = np.asarray(anchors)
    per_replica = anchors.ndim == 2
    nb = anchors.shape[-1]
    rows = nb * bs
    if context_start + context_len + bs > 65536 or nb > 65536:
        raise ValueError(
            f"build_mask compares two base-256 digits: positions up to {context_start + context_len} exceed 65535"
        )
    per = anchors.reshape(-1, nb)
    pos = (per[:, :, None] + np.arange(bs)[None, None, :]).reshape(-1, 1, rows, 1)
    anchor = np.repeat(per, bs, axis=1).reshape(-1, 1, rows, 1)
    blk = np.repeat(np.arange(nb), bs)
    if per_replica and per.shape[0] != _dp_size():
        raise ValueError(f"per-replica anchors for {per.shape[0]} replicas, the mesh has {_dp_size()}")
    row_mapper = ttml.mesh().axis_mapper("dp", tdim=0) if per_replica and _dp_size() > 1 else None

    def dev(a, mapper=None):
        return ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(a, dtype=np.float32), TILE, ttnn.DataType.FLOAT32, mapper
        ).get_value()

    def digits(a, mapper=None):
        a = np.asarray(a, dtype=np.int64)
        return dev(np.floor_divide(a, 256), mapper), dev(np.mod(a, 256), mapper)

    def less(x, y):  # x < y for digit pairs
        return ttnn.logical_or(ttnn.lt(x[0], y[0]), ttnn.logical_and(ttnn.eq(x[0], y[0]), ttnn.lt(x[1], y[1])))

    j_ctx = _cached(
        cache,
        ("mask_keys", context_start, context_len),
        lambda: digits(np.arange(context_start, context_start + context_len).reshape(1, 1, 1, context_len)),
    )
    # context keys j with pos - sliding_window < j < anchor
    ctx = ttnn.logical_and(
        less(digits(pos - cfg.sliding_window, row_mapper), j_ctx), less(j_ctx, digits(anchor, row_mapper))
    )
    kb, rb = digits(blk.reshape(1, 1, 1, rows)), digits(blk.reshape(1, 1, rows, 1))
    own = ttnn.logical_and(ttnn.eq(kb[0], rb[0]), ttnn.eq(kb[1], rb[1]))
    if cfg.causal_block:
        off = np.tile(np.arange(bs), nb)
        own = ttnn.logical_and(own, ttnn.le(dev(off.reshape(1, 1, 1, rows)), dev(off.reshape(1, 1, rows, 1))))
    mask = ttnn.concat([ctx, own], dim=3)
    return ttml.autograd.create_tensor(ttnn.typecast(mask, BF16), False)


def _taps_mapper(replicas: int):
    """Taps: sequences (dim 0) over ``"dp"`` and tap columns (dim 3) over ``"tp"``, for the row-parallel fc."""
    mesh = ttml.maybe_mesh()
    if mesh is None or (replicas == 1 and _tp_size() == 1):
        return None
    placements = [ttnn.PlacementReplicate() for _ in mesh.shape]
    if _tp_size() > 1:
        placements[mesh.axis_index("tp")] = ttnn.PlacementShard(3)
    if replicas > 1:
        placements[mesh.axis_index("dp")] = ttnn.PlacementShard(0)
    return ttnn.create_mesh_mapper(
        ttml.autograd.AutoContext.get_instance().get_device(), ttnn.MeshMapperConfig(placements)
    )


def fc_input_from_taps(cfg: "DFlash2Config", taps: ttnn.Tensor) -> ttnn.Tensor:
    """Each device's row-major taps -> fc's input ``[n, 1, C, features / tp]`` in tile layout. Tap-major taps
    ``[n, T, C, h]`` are concatenated over taps on device (in ``tap_major_permutation`` order); otherwise the taps are
    already ``[n, 1, C, features / tp]``."""
    if cfg.tap_major_features:
        n, t, c, h = tuple(taps.shape)
        if t != cfg.num_taps:
            raise ValueError(f"tap-major taps have {t} taps, the config {cfg.num_taps}")
        taps = ttnn.reshape(ttnn.permute(taps, (0, 2, 1, 3)), ttnn.Shape([n, 1, c, t * h]))
    return ttnn.to_layout(taps, ttnn.Layout.TILE)


def _rope_table(cfg: DFlash2Config, positions: list):
    inv_freq = cfg.rope_inv_freq()
    if inv_freq is None:
        return ttml.ops.rope.build_rope_params_at_positions(positions, cfg.rope_dim, cfg.rope_theta)
    return ttml.ops.rope.build_rope_params_at_positions(positions, cfg.rope_dim, cfg.rope_theta, inv_freq=inv_freq)


def _rope_rows_per_replica(cfg: DFlash2Config, positions: np.ndarray):
    """RoPE tables at each row's position, one table per ``"dp"`` replica: ``positions`` ``[R, rows]``. The same values
    ``build_rope_params_at_positions`` computes (fp32 frequencies, angles in double), sharded over ``"dp"``."""
    hd = cfg.rope_dim
    base = _rope_table(cfg, [int(p) for p in positions[0]])  # trans_mat, sizes; its tables are replaced below
    inv = cfg.rope_inv_freq()
    if inv is not None:
        inv_freq = np.repeat(np.asarray(inv, dtype=np.float32), 2)
    else:
        pair = (np.arange(hd) // 2).astype(np.float32) * np.float32(2.0 / hd)
        inv_freq = (np.float32(1.0) / np.power(np.float32(cfg.rope_theta), pair, dtype=np.float32)).astype(np.float32)
    angle = np.fmod(positions.astype(np.float64)[:, :, None] * inv_freq.astype(np.float64)[None, None, :], 2 * np.pi)
    mapper = ttml.mesh().axis_mapper("dp", tdim=0) if _dp_size() > 1 else None

    def up(a):
        return ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(a.astype(np.float32)[:, None]), TILE, BF16, mapper
        ).get_value()

    sin, cos = up(np.sin(angle)), up(np.cos(angle))
    base.cos_cache, base.sin_cache, base.neg_cos_cache, base.neg_sin_cache = cos, sin, cos, ttnn.neg(sin)
    return base


def make_batch(
    cfg: DFlash2Config,
    taps: Optional[np.ndarray],
    tokens: np.ndarray,
    anchors: np.ndarray,
    projected: Optional[np.ndarray] = None,
    taps_device: Optional[ttnn.Tensor] = None,
    cache: Optional[dict] = None,
    weights: Optional[np.ndarray] = None,
    teacher_ids: Optional[np.ndarray] = None,
    teacher_p: Optional[np.ndarray] = None,
    distill: bool = False,
    teacher_targets: bool = True,
) -> DFlash2Batch:
    """A micro-batch from one sequence: ``taps`` ``[C, num_taps * target_hidden]`` (or ``projected``, the context
    already through ``fc``: ``[C, hidden]``), ``tokens`` ``[>= C]`` ids, and sorted ``anchors`` whose blocks end inside
    ``tokens``. C must be a multiple of 32.

    Several sequences: ``taps``/``projected`` ``[N, C, ...]`` and ``tokens`` ``[N, L]``. Each device's micro-batch is
    ``N / R`` of them as its batch dimension (R the size of a ``"dp"`` mesh axis, else 1); replica r trains on
    sequences ``[r N/R, (r+1) N/R)``. The anchors are shared by all N sequences, so masks, key ranges, groups and RoPE
    tables are the same on every device and for every batch entry; only the taps, block ids and targets differ (and
    are sharded over ``"dp"``).

    With ``cfg.tap_major_features``, host ``taps`` are ``[N, num_taps, C, target_hidden]``. ``taps_device`` instead
    takes taps already on device, row-major, each device's share as the mapper would place it (``[N / R, num_taps, C,
    target_hidden / tp]`` tap-major, else ``[N / R, 1, C, features / tp]``), and skips the upload. Host taps upload
    row-major (bf16 ``ml_dtypes.bfloat16`` arrays as they are) and are tilized on device.

    Per-sequence anchors: ``anchors`` ``[N, num_blocks]`` with one sequence per ``"dp"`` replica (N = R), each
    sequence's blocks at its own anchors (TorchSpec samples anchors per sequence). The mask, row RoPE tables and loss
    weights are then built per replica; key-tile ranges are the union over replicas.

    ``weights`` ``[N, rows]``: each sequence's row loss weights (``recipe.device_row_weights``: TorchSpec's weights,
    scaled so that summing every sequence's ``DFlash2Drafter.loss`` over the step is the token-pooled mean). Default:
    the decay weights of ``row_weights``, the same for every sequence.

    ``teacher_ids``/``teacher_p`` ``[N, L, 32]``: the target's top-32 after each position. With ``teacher_targets``
    the rows train on the target's argmax; without, they keep the data tokens, and ``distill`` adds the soft term
    against the top-32 around the data token (rows whose data token is not in the top-32 get none).

    ``cache``: a dict the caller keeps for the run (one per device). The parts that do not change between micro-batches
    of the same shape (the context RoPE table, the loss row weights, the mask's key positions) are built once into it.
    """
    if sum(x is not None for x in (taps, projected, taps_device)) != 1:
        raise ValueError("make_batch takes exactly one of taps, projected and taps_device")
    bs = cfg.block_size
    anchors = np.asarray(anchors)
    per_seq = anchors.ndim == 2
    nb = anchors.shape[-1]
    rows = nb * bs
    replicas = _dp_size()
    tokens = np.asarray(tokens)
    if taps_device is not None:
        tokens = tokens[None] if tokens.ndim == 1 else tokens
        sequences = tokens.shape[0]
        context_len = int(taps_device.shape[2])
    else:
        source = np.asarray(taps if taps is not None else projected)
        tap_major = taps is not None and cfg.tap_major_features
        if source.ndim == (3 if tap_major else 2):
            source, tokens = source[None], tokens[None]
        if tap_major and (source.ndim != 4 or source.shape[1] != cfg.num_taps):
            raise ValueError(
                f"tap-major taps must be [N, {cfg.num_taps}, C, {cfg.target_hidden_size}], got {source.shape}"
            )
        sequences = source.shape[0]
        context_len = source.shape[2] if tap_major else source.shape[1]
        if taps is not None and (source.shape[-1] % _tp_size() or (source.shape[-1] // _tp_size()) % 32):
            raise ValueError(f"tap columns {source.shape[-1]} do not split into 32-wide tiles over TP {_tp_size()}")
    if sequences % replicas or tokens.shape[0] != sequences:
        raise ValueError(
            f"{sequences} sequences and {tokens.shape[0]} token rows do not split over {replicas} replicas"
        )
    seq_anchors = anchors if per_seq else np.broadcast_to(anchors, (sequences, nb))
    if per_seq and anchors.shape[0] != sequences:
        raise ValueError(f"anchors for {anchors.shape[0]} sequences, the batch has {sequences}")
    if per_seq and sequences != replicas:
        raise ValueError(
            f"per-sequence anchors need one sequence per replica: {sequences} sequences, {replicas} replicas"
        )
    seq_pos = seq_anchors[:, :, None] + np.arange(bs)[None, None, :]  # [N, nb, bs]
    pos = seq_pos.reshape(sequences, rows)[0]
    rix = np.arange(sequences)[:, None]
    ids = np.full((sequences, nb, bs), cfg.mask_token_id, dtype=np.uint32)
    ids[:, :, 0] = tokens[rix, seq_anchors]
    flat_pos = seq_pos.reshape(sequences, rows)
    targets = tokens[rix, np.minimum(flat_pos, tokens.shape[1] - 1)].astype(np.uint32)
    # Rows past the sequence end carry weight 0 (recipe.loss_weights); clamp their positions like targets.
    pred_pos = np.minimum(np.maximum(flat_pos - 1, np.repeat(seq_anchors, bs, axis=1)), tokens.shape[1] - 1)
    pred_tok = tokens[rix, pred_pos]
    t_ids = t_p = None
    if teacher_ids is not None:
        # Argmax labels: teacher_ids [N, L, 32] at position i rank the target's next tokens after i, so row position
        # p's label is teacher_ids[p - 1, 0]. Rows past the labelled positions keep the data token (weight 0 there).
        teacher_ids = np.asarray(teacher_ids)
        if teacher_ids.shape[0] != sequences:
            raise ValueError(f"teacher_ids for {teacher_ids.shape[0]} sequences, the batch has {sequences}")
        src = flat_pos - 1
        have = (src >= 0) & (src < teacher_ids.shape[1])
        src_c = np.clip(src, 0, teacher_ids.shape[1] - 1)
        t_ids = teacher_ids[rix, src_c]  # [N, rows, 32]; -1 pads positions without a label
        have &= t_ids[..., 0] >= 0
        real = t_ids >= 0
        t_ids = np.where(real, t_ids, 0)
        distill_rows = have
        if teacher_targets:
            targets = np.where(have, t_ids[..., 0], targets).astype(np.uint32)
            # The selector's predecessor of row k >= 2 is the previous row's label; row 1's is the anchor token.
            k_in_block = np.tile(np.arange(bs), nb)[None, :]
            prev = np.concatenate([targets[:, :1], targets[:, :-1]], axis=1)
            pred_tok = np.where(k_in_block >= 2, prev, pred_tok)
            hard_rank = np.zeros(have.shape, np.int64)
        else:
            # The data token's rank in the top-32: the hard CE's label column in the distillation weights.
            # Rows whose data token is not among it get no distillation term (have still sets the top-1 confidence).
            match = (t_ids == targets[..., None].astype(t_ids.dtype)) & real
            distill_rows = have & match.any(-1)
            hard_rank = match.argmax(-1)
        if teacher_p is not None:
            t_p = np.asarray(teacher_p, dtype=np.float32)[rix, src_c]
            t_p = t_p / np.maximum(t_p.sum(-1, keepdims=True), 1e-6)
            t_p = np.where(have[..., None], t_p, 0.0)
        elif distill:
            raise ValueError("distill needs teacher_p")
    elif distill:
        raise ValueError("distill needs teacher_ids")
    mapper = ttml.mesh().axis_mapper("dp", tdim=0) if replicas > 1 else None
    # One call per layer under the dense mask (with or without key ranges), or per-group calls.
    dense = (cfg.kv_tile_ranges and not cfg.composite_sdpa) or not cfg.attention_group_blocks
    if per_seq and not dense:
        raise ValueError("per-sequence anchors need one attention call per layer (kv_tile_ranges or no groups)")
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float32)
        if weights.shape != (sequences, rows):
            raise ValueError(f"weights {weights.shape}, expected {(sequences, rows)}")

    def constant(t):
        t.set_requires_grad(False)
        return t

    if weights is not None:  # loss() averages each device's (sequences / replicas) * rows weighted rows
        weights_t = constant(
            ttml.autograd.Tensor.from_numpy(
                (weights * (sequences // replicas)).reshape(sequences, 1, rows, 1), TILE, BF16, mapper
            )
        )
    else:
        weights_t = _cached(
            cache,
            ("row_weights", nb),
            lambda: constant(ttml.autograd.Tensor.from_numpy(row_weights(cfg, nb).reshape(1, 1, rows, 1), TILE, BF16)),
        )

    def ids_tensor(a):
        return constant(
            ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(a.reshape(sequences, rows), dtype=np.uint32),
                ttnn.Layout.ROW_MAJOR,
                ttnn.DataType.UINT32,
                mapper,
            )
        )

    def host_rows(a):
        # bf16 host arrays (ml_dtypes.bfloat16, as taps arrive from the target) upload as they are, without an
        # fp32 copy; the device tilizes.
        dtype = a.dtype if a.dtype.name == "bfloat16" else np.float32
        return np.ascontiguousarray(a, dtype=dtype)

    if taps_device is not None:
        taps_t = constant(ttml.autograd.Tensor(fc_input_from_taps(cfg, taps_device), False))
    elif taps is not None:
        a = host_rows(source)
        if not cfg.tap_major_features:
            a = a.reshape(sequences, 1, context_len, -1)
        up = ttml.autograd.Tensor.from_numpy(a, ttnn.Layout.ROW_MAJOR, BF16, _taps_mapper(replicas))
        taps_t = constant(ttml.autograd.Tensor(fc_input_from_taps(cfg, up.get_value()), False))
    else:
        taps_t = None
    projected_t = (
        None
        if projected is None
        else constant(
            ttml.autograd.Tensor.from_numpy(
                host_rows(source).reshape(sequences, 1, context_len, -1), TILE, BF16, mapper
            )
        )
    )

    return DFlash2Batch(
        taps=taps_t,
        projected=projected_t,
        block_ids=ids_tensor(ids),
        targets=ids_tensor(targets),
        weights=weights_t,
        mask=build_mask(cfg, anchors, context_len, cache=cache) if dense else None,
        groups=(
            None
            if dense
            else [
                AttentionGroup(r0, r1, c0, c1, build_mask(cfg, anchors[r0 // bs : r1 // bs], c1 - c0, c0))
                for r0, r1, c0, c1 in attention_groups(cfg, anchors, context_len)
            ]
        ),
        kv_ranges=kv_tile_ranges(cfg, anchors, context_len) if cfg.kv_tile_ranges and not cfg.composite_sdpa else None,
        rope_context=_cached(
            cache,
            ("rope_context", context_len),
            lambda: _rope_table(cfg, list(range(context_len))),
        ),
        rope_rows=(
            _rope_rows_per_replica(cfg, seq_pos.reshape(sequences, rows))
            if per_seq
            else _rope_table(cfg, [int(p) for p in pos])
        ),
        labels_host=targets.astype(np.int64) if cfg.use_selector else None,
        labels=_exact_f32(targets.reshape(sequences, 1, rows, 1), mapper) if cfg.use_selector else None,
        pred_ids=ids_tensor(pred_tok) if cfg.use_selector else None,
        weights_host=weights,
        teacher_top1_host=None if t_p is None else t_p[..., 0].copy(),
        **(
            _distill_inputs(cfg, t_ids, np.where(distill_rows[..., None], t_p, 0.0), hard_rank, mapper)
            if distill
            else {}
        ),
    )


def _distill_inputs(cfg: DFlash2Config, t_ids: np.ndarray, t_p: np.ndarray, hard_rank: np.ndarray, rows_mapper) -> dict:
    """Device inputs of the distillation term for teacher ids/probabilities ``[N, rows, 32]``: each id's local column
    and owner mask on every TP device (``_VocabGather``), and the weights ``e_r - p``, r the hard label's column
    ``hard_rank`` ``[N, rows]``."""
    tp = max(_tp_size(), 1)
    n, rows, k = t_ids.shape
    local_vocab = cfg.vocab_size // tp
    owner = t_ids // local_vocab
    index = np.zeros((n, 1, rows, tp * k), dtype=np.uint32)
    mask = np.zeros((n, 1, rows, tp * k), dtype=np.float32)
    for d in range(tp):
        on = owner == d
        index[:, 0, :, d * k : (d + 1) * k] = np.where(on, t_ids - d * local_vocab, 0)
        mask[:, 0, :, d * k : (d + 1) * k] = on
    w = -t_p
    np.put_along_axis(w, hard_rank[..., None], np.take_along_axis(w, hard_rank[..., None], -1) + 1.0, -1)
    w = np.where(t_p.sum(-1, keepdims=True) > 0, w, 0.0)
    mapper = _taps_mapper(_dp_size()) if ttml.maybe_mesh() is not None else None
    w_t = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(w.reshape(n, 1, rows, k), dtype=np.float32), TILE, BF16, rows_mapper
    )
    w_t.set_requires_grad(False)
    return dict(
        distill_index=ttml.autograd.Tensor.from_numpy(index, TILE, ttnn.DataType.UINT32, mapper).get_value(),
        distill_mask=ttml.autograd.Tensor.from_numpy(mask, TILE, BF16, mapper).get_value(),
        distill_w=w_t,
    )
