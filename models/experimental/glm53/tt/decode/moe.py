# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 MoE on a pipeline stage, and its decode step.

The router runs replicated (fp32 logits, sigmoid; the correction bias picks the top 8 but not their weights, which are
the unbiased scores normalized and scaled x2.5). Every routed expert is sliced over the stage's chips (chip ``c`` holds
columns ``c I / tp ..`` of each expert's intermediate), so a decode step computes only the token's 8 experts on every
chip; the shared expert is tensor parallel, and routed + shared partial sums leave through one all-reduce.

This class owns the weights, including the ``fused_experts`` layout (:class:`FusedExperts`) the decode op and the
prefill op both read; :class:`~models.experimental.glm53.tt.prefill.moe.GLM53PrefillMoE` adds the multi-token path on the
same weights, so one object serves a layer's prefill and its decode.
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.experimental.glm53.tt.common import (
    DRAM,
    TILE,
    TPContext,
    WeightLoader,
    decode_mm,
    decode_mm_ds,
    dram_sharded_weight,
    pad_rows32,
)
from models.experimental.glm53.tt.decode.mlp import GLM53MLP

PADDED_EXPERTS = 320  # router width rounded to a tile multiple for top-k (>= 256 GLM-5.3, 288 Flash)


# Routed experts through DeepSeek V4's fused ops: ``fused_experts`` (decode) on a per-expert DRAM ND-sharded copy of
# the weights (~1 GB per MoE layer per chip, built at load). Prefill runs on the same copy
# (``fused_experts_prefill``) and the [1, E, ...] one the prefill sparse matmuls read is freed, unless
# GLM_PP_FUSED_KEEP_SPARSE=1 keeps it (tests comparing the two; a 6-MoE-layer stage cannot hold both on 12 GB).
# On by default; GLM_PP_FUSED_EXPERTS=0 falls back to prefill's sparse-matmul path and leaves no decode step.
FUSED_EXPERTS = os.environ.get("GLM_PP_FUSED_EXPERTS", "1") not in ("0", "", "false")
FUSED_KEEP_SPARSE = os.environ.get("GLM_PP_FUSED_KEEP_SPARSE", "0") not in ("0", "", "false")
# GLM_FE_FROM_CACHE=1 (default): FusedExperts loads per-expert fused-layout cache files straight into DRAM
# (FusedExperts.from_cache; tools/fill_expert_cache.py fills them), never building the expert-sliced [1, E, ...] copy
# (~1.4 GB per chip at TP4 on top of the layer during its build). 0: the device relayout from that copy.
FUSED_FROM_CACHE = (
    FUSED_EXPERTS and not FUSED_KEEP_SPARSE and os.environ.get("GLM_FE_FROM_CACHE", "1") not in ("0", "", "false")
)
if FUSED_EXPERTS:
    # bf4 weights: LoFi matches HiFi4 here (same PCC) and is ~20 us / layer faster on the op's matmul_tiles path
    os.environ.setdefault("TT_FUSED_EXPERTS_FIDELITY", "lofi")
# GLM_FE_RM_INPUT=1: the decode row reaches fused_experts ROW_MAJOR (1 x 32 tiles, custom_mm on Wormhole too); 0: a
# TILE row (32-row tiles, matmul_tiles).
FUSED_RM_INPUT = os.environ.get("GLM_FE_RM_INPUT", "1") not in ("0", "", "false")
FUSED_RANK_ON_DEVICE = os.environ.get("GLM_PP_FUSED_RANK", "op") == "op"  # else: ids from ttnn.topk (fp32)
FUSED_K_SHARDS = 6  # gate/up K pieces per column shard (see FusedExperts): 8 x 6 = 48 shards an expert at TP8, 4 a bank
FUSED_EXPERT_CHUNK = 32  # experts per gate/up interleave pass at build time (bounds the transient copy)
# GLM_FUSED_SHARED=1: the shared expert inside fused_experts (Wormhole's serial path runs it as one more expert at
# weight 1), from a bfloat4_b copy in the routed experts' layout: ~45-49 us per MoE layer faster, but bf4 storage of
# the shared expert drops the MoE output to PCC ~0.992 vs the bf8 one (test_decoder_layer's MoE bound fails), so the
# default keeps it a separate bf8 TP MLP added after the op.
FUSED_SHARED = os.environ.get("GLM_FUSED_SHARED", "0") not in ("0", "", "false")
# GLM_MOE_SINGLE_OP=1: the whole decode MoE in one fused_experts op (DeepSeek V4.1's layout): the router (sigmoid
# scores, the correction bias), the top-k and its weights, the routed experts and the shared expert (as one more
# expert at weight 1), from the ROW_MAJOR normed row to the ROW_MAJOR partial row. The all-reduce stays outside.
MOE_SINGLE_OP = os.environ.get("GLM_MOE_SINGLE_OP", "1") not in ("0", "", "false")


def _nd_dram(rows: int, cols: int, shard_width: int, banks: int) -> ttnn.MemoryConfig:
    """DRAM ND-sharded ``[rows, shard_width]`` shards dealt round robin over ``banks`` (the ``fused_experts`` layout:
    shard ``p`` is the weight slice of the op's core ``p``)."""
    assert cols % shard_width == 0
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    return ttnn.MemoryConfig(
        ttnn.BufferType.DRAM,
        ttnn.NdShardSpec(
            shard_shape=[rows, shard_width],
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )


def _fused_expert_layout(gate_up: ttnn.Tensor, down: ttnn.Tensor, s: int, D: int, gu_nd, dn_nd):
    """One expert's [D, 2 s] ([gate | up]) and [s, D] weights in fused_experts' layout: gate and up interleaved one
    32-column tile at a time, then ND-sharded (``gu_nd`` / ``dn_nd``)."""
    cols = []
    for t in range(s // TILE):
        for base in (0, s):
            cols.append(ttnn.slice(gate_up, (0, base + t * TILE), (D, base + (t + 1) * TILE)))
    il = ttnn.concat(cols, dim=1)
    for c in cols:
        ttnn.deallocate(c)
    gu = ttnn.to_memory_config(il, gu_nd)
    ttnn.deallocate(il)
    return gu, ttnn.to_memory_config(down, dn_nd)


class FusedExperts:
    """This chip's slice of every routed expert in the layout of ``ttnn.experimental.deepseek.moe.fused_experts``
    (the DeepSeek V4 decode op: on-device top-k + normalize, gate/up, clamped SwiGLU, down and the weighted sum in one
    op). Per expert: gate/up ``[D, 2 s]`` with gate and up interleaved one 32-column tile at a time, DRAM ND-sharded
    ``[D, 64]`` (one ``[gate_t | up_t]`` pair per shard), and down ``[s, D]`` ND-sharded ``[s, 64]``. Built on the
    device from the expert-sliced ``[1, E, D, 2 s]`` / ``[1, E, s, D]`` weights (bf4 tiles are moved, never requantized).
    """

    @staticmethod
    def _layout(ctx: TPContext, s: int, D: int):
        try:
            banks = ctx.device.dram_grid_size().x
        except Exception:
            banks = 12
        # each [gate_t | up_t] column cut into K-row pieces (read back to back by the same core): with only s / 32
        # column shards an expert would otherwise sit on that many DRAM banks
        k_shards = int(os.environ.get("GLM_FE_KSHARDS", FUSED_K_SHARDS))
        gu_nd = _nd_dram(D // k_shards, 2 * s, 2 * TILE, banks)
        dn_nd = _nd_dram(s, D, 2 * TILE, banks)
        return s, D, gu_nd, dn_nd

    @classmethod
    def from_cache(cls, ctx: TPContext, load: WeightLoader, experts, E: int, s: int, D: int) -> "FusedExperts":
        """The same per-expert weights, read from per-expert cache files straight into their ND-sharded DRAM layout
        (``tt/fused_expert_cache.py``; ``tools/fill_expert_cache.py`` writes them for every layer in parallel). A
        missing file is made here from the checkpoint (``experts()``: gate_up ``[E, D, 2 I]``, down ``[E, I, D]``) on
        the host. No expert-sliced ``[1, E, ...]`` copy is ever on the device, so building a layer needs no room beyond
        its own experts."""
        from models.experimental.glm53.tt import fused_expert_cache as fec

        self = cls.__new__(cls)
        self._nd = cls._layout(ctx, s, D)
        _, _, gu_nd, dn_nd = self._nd
        self.shared_gate_up = self.shared_down = None
        tp, mesh_shape = ctx.tp, tuple(ctx.device.shape)
        paths = [fec.fe_paths(load.cache_dir, load.prefix, e, tp) for e in range(E)]
        missing = [e for e, p in enumerate(paths) if p is None or not all(os.path.isfile(f) for f in p)]
        made = {}
        if missing:
            ex = experts()
            I = ex["down"].shape[1]
            for e in missing:
                gu_t = ex["gate_up"][e]
                gu = fec.host_mesh_tensor(fec.gate_up_shards(gu_t[:, :I], gu_t[:, I:], tp), mesh_shape)
                dn = fec.host_mesh_tensor(fec.down_shards(ex["down"][e], tp), mesh_shape)
                if paths[e] is None:
                    made[e] = (gu, dn)
                else:
                    fec.dump_atomic(gu, paths[e][0])
                    fec.dump_atomic(dn, paths[e][1])
        self.gate_up, self.down = [], []
        for e in range(E):
            gu, dn = made.pop(e) if e in made else (ttnn.load_tensor(paths[e][0]), ttnn.load_tensor(paths[e][1]))
            self.gate_up.append(gu.to(ctx.device, gu_nd))
            self.down.append(dn.to(ctx.device, dn_nd))
        return self

    def __init__(self, ctx: TPContext, gate_up: ttnn.Tensor, down: ttnn.Tensor, E: int, s: int, D: int):
        self._nd = self._layout(ctx, s, D)
        _, _, gu_nd, dn_nd = self._nd
        self.shared_gate_up = self.shared_down = None
        tiles = s // TILE
        self.gate_up, self.down = [], []
        for e0 in range(0, E, FUSED_EXPERT_CHUNK):
            e1 = min(E, e0 + FUSED_EXPERT_CHUNK)
            cols = []
            for t in range(tiles):
                for base in (0, s):  # gate tile t, then up tile t
                    c0 = base + t * TILE
                    cols.append(ttnn.slice(gate_up, (0, e0, 0, c0), (1, e1, D, c0 + TILE)))
            il = ttnn.concat(cols, dim=3)  # [1, n, D, 2 s] interleaved
            for c in cols:
                ttnn.deallocate(c)
            for e in range(e0, e1):
                g = ttnn.reshape(ttnn.slice(il, (0, e - e0, 0, 0), (1, e - e0 + 1, D, 2 * s)), (D, 2 * s))
                self.gate_up.append(ttnn.to_memory_config(g, gu_nd))
                ttnn.deallocate(g)
                d = ttnn.reshape(ttnn.slice(down, (0, e, 0, 0), (1, e + 1, s, D)), (s, D))
                self.down.append(ttnn.to_memory_config(d, dn_nd))
                ttnn.deallocate(d)
            ttnn.deallocate(il)

    def add_shared(self, gate_up: ttnn.Tensor, down: ttnn.Tensor) -> None:
        """The shared expert's per-chip slice ([D, 2 s] [gate | up], [s, D], bfloat4_b like the routed experts) in the
        routed layout, for fused_experts' shared_* arguments."""
        s, D, gu_nd, dn_nd = self._nd
        g = ttnn.reshape(gate_up, (D, 2 * s))
        d = ttnn.reshape(down, (s, D))
        self.shared_gate_up, self.shared_down = _fused_expert_layout(g, d, s, D, gu_nd, dn_nd)


def _relayout_experts(ctx: TPContext, ep: ttnn.Tensor, pieces) -> ttnn.Tensor:
    """Expert-parallel -> expert-sliced, on the device: ``ep`` [1, E / tp, A, B] holds whole experts per chip;
    ``pieces(q)`` cuts this chip's experts down to chip ``q``'s slice. Each slice is gathered over the row (bf4 tiles
    move unchanged, so the values are exact) and chip ``q`` keeps its own -> [1, E, a, b] per chip, host-staged.
    The gather runs along the stage's TP axis (a 1 x tp row or a tp x 1 column)."""
    shards = []
    for q in range(ctx.tp):
        piece = pieces(ep, q)
        g = ttnn.all_gather(piece, dim=1, cluster_axis=ctx.axis, topology=ttnn.Topology.Linear)
        ttnn.deallocate(piece)
        shards.append(ttnn.from_device(ttnn.get_device_tensors(g)[q]))
        ttnn.deallocate(g)
    return ttnn.from_host_shards(shards, ttnn.MeshShape(*tuple(ctx.device.shape)))  # the stage's row or column


class GLM53MoE:
    """MoE with every routed expert sliced over the stage's chips; ``decode_forward`` is one decode step (the fused
    ``fused_experts`` op) and ``decode_verify`` a speculative verify step of n tokens."""

    mlp_class = GLM53MLP  # the shared expert; the prefill subclass swaps in the prefill MLP

    def __init__(self, ctx: TPContext, cfg, src, load: WeightLoader):
        self.ctx = ctx
        tp = ctx.tp
        self.E = cfg.n_routed_experts
        assert self.E % tp == 0
        self.E_local = self.E  # every expert, sliced
        self.top_k = cfg.num_experts_per_tok
        self.scaling = cfg.routed_scaling_factor
        self.inter_full = cfg.moe_intermediate_size
        assert self.inter_full % (tp * TILE) == 0
        self.inter = self.inter_full // tp  # this chip's slice of each expert's intermediate
        self.hidden = cfg.hidden_size
        self.limit = cfg.swiglu_limit
        pad = PADDED_EXPERTS - self.E

        def router_w():
            w = src["mlp.gate.weight"].t()
            return torch.cat([w, torch.zeros(w.shape[0], pad, dtype=w.dtype)], 1)

        def router_b():
            b = src["mlp.gate.e_score_correction_bias"].float()
            return torch.cat([b, torch.full((pad,), -1e9)]).reshape(1, 1, 1, -1)

        self.router_w = load("router_w", router_w, dtype=ttnn.bfloat16)
        self.router_w_ds = dram_sharded_weight(ctx, self.router_w)  # 320 columns: 10 cores in 1D
        self.router_b = load("router_b", router_b, dtype=ttnn.float32)
        experts = src.experts
        I, s = self.inter_full, self.inter

        def gate_up_pieces(ep, q):  # [gate_q | up_q] columns of this chip's whole experts
            e, d = ep.shape[1], ep.shape[2]
            g = ttnn.slice(ep, (0, 0, 0, q * s), (1, e, d, (q + 1) * s))
            u = ttnn.slice(ep, (0, 0, 0, I + q * s), (1, e, d, I + (q + 1) * s))
            return ttnn.concat([g, u], dim=3)

        def down_pieces(ep, q):
            e, n = ep.shape[1], ep.shape[3]
            return ttnn.slice(ep, (0, 0, q * s, 0), (1, e, (q + 1) * s, n))

        if FUSED_FROM_CACHE:
            # straight into the fused_experts layout from per-expert cache files (no expert-sliced copy)
            self.gate_up = self.down = self.down_flat = None
            self.fused = FusedExperts.from_cache(ctx, load, experts, self.E, self.inter, self.hidden)
        else:
            self.gate_up = self._sliced(
                load, "experts.gate_up_tp", -1, "experts.gate_up", lambda: experts()["gate_up"][None], gate_up_pieces
            )  # [1, E, D, 2 I / tp] per chip
            self.down = self._sliced(
                load, "experts.down_tp", 2, "experts.down", lambda: experts()["down"][None], down_pieces
            )  # [1, E, I / tp, D] per chip
            self.down_flat = ttnn.reshape(self.down, (1, 1, self.E * self.inter, self.hidden))  # the same buffer
            self.fused = (
                FusedExperts(ctx, self.gate_up, self.down, self.E, self.inter, self.hidden) if FUSED_EXPERTS else None
            )
        self.shared = self.mlp_class(ctx, src, "mlp.shared_experts", load, self.limit, "shared")
        self.grid = ctx.device.compute_with_storage_grid_size()
        self.single_op = self.fused is not None and MOE_SINGLE_OP
        if self.single_op:
            # the op's router: the gate [D, E] bf16 ND-sharded in DRAM by 32-expert column (the op runs it at HiFi4 on
            # Wormhole: LoFi logits pick other experts on near-ties), and the correction bias (~35) less its mean: the top-k
            # order is unchanged, and the bf16 bias (the op's format) keeps ~1e-4 resolution near 0, not 0.25 at 35
            E, D = self.E, self.hidden
            try:
                banks = ctx.device.dram_grid_size().x
            except Exception:
                banks = 12
            gate = load("router_w_fe", lambda: src["mlp.gate.weight"].t().contiguous(), dtype=ttnn.bfloat16)
            self.fe_gate = ttnn.to_memory_config(gate, _nd_dram(D, E, TILE, banks))
            ttnn.deallocate(gate)
            b = src["mlp.gate.e_score_correction_bias"].float()
            shift = b.mean() + float(os.environ.get("GLM_FE_BIAS_SHIFT", "0"))
            self.fe_bias = ctx.upload((b - shift).reshape(1, 1, 1, E), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        if self.fused is not None and (FUSED_SHARED or self.single_op):
            from models.experimental.glm53.tt.decode.mlp import _gate_up_tp

            pre = "mlp.shared_experts"
            sgu = load(
                "shared.gate_up_bf4",
                lambda: _gate_up_tp(src[f"{pre}.gate_proj.weight"], src[f"{pre}.up_proj.weight"], tp),
                dtype=ttnn.bfloat4_b,
                shard_dim=-1,
            )  # [D, 2 I / tp] per chip, [gate_c | up_c]
            sdn = load("shared.down_bf4", lambda: src[f"{pre}.down_proj.weight"].t(), dtype=ttnn.bfloat4_b, shard_dim=0)
            assert sgu.shape[-1] == 2 * self.inter, "the fused shared expert needs the routed experts' intermediate"
            self.fused.add_shared(sgu, sdn)
            ttnn.deallocate(sgu)
            ttnn.deallocate(sdn)
        if self.fused is not None and not FUSED_KEEP_SPARSE and self.gate_up is not None:
            ttnn.deallocate(self.gate_up)
            ttnn.deallocate(self.down)  # down_flat is a view of it
            self.gate_up = self.down = self.down_flat = None

    def _sliced(self, load: WeightLoader, name, shard_dim, ep_name, ep_build, pieces) -> ttnn.Tensor:
        """The expert-sliced weight: from its cache, else made on the device from the expert-parallel one (its cache
        or the checkpoint) and cached."""
        ctx = self.ctx
        stem = load._file(name, shard_dim)
        path = None if stem is None else f"{stem}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
        if path is not None and os.path.isfile(path):
            return load(name, lambda: None, dtype=ttnn.bfloat4_b, shard_dim=shard_dim)
        ep = load(ep_name, ep_build, dtype=ttnn.bfloat4_b, shard_dim=1)
        host = _relayout_experts(ctx, ep, pieces)
        ttnn.deallocate(ep)
        if path is not None:
            ttnn.dump_tensor(path, host, mode=ttnn.DumpTensorMode.LOCAL)  # this host's cache
        return ttnn.to_device(host, ctx.device, memory_config=DRAM)

    def _route_scores(self, x: ttnn.Tensor, decode: bool):
        ctx = self.ctx
        if decode:
            if self.router_w_ds is not None:
                logits = decode_mm_ds(
                    ctx, x, self.router_w_ds, self.router_w.shape[-1], dtype=ttnn.float32, ckc=ctx.hifi4
                )
            else:
                logits = decode_mm(ctx, x, self.router_w, dtype=ttnn.float32, ckc=ctx.hifi4)
        else:
            logits = ttnn.matmul(
                x, self.router_w, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM
            )
        scores = ttnn.sigmoid(logits)
        return scores, ttnn.add(scores, self.router_b)

    def decode_forward(self, x: ttnn.Tensor, valid: ttnn.Tensor) -> ttnn.Tensor:
        """One decode step (x [1, 1, 32, D] bf16, row 0 real) through the fused experts op."""
        assert self.fused is not None, "the decode step runs on the fused experts op"
        return self._decode_fused(x)

    def decode_row(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """The single-op decode MoE: the normed row x [1, 1, 1, D] ROW_MAJOR (DRAM) -> this chip's partial sum, the
        same layout (the caller all-reduces it)."""
        assert self.single_op, "decode_row runs the single-op MoE (GLM_MOE_SINGLE_OP)"
        out = ttnn.experimental.deepseek.moe.fused_experts(
            x,
            gate_up_weights=self.fused.gate_up,
            down_weights=self.fused.down,
            num_experts=self.top_k,
            intermediate_size=self.inter,
            swiglu_limit=self.limit,
            top_k=self.top_k,
            routed_scaling_factor=self.scaling,
            routing_eps=1e-20,
            router_weight=self.fe_gate,
            router_bias=self.fe_bias,
            router_sigmoid=True,
            shared_gate_up_weights=self.fused.shared_gate_up,
            shared_down_weights=self.fused.shared_down,
            shared_swiglu_limit=self.limit,
            memory_config=DRAM,
        )
        return ttnn.reshape(out, (1, 1, 1, self.hidden))

    def decode_rows(self, x: ttnn.Tensor, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor:
        """The single-op MoE on an MTP verify step's token rows: x the normed rows [1, 1, T, D] in [T, 32] tiles ->
        this chip's partial sum [1, 1, T, D], same tiles, written straight into ``memory_config`` (the verify residual
        layout; the caller all-reduces it). Each row is routed by the op's own router on its own."""
        assert self.single_op, "decode_rows runs the single-op MoE (GLM_MOE_SINGLE_OP)"
        t = x.shape[-2]
        # more than two rows: the experts' activations go through L1 top_k at a time (all of up to top_k * t at
        # once, in [t, 32] tiles, crowd out the stage's L1-resident weights)
        block = 0 if t <= 2 else int(os.environ.get("GLM53_MOE_EXPERTS_BLOCK", self.top_k))
        return ttnn.experimental.deepseek.moe.fused_experts(
            x,
            gate_up_weights=self.fused.gate_up,
            down_weights=self.fused.down,
            num_experts=self.top_k * t,  # an upper bound of the rows' union
            experts_block_size=block,
            intermediate_size=self.inter,
            swiglu_limit=self.limit,
            top_k=self.top_k,
            routed_scaling_factor=self.scaling,
            routing_eps=1e-20,
            router_weight=self.fe_gate,
            router_bias=self.fe_bias,
            router_sigmoid=True,
            shared_gate_up_weights=self.fused.shared_gate_up,
            shared_down_weights=self.fused.shared_down,
            shared_swiglu_limit=self.limit,
            memory_config=memory_config,
        )  # the op keeps x's rank: [1, 1, T, D]

    def decode_partial(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """``decode_forward`` without the all-reduce: this chip's partial sum (the caller reduces it)."""
        assert self.fused is not None, "the decode step runs on the fused experts op"
        return self._decode_fused(x, reduce=False)

    def decode_verify(self, x: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """A speculative verify step's MoE: rows 0 .. n - 1 of x [1, 1, 32, D] the tokens (one ``fused_experts`` call:
        each expert the n tokens chose is read once)."""
        assert self.fused is not None, "the verify step runs on the fused experts op"
        return self._decode_fused(x, n)

    def _decode_fused(self, x: ttnn.Tensor, n: int = 1, reduce: bool = True) -> ttnn.Tensor:
        """The routed experts as one ``fused_experts`` op on the token row (row 0): it ranks the biased scores, takes
        the top 8, weights them by the unbiased ones (normalized, x2.5) and sums this chip's expert slices."""
        ctx, E, D = self.ctx, self.E, self.hidden
        scores, choice = self._route_scores(x, decode=True)  # fp32 [1, 1, 32, 320]
        row = lambda t: ttnn.slice(t, (0, 0, 0, 0), (1, 1, n, E))
        weights = ttnn.typecast(row(scores), ttnn.bfloat16)
        x0 = ttnn.slice(x, (0, 0, 0, 0), (1, 1, n, D))
        if n == 1 and FUSED_RM_INPUT:
            # one ROW_MAJOR row: the op computes it in 1 x 32 tiles with custom_mm (no 32-row tiles to broadcast or
            # multiply)
            x0 = ttnn.to_layout(x0, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        kw = {}
        if FUSED_RANK_ON_DEVICE:
            # The op ranks a bf16 row; the correction bias (~7 .. 15, spread ~0.1) would leave ~0.06 resolution, so
            # rank relative to the row max (top values near 0, where bf16 is fine).
            ch = row(choice)
            kw["ranking_scores"] = ttnn.typecast(ttnn.subtract(ch, ttnn.max(ch, dim=-1, keepdim=True)), ttnn.bfloat16)
        else:
            _, ids = ttnn.topk(choice, k=self.top_k, dim=-1, largest=True, sorted=True)
            ids = ttnn.slice(ids, (0, 0, 0, 0), (1, 1, n, self.top_k))
            kw["routing_indices"] = ids if ids.dtype == ttnn.uint16 else ttnn.typecast(ids, ttnn.uint16)
        fused_shared = self.fused.shared_gate_up is not None
        shared_kw = (
            dict(
                shared_gate_up_weights=self.fused.shared_gate_up,
                shared_down_weights=self.fused.shared_down,
                shared_swiglu_limit=self.limit,
            )
            if fused_shared
            else {}
        )
        routed = ttnn.experimental.deepseek.moe.fused_experts(
            x0,
            gate_up_weights=self.fused.gate_up,
            down_weights=self.fused.down,
            num_experts=self.top_k * n,  # an upper bound of the n tokens' union
            intermediate_size=self.inter,
            swiglu_limit=self.limit,
            top_k=self.top_k,
            routed_scaling_factor=self.scaling,
            routing_eps=1e-20,
            routing_scores=weights,
            memory_config=DRAM,
            **kw,
            **shared_kw,
        )
        routed = ttnn.reshape(routed, (1, 1, n, D))
        if routed.layout != ttnn.TILE_LAYOUT:
            routed = ttnn.to_layout(routed, ttnn.TILE_LAYOUT, memory_config=DRAM)
        if n > 1:
            routed = pad_rows32(routed)
        if fused_shared:
            y = routed  # the op added the shared expert (weight 1) itself
        else:
            y = ttnn.add(self.shared.decode_partial(x), routed)  # row 0 real (n = 1: the routed row broadcasts)
        return ctx.all_reduce(y) if reduce else y
