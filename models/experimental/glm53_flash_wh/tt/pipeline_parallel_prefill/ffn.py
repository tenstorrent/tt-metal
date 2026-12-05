# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FFN sublayers on a TP stage.

* Dense SwiGLU MLP (layers 0-2): gate / up column parallel, down row parallel, one all-reduce.
* MoE (layers 3+): the router runs replicated (fp32 logits, sigmoid + correction-bias top-8, normalized, x2.5); the 288
  routed experts are expert parallel, ``288 / tp`` per chip as bfloat4_b, each chip keeping its slice of the routing
  weights; the shared expert is tensor parallel. Routed and shared partial sums leave through a single all-reduce.
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.experimental.glm53_flash_wh.tt.mlp import swiglu_clamped
from models.experimental.glm53_flash_wh.tt.moe import _sparse_matmul_config

from .common import (
    DRAM,
    RM,
    TILE,
    TPContext,
    WeightLoader,
    decode_mm,
    decode_mm_ds,
    dram_sharded_weight,
    pad_rows32,
)

# Tuning knobs (env, read at import; defaults = smanoj baseline except the K blocks, tuned 2026-12-05)
EXPERT_BLOCK = int(
    os.environ.get("GLM_PP_EXPERT_BLOCK", 256)
)  # tokens per grouped sparse_matmul (bounds [E, block, D])
PADDED_EXPERTS = 320  # router width rounded to a tile multiple for top-k
PREFILL_K_BLOCK = int(
    os.environ.get("GLM_PP_PREFILL_K_BLOCK", 32)
)  # K tiles per block, prefill expert matmuls (4 -> 32: -27% gate_up)
DECODE_K_BLOCK = int(
    os.environ.get("GLM_PP_DECODE_K_BLOCK", 32)
)  # K tiles per weight block, decode sparse matmuls (8 -> 32)
# down projection's K block (its K is only I / tp = 16 tiles); 0: the largest divisor of K tiles <= DECODE_K_BLOCK
DECODE_K_BLOCK_DOWN = int(os.environ.get("GLM_PP_DECODE_K_BLOCK_DOWN", 0))


def _k_block(k: int, cap: int) -> int:
    """Largest divisor of the ``k`` K tiles that is at most ``cap`` (sparse_matmul needs in0_block_w | K tiles)."""
    return max(d for d in range(1, min(cap, k) + 1) if k % d == 0)


# prefill MoE dataflow: "dense" (baseline: every chosen expert computes every row of the block) | "grouped" (each
# expert computes only its own tokens: rows gathered into 32-row expert slots with ttnn.embedding, the decode path's
# indexed sparse_matmul over the slots, the 8 rows of every token gathered back and summed; routing read to the host)
PREFILL_MOE = os.environ.get("GLM_PP_PREFILL_MOE", "grouped")  # grouped: ISL128/2K/8K TTFT -41% / -27% / -53%
assert PREFILL_MOE in ("dense", "grouped"), PREFILL_MOE
MAX_SLOTS = 288  # indexed sparse_matmul: at most E ids a call
SLOT_BUCKET = int(os.environ.get("GLM_PP_SLOT_BUCKET", 96))  # slot-count granularity up to MAX_SLOTS (divides it)
assert MAX_SLOTS % SLOT_BUCKET == 0
# math fidelity of the routed-expert matmuls (bfloat4_b weights): hifi2 (baseline) | lofi | hifi4
EXPERT_FIDELITY = os.environ.get("GLM_PP_EXPERT_FIDELITY", "hifi2")
assert EXPERT_FIDELITY in ("lofi", "hifi2", "hifi4"), EXPERT_FIDELITY


def _gate_up_tp(gate, up, tp):
    """[out, in] gate / up -> [in, tp * (2 * out / tp)] with each chip's [gate_c | up_c] adjacent."""
    g, u = gate.t().chunk(tp, 1), up.t().chunk(tp, 1)
    return torch.cat([torch.cat([g[i], u[i]], 1) for i in range(tp)], 1)


class SwiGLUTP:
    """SwiGLU (clamped) with gate / up column parallel and down row parallel. ``forward`` returns the chip's partial
    sum (callers all-reduce)."""

    def __init__(self, ctx: TPContext, src, prefix: str, load: WeightLoader, limit: float, name: str):
        self.ctx = ctx
        self.limit = limit
        tp = ctx.tp
        self.gate_up = load(
            f"{name}.gate_up",
            lambda: _gate_up_tp(src[f"{prefix}.gate_proj.weight"], src[f"{prefix}.up_proj.weight"], tp),
            dtype=ttnn.bfloat8_b,
            shard_dim=-1,
        )
        self.down = load(
            f"{name}.down", lambda: src[f"{prefix}.down_proj.weight"].t(), dtype=ttnn.bfloat8_b, shard_dim=0
        )
        self.inter = self.gate_up.shape[-1] // 2
        self.gate_up_ds = dram_sharded_weight(ctx, self.gate_up)  # the decode step's copy (None: 1D config)

    def partial(self, x: ttnn.Tensor) -> ttnn.Tensor:
        ctx = self.ctx
        gu = ttnn.matmul(x, self.gate_up, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        act = swiglu_clamped(gu, self.inter, self.limit)
        ttnn.deallocate(gu)
        y = ttnn.matmul(act, self.down, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        ttnn.deallocate(act)
        return y

    def forward(self, x, valid=None):
        return self.ctx.all_reduce(self.partial(x))

    def decode_partial(self, x: ttnn.Tensor) -> ttnn.Tensor:
        ctx = self.ctx
        if self.gate_up_ds is not None:
            gu = decode_mm_ds(ctx, x, self.gate_up_ds, 2 * self.inter)
        else:
            gu = decode_mm(ctx, x, self.gate_up)
        act = swiglu_clamped(gu, self.inter, self.limit)
        return decode_mm(ctx, act, self.down)

    def decode_forward(self, x, valid=None):
        return self.ctx.all_reduce(self.decode_partial(x))

    def decode_verify(self, x, n: int):
        return self.decode_forward(x)  # every row computed: rows 0 .. n - 1 the tokens'


# Routed experts through DeepSeek V4's fused ops: ``fused_experts`` (decode) on a per-expert DRAM ND-sharded copy of
# the weights (~1 GB per MoE layer per chip, built at load). Prefill runs on the same copy
# (``fused_experts_prefill``) and the [1, E, ...] one the sparse matmuls read is freed, unless
# GLM_PP_FUSED_KEEP_SPARSE=1 keeps it (tests comparing the two; a 6-MoE-layer stage cannot hold both on 12 GB).
# On by default; GLM_PP_FUSED_EXPERTS=0 falls back to the sparse-matmul path.
# glm53_flash_wh (stock tt-metal only): fused_experts / fused_experts_prefill are branch-only custom C++ ops that main does
# not ship, so the stock sparse_matmul path is the only path here. Off by default; enabling it is refused.
FUSED_EXPERTS = os.environ.get("GLM_PP_FUSED_EXPERTS", "0") not in ("0", "", "false")
if FUSED_EXPERTS:
    raise RuntimeError(
        "GLM_PP_FUSED_EXPERTS=1 needs the custom fused_experts ops, which this stock-ttnn port does not use"
    )
FUSED_KEEP_SPARSE = os.environ.get("GLM_PP_FUSED_KEEP_SPARSE", "0") not in ("0", "", "false")
FUSED_PREFILL_TOKENS = 1024  # fused_experts_prefill's per-call token cap
if FUSED_EXPERTS:
    # bf4 weights: LoFi matches HiFi4 here (same PCC) and is ~20 us / layer faster on the op's matmul_tiles path
    os.environ.setdefault("TT_FUSED_EXPERTS_FIDELITY", "lofi")
FUSED_RANK_ON_DEVICE = os.environ.get("GLM_PP_FUSED_RANK", "op") == "op"  # else: ids from ttnn.topk (fp32)
FUSED_K_SHARDS = 2  # gate/up K pieces per column shard (see FusedExperts)
FUSED_EXPERT_CHUNK = 32  # experts per gate/up interleave pass at build time (bounds the transient copy)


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


class FusedExperts:
    """This chip's slice of every routed expert in the layout of ``ttnn.experimental.deepseek.moe.fused_experts``
    (the DeepSeek V4 decode op: on-device top-k + normalize, gate/up, clamped SwiGLU, down and the weighted sum in one
    op). Per expert: gate/up ``[D, 2 s]`` with gate and up interleaved one 32-column tile at a time, DRAM ND-sharded
    ``[D, 64]`` (one ``[gate_t | up_t]`` pair per shard), and down ``[s, D]`` ND-sharded ``[s, 64]``. Built on the
    device from the expert-sliced ``[1, E, D, 2 s]`` / ``[1, E, s, D]`` weights (bf4 tiles are moved, never requantized).
    """

    def __init__(self, ctx: TPContext, gate_up: ttnn.Tensor, down: ttnn.Tensor, E: int, s: int, D: int):
        try:
            banks = ctx.device.dram_grid_size().x
        except Exception:
            banks = 12
        # each [gate_t | up_t] column cut into K-row pieces (read back to back by the same core): with only s / 32
        # column shards an expert would otherwise sit on that many DRAM banks
        k_shards = int(os.environ.get("GLM_FE_KSHARDS", FUSED_K_SHARDS))
        gu_nd = _nd_dram(D // k_shards, 2 * s, 2 * TILE, banks)
        dn_nd = _nd_dram(s, D, 2 * TILE, banks)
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


def _relayout_experts(ctx: TPContext, ep: ttnn.Tensor, pieces) -> ttnn.Tensor:
    """Expert-parallel -> expert-sliced, on the device: ``ep`` [1, E / tp, A, B] holds whole experts per chip;
    ``pieces(q)`` cuts this chip's experts down to chip ``q``'s slice. Each slice is gathered over the row (bf4 tiles
    move unchanged, so the values are exact) and chip ``q`` keeps its own -> [1, E, a, b] per chip, host-staged."""
    shards = []
    for q in range(ctx.tp):
        piece = pieces(ep, q)
        g = ttnn.all_gather(piece, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear)
        ttnn.deallocate(piece)
        shards.append(ttnn.from_device(ttnn.get_device_tensors(g)[q]))
        ttnn.deallocate(g)
    return ttnn.from_host_shards(shards, ttnn.MeshShape(1, ctx.tp))


class MoEEP:
    """MoE with every routed expert sliced over the stage's chips (chip ``c`` holds columns ``c I / tp ..`` of each
    expert's intermediate, as the Blackhole port splits experts over a mesh column), so a decode step computes only
    the token's 8 experts on every chip (indexed ``sparse_matmul``) and the routed and shared partial sums leave
    through one all-reduce. Prefill runs the same sparse matmuls over all 288 (narrower) experts."""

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

        self.gate_up = self._sliced(
            load, "experts.gate_up_tp", -1, "experts.gate_up", lambda: experts()["gate_up"][None], gate_up_pieces
        )  # [1, E, D, 2 I / tp] per chip
        self.down = self._sliced(
            load, "experts.down_tp", 2, "experts.down", lambda: experts()["down"][None], down_pieces
        )  # [1, E, I / tp, D] per chip
        self.down_flat = ttnn.reshape(self.down, (1, 1, self.E * self.inter, self.hidden))  # the same buffer
        self.shared = SwiGLUTP(ctx, src, "mlp.shared_experts", load, self.limit, "shared")
        self.grid = ctx.device.compute_with_storage_grid_size()
        # indexed decode: the sparsity operand is required but not read
        self.no_sparsity = ttnn.from_torch(
            torch.zeros(1, 1, 1, self.E),
            dtype=ttnn.bfloat16,
            layout=RM,
            device=ctx.device,
            memory_config=DRAM,
            mesh_mapper=ctx.replicate(),
        )
        self.fused = (
            FusedExperts(ctx, self.gate_up, self.down, self.E, self.inter, self.hidden) if FUSED_EXPERTS else None
        )
        if self.fused is not None and not FUSED_KEEP_SPARSE:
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
            ttnn.dump_tensor(path, host)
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

    def route(self, x: ttnn.Tensor, valid=None, decode: bool = False) -> ttnn.Tensor:
        """x [1, 1, T, D] bf16 -> routing weights [1, 1, T, E] fp32 (0 = not selected). Rows where ``valid``
        ([1, 1, T, 1]) is 0 route nowhere, so padding rows activate no experts."""
        scores, choice = self._route_scores(x, decode)
        top_vals, top_idx = ttnn.topk(choice, k=self.top_k, dim=-1, largest=True, sorted=True)
        ttnn.deallocate(top_idx)
        t = x.shape[-2]
        kth = ttnn.slice(top_vals, (0, 0, 0, self.top_k - 1), (1, 1, t, self.top_k))
        w = ttnn.multiply(scores, ttnn.ge(choice, kth))
        w = ttnn.multiply(ttnn.div(w, ttnn.add(ttnn.sum(w, dim=-1, keepdim=True), 1e-20)), self.scaling)
        if valid is not None:
            w = ttnn.multiply(w, valid)
        return ttnn.slice(w, (0, 0, 0, 0), (1, 1, t, self.E))

    def _routed_block(self, x: ttnn.Tensor, w: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, C, D] bf16, w [1, 1, C, E] fp32 -> partial [1, 1, C, D] bf16 (this chip's slice of every expert).
        Each expert chosen by any of the C rows computes all C rows (the others carry weight 0), so its weight slice
        is read once a block instead of once per 32-row group."""
        ctx = self.ctx
        c = x.shape[-2]
        e = self.E_local
        w_bf = ttnn.typecast(w, ttnn.bfloat16)
        expert_mask = ttnn.to_layout(ttnn.max(w_bf, dim=2, keepdim=True), RM)  # [1, 1, 1, E]
        gu = ttnn.sparse_matmul(
            x,
            self.gate_up,
            sparsity=expert_mask,
            nnz=None,
            memory_config=DRAM,
            output_tile=ttnn.Tile([32, 32]),
            program_config=_sparse_matmul_config(
                c, 2 * self.inter, self.grid, in0_block_w=_k_block(self.hidden // TILE, PREFILL_K_BLOCK)
            ),
            compute_kernel_config=getattr(ctx, EXPERT_FIDELITY),
            dtype=ttnn.bfloat16,
        )
        gu = ttnn.reshape(gu, (1, e, c, 2 * self.inter))
        act = swiglu_clamped(gu, self.inter, self.limit)  # [1, E, C, I / tp]; unchosen experts' rows are zero
        ttnn.deallocate(gu)
        act = ttnn.multiply(act, ttnn.permute(w, (0, 3, 2, 1)), dtype=ttnn.bfloat16)  # routing weights, per row
        # down summed over the experts inside one matmul's accumulation: [C, E I / tp] @ [E I / tp, D]
        # [1, E, C, s] -> [1, 1, C, E s] as two tile transposes around a free reshape (a direct permute + reshape
        # re-tilizes the whole tensor)
        act = ttnn.reshape(ttnn.transpose(act, -2, -1), (1, 1, e * self.inter, c))
        act = ttnn.transpose(act, -2, -1)
        out = ttnn.matmul(
            act,
            self.down_flat,
            dtype=ttnn.bfloat16,
            compute_kernel_config=getattr(ctx, EXPERT_FIDELITY),
            memory_config=DRAM,
        )
        ttnn.deallocate(act)
        return out

    def forward(self, x: ttnn.Tensor, valid=None) -> ttnn.Tensor:
        if self.fused is not None:
            return self._prefill_fused(x, valid)
        if PREFILL_MOE == "grouped":
            routed = self._routed_grouped(x, self.route(x, valid))
            y = ttnn.add(routed, self.shared.partial(x))
            return self.ctx.all_reduce(y)
        t = x.shape[-2]
        w = self.route(x, valid)
        parts = []
        for s0 in range(0, t, EXPERT_BLOCK):
            s1 = min(t, s0 + EXPERT_BLOCK)
            xs = x if (s0, s1) == (0, t) else ttnn.slice(x, (0, 0, s0, 0), (1, 1, s1, self.hidden))
            ws = w if (s0, s1) == (0, t) else ttnn.slice(w, (0, 0, s0, 0), (1, 1, s1, self.E_local))
            parts.append(self._routed_block(xs, ws))
        routed = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        y = ttnn.add(routed, self.shared.partial(x))
        return self.ctx.all_reduce(y)

    # ---------------------------------------------------------------------------------------------------------
    def _group_plan(self, w_host: torch.Tensor):
        """Host side of the grouped prefill MoE. w_host [T, E] fp32 routing weights (0 = not chosen) ->
        slot expert ids, gather rows (token index per slot row), per-row routing weights, and the combine index
        (row of the slot output holding token r's j-th expert; the trailing all-zero slot for missing ones)."""
        t, e = w_host.shape
        tok, exp = torch.nonzero(w_host > 0, as_tuple=True)  # sorted by token, then expert
        order = torch.argsort(exp * t + tok)  # by expert, then token
        tok_e, exp_e = tok[order], exp[order]
        counts = torch.bincount(exp_e, minlength=e)
        slots_per = (counts + TILE - 1) // TILE
        slot_exp = torch.repeat_interleave(torch.arange(e), slots_per)
        # + at least one all-zero slot (the combine's missing entries), padded to a few fixed slot counts so the
        # slot-shaped programs compile once (a new count per layer would JIT every op of every layer)
        need = int(slots_per.sum()) + 1
        n_slots = -(-need // SLOT_BUCKET) * SLOT_BUCKET if need <= MAX_SLOTS else -(-need // MAX_SLOTS) * MAX_SLOTS
        slot_exp = torch.cat([slot_exp, torch.zeros(n_slots - slot_exp.numel(), dtype=slot_exp.dtype)])
        # position of each (token, expert) pair inside its expert's padded run
        start = torch.cumsum(slots_per * TILE, 0) - slots_per * TILE
        first = torch.cumsum(counts, 0) - counts
        rank = torch.arange(tok_e.numel()) - first[exp_e]
        rows = start[exp_e] + rank
        gather = torch.zeros(n_slots * TILE, dtype=torch.int32)  # pad rows read token 0, weighted 0
        gather[rows] = tok_e.to(torch.int32)
        rw = torch.zeros(n_slots * TILE)
        rw[rows] = w_host[tok_e, exp_e]
        # combine: token r's chosen experts in order -> their slot rows; missing -> a row of the zero slot
        k = max(self.top_k, int(torch.bincount(tok, minlength=t).max()) if tok.numel() else 1)  # ties: > top_k
        zero_row = (n_slots - 1) * TILE
        comb = torch.full((k, t), zero_row, dtype=torch.int32)
        per_tok_rank = (
            torch.arange(tok.numel())
            - (torch.cumsum(torch.bincount(tok, minlength=t), 0) - torch.bincount(tok, minlength=t))[tok]
        )
        row_of_pair = torch.empty_like(rows)
        row_of_pair[order] = rows  # back to (token, expert) order
        comb[per_tok_rank, tok] = row_of_pair.to(torch.int32)
        return slot_exp, gather, rw, comb, k

    def _routed_grouped(self, x: ttnn.Tensor, w: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, T, D] bf16, w [1, 1, T, E] fp32 -> this chip's partial routed output [1, 1, T, D] bf16."""
        ctx = self.ctx
        t, d, s = x.shape[-2], self.hidden, self.inter
        slot_exp, gather, rw, comb, k = self._group_plan(ctx.download(w).float().reshape(t, -1)[:, : self.E])
        n_slots = slot_exp.numel()
        up = lambda a, dtype, layout=RM: ttnn.from_torch(
            a, dtype=dtype, layout=layout, device=ctx.device, memory_config=DRAM, mesh_mapper=ctx.replicate()
        )
        x_tab = ttnn.reshape(ttnn.to_layout(x, RM, memory_config=DRAM), (t, d))
        xg = ttnn.embedding(up(gather.reshape(1, -1), ttnn.uint32), x_tab, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        xg = ttnn.reshape(xg, (1, n_slots, TILE, d))
        rw_dev = up(rw.reshape(1, n_slots, TILE, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        kb_gu = _k_block(d // TILE, DECODE_K_BLOCK)
        kb_dn = _k_block(s // TILE, DECODE_K_BLOCK_DOWN or DECODE_K_BLOCK)
        outs = []
        for a0 in range(0, n_slots, MAX_SLOTS):
            a1 = min(n_slots, a0 + MAX_SLOTS)
            n = a1 - a0
            idx = up(slot_exp[a0:a1].to(torch.int32).reshape(1, 1, 1, n), ttnn.uint16)
            xa = xg if (a0, a1) == (0, n_slots) else ttnn.slice(xg, (0, a0, 0, 0), (1, a1, TILE, d))

            def experts(a, w_t, width, kb):
                out = ttnn.sparse_matmul(
                    a,
                    w_t,
                    sparsity=self.no_sparsity,
                    indices=idx,
                    is_input_a_sparse=True,
                    is_input_b_sparse=True,
                    memory_config=DRAM,
                    output_tile=ttnn.Tile([32, 32]),
                    program_config=_sparse_matmul_config(TILE, width, self.grid, in0_block_w=kb),
                    compute_kernel_config=getattr(ctx, EXPERT_FIDELITY),
                    dtype=ttnn.bfloat16,
                )
                return ttnn.reshape(out, (1, n, TILE, width))

            act = swiglu_clamped(experts(xa, self.gate_up, 2 * s, kb_gu), s, self.limit)  # [1, n, 32, I / tp]
            rwa = rw_dev if (a0, a1) == (0, n_slots) else ttnn.slice(rw_dev, (0, a0, 0, 0), (1, a1, TILE, 1))
            act = ttnn.multiply(act, rwa, dtype=ttnn.bfloat16)
            outs.append(experts(act, self.down, d, kb_dn))  # [1, n, 32, D]
            ttnn.deallocate(act)
        y = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
        y_tab = ttnn.reshape(ttnn.to_layout(y, RM, memory_config=DRAM), (n_slots * TILE, d))
        g = ttnn.embedding(up(comb.reshape(1, -1), ttnn.uint32), y_tab, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        g = ttnn.reshape(g, (1, k, t, d))
        return ttnn.reshape(ttnn.experimental.fast_reduce_nc(g, dims=[1]), (1, 1, t, d))

    # ---------------------------------------------------------------------------------------------------------
    def decode_forward(self, x: ttnn.Tensor, valid: ttnn.Tensor) -> ttnn.Tensor:
        """One decode step (x [1, 1, 32, D] bf16, row 0 real): the token's top-8 experts as 8 compact slots of an
        indexed ``sparse_matmul`` (every chip holds a slice of every expert), the routing weights applied to the
        activations before the down projection, the 8 slots summed."""
        if self.fused is not None:
            return self._decode_fused(x)
        ctx = self.ctx
        c, k, s = x.shape[-2], self.top_k, self.inter
        scores, choice = self._route_scores(x, decode=True)
        _, ids = ttnn.topk(choice, k=k, dim=-1, largest=True, sorted=True)  # [1, 1, 32, k]
        ids0 = ttnn.slice(ids, (0, 0, 0, 0), (1, 1, 1, k))
        sel = ttnn.gather(ttnn.slice(scores, (0, 0, 0, 0), (1, 1, 1, scores.shape[-1])), -1, index=ids0)  # [1,1,1,k]
        w = ttnn.multiply(ttnn.div(sel, ttnn.sum(sel, dim=-1, keepdim=True)), self.scaling)
        w = ttnn.permute(w, (0, 3, 2, 1))  # [1, k, 1, 1]: slot i's weight
        if ids0.dtype != ttnn.uint16:
            ids0 = ttnn.typecast(ids0, ttnn.uint16)
        idx = ttnn.to_layout(ids0, RM, memory_config=DRAM)

        def experts(a, w_t, n, a_sparse, kb_cap=DECODE_K_BLOCK):
            kb = _k_block(a.shape[-1] // TILE, kb_cap)
            out = ttnn.sparse_matmul(
                a,
                w_t,
                sparsity=self.no_sparsity,
                indices=idx,
                is_input_a_sparse=a_sparse,
                is_input_b_sparse=True,
                memory_config=DRAM,
                output_tile=ttnn.Tile([32, 32]),
                program_config=_sparse_matmul_config(TILE, n, self.grid, in0_block_w=kb),
                compute_kernel_config=getattr(ctx, EXPERT_FIDELITY),
                dtype=ttnn.bfloat16,
            )
            return ttnn.reshape(out, (1, k, c, n))

        act = swiglu_clamped(experts(x, self.gate_up, 2 * s, False), s, self.limit)  # [1, k, 32, I / tp]
        act = ttnn.multiply(act, w, dtype=ttnn.bfloat16)
        down = experts(act, self.down, self.hidden, True, DECODE_K_BLOCK_DOWN or DECODE_K_BLOCK)  # [1, k, 32, D]
        routed = ttnn.experimental.fast_reduce_nc(down, dims=[1])
        y = ttnn.add(ttnn.reshape(routed, (1, 1, c, self.hidden)), self.shared.decode_partial(x))
        return ctx.all_reduce(y)

    def decode_verify(self, x: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """A speculative verify step's MoE: rows 0 .. n - 1 of x [1, 1, 32, D] the tokens (one ``fused_experts`` call:
        each expert the n tokens chose is read once)."""
        if self.fused is not None:
            return self._decode_fused(x, n)
        return self._decode_verify_indexed(x, n)

    def _decode_verify_indexed(self, x: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """Stock-ttnn verify MoE: the n tokens' top-8 experts as n * 8 slots of one indexed ``sparse_matmul`` (as
        ``decode_forward``), each slot's output kept only on its own token's row (a constant row mask folded into the
        routing weights), the slots summed -> row t of the result is token t's routed output."""
        ctx = self.ctx
        c, k, s = x.shape[-2], self.top_k, self.inter
        scores, choice = self._route_scores(x, decode=True)
        _, ids = ttnn.topk(choice, k=k, dim=-1, largest=True, sorted=True)  # [1, 1, 32, k]
        ids_n = ttnn.slice(ids, (0, 0, 0, 0), (1, 1, n, k))
        sel = ttnn.gather(ttnn.slice(scores, (0, 0, 0, 0), (1, 1, n, scores.shape[-1])), -1, index=ids_n)
        w = ttnn.multiply(ttnn.div(sel, ttnn.sum(sel, dim=-1, keepdim=True)), self.scaling)  # [1, 1, n, k]
        w = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(w, RM), (1, n * k, 1, 1)), ttnn.TILE_LAYOUT)
        if ids_n.dtype != ttnn.uint16:
            ids_n = ttnn.typecast(ids_n, ttnn.uint16)
        idx = ttnn.reshape(ttnn.to_layout(ids_n, RM, memory_config=DRAM), (1, 1, 1, n * k))
        key = ("verify_mask", n, c)
        consts = self.__dict__.setdefault("_verify_consts", {})
        if key not in consts:  # made on the eager first step, before the verify trace is captured
            m = torch.zeros(1, n * k, c, 1)
            for j in range(n * k):
                m[0, j, j // k, 0] = 1.0
            consts[key] = ttnn.from_torch(
                m,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=ctx.device,
                memory_config=DRAM,
                mesh_mapper=ctx.replicate(),
            )
        mask = consts[key]

        def experts(a, w_t, width, a_sparse, kb_cap):
            out = ttnn.sparse_matmul(
                a,
                w_t,
                sparsity=self.no_sparsity,
                indices=idx,
                is_input_a_sparse=a_sparse,
                is_input_b_sparse=True,
                memory_config=DRAM,
                output_tile=ttnn.Tile([32, 32]),
                program_config=_sparse_matmul_config(
                    TILE, width, self.grid, in0_block_w=_k_block(a.shape[-1] // TILE, kb_cap)
                ),
                compute_kernel_config=getattr(ctx, EXPERT_FIDELITY),
                dtype=ttnn.bfloat16,
            )
            return ttnn.reshape(out, (1, n * k, c, width))

        act = swiglu_clamped(experts(x, self.gate_up, 2 * s, False, DECODE_K_BLOCK), s, self.limit)
        act = ttnn.multiply(ttnn.multiply(act, w, dtype=ttnn.bfloat16), mask, dtype=ttnn.bfloat16)
        down = experts(act, self.down, self.hidden, True, DECODE_K_BLOCK_DOWN or DECODE_K_BLOCK)
        routed = ttnn.experimental.fast_reduce_nc(down, dims=[1])
        y = ttnn.add(ttnn.reshape(routed, (1, 1, c, self.hidden)), self.shared.decode_partial(x))
        return ctx.all_reduce(y)

    def _decode_fused(self, x: ttnn.Tensor, n: int = 1) -> ttnn.Tensor:
        """The routed experts as one ``fused_experts`` op on the token row (row 0): it ranks the biased scores, takes
        the top 8, weights them by the unbiased ones (normalized, x2.5) and sums this chip's expert slices."""
        ctx, E, D = self.ctx, self.E, self.hidden
        scores, choice = self._route_scores(x, decode=True)  # fp32 [1, 1, 32, 320]
        row = lambda t: ttnn.slice(t, (0, 0, 0, 0), (1, 1, n, E))
        weights = ttnn.typecast(row(scores), ttnn.bfloat16)
        # a TILE row (a ROW_MAJOR row, which the op computes in 1 x 32 tiles, gives NaNs on Wormhole)
        x0 = ttnn.slice(x, (0, 0, 0, 0), (1, 1, n, D))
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
        )
        routed = ttnn.reshape(routed, (1, 1, n, D))
        if routed.layout != ttnn.TILE_LAYOUT:
            routed = ttnn.to_layout(routed, ttnn.TILE_LAYOUT, memory_config=DRAM)
        if n > 1:
            routed = pad_rows32(routed)
        y = ttnn.add(self.shared.decode_partial(x), routed)  # row 0 real (n = 1: the routed row broadcasts)
        return ctx.all_reduce(y)

    def _prefill_fused(self, x: ttnn.Tensor, valid=None) -> ttnn.Tensor:
        """Prefill through ``fused_experts_prefill`` on the decode op's weight layout: the top 8 of the biased scores
        (``ttnn.topk`` in fp32, so the ~7 .. 15 correction bias costs no resolution), weighted on device by the
        unbiased scores (normalized, x2.5). Padding rows (``valid`` 0) get expert id E, which the op skips."""
        ctx, E, D = self.ctx, self.E, self.hidden
        t = x.shape[-2]
        scores, choice = self._route_scores(x, decode=False)  # fp32 [1, 1, T, 320]
        _, ids = ttnn.topk(choice, k=self.top_k, dim=-1, largest=True, sorted=True)  # [1, 1, T, k]
        ttnn.deallocate(choice)
        if valid is not None:
            ids = ttnn.typecast(ids, ttnn.float32)
            ids = ttnn.add(ttnn.multiply(ids, valid), ttnn.multiply(ttnn.rsub(valid, 1.0), float(E)))
        if ids.dtype != ttnn.uint16:
            ids = ttnn.typecast(ids, ttnn.uint16)
        weights = ttnn.typecast(ttnn.slice(scores, (0, 0, 0, 0), (1, 1, t, E)), ttnn.bfloat16)
        ttnn.deallocate(scores)
        x_rm = ttnn.to_layout(x, RM, memory_config=DRAM)
        parts = []
        for s0 in range(0, t, FUSED_PREFILL_TOKENS):
            s1 = min(t, s0 + FUSED_PREFILL_TOKENS)
            cut = lambda a, w: a if (s0, s1) == (0, t) else ttnn.slice(a, (0, 0, s0, 0), (1, 1, s1, w))
            parts.append(
                ttnn.experimental.deepseek_prefill.fused_experts_prefill(
                    cut(x_rm, D),
                    cut(weights, E),
                    self.fused.gate_up,
                    self.fused.down,
                    self.inter,
                    self.limit,
                    self.top_k,
                    self.scaling,
                    1e-20,
                    memory_config=DRAM,
                    routing_indices=cut(ids, self.top_k),
                )
            )
        ttnn.deallocate(x_rm)
        routed = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        y = ttnn.add(routed, self.shared.partial(x))
        return ctx.all_reduce(y)
