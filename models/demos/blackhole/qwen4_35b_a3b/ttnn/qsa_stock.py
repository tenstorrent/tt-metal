# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA decode layer body for ONE chip of the TP2 (kv heads) x DP2 (user halves) layout, built from STOCK ttnn ops (B2-QSA, P0).

Chip = (pair p, kv head h): 8 q heads (head_dim 256, partial RoPE 64, sigmoid output gate), ONE kv head, all 4 index heads (4 x 128,
compress 4, budget 2048 tokens = 512 blocks), hidden replicated ``[1,1,32,2048]`` in (tile row r = user r; this pair's 16 users are
rows ``row0..row0+15``, the other 16 rows are dead lanes), the out-proj partial ``[1,1,32,2048]`` comes out with the dead rows zero.

Provenance: the op sequence is main's ``qwen38_flash_next/ttnn/qsa.py`` lanes decode (``forward_decode_lanes`` and its ``_write_compressed_index_lanes``
/ ``_score_blocks_lanes`` / ``_materialize_rows_lanes`` / ``_write_packed_kv_lanes`` / ``_sparse_value_attention_rows``), re-derived for
Qwen4 (constants from ``tt/qsa.QsaDims``) and for the SAME-POSITION benchmark (every user at position P), which allows these changes:
  * all lane state lives with users on dim 1 (``[1,U,rows,D]``, "users are heads"), so ONE ``paged_update_cache`` (compressed index rows) and
    ONE ``update_padded_kv_cache`` (the KV pool viewed as ``[1,U,C,512]``, i.e. user-major rows ``u*C+t``) serve all 16 users instead of main's
    per-lane tiles + per-lane slab writes;
  * the 4 index heads are local: no score all_reduce, one ``indexer_score_dsa`` over the user-major flat compressed cache (wide form) and one
    ``ttnn.embedding`` that pulls each row's own user segment (replaces main's per-lane slice + concat);
  * one merged projection ``[2048 -> 5248]`` = index_q 512 | index_k 128 | q+gate 4096 | k 256 | v 256 on the DRAM-sharded pipeline matmul.
Position-dependent inputs are tiny device tensors (``StepInputs``) that the caller refreshes in place before every replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout, kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx, qsa_flag, qsa_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import (  # dm = main's decode_matmul.py loaded in place
    DTYPES,
    dm,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import StaticRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

SENT = 0xFFFFFFFF
NEG = -3.3895313892515355e38  # most negative finite bf16 (main INDEXER_MASK_VALUE)
TILE = 32
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _u32(t):
    return t.to(torch.int64).to(torch.uint32)


def _rope(x, cos, sin, heads, rope_dim):
    from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill

    return apply_partial_rope_prefill(x, cos, sin, heads, rope_dim)


class Dense:
    """Stock DRAM-sharded decode linear (M=32) ``y = x @ W`` (b2-hcdense configs): pipeline readers per bank, activation on ``nc`` L1 cores."""

    def __init__(self, dev, w_kn: torch.Tensor, dtype_name: str, readers: int, nc: int, ibw: int | None = None):
        k, n = w_kn.shape
        self.k, self.n = k, n
        fid = dm.dense_math_fidelity_name(DTYPES[dtype_name])
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.w = ttnn.from_torch(
            w_kn.reshape(1, 1, k, n).bfloat16(),
            dtype=DTYPES[dtype_name],
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=dm.dram_sharded_weight_memory_config(dev, k, n),
        )
        self.act_mc, pc = dm.dram_sharded_matmul_configs(dev, k, n, num_cores=nc)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw or pc.in0_block_w,
            per_core_M=1,
            per_core_N=pc.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=readers,
            use_multicore_pipeline=True,
        )

    pack = None  # B live users: the trailing to-DRAM copy is ``ar_pack.pack_copy`` (F-HC PACK, set around one call by ``layer.QsaShard.mixer``)

    def __call__(self, x):
        """x [1,1,32,K] TILE (any memory) -> [1,1,32,N] bf16 TILE interleaved DRAM (3 programs: to-shard, linear, to-DRAM)."""
        xs = ttnn.to_memory_config(x, self.act_mc)
        y = ttnn.linear(
            xs,
            self.w,
            program_config=self.pc,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc,
        )
        ttnn.deallocate(xs)
        if self.pack:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack

            out = ar_pack.pack_copy(y, self.pack, DRAM)
        else:
            out = ttnn.to_memory_config(y, DRAM)
        ttnn.deallocate(y)
        return out


@dataclass
class QsaShape:
    hidden: int
    q_heads: int  # live q heads on this chip (8)
    kv_heads: int  # 1
    head_dim: int  # 256
    rope: int  # 64
    idx_heads: int  # 4
    idx_dim: int  # 128
    ratio: int  # 4
    budget: int  # 2048
    users: int  # 16 live users on this chip
    ctx: int  # allocated KV capacity per user (rows), multiple of 128
    pad_to: int = 0  # sparse row width override (>= sel_width; e.g. 2112 / 2176 for sparse_sdpa k_chunk sweeps)
    rowmap: object = field(
        default=None, compare=False, repr=False
    )  # ``kv_rows`` KV row addressing; None = the static slab (``user * ctx + pos``)

    @property
    def rm(self):
        if self.rowmap is None:
            self.rowmap = StaticRows(self.ctx)
        return self.rowmap

    @classmethod
    def from_dims(cls, d, users=16, ctx=8320, pad_to=0, rowmap=None):
        return cls(
            d.hidden_size,
            d.query_heads,
            d.kv_heads,
            d.head_dim,
            d.rope_dim,
            d.index_query_heads,
            d.index_head_dim,
            d.compress_ratio,
            d.token_budget,
            users,
            ctx,
            pad_to,
            rowmap,
        )

    @property
    def blocks(self):  # allocated compressed blocks per user
        return self.ctx // self.ratio

    @property
    def block_rows(self):  # + the never-written window tile the wide indexer needs
        return self.blocks + TILE

    @property
    def topk(self):
        return self.budget // self.ratio  # 512

    @property
    def sel_width(self):  # budget + (ratio-1) tail tokens, rounded to tiles
        return max(self.pad_to, -(-(self.budget + self.ratio - 1) // TILE) * TILE)  # 2080

    @property
    def kv_bytes(
        self,
    ):  # this chip's KV pool of one layer: users x ctx rows of [v | k] = 2 x head_dim bf16 (one kv head); the other pool formats: ``kv_bytes_of``
        return self.kv_bytes_of(kv_layout.KvLayout("bf16"))

    def kv_bytes_of(self, layout: "kv_layout.KvLayout") -> int:
        return kv_layout.kv_bytes(layout, self.users, self.ctx)

    @property
    def index_bytes(
        self,
    ):  # compressed index keys of one layer: users x block_rows x idx_dim bf16 (+ the 32 KB-ish raw-key ring)
        return self.users * self.block_rows * self.idx_dim * 2 + self.users * TILE * self.idx_dim * 2

    @property
    def proj_width(self):
        return (
            (self.idx_heads + 1) * self.idx_dim + 2 * self.q_heads * self.head_dim + 2 * self.kv_heads * self.head_dim
        )  # 5248


def block_offsets_host(s: QsaShape, row0: int, rpu: int = 1) -> torch.Tensor:
    """[32, budget] int64: row row0 + k (lane k = user k // rpu, row k % rpu) holds that user's KV region start (u * ctx) + the 4 token offsets of every
    block; dead rows 0. ``rpu`` = rows (lanes) per user: 1 plain, 2 MTP k=1 (a user's two lanes share its KV region). Paged KV (``s.rm.paged``): the ids are remapped to physical blocks before the
    selection, so the base is 0 (``kv_rows``)."""
    offs = torch.zeros(TILE, s.budget, dtype=torch.int64)
    for lane in range(s.users * rpu):
        offs[row0 + lane] = int(s.rm.block_base(lane // rpu)) + torch.arange(s.ratio).repeat(s.topk)
    return offs


SCRATCH_ROWS = 8  # D-69 fix S: top rows of every user region reserved for the draft passes' own KV entries: (k - 1) passes x (k + 1) rows <= 2 x 4


def scratch_row(s: "QsaShape", rpu: int, d: int, j: int) -> int:
    """Pool row (inside user 0..U-1's own region, relative) of the scratch KV entry of row ``j`` in draft pass ``d`` (d = 1: pass 2): ``ctx - 2 - (d - 1) * rpu - j``; the dead-lane
    zero row ``ctx - 1`` stays untouched and true positions stay below ``ctx - 1 - SCRATCH_ROWS`` (``ctx = context + 128``).
    """
    return s.ctx - 2 - (d - 1) * rpu - j


class StepInputs:
    """Host builders of every position-dependent / per-step device tensor (all users at position ``pos``; this chip's users = rows row0..row0+U-1)."""

    def __init__(
        self,
        s: QsaShape,
        row0: int,
        cos_tab: torch.Tensor,
        sin_tab: torch.Tensor,
        live: int | None = None,
        rows_per_user: int = 1,
    ):
        """``live`` = how many of this chip's ``s.users`` users (lanes of rows row0.. when ``rows_per_user`` = 1) hold a real user (default all). The other
        lanes of the program are dead like the rows outside it: they attend to the one all-zero KV row, so their attention / gated / out-proj rows are
        exactly 0 (their KV / ring writes land in their own private pool slots, which no live user reads).
        ``rows_per_user`` = 2 (MTP k=1): user u owns the ADJACENT lanes (tile rows) row0 + 2u (row 0, position n) and row0 + 2u + 1 (row 1, position n + 1)
        (3 / 4 = MTP k = 2 / 3 with ``QWEN4_QSA_ROWS34=1``: lanes row0 + rpu * u + r, position n + r);
        ``host_lanes`` takes one position per live lane, ``host(pos)`` = rows at pos, pos + 1."""
        self.s, self.row0, self.cos, self.sin = s, row0, cos_tab, sin_tab
        self.live = s.users if live is None else live
        self.rpu = rows_per_user
        if not 0 <= self.live <= s.users:
            raise ValueError(f"live users {self.live} outside 0..{s.users}")
        qsa_flag.check_rows_per_user(self.rpu, s.users, TILE)

    def host(self, pos: int) -> dict[str, tuple[torch.Tensor, object, object]]:
        """name -> (torch tensor, ttnn dtype, layout). ``pos`` = position of the token being decoded (context length pos+1)."""
        if (
            not 0 <= pos < self.s.ctx - 1
        ):  # audit 2 F2-2: row ctx - 1 of user 0 is the all-zero dummy / dead-lane row, never written
            raise ValueError(
                f"position must be in 0..{self.s.ctx - 2} (row ctx - 1 is the all-zero dead-lane row): {pos}"
            )
        if self.rpu != 1:  # MTP: every user's row 0 at pos, row 1 at pos + 1
            return self.host_lanes([pos + k % self.rpu for k in range(self.live * self.rpu)])
        s, r0, u, live = self.s, self.row0, self.s.users, self.live
        rm = s.rm
        length = pos + 1
        cb = length // s.ratio  # complete blocks
        sel_blocks = min(cb, s.topk)
        done_tok = s.ratio * sel_blocks  # tokens taken from the top-k blocks
        tail_start = s.ratio * cb
        valid = done_tok + (length - tail_start)
        bf, u32 = ttnn.bfloat16, ttnn.uint32

        def col(vec):  # [32] -> [1,1,32,1]
            return vec.reshape(1, 1, TILE, 1).bfloat16()

        hit_r = torch.zeros(TILE)
        hit_r[pos % s.ratio] = 1
        hit_k = torch.zeros(TILE)
        hit_k[pos % TILE] = 1
        cos, sin = self.cos[pos].reshape(1, 1, 1, -1), self.sin[pos].reshape(1, 1, 1, -1)
        bstart = (pos // s.ratio) * s.ratio
        cosb, sinb = self.cos[bstart].reshape(1, 1, 1, -1), self.sin[bstart].reshape(1, 1, 1, -1)
        neg = torch.zeros(1, 1, TILE, s.block_rows)
        neg[..., cb:] = NEG
        keep = torch.zeros(TILE, s.sel_width, dtype=torch.int64)
        fill = torch.full((TILE, s.sel_width), SENT, dtype=torch.int64)
        for lane in range(live):
            r = r0 + lane
            keep[r, :done_tok] = SENT
            fill[r, :done_tok] = 0
            fill[r, done_tok:valid] = torch.from_numpy(rm.rows(lane, tail_start + np.arange(length - tail_start)))
        for r in list(range(r0)) + list(
            range(r0 + live, TILE)
        ):  # dead lanes attend to ONE all-zero KV row: V = 0 -> attention, gated output and out-proj rows are exactly 0
            fill[
                r, 0
            ] = (
                rm.zero
            )  # static: row ctx - 1 of user 0, never written (the caller keeps pos < ctx - 1) and zero from the pool's init; paged: the zero page
        ring_slot = torch.zeros(TILE, dtype=torch.int64)
        ring_slot[r0 : r0 + u] = pos % s.ratio
        rowmask = torch.zeros(TILE)
        rowmask[r0 : r0 + live] = 1
        # main's main_tail kernels (fused path): lane r = tile row r. kv_block_start[r] = absolute cache row of lane r's 32-row slab (main_tail is
        # called with lane_rows=0, so the kernel's lane*lane_rows term vanishes and this vector carries the whole address); the dead lanes (rows
        # outside row0..row0+U-1) write their garbage slab into the last 32 rows of user 0's region, which no index ever reaches (ctx >= pos + 33).
        starts = torch.full((TILE,), rm.slab_park, dtype=torch.int64)
        rows_abs = torch.zeros(
            TILE, dtype=torch.int64
        )  # kv_mode "row": the lane's own cache row (user u: u * ctx + pos; dead pool lanes: their park row)
        pool, is_live = np.arange(u), np.arange(u) < live
        starts[r0 : r0 + u] = torch.from_numpy(rm.write_rows(pool, pos & ~31, is_live))
        rows_abs[r0 : r0 + u] = torch.from_numpy(rm.write_rows(pool, pos, is_live))
        hit_lanes = torch.zeros(1, TILE, TILE, 1)
        hit_lanes[0, :, pos % TILE, 0] = 1
        return {
            "cos": (cos.expand(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT),
            "sin": (sin.expand(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT),
            "cosb": (cosb, bf, ttnn.TILE_LAYOUT),
            "sinb": (sinb, bf, ttnn.TILE_LAYOUT),
            # index_tail (qsa_q4.index_tail4): block-start RoPE rows per tile row, and the position P of every tile row (kernels read P from one u32 row;
            # kv_row_hit = mt_hit is only passed to keep main's argument layout)
            "cosb32": (cosb.expand(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT),
            "sinb32": (sinb.expand(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT),
            "it_pos": (_u32(torch.full((1, 1, 1, TILE), pos)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "ring_keep": (col(1 - hit_r), bf, ttnn.TILE_LAYOUT),
            "ring_hit": (col(hit_r), bf, ttnn.TILE_LAYOUT),
            "kv_keep": (col(1 - hit_k), bf, ttnn.TILE_LAYOUT),
            "kv_hit": (col(hit_k), bf, ttnn.TILE_LAYOUT),
            "block_idx": (torch.full((u,), pos // s.ratio, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "kv_start": (_u32(torch.tensor([pos & ~31]).reshape(1, 1, 1, 1)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "neg_mask": (neg.bfloat16(), bf, ttnn.ROW_MAJOR_LAYOUT),
            "keep_bits": (_u32(keep.reshape(1, 1, TILE, -1)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "fill": (_u32(fill.reshape(1, 1, TILE, -1)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "row_mask": (col(rowmask), bf, ttnn.TILE_LAYOUT),
            "mt_start": (_u32(starts.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "mt_row": (_u32(rows_abs.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "ring_slot": (_u32(ring_slot.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "mt_hit": (hit_lanes.bfloat16(), bf, ttnn.TILE_LAYOUT),
        }

    def host_lanes_draft(
        self, lane_pos, d: int = 1, broken_index_state: bool = False
    ) -> dict[str, tuple[torch.Tensor, object, object]]:
        """Inputs of the DRAFT pass ``d`` + 1 (D-69 fix S; d = 1: pass 2) of the MTP layer on the SAME caches as pass 1. ``lane_pos[k]`` = the PASS-1 position p of every live lane (as for
        ``host_lanes``); the lane (user u, row j) runs at q = p + d with its own hidden: RoPE rows at q, but its attention sees only (a) the TRUE history <= p (complete blocks by the
        indexer top-k of the true compressed cache, the incomplete block's true tokens as tail), (b) the scratch entries of this row's earlier draft passes and (c) its own entry, all as
        tail tokens; its own KV row goes to the per-user scratch row ``scratch_row`` (``mt_row``), so pass 1's true entry at q (written by row j + 1) is never overwritten. The length
        mask (``it_pos`` = p) counts the TRUE complete blocks only. The chain must run its index pass query-only (``QsaChipStock.draft``): pass 1's ring / compressed index rows stay
        as they are. ``broken_index_state`` (mutation sanity only): ``it_pos`` = q, for a chain that DOES run the row programs (writes real index state at q).
        """
        s, r0, rpu = self.s, self.row0, self.rpu
        rm = s.rm
        lane_pos = [int(p) for p in lane_pos]
        if d < 1 or d * rpu > SCRATCH_ROWS:
            raise ValueError(
                f"draft pass index d in 1..{SCRATCH_ROWS // rpu} (d = 1 is pass 2; {SCRATCH_ROWS} scratch rows per user), got {d}"
            )
        if any(p + d >= s.ctx - 1 - SCRATCH_ROWS for p in lane_pos):
            raise ValueError(
                f"draft positions must stay below ctx - 1 - {SCRATCH_ROWS} = {s.ctx - 1 - SCRATCH_ROWS}: {lane_pos} + {d}"
            )
        h = dict(
            self.host_lanes([p + d for p in lane_pos])
        )  # rope rows at q, dead lanes, legacy vectors; the five tables below are rebuilt
        nlive = self.live * rpu
        act = rm.active(np.arange(s.users))
        keep = torch.zeros(TILE, s.sel_width, dtype=torch.int64)
        fill = torch.full((TILE, s.sel_width), SENT, dtype=torch.int64)
        neg = h["neg_mask"][0].reshape(1, 1, TILE, -1).float().clone()
        neg[..., r0 : r0 + nlive, :] = 0
        P = h["it_pos"][0].reshape(TILE).to(torch.int64).clone()
        rows_abs = h["mt_row"][0].reshape(TILE).to(torch.int64).clone()
        for r in list(range(r0)) + list(range(r0 + nlive, TILE)):  # dead rows: as host_lanes (the one all-zero KV row)
            fill[r, 0] = rm.zero
        for k in range(nlive):
            r, user, j, p = r0 + k, k // rpu, k % rpu, lane_pos[k]
            if not act[user]:  # inactive lane: dead row (the base feed already parks its KV write)
                neg[0, 0, r, :] = NEG
                fill[r, 0] = rm.zero
                continue
            cb = (p + 1) // s.ratio  # TRUE complete blocks (written by pass 1 / earlier rounds)
            done_tok = s.ratio * min(cb, s.topk)
            tail_start = s.ratio * cb
            tail = rm.rows(user, np.arange(tail_start, p + 1)).tolist()  # true tokens of the incomplete block (<= p)
            tail += [
                int(rm.scratch(user, scratch_row(s, rpu, dd, j))) for dd in range(1, d + 1)
            ]  # this row's scratch entries, own last
            if done_tok + len(tail) > s.sel_width:
                raise ValueError(f"draft selection needs {done_tok + len(tail)} columns > {s.sel_width}")
            keep[r, :done_tok] = SENT
            fill[r, :done_tok] = 0
            fill[r, done_tok : done_tok + len(tail)] = torch.tensor(tail)
            neg[0, 0, r, cb:] = NEG
            P[r] = p + d if broken_index_state else p
            rows_abs[r] = int(rm.scratch(user, scratch_row(s, rpu, d, j)))
        u32 = ttnn.uint32
        h["keep_bits"] = (_u32(keep.reshape(1, 1, TILE, -1)), u32, ttnn.ROW_MAJOR_LAYOUT)
        h["fill"] = (_u32(fill.reshape(1, 1, TILE, -1)), u32, ttnn.ROW_MAJOR_LAYOUT)
        h["neg_mask"] = (neg.bfloat16(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        h["it_pos"] = (_u32(P.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT)
        h["mt_row"] = (_u32(rows_abs.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT)
        return h

    def host_lanes(self, lane_pos, rope_shift=None) -> dict[str, tuple[torch.Tensor, object, object]]:
        """Per-LANE inputs (MTP k=1 / any per-lane positions): ``lane_pos[k]`` = position of lane k = tile row ``row0 + k`` for the ``live * rows_per_user``
        live lanes (user k // rpu, row k % rpu); the other pool lanes and the rows outside the pair are dead (position 0, all-zero KV row). Every table of
        ``host`` becomes per-lane: RoPE rows, block-start RoPE rows, ``it_pos`` (the index_tail / length-mask position), selection ``keep_bits`` / ``fill``
        (causal: lane k selects blocks of ITS length ``lane_pos[k] + 1`` and the tail tokens up to ITS position, so row 0 never selects n + 1),
        ``mt_row`` (each lane writes its own KV row u * ctx + P; both rows of a user are written by the same ``main_tail`` program, before sdpa), ``neg_mask``.
        Requires the fused / idx_tail / kv_mode "row" chain (the legacy one-hot ring / slab paths are per-user, not per-lane). The single-vector legacy inputs
        (``kv_start``, ``mt_start``, ``block_idx`` ...) follow lane 0.
        ``rope_shift`` (image requests, D-329; None = every lane 0 = the tables of the text path, byte for byte): ``rope_shift[k]`` = S of live lane k; the RoPE rows are those of ``P - S`` and of the
        block start ``(P & ~3) - S`` (``vision.py``); every other table stays on P (KV rows, masks, block index, ring slots are structural).
        """
        s, r0, rpu = self.s, self.row0, self.rpu
        rm = s.rm
        nl, nlive = s.users * rpu, self.live * rpu
        lane_pos = [int(p) for p in lane_pos]
        if len(lane_pos) != nlive:
            raise ValueError(f"need {nlive} lane positions ({self.live} live users x {rpu} rows), got {len(lane_pos)}")
        if any(not 0 <= p < s.ctx - 1 for p in lane_pos):
            raise ValueError(
                f"lane positions must be in 0..{s.ctx - 2} (row ctx - 1 is the all-zero dead-lane row): {lane_pos}"
            )
        bf, u32 = ttnn.bfloat16, ttnn.uint32
        P = torch.zeros(TILE, dtype=torch.int64)
        P[r0 : r0 + nlive] = torch.tensor(lane_pos, dtype=torch.int64)
        Pb = (P // s.ratio) * s.ratio  # block start of every lane
        keep = torch.zeros(TILE, s.sel_width, dtype=torch.int64)
        fill = torch.full((TILE, s.sel_width), SENT, dtype=torch.int64)
        neg = torch.zeros(1, 1, TILE, s.block_rows)
        act = rm.active(np.arange(s.users))  # request liveness per user (static: all True)
        for k in range(nlive):
            r, user, p = r0 + k, k // rpu, lane_pos[k]
            if not act[
                user
            ]:  # idle / released / reserved-but-not-decoding: a dead row (selection = the zero row, everything masked, KV write = park row)
                neg[0, 0, r, :] = NEG
                fill[r, 0] = rm.zero
                continue
            length = p + 1
            cb = length // s.ratio
            done_tok = s.ratio * min(cb, s.topk)
            tail_start = s.ratio * cb
            valid = done_tok + (length - tail_start)
            keep[r, :done_tok] = SENT
            fill[r, :done_tok] = 0
            fill[r, done_tok:valid] = torch.from_numpy(rm.rows(user, tail_start + np.arange(length - tail_start)))
            neg[0, 0, r, cb:] = NEG
        dead = list(range(r0)) + list(range(r0 + nlive, TILE))
        neg[0, 0, dead, :] = NEG  # dead rows: everything masked (their selection is the zero row)
        for r in dead:
            fill[r, 0] = rm.zero  # the one all-zero KV row (see ``host``)
        rows_abs = torch.zeros(TILE, dtype=torch.int64)
        ring_slot = torch.zeros(TILE, dtype=torch.int64)
        starts = torch.full((TILE,), rm.slab_park, dtype=torch.int64)
        pool = np.arange(nl) // rpu
        is_live = (np.arange(nl) < nlive) & act[pool]  # pool lanes: dead / idle pool lanes (P = 0) write their park row
        Pp = P[r0 : r0 + nl].numpy()
        rows_abs[r0 : r0 + nl] = torch.from_numpy(rm.write_rows(pool, Pp, is_live))
        starts[r0 : r0 + nl] = torch.from_numpy(rm.write_rows(pool, Pp & ~31, is_live))
        ring_slot[r0 : r0 + nl] = P[r0 : r0 + nl] % s.ratio
        rowmask = torch.zeros(TILE)
        rowmask[r0 : r0 + nlive] = 1
        p0 = int(P[r0])
        Pr, Pbr = P, Pb  # the rows the RoPE tables are read at
        if rope_shift is not None:
            S = torch.zeros(TILE, dtype=torch.int64)
            S[r0 : r0 + nlive] = torch.as_tensor([int(v) for v in rope_shift], dtype=torch.int64)
            Pr, Pbr = P - S, Pb - S
            if (S < 0).any() or (Pbr < 0).any():
                raise ValueError(
                    f"rope shift must be 0 <= S <= block start of the lane position: S {S[r0 : r0 + nlive].tolist()}, lanes {lane_pos}"
                )
        cos, sin = self.cos[Pr].reshape(1, 1, TILE, -1), self.sin[Pr].reshape(1, 1, TILE, -1)
        cosb, sinb = self.cos[Pbr].reshape(1, 1, TILE, -1), self.sin[Pbr].reshape(1, 1, TILE, -1)

        def col(vec):
            return vec.reshape(1, 1, TILE, 1).bfloat16()

        hit_r = torch.zeros(TILE)
        hit_r[p0 % s.ratio] = 1
        hit_k = torch.zeros(TILE)
        hit_k[p0 % TILE] = 1
        hit_lanes = torch.zeros(1, TILE, TILE, 1)
        hit_lanes[0, :, p0 % TILE, 0] = 1
        return {
            "cos": (cos.contiguous(), bf, ttnn.TILE_LAYOUT),
            "sin": (sin.contiguous(), bf, ttnn.TILE_LAYOUT),
            "cosb": (cosb[:, :, :1].contiguous(), bf, ttnn.TILE_LAYOUT),
            "sinb": (sinb[:, :, :1].contiguous(), bf, ttnn.TILE_LAYOUT),
            "cosb32": (cosb.contiguous(), bf, ttnn.TILE_LAYOUT),
            "sinb32": (sinb.contiguous(), bf, ttnn.TILE_LAYOUT),
            "it_pos": (_u32(P.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "ring_keep": (col(1 - hit_r), bf, ttnn.TILE_LAYOUT),
            "ring_hit": (col(hit_r), bf, ttnn.TILE_LAYOUT),
            "kv_keep": (col(1 - hit_k), bf, ttnn.TILE_LAYOUT),
            "kv_hit": (col(hit_k), bf, ttnn.TILE_LAYOUT),
            "block_idx": (torch.full((s.users,), p0 // s.ratio, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "kv_start": (_u32(torch.tensor([p0 & ~31]).reshape(1, 1, 1, 1)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "neg_mask": (neg.bfloat16(), bf, ttnn.ROW_MAJOR_LAYOUT),
            "keep_bits": (_u32(keep.reshape(1, 1, TILE, -1)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "fill": (_u32(fill.reshape(1, 1, TILE, -1)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "row_mask": (col(rowmask), bf, ttnn.TILE_LAYOUT),
            "mt_start": (_u32(starts.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "mt_row": (_u32(rows_abs.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "ring_slot": (_u32(ring_slot.reshape(1, 1, 1, TILE)), u32, ttnn.ROW_MAJOR_LAYOUT),
            "mt_hit": (hit_lanes.bfloat16(), bf, ttnn.TILE_LAYOUT),
        }


def sparse_kv_format(layout):
    """The ``sparse_sdpa`` KV row format of a pool layout (D-621: the shipped pool is fp8 e4m3; bf16 is the test-side reference)."""
    return ttnn.transformer.SparseKVFormat.FP8_E4M3 if layout.fmt == "e4m3" else ttnn.transformer.SparseKVFormat.BF16


class QsaChipStock:
    """Stock-op QSA decode body. ``steps()`` = ordered ``(name, fn)`` list (fn() runs a handful of programs on ``self.t``);
    ``run()`` executes them all and returns the out-proj partial ``[1,1,32,2048]`` (DRAM, bf16 TILE)."""

    def __init__(
        self,
        dev,
        w,
        s: QsaShape,
        row0: int,
        *,
        wdtype="bf8",
        proj=("pipe3", 32),
        out=("pipe2", 32),
        sdpa_chunk=32,
        sdpa_topk=None,
        fid_sdpa="HiFi4",
        idx_gather="embedding",
        fused=False,
        mask_out=True,
        idx_chunks=(64, 4),
        kv_mode="row",
        idx_fast=True,
        idx_tail=False,
        sel_pipe=False,
        post_tiles=8,
        seg_mask=False,
        mt_live=False,
        rows_per_user=1,
        ksplit=False,
        sink_x=None,
        tail_fuse=False,
        one_index=False,
        pidx=None,
        kv_fmt="bf16",
        nan_flag=None,
        ring_pos=False,
    ):
        self.dev, self.s, self.row0, self.chunk, self.idx_gather = dev, s, row0, sdpa_chunk, idx_gather
        # lane = (user, row): rows_per_user = 2 (MTP k=1) puts a user's rows n, n+1 on the adjacent lanes row0 + 2u, row0 + 2u + 1; ``s.users`` stays the number
        # of USERS (KV regions, index caches, rings, wide-score segments), the chain's lanes (tile rows) are ``self.nl`` = users x rows_per_user
        self.rpu = rows_per_user
        self.nl = s.users * rows_per_user
        qsa_flag.check_rows_per_user(rows_per_user, s.users, TILE)
        if rows_per_user != 1 and not (fused and idx_tail and kv_mode == "row"):
            raise ValueError(
                "rows_per_user > 1 needs the fused chain with idx_tail and kv_mode 'row' (the legacy ring / pool / slab ops are per-user)"
            )
        # indexer program config (k_chunk, head_group_size): (64, 4) = 40.0 us vs 49-52 us for the default (bench_index sweep); None = default
        self.idx_kw = (
            {}
            if idx_chunks is None
            else dict(
                program_config=ttnn.IndexerScoreProgramConfig(
                    q_chunk_size=TILE, k_chunk_size=idx_chunks[0], head_group_size=idx_chunks[1]
                )
            )
        )
        # fused: main's qsa_block programs (selection_row, main_tail, post_attention) for the glue; kv_mode "row" = one 1 KB row write per
        # live lane (qsa_q4.kv_row_stage), "slab" = main's staging tiles + 32-row slab write
        self.fused, self.mask_out, self.kv_mode = fused, mask_out, kv_mode
        self.idx_fast = (
            idx_fast  # fused path: iq head split as a view, ring update as one row-copy program (qsa_q4.ring_write)
        )
        # fused path: main's index_tail (4 query heads + ring / pool / compressed write) as ONE program replaces split, index_q, ring_update, pool_write
        self.idx_tail = idx_tail and fused
        self.seg_mask = (
            seg_mask and fused and idx_tail
        )  # segment_rows applies the length mask (reads it_pos), mask_topk = topk only
        self.post_tiles = (
            post_tiles  # output tiles per core of post_attention (8 = one core per head; 4 / 2 = split kernels)
        )
        self.sel_pipe = sel_pipe and fused  # selection_row_pipe.cpp (rows pipelined per core)
        # main_tail into a PERSISTENT zero-initialised sparse query: only the live lanes' non-zero bytes are written (qsa_q4.main_tail_live)
        self.mt_live = mt_live and fused and kv_mode == "row"
        # tail fusion (default OFF, QWEN4_QSA_TAILFUSE=1): main_tail_live joins the FIRST index_tail4 program (qsa_q4.tails_fused: one program instead of two; the main_tail step
        # becomes a no-op). Only where both fit the compute grid (<= 16 lanes per chip, or 16 pairs per row program); otherwise the two programs stay separate.
        self.tail_fuse = bool(tail_fuse) and fused and idx_tail and self.mt_live
        self.tail_fused_runs = 0  # chain runs whose two tails were merged (tests / harness read it)
        # K1 (default OFF, QWEN4_QSA_ONE_INDEX=1): the MTP index pass is ONE index_tail4 program for all rows of a user (rows_per_user lanes per pair, qsa_q4 K1) instead of
        # one program per row; rows_per_user 1 is unchanged
        self.one_index = bool(one_index) and fused and idx_tail and rows_per_user > 1
        # K2 (default OFF, QWEN4_QSA_INDEX_K2=1; K-D D-713): ONE lane-parallel index program for every lane of the pair, the ring keeps 16 position-keyed snapshot groups per user (``ring_index``), a
        # round's rejected rows need no rollback and the index time is flat in rows_per_user (qsa_wide docstring); rows_per_user 1 is unchanged
        self.ring_pos = bool(ring_pos) and fused and idx_tail and rows_per_user > 1
        if self.ring_pos:
            self.one_index = False
        if (
            rows_per_user > 2 and not self.ring_pos
        ):  # (the flag check passed, but K2 needs the fused chain with the index tail: never fall back to the shared 4-slot ring at rpu >= 3)
            raise ValueError(
                f"rows_per_user {rows_per_user} > 2 runs the K2 index program only: it needs ring_pos=True with fused=True and idx_tail=True (got ring_pos={ring_pos}, fused={fused}, idx_tail={idx_tail})"
            )
        self.index_programs = 0  # index_tail4 launches issued by the chain (tests / harness read it)
        # F-QSA (a) K-split (default OFF, QWEN4_QSA_KSPLIT=1): every lane = k virtual query tokens on 1/k of its selection (ksplit.py); the pool row is 544 wide
        # [V | ones | K], the sparse query [1, 32, lanes * k, 544], sparse_sdpa runs with the sink and v_dim 288, post_attention merges. k = 1 (e.g. 16 users
        # per chip: no gain) = the plain chain.
        self.ks = None
        if ksplit:
            if not (fused and idx_tail and kv_mode == "row" and self.mt_live and seg_mask and post_tiles == 2):
                raise ValueError(
                    "ksplit needs fused + idx_tail + kv_mode 'row' + mt_live + seg_mask + post_tiles=2 (the FAST chain)"
                )
            k = ksp.pick_k(self.nl)
            self.ks = ksp.KSplit(k, self.nl) if k > 1 else None
        self.sink_x = (
            ksp.sink_x() if sink_x is None else float(sink_x)
        )  # per-layer override of QWEN4_QSA_KSPLIT_X (ksplit.choose_sink)
        # P2: every width / offset of the pool row and the sparse query row comes from ``kv_layout`` (bf16: 544 K-split / 512 plain, as before; e4m3: 576 / 512)
        self.layout = kv_layout.KvLayout(kv_fmt, bool(self.ks), s.head_dim)
        kv_pool.check_ready(self.layout, "decode")
        # P2 N1 insertion guard: the optional per-lane NaN flag tensor of the e4m3 decode writer (``kv_pool.nan_flag_create``; one per device, shared by every layer's chain)
        if nan_flag is not None and self.layout.fmt != "e4m3":
            raise ValueError("nan_flag is the e4m3 decode writer's guard; the bf16 writers never emit 0x7F")
        self.nan_flag = nan_flag
        if self.layout.fmt != "bf16" and not (fused and kv_mode == "row"):
            raise ValueError(
                f"the {self.layout.fmt} KV pool needs the fused chain with kv_mode 'row' (the 32-row slab writer and the unfused qsa_block chain are bf16-only)"
            )
        self.kv_cols = self.layout.row_cols
        self.q_cols = self.layout.q_cols  # the sparse query is bf16 and as wide as the pool row in ELEMENTS
        self.sq_buf = (
            ttnn.from_torch(
                torch.zeros(1, 32, self.ks.rows if self.ks else TILE, self.q_cols).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=DRAM,
            )
            if self.mt_live
            else None
        )
        d = w.dims
        assert (d.query_heads, d.kv_heads) == (s.q_heads, s.kv_heads)
        self.topk_w = s.sel_width
        self.t: dict = {}
        self.dbg: dict = {}
        # ---- weights
        wm = torch.cat([w.index_qk.T, w.qg.T, w.k.T, w.v.T], dim=1)  # [2048, 640 + 4096 + 256 + 256]
        assert wm.shape[1] == s.proj_width, wm.shape
        self.proj = Dense(dev, wm.float(), wdtype, int(proj[0][-1]), proj[1])
        self.out = Dense(dev, w.out.T.float(), wdtype, int(out[0][-1]), out[1])
        tile_bf = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)

        def gamma(v):
            return ttnn.from_torch((v.float() + 1.0).reshape(1, 1, 1, -1).bfloat16(), **tile_bf)

        self.g_iq, self.g_ik, self.g_q, self.g_k = (
            gamma(w.index_q_norm),
            gamma(w.index_k_norm),
            gamma(w.q_norm),
            gamma(w.k_norm),
        )
        self.eps = w.eps
        self.index_gate = ttnn.from_torch(
            torch.full((1, 1, TILE, s.idx_heads), s.idx_dim**-0.5).bfloat16(), **tile_bf
        )
        self.zero_half = ttnn.from_torch(torch.zeros(1, s.q_heads, TILE, s.head_dim).bfloat16(), **tile_bf)
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.ckc_idx = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        self.ckc_sdpa = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid_sdpa),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # ---- constant rows of the selection chain
        u32, rm = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
        self.block_offsets = ttnn.from_torch(
            _u32(block_offsets_host(s, row0, self.rpu).reshape(1, 1, TILE, -1)),
            dtype=u32,
            layout=rm,
            device=dev,
            memory_config=DRAM,
        )
        self.sentinel_pad = ttnn.from_torch(
            _u32(torch.full((1, 1, TILE, self.topk_w - s.budget), SENT)),
            dtype=u32,
            layout=rm,
            device=dev,
            memory_config=DRAM,
        )
        # row r (live: lane r-row0) reads segment lane of the wide score row r; dead rows read segment 0
        diag = _u32(torch.tensor([r * s.users + self.seg_of(r) for r in range(TILE)]))
        self.diag_idx = ttnn.from_torch(diag.reshape(1, TILE), dtype=u32, layout=rm, device=dev, memory_config=DRAM)
        self.sentinel_pad1 = ttnn.from_torch(  # selection_row's [1,1,1,32] sentinel columns
            _u32(torch.full((1, 1, 1, self.topk_w - s.budget), SENT)),
            dtype=u32,
            layout=rm,
            device=dev,
            memory_config=DRAM,
        )
        self.slot_zero = ttnn.from_torch(
            _u32(torch.zeros(1, 1, 1, 1)), dtype=u32, layout=rm, device=dev, memory_config=DRAM
        )
        self.users_cfg = ttnn.create_sharded_memory_config(
            (TILE, s.idx_dim),
            ttnn.num_cores_to_corerangeset(s.users, ttnn.CoreCoord(8, -(-s.users // 8)), True),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        # ---- per-step inputs (device tensors refreshed in place)
        self.hidden = ttnn.from_torch(torch.zeros(1, 1, TILE, s.hidden).bfloat16(), **tile_bf)
        self.inp: dict = {}
        # ---- IDX (QWEN4_PAGED_IDX): the index cache is the paged pool ``pidx.alloc_pool``; every refusal here, at build time
        self.pidx = pidx
        if pidx is not None:
            if not (fused and idx_tail and kv_mode == "row" and seg_mask and self.mt_live and s.rm.paged):
                raise ValueError(
                    "the paged index needs the FAST chain on a paged KV pool: fused + idx_tail + kv_mode 'row' + seg_mask + mt_live"
                )
            if self.tail_fuse or self.one_index:
                raise ValueError("the paged index writer (tile_ids) is not wired to TAILFUSE / ONE_INDEX")
            if self.nl > TILE:  # nl == TILE (K=7 64-row path: one full lane tile) needs no pad
                raise ValueError(f"the paged index scorer has {self.nl} lane rows: at most {TILE} lanes (one tile)")
            if (
                self.row0 != 0
            ):  # the S1 output rows [nl,1,1,W] are padded to [1,1,32,W] with lane l at tile row l (f_s1_sel): only the canonical row0 = 0 chain is wired
                raise ValueError(
                    f"the paged index scorer needs the lanes on tile rows 0..{self.nl - 1} (row0 = 0), got row0 = {self.row0}"
                )
            self.s1_width = paged_idx.s1_width(s.block_rows)
            pidx.score_buf(
                dev, self.nl, self.s1_width
            )  # the shared S1 output: allocated here, before any trace capture
        # ---- state
        if s.rm.paged and kv_mode != "row":
            raise ValueError("paged KV needs kv_mode 'row' (the 32-row slab writer addresses a static slab)")
        kv_shape = (
            (1, 1, s.rm.pool.n_pages * PAGE, self.kv_cols) if s.rm.paged else (1, s.users, s.ctx, self.kv_cols)
        )  # paged: one flat pool of the pair
        if self.layout.fmt == "bf16":
            kv0 = torch.zeros(kv_shape).bfloat16()
            if self.ks:
                kv0[
                    ..., s.head_dim : self.layout.k_col
                ] = 1.0  # the constant-1 value columns (the writers never touch them... kv_row_writer_ks rewrites the same 1.0)
                kv0.view(-1, self.kv_cols)[
                    s.rm.zero, s.head_dim : self.layout.k_col
                ] = 0.0  # F-1: the dummy-key row (all-zero, ones too) of the empty virtual rows
            self.kv = ttnn.from_torch(kv0, dtype=ttnn.bfloat16, layout=rm, device=dev, memory_config=DRAM)
        else:  # raw fp8_e4m3 (P2 F1): [1, 1, rows, cols], created and filled block by block (kv_pool: no zeros / full / host image of the pool)
            if kv_shape[0] != 1 or kv_shape[1] != 1:
                kv_shape = (
                    1,
                    1,
                    kv_shape[1] * kv_shape[2],
                    self.kv_cols,
                )  # the static slab as ONE flat tensor [1, 1, users * ctx, cols]
            self.kv = kv_pool.create(dev, self.layout, kv_shape[2], zero_rows=[s.rm.zero] if self.ks else [])
        self.kv_flat = ttnn.experimental.view(self.kv, (1, 1, kv_shape[1] * kv_shape[2], self.kv_cols))
        if self.ks:
            self._init_ksplit(dev, w_scale=s.head_dim**-0.5)
        if pidx is not None:  # paged index: ``idx`` IS the pool [pages, 1, 32, 128]; no flat slab view
            self.idx, self.idx_flat = pidx.alloc_pool(dev), None
        else:
            self.idx = ttnn.from_torch(torch.zeros(s.users, 1, s.block_rows, s.idx_dim).bfloat16(), **tile_bf)
            self.idx_flat = ttnn.experimental.view(self.idx, (1, 1, s.users * s.block_rows, s.idx_dim))
        self.ring = ttnn.from_torch(
            torch.zeros(1, s.users * (qsa_wide.RING_GROUPS if self.ring_pos else 1), TILE, s.idx_dim).bfloat16(),
            **tile_bf,
        )  # ring_pos: group g of user u = index g * users + u (group 0 = the legacy layout)
        self.staging = ttnn.from_torch(
            torch.zeros(1, TILE if fused else s.users, TILE, 2 * s.head_dim).bfloat16(), **tile_bf
        )  # fused: one staging tile set per tile row (lane)

    def _init_ksplit(self, dev, w_scale: float):
        """Constant device tensors of the K-split chain: per-row offsets, the sink, the post_attention merge constants."""
        s, ks, u32, rm = self.s, self.ks, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
        user_of = [lane // self.rpu for lane in range(ks.lanes)]
        offs = ksp.split_offsets(s.ctx, user_of, ks, rm=s.rm)
        self.ks_offsets = ttnn.from_torch(
            _u32(offs.reshape(1, 1, ks.rows, -1)), dtype=u32, layout=rm, device=dev, memory_config=DRAM
        )
        self.sink = ttnn.from_torch(  # [1,1,1,H]: the op multiplies the sink by the softmax scale, so the tensor holds X / scale
            torch.full((1, 1, 1, 32), self.sink_x / w_scale).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=rm,
            device=dev,
            memory_config=DRAM,
        )
        tiles = [*ksp.group_matrices(self.row0, ks), ksp.dead_tile(self.row0, ks)]
        self.ks_consts = ttnn.from_torch(
            torch.cat(tiles, dim=0).reshape(1, 1, -1, TILE).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=DRAM,
        )

    def ksplit_host(self, host: dict) -> dict:
        """The step inputs of ``StepInputs.host`` / ``host_lanes`` for the K-split chain: the selection tables ``keep_bits`` / ``fill`` become the
        [1,1,rows,2048/k+64] tables of the virtual rows (identity when the chain is not K-split). Every lane must be live (the pool has no dead lanes).
        """
        if self.ks is None or getattr(
            host, "ks_ready", False
        ):  # ``host_feed.Ready``: the virtual-row tables were built directly
            return host
        out = dict(host)
        keep, fill = (host[n][0].reshape(TILE, -1).to(torch.int64) for n in ("keep_bits", "fill"))
        kv, fv = ksp.split_tables(keep, fill, self.row0, self.ks, self.s.ctx, zero=self.s.rm.zero)
        for name, t in (("keep_bits", kv), ("fill", fv)):
            out[name] = (_u32(t.reshape(1, 1, self.ks.rows, -1)), host[name][1], host[name][2])
        return out

    def seg_of(self, r: int) -> int:
        """User (= wide-score segment) of tile row r; the rows outside this chip's lanes read segment 0 (dead lanes)."""
        return (r - self.row0) // self.rpu if self.row0 <= r < self.row0 + self.nl else 0

    # ------------------------------------------------------------------ host <-> device
    def ring_index(self, user: int, pos: int) -> int:
        """Index along dim 1 of ``ring`` of the ring tile set of ``user`` AFTER position ``pos`` (K2 ``ring_pos``: snapshot group ``pos & 15``, index group * users + user; otherwise the user's one ring)."""
        return (int(pos) & (qsa_wide.RING_GROUPS - 1)) * self.s.users + int(user) if self.ring_pos else int(user)

    def set_inputs(self, host: dict):
        for name, (t, dt, lay) in self.ksplit_host(host).items():
            h = ttnn.from_torch(t, dtype=dt, layout=lay)
            if name in self.inp:
                ttnn.copy_host_to_device_tensor(h, self.inp[name])
            else:
                self.inp[name] = ttnn.from_torch(t, dtype=dt, layout=lay, device=self.dev, memory_config=DRAM)

    def set_hidden(self, x32: torch.Tensor):
        h = ttnn.from_torch(x32.reshape(1, 1, TILE, -1).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(h, self.hidden)

    def load_history(self, keys, values, raw_blocks):
        """keys/values [U,1,S,D] post-RoPE bf16, raw_blocks [U,S//ratio,Dk] compressed index keys (post norm/RoPE) of the complete blocks."""
        if getattr(self, "pidx", None) is not None:  # (host tests call this unbound on a namespace fake)
            raise NotImplementedError(
                "load_history writes the static index slab; the paged index is written by prefill / decode"
            )
        s = self.s
        hist = keys.shape[2]
        if hist > s.ctx - 1:  # audit 2 F2-2: rows [0, hist) must stay below the all-zero dummy row ctx - 1 of user 0
            raise ValueError(f"history {hist} > ctx - 1 = {s.ctx - 1}: it would overwrite the all-zero dummy row")
        paged = s.rm.paged
        if self.layout.fmt != "bf16":
            return self._load_history_fp8(keys, values, raw_blocks)
        kv = torch.zeros(
            (1, 1, s.rm.pool.n_pages * PAGE, self.kv_cols) if paged else (1, s.users, s.ctx, self.kv_cols),
            dtype=torch.bfloat16,
        )
        if self.ks:
            kv[..., s.head_dim : self.layout.k_col] = 1.0
            kv.view(-1, self.kv_cols)[
                s.rm.zero, s.head_dim : self.layout.k_col
            ] = 0.0  # F-1: the dummy-key row stays all-zero (the model's reset zeroes the ones too)
        rows = ksp.kv_rows(values[:, 0], keys[:, 0]) if self.ks else torch.cat([values[:, 0], keys[:, 0]], dim=-1)
        if paged:  # user u's history goes to its pages (the pair's table must map ``hist`` rows of every user)
            for u in range(s.users):
                kv[0, 0, torch.from_numpy(s.rm.rows(u, np.arange(hist)))] = rows[u]
        else:
            kv[0, :, :hist] = rows
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(kv, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), self.kv)
        self._load_idx(raw_blocks)

    def _load_idx(self, raw_blocks):
        s = self.s
        idx = torch.zeros(s.users, 1, s.block_rows, s.idx_dim, dtype=torch.bfloat16)
        idx[:, 0, : raw_blocks.shape[1]] = raw_blocks
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(idx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.idx)

    def _load_history_fp8(self, keys, values, raw_blocks):
        """The FP8 pool's history: the rows ``[V | ones | K | pad]`` quantized by the byte contract (``kv_quant_ref.quant_row``, the host twin of the device quantizer), written over the user's rows by runs (``kv_pool.write_row_ids``); the pool is NOT rebuilt (the rows of other users and the zero row stay)."""
        s = self.s
        hist = keys.shape[2]
        bits = lambda x: x.bfloat16().contiguous().view(torch.int16).numpy().astype(np.uint16)  # noqa: E731
        for u in range(s.users):
            codes = np.stack(
                [kq.quant_row(bits(values[u, 0, t]), bits(keys[u, 0, t]), bool(self.ks)) for t in range(hist)]
            )
            rows = s.rm.rows(u, np.arange(hist)) if s.rm.paged else u * s.ctx + np.arange(hist)
            kv_pool.write_row_ids(self.dev, self.kv, np.asarray(rows, dtype=np.int64), codes)
        self._load_idx(raw_blocks)

    def check_dummy_row(self, where: str = ""):
        """Audit 2 F2-2: ONE small readback of pool row (user 0, ctx - 1) = the all-zero dummy key / dead-lane row (V 0, ones 0, K 0); raises when it is not zero.
        Outside a trace; call it at the start and the end of a run (a stray writer corrupts every later step silently until ``reset()``).
        """
        s = self.s
        z = s.rm.zero if s.rm.paged else s.ctx - 1  # the zero row of the flat pool (paged) / row ctx - 1 of user 0
        sl = ttnn.slice(self.kv, (0, 0, z, 0), (1, 1, z + 1, self.kv_cols))
        if (
            self.layout.fmt != "bf16"
        ):  # FP8: the BYTES (single-device ``to_torch`` refuses FP8; 0x00 is the only zero, 0x80 = -0.0 is not a pool byte either)
            bad = float(kv_pool.read_bytes(self.dev, sl).any())
        else:
            bad = float(ttnn.to_torch(sl).float().abs().max())
        if bad != 0.0:
            raise AssertionError(f"dummy row (row {z}) is not all zero{' ' + where if where else ''}: absmax {bad}")

    def ks_tripwire(self):
        """K-split merge tripwire (audit 2 F2-1; outside a trace, after ``run()`` with ``"att"`` in ``tap``): reads the sparse_sdpa output back once and raises when the
        margin precondition is visibly violated (``ksplit.tripwire``); returns its dict (finite, dmax, nmax)."""
        att = self.dbg.pop("att")
        r = ksp.tripwire(att[0] if isinstance(att, list) else att)
        if not r["ok"]:
            raise RuntimeError(
                f"K-split merge tripwire: {r} (X = {self.sink_x}): rebuild with K = 1 or raise QWEN4_QSA_KSPLIT_X"
            )
        return r

    # ------------------------------------------------------------------ the chain
    row_order: tuple | None = None  # MTP index passes, None = rows 0 .. rpu - 1 in order; (1, 0) = the WRONG order, only for the ordering mutation sanity (run_mtp_pcc --mutate 1)
    draft: int = 0  # D-69 fix S: draft pass index d (d = 1: pass 2) while ``QsaShard.mixer_draft`` runs the chain: the index pass is ONE query-only index_tail4 (no ring / cache write)
    draft_index_state: bool = (
        False  # mutation sanity ONLY: the draft pass runs the normal row programs (writes real index state)
    )
    tap: (
        tuple
    ) = ()  # names whose value is copied to host (self.dbg) before they are freed (PCC debugging; never in a trace)

    _paged = None
    _paged_frozen = False
    pidx = None  # ``paged_idx.PagedIdx`` (QWEN4_PAGED_IDX: ``idx`` is the paged index pool, ``idx_flat`` None) or None = the static per-lane slab; set by ``__init__`` / ``PagedIdx.attach``

    @property
    def paged(self):
        """``paged_kv.BlockMapTable`` (paged KV: the top-k ids are logical blocks, remapped to physical ones before the selection); None = static slab.  Fixed once ``freeze_paged`` ran (first round)."""
        return self._paged

    @paged.setter
    def paged(self, table):
        if self._paged_frozen:
            raise RuntimeError("paged KV: chain.paged is fixed after the first round / trace capture")
        self._paged = table

    def freeze_paged(self):
        self._paged_frozen = True

    def _selection_row(self, qsa_q4, ids, I):
        """The fused selection of the top-k ``ids`` (K-split or pipelined row kernel).  Paged fold (P5): the ids are LOGICAL blocks and the kernel maps them through the device u32 page table."""
        pt = self._paged.table if self._paged is not None and self._paged.fold else None
        if self.ks:
            return qsa_q4.selection_row_ks(
                ids,
                self.ks_offsets,
                I["keep_bits"],
                I["fill"],
                row0=self.row0,
                ks=self.ks,
                page_table=pt,
                block_rows=self.s.block_rows,
            )
        return qsa_q4.selection_row(
            ids,
            self.sentinel_pad1,
            self.block_offsets,
            I["keep_bits"],
            I["fill"],
            live=(self.row0, self.row0 + self.nl),
            pipelined=self.sel_pipe,
            page_table=pt,
            block_rows=self.s.block_rows,
        )

    def _remap_ids(self, fold_ok=False):
        """Paged KV: the top-k ids are logical blocks.  Gather form (P1): remap them to physical blocks here.  Fold form (P5, ``BlockMapTable.fold``): they stay logical and the selection kernel maps them, which only the
        fused selections (selection_row_pipe / selection_row_ks) can do (``fold_ok``)."""
        if self._paged is None:
            if self.s.rm.paged:  # a paged pool with no block table would select logical ids as physical rows
                raise RuntimeError("paged KV: this chain's pool is paged but it has no block table (PagedKV.attach)")
            return
        if self._paged.fold:
            if not fold_ok:
                raise RuntimeError(
                    "paged fold: this selection cannot map ids through the page table (needs the fused sel_pipe / K-split chain)"
                )
            return
        old = self.t["ids"]
        self.t["ids"] = self._paged.remap(old)
        ttnn.deallocate(old)

    def _pad_lanes(self, r, val):
        """[1,1,nl,W] -> a fresh [1,1,32,W] (the callers free it; ``r`` views a shared persistent buffer, so nl == 32 must copy, not alias)."""
        if self.nl == TILE:
            return ttnn.clone(r, memory_config=DRAM)
        return ttnn.pad(r, [(0, 0), (0, 0), (0, TILE - self.nl), (0, 0)], val, memory_config=DRAM)

    def _free(self, *names):
        for n in names:
            x = self.t.pop(n, None)
            if x is not None:
                if n in self.tap:
                    self.dbg[n] = self._host_all(x) if self.dev.get_num_devices() > 1 else ttnn.to_torch(x)
                if x is not self.sq_buf:  # the persistent sparse query lives as long as the chain
                    ttnn.deallocate(x)

    @staticmethod
    def _host_all(x):
        """Per-device torch tensors of a mesh tensor (a list, one entry per device)."""
        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(x)]

    def probe_margin(self):
        """The merge precondition of the K-split on REAL state (plain chain only, outside a trace, after ``run()`` with ``"sparse"`` in ``tap``): per device the
        [heads, lanes] row-max logits over the lane's selected tokens (``ksplit.row_max_logits``; feed them to ``ksplit.margin_report``).
        """
        if self.ks or self.sq_buf is None:
            raise ValueError(
                "probe_margin needs the plain mt_live chain (the K-split chain has no K=1 selection / query)"
            )
        s = self.s
        many = self.dev.get_num_devices() > 1
        sparse = self.dbg.pop("sparse")
        sq_all, kv_all = self._host_all(self.sq_buf), self._host_all(self.kv)
        out = []
        for d, (sq, kv) in enumerate(zip(sq_all, kv_all)):
            sel = (sparse[d] if many else sparse).reshape(TILE, -1)[self.row0 : self.row0 + self.nl].to(torch.int64)
            q = sq.reshape(32, TILE, -1)[: s.q_heads, self.row0 : self.row0 + self.nl, s.head_dim :]
            out.append(ksp.row_max_logits(q.float(), kv.reshape(-1, kv.shape[-1]), sel, s.head_dim**-0.5))
        return out

    def free_all(self):
        self._free(*list(self.t))

    def steps(self):
        s, T, I = self.s, self.t, self.inp
        rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        qd, hd, idm, ih = s.q_heads * s.head_dim, s.head_dim, s.idx_dim, s.idx_heads
        o_iq, o_ik, o_qg, o_k, o_v = 0, ih * idm, (ih + 1) * idm, (ih + 1) * idm + 2 * qd, (ih + 1) * idm + 2 * qd + hd

        def sl(x, a, b):
            return ttnn.slice(x, (0, 0, 0, a), (1, 1, TILE, b), memory_config=DRAM)

        def proj():
            T["y"] = self.proj(self.hidden)

        def split():
            y = T["y"]
            T["iq"], T["ik"], T["qg"], T["k"], T["v"] = (
                sl(y, o_iq, o_ik),
                sl(y, o_ik, o_qg),
                sl(y, o_qg, o_k),
                sl(y, o_k, o_v),
                sl(y, o_v, o_v + hd),
            )
            self._free("y")

        def users_rows(x, width):
            """[1,1,32,W] rows (users) -> [1,U,1,W] TILE with users on dim 1 (this chip's rows only)."""
            r = ttnn.to_layout(x, rm, memory_config=DRAM)
            r = ttnn.slice(r, (0, 0, self.row0, 0), (1, 1, self.row0 + s.users, width), memory_config=DRAM)
            r = ttnn.reshape(r, (1, s.users, 1, width))
            return ttnn.to_layout(r, tile, memory_config=DRAM)

        def heads_of(x, n, width):
            """[1,1,32,n*width] TILE -> [1,n,32,width] TILE (RM permute)."""
            r = ttnn.to_layout(x, rm, memory_config=DRAM)
            r = ttnn.reshape(r, (1, TILE, n, width))
            r = ttnn.permute(r, (0, 2, 1, 3), memory_config=DRAM)
            return ttnn.to_layout(r, tile, memory_config=DRAM)

        def index_q():
            T["iq4"] = heads_of(T["iq"], ih, idm)
            n = ttnn.rms_norm(
                T["iq4"], epsilon=self.eps, weight=self.g_iq, memory_config=DRAM, compute_kernel_config=self.ckc
            )
            T["iqr"] = _rope(n, I["cos"], I["sin"], ih, s.rope)
            self._free("iq", "iq4")
            ttnn.deallocate(n)

        def ring_update():
            T["ik_u"] = users_rows(T["ik"], idm)
            kept = ttnn.multiply(self.ring, I["ring_keep"], memory_config=DRAM)
            placed = ttnn.multiply(T["ik_u"], I["ring_hit"], memory_config=DRAM)
            ttnn.add(kept, placed, output_tensor=self.ring, fast_and_approximate_mode=False)
            for x in (kept, placed):
                ttnn.deallocate(x)
            self._free("ik", "ik_u")

        def pool_write():
            pooled = ttnn.sum(
                self.ring, dim=2, keepdim=True, memory_config=DRAM, compute_kernel_config=self.ckc, scalar=1.0 / s.ratio
            )
            n = ttnn.rms_norm(
                pooled, epsilon=self.eps, weight=self.g_ik, memory_config=DRAM, compute_kernel_config=self.ckc
            )
            r = _rope(n, I["cosb"], I["sinb"], s.users, s.rope)
            sh = ttnn.to_memory_config(r, self.users_cfg)
            ttnn.experimental.paged_update_cache(self.idx, sh, update_idxs_tensor=I["block_idx"])
            for x in (pooled, n, r, sh):
                ttnn.deallocate(x)

        def score():
            T["scores"] = ttnn.experimental.indexer_score_dsa(
                T["iqr"],
                self.idx_flat,
                self.index_gate,
                chunk_start_idx=s.users * s.block_rows - TILE,
                compute_kernel_config=self.ckc_idx,
                seq_shard_axes=[0],
                **self.idx_kw,
            )
            self._free("iqr")

        def gather_diag():
            sc = ttnn.reshape(T["scores"], (TILE * s.users, s.block_rows))
            e = ttnn.embedding(self.diag_idx, sc, layout=rm, memory_config=DRAM)
            T["sel"] = ttnn.reshape(e, (1, 1, TILE, s.block_rows))
            self._free("scores")

        def mask_topk():
            if self.pidx is not None:  # IDX: the one top-k seam (the scorer masked the columns >= valid_rows with NEG)
                if (
                    paged_idx.v2_enabled()
                ):  # TK2: [nl, 1, 1, 512] ids per lane -> [1, 1, 32, 512] (dead rows: zeros, never read)
                    ids = paged_idx.topk(
                        T["sel"],
                        s.topk,
                        tier="tk2",
                        tk2=self.pidx.tk2(self.dev, self.nl, self.s1_width),
                        valid=I["valid_rows"],
                    )
                    r = ttnn.reshape(ids, (1, 1, self.nl, s.topk))
                    T["ids"] = self._pad_lanes(r, 0)
                    T.pop("sel", None)  # the shared score buffer: never freed
                    return
                T["ids"] = paged_idx.topk(T["sel"], s.topk)
                self._free("sel")
                return
            if self.seg_mask:  # the length mask was applied by segment_rows
                T["ids"] = ttnn.experimental.topk_large_indices(T["sel"], k=s.topk)
                self._free("sel")
                return
            m = ttnn.add(T["sel"], I["neg_mask"], memory_config=DRAM, fast_and_approximate_mode=False)
            T["ids"] = ttnn.experimental.topk_large_indices(m, k=s.topk)
            ttnn.deallocate(m)
            self._free("sel")

        def select_row():
            self._remap_ids()
            ids = T["ids"]
            starts = ttnn.bitwise_left_shift(ids, 2, memory_config=DRAM)
            rep = ttnn.repeat_interleave(starts, repeats=s.ratio, dim=3, memory_config=DRAM)
            exp = ttnn.add(rep, self.block_offsets, memory_config=DRAM)
            tmpl = ttnn.concat([exp, self.sentinel_pad], dim=3, memory_config=DRAM)
            kept = ttnn.bitwise_and(tmpl, I["keep_bits"], memory_config=DRAM)
            T["sparse"] = ttnn.bitwise_or(kept, I["fill"], memory_config=DRAM)
            for x in (starts, rep, exp, tmpl, kept):
                ttnn.deallocate(x)
            self._free("ids")

        def qg_split():
            r = ttnn.to_layout(T["qg"], rm, memory_config=DRAM)
            g = ttnn.reshape(r, (1, TILE, s.q_heads, 2 * hd))
            q = ttnn.slice(g, (0, 0, 0, 0), (1, TILE, s.q_heads, hd), memory_config=DRAM)
            gt = ttnn.slice(g, (0, 0, 0, hd), (1, TILE, s.q_heads, 2 * hd), memory_config=DRAM)
            q = ttnn.permute(q, (0, 2, 1, 3), memory_config=DRAM)
            T["q8"] = ttnn.to_layout(q, tile, memory_config=DRAM)
            gt = ttnn.reshape(gt, (1, 1, TILE, qd))
            T["gate"] = ttnn.to_layout(gt, tile, memory_config=DRAM)
            ttnn.deallocate(r)
            ttnn.deallocate(q)
            self._free("qg")

        def q_norm_rope():
            n = ttnn.rms_norm(
                T["q8"], epsilon=self.eps, weight=self.g_q, memory_config=DRAM, compute_kernel_config=self.ckc
            )
            T["q8r"] = _rope(n, I["cos"], I["sin"], s.q_heads, s.rope)
            ttnn.deallocate(n)
            self._free("q8")

        def k_norm_rope():
            n = ttnn.rms_norm(
                T["k"], epsilon=self.eps, weight=self.g_k, memory_config=DRAM, compute_kernel_config=self.ckc
            )
            T["kr"] = _rope(n, I["cos"], I["sin"], 1, s.rope)
            ttnn.deallocate(n)
            self._free("k")

        def kv_write():
            packed = ttnn.concat([T["v"], T["kr"]], dim=3, memory_config=DRAM)
            pu = users_rows(packed, 2 * hd)
            kept = ttnn.multiply(self.staging, I["kv_keep"], memory_config=DRAM)
            placed = ttnn.multiply(pu, I["kv_hit"], memory_config=DRAM)
            ttnn.add(kept, placed, output_tensor=self.staging, fast_and_approximate_mode=False)
            st = ttnn.to_layout(self.staging, rm, memory_config=DRAM)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                self.kv, st, self.slot_zero, I["kv_start"], 0, 1, 0
            )
            for x in (packed, pu, kept, placed, st):
                ttnn.deallocate(x)
            self._free("v", "kr")

        def sparse_q():
            c = ttnn.concat([self.zero_half, T["q8r"]], dim=3, memory_config=DRAM)
            r = ttnn.to_layout(c, rm, memory_config=DRAM)
            T["sq"] = ttnn.pad(r, [(0, 0), (0, TILE - s.q_heads), (0, 0), (0, 0)], 0.0, memory_config=DRAM)
            ttnn.deallocate(c)
            ttnn.deallocate(r)
            self._free("q8r")

        def sdpa():
            if (
                self.ks
            ):  # K virtual tokens per lane: the sink makes the output the numerator x exp(-X), the ones columns return the denominator
                T["att"] = ttnn.transformer.sparse_sdpa(
                    T["sq"],
                    self.kv_flat,
                    T["sparse"],
                    ksp.V_DIM,
                    kv_format=sparse_kv_format(self.layout),
                    scale=hd**-0.5,
                    k_chunk_size=self.ks.chunk,
                    compute_kernel_config=self.ckc_sdpa,
                    attention_sink=self.sink,
                )
                self._free("sq", "sparse")
                return
            T["att"] = ttnn.transformer.sparse_sdpa(
                T["sq"],
                self.kv_flat,
                T["sparse"],
                hd,
                kv_format=sparse_kv_format(self.layout),
                scale=hd**-0.5,
                k_chunk_size=self.chunk,
                compute_kernel_config=self.ckc_sdpa,
            )
            self._free("sq", "sparse")

        def post():
            a = ttnn.slice(T["att"], (0, 0, 0, 0), (1, s.q_heads, TILE, hd), memory_config=DRAM)
            a = ttnn.permute(a, (0, 2, 1, 3), memory_config=DRAM)  # [1,32,8,256]
            a = ttnn.reshape(a, (1, 1, TILE, qd))
            at = ttnn.to_layout(a, tile, memory_config=DRAM)
            g = ttnn.sigmoid(T["gate"], memory_config=DRAM)
            T["flat"] = ttnn.multiply(at, g, memory_config=DRAM)
            for x in (at, g):
                ttnn.deallocate(x)
            self._free("att", "gate")

        def out_proj():
            p = self.out(T["flat"])
            T["out"] = ttnn.multiply(p, I["row_mask"], memory_config=DRAM)
            ttnn.deallocate(p)
            self._free("flat")

        if self.fused:
            from types import SimpleNamespace

            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # also re-points qsa_block to 8 heads

            f_qg, f_k, f_v = (
                o_qg // TILE,
                o_k // TILE,
                o_v // TILE,
            )  # first tile of each window of the merged projection

            def f_split():  # only the two index windows are sliced; qg / k / v are read in place by main_tail / post_attention
                y = T["y"]
                T["iq"] = sl(y, o_iq, o_ik)  # the raw-key window is read in place by ring_write

            def f_index_q():  # the iq slice is [1,1,32,4*128] TILE; head h = tiles 4h..4h+3 = the same pages as [1,4,32,128] TILE, so the head split is a view
                T["iq4"] = ttnn.experimental.view(T["iq"], (1, ih, TILE, idm))
                n = ttnn.rms_norm(
                    T["iq4"], epsilon=self.eps, weight=self.g_iq, memory_config=DRAM, compute_kernel_config=self.ckc
                )
                T["iqr"] = _rope(n, I["cos"], I["sin"], ih, s.rope)
                T["iq4"] = None
                self._free("iq")
                ttnn.deallocate(n)

            def main_live_call():  # main_tail_live's arguments (kv_mode "row", mt_live): shared by the main_tail step and the fused tails
                stage = qsa_q4.kv_row_stage(
                    T["y"],
                    I["mt_row"],
                    self.kv_flat,
                    lanes=range(self.row0, self.row0 + self.nl),
                    v_first=f_v,
                    ks=self.ks is not None,
                    fmt=self.layout.fmt,
                    nan_flag=self.nan_flag,
                )
                return (T["y"], T["y"], T["y"], self.g_q, self.g_k, I["cos"], I["sin"], self.sq_buf), dict(
                    live=(self.row0, self.row0 + self.nl),
                    kv_stage=stage,
                    eps=self.eps,
                    qg_first=f_qg,
                    k_first=f_k,
                    v_first=f_v,
                    ks=self.ks,
                    q_cols=self.q_cols,
                )

            def f_index_tail():
                pos = SimpleNamespace(kv_block_start=I["it_pos"], kv_row_hit=I["mt_hit"])
                args = (
                    T["y"],
                    pos,
                    self.g_iq,
                    self.g_ik,
                    I["cos"],
                    I["sin"],
                    I["cosb32"],
                    I["sinb32"],
                    self.ring,
                    self.idx,
                )
                kw = dict(eps=self.eps, index_q_first=o_iq // TILE, index_k_first=o_ik // TILE)
                if (
                    self.pidx is not None
                ):  # IDX: each lane writes its block row into the tile (page) of the host-fed ``it_tile``
                    kw["tile_ids"] = I["it_tile"]
                fuse = self.tail_fuse

                def launch(lanes, *, user_of=None, query=True, heads=ih, rpu=1, ring_pos=False):
                    nonlocal fuse
                    rp_kw = (
                        dict(ring_pos=True) if ring_pos else {}
                    )  # only the K2 launch names the keyword: the other launches are unchanged
                    self.index_programs += 1
                    if fuse and qsa_q4.tails_fit(self.dev, self.nl, qsa_q4.index_pairs(len(lanes), heads, query)):
                        fuse = False  # main_tail joins the first index program only
                        out, _ = qsa_q4.tails_fused(
                            args,
                            dict(
                                lanes=lanes, user_of=user_of, heads=heads, query=query, rows_per_user=rpu, **rp_kw, **kw
                            ),
                            *main_live_call(),
                        )
                        T["sq"] = self.sq_buf
                        self.tail_fused_runs += 1
                        return out
                    return qsa_q4.index_tail4(
                        *args, lanes=lanes, user_of=user_of, heads=heads, query=query, rows_per_user=rpu, **rp_kw, **kw
                    )

                if (
                    self.draft and not self.draft_index_state
                ):  # fix S: query only, pass 1's ring / compressed index rows stay as they are
                    T["iqr"] = launch(())
                    return
                if self.rpu == 1:
                    T["iqr"] = launch(range(self.row0, self.row0 + s.users))
                    return
                if (
                    self.ring_pos
                ):  # K2: every lane of every user in ONE program, one core pair per lane (the plain 16-lane program shape)
                    T["iqr"] = launch(
                        [self.row0 + k for k in range(self.nl)],
                        user_of=[k // self.rpu for k in range(self.nl)],
                        query=True,
                        ring_pos=True,
                    )
                    return
                # MTP: a user's rows share its ring / compressed cache, so they run in rpu programs (row 0 lanes with the index query, then row 1, 2, 3
                # lanes): row r completes its block before row r + 1's key enters the ring, row r + 1 pools a ring that holds row r's key (block edge: up to
                # 2 blocks per round at ratio 4)
                users = range(s.users)
                if self.one_index and not self.row_order:  # K1: one program, the pair of user u runs its rows in order
                    T["iqr"] = launch(
                        [self.row0 + self.rpu * u for u in users], user_of=users, query=True, rpu=self.rpu
                    )
                    return
                for row in self.row_order or range(self.rpu):
                    lanes = [self.row0 + self.rpu * u + row for u in users]
                    out = launch(lanes, user_of=users, query=row == 0)
                    if row == 0:
                        T["iqr"] = out
                    else:
                        ttnn.deallocate(out)  # the row-1 program has no query: dummy output

            def f_ring_update():
                qsa_q4.ring_write(
                    T["y"],
                    I["ring_slot"],
                    self.ring,
                    lanes=range(self.row0, self.row0 + self.nl),
                    first_tile=o_ik // TILE,
                )

            def f_gather_diag():  # row r's own-user segment of the wide score row (live row r -> its user; dead rows: segment 0)
                segs = [self.seg_of(r) for r in range(TILE)]
                T["sel"] = qsa_q4.segment_rows(
                    T["scores"], segs, s.block_rows, positions=I["it_pos"] if self.seg_mask else None
                )
                self._free("scores")

            def f_select_row():
                self._remap_ids(fold_ok=True)
                T["sparse"] = self._selection_row(qsa_q4, T["ids"], I)
                self._free("ids")

            def f_s1_score():  # IDX: S1 (v1) over the lanes' pages, logical column order, WITHOUT the live bound (a stock top-k over the full row would pick stale columns)
                from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4 import score_rows

                if (
                    self.rpu > 1
                    and self.nl % self.rpu == 0
                    and paged_idx.v2_enabled()
                    and score_rows.score_rows_enabled()
                ):
                    # K-H D-759 (QWEN4_QSA_SCORE_ROWS, default off): ONE pass over each user's keys scores its rpu rows (the table rows of a user are identical: ``PagedIdx.table_rows``)
                    T["scores"] = score_rows.index_score_rows_paged(
                        T["iqr"],
                        self.index_gate,
                        self.idx,
                        self.pidx.table.table,
                        I["valid_rows"],
                        self.pidx.score_buf(self.dev, self.nl, self.s1_width),
                        users=self.nl // self.rpu,
                        rows=self.rpu,
                        row0=self.row0,
                        segments=1,
                    )
                    self._free("iqr")
                    return
                T["scores"] = qsa_q4.index_score_paged(
                    T["iqr"],
                    self.index_gate,
                    self.idx,
                    self.pidx.table.table,
                    I["valid_rows"],
                    self.pidx.score_buf(self.dev, self.nl, self.s1_width),
                    lanes=self.nl,
                    row0=self.row0,
                    segments=1,
                    lane_bound=paged_idx.v2_enabled(),  # S1.v2: every lane scored over its OWN live chunks (TK2 clamps its read to the same bound)
                )
                self._free("iqr")

            def f_s1_sel():  # [nl, 1, 1, W] (the shared persistent score buffer: never freed here) -> [1, 1, 32, W], the rows of the stock top-k (dead rows: zeros, their ids are never read)
                if paged_idx.v2_enabled():  # TK2 takes the [nl, 1, 1, W] rows as they are
                    T["sel"] = T.pop("scores")
                    return
                r = ttnn.reshape(T.pop("scores"), (1, 1, self.nl, self.s1_width))
                T["sel"] = self._pad_lanes(r, 0.0)

            def f_main_tail():
                if self.kv_mode == "row":
                    if self.mt_live:
                        if self.tail_fuse and "sq" in T:  # the index_tail step ran main_tail_live in its program
                            return
                        a, kw = main_live_call()
                        qsa_q4.main_tail_live(*a, **kw)
                        T["sq"] = self.sq_buf  # generic_op's return value may be a new Python object on the same buffer
                        return
                    stage = qsa_q4.kv_row_stage(
                        T["y"],
                        I["mt_row"],
                        self.kv_flat,
                        lanes=range(self.row0, self.row0 + self.nl),
                        v_first=f_v,
                        ks=self.ks is not None,
                        fmt=self.layout.fmt,
                        nan_flag=self.nan_flag,
                    )
                    T["sq"] = qsa_q4.main_tail(
                        T["y"],
                        T["y"],
                        T["y"],
                        None,
                        self.g_q,
                        self.g_k,
                        I["cos"],
                        I["sin"],
                        None,
                        None,
                        eps=self.eps,
                        qg_first=f_qg,
                        k_first=f_k,
                        v_first=f_v,
                        kv_stage=stage,
                    )
                    return
                pos = SimpleNamespace(kv_block_start=I["mt_start"], kv_row_hit=I["mt_hit"])
                T["sq"] = qsa_q4.main_tail(
                    T["y"],
                    T["y"],
                    T["y"],
                    pos,
                    self.g_q,
                    self.g_k,
                    I["cos"],
                    I["sin"],
                    self.staging,
                    self.kv_flat,
                    lane_rows=0,
                    eps=self.eps,
                    qg_first=f_qg,
                    k_first=f_k,
                    v_first=f_v,
                )

            def f_post():
                if self.ks:
                    T["flat"] = qsa_q4.post_attention_ks(T["att"], T["y"], self.ks_consts, ks=self.ks, qg_first=f_qg)
                else:
                    T["flat"] = qsa_q4.post_attention(T["att"], T["y"], qg_first=f_qg, tiles=self.post_tiles)
                self._free("att", "y")

            def f_out_proj():
                p = self.out(T["flat"])
                if self.mask_out:
                    T["out"] = ttnn.multiply(p, I["row_mask"], memory_config=DRAM)
                    ttnn.deallocate(p)
                else:
                    T["out"] = p
                self._free("flat")

            if self.idx_tail:
                index_steps = [("index_tail", f_index_tail)]
            else:
                index_steps = [
                    ("split", f_split),
                    ("index_q", f_index_q if self.idx_fast else index_q),
                    ("ring_update", f_ring_update if self.idx_fast else ring_update),
                    ("pool_write", pool_write),
                ]
            score_steps = [("score", score), ("gather_diag", f_gather_diag if self.idx_fast else gather_diag)]
            if self.pidx is not None:
                score_steps = [("score", f_s1_score), ("gather_diag", f_s1_sel)]
            return [
                ("proj", proj),
                *index_steps,
                *score_steps,
                ("mask_topk", mask_topk),
                ("select_row", f_select_row),
                ("main_tail", f_main_tail),
                ("sdpa", sdpa),
                ("post", f_post),
                ("out_proj", f_out_proj),
            ]

        return [
            ("proj", proj),
            ("split", split),
            ("index_q", index_q),
            ("ring_update", ring_update),
            ("pool_write", pool_write),
            ("score", score),
            ("gather_diag", gather_diag),
            ("mask_topk", mask_topk),
            ("select_row", select_row),
            ("qg_split", qg_split),
            ("q_norm_rope", q_norm_rope),
            ("k_norm_rope", k_norm_rope),
            ("kv_write", kv_write),
            ("sparse_q", sparse_q),
            ("sdpa", sdpa),
            ("post", post),
            ("out_proj", out_proj),
        ]

    def run(self):
        for _, fn in self.steps():
            fn()
        out = self.t.pop("out")
        self.free_all()
        return out

    def close(self):
        self.free_all()
        for x in (
            self.kv_flat,
            self.kv,
            *(() if self.idx_flat is None else (self.idx_flat,)),
            self.idx,
            self.ring,
            self.staging,
            self.hidden,
            *self.inp.values(),
            *((self.ks_offsets, self.sink, self.ks_consts) if self.ks else ()),
        ):
            ttnn.deallocate(x)
