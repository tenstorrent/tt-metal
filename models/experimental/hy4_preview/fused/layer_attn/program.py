# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The attention half of a Hy4-preview decoder layer for 8 token rows on the 8x4 mesh (PLAN.md has the plan, the
cores, the L1 arena and the wait graph; this builds it). Two programs under one trace:

    P1   root chip, 16 site cores   iHC pass (fused/ihc_site): post of the sublayer before (optional) + pre, the
                                    input RMSNorm on the same cores, x [8, 6144] BF16 (normalised) to the sender
         X1                         the root's sender -> every chip's pre hub (fused/layer_common/transport.py)
         every chip, pre group      fused/projections pre units: q_a's 2 tiles and their lane sums, the pool tile,
                                    the gate of the chip's 2 heads (kept on the chip for P2)
         Xa                         q_a tiles -> every chip's query hub x buffer; statistic tile -> its lane landing
         every chip, query group    the chips' lane sums added (Float32), then fused/projections query units: the
                                    absorbed queries of the chip's 2 heads, [2, 8 users, 576] BF16
         X3                         -> the landing core of the chip's head group on every chip
    P2   every chip, attention      fused/sparse_mla with LayerIo: every attention core assembles its query pages
                                    from its head group's landing, the rows come from DRAM by id, the final partial
                                    (O, max, sum) per (user, head group) stays at a fixed address
         X4                         column stage: the coordinator pulls the 8 users' partials of one head group into
                                    one of two staging slots, the sender sends them to the chip of that mesh row in
                                    the chip's column; a merge core per user merges what lands in arrival order; row
                                    stage: the column results of the 4 chips of a row; sink and division; the rows of
                                    the chip's 2 heads -> the post hub
         every chip, post group     fused/projections post units: value side of kv_b, gate, o_proj partial
         X5                         the transport's reduce to the root; F lands on the root's site cores

State (2026-11-20): both programs run on all 32 chips on the board, every multi-chip rung after a parse-only run of
its senders (tests/test_p1.py, test_p2.py), and together with checkpoint weights of layers 0 to 5 (tests/
test_layer.py): F against HF's attn_out PCC 0.9988 to 0.9999. PLAN.md section 12 has the numbers and the logs.
Not built: the latent append on the owner chips (the host writes the new token's row), the full-indexer layer (scan,
X2, cut: the selection table comes from the host), the post-mix of this half's F (the next program's leading pass).

Pieces, used through their interfaces:
  fused/projections  one ProjProgram per group for the whole mesh (cores=, hub=, rect=, hub_buffers=, weights=): its
                     units and hub in one rectangle of cores, its hub buffers ranges of this piece's arena, its
                     weight stream one mesh tensor with a shard per chip, the gate units their own done group. Its
                     hub kernel is replaced by a wrapper that includes proj_hub.cpp. Every chip gets a pool unit
                     (zero weights where the chip has no pool column), so the 32 programs differ in runtime
                     arguments only.
  fused/ihc_site     IhcSite.program(norm_out=...) on the root, as fused/layer_mlp has it.
  fused/collective   its sender kernel through layer_common.sender (explicit ops).

Precision: the iHC pass and the norm are fp32 (SFPU); x travels as BF16; the projections' matmuls are what
``fidelity`` says ("custom_mm": LoFi, the board-proven default of fused/projections; "recommended": hifi_mm at the
schedule that takes the operands whole) on BFP8 weights (layout.stored); the lane sums are Float32.
"""

from __future__ import annotations

import contextlib
import os
import dataclasses

from pathlib import Path

import numpy as np
import torch

import ttnn
from models.experimental.hy4_preview.fused.collective import collective as cl
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite, NormOut, SiteRef, View
from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_common.sender import Sender, mesh_branches, unicast
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import program as P
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL
from models.experimental.hy4_preview.fused.sparse_mla.op import LayerIo, SparseMla
from models.experimental.hy4_preview.reference.ihc import IHCConfig

KERNEL_DIR = Path(__file__).parent / "kernels"
HIDDEN = L.HIDDEN
ROW_TILE = P.ROW_TILE  # bytes of an [8, 32] BF16 tile
PAYLOAD = 2 * L.ROWS * HIDDEN  # x [8, 6144] BF16
CHIPS = L.CHIPS

# ---- cores (PLAN.md section 3) -------------------------------------------------------------------------------------
SENDER = (6, 8)
# the chip's SECOND sender core (AttnLayer(link2=True) / HY4_LINK2=1; the lead's rule of 2026-11-27: the collective's
# sender kernel unchanged, on the fabric's link 1 only, the first sender on link 0 only): a core of the post
# rectangle that no unit, hub or sender of P2 uses ((5, 9): the MoE hub's core in the MLP program; (6, 9), the other
# spare core of the rectangle, holds the model's canary in P2); in P2 it runs the sender and a second X4
# coordinator, with its staging in its arena copy (no new L1 tensor): A_S2_COL, A_S2_ROW below
SENDER2 = (5, 9)
REDUCE = [(6, 4), (6, 5), (6, 6), (6, 7)]
PRE_RECT, PRE_HUB = ((0, 0), (3, 3)), (3, 3)
QUERY_RECT, QUERY_HUB = ((7, 0), (10, 3)), (10, 3)
MERGE = [(5, y) for y in range(8)]  # merge core of user y; landing core of query group y (P2 reads it)
SITE = dict(num_cores=16, origin=(5, 0), per_row=2, cb_base=32)
# 16 token rows (PLAN.md section 19.15): the root's site is two sites side by side, one per row block of 8; the
# second one's cores (free in P1; sparse_mla's in P2, which uses the first tiles of their arena copies only) and
# its rows as ranges of the arena on them
SITE2 = dict(num_cores=16, origin=(0, 4), per_row=4, cb_base=32)
POST_RECT, POST_HUB = ((0, 8), (11, 9)), (5, 8)
POST_CORES = [(x, y) for y in (8, 9) for x in (0, 1, 2, 3, 4, 7, 8, 9, 10, 11)]  # 4 value units, 16 o_proj units
POST_O_CT = 12

# ---- the arena: one L1 tensor over the grid, each core uses its copy for its role (PLAN.md section 4) --------------
ARENA_BYTES = 307_200
# sender core
A_STAGING = 0  # the transport's staging (X1 on the root in P1, X5 in P2)
A_XA = 98_304  # q_a 2 tiles | pool tile | - | the statistic tile at + 2048, the first quarter of a zero Float32 page
A_X3 = 106_496  # the absorbed queries, 36 tiles
# reduce cores
A_LANDING1, A_LANDING2 = 0, 98_304
# pre hub
A_PRE_X, A_PRE_OUT, A_PRE_STAT, A_PRE_META, A_PRE_STATUS = 0, 99_328, 111_104, 112_128, 113_664
# query hub
A_Q_X, A_Q_OUT, A_Q_META, A_Q_STATUS, A_Q_LANES = 0, 33_792, 52_224, 53_760, 55_168
# merge cores
A_M_QUERY = 0  # 4 chips x 36 tiles: the absorbed queries of the head group, [chip][head][tile]
A_M_COL, A_M_ROW = 73_728, 143_360  # one source's 8 partials each: the column partner's, the row partner's
# sender core in P2: two column staging slots and the row staging behind the transport's staging
A_COL, A_ROW_STAGE = 98_304, 237_568
# site cores of the root (P2's merge and reduce cores), from an MLP program to the end of the next P1's site: the
# next attention site's data (AttnLayer(site_chain=True)); P1 lands queries below it on the merge cores
A_CHAIN = 73_728
# post hub
A_POST_X, A_POST_OUT, A_POST_META, A_POST_STATUS = 0, 24_576, 122_880, 124_416
# attention cores: the final partial of (user = S-block, head group), [max / sum tile | 16 O tiles]
A_ATT_FINAL = 0
# reader cores (8-row layout; no other role there): the K relay of a two-converter S-block, 147,456 B (sparse_mla
# kernels/sm_mcast.cpp SM_K_RELAY)
A_K_RELAY = 32_768
PART = 17 * ROW_TILE  # 8,704
GROUP_BYTES = L.ROWS * PART  # 69,632: the 8 users' partials of one head group
# the second sender core (SENDER2 = the MoE hub's core) in P2: two column staging slots and the row staging of 4
# users (link2 >= 2). What else the model keeps in that core's arena copy, and when:
#   [0, 98,304)         the MoE hub's x: written by the MLP program's (and the HEAD's) broadcast; the draft form's
#                       block input reads it in the programs right behind a HEAD (no P2 between): scratch in P2
#   [98,304, 196,608)   the MoE hub's output (and the block input's partial, hidden -> gather: adjacent programs);
#                       [98,304, 226,368) the HEAD's logits and lists (inside the HEAD): scratch in P2
#   [229,376, 230,720)  the draft form's block-input status words (mtp/block_input.py status_offset): they must be
#                       AT REST between programs: nothing of P2 may lie over them
# So: slot 0 and the row staging over the hub's output range, slot 1 at the end of the arena (free in every form);
# [202,752, 237,568) is left alone. (Until 2026-11-27 the slots were [167,936, 307,200): slot 0 lay over the draft
# form's status words.)
A_S2_COL = (98_304, 237_568)
A_S2_ROW = A_S2_COL[0] + GROUP_BYTES  # 167,936 .. 202,752
# link2 >= 3: the second half of X5's parts (2 x 24,576 B; fused/layer_common Transport.set_plane2) at the head of
# the hub's x range: the MLP program's broadcast (and a HEAD's) writes x after P2 and before anything reads it
A_S2_X5 = 0
# link2 >= 5: the second half of X3 (the chip's absorbed queries, 9,216 B) in P1, behind it in the same range
A_S2_X3 = 49_152
A_S2_FREE = (A_S2_ROW + GROUP_BYTES // 2, A_S2_COL[1])  # what the second sender core's P2 never writes above its slot 0
assert A_S2_COL[1] + GROUP_BYTES == ARENA_BYTES and A_S2_FREE[0] <= A_S2_FREE[1]
NONE = 0xFFFF
# Xa as ONE sender op a chip (AttnLayer(xa1=True) / HY4_P1_XA1=1; kernels/attn_xa_fan.cpp): on the query hub core,
# above the folded lane landing (8 pages), a slot a chip for its whole Xa payload and a 64-byte counter cell a chip
# (word 0 the arrival count, words 4..7 of chip 0's cell the fan-out's stamps, word 12 the sender's status). The core
# is an attention core in P2, which keeps only its final partial at the arena's head.
A_XA1_SLOTS, A_XA1_CNT = 90_112, 253_952
XA1_SHARED, XA1_FULL = 3072, 5120  # [q_a 1024 | pool 512 | - 512 | statistic 1024] (| the 4 index-query tiles 2048)
XA1_IDX_TILE = 6  # where the index-query tiles sit in Xa's staging then (XA_IDX_TILE = 12 in the default form)
assert A_Q_LANES + (CHIPS // 4) * 4096 <= A_XA1_SLOTS and A_XA1_SLOTS + CHIPS * XA1_FULL <= A_XA1_CNT
assert A_XA1_CNT + CHIPS * 64 <= ARENA_BYTES
ST_XA1 = 0xE2 << 24  # the fan-out's status code (attn_xa_fan.cpp)
# Xa's payload computed on the root's mesh row (AttnLayer(qa_row=True) / HY4_P1_QA_ROW=1; with xa1): the chip of the
# root's row in mesh column c runs the pre units of the 8 chips of that column (q_a and its statistic tile, the pool
# tile, on full layers the index-query units) beside its own gate units, in a pre rectangle grown over cores that
# idle in P1 (the sparse attention's, the scan's, the post group's and the MoE's are other programs' cores), and
# hands ONE op of 8 slots in Xa's slot layout; the other 28 chips keep their gate units and hand nothing.
# The hub's 8 slots, as its units write them: a range of the pre hub core's arena copy behind its arm cell (scratch
# in P1 as everywhere: P2 keeps only its final partial at the arena's head on this core). The sender's staging of
# the op: behind X3's staging (P2's staging slots and the MLP half's stage-2 landing are other programs' scratch).
# (the shared group's rectangle is 4 wide: on one chip the hub's release leaves 4.2 us after its start in
# (0, 0) .. (3, 6) against 5.4 in (0, 0) .. (4, 4) and 3.4 in today's (0, 0) .. (3, 3); the launch is the same)
PRE_ROW_RECT_SHARED, PRE_ROW_RECT_FULL = ((0, 0), (3, 6)), ((0, 0), (4, 9))
# (HY4_P1_QA_ROW_RECT=x0,y0,x1,y1: another rectangle for the shared layers' row group)
if os.environ.get("HY4_P1_QA_ROW_RECT"):
    _r = [int(v) for v in os.environ["HY4_P1_QA_ROW_RECT"].split(",")]
    PRE_ROW_RECT_SHARED = ((_r[0], _r[1]), (_r[2], _r[3]))
A_PRE_ROW = 115_712
A_XA_ROW = 126_976
# x forwarded to the pre units while X1 lands (AttnLayer(xstream=True) / HY4_P1_XSTREAM=1; attn_pre_hub.cpp
# HY4A_X_STREAM): a 128-byte cell of the pre hub core behind its status words: word 0 the arm word, word 1 the ranges
# the last launch forwarded before the count, words 2..31 the words of x the sentinels of the next launch replaced
A_PRE_XARM = A_PRE_STATUS + 4 * P.STATUS_WORDS
XARM_MAGIC, X_SENTINEL = 0x58415231, 0xFFFFFFFF
assert A_PRE_XARM % 64 == 0 and A_PRE_XARM >= A_PRE_X + P.PRE_X_TILES * ROW_TILE
# circular buffers of a merge core (kernels/attn_merge_*.cpp)
M_ACC_O, M_ACC_MS, M_SEND_MS, M_SEND_O, M_SINK, M_FINAL, M_IN, M_T0_MS, M_T0_O, M_T1_MS, M_T1_O = range(11)
VIRT = (6, 9)  # the landing core of the sends to "virtual" partners (one chip with host-written partners)
VIRT_COL2 = 2 * GROUP_BYTES  # (the live form with link2 on one chip: the second sender core's column ops land there)
STAT_PAGE = 4096  # a chip's statistic tile travels as the first quarter of a Float32 [32, 32] page
QUERY_OUT = L.HEADS_PER_CHIP * P.LAT_TILES * ROW_TILE  # 18,432

# ---- this piece's words (kernels/attn_common.hpp) -------------------------------------------------------------------
W_QA, W_LANES, W_POOL, W_QARR, W_COLARR, W_ROWARR, W_QGO, W_COLMASK, W_ROWMASK, W_LOCAL, W_CTX, W_SERVED = range(12)
W_ASTATUS, W_ARUNS, W_CGROUP, W_CROW = 18, 19, 20, 28
A_WORDS = 32
# zero after a run that completed (the served word keeps the last launch's bits: the coordinator zeroes it)
REST_WORDS = list(range(11)) + list(range(12, 19)) + list(range(20, 31))  # (29, 30: ctx2's two words of a merge core)
CB_LAND, CB_SUM = 24, 25  # on the query hub core
# the latent append (PLAN.md section 17): the append core, its two arena ranges (the pool tiles' landing; the BF16
# rows it finished, kept for tests) and its buffers
APPEND = (11, 0)
A_AP_RAW, A_AP_LAT = 16_384, 32_768
AP_TILES = L.LATENT // L.TILE  # 18 pool tiles: 16 of k_pass, 2 of k_rope
(
    AP_RAW,
    AP_W,
    AP_CS,
    AP_MEAN,
    AP_ONE,
    AP_SQ,
    AP_STAT,
    AP_INV,
    AP_TMP,
    AP_LAT,
    AP_KEEP,
    AP_ROPE,
    AP_TILE,
    AP_ABS,
    AP_SCALE,
    AP_INVS,
    AP_E4M3,
    AP_ROWS,
    AP_POS,
    AP_FRAMES,
    AP_STK,  # (append_stack) the 16 pass tiles stacked four to a tile
    AP_WSTK,  # (append_stack) the norm's weight in that layout
) = range(22)
KV_STORE_KERNELS = Path(__file__).parent.parent / "kv_store" / "kernels"
# the index-key append of a full-indexer layer (PLAN.md section 20): a core of its own beside the append core (its
# kernels run beside the latent row's, not behind them), its arena ranges (the 4 key tiles' landing; kept for tests:
# the BF16 keys before the Hadamard basis, 4 small tiles, and behind them the 4 packed BFP8 tiles) and its buffers
KEY = (11, 1)
A_KEY_RAW, A_KEY_KEEP = 16_384, 20_480
# (attn_key_write.cpp's keep area: the keys before the Hadamard basis | the packed tiles | 16 words | the blocks as
# read, 8 slots | the blocks as DRAM holds them after the pass, 8 slots)
K_ROT, K_PACKED, K_INFO, K_BEFORE, K_AFTER = 0, 2048, 6400, 6464, 6464 + 8 * 4352
# the key core's status word (W_ASTATUS) when two token rows of a pass were given the same stripe row of one block
# (attn_key_write.cpp): this code | u | v << 8. The pass completes; token row v's key is the one stored.
ST_KEY_SAME_ROW = 0xDE << 24
KEY_TILES = L.IDX_DIM // L.TILE  # 4
KEY_TILE_BYTES, KEY_BLOCK_BYTES = 1088, 4 * 1088  # a BFP8 tile; the 32-row block of a key store (4 tiles)
(
    KY_RAW,
    KY_SUM,
    KY_WB,
    KY_CS,
    KY_H,
    KY_MEAN,
    KY_STAT,
    KY_CEN,
    KY_SQ,
    KY_VAR,
    KY_INV,
    KY_TMP,
    KY_NW,
    KY_K,
    KY_ROT,
    KY_KEEP,
    KY_BFP,
    KY_BLOCKS,
    KY_POS,
    KY_FRAMES,
) = range(20)

# the index query of a full-indexer layer (PLAN.md section 21.3): 4 idx cores beside the append and the key core.
# Every chip's 4 index-query tiles (the pre group's output tiles 19..22: its index head's query for the token rows)
# land on the first of them with one more Xa op, chip 22's pool tile (the head weights) with its pool op; the 8
# data-movement processors of the 4 cores read one token row's pieces each from that landing into the scan's 4
# tiles and write them and the row's 32 multipliers into the scan's own DRAM tensors (kernels/attn_idx_dm.cpp).
IDX_CORES = [(11, 2), (11, 3), (11, 4), (11, 5)]
IDX = IDX_CORES[0]  # the landing core
W_IDX, W_IDXW, W_IDXGO = 0, 2, 10  # an idx core's words: chips' tiles landed, the head-weight tile, go to a processor
XA_IDX_TILE = 12  # where a chip's 4 index-query tiles sit in Xa's staging, in row tiles from its start
IDX_QUERY_BYTES = 4 * 2048  # a token row's query for the scan: 4 standard BF16 tiles
ST_IDX, ST_IDXW, ST_IDXGO = 0xDF << 24, 0xE0 << 24, 0xE1 << 24  # the idx core's status codes (attn_idx_dm.cpp)

# ---- 16 token rows a pass (PLAN.md section 19): two sub-passes of 8 with a row mask ---------------------------------
REDUCE16 = [(6, y) for y in range(8)]  # 8 reduce cores: a part of the doubled payload is what a part of 8 rows was
M_CTL = 11  # merge cores: the number of chains, data-movement kernel -> merge kernel (attn_merge16_*.cpp)
# ---- X4 in its four-link form (AttnLayer(x4="quad"); kernels/attn_x4q_coord.cpp) -------------------------------------
X4Q_PIECE = 2 * PART  # [head group, head pair] of the 8 users: two partials with rows (user of a quad, head)
X4Q_OPP = [(6, 0), (6, 1)]  # the opposite pair's chain of quad 0, 1 (free in P2: site cores of P1)
X4Q_FINAL = [(6, 2), (6, 3)]  # the final chain of quad 0, 1
X4Q_LW, X4Q_LE, X4Q_LO = (6, 0), (6, 1), (6, 2)  # landings: the west neighbour's, the east one's, the opposite chip's
# merge core g (the group core): its group's four pieces [own | east | opposite | west] where the column landing
# was, the column partner's two pieces where the row landing was, the quad's normalised result behind them
A_X4Q_PIECES, A_X4Q_COL, A_X4Q_FIN = A_M_COL, A_M_ROW, A_M_ROW + 2 * X4Q_PIECE
A_X4Q_LAND, A_X4Q_LOCAL = 0, 32_768  # (6, 0..3): a landing; a final core's local partial
# sender core: 9 staging slots used in turn, 5 in X5's staging (the post hub writes it only when the coordinator has
# said that stage 1 has left the slots) and 4 behind it, then the 8 stage-2 slots
X4Q_SLOTS_A, X4Q_SLOTS_B = 5, 4
assert X4Q_SLOTS_A * X4Q_PIECE <= A_COL and A_COL + (X4Q_SLOTS_B + 8) * X4Q_PIECE == ARENA_BYTES
assert A_X4Q_PIECES + 4 * X4Q_PIECE == A_X4Q_COL
COL2_USERS = int(os.environ.get("HY4_ATTN_COL2_USERS", "4"))  # x4="col2": the partials a hand-over of a column op
assert COL2_USERS in (1, 2, 4, 8)
X4Q_STEPS = [0, 1, -1, 2, -2, 3, -3, 4]  # the order of the groups, as mesh rows from the chip's own
X4Q_PARTS = int(os.environ.get("HY4_ATTN_X4Q_PARTS", "2"))  # hand-overs a piece: 2 = one fabric packet (a partial) each
assert X4Q_PARTS in (1, 2)
W_FIN = 10  # a merge core's word 10 (the post hub alone counts ctx in its own): its quad's result has landed
W_HAND = 32  # the sender core's hand-over words (collective_sender.cpp HY4_COLLECTIVE_HANDOVERS), 4 per op
WORDS16 = W_HAND + 4 * 16


class Layout:
    """Row-dependent sizes and the arena offsets of a layer with ``rows`` token rows a pass (8: the module's
    constants, which the assertions below hold it to; 16: PLAN.md section 19). ROW_TILE, PART and GROUP_BYTES stay
    what they are at 16 rows: a partial is [8 heads, 32] tiles per token row, a group's payload the partials of the
    8 rows of ONE sub-pass.

    16 rows, by role: the sender core has X5's staging (twice the bytes), the two column staging slots (used in
    turn by both sub-passes) and a row staging PER sub-pass; a merge core has the group's query landing (16-row
    tiles) and a column and a row landing slot PER sub-pass (written by other chips: nothing orders a partner's
    second payload behind this chip's use of the first); the reduce cores keep their landings' sizes because there
    are twice as many of them; the hubs' buffers hold [16, 32] tiles."""

    def __init__(self, rows, cap=None):
        """cap: the rows the OFFSETS are laid out for (default: rows). An 8-row program on a 16-row layout
        (rows=8, cap=16) has its own sizes at the 16-row offsets, so the two program sets of a layer share the arena
        and every persistent tensor (the serving loop picks the set by the pass's live rows)."""
        cap = rows if cap is None else cap
        assert rows in (L.ROWS, 2 * L.ROWS) and cap in (rows, 2 * L.ROWS), (rows, cap)
        self.rows, self.cap, self.subpasses = rows, cap, rows // L.ROWS
        self.row_tile = 2 * L.TILE * rows
        self.payload = 2 * rows * HIDDEN
        self.query_out = L.HEADS_PER_CHIP * P.LAT_TILES * self.row_tile
        self.reduce = REDUCE if rows == L.ROWS else REDUCE16
        t, k = 2 * L.TILE * cap, cap // L.ROWS
        payload, query_out = 2 * cap * HIDDEN, L.HEADS_PER_CHIP * P.LAT_TILES * t
        # sender core (P1: Xa's and X3's staging behind X1's; P2: X5's staging, the column slots, the row staging)
        self.staging = 0
        self.xa = payload
        self.x3 = self.xa + 8192 * k
        self.col = payload
        self.row_stage = self.col + 2 * GROUP_BYTES
        sender = self.row_stage + k * GROUP_BYTES
        # reduce cores (a part is payload / len(reduce) = 24,576 B at 8 and at 16 rows)
        self.landing1, self.landing2 = 0, 98_304
        reduce = self.landing2 + 8 * self.payload // len(self.reduce)
        # merge cores
        self.m_query = 0
        self.m_col = 4 * query_out
        self.m_row = self.m_col + k * GROUP_BYTES
        merge = self.m_row + k * GROUP_BYTES
        # pre hub
        self.pre_x = 0
        self.pre_out = P.PRE_X_TILES * t
        if cap != L.ROWS:
            # (a 16-row layout: the hub's output first, x behind it. The gate in the output is the one thing of the
            # pre hub that P2 reads; below 114,688 it is clear of the range P2's K buffer is laid over: cb_over)
            self.pre_out = 32_768
        self.pre_stat = self.pre_out + (P.PRE_IDX + P.IDX_TILES) * t
        self.pre_meta = self.pre_stat + 2 * t
        self.pre_status = self.pre_meta + 1536
        if cap != L.ROWS:
            self.pre_x = -(-(self.pre_status + 4 * P.STATUS_WORDS) // 4096) * 4096
        # query hub
        self.q_x = 0
        self.q_out = P.QUERY_X_TILES * t
        self.q_meta = self.q_out + L.HEADS_PER_CHIP * P.LAT_TILES * t
        self.q_status = self.q_meta + 1536
        self.q_lanes = self.q_status + 1408
        query = self.q_lanes + CHIPS * STAT_PAGE
        # post hub
        self.post_x = 0
        self.post_out = P.POST_X_TILES * t
        self.post_meta = self.post_out + (HIDDEN // L.TILE) * t
        self.post_status = self.post_meta + 1536
        post = self.post_status + 4 * P.STATUS_WORDS
        # attention cores: one final partial per sub-pass
        self.att_final = 0
        # idx cores (a full layer with the index query): on the first the chips' index-query tiles [chip][tile] and
        # the head-weight tile; on each its two token rows' queries (4 standard tiles each) and their multiplier
        # words (64 B each)
        self.idx_land = 32_768
        self.idx_w = self.idx_land + CHIPS * P.IDX_TILES * t
        self.idx_work = -(-(self.idx_w + t) // 4096) * 4096
        self.idx_mult = self.idx_work + 2 * IDX_QUERY_BYTES
        self.idx_end = self.idx_mult + 4096
        # the second site's cores (16 rows; section 19.15): its streams (fp32 pages), y (fp32), x (BF16), its
        # coefficient and statistic pages, per core
        px = HIDDEN // 32 // SITE2["num_cores"]
        self.s2_x = 32_768
        self.s2_y = self.s2_x + px * 4096
        self.s2_xn = self.s2_y + px * 1024
        self.s2_coef = self.s2_xn + px * 512
        self.s2_stat = self.s2_coef + 4096
        # (the second site's F rows, [8, 32] BF16 row tiles: what P2's reduce and the MLP half's write for token rows
        # 8..15 and each site's leading post-mix reads; behind the range the 16-row pieces were laid out around)
        self.s2_f = self.s2_stat + 4096
        self.s2_end = self.s2_f + px * 512
        self.s2_sizes = dict(x=px * 4096, y=px * 1024, xn=px * 512, coef=4096, stat=4096, f=px * 512)
        # the append core and the key core: the pool tiles' landing and what the core keeps for tests (8 rows: the
        # module's constants; a 16-row layout: behind the two final partials an attention core holds in P2)
        self.ap_raw = A_AP_RAW if cap == L.ROWS else 32_768
        self.ap_lat = A_AP_LAT if cap == L.ROWS else self.ap_raw + AP_TILES * t
        self.key_raw = A_KEY_RAW if cap == L.ROWS else 32_768
        self.key_keep = A_KEY_KEEP if cap == L.ROWS else self.key_raw + KEY_TILES * t
        self.roles = dict(
            sender=sender,
            reduce=reduce,
            merge=merge,
            query=query,
            post=post,
            pre=max(self.pre_status + 4 * P.STATUS_WORDS, self.pre_x + P.PRE_X_TILES * t),
            attention=k * PART,
        )
        if cap != L.ROWS:
            self.roles["site2"] = self.s2_end
        if cap == L.ROWS:
            self.arena = ARENA_BYTES
            assert (self.col, self.row_stage, sender) == (A_COL, A_ROW_STAGE, ARENA_BYTES)
            assert (self.xa, self.x3) == (A_XA, A_X3)
            assert (self.m_col, self.m_row, self.query_out) == (A_M_COL, A_M_ROW, QUERY_OUT)
            assert (self.pre_out, self.pre_stat, self.pre_meta, self.pre_status) == (
                A_PRE_OUT,
                A_PRE_STAT,
                A_PRE_META,
                A_PRE_STATUS,
            )
            assert (self.q_out, self.q_meta, self.q_status, self.q_lanes) == (A_Q_OUT, A_Q_META, A_Q_STATUS, A_Q_LANES)
            assert (self.post_out, self.post_meta, self.post_status) == (A_POST_OUT, A_POST_META, A_POST_STATUS)
            assert self.payload == PAYLOAD and self.landing2 == A_LANDING2 and reduce <= ARENA_BYTES
        else:
            self.arena = -(-max(self.roles.values()) // 4096) * 4096
        assert k * PART <= self.idx_land and self.idx_end <= self.arena, (self.idx_end, self.arena)
        assert k * PART <= self.s2_x and (cap == L.ROWS or self.s2_end <= self.arena)


def is_mock() -> bool:
    return tp.is_mock()


def rect_cores(rect):
    (x0, y0), (x1, y1) = rect
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def rect_set(rect):
    (x0, y0), (x1, y1) = rect
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def bf16_bytes(values: torch.Tensor) -> np.ndarray:
    """BF16 values (any shape, row-major) -> their bytes."""
    return values.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def bytes_bf16(raw, shape=None) -> torch.Tensor:
    t = torch.from_numpy(np.frombuffer(bytes(raw), dtype=np.int16).copy()).view(torch.bfloat16).float()
    return t if shape is None else t.reshape(shape)


def bytes_f32(raw) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(bytes(raw), dtype=np.float32).copy())


def pages_bytes(m: torch.Tensor, bf16=False) -> bytes:
    """A [32, w] page matrix (fused/ihc_site layout.py) -> the bytes of its w / 32 [32, 32] tiles as a TILE tensor
    holds them: per tile the faces (rows 0..15 | 16..31) x (columns 0..15 | 16..31), row major, fp32 or BF16."""
    v = m.float().reshape(2, 16, m.shape[1] // 32, 2, 16).permute(2, 0, 3, 1, 4).contiguous()
    return bf16_bytes(v) if bf16 else v.numpy().astype(np.float32).tobytes()


def bytes_pages(raw, bf16=False) -> torch.Tensor:
    """Inverse of pages_bytes: -> [32, w]."""
    v = bytes_bf16(raw) if bf16 else bytes_f32(raw)
    return v.reshape(-1, 2, 2, 16, 16).permute(1, 3, 0, 2, 4).reshape(32, -1).contiguous()


def _cb_roles(kernel):
    """(circular buffers the kernel pushes into, those it pops from) for the kernels of this piece and of
    fused/layer_common, from the kernel's own arguments; None for a kernel of another piece (its buffers are that
    piece's own business and are declared on its own cores)."""
    name = Path(str(kernel.kernel_source)).name
    ct = [int(v) for v in kernel.compile_time_args]
    named = {k: int(v) for k, v in kernel.named_compile_time_args}
    if name in ("attn_merge_dm.cpp", "attn_merge_compute.cpp", "attn_merge16_dm.cpp", "attn_merge16_compute.cpp"):
        n_col, n_row = ct[0], ct[1]
        acc, send, sink, final, cb_in = (ct[2], ct[3]), (ct[4], ct[5]), ct[6], ct[7], ct[8]
        local = send if (n_col == 0 and n_row > 0) else acc
        if name == "attn_merge_dm.cpp":
            return {*local, sink, cb_in}, {final}
        if name == "attn_merge16_dm.cpp":  # (and the number of chains for the merge kernel)
            return {*local, sink, cb_in, ct[9]}, {final}
        if name == "attn_merge16_compute.cpp":
            push, pop = _cb_roles(_Renamed(kernel, "attn_merge_compute.cpp"))
            return push, pop | {ct[14]}
        t = [(ct[9], ct[10]), (ct[11], ct[12])]
        push, pop, run, k = {final}, {sink}, local, 0
        for i in range(n_col):
            to_send = n_row > 0 and i + 1 == n_col
            cur = send if to_send else t[k]
            pop |= {cb_in, *run}
            push |= set(cur)
            run, k = cur, k if to_send else k ^ 1
        for _ in range(n_row):
            pop |= {cb_in, *run}
            push |= set(t[k])
            run, k = t[k], k ^ 1
        return push, pop | set(run)
    if name == "attn_query_hub.cpp":
        return {named["cb_land"]}, {named["cb_sum"]}
    if name == "attn_append_dm.cpp":  # (append_stack: two more, the stacked tiles and the stacked weight)
        return set(ct[:7]), set()
    if name == "attn_append_write.cpp":
        return set(), set(ct[:4])
    if name == "attn_append_compute.cpp":  # raw, w, cs, mean, one in; e4m3, scale, rope, keep out; the rest its own
        own = set(ct[5:10]) | {ct[12], ct[13], ct[15]}
        return own | {ct[10], ct[11], ct[14], ct[16]}, set(ct[:5]) | own | set(ct[18:])
    if name == "attn_key_dm.cpp":
        return set(ct[:6]), set()
    if name == "attn_key_write.cpp":
        return set(), set(ct[:2])
    if name == "attn_key_compute.cpp":  # raw, sum, wb, cs, h, mean in; keep, bfp out; the rest its own
        own = set(ct[6:15])
        return own | {ct[15], ct[16]}, set(ct[:6]) | own
    if name == "attn_lane_sum.cpp":
        return {ct[1]}, {ct[0]}
    if name in ("reduce_dm.cpp", "reduce_sum.cpp"):
        s1, total, s2, f, root = ct[0], ct[1], ct[2], ct[3], ct[7]
        dm = ({s1} | ({s2} if root else set()), {total} | ({f} if root else set()))
        return dm if name == "reduce_dm.cpp" else (dm[1], dm[0])
    if name.startswith("attn_") or name in ("collective_sender.cpp", "xfer_hub.cpp"):
        return set(), set()  # (the hub wrappers push nothing of their own: proj_hub.cpp only takes addresses)
    return None


def noc_audit(desc):
    """Which data-movement processor of which cores runs which kernel on which NoC index, from a chip's built
    program descriptor: [(kernel, processor 0 | 1, NoC 0 | 1, number of cores)]. Asserts that no two processors of
    a core issue their transactions on the same NoC index (two RISCs with transactions outstanding on one NoC share
    its command buffers and its counters of issued and acknowledged transactions)."""
    per_core, rows = {}, []
    for kernel in desc.kernels:
        cfg = kernel.config
        if isinstance(cfg, ttnn.ComputeConfigDescriptor):
            continue
        if isinstance(cfg, ttnn.ReaderConfigDescriptor):  # (tt_metal ReaderDataMovementConfig: RISCV_1 on NOC_0)
            proc, noc = 1, 0
        elif isinstance(cfg, ttnn.WriterConfigDescriptor):  # (WriterDataMovementConfig: RISCV_0 on NOC_1)
            proc, noc = 0, 1
        else:
            # (by name: these enums do not compare equal to their module constants from Python; NOC_0 prints as
            # RISCV_0_default, NOC_1 as RISCV_1_default)
            proc_name, noc_name = str(cfg.processor), str(cfg.noc)
            assert proc_name.endswith(("RISCV_0", "RISCV_1")) and noc_name.endswith(
                ("RISCV_0_default", "RISCV_1_default", "NOC_0", "NOC_1")
            ), (proc_name, noc_name)
            proc = 0 if proc_name.endswith("RISCV_0") else 1
            noc = 0 if noc_name.endswith(("RISCV_0_default", "NOC_0")) else 1
        name = Path(str(kernel.kernel_source)).name
        cores = [(c.x, c.y) for c in ttnn.corerange_to_cores(kernel.core_ranges)]
        rows.append((name, proc, noc, len(cores)))
        for core in cores:
            per_core.setdefault(core, []).append((proc, noc, name))
    for core, uses in per_core.items():
        assert len({p for p, _, _ in uses}) == len(uses), f"two kernels on one processor of core {core}: {uses}"
        assert len({n for _, n, _ in uses}) == len(uses), f"two processors of core {core} on one NoC index: {uses}"
    return rows


class _Renamed:
    """A kernel descriptor's arguments under another source name (for _cb_roles)."""

    def __init__(self, kernel, name):
        self.kernel_source, self.compile_time_args = name, kernel.compile_time_args
        self.named_compile_time_args = kernel.named_compile_time_args


def cb_audit(desc):
    """Every circular buffer has exactly ONE producer processor and ONE consumer processor (PLAN.md section 14): the
    pack thread and a data-movement kernel each keep their own count of what they pushed, and the pack thread
    publishes its own, so a second producer makes tiles vanish for the consumer, whose wait then never ends.
    Returns the table [(core, buffer, producers, consumers)] over the kernels whose buffers this piece knows
    (_cb_roles) and raises on a buffer with two producers or two consumers."""
    table = {}
    for kernel in desc.kernels:
        roles = _cb_roles(kernel)
        if roles is None:
            continue
        who = Path(str(kernel.kernel_source)).name
        for kind, ids in zip(("push", "pop"), roles):
            for core in ttnn.corerange_to_cores(kernel.core_ranges):
                for cb in ids:
                    table.setdefault(((core.x, core.y), cb), {"push": [], "pop": []})[kind].append(who)
    rows = [(core, cb, v["push"], v["pop"]) for (core, cb), v in sorted(table.items())]
    bad = [row for row in rows if len(row[2]) > 1 or len(row[3]) > 1]
    assert not bad, f"circular buffers with two producers or two consumers: {bad[:6]}"
    return rows


class LayerSet:
    """What ONE layer adds to an AttnLayer (AttnLayer.layer_set()): its three projection groups, its sink (the peer
    values; with the tensor form also the tensor), its norm weight, its site index and its slot in the KV storage,
    and the descriptors built for them. ``p1(layer=...)`` / ``p2(layer=...)`` build and run with a set without the
    caller touching the AttnLayer's attributes."""

    # (key_wb, key_rank: a full layer's key LayerNorm tensor and its rank among the key store's layer slots)
    FIELDS = (
        "pre",
        "pre_row",
        "query",
        "post",
        "sink",
        "sink_peer",
        "gamma",
        "table",
        "site_index",
        "cache_layer",
        "kv_norm",
        "key_wb",
        "key_rank",
    )

    def __init__(self, **kw):
        assert set(kw) == set(self.FIELDS), sorted(set(kw) ^ set(self.FIELDS))
        self.__dict__.update(kw)
        self.programs = {}


class AttnLayer:
    """The programs and their persistent state. ``chips``: the chips that take part (default all 32; fewer only
    for bring-up: what the absent chips would have sent is then written into the landings by the host)."""

    def __init__(
        self,
        mesh_device,
        root=(0, 0),
        chips=None,
        full=False,
        timing=False,
        wait_limit=30_000_000,
        fmt="bfp8",
        fidelity="custom_mm",
        proj_defines=(),
        parse_only=False,
        virtual=None,
        watch_x3=False,
        merge_fp32=True,
        sink_args=False,
        append=None,
        append_keep=None,
        append_stack=None,
        reader_frames=False,
        latent_scale=None,
        rows=L.ROWS,
        p2_alone=False,
        host=None,
        key_dry=False,
        index_query=False,
        fixed_order=False,
        proj_ring=None,
        unit_scale_one=None,
        site_kw=None,
        col_order=None,
        early_queries=None,
        site_chain=None,
        lane_fold=None,
        act_unicast=None,
        post_unicast=None,
        x4=None,
        live=None,
        link2=None,
        xa1=None,
        xstream=None,
        x1_chunk=None,
        x_own=None,
        ctx2=None,
        placed=None,
        fixed_land=None,
    ):
        """parse_only: every chip's sender is built parse-only (layer_common Sender(parse_page=...)): it writes its
        argument table as it read it to arena offset A_PARSE on the sender core and sends nothing; ``parsed`` then
        holds what each chip's page must be. The other kernels run into their bounded waits."""
        self.parse_only, self.parsed, self.hand_overs = parse_only, {}, {}
        self.hand_overs2, self.col_groups = (
            {},
            {},
        )  # (link2: the second sender's ops; the groups of each sender, in order)
        self.col2_lanes = {}
        # watch_x3 (with timing, and ONLY when P1 runs alone): a measurement kernel on the landing cores of X3 stamps
        # the last arrival and takes the arrival counts, which are P2's relays' to take when P2 follows
        self.watch_x3 = watch_x3
        # merge_fp32: X4's merge kernel with a Float32 DEST (kernels/attn_merge_compute.cpp says why; the default:
        # ctx then drifts -0.05 % per merge against a float64 merge of the same partials instead of +0.19 %)
        self.merge_fp32 = merge_fp32
        # sink_args: the sink peer reaches the merge cores as 8 runtime arguments of attn_merge_dm.cpp (the chip's
        # head group's max values; the kernel builds the peer in a program buffer) instead of an L1 tensor per layer
        self.sink_args = sink_args
        # fixed_order (PLAN.md section 19.14): X4's merge cores take their partners' partials in index order whatever
        # order they land in (attn_merge_dm.cpp / attn_merge16_dm.cpp under HY4A_FIXED_ORDER): a traced step's merges
        # are then one sequence on every replay. Default: arrival order.
        self.fixed_order = bool(fixed_order)
        # append: None (the host writes the new token's cache row before the step), or the rounding of the row's
        # e4m3 pack when P1 writes it on the owner chips: "truncate" (the prefill stack's pack, bit for bit) or
        # "nearest" (PLAN.md section 17). append_keep: the finished BF16 rows stay in the append core's arena.
        assert append in (None, "truncate", "nearest"), append
        # (append_keep None: kept, unless the environment says HY4_ATTN_APPEND_KEEP=0. The kept rows are read by tests
        # only (read_append, read_key); keeping them is 36 NoC copies of the append core's writer and 12 of the key
        # core's behind their DRAM writes, at the end of the chain that is P1's last kernel on a chip: tests/
        # test_read_timeline.py "P1 -> P2")
        if append_keep is None:
            import os as _os

            append_keep = _os.environ.get("HY4_ATTN_APPEND_KEEP", "1") != "0"
        self.append, self.append_keep = append, bool(append_keep)
        # append_stack (HY4_ATTN_APPEND_STACK=1; 8 token rows): the append core's compute kernel works on the 16 pass
        # tiles stacked four to a tile from its third step on (attn_append_compute.cpp HY4A_APPEND_STACK): a quarter
        # of the tile operations of the norm's multiplies and of the FP8 cast, every token row's bits unchanged.
        if append_stack is None:
            import os as _os

            append_stack = _os.environ.get("HY4_ATTN_APPEND_STACK") == "1"
        self.append_stack = bool(append_stack) and append is not None and rows == L.ROWS
        # reader_frames: sparse_mla's row reader takes its addresses from fused/kv_store's frame tables (identity
        # tables on today's store) instead of the slot arithmetic
        self.reader_frames = reader_frames
        # latent_scale: a STOPGAP for rows a truncating pack wrote (ttnn's per_token_cast_to_fp8 cuts the mantissa, the
        # stored values are about 4 % low). It removes the mean bias only, and it lives in weights a prefill sharing
        # them would read too: it goes when the pack rounds to nearest (this piece's own append has that form:
        # append="nearest", HY4A_FP8_NEAREST), and the two are never combined (the assert below).
        # ONE scalar c on the FP8 part of every stored row at read, folded into the weights that read it
        # (set_weights: the absorption w_k for the scores' content columns, w_v on the value side). It undoes the
        # mean of the truncating cast's bias (1.0430: PLAN.md sections 12a, 17); every row must then carry that bias,
        # so the append stays "truncate".
        self.latent_scale = None if latent_scale is None else float(latent_scale)
        assert not (self.latent_scale is not None and append == "nearest"), "a 'nearest' row would be over-corrected"
        self.feeds = (
            {}
        )  # (program, coord) -> [(compute kernel, buffer, tiles it waits for, tiles pushed in every outcome)]
        # virtual: (mesh rows, mesh columns) of partners that do not take part, for ONE chip without a fabric
        # connection: P2 then runs its whole X4 as if they did. Their partials are written into the landings by the
        # host with their arrival counts (p2_virtual_prefill), and what the chip would send them (the column ops,
        # the row op) goes through the sender as own copies into the arena of core VIRT, counted in its words.
        self.virtual = virtual
        assert virtual is None or (chips is not None and len(chips) == 1), "virtual partners: one chip"
        # full: a full-indexer layer. Built so far (PLAN.md section 20): the pre group with the layer's index units
        # and, with ``append``, the index KEY of the step's own position written into the key store by P1 (set_keys).
        # Not built: the index query's way to the scan (section 21): the selection is the caller's.
        self.mesh = mesh_device
        self.topo = tp.Topology(tuple(mesh_device.shape), root, chips)
        self.full, self.timing, self.wait_limit, self.fmt = full, timing, int(wait_limit), fmt
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        # rows: token rows a pass. 16 (PLAN.md section 19; P2 only so far): two sub-passes of 8 with a row mask
        # (set_mask), [16, 32] tiles in the projection groups (which then need a fidelity other than "custom_mm")
        # p2_alone (measurement only): P2's relays do not wait for the queries' arrival counts, so P2 can be launched
        # again and again (a trace of P2 without P1) on the queries and gates a prefill left
        self.p2_alone = p2_alone
        # host: another AttnLayer (of more rows) on the same mesh whose persistent tensors this one uses: its arena
        # (at the host's offsets), its words, its site. This layer is then the host's second program set (8 rows on
        # a 16-row layer); it owns only its transport's words, its rope tiles and its groups' go words.
        self.host = host
        assert host is None or (
            host.mesh is mesh_device and host.rows >= rows and rows == L.ROWS
        ), "a host has the larger layout"
        self.rows, self.lay = rows, Layout(rows, None if host is None else host.rows)
        assert rows == L.ROWS or (
            fidelity != "custom_mm" and not full
        ), "16 rows: hifi_mm units; a shared-indexer layer"
        # x4: "col" (the column stage, then the row stage: as it was); "col2" (HY4_ATTN_X4=col2; 8 rows): the same
        # stages, payloads and merges, the column ops handed to the sender in parts so that the groups that leave
        # north and those that leave south go at the same time (kernels/attn_coord2.cpp); "quad" (8 rows): all four
        # links of a chip at once with pieces of [head group, head pair] (kernels/attn_x4q_coord.cpp; _p2_quad)
        import os as _os

        self.x4 = x4 or _os.environ.get("HY4_ATTN_X4", "col")
        assert self.x4 in ("col", "col2", "push", "quad"), self.x4
        if rows != L.ROWS or virtual is not None:
            self.x4 = "col"
        # live (8 rows, x4 "col"; None: HY4_ATTN_LIVE=1): X4's payloads hold the partials of the rows in use only
        # (kernels/attn_live.hpp): the pass's live mask is one host-written word on every core (set_live; every row
        # at construction), the coordinator hands its ops over with the bytes of the rows sent (the sender's
        # hand-over words), a merge core takes its row's partial at its place in a landing. The attention cores, the
        # relays, the merge kernel, the post hub and every count are what they were. A second program set on a host
        # takes the host's (the mask and the words are the host's).
        if live is None:
            live = _os.environ.get("HY4_ATTN_LIVE", "0") == "1" if host is None else host.live
        self.live = bool(live) and rows == L.ROWS and self.x4 == "col" and (host is None or host.rows == L.ROWS)
        assert host is None or host.rows != L.ROWS or self.live == host.live, "a second set has its host's live form"
        if host is None:
            self.n_words = A_WORDS if rows == L.ROWS and self.x4 == "col" and not self.live else WORDS16
            self.arena = tp.core_buffer(mesh_device, tp.grid_set(mesh_device), self.lay.arena, ttnn.uint32, width=256)
            self.words = tp.core_buffer(
                mesh_device, tp.grid_set(mesh_device), 4 * self.n_words, ttnn.uint32, width=self.n_words
            )
        else:
            self.n_words, self.arena, self.words = host.n_words, host.arena, host.words
        # cos | sin tiles of the rows' positions (a program set's own: a host write per pass, in its rows' tiles)
        self.rope = tp.core_buffer(mesh_device, [QUERY_HUB], 2 * self.lay.row_tile)
        # the pass's row mask (16 rows): one word, the same on every core; bit r = token row r is live
        self.mask = (
            None if rows == L.ROWS else tp.core_buffer(mesh_device, tp.grid_set(mesh_device), 64, ttnn.uint32, width=16)
        )
        self.live_mask = self._live_set = None
        if self.live:
            self.live_mask = (
                tp.core_buffer(mesh_device, tp.grid_set(mesh_device), 64, ttnn.uint32, width=16)
                if host is None
                else host.live_mask
            )
        self.parse = tp.core_buffer(mesh_device, [SENDER], Sender.PARSE_PAGE_BYTES, ttnn.uint32) if parse_only else None
        ttnn.synchronize_device(mesh_device)
        if self.live and host is None:
            self.set_live()  # (a zeroed mask would send row 0 alone)
        self.arena_address = tp.address(self.arena)
        self.words_address = tp.address(self.words)
        self.t = tp.Transport(
            mesh_device,
            self.topo,
            PRE_HUB,
            SENDER,
            self.lay.reduce,
            self.lay.payload,
            wait_limit=wait_limit,
            timing=timing,
            arena=(
                self.arena,
                {"staging": self.lay.staging, "landing1": self.lay.landing1, "landing2": self.lay.landing2},
            ),
            x_address=self.at(self.lay.pre_x),
        )
        self.defines = self.t.defines + [("HY4A_WORDS", f"{self.words_address}u")]
        if self.mask is not None:
            self.defines += [("HY4A_ROWS16", "1"), ("HY4A_MASK", f"{tp.address(self.mask)}u")]
        self.include_paths = [str(KERNEL_DIR), str(tp.KERNEL_DIR), str(cl.KERNEL_DIR), str(P.KERNEL_DIR)]

        self.cfg = IHCConfig(dim=HIDDEN)
        if host is None:
            # (site_kw: further IhcSite arguments, e.g. fetch2=True)
            self.site = IhcSite(mesh_device, self.cfg, f_dtype=ttnn.bfloat16, **SITE, **(site_kw or {}))
            self.xn = self.site.empty_rows(ttnn.bfloat16)
            self.y = self.site.empty_rows(ttnn.float32)
            self.site_f = self.site.empty_rows(ttnn.bfloat16)  # the site's own F rows (8 rows)
            self.streams = self.site.streams_to_device(torch.zeros(L.ROWS, 4, HIDDEN))
        else:
            self.site, self.xn, self.y, self.site_f, self.streams = (
                host.site,
                host.xn,
                host.y,
                host.site_f,
                host.streams,
            )
        self.f = self.site_f
        self.site2 = self.site2_views = None
        if rows != L.ROWS:
            # P1 at 16 rows (PLAN.md section 19.15): a second site for token rows 8..15 on cores of its own, its
            # rows ranges of the root's arena on those cores (no L1 address space of its own); the staging of X1
            # takes both sites' rows as [16, 32] tiles (fused/ihc_site NormOut.block)
            owner = self if host is None else host
            if host is None:
                arena_root = ttnn.get_device_tensors(self.arena)[self.topo.chip(self.topo.root)]
                lay = self.lay
                view = lambda name, dtype: View(
                    arena_root, getattr(lay, "s2_" + name), lay.s2_sizes[name], dtype, self.arena
                )
                f32 = ttnn.float32
                self.site2_views = dict(
                    x=view("x", f32), y=view("y", f32), xn=view("xn", ttnn.bfloat16), f=view("f", ttnn.bfloat16)
                )
                self.site2 = IhcSite(
                    mesh_device,
                    self.cfg,
                    f_dtype=ttnn.bfloat16,
                    coef=view("coef", f32),
                    stat=view("stat", f32),
                    **SITE2,
                    **(site_kw or {}),
                )
            # F at 16 rows is two 8-row payloads, each site's own rows as [8, 32] row tiles: rows 0..7 in the first
            # site's F tensor (self.f, the 8-row one), rows 8..15 in the range site2_views["f"] of the arena on the
            # second site's cores. P2's post units write their output split by row block (proj_writer.cpp
            # HY4_OUT_SPLIT), the reduce sums bytes, and the root's reduce cores deliver the first half of the parts
            # to the first site and the second half to the second (as fused/layer_mlp does with out_split): what
            # the MLP program's leading post-mix and P1(post=True) at 16 rows read.
            self.f2 = owner.site2_views["f"]
        self.gamma = self.table = None
        self.site_index = 0
        # site_chain (8 rows on an 8-row layout; the model's table: site 2 n the attention's, 2 n + 1 the MLP's of
        # layer n): the site's fetch of fn^T off P1's critical path. The site program of an MLP site (the MLP half
        # runs it through this same IhcSite object) also fetches, when its own work is done, the NEXT attention
        # site's constants, norm weight and fn^T pages into a range of the arena on the site cores (fused/ihc_site
        # IhcSite.set_chain), and P1 with post=True reads them from there (program(resident=True)). The range,
        # A_CHAIN .. + 212,992 B, is free on the site cores (the merge and reduce cores of P2) from the MLP program to
        # the end of P1's site: P1 itself uses only the query landing below it there. P1 with post=False (the first
        # layer of a step: no MLP program before it) fetches as before. None: the environment's HY4_IHC_CHAIN
        # ("1": on). NOT for a P1 that follows anything but an MLP program whose site has the tail (this piece's
        # own tests run P1 with post=False).
        import os as _os2

        if site_chain is None:
            site_chain = _os2.environ.get("HY4_IHC_CHAIN") == "1"
        self.site_chain = bool(site_chain) and rows == L.ROWS and self.lay.cap == L.ROWS
        if self.site_chain and host is None:
            assert A_CHAIN + self.site.chain_bytes() <= ARENA_BYTES and A_CHAIN >= A_M_COL
            arena_root = ttnn.get_device_tensors(self.arena)[self.topo.chip(self.topo.root)]
            self.site.set_chain(
                arena_root,
                A_CHAIN,
                self.at(A_CHAIN),
                lambda index: index + 1 if index % 2 == 1 else None,
                io=self.arena,
            )
        # site_split (with the site chain; HY4_SITE_SPLIT=1; off by default): the attention site in its split form
        # (fused/ihc_site IhcSite.split): the MLP program before leaves, in the chain's range, the terms of this
        # site that need only the streams (its site's compute kernel goes on when its own work is done and the
        # relay's pages are in place), and P1's site does 13 dot products a row with F, one exchange, the pre-mix
        # and the norm as one sweep, and the post-mix of the streams after x is handed over. NOT bit-equal to the
        # unsplit site (fp32 sums in another order). What a launch keeps for the next one is the chain's range, as
        # the fn^T pages before: written by every MLP program for the P1 behind it, read by no other launch (a P1
        # with post=False fetches and runs the unsplit site): nothing for rest_ranges().
        self.site_split = self.site_chain and host is None and _os2.environ.get("HY4_SITE_SPLIT") == "1"
        if self.site_split:
            self.site.split = True
        # site_unsplit_now (the caller sets it around a P1's build: fused/model DecodeModel._draft_programs with
        # HY4_TAIL_P1=1): this P1's resident site runs UNSPLIT on fn^T that a relay left in the chain's range (a
        # HEAD's: EndsHead(relay_next=)), built with the split build's size options and its own pad.
        self.site_unsplit_now = False

        # proj_ring: the projection units' weight ring (fused/projections ProjProgram(ring=)): "all" = every unit
        # holds its whole stream before its release (the units wait for a cross-chip step that takes longer than the
        # stream); None: the environment's HY4_ATTN_RING ("all" or "3": the piece's default ring of 3 blocks).
        # unit_scale_one: the units' constant page is built before the release (proj_writer.cpp HY4_UNIT_SCALE_ONE:
        # the three hubs here always give a row scale of 1); None: on unless HY4_ATTN_SCALE_ONE=0.
        import os

        if proj_ring is None:
            proj_ring = os.environ.get("HY4_ATTN_RING", "3")
        self.proj_ring = "all" if proj_ring == "all" else None
        if unit_scale_one is None:
            unit_scale_one = os.environ.get("HY4_ATTN_SCALE_ONE", "1") != "0"
        self.unit_scale_one = bool(unit_scale_one)
        # root_hold_us: on the root chip the pre and query units' weight streams start this long after P1's start
        # (the site fetches fn^T from the same DRAM banks first: with whole-stream rings the units' reads delayed the
        # site by 6.7 us; x reaches the root's pre hub about 50 us after the start, the stream of a unit takes
        # under 20). The environment's HY4_ATTN_ROOT_HOLD_US, else 26 with whole-stream rings and 0 without.
        self.post_hold_us = float(os.environ.get("HY4_ATTN_POST_HOLD_US", "0"))
        # link2 (HY4_LINK2=1; 8 rows, x4 "col", every chip present or not): X4's column ops of a chip are dealt over the
        # fabric's two links: the groups of _col_planes' second set go through SENDER2 (link 1), the others, the row
        # op and X5 through SENDER (link 0) as before
        # (a level: 1 the column stage; 2 also the row stage: the row op as two ops of 4 users' column results, one a
        # sender core, the merge cores of users 4..7 staging on the second)
        # (3: also X5, the reduce of the chips' partials: half of its parts through the second sender core, both of
        # its stages; Transport.set_plane2)
        self.link2 = (int(os.environ.get("HY4_LINK2", "0")) if link2 is None else int(link2)) if rows == L.ROWS else 0
        # ctx2 (HY4_ATTN_CTX2=1; 8 rows, x4 "col"): a merge core's 64 writes of its user's rows of ctx into the post
        # hub (32 B each, 68 ns of issue a write: 4.4 of the 5 us between the last row merge and ctx) on BOTH of its
        # data-movement processors: the relay, idle since the row stage's arrivals, writes the second head's rows
        # (kernels/attn_merge_dm.cpp, attn_relay.cpp HY4A_CTX2; words 29 and 30 of a merge core, zero at rest). The
        # bytes written are the same: bit-equal.
        if ctx2 is None:
            ctx2 = os.environ.get("HY4_ATTN_CTX2") == "1"
        self.ctx2 = bool(ctx2) and rows == L.ROWS and self.x4 == "col"
        # placed (HY4_ATTN_PLACED=1; with fixed_order, 8 rows, x4 "col"): a merge core reads a partner's partial into its
        # place of the merge kernel's input buffer WHEN IT LANDS and hands the places over in the fixed order
        # (kernels/attn_merge_dm.cpp HY4A_PLACED, attn_order.hpp stage_placed; the buffer holds a stage's partners all
        # at once: 7 partials instead of 2). Today a partner that landed behind a later one of the order is read
        # (0.55 us) only when its turn comes. The same merges in the same order: bit-equal.
        if placed is None:
            placed = os.environ.get("HY4_ATTN_PLACED") == "1"
        self.placed = bool(placed) and self.fixed_order and rows == L.ROWS and self.x4 == "col"
        # fixed_land (HY4_ATTN_FIXED_LAND=1; with fixed_order, 8 rows, x4 "col"): the fixed order of a merge core's
        # partners is the order their payloads are DUE to land in instead of the order of the sources' ops
        # (col_landing, row_landing: a table the host builds from the static deal of the ops, the same on every launch;
        # nothing is taken from the arrivals of a run). With the column ops on two sender cores the default order
        # (r - 1, r - 2, .., r - 7) puts the 4-hop partner and the far 3-hop one before two partners that land 2 to 5 us
        # earlier, and three merges queue behind the last arrival. ANOTHER ORDER OF THE MERGES: not bit-equal to off.
        if fixed_land is None:
            fixed_land = os.environ.get("HY4_ATTN_FIXED_LAND") == "1"
        self.fixed_land = bool(fixed_land) and self.fixed_order and rows == L.ROWS and self.x4 == "col"
        # (live with link2: the second sender core's sender has its hand-over words too (W_HAND on that core), its
        # coordinator the live mask and the table (attn_coord.cpp HY4A_TWO_SLOTS: its two staging slots are not
        # adjacent, so they stay two); with link2 >= 2 each sender core's row op carries the sent rows of its 4
        # users, one partial at the least, and the merge cores take the rows' places in a half
        # (attn_merge_dm.cpp HY4A_ROW_HALVES; kernels/attn_live.hpp row_place))
        if self.link2 >= 3:
            self.t.set_plane2(SENDER2, self.at(A_S2_X5))
            assert A_S2_X5 + (self.t.parts - self.t.split) * self.t.part_bytes <= A_S2_COL[0]
        # (4: also X1, the broadcast of x in P1: the ROOT's (5, 9), free in P1, runs the collective's sender on link 1
        # for the second half of x, staged in the same range of its arena copy; the site's cores 8..15 stage there
        # and every pre hub waits for two counts: Transport.set_x_plane2)
        self.x_planes = 2 if self.link2 >= 4 and not parse_only else 1
        if self.x_planes == 2:
            self.t.set_x_plane2(SENDER2, self.at(A_S2_X5))
        # (5: also X3, the all-to-all of the absorbed queries in P1: every chip's (5, 9) sends the second half of
        # its queries on link 1 into the second half of its place in the landings, counted in the same word; the
        # query hub stages the two halves on the two sender cores (attn_query_hub.cpp HY4A_X3_SPLIT) and P2's
        # relays wait for two counts a source (attn_relay.cpp HY4A_Q_PARTS). With the per-source counts only.)
        self.x3_parts = 2 if self.link2 >= 5 and not parse_only else 1
        self.root_hold_us = float(os.environ.get("HY4_ATTN_ROOT_HOLD_US", "26" if self.proj_ring == "all" else "0"))
        # act_unicast: the query group's nope units hand their tiles to their head's absorption units by unicasts
        # (fused/projections ProjProgram(act_unicast=True)) instead of four multicasts over the group's rectangle at
        # the same moment. None: the environment's HY4_ATTN_ACT_UNICAST ("1": on).
        if act_unicast is None:
            act_unicast = os.environ.get("HY4_ATTN_ACT_UNICAST") == "1"
        self.act_unicast = bool(act_unicast)
        # post_unicast: the same for the post group (its 4 value units to its 16 o_proj units: 16 writes of 2 KB a
        # value unit instead of one multicast). None: the environment's HY4_ATTN_POST_UNICAST ("1": on).
        if post_unicast is None:
            post_unicast = os.environ.get("HY4_ATTN_POST_UNICAST") == "1"
        self.post_unicast = bool(post_unicast)
        self.proj_kw = dict(
            fmt=fmt,
            defines=list(proj_defines) + ([("HY4_TIMING", "1")] if timing else [])
            # (timing: the units' stream and release stamps in their cores' transport stamp words: proj_reader.cpp,
            # proj_writer.cpp HY4_RD_STAMP; a unit core runs no kernel that stamps there)
            + ([("HY4_RD_STAMP", f"{self.t.word_address(tp.W_STAMP)}u")] if timing else [])
            + ([("HY4_UNIT_SCALE_ONE", "1")] if self.unit_scale_one else []),
        )
        if self.proj_ring is not None:
            self.proj_kw["ring"] = self.proj_ring
        if fidelity != "custom_mm":
            self.proj_kw["fidelity"] = fidelity
        self.pre = self.query = self.post = None
        # (HY4_P1_QA_ROW=1, off by default: PRE_ROW_RECT_SHARED above. So far the cores, the buffers, the streams
        # and the op: the pre hub's hand-over of 8 slots and the fan-out over 4 sources are not built, so the form
        # is the mock's only)
        # (shared-indexer layers only: on one chip the 8 chips' index streams of a full layer are in 5 .. 10 us
        # later than a chip's own are today and the 48-unit group launches 17 us longer: the full sets keep their P1)
        self.qa_row = os.environ.get("HY4_P1_QA_ROW") == "1" and not self.full
        self.pre_row = None
        self.sm = self.kv = self.sel = self.q = self.out = None
        self.keep_out = False
        # the sink peer, [max / sum tile | O = 0], per merge core (not with sink_args)
        self.sink = None if sink_args else tp.core_buffer(mesh_device, MERGE, PART)
        self.sink_peer = None
        self.cache_layer = 0
        self.kv_norm = self.cs = self.positions = self.frames = None
        self.range_start = self.sel_counts = None  # (set_ranges / set_sel_counts)
        self.kv_norm_eps = 1e-6
        if append is not None:
            dram = lambda shape, dtype, layout: ttnn.from_torch(
                torch.zeros(shape, dtype=torch.float32 if dtype == ttnn.bfloat16 else torch.int32),
                dtype=dtype,
                layout=layout,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.cs = dram((1, 1, 32, 4 * L.TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT)  # cos 0, cos 1, sin 0, sin 1
            self.positions = dram((1, 1, 1, 16), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            self.frames = kv_device.FrameTables(mesh_device, [APPEND], rows=rows)
        self.keys = self.key_wb = self.key_h = self.key_frames = self.key_geometry = None
        # key_dry (bring-up): the key core reads and keeps the blocks its rows would go to and writes nothing
        self.key_dry = key_dry
        self.key_rank, self.key_eps = 0, 1e-5
        # index_query (a full layer; PLAN.md section 21.3): P1 writes the scan's query. The pre hub gives the pre
        # group the step's cos / sin tiles (so the index-query tiles' rope dims are valid) and hands the chip's 4
        # index-query tiles to the sender; one more Xa op per chip and chip 22's pool op (the head weights) land on
        # the first idx core; the 8 data-movement processors of the 4 idx cores write the 8 token rows' query tiles into
        # ``Scan.qt`` and their 32 multipliers into the step pages (set_scan) before the chip's P1 ends.
        self.index_query = bool(index_query)
        assert not self.index_query or (full and rows == L.ROWS), "the index query: a full layer, 8 token rows"
        self.scan_qt = self.scan_step = None
        # idx_expect (bring-up only): the arrivals of index-query tiles the idx core waits for, instead of the chips
        # that take part (one more than can come: its wait runs out, the status path of attn_idx_dm.cpp)
        self.idx_expect = None
        if append is not None and full:
            from models.experimental.hy4_preview.tt import frames as tt_frames

            self.key_frames = kv_device.FrameTables(mesh_device, [KEY], rows=L.ROWS)
            # the Hadamard matrix the keys are stored in (tt/frames.py: BF16 entries, as the prefill indexer loads it)
            self.key_h = ttnn.from_torch(
                tt_frames.hadamard(L.IDX_DIM).reshape(1, 1, L.IDX_DIM, L.IDX_DIM),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        # col_order (8 rows): the order in which a chip serves its 7 column ops of X4 (col_sequence). "index": head
        # group 0 first on every chip (every chip of a column then sends to the SAME destination at the same time:
        # the chip of mesh row g gets its 7 payloads g-th, over its two links, and mesh row 7 ends the stage);
        # "rot": the chip of mesh row r serves r + 1, r + 2, ..: at any time every chip of the column receives ONE
        # payload; "alt": r + 1, r - 1, r + 2, r - 2, .., alternating the two directions of the column ring.
        # None: the environment's HY4_ATTN_COL_ORDER, else "index".
        import os as _os

        # early_queries (8 rows on an 8-row layout): X3's arrivals are counted per source chip (words 0..3 of the
        # landing core instead of W_QARR) and P2's attention cores read a chip's pieces of their query pages when
        # that chip's queries have landed (attn_relay.cpp HY4A_EARLY_Q, sm_attn_io.cpp SM_LAYER_EARLY) instead of
        # all 288 pieces a page after the last landing. None: the environment's HY4_ATTN_EARLY_Q ("1": on).
        # What reads W_QARR from outside (fused/model: the canary's counters, test_chain's filter of P1's leftovers)
        # must then look at words 0..3 of the landing cores.
        if early_queries is None:
            early_queries = _os.environ.get("HY4_ATTN_EARLY_Q") == "1"
        self.early_q = bool(early_queries) and rows == L.ROWS and self.lay.cap == L.ROWS
        # lane_fold (8 rows): four chips' statistic tiles of Xa land in one Float32 page of the query hub's lane
        # landing (chip c: face c % 4 of page c / 4; the op sends the tile's 1,024 B instead of a 4 KB page) and the
        # hub's compute kernel adds only the lane sums (attn_lane_sum.cpp HY4A_LANE_FOLD): 8 unpacks and 64 unit
        # adds instead of 32 and 31 full-tile adds. Another order of the Float32 adds than chip order.
        # History: it passed in P1 alone, and the first P1 + P2 trace with it on 32 chips left one chip stalled and the
        # Galaxy had to be reset (2026-11-26 02:56 UTC, log g50a_fold_a; the cause was never established). Since then
        # (tests/test_lane_fold.py; logs g50b_fold_*, g50b_foldr_*, each job alone with a 15 s operation timeout): the
        # chain P1 | scan | merge | cut | P2 with the fold passed on one chip (19,216 traced steps), a row pair, a
        # column pair and a column of 8 (4,816 each) and 32 chips (1,456), without and with the Stack's switches, and
        # the half's traced latency, the test that hung, passed with it (219.4 us against 226.4). The hub's wait for
        # the folded sum is bounded (attn_query_hub.cpp, status 0xF01D). Off by default; HY4_ATTN_LANE_FOLD=1 turns it
        # on where the argument is not given.
        if lane_fold is None:
            lane_fold = _os.environ.get("HY4_ATTN_LANE_FOLD") == "1"
        self.lane_fold = bool(lane_fold) and rows == L.ROWS and self.lay.cap == L.ROWS  # (never run on a 16-row layout)
        # xa1 (8 rows on an 8-row layout, with the folded lane sum; HY4_P1_XA1=1 where the argument is not given): Xa
        # as ONE sender op a chip instead of 2 to 4 (q_a, the statistic tile, the pool tile, the index tiles). Xa's
        # time follows the number of ops, not the bytes (goal50/p1/NOTES.md 1.1: about 5 us an op: every op is a
        # packet of every chip through every row link's router). The payload lands in a slot of the chip on the query
        # hub core, and a data-movement kernel on that core's second processor (kernels/attn_xa_fan.cpp) copies each
        # chip's pieces to where the separate ops land them, as the chips arrive, and then adds the counts the
        # consumers wait for: the hubs', the units', the append's, the key's and the idx kernels' text and waits are
        # unchanged, and every landing holds the same bytes.
        if xa1 is None:
            xa1 = _os.environ.get("HY4_P1_XA1") == "1"
        self.xa1 = bool(xa1) and self.lane_fold
        if self.qa_row:
            assert self.xa1 and self.rows == L.ROWS and self.topo.whole_mesh, (self.xa1, self.rows, len(self.topo.chips))
            assert A_PRE_ROW >= A_PRE_XARM + 128 and (A_PRE_ROW - A_PRE_OUT) % ROW_TILE == 0
            assert A_XA_ROW >= A_X3 + QUERY_OUT and A_XA_ROW + self.topo.mesh_shape[0] * XA1_FULL <= A_COL + 2 * GROUP_BYTES
        # xstream (8 rows on an 8-row layout, the broadcast as one op; HY4_P1_XSTREAM=1 where the argument is not
        # given): the pre hub forwards x to its units packet by packet WHILE X1 lands instead of multicasting the
        # 98 KB after the last packet (2.4 us on every chip, on P1's critical path). A packet's range is known to
        # have landed by a sentinel in its last word, written by the hub at the end of the launch before
        # (attn_pre_hub.cpp HY4A_X_STREAM has the rule and the fallback). The hub's own copy of x in the arena then
        # has those words replaced after a launch: read_p1 puts the kept words back.
        if xstream is None:
            xstream = _os.environ.get("HY4_P1_XSTREAM") == "1"
        self.xstream = bool(xstream) and rows == L.ROWS and self.lay.cap == L.ROWS and self.x_planes == 1
        # x1_chunk (HY4_P1_X1_CHUNK=<bytes>, a multiple of 64 below the fabric's packet; the broadcast as one op): the
        # bytes of a packet of X1. A router forwards a packet when it has it whole, so the chips at the end of the
        # walks (6 hops) have x (hops - 1) packet times behind the root's neighbours: 5 us with the fabric's largest
        # packet (12,352 B at 12.5 KB/us), and every chip's Xa ends when the LAST chip's q_a has come back
        # (goal50/p1/NOTES.md). Smaller packets shorten that skew; the root's send stays the link's 8 us as long as
        # the sender and the routers keep up with the packet rate. None / 0: the fabric's largest packet.
        if x1_chunk is None:
            x1_chunk = int(_os.environ.get("HY4_P1_X1_CHUNK", "0"))
        self.x1_chunk = int(x1_chunk) if x1_chunk and self.x_planes == 1 and rows == L.ROWS else 0
        assert self.x1_chunk % 64 == 0 and self.x1_chunk <= self.t.chunk, (self.x1_chunk, self.t.chunk)
        self.x_packet = self.x1_chunk or min(self.t.chunk, self.lay.payload)  # the bytes of a packet of X1
        # HY4_P1_X3_CHUNK (bytes, a multiple of 64 at most the fabric's packet; unset / 0: the transport's packet): the
        # bytes of a packet of X3 (a chip's 18,432 B of queries to every chip: 12,352 + 6,080 B as it is). A packet
        # is stored and forwarded whole at every hop, so the last chip's queries are (hops - 1) times the LARGEST
        # packet's time behind the neighbours'; three packets of 6,144 B halve that for one more packet a route on
        # the sender (goal50/links2: 0.14 us a packet and route). A parameter of the op: no kernel text changes,
        # the landings and their counts are the op's as before. Off by default.
        self.x3_chunk = int(os.environ.get("HY4_P1_X3_CHUNK", "0")) if rows == L.ROWS else 0
        assert self.x3_chunk % 64 == 0 and self.x3_chunk <= self.t.chunk, (self.x3_chunk, self.t.chunk)
        # x_own (HY4_P1_X_OWN=1; 8 rows, the broadcast as one op, more than one chip): the ROOT's own copy of x is
        # written by its 16 site cores, each its shard straight into the root's pre hub (fused/ihc_site
        # NormOut.own_hub), and the broadcast op has no own slot. The sender core pushes x through its one NoC
        # interface once a route (4 x 98 KB) and, in the default form, a fifth time for the own copy BEFORE the
        # routes' packets: X1 is bound by that core (goal50/p1/NOTES.md, 04:10). The root's pre hub then gets its x
        # as 16 writes in any order: it does not forward while x lands (no sentinel rule there), it waits for the
        # count, which site core 0 adds when every shard is acknowledged.
        if x_own is None:
            x_own = _os.environ.get("HY4_P1_X_OWN") == "1"
        self.x_own = (
            bool(x_own)
            and rows == L.ROWS
            and self.lay.cap == L.ROWS
            and self.x_planes == 1
            and len(self.topo.chips) > 1
        )
        assert not self.xstream or (self.lay.payload - 1) // self.x_packet <= 30, "the arm cell keeps 30 words"
        # cb_over (HY4_ATTN_CB_OVER; default: on a 16-row layout): P2's attention cores hold their query pages and
        # partial buffers in the arena, in the range no core of the S-blocks has a role in: above the pre hub's, the
        # query hub's, the second site's and the idx cores' ranges (the pre hub's gate and the second site's streams
        # stay through P2; the rest is P1's and is written again by the next P1). The largest buffer set of the layer
        # is an attention core's in P2 (772,800 B at 16 rows, 729,792 B for the 8-row set), and on the 16-row layout
        # it does not fit beside the serving model's tensors; this takes 212,992 / 204,800 B off it.
        lay = self.lay
        self.cb_over = None
        if lay.cap != L.ROWS and _os.environ.get("HY4_ATTN_CB_OVER", "1") == "1":
            # what an S-block core keeps through P2 on a 16-row layout: an attention core's final partials
            # [0, 17,408), the second site's rows (.. s2_end), the pre hub's gate (in its output, below s2_end).
            # The K buffer (two chunks, 294,912 B: the largest buffer of the reader cores and of the attention
            # cores) goes to the arena's end, a partial buffer between the second site's end and it.
            k_bytes = 2 * (128 // L.TILE) * (L.LATENT // L.TILE) * 2048
            k_at = lay.arena - k_bytes
            low = -(-max(lay.s2_end, lay.pre_stat + 2 * lay.row_tile) // 4096) * 4096
            assert lay.pre_out >= lay.cap // L.ROWS * PART and k_at >= low, (lay.pre_out, k_at, low)
            self.cb_over = dict(k=k_at, small=(low, k_at - low))
        self.col_order = col_order or _os.environ.get("HY4_ATTN_COL_ORDER", "index")
        self.col_bal = int(_os.environ.get("HY4_ATTN_COL_BAL", "0")) if rows == L.ROWS and self.link2 else 0
        assert self.col_bal in (0, 1, 4), self.col_bal
        assert self.col_order in ("index", "rot", "alt"), self.col_order
        if self.x4 in (
            "col2",
            "push",
        ):  # (two lanes: the nearest partner on each side first, so every chip ends together)
            self.col_order = "alt"
        self._check_cores()
        self._programs = {}
        self._shadow = None
        ttnn.synchronize_device(mesh_device)

    # ------------------------------------------------------------------------------------------ construction
    def at(self, offset) -> int:
        """The L1 address of arena offset ``offset`` (on whichever core uses it)."""
        assert 0 <= offset < self.lay.arena and offset % 64 == 0, offset
        return self.arena_address + offset

    def aword(self, index) -> int:
        return self.words_address + 4 * index

    @staticmethod
    def _share(w):
        """A chip's share with a pool column on every chip (zero where it has none), so that the 32 chips' unit
        lists are the same."""
        w = dict(w)
        w.setdefault("pool", torch.zeros(HIDDEN, L.TILE))
        return w

    def _group(self, build, units_of, lw, rect, hub, offsets, cores=None, stream=None, extra_defines=(), **kw):
        """A projection group for the whole mesh: its units on the first cores of ``rect`` (the hub aside), its hub
        buffers at arena ``offsets`` on ``hub``, its stream a mesh tensor with a shard per chip."""
        fmt = self.fmt
        if stream is not None:  # (stream: the weight stream another program set of the layer already holds)
            weights = stream
        else:
            shards, rows = [], 0
            streams = []
            for chip in range(self.mesh.get_num_devices()):
                streams.append(P.unit_stream(units_of(self.chip_share(lw, chip)), fmt))
                rows = max(rows, streams[-1].shape[0])
            for one in streams:
                if one.shape[0] < rows:
                    one = torch.cat((one, torch.zeros(rows - one.shape[0], one.shape[1])), dim=0)
                shards.append(P.host_shard(one, fmt))
            weights = P.mesh_stream(self.mesh, shards)
        share = self.chip_share(lw, 0)
        n_units = len(units_of(share))
        cores = ([c for c in rect_cores(rect) if c != tuple(hub)] if cores is None else list(cores))[:n_units]
        assert len(cores) == n_units, (len(cores), n_units)
        (x0, y0), (x1, y1) = rect
        prog = build(
            self.mesh,
            share,
            cores=cores,
            hub=tuple(hub),
            rect=(x0, y0, x1, y1),
            hub_buffers={k: self.at(v) for k, v in offsets.items()},
            weights=weights,
            **dict(self.proj_kw, defines=self.proj_kw["defines"] + list(extra_defines)),
            **kw,
        )
        need = prog.hub_buffer_bytes()
        spans = sorted(
            (offsets[k], offsets[k] + need[k], k) for k in need if not (k == "stat" and offsets[k] == offsets["out"])
        )
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), f"hub buffers overlap: {spans}"
        prog.offsets = dict(offsets)
        return prog

    def row_slots(self, coord):
        """HY4_P1_QA_ROW: the chips whose share of Xa's payload the chip at ``coord`` (of the root's mesh row)
        computes, in slot order: the chips of its mesh column, by mesh row."""
        return [self.topo.chip((r, coord[1])) for r in self.topo.rows]

    def _pre_row(self, lw):
        """The pre group of the chips of the root's mesh row (HY4_P1_QA_ROW=1; PRE_ROW_RECT_SHARED above): for the
        whole mesh as every group (one descriptor), its stream a mesh tensor that holds the 8 chips' unit streams
        on the 4 chips of that row and zeros on the others (a mesh tensor has one shape)."""
        lay, topo = self.lay, self.topo
        rect = PRE_ROW_RECT_FULL if lw.full else PRE_ROW_RECT_SHARED
        slot_tiles = (XA1_FULL if lw.full else XA1_SHARED) // ROW_TILE
        first_tile = (A_PRE_ROW - lay.pre_out) // ROW_TILE
        # (HY4_P1_QA_ROW_GATE_HOLD_US: the gate units' streams of these chips wait that long after P1's start: the
        # chip reads 8 chips' streams where a chip reads one's, and the gate is due last)
        hold = float(os.environ.get("HY4_P1_QA_ROW_GATE_HOLD_US", "0"))
        units_of = lambda coord: P.pre_row_units(
            [self.chip_share(lw, chip) for chip in self.row_slots(coord)],
            self.chip_share(lw, topo.chip(coord)),
            slot_tiles,
            first_tile,
            gate_done=1,
            gate_hold_us=hold,
        )
        streams = {c: P.unit_stream(units_of(c), self.fmt) for c in topo.chips if c[0] == topo.root[0]}
        zero = None
        shards = []
        for c in topo.chips:
            if c in streams:
                shards.append(P.host_shard(streams[c], self.fmt))
            else:
                zero = P.host_shard(torch.zeros_like(streams[topo.root]), self.fmt) if zero is None else zero
                shards.append(zero)
        units = units_of(topo.root)
        (x0, y0), (x1, y1) = rect
        cores = [c for c in rect_cores(rect) if c != tuple(PRE_HUB)]
        assert len(units) <= len(cores), f"{len(units)} units, {len(cores)} cores beside the hub in {rect}"
        prog = P.ProjProgram(
            self.mesh,
            units,
            P.PRE_X_TILES,
            first_tile + len(self.row_slots(topo.root)) * slot_tiles,
            P.IDX_TILES * len(self.row_slots(topo.root)) if lw.full else 0,
            cores=cores[: len(units)],
            hub=tuple(PRE_HUB),
            rect=(x0, y0, x1, y1),
            hub_buffers=dict(
                x=self.at(lay.pre_x),
                out=self.at(lay.pre_out),
                stat=self.at(A_PRE_ROW) + 4 * ROW_TILE,
                meta=self.at(lay.pre_meta),
                status=self.at(lay.pre_status),
            ),
            weights=P.mesh_stream(self.mesh, shards),
            act_unicast=True,
            **self.proj_kw,
        )
        prog.rect_cores = rect
        return prog

    def _check_cores(self):
        site = {(c.x, c.y) for c in self.site.cores}
        roles = {
            "pre": set(rect_cores(PRE_RECT)),
            "query": set(rect_cores(QUERY_RECT)),
            "sender": {SENDER},
            "site": site,
            "appends and the index query": {APPEND, KEY, *IDX_CORES},
        }
        if self.site2 is not None:
            roles["site2"] = {(c.x, c.y) for c in self.site2.cores}
        names = list(roles)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                assert not (roles[a] & roles[b]), f"core roles overlap: {a} and {b}: {roles[a] & roles[b]}"

    # ------------------------------------------------------------------------------------------ weights
    def chip_share(self, lw, chip):
        return self._share(L.chip_weights(lw, chip))

    def scaled(self, lw: L.LayerWeights) -> L.LayerWeights:
        """lw as the groups' streams hold it: with latent_scale folded into w_k and w_v (lw itself otherwise)."""
        if self.latent_scale is None:
            return lw
        return dataclasses.replace(lw, w_k=lw.w_k * self.latent_scale, w_v=lw.w_v * self.latent_scale)

    def set_weights(self, lw: L.LayerWeights, free=True):
        """The layer's projections (layout.layer_weights WITHOUT the input norm's weight folded in: x arrives
        normalised) as one mesh stream per group, a shard per chip, packed on the host: a stream holds
        layout.stored(w, fmt), which the tests' "exact arithmetic on the stored weights" is taken on.
        free=False: the groups set before stay allocated (a LayerSet taken with layer_set() owns them)."""
        assert lw.full == self.full
        # A second program set (host=) reads the streams its host's groups hold ONLY when the host was given this
        # very weights object (the same layer, the same latent_scale); any other object gets streams of its own.
        # streams_from records the weights object the streams this set reads were packed from: a test compares it
        # with the weights its reference uses (a set that ran on other weights than it was given must not pass).
        was_shared = getattr(self, "shared_streams", False)
        self.shared_streams = (
            self.host is not None
            and self.host.pre is not None
            and getattr(self.host, "lw", None) is lw
            and self.host.latent_scale == self.latent_scale
        )
        self.lw = lw
        self.streams_from = self.host.streams_from if self.shared_streams else lw
        assert self.streams_from is lw, "a program set's streams must come from the weights object it was given"
        lw = self.scaled(lw)
        for prog in (self.pre, self.query, self.post):
            if prog is not None and free:
                if not was_shared:
                    ttnn.deallocate(prog.weights)
                ttnn.deallocate(prog.go)
        lay = self.lay
        rows_kw = {} if self.rows == L.ROWS else dict(rows=self.rows)
        # (a second program set reads the streams the host's groups hold: the same weights, the same stream format)
        held = (lambda name: getattr(self.host, name).weights) if self.shared_streams else (lambda name: None)
        if self.qa_row:
            if free and self.pre_row is not None:
                ttnn.deallocate(self.pre_row.weights)
            self.pre_row = self._pre_row(lw)
        self.pre = self._group(
            P.pre_gate_program if self.qa_row else P.pre_program,
            (lambda w: P.pre_gate_units(w, gate_done=1)) if self.qa_row else (lambda w: P.pre_units(w, gate_done=1)),
            lw,
            PRE_RECT,
            PRE_HUB,
            dict(x=lay.pre_x, out=lay.pre_out, stat=lay.pre_stat, meta=lay.pre_meta, status=lay.pre_status),
            gate_done=1,
            stream=held("pre"),
            # (the two pre groups of the form share their go words: a chip runs one of them)
            **(dict(go=self.pre_row.go) if self.qa_row else {}),
            # (HY4_ATTN_MEASURE=pre_nomath: A MEASUREMENT ONLY (wrong q_a): the pre units without their matmul
            # blocks, proj_compute_hifi.cpp HY4_NO_MATH: what a layer gains at most from a faster q_a unit)
            extra_defines=(
                [("HY4_NO_MATH", "1")] if "pre_nomath" in os.environ.get("HY4_ATTN_MEASURE", "").split(",") else []
            ),
            **rows_kw,
        )
        self.query = self._group(
            P.query_program,
            P.query_units,
            lw,
            QUERY_RECT,
            QUERY_HUB,
            dict(x=lay.q_x, out=lay.q_out, stat=lay.q_out, meta=lay.q_meta, status=lay.q_status),
            stream=held("query"),
            act_unicast=self.act_unicast,
            **rows_kw,
        )
        self.post = self._group(
            P.post_program,
            lambda w: P.post_units(w, o_ct=POST_O_CT),
            lw,
            POST_RECT,
            POST_HUB,
            dict(x=lay.post_x, out=lay.post_out, stat=lay.post_out, meta=lay.post_meta, status=lay.post_status),
            cores=POST_CORES,
            o_ct=POST_O_CT,
            stream=held("post"),
            act_unicast=self.post_unicast,
            # (16 rows: the o_proj units write the output as two 8-row payloads, rows 0..7 then rows 8..15)
            extra_defines=[("HY4_OUT_SPLIT", f"{lay.payload // 2}u")] if self.rows != L.ROWS else [],
            **rows_kw,
        )
        self._programs = {}
        if self.append is not None:  # the layer's kv norm weight goes where the latent row is finished
            from models.experimental.hy4_preview.reference.attention import AttentionConfig

            if free and self.kv_norm is not None:
                ttnn.deallocate(self.kv_norm)
            self.set_kv_norm(lw.kv_norm, AttentionConfig().norm_eps)
            if self.full:  # the key LayerNorm's weight and bias go where the key row is finished
                from models.experimental.hy4_preview.reference.indexer import IndexerConfig

                if free and self.key_wb is not None:
                    ttnn.deallocate(self.key_wb)
                self.set_key_norm(lw.key_norm_w, lw.key_norm_b, IndexerConfig().norm_eps)
        ttnn.synchronize_device(self.mesh)

    def set_cache(self, cfg: SL.SparseMlaConfig, kv, sel, layer, keep_out=False):
        """The KV storage (the prefill stack's packed rows, one mesh tensor), the selection table (uint32
        [1, 1, 1 + users, topk] per chip: sparse_mla's contract) and the layer's index in the storage's slots.
        keep_out: the attention cores also write their partials to the ``out`` tensor (tests)."""
        # (HY4_SM_CONVERTERS=2: both reader / converter cores of an S-block work, the second one's slabs relayed through
        # the first one's K sender when HY4_SM_K_RELAY=1: sparse_mla kernels/sm_mcast.cpp SM_K_RELAY)
        if os.environ.get("HY4_SM_CONVERTERS") == "2" and cfg.converters != 2:
            cfg = dataclasses.replace(cfg, converters=2)
        if self.sm is None or self.sm.cfg != cfg:
            self.sm = SparseMla(cfg, self.mesh, k_first=True, frames=True if self.reader_frames else None)
            dram = lambda n, w: ttnn.from_torch(
                torch.zeros(1, 1, n, w),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.q = dram(cfg.users * cfg.head_groups, self.sm.q_page_values)  # not read in a layer program
            self.out = dram(cfg.users * cfg.head_groups, self.sm.out_page_values)  # status pages (and partials)
        self.kv, self.sel, self.cache_layer, self.keep_out = kv, sel, int(layer), keep_out
        self._programs = {}
        if self.append is not None:
            self.set_frames()

    def page16(self, values=None, starts=False):
        """A DRAM tensor of one page of 16 uint32 on every chip (the form of the positions page): for set_ranges'
        starts and set_sel_counts' counts. values: 8 or 16 ints, or per chip a list of them (default zeros).
        starts=True: the STARTS page of set_ranges: 8 values, token row u's in word 8 + u (words 0..7 are not read)."""
        if values is None:
            values = [0] * 16
        if starts:
            assert not isinstance(values[0], (list, tuple)) and len(values) == 8
            values = [0] * 8 + list(values)
        chips = int(self.mesh.shape[0]) * int(self.mesh.shape[1])
        per_chip = values if isinstance(values[0], (list, tuple)) else [values] * chips
        shards = []
        for v in per_chip:
            page = torch.zeros(16, dtype=torch.int64)
            page[: len(v)] = torch.as_tensor(list(v), dtype=torch.int64)
            page = torch.where(page >= 1 << 31, page - (1 << 32), page).to(torch.int32).reshape(1, 1, 1, 16)
            shards.append(ttnn.from_torch(page, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
        return ttnn.to_device(
            ttnn.from_host_shards(shards, self.mesh.shape), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def set_ranges(self, starts):
        """The RANGE form of the selection for the P2 descriptors built from here on (sparse_mla attend_program
        ranges=): token row u attends to the newest positions [max(start_u, top_u + 1 - 2048), top_u] of its
        conversation; top_u is its own position, word u of ``self.positions`` AS IT IS WHEN THE DESCRIPTOR IS BUILT
        (the appends' page: 0xFFFFFFFF an idle row; give a layer its own positions tensor by setting the attribute
        before p2), start_u word 8 + u of ``starts`` (page16(values, starts=True): the first position the layer has an
        entry for, written when a row is bound; a host write of 64 B a chip, the 8 values in words 8..15). The selection table is then not read in P2 (set_cache's ``sel`` only gives the
        accessors their arguments). None: the table form again. Like ``sel`` this is not a LayerSet field: whoever
        builds a layer's P2 sets it before."""
        self.range_start, self.sel_counts = starts, None
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p2"}

    def set_sel_counts(self, counts):
        """The count row of the selection from a page of its own (page16: word u = token row u's count on the chip)
        instead of row 0 of the table; the id rows stay the table's (e.g. a static identity table for contexts below
        the top-k, of which only the counts move). None: the table's row 0 again."""
        self.sel_counts, self.range_start = counts, None
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p2"}

    def set_sink(self, sink, new=False):
        """sink [64]: the layer's per-head sink logit. The merge cores of a chip get the peer of the chip's head
        group (its mesh row): max = BF16(sink / scale), sum = 1, O = 0. new (tensor form): a tensor of its own
        for this sink (the one set before belongs to a LayerSet)."""
        if new and not self.sink_args:
            self.sink = tp.core_buffer(self.mesh, MERGE, PART)
            self._programs = {k: v for k, v in self._programs.items() if k[0] != "p2"}
        scale = self.sm.cfg.scale if self.sm is not None else 1.0 / 16.0
        peer = (sink.float() / scale).to(torch.bfloat16).float()
        self.sink_peer = peer
        if self.sink_args:  # (runtime arguments of the merge cores: the descriptors hold them)
            self._programs = {k: v for k, v in self._programs.items() if k[0] != "p2"}
            return
        shards = []
        for chip in range(self.mesh.get_num_devices()):
            g = chip // 4
            ms = torch.zeros(L.ROWS, L.TILE)
            ms[:, 0], ms[:, 1] = peer[8 * g : 8 * g + 8], 1.0
            page = torch.zeros(PART // ROW_TILE, ROW_TILE // 2)
            page[0] = SL.pack_tiny(ms)
            shards.append(
                ttnn.from_torch(page.repeat(len(MERGE), 1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            )
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, self.mesh.shape), self.sink)

    # ------------------------------------------------------------------------------------------ a layer's set
    def layer_set(self) -> LayerSet:
        """The set that is current (what set_weights / set_sink / set_site / set_cache put there), as an object. Give
        it to p1 / p2 / run_p1 / run_p2 as ``layer``; set the next layer with set_weights(lw, free=False)."""
        return LayerSet(**{k: getattr(self, k) for k in LayerSet.FIELDS})

    @contextlib.contextmanager
    def _bound(self, layer):
        """The layer's set in place of the current one while a descriptor is built."""
        keep = {k: getattr(self, k) for k in LayerSet.FIELDS}
        keep_programs = self._programs
        try:
            for k in LayerSet.FIELDS:
                setattr(self, k, getattr(layer, k))
            self._programs = layer.programs
            yield
        finally:
            for k, v in keep.items():
                setattr(self, k, v)
            self._programs = keep_programs

    def release_set(self, layer):
        """Free a set's own tensors (its groups' streams and go words, its norm weight, its sink tensor)."""
        tensors = [layer.gamma] + ([layer.sink] if layer.sink is not self.sink else [])
        tensors += [layer.key_wb] if layer.key_wb is not self.key_wb else []
        for prog in (layer.pre, layer.query, layer.post):
            if prog is not None and prog not in (self.pre, self.query, self.post):
                tensors += [prog.weights, prog.go]
        if layer.pre_row is not None and layer.pre_row is not self.pre_row:  # (its go words are the pre group's)
            tensors += [layer.pre_row.weights]
        for tensor in tensors:
            if tensor is not None and tensor is not self.gamma:
                ttnn.deallocate(tensor)
        layer.programs = {}

    def set_site(self, sites, site_index, gamma):
        """``sites`` [(fn, base, scale), ...]: the iHC sites in the DRAM table (``site_index``: this layer's
        attention site), ``gamma``: the input norm's weight [6144]."""
        self.site_index = site_index
        if self.rows != L.ROWS:
            # (16 rows: both sites take the norm's weight from the table: no L1 tensor per norm on either's cores)
            self.table = self.site.site_table(sites, gammas=[gamma] * len(sites))
            self.gamma = None
        else:
            self.table = self.site.site_table(sites)
            self.gamma = self.site.gamma_to_device(gamma)
        self._programs = {}
        ttnn.synchronize_device(self.mesh)

    # ------------------------------------------------------------------------------------------ program P1
    def noc_word(self, core) -> int:
        return self.t.noc_word(core)

    def _all_routes(self, coord):
        """From ``coord`` to every other chip that takes part: the four mesh branches, or unicasts on a part of
        the mesh."""
        topo = self.topo
        rows, cols = topo.mesh_shape
        if topo.whole_mesh and rows > 1 and cols > 1:
            return mesh_branches(topo.mesh_shape, coord)
        others = [c for c in topo.chips if c != tuple(coord)]
        assert len(others) <= cl.PACKET_HEADERS_PER_RISC
        return [unicast(c) for c in others]

    def _norm_out(self, block=None):
        """block (16 rows): the site of token rows 8 block .. 8 block + 7; both count their shards on site core 0 of
        block 0, which makes the broadcast's op ready."""
        sender, staging, ready, bit = self.t.x_source_args()
        blocks = {}
        if block is not None:
            c = self.site.cores[0]
            blocks = dict(block=block, blocks=self.rows // L.ROWS, gather_core=self.noc_word((c.x, c.y)))
        if self.x_planes == 2:  # the second half of x through the root's second sender core
            assert block is None
            sender2, staging2, ready2, bit2 = self.t.x_source2_args()
            half = len(self.site.cores) // 2
            assert half * (self.lay.payload // len(self.site.cores)) == self.t.payload_full // 2
            blocks = dict(sender2=sender2, staging2=staging2, ready2=ready2, ready_bit2=bit2, split=half)
        if self.x_own:
            assert block is None and self.x_planes == 1
            blocks = dict(
                own_hub=self.noc_word(PRE_HUB), own_x=self.at(self.lay.pre_x), own_count=self.t.word_address(tp.W_X)
            )
        return NormOut(
            **blocks,
            gamma=self.gamma,
            xn=self.xn if not block else self.site2_views["xn"],
            sender=sender,
            staging=staging,
            ready=ready,
            ready_bit=bit,
            gather=self.t.word_address(tp.W_GATHER),
            status=self.t.word_address(tp.W_STATUS),
            wait_limit=self.t.wait_limit,
            stamps=self.t.word_address(tp.W_STAMP) if self.timing else 0,
        )

    def _wrap_hub(self, prog, desc, source, extra_rt, named_ct=(), defines=()):
        hub = desc.kernels[0]
        assert str(hub.kernel_source).endswith("proj_hub.cpp"), hub.kernel_source
        hub.kernel_source = str(KERNEL_DIR / source)
        hub.defines = list(hub.defines) + self.defines + list(defines)
        hub.compiler_include_paths = self.include_paths
        if named_ct:
            hub.named_compile_time_args = list(named_ct)
        a = prog.hub_addr
        hub.runtime_args[prog.hub.x][prog.hub.y] = [a["x"], a["meta"], a["status"], prog.go.buffer_address()] + list(
            extra_rt
        )

    def _p1_chip(self, coord, post):
        lay = self.lay
        topo, t = self.topo, self.t
        coord = tuple(coord)
        chip, root = topo.chip(coord), coord == topo.root
        present = len(topo.chips)
        ready = t.word_address(tp.W_READY)
        sender = Sender(
            self.mesh,
            coord,
            SENDER,
            ready,
            self.wait_limit,
            parse_page=tp.address(self.parse) if self.parse_only else None,
        )
        if root:
            op_x = t.broadcast_op(sender, self.x_planes)
            if self.x1_chunk:  # (the op as the transport builds it, in smaller packets)
                sender.ops[op_x] = sender.ops[op_x][:2] + (self.x1_chunk,) + sender.ops[op_x][3:]
            if self.x_own:  # (the op without an own slot: the site cores write the root's copy and count it)
                assert sender.ops[op_x][6] and sender.ops[op_x][7] is True
                sender.ops[op_x] = sender.ops[op_x][:7] + (False,)
        routes = self._all_routes(coord)
        # (row_tile: a [rows, 32] BF16 tile. The pre hub puts the statistic tile 4 row tiles into Xa's staging; it
        # travels as a Float32 page whose first quarter (16 rows: half) it is; the rest of the page is added lane
        # by lane beside it on the query hub and read by nobody)
        row_tile, query_out = lay.row_tile, lay.query_out
        assert self.rows != L.ROWS or (4 * row_tile, query_out) == (2048, QUERY_OUT)
        xa1 = self.xa1
        # (qa_row: this chip of the root's mesh row computes Xa's payload of its mesh column: one op of 8 slots
        # into that column's 8 slots on the query hub core, counted in the column's cell; the other chips: no op)
        row_src = self.qa_row and coord[0] == topo.root[0]
        pre = self.pre_row if row_src else self.pre
        if self.qa_row:
            xa1_bytes = XA1_FULL if self.index_query else XA1_SHARED
            xa_bits = 0
            if row_src:
                n_slots = len(self.row_slots(coord))
                op_xa = sender.op(
                    self.at(A_XA_ROW),
                    n_slots * xa1_bytes,
                    min(t.chunk, n_slots * xa1_bytes),
                    QUERY_HUB,
                    self.at(A_XA1_SLOTS) + coord[1] * n_slots * xa1_bytes,
                    self.at(A_XA1_CNT + 64 * coord[1]),
                    routes,
                    own=True,
                )
                xa_bits = Sender.bit(op_xa)
        elif xa1:
            # ONE op: the head of the staging as the pre hub fills it, into the chip's slot on the query hub core,
            # counted in the chip's own word there (attn_xa_fan.cpp)
            xa1_bytes = XA1_FULL if self.index_query else XA1_SHARED
            assert (2 * row_tile, STAT_PAGE // 4, P.IDX_TILES * row_tile) == (1024, 1024, XA1_FULL - XA1_SHARED)
            op_xa = sender.op(
                self.at(lay.xa),
                xa1_bytes,
                min(t.chunk, xa1_bytes),
                QUERY_HUB,
                self.at(A_XA1_SLOTS) + chip * xa1_bytes,
                self.at(A_XA1_CNT + 64 * chip),
                routes,
                own=True,
            )
        else:
            op_qa = sender.op(
                self.at(lay.xa),
                2 * row_tile,
                2 * row_tile,
                QUERY_HUB,
                self.at(lay.q_x) + 2 * chip * row_tile,
                self.aword(W_QA),
                routes,
                own=True,
            )
            stat_bytes = STAT_PAGE // 4 if self.lane_fold else STAT_PAGE
            op_stat = sender.op(
                self.at(lay.xa) + 4 * row_tile,
                stat_bytes,
                stat_bytes,
                QUERY_HUB,
                self.at(lay.q_lanes) + self.lane_slot(chip),
                self.aword(W_LANES),
                routes,
                own=True,
            )
        # (x3_parts = 2: the first half from this sender, the second from the chip's second sender core on link 1)
        x3_split = self.x3_parts == 2 and self.early_q and bool(routes)
        x3_first = query_out // 2 if x3_split else query_out
        op_x3 = sender.op(
            self.at(lay.x3),
            x3_first,
            min(self.x3_chunk or t.chunk, x3_first),
            MERGE[chip // 4],
            self.at(lay.m_query) + (chip % 4) * query_out,
            self.aword(chip % 4 if self.early_q else W_QARR),
            routes,
            own=True,
        )
        second = None
        if x3_split or (root and self.x_planes == 2):
            second = Sender(self.mesh, coord, SENDER2, ready, self.wait_limit, link=1)
            if root and self.x_planes == 2:
                t.broadcast_op2(second)
        x3_args = []
        if x3_split:
            assert x3_first % 64 == 0 and A_S2_X3 + query_out - x3_first <= A_S2_COL[0]
            op_x3b = second.op(
                self.at(A_S2_X3),
                query_out - x3_first,
                min(self.x3_chunk or t.chunk, query_out - x3_first),
                MERGE[chip // 4],
                self.at(lay.m_query) + (chip % 4) * query_out + x3_first,
                self.aword(chip % 4),
                routes,
                own=True,
            )
            x3_args = [self.noc_word(SENDER2), self.at(A_S2_X3), Sender.bit(op_x3b), x3_first]
        if not self.qa_row:
            xa_bits = Sender.bit(op_xa) if xa1 else Sender.bit(op_qa) | Sender.bit(op_stat)
        # the chip's pool tile: a tile column of the raw latent row to the append core of every chip, or (full
        # layers, chips 18..21) of the raw index key to the key core of every chip. (Chip 22's tile, the head
        # weights, has no op yet: PLAN.md section 21.)
        pool = L.pool_of(chip, self.full) if self.append is not None else None
        has_pool = pool is not None and pool[0] in ("kv", "key")
        if has_pool and not xa1:
            core, landing = (APPEND, lay.ap_raw) if pool[0] == "kv" else (KEY, lay.key_raw)
            op_pool = sender.op(
                self.at(lay.xa) + 2 * row_tile,
                row_tile,
                row_tile,
                core,
                self.at(landing) + pool[1] * row_tile,
                self.aword(W_POOL),
                routes,
                own=True,
            )
            xa_bits |= Sender.bit(op_pool)
        if self.index_query:
            # chip 22's pool tile, the head weights [token rows, 32 heads], and every chip's 4 index-query tiles: to
            # the idx core of every chip
            if (L.pool_of(chip, True) or ("", 0))[0] == "head_w":
                assert not has_pool
                has_pool = True
            if (L.pool_of(chip, True) or ("", 0))[0] == "head_w" and not xa1:
                op_w = sender.op(
                    self.at(lay.xa) + 2 * row_tile,
                    row_tile,
                    row_tile,
                    IDX,
                    self.at(lay.idx_w),
                    self.aword(W_IDXW),
                    routes,
                    own=True,
                )
                xa_bits |= Sender.bit(op_w)
            idx_bytes = P.IDX_TILES * row_tile
            if not xa1:
                op_idx = sender.op(
                    self.at(lay.xa) + XA_IDX_TILE * row_tile,
                    idx_bytes,
                    idx_bytes,
                    IDX,
                    self.at(lay.idx_land) + chip * idx_bytes,
                    self.aword(W_IDX),
                    routes,
                    own=True,
                )
                xa_bits |= Sender.bit(op_idx)

        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        io = []
        # (site_chain: the MLP program before this P1 left this site's data in the arena)
        resident = (
            root
            and self.site_chain
            and post
            and self.rows == L.ROWS
            and self.site_index >= 1
            and self.site.chain_next(self.site_index - 1) == self.site_index
        )
        # the pre group (the root's unit streams wait while its site fetches; a resident site fetches nothing and
        # hands x over about 15 us earlier, so nothing is held then)
        pre.reader_hold_us = self.query.reader_hold_us = self.root_hold_us if root and not resident else 0.0
        d, _ = pre.descriptor()
        self._wrap_hub(
            pre,
            d,
            "attn_pre_hub.cpp",
            [
                pre.done_units(0),
                pre.done_address(0),
                self.at(A_PRE_ROW if row_src else lay.pre_out),
                self.at(A_PRE_ROW) + 4 * ROW_TILE if row_src else self.at(lay.pre_stat),
                self.noc_word(SENDER),
                self.at(A_XA_ROW if row_src else lay.xa),
                ready,
                xa_bits,
                int(has_pool),
            ]
            + ([self.noc_word(QUERY_HUB), self.rope.buffer_address(), P.PRE_HIDDEN_TILES] if self.index_query else []),
            defines=(
                [("HY4A_PRE_IDX", str(P.PRE_IDX)), ("HY4A_XA_IDX_TILE", str(XA1_IDX_TILE if xa1 else XA_IDX_TILE))]
                if self.index_query
                else []
            )
            # (qa_row: the hub of a chip of the root's row hands its 8 slots as one write; the others hand nothing)
            + (
                []
                if not self.qa_row
                else [("HY4A_QA_ROW", f"{len(self.row_slots(coord))}u"), ("HY4A_QA_SLOT", f"{xa1_bytes}u")]
                if row_src
                else [("HY4A_QA_FAR", "1")]
            )
            + t.x_defines(self.x_planes)
            + (
                [
                    ("HY4A_X_STREAM", f"{self.x_packet}u"),
                    ("HY4A_X_BYTES", f"{lay.payload}u"),
                    ("HY4A_X_ARM", f"{self.at(A_PRE_XARM)}u"),
                ]
                if self.xstream and not (root and self.x_own)
                else []
            ),
        )
        desc.kernels = list(desc.kernels) + list(d.kernels)
        desc.cbs = list(desc.cbs) + list(d.cbs)
        io += [pre.weights, pre.go]
        # the query group, and the lane sum on its hub core
        land_pages = CHIPS // 4 if self.lane_fold else CHIPS
        d, _ = self.query.descriptor()
        self._wrap_hub(
            self.query,
            d,
            "attn_query_hub.cpp",
            [
                self.query.done_units(0),
                self.query.done_address(0),
                self.at(lay.q_out),
                query_out,
                present,
                self.rope.buffer_address(),
                P.Q_A_TILES,
                self.noc_word(SENDER),
                self.at(lay.x3),
                ready,
                Sender.bit(op_x3),
            ]
            + x3_args,
            named_ct=[("cb_land", CB_LAND), ("cb_sum", CB_SUM), ("land_pages", land_pages)],
            defines=([("HY4A_LANE_FOLD", "1")] if self.lane_fold else [])
            + ([("HY4A_X3_SPLIT", "1")] if x3_args else [])
            # (HY4_ATTN_MEASURE=xa_nowait: A MEASUREMENT ONLY, kernels/attn_query_hub.cpp HY4A_XA_NOWAIT)
            + ([("HY4A_XA_NOWAIT", "1")] if "xa_nowait" in os.environ.get("HY4_ATTN_MEASURE", "").split(",") else []),
        )
        hub_set = tp.core_set([QUERY_HUB])
        land = ttnn.cb_descriptor_from_sharded_tensor(
            CB_LAND,
            ttnn.get_device_tensors(self.arena)[chip],
            address_offset=lay.q_lanes,
            total_size=land_pages * STAT_PAGE,
        )
        land.core_ranges = hub_set
        f32 = lambda cb: [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.float32, page_size=STAT_PAGE)]
        land.format_descriptors = f32(CB_LAND)
        total = ttnn.CBDescriptor(total_size=STAT_PAGE, core_ranges=hub_set, format_descriptors=f32(CB_SUM))
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_LAND] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.unpack_to_dest_mode = modes
        lane_sum = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "attn_lane_sum.cpp"),
            core_ranges=hub_set,
            compile_time_args=[CB_LAND, CB_SUM, land_pages],
            config=compute,
            defines=[("HY4A_LANE_FOLD", "1")] if self.lane_fold else [],
            compiler_include_paths=self.include_paths,
        )
        self.feeds[("p1", coord)] = [("attn_lane_sum.cpp", "lane landing", land_pages, land_pages)]
        desc.kernels = list(desc.kernels) + list(d.kernels) + [lane_sum]
        desc.cbs = list(desc.cbs) + list(d.cbs) + [land, total]
        if xa1:
            desc.kernels = list(desc.kernels) + [self._xa1_fan(xa1_bytes)]
        io += [self.query.weights, self.query.go]
        if self.append is not None:
            k, c, a_io = self._append_chip(coord)
            desc.kernels = list(desc.kernels) + k
            desc.cbs = list(desc.cbs) + c
            io += a_io
            # (the append's buffers hold fixed tile counts; the feeder pushes all of them whether or not its wait
            # for the pool tiles ran out)
            self.feeds[("p1", coord)] += [
                (
                    "attn_append_compute.cpp",
                    "pool tiles (18) and the swapped rope tiles (2)",
                    AP_TILES + 2,
                    AP_TILES + 2,
                ),
                ("attn_append_compute.cpp", "kv norm weight", 16, 16),
                ("attn_append_compute.cpp", "cos / sin", 4, 4),
                ("attn_append_compute.cpp", "the two reduce scalers", 2, 2),
            ]
            if self.full:
                k, c, a_io = self._key_chip(coord)
                desc.kernels = list(desc.kernels) + k
                desc.cbs = list(desc.cbs) + c
                io += a_io
                # (as the append's: fixed tile counts, pushed whether or not the wait for the key tiles ran out)
                self.feeds[("p1", coord)] += [
                    (
                        "attn_key_compute.cpp",
                        "key tiles (4) and the rope tiles' twins (2)",
                        KEY_TILES + 2,
                        KEY_TILES + 2,
                    ),
                    ("attn_key_compute.cpp", "key tiles for the mean", KEY_TILES, KEY_TILES),
                    ("attn_key_compute.cpp", "LayerNorm weight | bias", 12, 12),
                    ("attn_key_compute.cpp", "cos / sin", 4, 4),
                    ("attn_key_compute.cpp", "Hadamard matrix", 16, 16),
                    ("attn_key_compute.cpp", "the reduce scaler", 1, 1),
                ]
        if self.index_query:
            k, a_io = self._idx_chip(coord)
            desc.kernels = list(desc.kernels) + k
            io += a_io
        if root and self.rows != L.ROWS:
            # 16 rows: two sites side by side, one per row block (PLAN.md section 19.15). The post-mix of a 16-row F
            # (its [16, 32] tiles taken apart per block) is not built.
            owner = self if self.host is None else self.host
            v = owner.site2_views
            for site, streams, y, f, block in (
                (self.site, self.streams, self.y, self.f, 0),
                (owner.site2, v["x"], v["y"], v["f"], 1),
            ):
                # (post: each site's post-mix of its own rows of F, then the pre-mix and the norm, in one program)
                s_io, s_desc = site.program(
                    streams,
                    f=f if post else None,
                    params=SiteRef(self.table, self.site_index),
                    y=y,
                    norm_out=self._norm_out(block),
                )
                desc.kernels = list(desc.kernels) + list(s_desc.kernels)
                desc.cbs = list(desc.cbs) + list(s_desc.cbs)
                desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
                io += s_io
        elif root:
            s_io, s_desc = self.site.program(
                self.streams,
                f=self.f if post else None,
                params=SiteRef(self.table, self.site_index),
                y=self.y,
                norm_out=self._norm_out(),
                resident=resident,
                split=resident and self.site.split and not self.site_unsplit_now,
                # (a P1 whose own site has the chain's tail, as this piece's tests run it: the terms with it)
                terms=None if resident else "auto",
                pad=(self.site.pads["p1u" if self.site_unsplit_now else "p1"]) if resident else 0,
                build="split" if resident and self.site_unsplit_now else None,
            )
            desc.kernels = list(desc.kernels) + list(s_desc.kernels)
            desc.cbs = list(desc.cbs) + list(s_desc.cbs)
            desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
            io += s_io
        assert not (self.watch_x3 and x3_split), "watch_x3 counts one arrival a source: not with X3 as two ops"
        if self.timing and self.watch_x3 and not root:  # measurement: the last landing of each head group's queries
            rt = ttnn.RuntimeArgs()
            for g, (x, y) in enumerate(MERGE):
                rt[x][y] = [self.q_sources(g) if self.early_q else sum(1 for c in topo.chips if topo.chip(c) // 4 == g)]
            desc.kernels = list(desc.kernels) + [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "attn_watch.cpp"),
                    core_ranges=rect_set((MERGE[0], MERGE[-1])),
                    runtime_args=rt,
                    defines=self.defines + ([("HY4A_EARLY_Q", "1")] if self.early_q else []),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                    compiler_include_paths=self.include_paths,
                )
            ]
        sender.finish(desc)
        self.parsed[("p1", coord)] = sender.parsed
        if second is not None:
            second.finish(desc)
        # (HY4_ATTN_OPT_SIZE, else HY4_OPT_SIZE: the append's and the key's compute kernels built for size: P1's entry
        # in the kernel-config ring is its largest kernel group, kernels/attn_append_compute.cpp)
        level = os.environ.get("HY4_ATTN_OPT_SIZE", os.environ.get("HY4_OPT_SIZE", ""))
        if level:
            for kernel in desc.kernels:
                if str(kernel.kernel_source).endswith(("attn_append_compute.cpp", "attn_key_compute.cpp")):
                    kernel.defines = list(kernel.defines) + [("HY4_OPT_SIZE", level)]
        return desc, io

    def _xa1_fan(self, slot_bytes):
        """The fan-out kernel of Xa as one op (kernels/attn_xa_fan.cpp) on the query hub core's second processor: the
        same on every chip (its sources are the chips that take part)."""
        topo, lay = self.topo, self.lay
        row_tile = lay.row_tile
        none = 0xFFFFFFFF
        hub = self.noc_word(QUERY_HUB)
        n = len(topo.chips)
        totals, sources = {}, []
        # (qa_row: a source is a chip of the root's mesh row with the 8 slots of its mesh column: the table's
        # entries in source order, a source's slots back to back; the counts stay the chips' totals)
        order = (
            [(r, c) for c in range(topo.mesh_shape[1]) for r in topo.rows] if self.qa_row else list(topo.chips)
        )
        for c in order:
            chip = topo.chip(c)
            pool = L.pool_of(chip, self.full)
            core, where = none, 0
            if pool is not None and pool[0] in ("kv", "key") and self.append is not None:
                at, landing = (APPEND, lay.ap_raw) if pool[0] == "kv" else (KEY, lay.key_raw)
                core, where = self.noc_word(at), self.at(landing) + pool[1] * row_tile
                totals[(core, self.aword(W_POOL))] = totals.get((core, self.aword(W_POOL)), 0) + 1
            elif pool is not None and pool[0] == "head_w" and self.index_query:
                core, where = self.noc_word(IDX), self.at(lay.idx_w)
                totals[(core, self.aword(W_IDXW))] = totals.get((core, self.aword(W_IDXW)), 0) + 1
            sources += [chip, self.lane_slot(chip), core, where]
        counts = [hub, self.aword(W_QA), n, hub, self.aword(W_LANES), n]
        for (core, word), amount in totals.items():
            counts += [core, word, amount]
        if self.index_query:
            counts += [self.noc_word(IDX), self.aword(W_IDX), n]
        rt = ttnn.RuntimeArgs()
        x, y = QUERY_HUB
        rt[x][y] = (
            [
                topo.mesh_shape[1] if self.qa_row else n,
                self.at(A_XA1_SLOTS),
                slot_bytes,
                self.at(A_XA1_CNT),
                self.at(lay.q_x),
                self.at(lay.q_lanes),
                2 * row_tile,
                2 * row_tile,
                row_tile,
                4 * row_tile,
                STAT_PAGE // 4,
                self.noc_word(IDX) if self.index_query else none,
                self.at(lay.idx_land),
                XA1_IDX_TILE * row_tile,
                P.IDX_TILES * row_tile,
                len(counts) // 3,
            ]
            + counts
            + sources
        )
        return self._dm(
            "attn_xa_fan.cpp",
            tp.core_set([QUERY_HUB]),
            rt,
            ttnn.DataMovementProcessor.RISCV_1,
            ttnn.NOC.NOC_0,
            # (HY4_ATTN_MEASURE=xa_nowait: A MEASUREMENT ONLY, kernels/attn_xa_fan.cpp HY4A_XA_NOWAIT)
            defines=(
                [("HY4A_XA_NOWAIT", "1")] if "xa_nowait" in os.environ.get("HY4_ATTN_MEASURE", "").split(",") else []
            )
            + ([("HY4A_XA_ROW", f"{len(topo.rows)}u")] if self.qa_row else []),
        )

    def read_xstream(self, coord, image=None):
        """The streaming pre hub's arm cell on a chip: (armed for the next launch, ranges of x that were forwarded
        before the count in the last launch, the number of ranges before the last)."""
        image = self.read_arena(coord) if image is None else image
        cell = np.frombuffer(self.arena_bytes(image, PRE_HUB, A_PRE_XARM, 128), dtype=np.uint32)
        return int(cell[0]) == XARM_MAGIC, int(cell[1]), (self.lay.payload - 1) // self.x_packet

    def read_xa1(self, coord, image=None):
        """Xa as one op on a chip, from its arena: the 32 counter words (zero at rest), the fan-out's stamps (a
        timing build: start, first arrival seen, last arrival's copies issued, counts added; wall-clock ticks)."""
        image = self.read_arena(coord) if image is None else image
        raw = np.frombuffer(self.arena_bytes(image, QUERY_HUB, A_XA1_CNT, CHIPS * 64), dtype=np.uint32).reshape(
            CHIPS, 16
        )
        return {"counters": [int(v) for v in raw[:, 0]], "stamps": [int(v) for v in raw[0, 4:8]]}

    def _append_chip(self, coord):
        """(kernels, circular buffers, io tensors) of the latent append on the chip's append core (PLAN.md 17)."""
        assert self.kv_norm is not None and self.sm is not None, "set_kv_norm and set_cache first"
        topo, sm = self.topo, self.sm
        chip = topo.chip(coord)
        cores = tp.core_set([APPEND])
        x, y = APPEND
        bf16, f32 = 2 * L.TILE * L.TILE, 4 * L.TILE * L.TILE
        cb = lambda index, dtype, page, pages: ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )
        cbs = [
            cb(AP_RAW, ttnn.bfloat16, bf16, AP_TILES + 2),
            cb(AP_W, ttnn.bfloat16, bf16, 16),
            cb(AP_CS, ttnn.bfloat16, bf16, 4),
            cb(AP_MEAN, ttnn.bfloat16, bf16, 1),
            cb(AP_ONE, ttnn.float32, f32, 1),
            cb(AP_SQ, ttnn.float32, f32, 1),
            cb(AP_STAT, ttnn.float32, f32, 1),
            cb(AP_INV, ttnn.float32, f32, 1),
            cb(AP_TMP, ttnn.float32, f32, 4),
            cb(AP_LAT, ttnn.bfloat16, bf16, 16),
            cb(AP_KEEP, ttnn.bfloat16, bf16, 16),
            cb(AP_ROPE, ttnn.bfloat16, bf16, 2),
            cb(AP_TILE, ttnn.float32, f32, 4),
            cb(AP_ABS, ttnn.float32, f32, 4),
            cb(AP_SCALE, ttnn.float32, f32, 4),
            cb(AP_INVS, ttnn.float32, f32, 1),
            cb(AP_E4M3, ttnn.fp8_e4m3, L.TILE * L.TILE, 16),
            cb(AP_ROWS, ttnn.uint32, sm.cfg.row_stride, self.rows),
            cb(AP_POS, ttnn.uint32, 64, 1),
        ]
        if self.append_stack:
            cbs += [cb(AP_STK, ttnn.bfloat16, bf16, 4), cb(AP_WSTK, ttnn.bfloat16, bf16, 4)]
        frames = ttnn.cb_descriptor_from_sharded_tensor(AP_FRAMES, ttnn.get_device_tensors(self.frames.tensor)[chip])
        cbs.append(frames)
        n_pool = sum(1 for c in topo.chips if (L.pool_of(topo.chip(c), self.full) or ("", 0))[0] == "kv")
        dev = lambda tensor: ttnn.get_device_tensors(tensor)[chip].buffer_address()
        feed = ttnn.RuntimeArgs()
        feed[x][y] = [n_pool, self.at(self.lay.ap_raw), dev(self.kv_norm), dev(self.cs)]
        write = ttnn.RuntimeArgs()
        write[x][y] = [
            chip,
            dev(self.positions),
            dev(self.kv),
            self.append_geometry().slot_bytes(self.cache_layer),
            self.at(self.lay.ap_lat) if self.append_keep else 0,
        ]
        eps = int.from_bytes(np.float32(self.kv_norm_eps).tobytes(), "little")
        # (16 rows: the feeder's and the writer's row tile and row count; the compute kernel works on standard
        # 32-row tiles and has no row count)
        rows_def = [] if self.rows == L.ROWS else [("HY4A_APPEND_ROWS", str(self.rows))]
        stack_def = [("HY4A_APPEND_STACK", "1")] if self.append_stack else []
        stack_ct = [AP_STK, AP_WSTK] if self.append_stack else []
        # HY4_ATTN_APPEND_NOP=1: A MEASUREMENT ONLY (the pass's latent rows are NOT written: wrong tokens from the
        # next step on): the append's kernels only take the pool tiles' count, P1 ends with its sender on every chip
        # (what a layer would gain at most with the append as a resident of P2).
        import os as _os

        if _os.environ.get("HY4_ATTN_APPEND_NOP") == "1":
            stack_def = stack_def + [("HY4A_APPEND_NOP", "1")]
        kernels = [
            self._dm(
                "attn_append_dm.cpp",
                cores,
                feed,
                ttnn.DataMovementProcessor.RISCV_0,
                ttnn.NOC.NOC_0,
                ct=[AP_RAW, AP_W, AP_CS, AP_MEAN, AP_ONE] + stack_ct,
                defines=rows_def + stack_def,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "attn_append_write.cpp"),
                core_ranges=cores,
                compile_time_args=[AP_E4M3, AP_SCALE, AP_ROPE, AP_KEEP, AP_ROWS, AP_POS, AP_FRAMES],
                runtime_args=write,
                defines=self.defines + rows_def + stack_def,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                ),
                compiler_include_paths=self.include_paths + [str(KV_STORE_KERNELS)],
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "attn_append_compute.cpp"),
                core_ranges=cores,
                compile_time_args=[
                    AP_RAW,
                    AP_W,
                    AP_CS,
                    AP_MEAN,
                    AP_ONE,
                    AP_SQ,
                    AP_STAT,
                    AP_INV,
                    AP_TMP,
                    AP_LAT,
                    AP_KEEP,
                    AP_ROPE,
                    AP_TILE,
                    AP_ABS,
                    AP_SCALE,
                    AP_INVS,
                    AP_E4M3,
                    eps,
                ]
                + stack_ct,
                defines=([("HY4A_FP8_NEAREST", "1")] if self.append == "nearest" else []) + stack_def,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                ),
                compiler_include_paths=self.include_paths,
            ),
        ]
        return kernels, cbs, [self.kv_norm, self.cs, self.positions, self.kv, self.frames.tensor]

    def _key_chip(self, coord):
        """(kernels, circular buffers, io tensors) of the index-key append on the chip's key core (PLAN.md 20)."""
        assert self.key_wb is not None and self.keys is not None, "set_weights (a full layer's) and set_keys first"
        topo = self.topo
        chip = topo.chip(coord)
        cores = tp.core_set([KEY])
        x, y = KEY
        bf16, f32 = 2 * L.TILE * L.TILE, 4 * L.TILE * L.TILE
        cb = lambda index, dtype, page, pages: ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )
        all_tiles = KEY_TILES + 2  # the key's 4 tiles and the twins of its 2 rope tiles
        cbs = [
            cb(KY_RAW, ttnn.bfloat16, bf16, all_tiles),
            cb(KY_SUM, ttnn.bfloat16, bf16, KEY_TILES),
            cb(KY_WB, ttnn.bfloat16, bf16, 2 * all_tiles),
            cb(KY_CS, ttnn.bfloat16, bf16, 4),
            cb(KY_H, ttnn.bfloat16, bf16, KEY_TILES * KEY_TILES),
            cb(KY_MEAN, ttnn.bfloat16, bf16, 1),
            cb(KY_STAT, ttnn.float32, f32, 1),
            cb(KY_CEN, ttnn.float32, f32, all_tiles),
            cb(KY_SQ, ttnn.float32, f32, KEY_TILES),
            cb(KY_VAR, ttnn.float32, f32, 1),
            cb(KY_INV, ttnn.float32, f32, 1),
            cb(KY_TMP, ttnn.float32, f32, all_tiles),
            cb(KY_NW, ttnn.float32, f32, all_tiles),
            cb(KY_K, ttnn.bfloat16, bf16, all_tiles),
            cb(KY_ROT, ttnn.bfloat16, bf16, KEY_TILES),
            cb(KY_KEEP, ttnn.bfloat16, bf16, KEY_TILES),
            cb(KY_BFP, ttnn.bfloat8_b, KEY_TILE_BYTES, KEY_TILES),
            cb(KY_BLOCKS, ttnn.uint32, KEY_BLOCK_BYTES, L.ROWS),
            cb(KY_POS, ttnn.uint32, 64, 1),
        ]
        cbs.append(
            ttnn.cb_descriptor_from_sharded_tensor(KY_FRAMES, ttnn.get_device_tensors(self.key_frames.tensor)[chip])
        )
        n_key = sum(1 for c in topo.chips if (L.pool_of(topo.chip(c), True) or ("", 0))[0] == "key")
        dev = lambda tensor: ttnn.get_device_tensors(tensor)[chip].buffer_address()
        feed = ttnn.RuntimeArgs()
        feed[x][y] = [n_key, self.at(self.lay.key_raw), dev(self.key_wb), dev(self.cs), dev(self.key_h)]
        write = ttnn.RuntimeArgs()
        write[x][y] = [
            chip,
            dev(self.positions),
            dev(self.keys),
            self.key_geometry.slot_bytes(self.key_rank),
            self.at(self.lay.key_keep) if self.append_keep else 0,
        ]
        eps = int.from_bytes(np.float32(self.key_eps).tobytes(), "little")
        kernels = [
            self._dm(
                "attn_key_dm.cpp",
                cores,
                feed,
                ttnn.DataMovementProcessor.RISCV_0,
                ttnn.NOC.NOC_0,
                ct=[KY_RAW, KY_SUM, KY_WB, KY_CS, KY_H, KY_MEAN],
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "attn_key_write.cpp"),
                core_ranges=cores,
                compile_time_args=[KY_BFP, KY_KEEP, KY_BLOCKS, KY_POS, KY_FRAMES],
                runtime_args=write,
                defines=self.defines + ([("HY4A_KEY_DRY", "1")] if self.key_dry else []),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                ),
                compiler_include_paths=self.include_paths + [str(KV_STORE_KERNELS)],
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "attn_key_compute.cpp"),
                core_ranges=cores,
                compile_time_args=[
                    KY_RAW,
                    KY_SUM,
                    KY_WB,
                    KY_CS,
                    KY_H,
                    KY_MEAN,
                    KY_STAT,
                    KY_CEN,
                    KY_SQ,
                    KY_VAR,
                    KY_INV,
                    KY_TMP,
                    KY_NW,
                    KY_K,
                    KY_ROT,
                    KY_KEEP,
                    KY_BFP,
                    eps,
                ],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                ),
                compiler_include_paths=self.include_paths,
            ),
        ]
        return kernels, cbs, [self.key_wb, self.key_h, self.cs, self.positions, self.keys, self.key_frames.tensor]

    def _idx_chip(self, coord):
        """(kernels, io tensors) of the index query's assembly on the chip's idx cores (PLAN.md 21.3): the same
        kernel on both data-movement processors of the 4 cores, one token row per processor; processor 0 of the
        first core waits for the arrivals and releases the others. No circular buffer and no compute kernel."""
        assert self.scan_qt is not None, "set_scan first"
        topo, lay = self.topo, self.lay
        chip = topo.chip(coord)
        assert len(IDX_CORES) * 2 == L.ROWS and [c[0] for c in IDX_CORES] == [IDX[0]] * len(IDX_CORES)
        cores = rect_set((IDX_CORES[0], IDX_CORES[-1]))
        n_idx = len(topo.chips) if self.idx_expect is None else int(self.idx_expect)
        n_w = sum(1 for c in topo.chips if (L.pool_of(topo.chip(c), True) or ("", 0))[0] == "head_w")
        dev = lambda tensor: ttnn.get_device_tensors(tensor)[chip].buffer_address()
        assert (
            dev(self.scan_qt) % 64 == 0 and dev(self.scan_step) % 64 == 0
        ), "NoC writes: source and destination congruent mod 16"
        nocs = [self.noc_word(c) for c in IDX_CORES]
        kernels = []
        for part, (proc, noc) in enumerate(
            (
                (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
            )
        ):
            rt = ttnn.RuntimeArgs()
            for k, (x, y) in enumerate(IDX_CORES):
                rt[x][y] = [
                    2 * k,
                    int(k == 0),
                    n_idx,
                    n_w,
                    nocs[0],
                    self.at(lay.idx_land),
                    self.at(lay.idx_w),
                    self.at(lay.idx_work),
                    self.at(lay.idx_mult),
                    dev(self.scan_qt),
                    dev(self.scan_step),
                ] + nocs
            kernels.append(self._dm("attn_idx_dm.cpp", cores, rt, proc, noc, ct=[part, self.rows]))
        return kernels, [self.scan_qt, self.scan_step]

    def read_parsed(self, coord, n):
        """The first ``n`` words of a chip's sender parse page."""
        ttnn.synchronize_device(self.mesh)
        page = ttnn.to_torch(ttnn.get_device_tensors(self.parse)[self.topo.chip(coord)]).to(torch.int64) & 0xFFFFFFFF
        return [int(v) for v in page.flatten()[:n]]

    def p1(self, post=False, layer=None):
        """(io tensors, MeshProgramDescriptor) of P1. post: the root's leading iHC pass also does the post-mix of
        the F in the site's F tensor (the sublayer before). layer: a LayerSet (default: the current set)."""
        if layer is not None:
            with self._bound(layer):
                return self.p1(post)
        key = ("p1", post)
        if key not in self._programs:
            assert self.pre is not None and self.table is not None, "set_weights and set_site first"
            mesh_desc = ttnn.MeshProgramDescriptor()
            io = [self.arena, self.words, self.rope] + self.t.io() + ([self.parse] if self.parse_only else [])
            for coord in self.topo.chips:
                desc, chip_io = self._p1_chip(coord, post)
                io += chip_io
                mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
            unique = []
            for tensor in io + [self.f]:
                if not any(tensor is u for u in unique):
                    unique.append(tensor)
            self._programs[key] = (unique, mesh_desc)
        return self._programs[key]

    def run_p1(self, post=False, layer=None):
        io, desc = self.p1(post, layer)
        (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ program P2
    def _tiny_cb(self, cores, index, pages):
        tile = ttnn.Tile((L.ROWS, L.TILE))
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index, data_format=ttnn.bfloat16, page_size=ROW_TILE, tile=ttnn.TileDescriptor(tile)
        )
        return ttnn.CBDescriptor(total_size=ROW_TILE * pages, core_ranges=cores, format_descriptors=[fmt])

    def _dm(self, source, cores, rt, processor, noc, ct=(), defines=()):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / source),
            core_ranges=cores,
            compile_time_args=list(ct),
            runtime_args=rt,
            defines=self.defines + list(defines),
            config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
            compiler_include_paths=self.include_paths,
        )

    def p2_sources(self, coord):
        """Who lands on the chip at ``coord`` in X4: (mesh rows of its column partners, mesh columns of its row
        partners), of the chips that take part."""
        r, c = coord
        if self.virtual is not None:
            return list(self.virtual[0]), list(self.virtual[1])
        rows = [g for g in range(self.topo.mesh_shape[0]) if g != r and (g, c) in self.topo.chips]
        cols = [k for k in range(self.topo.mesh_shape[1]) if k != c and (r, k) in self.topo.chips]
        return rows, cols

    def lane_slot(self, chip):
        """Where chip ``chip``'s statistic tile lands in the query hub's lane landing, in bytes from its start."""
        if self.lane_fold:
            return (chip // 4) * STAT_PAGE + (chip % 4) * (STAT_PAGE // 4)
        return chip * STAT_PAGE

    def q_sources(self, group):
        """The mask of the chips of head group ``group`` (mesh row) that take part: bit j = the chip of column j."""
        return sum(1 << (self.topo.chip(c) % 4) for c in self.topo.chips if self.topo.chip(c) // 4 == group)

    def s2_ranges(self):
        """[(offset, bytes)] of the arena on SENDER2 that P2 writes (link2; empty without it): whatever must be at
        rest on that core between programs has to lie outside them."""
        if not self.link2:
            return []
        out = [(A_S2_COL[0], GROUP_BYTES), (A_S2_COL[1], GROUP_BYTES)]
        out += [(A_S2_ROW, GROUP_BYTES // 2)] if self.link2 >= 2 else []
        return out + ([(A_S2_X5, (self.t.parts - self.t.split) * self.t.part_bytes)] if self.link2 >= 3 else [])

    def rest_ranges(self):
        """[(core, offset, bytes)] of the arena, besides the three groups' status words, that a kernel of this layer
        reads at its start as what the launch before (or a sender) left there: zero when the layer is made, and to
        be ZEROED again by whoever lets something else write over the arena between two launches (the model's
        restore after a prefill pass: fused/model Stack.declare_arena, hostwrites.scratch). The arena's data ranges
        are scratch (a step writes each before it reads it); these are not:
          xa1      the 32 counter cells on the query hub core (zero at rest). The fan-out (kernels/attn_xa_fan.cpp)
                   takes a cell that is not zero for that chip's arrival, copies the chip's slot before the launch's
                   payload is in it, and the real count then stays in the cell for the launch after: every P1 from
                   there on works on the Xa of the launch before, with every status empty.
          xstream  the pre hub's arm cell (the arm word and the kept words between launches; zero = not armed: that
                   launch waits for the count and sends everything). A hub that finds its arm word but not its
                   sentinels (kernels/attn_pre_hub.cpp HY4A_X_STREAM) forwards ranges of x that have not landed."""
        out = []
        if self.xa1:
            out.append((QUERY_HUB, A_XA1_CNT, CHIPS * 64))
        if self.xstream:
            out.append((PRE_HUB, A_PRE_XARM, 128))
        return out

    def p2_second(self, coord):
        """(the mask of the head groups whose column op of chip ``coord`` leaves through the second sender core, 0
        without one; whether its row op is two ops of 4 users, one a sender core) in P2's whole program. One chip
        with virtual partners has a second sender core only in the live form (its ops are own copies into core
        VIRT: the one-chip rung of the live form with link2)."""
        r16, x4 = self.rows != L.ROWS, self.x4 != "col"
        if not self.link2 or r16 or x4 or self.parse_only or (self.virtual is not None and not self.live):
            return 0, False
        rows, cols = self.p2_sources(coord)
        planes = self.col_planes(coord, [g for g in self.col_sequence(coord[0]) if g in rows])
        s2_mask = sum(1 << g for g, plane in planes.items() if plane)
        whole = self.topo.whole_mesh or self.virtual is not None
        return s2_mask, bool(s2_mask) and self.link2 >= 2 and bool(cols) and whole

    def col_planes(self, coord, groups):
        """{g: 0 | 1}: the fabric link (routing plane) of this chip's column op to head group g's owner, for the
        groups it sends. The ops are dealt so that the payload-hops of each first-hop direction are split as evenly
        as the ops allow (longest first, alternately): the bytes on the busiest directed link of a plane are what
        bounds the stage. Without link2: every op on link 0."""
        if not self.link2:
            return {g: 0 for g in groups}
        rows_n = self.topo.mesh_shape[0]
        r, c = coord
        node = lambda p: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*p))
        by_direction = {}
        for g in groups:
            hops = min((g - r) % rows_n, (r - g) % rows_n)
            by_direction.setdefault(ttnn.get_eth_forwarding_direction(node(coord), node((g, c))), []).append((hops, g))
        planes, load = {}, [0, 0]
        for direction in sorted(by_direction, key=lambda d: -sum(h for h, _ in by_direction[d])):
            for hops, g in sorted(by_direction[direction], reverse=True):
                plane = 0 if load[0] <= load[1] else 1
                planes[g] = plane
                load[plane] += hops
        return planes

    def col_sequence(self, r):
        """The 7 other head groups (mesh rows of the column) in the order the chip of mesh row ``r`` serves its
        column ops of X4 (AttnLayer(col_order=))."""
        n = self.topo.mesh_shape[0]
        if self.col_order == "index" or self.rows != L.ROWS:
            return [g for g in range(n) if g != r]
        if self.col_order == "rot":
            steps = list(range(1, n))
            # col_bal (HY4_ATTN_COL_BAL=1 | 4; with the column ops on two sender cores, a whole column of 8): the ORDER
            # in which a sender core serves its ops, so that every chip of the column gets one payload of each place of
            # each sender core's order. With "rot" alone the chips of even mesh rows get the second and the fourth op of
            # the second sender core from BOTH kinds of source and the others the first and the third (the 4-hop op
            # goes down from even rows and up from odd ones, which decides the deal): six of an even row's seven
            # payloads land in the stage's last 5 us and its merges (about 1.5 us each) queue behind them. Odd rows
            # serve r + 3 before r + 2 and r - 1 before r - 2; 4: and every row its 4-hop op first on its sender core.
            # The planes, the bytes on every link and (without fixed_land) the order of the merges are unchanged.
            if self.col_bal and n == 8:
                if r % 2 == 1:
                    steps = [1, 3, 2, 4, 5, 7, 6]
                if self.col_bal == 4:
                    steps = [4] + [k for k in steps if k != 4]
            return [(r + k) % n for k in steps]
        seq = []
        for k in range(1, n // 2 + 1):
            for g in ((r + k) % n, (r - k) % n):
                if g != r and g not in seq:
                    seq.append(g)
        return seq

    def col_arrivals(self, r):
        """The 7 other mesh rows in the order their chips serve the chip of mesh row ``r`` in X4's column stage (by
        the place of ``r`` in each one's col_sequence, ties by index): the order a merge core takes its column
        partners in under fixed_order."""
        n = self.topo.mesh_shape[0]
        if (
            self.col_order == "rot"
        ):  # (whatever col_bal makes of the service order: the default order of the merges stays)
            return sorted((s for s in range(n) if s != r), key=lambda s: ((r - s) % n, s))
        return sorted((s for s in range(n) if s != r), key=lambda s: (self.col_sequence(s).index(r), s))

    def col_landing(self, coord):
        """The 7 other mesh rows in the order the merge cores of chip ``coord`` take their column partners: col_arrivals,
        or with fixed_land the order the partners' payloads are due to land in: by 2 x (the place of this chip's op
        in the order of the source's sender core that serves it) + its hops, then fewer hops, then the row. (Measured,
        the half with the ops on two sender cores: an op of a sender core lands about 4.5 us behind the one before
        it, a hop more costs about 2 us.) A static table: the deal of the ops (col_sequence, col_planes) decides it.
        With one sender core it is col_arrivals' order."""
        r, c = coord
        base = self.col_arrivals(r)
        if not self.fixed_land or self.virtual is not None:
            return base
        n = self.topo.mesh_shape[0]
        keys = {}
        for s in base:
            src = (s, c)
            if src not in self.topo.chips or r not in self.p2_sources(src)[0]:
                keys[s] = (1 << 20, 0, s)  # (no such partner on this part of the mesh)
                continue
            groups = [g for g in self.col_sequence(s) if g in self.p2_sources(src)[0]]
            second = self.p2_second(src)[0]
            mine = [g for g in groups if ((second >> g) & 1) == ((second >> r) & 1)]
            hops = min((r - s) % n, (s - r) % n)
            keys[s] = (2 * mine.index(r) + hops, hops, s)
        return sorted(base, key=lambda s: keys[s])

    def row_landing(self, coord):
        """The row partners (mesh columns) of chip ``coord`` in the order its merge cores take them under fixed_land,
        as 7 runtime arguments (padded by repeats): the two neighbours, then the chip two hops away (its payload is
        the last to land)."""
        r, c = coord
        n = self.topo.mesh_shape[1]
        order = sorted((k for k in range(n) if k != c), key=lambda k: (min((k - c) % n, (c - k) % n), k))
        return (order + [order[-1]] * 7)[:7] if order else [c] * 7

    def _p2_chip(self, coord, stage):
        topo, t, sm = self.topo, self.t, self.sm
        coord = tuple(coord)
        r, c = coord
        chip, root = topo.chip(coord), coord == topo.root
        ready = t.word_address(tp.W_READY)
        rows, cols = self.p2_sources(coord)
        arena = ttnn.get_device_tensors(self.arena)[chip]
        att = lambda b, g: self.noc_word(sm.blocks[b].attention[g])
        merge_words = [self.noc_word(m) for m in MERGE]
        merge_set = rect_set((MERGE[0], MERGE[-1]))
        b0, b1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        # 16 rows (PLAN.md section 19): the attention queues the 16 rows on the 8 S-blocks and leaves two final
        # partials per attention core; X4, the merges and ctx run sub-pass by sub-pass (the 16-row kernels and the
        # sender's hand-over words); post and X5 take [16, 32] tiles once
        lay, r16 = self.lay, self.rows != L.ROWS
        # ("push": col2 with the staging slots written by the attention cores instead of read by the coordinator)
        quad, col2, push = self.x4 == "quad", self.x4 in ("col2", "push"), self.x4 == "push"
        has_opp = quad and self.x4q_partners(coord)[2] is not None

        # (link2: the head groups whose column op leaves through the second sender core: their partials are counted there)
        s2_mask = self.p2_second(coord)[0] if stage == "all" else 0
        # sparse attention: queries from the landings, partials at a fixed address
        lio = LayerIo(
            arena,
            lay.att_final,
            self.aword(W_QGO),
            self.at(lay.m_query),
            MERGE,
            self.aword(W_LOCAL),
            SENDER,
            self.aword(W_CGROUP),
            own_group=r,
            keep_out=self.keep_out,
            mask=tp.address(self.mask) if r16 else None,
            # (timing: the io kernels' stamps in the attention cores' transport stamp words, which nothing else uses)
            stamps=t.word_address(tp.W_STAMP) if self.timing else None,
            # (the K relay's memory: the reader cores' arena copies, which have no role on an 8-row layout)
            relay=self.at(A_K_RELAY) if lay.cap == L.ROWS and sm.k_relay else None,
            sender2=(SENDER2, s2_mask) if s2_mask else None,
            early=self.early_q,
            x4q=(c, [self.at(A_X4Q_PIECES + k * X4Q_PIECE) for k in range(4)]) if self.x4 == "quad" else None,
            # (cb_over: the attention cores' query pages and partial buffers in the arena's range above every role
            # an S-block core has in P1 or keeps through P2)
            over=self.cb_over,
            # (the grant word: an attention core's word 7, which has no other use there)
            push=self.aword(W_COLMASK) if push and stage == "all" else None,
        )
        dev_addr = lambda tensor: ttnn.get_device_tensors(tensor)[chip].buffer_address()
        ranges = counts = None
        if self.range_start is not None:  # the range form of the selection (set_ranges)
            assert self.positions is not None, "the range form takes a row's own position from the appends' page"
            ranges = (dev_addr(self.positions), dev_addr(self.range_start), chip)
        elif self.sel_counts is not None:  # the count row from a page of its own (set_sel_counts)
            counts = dev_addr(self.sel_counts)
        d = sm.attend_program(
            self.kv, self.sel, self.q, self.out, self.cache_layer, layer_io=lio, chip=chip, ranges=ranges, counts=counts
        )
        desc.kernels = list(desc.kernels) + list(d.kernels)
        desc.cbs = list(desc.cbs) + list(d.cbs)
        # relays on the landing cores
        rt = ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(MERGE):
            q_need = 0 if self.p2_alone else sum(1 for cc in topo.chips if topo.chip(cc) // 4 == i)
            if self.early_q:  # (the mask of the sources to wait for; the others' bits go out at once)
                q_need = 0 if self.p2_alone else self.q_sources(i)
            head = [q_need, int(stage == "all" and i in rows), int(stage == "all" and i in cols and not quad), i]
            more = []
            if quad:  # no row landing here; the column partner's first arrival is for the opposite chains' cores,
                # its second for the final chains'
                more = [self.noc_word(k) if has_opp else 0xFFFFFFFF for k in X4Q_OPP]
                more += [self.noc_word(k) for k in X4Q_FINAL] + [X4Q_PARTS]
            if self.ctx2 and stage == "all":  # (the relay's half of the ctx copy: the post hub, ctx there, the column)
                more = [self.noc_word(POST_HUB), self.at(lay.post_x), c]
            rt[x][y] = head + [att(b, i) for b in range(len(sm.blocks))] + merge_words + more
        relay = "attn_relay16.cpp" if r16 else "attn_relay.cpp"
        relay_defines = ([("HY4A_EARLY_Q", "1")] if self.early_q else []) + ([("HY4A_X4Q", "1")] if quad else [])
        # (x3_parts = 2: a source's queries land as two ops, each counting the source's word; on a part of the mesh
        # that has no all-to-all routes P1 sends one op, and so does a P2 that runs alone on host-written words)
        q_parts = self.x3_parts if self.early_q and not self.p2_alone and bool(self._all_routes(coord)) else 1
        if q_parts == 2:
            relay_defines += [("HY4A_Q_PARTS", "2u")]
        row_split = bool(s2_mask) and self.p2_second(coord)[1]
        if row_split:
            relay_defines += [("HY4A_ROW_PARTS", "2u")]
        ctx2_defines = [("HY4A_CTX2", "1")] if self.ctx2 and stage == "all" else []
        relay_defines += ctx2_defines
        if col2:  # (a column partner's payload has landed when its last hand-over has)
            relay_defines += [("HY4A_COL_PARTS", f"{L.ROWS // COL2_USERS}u")]
        desc.kernels = list(desc.kernels) + [self._dm(relay, merge_set, rt, b0, ttnn.NOC.NOC_0, defines=relay_defines)]
        io = [self.kv, self.sel, self.q, self.out] + sm.io_extra() + ([self.mask] if r16 else [])
        io += [self.live_mask] if self.live else []
        if stage != "all":
            return desc, io

        x5_planes = 1
        if quad:
            sender = self._p2_quad(desc, coord, ready, rows, cols)
        else:
            sender = Sender(
                self.mesh,
                coord,
                SENDER,
                ready,
                self.wait_limit,
                served=self.aword(W_SERVED),
                parse_page=tp.address(self.parse) if self.parse_only else None,
                handovers=self.aword(W_HAND) if r16 or col2 or self.live else None,
            )
            chunk = min(t.chunk, GROUP_BYTES)
            col_ops = {}
            virtual = self.virtual is not None
            # (16 rows: an op is handed over once per sub-pass, with its landing slot and its staging slot in the
            # hand-over words: the op's own addresses are those of slot 0)
            hand = dict(handovers=lay.subpasses) if r16 else {}
            # (col2: a column op is handed over in parts of COL2_USERS partials, from one of three slots whose
            # offsets from the ops' staging address the hand-over says: packets of one partial)
            col_hand = dict(handovers=L.ROWS // COL2_USERS) if col2 else hand
            col_chunk = PART if col2 else chunk
            sequence = self.col_sequence(r)
            assert sorted(sequence) == [g for g in range(topo.mesh_shape[0]) if g != r] and len(sequence) == 7
            # (link2: the column ops of plane 1 go through the second sender core, from its own two staging slots)
            planes = self.col_planes(coord, [g for g in sequence if g in rows]) if s2_mask else {}
            assert s2_mask == sum(1 << g for g, plane in planes.items() if plane)
            sender2, col_ops2 = None, {}
            if any(planes.values()):
                assert lay.arena == ARENA_BYTES, "link2: the second sender core's staging is placed in the 8-row arena"
                sender2 = Sender(
                    self.mesh,
                    coord,
                    SENDER2,
                    ready,
                    self.wait_limit,
                    served=self.aword(W_SERVED),
                    link=1,
                    # (live: its own hand-over words, the same words of its own core)
                    handovers=self.aword(W_HAND) if self.live else None,
                )
            # (link2 >= 3: X5's parts over both sender cores, the second half the second sender's FIRST ops)
            x5_planes = 2 if self.link2 >= 3 and sender2 is not None and not root else 1
            if not root:
                t.reduce_ops(sender, coord, x5_planes)
            if x5_planes == 2:
                t.reduce_ops2(sender2, coord)
            # this chip's partials of head group g: to the chip of mesh row g in its column, in the order they are served
            # (the coordinator fills the two staging slots in turn in that order)
            for g in [g for g in sequence if g in rows]:
                if planes.get(g):
                    # (live: the coordinator's hand-over says the slot, as the first sender's)
                    slot2 = self.at(A_S2_COL[0 if self.live else len(col_ops2) % 2])
                    if virtual:  # (own copies behind the first sender's column and row landings on core VIRT)
                        col_ops2[g] = sender2.op(
                            slot2, GROUP_BYTES, chunk, VIRT, self.at(VIRT_COL2), self.aword(W_COLARR), [], own=True
                        )
                        continue
                    col_ops2[g] = sender2.op(
                        slot2,
                        GROUP_BYTES,
                        col_chunk,
                        MERGE[r],
                        self.at(lay.m_col),
                        self.aword(W_COLARR),
                        [unicast((g, c))],
                        own=False,
                    )
                    continue
                # (live: the coordinator's hand-over says the slot: every column op's own staging is the start)
                slot = self.at(lay.col) + (0 if r16 or self.live else (len(col_ops) % 2) * GROUP_BYTES)
                if col2:
                    slot = self.at(lay.staging)
                if virtual:
                    col_ops[g] = sender.op(
                        slot, GROUP_BYTES, chunk, VIRT, self.at(0), self.aword(W_COLARR), [], own=True, **hand
                    )
                else:
                    col_ops[g] = sender.op(
                        slot,
                        GROUP_BYTES,
                        col_chunk,
                        MERGE[r],
                        self.at(lay.m_col),
                        self.aword(W_COLARR),
                        [unicast((g, c))],
                        own=False,
                        **col_hand,
                    )
            row_op = row_op2 = NONE
            row2_at = A_S2_ROW  # the second sender core's row staging (4 users)
            if cols and virtual:
                row_op = sender.op(
                    self.at(lay.row_stage),
                    GROUP_BYTES // 2 if row_split else GROUP_BYTES,
                    chunk,
                    VIRT,
                    self.at(lay.subpasses * GROUP_BYTES),
                    self.aword(W_ROWARR),
                    [],
                    own=True,
                    **hand,
                )
                if row_split:
                    row_op2 = sender2.op(
                        self.at(row2_at),
                        GROUP_BYTES // 2,
                        chunk,
                        VIRT,
                        self.at(lay.subpasses * GROUP_BYTES) + GROUP_BYTES // 2,
                        self.aword(W_ROWARR),
                        [],
                        own=True,
                    )
            elif cols:
                whole = topo.whole_mesh and topo.mesh_shape[1] > 1
                routes = mesh_branches(topo.mesh_shape, coord)[:2] if whole else [unicast((r, k)) for k in cols]
                row_op = sender.op(
                    self.at(lay.row_stage),
                    GROUP_BYTES // 2 if row_split else GROUP_BYTES,
                    chunk,
                    MERGE[c],
                    self.at(lay.m_row),
                    self.aword(W_ROWARR),
                    routes,
                    own=False,
                    **hand,
                )
                if row_split:  # users 4..7's column results: from the second sender core, on link 1
                    row_op2 = sender2.op(
                        self.at(row2_at),
                        GROUP_BYTES // 2,
                        chunk,
                        MERGE[c],
                        self.at(lay.m_row) + GROUP_BYTES // 2,
                        self.aword(W_ROWARR),
                        routes,
                        own=False,
                    )
            # the coordinator on the sender core's second processor
            sx, sy = SENDER
            rt = ttnn.RuntimeArgs()
            rt[sx][sy] = (
                [r, self.at(lay.att_final), PART, self.at(lay.col), GROUP_BYTES, ready, row_op]
                + ([self.aword(W_HAND)] if r16 else [])
                + [col_ops.get(g, NONE) for g in range(8)]
                + [att(u, 0) for u in range(L.ROWS)]
                # (a group of the second sender is not this coordinator's: its place in the order holds the chip's own
                # group, which the coordinator skips)
                + ([] if r16 else [r if g in col_ops2 else g for g in sequence])
                + ([self.aword(W_HAND)] if self.live else [])
            )
            coord_kernel = "attn_coord16.cpp" if r16 else "attn_coord.cpp"
            coord_defines = ([("HY4A_ROW_USERS", "4u")] if row_split else []) + self.live_defines()
            if self.timing and os.environ.get("HY4_ATTN_COORD_STAMPS") == "1":  # (a measurement: attn_coord.cpp)
                coord_defines = coord_defines + [("HY4A_COORD_STAMPS", "1")]
            coord2_defines = list(coord_defines)
            if self.live and sender2 is not None:
                coord2_defines += [("HY4A_TWO_SLOTS", "1")]
                if row_split:  # (each sender core's row op: the sent rows of its half)
                    coord_defines = coord_defines + [("HY4A_ROW_HALF", "0u")]
                    coord2_defines += [("HY4A_ROW_HALF", "1u")]
            if col2:
                # the lane of a column op: the fabric connection its first hop takes
                node = lambda p: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*p))
                first_hop = {g: ttnn.get_eth_forwarding_direction(node(coord), node((g, c))) for g in col_ops}
                lanes = []
                for g in [g for g in sequence if g in col_ops]:
                    if first_hop[g] not in lanes:
                        lanes.append(first_hop[g])
                assert len(lanes) <= 2, (coord, lanes)
                self.col2_lanes[coord] = {g: lanes.index(first_hop[g]) for g in col_ops}
                base = lay.staging
                rt[sx][sy] = (
                    [r, self.at(lay.att_final), PART, self.at(base), ready, self.aword(W_HAND), row_op, COL2_USERS]
                    + [lay.col - base, lay.col + GROUP_BYTES - base, 0]
                    + [self.noc_word(POST_HUB), self.aword(W_CTX)]
                    + [col_ops.get(g, NONE) for g in range(8)]
                    + [self.col2_lanes[coord].get(g, 0) for g in range(8)]
                    + [att(u, 0) for u in range(L.ROWS)]
                    + sequence
                    + [self.aword(W_COLMASK)]
                )
                coord_kernel = "attn_coord2.cpp"
                coord_defines = [("COORD2_WAIT_LIMIT", f"{max(self.wait_limit // 10, 1000)}u")]
                coord_defines += [("COORD2_PUSH", "1")] if push else []
            desc.kernels = list(desc.kernels) + [
                self._dm(coord_kernel, tp.core_set([SENDER]), rt, b1, ttnn.NOC.NOC_1, defines=coord_defines)
            ]
            if sender2 is not None:
                # the second sender core's coordinator: the same kernel, its groups only, no row op
                x2, y2 = SENDER2
                rt2 = ttnn.RuntimeArgs()
                rt2[x2][y2] = (
                    # (the coordinator's slot k is at "staging + k x slot bytes": the two slots' distance)
                    [r, self.at(lay.att_final), PART, self.at(A_S2_COL[0]), A_S2_COL[1] - A_S2_COL[0], ready, row_op2]
                    + [col_ops2.get(g, NONE) for g in range(8)]
                    + [att(u, 0) for u in range(L.ROWS)]
                    + [g if g in col_ops2 else r for g in sequence]
                    + ([self.aword(W_HAND)] if self.live else [])
                )
                desc.kernels = list(desc.kernels) + [
                    self._dm("attn_coord.cpp", tp.core_set([SENDER2]), rt2, b1, ttnn.NOC.NOC_1, defines=coord2_defines)
                ]
                sender2.finish(desc)
                self.parsed[("p2s2", coord)] = sender2.parsed
                self.hand_overs2[coord] = list(sender2.op_handovers)
            self.col_groups[coord] = (list(col_ops), list(col_ops2))
            # the merge cores
            ct = [len(rows), len(cols), M_ACC_MS, M_ACC_O, M_SEND_MS, M_SEND_O, M_SINK, M_FINAL, M_IN]
            col_mask, row_mask = sum(1 << g for g in rows), sum(1 << k for k in cols)
            sink_words = []
            if self.sink_args:  # the peer's max of the chip's 8 heads (its mesh row's group) as BF16 bits
                assert self.sink_peer is not None, "set_sink first"
                bits = self.sink_peer[8 * r : 8 * r + 8].to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
                sink_words = [int(v) for v in bits]
            rt = ttnn.RuntimeArgs()
            for u, (x, y) in enumerate(MERGE):
                rt[x][y] = (
                    [
                        u,
                        c,
                        col_mask,
                        row_mask,
                        att(u, r),
                        self.at(lay.att_final),
                        self.at(lay.m_col),
                        self.at(lay.m_row),
                        # (the row staging: users 4..7 on the second sender core when the row op is split; the kernel
                        # writes at this address + user x a partial)
                        self.noc_word(SENDER2 if row_split and u >= 4 else SENDER),
                        self.at(row2_at) - 4 * PART if row_split and u >= 4 else self.at(lay.row_stage),
                        self.noc_word(POST_HUB),
                        self.at(lay.post_x),
                    ]
                    + merge_words
                    + sink_words
                    + (self.col_landing(coord) if self.fixed_order and not r16 else [])
                    + (self.row_landing(coord) if self.fixed_land and not r16 else [])
                )
            # what the merge kernel's unpack side waits for against what its data-movement kernel pushes in EVERY
            # outcome (feed_audit): cb_in gets exactly n_col + n_row partials (attn_merge_dm.cpp pull_stage tops up to
            # its count when a bounded wait runs out), the own partial and the sink one each
            tiles = PART // ROW_TILE
            assert bin(col_mask).count("1") == ct[0] and bin(row_mask).count("1") == ct[1], (col_mask, row_mask, ct[:2])
            # (a merge takes 1 max / sum tile and num_blocks x block_size = 16 O tiles of each operand and leaves as
            # many: 2 blocks of 8 with a 16-bit DEST, 4 of 4 with a Float32 DEST; every buffer below holds whole partials)
            blocks, block = (4, 4) if self.merge_fp32 else (2, 8)
            # (placed: a stage's partners' partials all at once in cb_in, each in its place: the buffer is as large as
            # the larger stage, and the column stage, which comes first, must end at the buffer's end so that the row
            # stage's places do not wrap)
            placed_here = self.placed and not r16 and max(ct[0], ct[1]) > 0 and (ct[0] == 0 or ct[0] >= ct[1])
            in_partials = max(ct[0], ct[1]) if placed_here else 2
            per_partial = 1 + blocks * block
            assert per_partial == tiles
            self.feeds[("p2", coord)] = [
                (
                    "attn_merge_compute.cpp",
                    "cb_in (column and row partials)",
                    per_partial * (ct[0] + ct[1]),
                    tiles * (len(rows) + len(cols)),
                ),
                ("attn_merge_compute.cpp", f"own partial ({blocks} blocks of {block} O tiles)", per_partial, tiles),
                ("attn_merge_compute.cpp", "sink peer", per_partial, tiles),
            ]
            if self.sink_args:
                sink = self._tiny_cb(merge_set, M_SINK, PART // ROW_TILE)
            else:
                sink = ttnn.cb_descriptor_from_sharded_tensor(M_SINK, ttnn.get_device_tensors(self.sink)[chip])
                sink.core_ranges = merge_set
                sink.format_descriptors = self._tiny_cb(merge_set, M_SINK, PART // ROW_TILE).format_descriptors
            scale = int.from_bytes(np.float32(sm.cfg.scale).tobytes(), "little")
            desc.kernels = list(desc.kernels) + [
                self._dm(
                    "attn_merge16_dm.cpp" if r16 else "attn_merge_dm.cpp",
                    merge_set,
                    rt,
                    b1,
                    ttnn.NOC.NOC_1,
                    ct=ct + ([M_CTL] if r16 else []),
                    defines=([("HY4A_SINK_ARGS", "1")] if self.sink_args else [])
                    + ([("HY4A_FIXED_ORDER", "1")] if self.fixed_order else [])
                    + self.live_defines()
                    + ([("HY4A_ROW_HALVES", "1")] if self.live and row_split else [])
                    + ctx2_defines
                    + ([("HY4A_PLACED", "1")] if placed_here else [])
                    + ([("HY4A_ROW_SEQ", "1")] if self.fixed_land and not r16 else []),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / ("attn_merge16_compute.cpp" if r16 else "attn_merge_compute.cpp")),
                    core_ranges=merge_set,
                    compile_time_args=ct + [M_T0_MS, M_T0_O, M_T1_MS, M_T1_O, scale] + ([M_CTL] if r16 else []),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=self.merge_fp32, math_approx_mode=False
                    ),
                    compiler_include_paths=self.include_paths,
                ),
            ]
            desc.cbs = list(desc.cbs) + [
                self._tiny_cb(merge_set, M_ACC_O, 16),
                self._tiny_cb(merge_set, M_ACC_MS, 1),
                self._tiny_cb(merge_set, M_SEND_MS, 1),
                self._tiny_cb(merge_set, M_SEND_O, 16),
                self._tiny_cb(merge_set, M_FINAL, 16),
                self._tiny_cb(merge_set, M_IN, in_partials * (PART // ROW_TILE)),
                self._tiny_cb(merge_set, M_T0_MS, 1),
                self._tiny_cb(merge_set, M_T0_O, 16),
                self._tiny_cb(merge_set, M_T1_MS, 1),
                self._tiny_cb(merge_set, M_T1_O, 16),
                sink,
            ]
            if r16:  # one word from the data-movement kernel to the merge kernel: how many chains
                fmt = ttnn.CBFormatDescriptor(buffer_index=M_CTL, data_format=ttnn.bfloat16, page_size=64)
                desc.cbs = list(desc.cbs) + [
                    ttnn.CBDescriptor(total_size=64, core_ranges=merge_set, format_descriptors=[fmt])
                ]
        # the post group
        # (post_hold_us: the post units' weight streams start this long after P2's start. They are 3.6 MB a chip, complete
        # 12 us after the launch and are wanted about 80 us after it, while the row readers' reads of the same first
        # microseconds are P2's critical path: tests/test_read_timeline.py. HY4_ATTN_POST_HOLD_US, default 0)
        self.post.reader_hold_us = self.post_hold_us
        d, _ = self.post.descriptor()
        self._wrap_hub(
            self.post,
            d,
            "attn_post_hub.cpp",
            [
                self.post.done_units(0),
                self.post.done_address(0),
                self.at(lay.post_out),
                # (x4="quad" / "col2": and the coordinator, when its staging slots in X5's staging are free)
                len(MERGE) + int(quad or col2),
                self.noc_word(PRE_HUB),
                self.at(lay.pre_out) + P.PRE_GATE * lay.row_tile,
                P.PRE_GATE_TILES * lay.row_tile,
                L.HEADS_PER_CHIP * P.POST_CTX_TILES,
            ]
            + t.feed_args(coord, x5_planes),
            defines=t.feed_defines(x5_planes) if not topo.is_head(coord) else (),
        )
        desc.kernels = list(desc.kernels) + list(d.kernels)
        desc.cbs = list(desc.cbs) + list(d.cbs)
        io += ([] if self.sink_args else [self.sink]) + [self.post.weights, self.post.go]
        if topo.is_head(coord):
            targets, f_address = None, self.f.buffer_address()
            if root and r16:
                # F as two 8-row payloads: the first half of the reduce cores hold rows 0..7 (the first site's F
                # rows, in its core order), the second half rows 8..15 (the second site's range of the arena)
                owner = self if self.host is None else self.host
                half = t.parts // 2
                assert t.parts % 2 == 0
                targets, f_address = [], []
                for site, address in ((self.site, self.f.buffer_address()), (owner.site2, self.at(lay.s2_f))):
                    cores = [(k.x, k.y) for k in site.cores]
                    per = len(cores) // half
                    assert per * half == len(cores)
                    targets += [cores[k * per : (k + 1) * per] for k in range(half)]
                    f_address += [address] * half
            elif root:
                site = [(k.x, k.y) for k in self.site.cores]
                per = len(site) // t.parts
                targets = [site[k * per : (k + 1) * per] for k in range(t.parts)]
            t.add_reduce(desc, coord, targets, f_address, planes=x5_planes)
        if sender.ops:  # (the root alone has nothing to send)
            sender.finish(desc)
            self.parsed[("p2", coord)] = sender.parsed
            self.hand_overs[coord] = list(sender.op_handovers)  # per op: how often it is handed over in a pass
        return desc, io

    def x4q_senders(self, coord):
        """(the chip whose east neighbour ``coord`` is, the one whose west neighbour, the one whose opposite chip),
        None where there is none: who lands on its three row landings."""
        r = coord[0]
        row = [p for p in self.topo.chips if p[0] == r]
        return [next((p for p in row if self.x4q_partners(p)[k] == tuple(coord)), None) for k in range(3)]

    def p2_peers(self, coord):
        """The chips whose partials are merged into ctx of the chip at ``coord`` (itself first), in the layer's form
        of X4."""
        coord = tuple(coord)
        r, c = coord
        if self.x4 != "quad":
            rows, cols = self.p2_sources(coord)
            peers = [coord] + [(g, c) for g in rows]
            for k in cols:
                peers += [(r, k)] + [(g, k) for g in self.p2_sources((r, k))[0]]
            return peers
        # the own pair of the own group over this chip and the two that send along the row; the same of every column
        # partner; the opposite chip's merge over its column
        peers = []
        for chip in [coord] + [(g, c) for g in self.p2_sources(coord)[0]]:
            peers += [chip] + [p for p in self.x4q_senders(chip)[:2] if p is not None]
        opp = self.x4q_senders(coord)[2]
        if opp is not None:
            peers += [opp] + [(g, opp[1]) for g in self.p2_sources(opp)[0]]
        assert len(set(peers)) == len(peers), (coord, peers)
        return peers

    def x4q_order(self, r):
        """The 8 head groups in the order the chips of mesh row ``r`` hand their stage-1 pieces over: their own
        group's first (its row merge is the first operand of every final chain of the row, and the column partners
        need nothing of it), then the column partners one row down, one row up, two down, two up, ... (the column
        pieces go north and south in turn)."""
        return [(r + k) % 8 for k in X4Q_STEPS]

    def x4q_col_sources(self, r, rows):
        """The column partners (mesh rows) of the chip of mesh row ``r`` in the order their pieces for it are handed
        over (x4q_order of each): the one fixed sequence its column chains merge in."""
        return [g for g in ((r - k) % 8 for k in X4Q_STEPS[1:]) if g in rows]

    def x4q_partners(self, coord):
        """(east neighbour, west neighbour, opposite chip) of the chip at ``coord`` in its mesh row, None for one
        that does not take part or is the same chip as one before it."""
        r, c = coord
        width = self.topo.mesh_shape[1]
        out = []
        for k in (1, -1, 2):
            p = (r, (c + k) % width)
            out.append(p if p in self.topo.chips and p != tuple(coord) and p not in out else None)
        return out

    def _p2_quad(self, desc, coord, ready, rows, cols):
        """X4 in its four-link form on the chip at ``coord`` (kernels/attn_x4q_coord.cpp says what goes where): the
        sender's ops, the coordinator, the landings' relays and the chain cores. Returns the Sender."""
        topo, t, lay = self.topo, self.t, self.lay
        r, c = coord
        east, west, opp = self.x4q_partners(coord)
        has_e, has_w, has_opp = east is not None, west is not None, opp is not None
        # who sends to this chip along its row: the chip whose EAST neighbour it is, the one whose WEST neighbour
        from_west, from_east, from_opp = self.x4q_senders(coord)
        assert (from_opp is not None) == has_opp, (coord, from_opp, opp)
        self.feeds[("p2", coord)] = []
        assert (
            self.sink_args and self.sink_peer is not None
        ), "x4='quad' builds the sink peer from arguments: sink_args, set_sink"
        assert self.merge_fp32, "x4='quad': the merges' Float32 DEST"
        b0, b1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
        absent = 0xFFFFFFFF
        noc = self.noc_word
        sender = Sender(
            self.mesh,
            coord,
            SENDER,
            ready,
            self.wait_limit,
            served=self.aword(W_SERVED),
            parse_page=tp.address(self.parse) if self.parse_only else None,
            handovers=self.aword(W_HAND),
        )
        if coord != topo.root:
            t.reduce_ops(sender, coord)
        # (a packet = a partial: a piece is two equal packets; tests/test_x4q_transport.py says why)
        chunk = min(t.chunk, PART)
        slots, stage2 = self.at(lay.staging), self.at(A_COL + X4Q_SLOTS_B * X4Q_PIECE)
        land = self.at(A_X4Q_LAND)
        op = lambda core, slot, counter, dst, n: sender.op(
            slots, X4Q_PIECE, chunk, core, slot, self.aword(counter), [unicast(dst)], own=False, handovers=n * X4Q_PARTS
        )
        e_op = op(X4Q_LW, land, W_ROWARR, east, 8) if has_e else NONE
        w_op = op(X4Q_LE, land, W_ROWARR, west, 8) if has_w else NONE
        col_ops = {g: op(MERGE[r], self.at(A_X4Q_COL), W_COLARR, (g, c), 2) for g in rows}
        opp_op = op(X4Q_LO, land, W_ROWARR, opp, 1) if has_opp else NONE
        order = self.x4q_order(r)
        # the coordinator on the sender core's second processor (count words: the groups' C_GROUP words; the stage-2
        # slots' in words 0..7 of the sender core, which has no other use for them)
        sx, sy = SENDER
        rt = ttnn.RuntimeArgs()
        rt[sx][sy] = (
            [ready, self.aword(W_SERVED), self.aword(W_HAND), self.aword(W_ASTATUS), t.word_address(tp.W_STAMP)]
            + [self.aword(W_CGROUP), L.ROWS, self.aword(0), X4Q_PIECE, slots, X4Q_SLOTS_A + X4Q_SLOTS_B, stage2, r]
            + [self.at(A_X4Q_PIECES + k * X4Q_PIECE) for k in (1, 3, 2)]
            + [e_op, w_op, opp_op]
            + [col_ops.get(g, NONE) for g in range(8)]
            + [2 if g == r else 1 for g in range(8)]
            + [noc(m) for m in MERGE]
            + order
            + [X4Q_SLOTS_A, A_COL - lay.staging, noc(POST_HUB), self.aword(W_CTX), X4Q_PARTS]
        )
        desc.kernels = list(desc.kernels) + [
            self._dm(
                "attn_x4q_coord.cpp",
                tp.core_set([SENDER]),
                rt,
                b1,
                ttnn.NOC.NOC_1,
                defines=[("X4Q_WAIT_LIMIT", f"{max(self.wait_limit // 10, 1000)}u")],
            )
        ]
        # the relays of the three landings on (6, 0..2): the n-th arrival is told to whoever reads it
        relays = {}
        if from_west is not None:  # (its E op lands on X4Q_LW)
            relays[X4Q_LW] = [[(noc(MERGE[g]), W_ROWMASK | (0 << 8))] for g in order]
        if from_east is not None:
            relays[X4Q_LE] = [[(noc(MERGE[g]), W_ROWMASK | (1 << 8))] for g in order]
        if has_opp:
            relays[X4Q_LO] = [[(noc(k), W_ROWMASK | (0 << 8)) for k in X4Q_FINAL]]
        if relays:
            rt = ttnn.RuntimeArgs()
            for core, arrivals in relays.items():
                args = [W_ROWARR, len(arrivals), X4Q_PARTS]
                for targets in arrivals:
                    targets = list(targets) + [(absent, 0)] * (2 - len(targets))
                    args += [v for pair in targets for v in pair]
                rt[core[0]][core[1]] = args
            desc.kernels = list(desc.kernels) + [
                self._dm("attn_x4q_relay.cpp", tp.core_set(sorted(relays)), rt, b0, ttnn.NOC.NOC_0)
            ]
        row_in = [(W_ROWMASK | (0 << 8), X4Q_LW)] if X4Q_LW in relays else []
        row_in += [(W_ROWMASK | (1 << 8), X4Q_LE)] if X4Q_LE in relays else []
        sequence = self.x4q_col_sources(r, rows)
        scale = int.from_bytes(np.float32(self.sm.cfg.scale).tobytes(), "little")
        own_bits = (
            self.sink_peer[8 * r + 2 * c : 8 * r + 2 * c + 2].to(torch.bfloat16).view(torch.int16).to(torch.int32)
        )
        sink_words = [int(own_bits[k % 2]) & 0xFFFF for k in range(8)]  # tile row 2 i + j: head j of the pair
        cb_ct = [M_ACC_MS, M_ACC_O, M_SEND_MS, M_SEND_O, M_SINK, M_FINAL, M_IN]

        def chain(cores, passes, inputs, final, scatter, args_of):
            """One kind of chain core: its data-movement kernel, its merge kernel, its buffers."""
            cores = list(cores)
            core_set = tp.core_set(cores)
            rt = ttnn.RuntimeArgs()
            for k, core in enumerate(cores):
                a = args_of(k)
                passes_rt = [
                    v for p in range(2) for v in (a["passes"][p] if p < len(a["passes"]) else [absent, 0, absent, 0])
                ]
                rt[core[0]][core[1]] = (
                    [a["need"], noc(a["local"][0]), a["local"][1]]
                    + list(a.get("tell", [absent, absent]))
                    + [noc(POST_HUB), self.at(lay.post_x), a.get("user", 0), self.at(A_X4Q_FIN)]
                    + passes_rt
                    + list(a.get("finals", [absent] * 4))
                    + (sink_words if final else [0] * 8)
                    + [v for where, core_in, address in a["inputs"] for v in (where, noc(core_in), address)]
                )
                assert len(a["inputs"]) == inputs, (coord, core, len(a["inputs"]), inputs)
            ct = [passes, inputs, int(final), int(scatter)] + cb_ct
            kernels = [self._dm("attn_x4q_dm.cpp", core_set, rt, b1, ttnn.NOC.NOC_1, ct=ct)]
            if final or inputs:
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "attn_x4q_compute.cpp"),
                        core_ranges=core_set,
                        compile_time_args=[passes, inputs, int(final)]
                        + cb_ct
                        + [M_T0_MS, M_T0_O, M_T1_MS, M_T1_O, scale],
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                        ),
                        compiler_include_paths=self.include_paths,
                    )
                )
            desc.kernels = list(desc.kernels) + kernels
            tiles = PART // ROW_TILE
            desc.cbs = list(desc.cbs) + [
                self._tiny_cb(core_set, M_ACC_O, 16),
                self._tiny_cb(core_set, M_ACC_MS, 1),
                self._tiny_cb(core_set, M_SEND_MS, 1),
                self._tiny_cb(core_set, M_SEND_O, 16),
                self._tiny_cb(core_set, M_FINAL, 16),
                self._tiny_cb(core_set, M_IN, 2 * tiles),
                self._tiny_cb(core_set, M_T0_MS, 1),
                self._tiny_cb(core_set, M_T0_O, 16),
                self._tiny_cb(core_set, M_T1_MS, 1),
                self._tiny_cb(core_set, M_T1_O, 16),
                self._tiny_cb(core_set, M_SINK, tiles),
            ]

        def group_args(g):  # merge core g: its group's own pair with the two row neighbours' pieces, both quads
            if g == r:
                passes = [
                    [noc(X4Q_FINAL[q]), self.at(A_X4Q_LOCAL), noc(X4Q_FINAL[q]), self.aword(W_LOCAL)] for q in range(2)
                ]
            elif g in col_ops:
                slot = stage2 + g * X4Q_PIECE
                passes = [[noc(SENDER), slot, absent, 0], [noc(SENDER), slot + PART, noc(SENDER), self.aword(g)]]
            else:
                passes = [[absent, 0, absent, 0]] * 2
            return dict(
                need=L.ROWS,
                local=(MERGE[g], self.at(A_X4Q_PIECES)),
                tell=[noc(k) for k in X4Q_OPP] if g == r and has_opp else [absent, absent],
                user=g,
                passes=passes,
                inputs=[(where, core, land + g * X4Q_PIECE) for where, core in row_in],
            )

        chain(MERGE, 2, len(row_in), False, True, group_args)
        if has_opp:  # the opposite pair of the own group, merged over the column: to the chip two columns away
            chain(
                X4Q_OPP,
                1,
                len(sequence),
                False,
                False,
                lambda q: dict(
                    need=1,
                    local=(MERGE[r], self.at(A_X4Q_PIECES + 2 * X4Q_PIECE) + q * PART),
                    passes=[[noc(SENDER), stage2 + r * X4Q_PIECE + q * PART, noc(SENDER), self.aword(r)]],
                    inputs=[(W_COLMASK | (g << 8), MERGE[g], self.at(A_X4Q_COL) + q * PART) for g in sequence],
                ),
            )
        chain(
            X4Q_FINAL,
            1,
            len(sequence) + int(has_opp),
            True,
            False,
            lambda q: dict(
                need=1,
                local=(X4Q_FINAL[q], self.at(A_X4Q_LOCAL)),
                finals=[noc(MERGE[4 * q + i]) for i in range(4)],
                passes=[[absent, 0, absent, 0]],
                inputs=[(W_COLMASK | (g << 8), MERGE[g], self.at(A_X4Q_COL) + X4Q_PIECE + q * PART) for g in sequence]
                + ([(W_ROWMASK | (0 << 8), X4Q_LO, land + q * PART)] if has_opp else []),
            ),
        )
        return sender

    def p2(self, stage="all", layer=None):
        """(io tensors, MeshProgramDescriptor) of P2. stage "attention": the sparse attention and the relays only
        (bring-up: the partials stay on the attention cores and their counts on the merge and sender cores).
        layer: a LayerSet (default: the current set)."""
        if layer is not None:
            with self._bound(layer):
                return self.p2(stage)
        key = ("p2", stage)
        if key not in self._programs:
            assert self.post is not None and self.sm is not None, "set_weights and set_cache first"
            mesh_desc = ttnn.MeshProgramDescriptor()
            io = [self.arena, self.words] + self.t.io() + ([self.parse] if self.parse_only else [])
            for coord in self.topo.chips:
                desc, chip_io = self._p2_chip(coord, stage)
                io += chip_io
                mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
            unique = []
            for tensor in io + [self.f]:
                if not any(tensor is u for u in unique):
                    unique.append(tensor)
            self._programs[key] = (unique, mesh_desc)
        return self._programs[key]

    def run_p2(self, stage="all", layer=None):
        io, desc = self.p2(stage, layer)
        (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ host side
    def _replicated(self, data, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(data, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def live_defines(self):
        return [("HY4A_LIVE", f"{tp.address(self.live_mask)}u")] if self.live else []

    def set_live(self, mask=0xFF):
        """live=True: the rows in use in the next passes, bit u = token row u (it stays until the next call; every
        row at construction). One host write of a word to every core of every chip (the mask is the host set's: a
        second program set's call writes the same tensor). A row whose bit is clear must idle (no token: its count
        in the selection is 0); its partials do not travel in X4."""
        assert self.live and 0 <= mask < (1 << L.ROWS), mask
        words = torch.zeros(self.grid[0] * self.grid[1], 16, dtype=torch.int32)
        words[:, 0] = mask
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(self._replicated(words, ttnn.uint32), self.live_mask)
        ttnn.synchronize_device(self.mesh)
        owner = self if self.host is None else self.host
        owner._live_set = mask

    def set_mask(self, mask=0xFFFF):
        """The pass's row mask (16 rows): bit r = token row r is live. A host write of one word per core; a row that
        is not live must also have a zero count in the selection table's count row."""
        assert self.mask is not None and 0 <= mask < (1 << self.rows)
        words = torch.zeros(self.grid[0] * self.grid[1], 16, dtype=torch.int32)
        words[:, 0] = mask
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(self._replicated(words, ttnn.uint32), self.mask)
        ttnn.synchronize_device(self.mesh)

    def set_streams(self, x):
        """[8, 4, 6144] -> the root's streams (written to every chip: only the root's are used). 16 rows
        ([16, 4, 6144]): rows 8..15 are the second site's, a range of the root's arena on its cores: they go
        through write_arena (a host write of the whole arena: before a step, never between P1 and P2)."""
        pages = ihc_layout.streams_to_pages(x[: L.ROWS]).reshape(1, 1, 32, -1)
        ttnn.copy_host_to_device_tensor(self._replicated(pages, ttnn.float32, ttnn.TILE_LAYOUT), self.streams)
        if self.rows != L.ROWS:
            assert x.shape[0] == self.rows, tuple(x.shape)
            m = ihc_layout.streams_to_pages(x[L.ROWS :])
            per = HIDDEN // len(self.site2.cores)
            self.write_arena(
                {
                    (self.topo.root, (c.x, c.y)): [(self.lay.s2_x, pages_bytes(m[:, k * per : (k + 1) * per]))]
                    for k, c in enumerate(self.site2.cores)
                }
            )

    def set_f(self, f):
        """F of the sublayer before, [rows, 6144]. 16 rows: rows 0..7 into the first site's F tensor, rows 8..15 into
        the second site's range of the root's arena (a host write of the whole arena: bring-up rungs only)."""
        pages = ihc_layout.rows_to_pages(f[: L.ROWS]).reshape(1, 1, 32, -1)
        ttnn.copy_host_to_device_tensor(self._replicated(pages, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.f)
        if self.rows != L.ROWS:
            per = HIDDEN // len(self.site2.cores)
            self.write_arena(
                {
                    (self.topo.root, (c.x, c.y)): [
                        (self.lay.s2_f, bytes(bf16_bytes(L.to_row_tiles(f[L.ROWS :, k * per : (k + 1) * per]))))
                    ]
                    for k, c in enumerate(self.site2.cores)
                }
            )

    def set_rope(self, cos, sin):
        """The interleaved RoPE tables of the 8 rows' positions ([8, 64] each, tt/frames.py rope_tables)."""
        tiles = L.to_row_tiles(torch.cat((L.rope_tile(cos), L.rope_tile(sin)), dim=1)).reshape(-1, 256)
        ttnn.copy_host_to_device_tensor(self._replicated(tiles, ttnn.bfloat16), self.rope)
        if self.append is not None:  # the append's own copy: plain [32, 32] tiles, rows 0..7 the token rows
            cs = torch.zeros(1, 1, 32, 4 * L.TILE)
            cs[0, 0, : self.rows] = torch.cat((cos, sin), dim=1).float()
            ttnn.copy_host_to_device_tensor(self._replicated(cs, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.cs)

    # ------------------------------------------------------------------------------------------ the latent append
    def set_kv_norm(self, weight, eps=1e-6):
        """The layer's kv_a_layernorm weight [512] (a DRAM tensor of 16 tiles, the weight on every row) and eps."""
        assert self.append is not None and tuple(weight.shape) == (L.KV_LORA,)
        tiles = weight.float().reshape(1, 1, 1, L.KV_LORA).expand(1, 1, 32, L.KV_LORA).contiguous()
        self.kv_norm = ttnn.from_torch(
            tiles, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.kv_norm_eps = float(eps)
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p1"}

    def set_positions(self, positions):
        """positions [8]: the token rows' sequence positions of this step (0xFFFFFFFF: an idle row). In place."""
        value = (
            torch.full((16,), 0xFFFFFFFF, dtype=torch.int64)
            if self.rows != L.ROWS
            else torch.zeros(16, dtype=torch.int64)
        )
        value[: len(positions)] = torch.as_tensor(positions, dtype=torch.int64) & 0xFFFFFFFF
        value = torch.where(value >= 1 << 31, value - (1 << 32), value).to(torch.int32).reshape(1, 1, 1, 16)
        ttnn.copy_host_to_device_tensor(self._replicated(value, ttnn.uint32), self.positions)

    def append_geometry(self):
        """fused/kv_store's geometry of the store set_cache gave: slot-major, ``rows_per_slot / 256`` frames a slot."""
        cfg = self.sm.cfg
        assert cfg.rows_per_slot % kv_frames.FRAME_ROWS == 0, "the frame table addresses frames of 256 stripe rows"
        kind = kv_frames.Kind("latent", cfg.num_layers, cfg.row_bytes, cfg.shard_rows * cfg.row_stride, cfg.row_stride)
        return kv_frames.Geometry.contiguous(kind, cfg.rows_per_slot // kv_frames.FRAME_ROWS)

    def set_frames(self, tables=None):
        """The frame tables of the 8 token rows (``tables``: 8 x 128 frame bases; default: the identity tables of
        the slot-major store, under which the append writes where sparse_mla's reader reads)."""
        if tables is None:
            g = self.append_geometry()
            tables = [g.identity_table(u) for u in range(self.rows)]
        self.frames.write([v for t in tables for v in t])

    # ------------------------------------------------------------------------------------------ the index-key append
    def set_key_norm(self, weight, bias, eps=1e-5):
        """The layer's key LayerNorm weight and bias [128] in the key's column order (tt/frames.py indexer_weights:
        [rope 64, interleaved | pass 64]) and eps, as a DRAM tensor of 12 tiles, every row the same: weight | bias,
        6 tiles each: the key's 4, then those of the rope tiles' twins (the key core normalises the rope tiles a
        second time with the members of every pair exchanged; twin column j takes sign(j) w[j ^ 1] and
        sign(j) b[j ^ 1], sign = -1 on even columns, so the normalised twin is (-k[2 i + 1], k[2 i]), the second
        operand of the rotation)."""
        assert self.append is not None and self.full and tuple(weight.shape) == tuple(bias.shape) == (L.IDX_DIM,)
        swap = torch.arange(L.ROPE) ^ 1
        sign = torch.where(torch.arange(L.ROPE) % 2 == 0, -1.0, 1.0)
        twin = lambda v: v.float()[: L.ROPE][swap] * sign
        row = torch.cat((weight.float(), twin(weight), bias.float(), twin(bias)))
        tiles = row.reshape(1, 1, 1, -1).expand(1, 1, 32, row.numel()).contiguous()
        self.key_wb = ttnn.from_torch(
            tiles, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.key_eps = float(eps)
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p1"}

    def set_keys(self, keys, rank, layers, geometry=None, tables=None):
        """The index-key store (the prefill stack's tensor or indexer_scan.keys_to_device's: per chip
        [slots, 1, stripe rows, 128] BFP8 tiles, a 32-row block of 4 tiles per DRAM bank in turn), this layer's
        ``rank`` among the store's ``layers`` layer slots a user, and the frame tables of the 8 token rows (default:
        the identity tables of the slot-major store, slot = user * layers + rank; ``geometry``: fused/kv_store's,
        default slot-major)."""
        assert self.full and self.append is not None, "the key append is P1's on a full layer with append="
        rows = keys.shape[2]
        assert rows % kv_frames.FRAME_ROWS == 0, "the frame table addresses frames of 256 stripe rows"
        kind = kv_frames.Kind("index", int(layers), L.IDX_DIM, KEY_BLOCK_BYTES, 0)
        self.key_geometry = (
            kv_frames.Geometry.contiguous(kind, rows // kv_frames.FRAME_ROWS) if geometry is None else geometry
        )
        self.keys, self.key_rank = keys, int(rank)
        assert 0 <= self.key_rank < self.key_geometry.kind.layers
        self.set_key_frames(tables)
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p1"}

    def set_key_rank(self, rank):
        """The current layer's rank among the key store's layer slots (set_keys gave the store; a LayerSet taken
        with layer_set() keeps its own rank and its own key LayerNorm tensor)."""
        assert self.key_geometry is not None and 0 <= int(rank) < self.key_geometry.kind.layers
        self.key_rank = int(rank)
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p1"}

    def set_key_frames(self, tables=None):
        if tables is None:
            tables = [self.key_geometry.identity_table(u) for u in range(L.ROWS)]
        self.key_frames.write([v for t in tables for v in t])

    # ------------------------------------------------------------------------------------------ the index query
    def set_scan(self, scan):
        """The scan whose query P1 writes (fused/indexer_scan Scan with ScanConfig(query_rows=True), 8 users = the 8
        token rows): its query tensor (per user 4 BF16 tiles [32 heads x 32 dims]) and its step tensor (a 128-byte
        page per user; P1 writes words 16..31, the 32 head-sum multipliers = the head weights, unfolded; words 4, 5,
        the context length and the centre, stay the host's)."""
        assert self.index_query, "AttnLayer(index_query=True)"
        assert scan.cfg.query_rows and scan.cfg.users == L.ROWS and scan.cfg.selectors == "l1", scan.cfg
        self.scan_qt, self.scan_step = scan.qt, scan.step
        self._programs = {k: v for k, v in self._programs.items() if k[0] != "p1"}

    def idx_prefill(self, coord, query, head_w=None):
        """What an ABSENT chip ``coord`` would have landed on the idx cores with Xa, as arena updates for every chip
        that takes part: its index head's query for the token rows [8, 128] (BF16 values, the pre group's tiles
        19..22) and, for chip 22, its pool tile, the head weights [8, 32]."""
        chip = self.topo.chip(coord)
        items = [(self.lay.idx_land + chip * P.IDX_TILES * ROW_TILE, bf16_bytes(L.to_row_tiles(query)))]
        if head_w is not None:
            assert L.pool_of(chip, True)[0] == "head_w"
            items.append((self.lay.idx_w, bf16_bytes(L.to_row_tiles(head_w))))
        return {(c, IDX): list(items) for c in self.topo.chips}

    def read_idx(self, coord, image=None):
        """ "landed": the 32 chips' index-query tiles as they landed on the chip's idx core, [32 heads, 8 token rows,
        128] (the device's frame: RoPE on the leading 64 dims, Hadamard basis); "head_w": the head-weight tile as it
        landed, [8 token rows, 32 heads]; "own": the chip's own tiles in its pre hub's output buffer, [8, 128]."""
        image = self.read_arena(coord) if image is None else image
        tiles = lambda core, off, n: L.from_row_tiles(
            bytes_bf16(self.arena_bytes(image, core, off, n * ROW_TILE), (n, ROW_TILE // 2))
        )
        landed = tiles(IDX, self.lay.idx_land, CHIPS * P.IDX_TILES).reshape(L.ROWS, CHIPS, L.IDX_DIM).permute(1, 0, 2)
        return {
            "landed": landed.contiguous(),
            "head_w": tiles(IDX, self.lay.idx_w, 1),
            "own": tiles(PRE_HUB, self.lay.pre_out + P.PRE_IDX * ROW_TILE, P.IDX_TILES),
        }

    def key_prefill(self, coord, tile):
        """What an ABSENT chip ``coord`` (one of chips 18..21 of a full layer) would have landed with Xa's pool op,
        as arena updates for every chip that takes part: its tile of the raw key [8, 32] (BF16 values)."""
        pool = L.pool_of(self.topo.chip(coord), True)
        assert pool is not None and pool[0] == "key"
        item = (self.lay.key_raw + pool[1] * ROW_TILE, bf16_bytes(L.to_row_tiles(tile)))
        return {(c, KEY): [item] for c in self.topo.chips}

    def read_key(self, coord, image=None):
        """ "raw": the key tiles as they landed, [8, 128] (wk(x) in the device's column order); "rot": the keys the
        key core finished before the Hadamard basis, BF16 [8, 128] (LayerNorm, rotation: what its matmul saw);
        "packed": the 4 BFP8 tiles it packed, bytes [4352] (the token rows are tile rows 0..7); "where": per token
        row the block it was written to on this chip as (DRAM bank, byte offset in the bank) or None; "groups": the
        blocks of the pass, each {"where", "rows": its token rows, "before": the block's bytes as the writer read
        them, "after": as DRAM holds them after the pass (read again by the writer after its writes drained)}.
        (append_keep)"""
        image = self.read_arena(coord) if image is None else image
        tiles = lambda off: L.from_row_tiles(
            bytes_bf16(self.arena_bytes(image, KEY, off, KEY_TILES * ROW_TILE), (KEY_TILES, ROW_TILE // 2))
        )
        raw = lambda off, n: np.frombuffer(
            self.arena_bytes(image, KEY, self.lay.key_keep + off, n), dtype=np.uint8
        ).copy()
        info = raw(K_INFO, 64).view(np.uint32)
        where = [None if int(w) == 0xFFFFFFFF else (int(w) & 15, int(w) & ~15) for w in info[1 : 1 + L.ROWS]]
        groups = []
        for u, w in enumerate(where):  # (attn_key_rows.hpp group_rows: a group per distinct block, in token-row order)
            if w is None:
                continue
            for g in groups:
                if g["where"] == w:
                    g["rows"].append(u)
                    break
            else:
                n = len(groups)
                groups.append(
                    {
                        "where": w,
                        "rows": [u],
                        "before": raw(K_BEFORE + n * KEY_BLOCK_BYTES, KEY_BLOCK_BYTES),
                        "after": raw(K_AFTER + n * KEY_BLOCK_BYTES, KEY_BLOCK_BYTES),
                    }
                )
        assert int(info[0]) == len(groups), (int(info[0]), len(groups))
        return {
            "raw": tiles(self.lay.key_raw),
            "rot": tiles(self.lay.key_keep + K_ROT),
            "packed": raw(K_PACKED, KEY_BLOCK_BYTES),
            "where": where,
            "groups": groups,
        }

    def pool_prefill(self, coord, tile):
        """What an ABSENT chip ``coord`` (one of chips 0..17) would have landed with Xa's pool op, as arena updates
        for every chip that takes part: its pool tile [8, 32] (BF16 values)."""
        chip = self.topo.chip(coord)
        assert (L.pool_of(chip, self.full) or ("", 0))[0] == "kv"
        item = (self.lay.ap_raw + chip * self.lay.row_tile, bf16_bytes(L.to_row_tiles(tile)))
        return {(c, APPEND): [item] for c in self.topo.chips}

    def read_append(self, coord, image=None):
        """ "raw": the pool tiles as they landed, [8, 576] (kv_a(x): k_pass | k_rope before the norm and the
        rotation); "rows": the rows the append core finished, BF16 [8, 576] (k_pass after the kv norm | k_rope after
        the rotation): what its cast saw and what it stored as the RoPE part (append_keep)."""
        image = self.read_arena(coord) if image is None else image
        rt = self.lay.row_tile
        tiles = lambda off: L.from_row_tiles(
            bytes_bf16(self.arena_bytes(image, APPEND, off, AP_TILES * rt), (AP_TILES, rt // 2))
        )
        return {"raw": tiles(self.lay.ap_raw), "rows": tiles(self.lay.ap_lat)}

    def _core_index(self, core) -> int:
        return core[1] * self.grid[0] + core[0]

    def read_arena(self, coord) -> np.ndarray:
        """A chip's arena as bytes [cores, ARENA_BYTES]; core (x, y) is row y * grid_x + x."""
        ttnn.synchronize_device(self.mesh)
        t = ttnn.to_torch(ttnn.get_device_tensors(self.arena)[self.topo.chip(coord)])
        return (
            t.to(torch.int32)
            .numpy()
            .astype(np.uint32)
            .reshape(self.grid[0] * self.grid[1], self.lay.arena // 4)
            .view(np.uint8)
        )

    def arena_bytes(self, image, core, offset, nbytes) -> bytes:
        return image[self._core_index(core), offset : offset + nbytes].tobytes()

    def write_arena(self, updates):
        """updates: {(coord, core): [(offset, bytes), ...]}. Overwrites the whole arena of every chip (ranges not
        named keep what earlier calls of this function wrote, zero otherwise): a host write, mesh idle, for
        bring-up rungs only."""
        chips = self.mesh.get_num_devices()
        cores = self.grid[0] * self.grid[1]
        if self._shadow is None:
            self._shadow = {}
        for (coord, core), items in updates.items():
            image = self._shadow.setdefault(self.topo.chip(coord), np.zeros((cores, self.lay.arena), dtype=np.uint8))
            for offset, raw in items:
                image[self._core_index(core), offset : offset + len(raw)] = np.frombuffer(bytes(raw), dtype=np.uint8)
        zero = None
        shards = []
        for chip in range(chips):
            if chip in self._shadow:
                data = torch.from_numpy(self._shadow[chip].view(np.int32).reshape(-1, 256).copy())
            else:
                zero = torch.zeros(cores * self.lay.arena // 1024, 256, dtype=torch.int32) if zero is None else zero
                data = zero
            shards.append(ttnn.from_torch(data, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, self.mesh.shape), self.arena)
        ttnn.synchronize_device(self.mesh)

    def read_words(self) -> dict:
        ttnn.synchronize_device(self.mesh)
        tensors = ttnn.get_device_tensors(self.words)
        return {
            c: ttnn.to_torch(tensors[self.topo.chip(c)]).reshape(-1, self.n_words).to(torch.int64) & 0xFFFFFFFF
            for c in self.topo.chips
        }

    def status(self, p1_only=False) -> dict:
        """Everything that is not at rest after a run: the transport's words and this piece's words of every chip
        that takes part. Empty when the run completed. p1_only: P1 ran alone, so the arrivals of X3 are still
        counted on the landing cores (P2's relays take them): each must be the number of chips of its head group
        that take part."""
        out = dict(self.t.status())
        landed = {}
        for c in self.topo.chips:
            g = self.topo.chip(c) // 4
            landed[g] = landed.get(g, 0) + 1
        for coord, words in self.read_words().items():
            for i in range(words.shape[0]):
                core = (i % self.grid[0], i // self.grid[0])
                want = {W_QARR: landed.get(MERGE.index(core), 0)} if p1_only and core in MERGE else {}
                if want and self.early_q:  # (one count per source chip, in words 0..3; two with X3 as two ops)
                    n = self.x3_parts if self._all_routes(coord) else 1
                    want = {j: n for j in range(4) if (self.q_sources(MERGE.index(core)) >> j) & 1}
                bad = {w: hex(int(words[i][w])) for w in REST_WORDS if int(words[i][w]) != want.get(w, 0)}
                if bad:
                    out[(coord, core, "attn")] = bad
        return out

    def reset_words(self):
        """This piece's words to zero (after P1 ran alone: the X3 arrivals nobody took)."""
        zeros = torch.zeros(self.grid[0] * self.grid[1], self.n_words, dtype=torch.int32)
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(self._replicated(zeros, ttnn.uint32), self.words)
        ttnn.synchronize_device(self.mesh)

    def proj_status(self, image, prog):
        """A group's status words (uint32) from a chip's arena image."""
        raw = self.arena_bytes(image, (prog.hub.x, prog.hub.y), prog.offsets["status"], 4 * P.STATUS_WORDS)
        return [int(v) for v in np.frombuffer(raw, dtype=np.uint32)]

    def reset(self):
        """After a run that left a status: every word to zero (transport, this piece, the groups' go words)."""
        self.t.reset()
        zeros = torch.zeros(self.grid[0] * self.grid[1], self.n_words, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(self._replicated(zeros, ttnn.uint32), self.words)
        pre_rect = PRE_RECT if self.pre_row is None else self.pre_row.rect_cores
        for prog, rect in ((self.pre, pre_rect), (self.query, QUERY_RECT), (self.post, POST_RECT)):
            (x0, y0), (x1, y1) = rect
            go = torch.zeros((x1 - x0 + 1) * (y1 - y0 + 1), 16, dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(self._replicated(go, ttnn.uint32), prog.go)
        ttnn.synchronize_device(self.mesh)

    def scribble_site2(self, seed=0):
        """Bring-up / tests: random bytes over every range of the second site (16 rows) in the root's arena, its
        streams included, as a pass of other programs between two steps may leave them (a whole-arena host write:
        everything not written through write_arena before becomes zero). The step's first program must write the
        streams again before P1 (the embedding; in this piece's tests set_streams)."""
        lay = self.lay
        g = np.random.default_rng(seed)
        self.write_arena(
            {
                (self.topo.root, (c.x, c.y)): [
                    (lay.s2_x, g.integers(0, 256, lay.s2_end - lay.s2_x, dtype=np.uint8).tobytes())
                ]
                for c in self.site2.cores
            }
        )

    def read_root(self, image=None):
        """What the root's site holds: y [8, 6144] fp32, 1 / RMS [8], x [8, 6144] (the BF16 it broadcast), F.
        16 rows: F [16, 6144]; with ``image`` (the root's arena, read_arena) also y, 1 / RMS and x of the 16 rows."""
        root = self.topo.chip(self.topo.root)
        m = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[root]).float()[0, 0]
        rows = lambda t: ihc_layout.pages_to_rows(m(t))
        stat = ihc_layout.stat_from_page(m(self.site.stat)[:, :32])
        if self.rows != L.ROWS:
            # 16 rows: F [16, 6144] from its own buffer ([16, 32] tiles in core order); y, 1 / RMS and x of rows
            # 0..7 from the first site's tensors, of rows 8..15 from the second site's ranges of the root's arena
            # (F: rows 0..7 from the first site's F tensor, rows 8..15 from the second site's range of the arena)
            lay = self.lay
            image = self.read_arena(self.topo.root) if image is None else image
            f2 = torch.cat(
                [
                    L.from_row_tiles(
                        bytes_bf16(
                            self.arena_bytes(image, (c.x, c.y), lay.s2_f, lay.s2_sizes["f"]), (-1, ROW_TILE // 2)
                        )
                    )
                    for c in self.site2.cores
                ],
                dim=1,
            )
            out = {"f": torch.cat((rows(self.f), f2), dim=0)}
            part = lambda name, bf16=False: torch.cat(
                [
                    bytes_pages(
                        self.arena_bytes(image, (c.x, c.y), getattr(lay, "s2_" + name), lay.s2_sizes[name]), bf16
                    )
                    for c in self.site2.cores
                ],
                dim=1,
            )
            both = lambda a, b: torch.cat((a, ihc_layout.pages_to_rows(b)), dim=0)
            out["y"] = both(rows(self.y), part("y"))
            out["x"] = both(rows(self.xn), part("xn", True))
            out["inv_rms"] = torch.cat((stat, ihc_layout.stat_from_page(part("stat")[:, :32])))
            return out
        return {"y": rows(self.y), "inv_rms": stat, "x": rows(self.xn), "f": rows(self.f)}

    def read_streams(self):
        root = self.topo.chip(self.topo.root)
        return ihc_layout.pages_to_streams(ttnn.to_torch(ttnn.get_device_tensors(self.streams)[root]).float()[0, 0])

    def read_p1(self, coord, image=None):
        """A chip's P1 buffers from its arena: x as it arrived [8, 6144]; the pre group's output (q_a [8, 64], pool
        [8, 32], gate [8, 512]) and lane sums [8, 8]; the query hub's x buffer (q_a whole [8, 2048]) and the lane
        landing [32 chips, 8, 8]; the query group's output [2 heads, 8, 576]; the head group's query landing on the
        merge core [4 chips, 2 heads, 8, 576]."""
        image = self.read_arena(coord) if image is None else image
        lay, n_rows = self.lay, self.rows
        rt = lay.row_tile  # (a [rows, 32] BF16 tile; its Float32 form is twice the bytes: two faces of [rows, 16])
        tiles = lambda core, off, n: L.from_row_tiles(
            bytes_bf16(self.arena_bytes(image, core, off, n * rt), (n, rt // 2))
        )
        pre_out = tiles(PRE_HUB, lay.pre_out, P.PRE_IDX)
        stat = bytes_f32(self.arena_bytes(image, PRE_HUB, lay.pre_stat, 2 * rt)).reshape(2, n_rows, 16)
        lanes = bytes_f32(self.arena_bytes(image, QUERY_HUB, lay.q_lanes, CHIPS * STAT_PAGE)).reshape(CHIPS, 4, 16, 16)
        if self.lane_fold:  # (chip c: face c % 4 of page c / 4; as [chip][its face alone])
            lanes = lanes[: CHIPS // 4].reshape(CHIPS, 1, 16, 16)
        q_out = tiles(QUERY_HUB, lay.q_out, L.HEADS_PER_CHIP * P.LAT_TILES)
        group = self.topo.chip(coord) // 4
        landing = tiles(MERGE[group], lay.m_query, 4 * L.HEADS_PER_CHIP * P.LAT_TILES)
        if self.xstream:
            # (the sentinels of the next launch are in x's place: the words they replaced are kept in the arm cell)
            cell = np.frombuffer(self.arena_bytes(image, PRE_HUB, A_PRE_XARM, 128), dtype=np.uint32)
            if int(cell[0]) == XARM_MAGIC:
                image = np.array(image, copy=True)
                core = self._core_index(PRE_HUB)
                words = image[core].view(np.uint32) if image[core].dtype != np.uint32 else image[core]
                for k in range((lay.payload - 1) // self.x_packet):
                    at = (lay.pre_x + (k + 1) * self.x_packet - 4) // 4
                    assert int(words[at]) == X_SENTINEL, (k, hex(int(words[at])))
                    words[at] = cell[2 + k]
        return {
            "x": tiles(PRE_HUB, lay.pre_x, P.PRE_HIDDEN_TILES),
            "q_a": pre_out[:, : 2 * L.TILE],
            "pool": pre_out[:, P.PRE_POOL * L.TILE : P.PRE_GATE * L.TILE],
            "gate": pre_out[:, P.PRE_GATE * L.TILE : P.PRE_IDX * L.TILE],
            "lanes": stat[0, :, 0::2],
            "q_a_all": tiles(QUERY_HUB, lay.q_x, P.Q_A_TILES),
            "lanes_all": lanes[:, 0, :n_rows, 0::2],
            "q_lat": q_out.reshape(n_rows, L.HEADS_PER_CHIP, L.LATENT).permute(1, 0, 2),
            "q_landing": landing.reshape(n_rows, 4, L.HEADS_PER_CHIP, L.LATENT).permute(1, 2, 0, 3),
            "status": {"pre": self.proj_status(image, self.pre), "query": self.proj_status(image, self.query)},
        }

    def xa_prefill(self, coord, q_a, lanes):
        """What an ABSENT chip ``coord`` would have landed in Xa, as arena updates for every chip that takes part:
        its q_a tiles [8, 64] (BF16 values) and its lane sums [8, 8] (fp32)."""
        chip = self.topo.chip(coord)
        page = torch.zeros(1 if self.lane_fold else 4, 16, 16)
        page[0, : self.rows, 0::2] = lanes.float()
        items = [
            (self.lay.q_x + 2 * chip * self.lay.row_tile, bf16_bytes(L.to_row_tiles(q_a))),
            (self.lay.q_lanes + self.lane_slot(chip), page.numpy().astype(np.float32).tobytes()),
        ]
        return {(c, QUERY_HUB): list(items) for c in self.topo.chips}

    def write_words(self, values):
        """values: {(coord, core): {word index: value}} of this piece's words; every other word becomes zero. A
        host write (bring-up: the arrivals a program that did not run would have counted)."""
        cores = self.grid[0] * self.grid[1]
        shards = []
        for chip in range(self.mesh.get_num_devices()):
            data = torch.zeros(cores, self.n_words, dtype=torch.int32)
            for (coord, core), words in values.items():
                if self.topo.chip(coord) == chip:
                    for index, value in words.items():
                        data[self._core_index(core), index] = value
            shards.append(ttnn.from_torch(data, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, self.mesh.shape), self.words)
        ttnn.synchronize_device(self.mesh)

    def p2_prefill(self, q_lat, gates):
        """What P1 leaves for P2 on every chip that takes part, as (arena updates, word values), for a P2 that runs
        alone: q_lat [64 heads, 8 users, 576] the absorbed queries of all heads (as the query units pack them:
        [8 users, 32] tiles per head) on the 8 landing cores, with the arrival counts the relays wait for; gates
        {coord: [8, 512]} the chip's gate in its pre hub's output buffer."""
        updates, words = {}, {}
        for coord in self.topo.chips:
            for g, core in enumerate(MERGE):
                raw = b"".join(bf16_bytes(L.to_row_tiles(q_lat[h])) for h in range(8 * g, 8 * g + 8))
                updates[(coord, core)] = [(self.lay.m_query, raw)]
                if not self.p2_alone and self.early_q:
                    n = self.x3_parts if self._all_routes(coord) else 1
                    words[(coord, core)] = {j: n for j in range(4) if (self.q_sources(g) >> j) & 1}
                elif not self.p2_alone:  # (p2_alone: the relays wait for no arrival count and take none)
                    words[(coord, core)] = {W_QARR: sum(1 for cc in self.topo.chips if self.topo.chip(cc) // 4 == g)}
            gate = (self.lay.pre_out + P.PRE_GATE * self.lay.row_tile, bf16_bytes(L.to_row_tiles(gates[coord])))
            updates[(coord, PRE_HUB)] = [gate]
        return updates, words

    @staticmethod
    def partial_bytes(o, m, s):
        """One partial (O [8 heads, 512], max [8], sum [8]) as it travels: [max / sum tile | 16 O tiles], 8,704 B."""
        ms = torch.zeros(L.ROWS, L.TILE)
        ms[:, 0], ms[:, 1] = m, s
        return bf16_bytes(SL.pack_tiny(ms)) + bf16_bytes(SL.pack_tiny(o))

    def p2_virtual_prefill(self, col_partials, row_partials, mask=None):
        """The landings of the virtual partners of the one chip that takes part, as (arena updates, word values):
        col_partials {mesh row: [per user (O [8, 512], max [8], sum [8])]}, row_partials {mesh column: the same}:
        what each partner would have landed for this chip's head group. 16 rows: per sub-pass with a live row
        (``mask``) the partials of its live rows, in row order, in the sub-pass's slot of the landing, and as many
        arrivals counted as there are such sub-passes."""
        (coord,) = self.topo.chips
        mask = (1 << self.rows) - 1 if mask is None else mask
        updates, words = {}, {}
        split = self.p2_second(coord)[1]
        for table, offset, word in ((col_partials, self.lay.m_col, W_COLARR), (row_partials, self.lay.m_row, W_ROWARR)):
            for index, users in table.items():
                arrivals = 0
                for p in range(self.lay.subpasses):
                    live = [u for u in range(L.ROWS * p, L.ROWS * (p + 1)) if (mask >> u) & 1]
                    if not live:
                        continue
                    if word == W_ROWARR and split:
                        # (the row payload as two ops: each half's sent rows in its half of the landing; a half
                        # without one lands a partial nobody reads: here nothing; both arrivals are counted)
                        for half in range(2):
                            rows_half = [u for u in live if u // (L.ROWS // 2) == half]
                            raw = b"".join(self.partial_bytes(*users[u]) for u in rows_half)
                            if raw:
                                at = offset + half * (GROUP_BYTES // 2)
                                updates.setdefault((coord, MERGE[index]), []).append((at, raw))
                        arrivals += 2
                        continue
                    raw = b"".join(self.partial_bytes(*users[u]) for u in live)
                    updates.setdefault((coord, MERGE[index]), []).append((offset + p * GROUP_BYTES, raw))
                    arrivals += 1
                if arrivals:
                    words.setdefault((coord, MERGE[index]), {})[word] = arrivals
        return updates, words

    def read_p2(self, coord, image=None):
        """A chip's P2 buffers from its arena: the attention cores' final partials (O [8 users, 64 heads, 512], max
        and sum [8, 64]); ctx of the chip's 2 heads in the post hub's x buffer [2, 8 users, 512] and the gate behind
        it [8, 512]; the chip's partial of the sublayer output [8, 6144]; the post group's status words."""
        image = self.read_arena(coord) if image is None else image
        tiles = lambda core, off, n: L.from_row_tiles(
            bytes_bf16(self.arena_bytes(image, core, off, n * ROW_TILE), (n, ROW_TILE // 2))
        )
        users, groups, lay = self.rows, 8, self.lay
        # (the hubs' buffers hold [rows, 32] tiles; a partial is [8 heads, 32] tiles whatever the rows, and the one of
        # user u is on S-block u % 8, the second of a core's two behind the first)
        hub = lambda off, n: L.from_row_tiles(
            bytes_bf16(self.arena_bytes(image, POST_HUB, off, n * lay.row_tile), (n, lay.row_tile // 2))
        )
        o = torch.zeros(users, 64, L.KV_LORA)
        m, sm_ = torch.zeros(users, 64), torch.zeros(users, 64)
        for u in range(users):
            for g in range(groups):
                core = self.sm.blocks[u % groups].attention[g]
                part = tiles(core, lay.att_final + (u // groups) * PART, PART // ROW_TILE)  # [8 heads, 17 * 32]
                m[u, 8 * g : 8 * g + 8], sm_[u, 8 * g : 8 * g + 8] = part[:, 0], part[:, 1]
                o[u, 8 * g : 8 * g + 8] = part[:, L.TILE :]
        x = hub(lay.post_x, P.POST_X_TILES)
        if users == L.ROWS:
            out = hub(lay.post_out, HIDDEN // L.TILE)
        else:  # 16 rows: two 8-row payloads, rows 0..7 then rows 8..15, each as [8, 32] row tiles
            raw = self.arena_bytes(image, POST_HUB, lay.post_out, lay.payload)
            half = lambda k: L.from_row_tiles(
                bytes_bf16(raw[k * lay.payload // 2 : (k + 1) * lay.payload // 2], (HIDDEN // L.TILE, ROW_TILE // 2))
            )
            out = torch.cat((half(0), half(1)), dim=0)
        n_ctx = L.HEADS_PER_CHIP * L.KV_LORA
        return {
            "o": o,
            "max": m,
            "sum": sm_,
            "ctx": x[:, :n_ctx].reshape(users, L.HEADS_PER_CHIP, L.KV_LORA).permute(1, 0, 2),
            "gate": x[:, n_ctx:],
            "out": out,
            "status": self.proj_status(image, self.post),
        }

    def release(self):
        """Free this layer's L1 and weight tensors (a second layer in the same process does not fit beside them)."""
        ttnn.synchronize_device(self.mesh)
        tensors = [self.sink, self.parse, self.t.words, self.gamma, self.q, self.out, self.mask, self.rope]
        tensors += [self.kv_norm, self.cs, self.positions, self.frames.tensor if self.frames is not None else None]
        tensors += [self.key_wb, self.key_h, self.key_frames.tensor if self.key_frames is not None else None]
        tensors += [self.f] if self.f is not self.site_f else []
        if self.host is None:  # (a second program set leaves its host's tensors and the streams it reads alone)
            tensors += [self.arena, self.words, self.xn, self.y, self.site_f, self.streams, self.live_mask]
            tensors += [self.site.coef, self.site.stat]
        for prog in (self.pre, self.query, self.post):
            if prog is not None:
                tensors += [prog.go] + ([] if getattr(self, "shared_streams", False) else [prog.weights])
        tensors += [self.pre_row.weights] if self.pre_row is not None else []
        for tensor in tensors:
            if tensor is not None:
                ttnn.deallocate(tensor)
        self._programs = {}
        if self.sm is not None:
            # sparse_mla's 6 global semaphores are L1 buffers (384 B) that live as long as their objects: left
            # behind they pin the address space and a larger layer built afterwards does not fit
            import gc

            self.sm.semaphores = None
            self.sm = None
            gc.collect()

    def feed_audit(self, program, coord):
        """Per compute kernel of this piece on the chip: the tiles its unpack side waits for on a buffer and the
        tiles its data-movement kernel pushes there in every outcome, a bounded wait running out included. They
        must be equal: a compute kernel left waiting is not recovered by the operation timeout. (The pieces' own
        compute kernels are fed by their own data-movement kernels, which push after their bounded waits whatever
        these gave: sm_krecv.cpp, sm_attn_io.cpp's receive slots and query pages, proj_writer.cpp, reduce_dm.cpp.)"""
        rows = self.feeds[(program, tuple(coord))]
        bad = [row for row in rows if row[2] != row[3]]
        assert not bad, f"a compute kernel waits for tiles nobody is certain to push: {bad}"
        return rows

    def l1_bytes(self) -> int:
        return ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank
