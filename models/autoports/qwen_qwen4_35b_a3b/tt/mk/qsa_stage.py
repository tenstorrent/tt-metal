# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA (Qwen sparse attention) decode stage of the fused decode layer, per chip (TP=4: chip c owns q-heads 4c..4c+3
and their gates; KV head c // 2; the indexer is replicated so every chip selects the same tokens).

Math: tt/mk/qsa_ref.py (fp32 oracle, validated against HF). Device code: kernels/stages/qsa_{common,cbs,dm,compute}.hpp
(+ qsa_main_*.cpp for the standalone program).

API
  st = QsaStage(mesh, num_blocks=..., max_blocks=..., max_pos=..., grid=(8, 8))
  t  = st.alloc(weights)          # device tensors (DRAM): caches, page table, positions, rope table, constants, I/O
  st.run(t, loops=1)              # one decode step of every active user (pos[u] >= 0), in place on the caches
Inputs per step: t["x"] [32, 3200] fp32 TILE (row u = user u: q_proj slice 4 x (q 256 | gate 256), k 256, v 256,
indexer 4 x 128 q | 128 k; the matvec stage's output), t["pos"] [1, 32] int32 (current position, -1 = inactive),
t["bt"] [32, max_blocks] int32 (vLLM block table). Output: t["out"] [32, 1024] bf16 ROW_MAJOR (row u = 4 heads x 256,
already * sigmoid(gate): the o_proj input).

CACHE LAYOUTS (per chip, per QSA layer; vLLM block_size = 128 tokens; block id b from the user's block table)
  kv   [num_blocks * 32, 2048] bf16 ROW_MAJOR, one DRAM page (4 KiB) per group of 4 tokens: token t of a user lives in
       page bt[u][t // 128] * 32 + (t % 128) // 4 at byte (t % 4) * 1024: k (256, RMSNorm(1 + k_norm) + RoPE_t) | v (256).
       A selected group is ONE 4-KiB read; a dense 32-token chunk is 8 consecutive pages (8 banks).
  kc   [num_blocks * 32, 128] bf16 TILE: block b's 32 groups are tile row b (4 tiles): group g of a user = row g % 32
       of tile row bt[u][g // 32] (4 g // 128 = g // 32): RoPE_{4g}(RMSNorm(1 + k_layernorm)(mean of the 4 raw indexer
       keys)). Written when the group completes.
  tail [32, 4 x 128] fp32 ROW_MAJOR (per batch slot): slot s = raw indexer key of position 4 (n // 4) + s of the
       incomplete group (n = tokens in the cache); slots >= n % 4 are don't-care.
PREFILL WRITER CONTRACT (what a prefill of tokens 0..L-1 of user u must leave; qsa_ref.prefill_user is the reference):
  kv rows of every token t < L; kc rows of every complete group g < L // 4; tail slots 0 .. L % 4 - 1 of the user's
  batch slot (the decode step at position L then reads slots 0..2 when L % 4 == 3, and writes slot L % 4).

STEP (one program, NC cores; core u < B is the OWNER of user u):
  prologue (owner): input rows -> per-head RMSNorm, RoPE, sigmoid(gate) (fp32 SFPU); k|v row -> kv cache; raw indexer
    key -> tail slot; on a group completion (pos % 4 == 3) the compressed key -> kc. Q (/16 folded into the weights),
    q_idx, gates stay in the owner's L1.   [barrier 1]
  score (sparse users, cg = (pos + 1) // 4 > 512): all compressed-key tile rows of all sparse users, split evenly over
    the cores: S = q_idx . Kc^T (HiFi4, fp32), relu, head sum / sqrt(128) -> keys (fp32 bits) in L1 + histogram.
  top-512 (exact, on device): distributed radix select, 3 digit rounds (10 + 10 + 11 bits) + a tie round; per round the
    contributors send their nonzero histogram bins to the owner with NoC atomic increments; the owner broadcasts the
    digit; ties at the threshold are taken in core order = LOWER GROUP INDEX FIRST (= HF select_topk_indices
    deterministic=True; HF's default torch.topk breaks ties arbitrarily). The contributors write their selected KV
    page ids into the owner's selection list.   [barrier 2; skipped when no user is sparse]
  attention: all users' 32-token chunks (dense: tokens 0..pos; sparse: 64 chunks of 8 selected groups + the tail
    chunk 4 cg .. pos) split evenly over the cores (>= 3 per core); per partial (<= 4 chunks of one user): gather rows
    (4 KiB group reads), tilize, S = Q K^T, mask, m, P = exp(S - m), l, O = P V -> the owner's stacked buffers;
  combine (owner): per-head max over partials, O = sum_p exp(m_p - M) O_p / sum_p exp(m_p - M) l_p, * sigmoid(gate)
    -> bf16 output row.
"""

from __future__ import annotations

import math
import os
import struct

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import kvfmt
from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import KV_BFP8, KV_PAGE, TAIL_SLOTS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR, inline_source

KDIR = os.path.join("models", "autoports", "qwen_qwen4_35b_a3b", "kernels", "stages")
BLOCK_TOK = 128
PAGES_PER_BLOCK = 32  # groups (4 tokens) per block: kc rows per block, selection ids block * 32 + group % 32
# K1 QWEN4_KV_FMT=bfp8 (gen_core.KV_BFP8): kv [num_blocks * 16, 4608] uint8, 2 bfp8_b group pages (tt/kvfmt.py) per page
KV_PAGES_PER_BLOCK = PAGES_PER_BLOCK // (2 if KV_BFP8 else 1)
# QSA_DIET2 (default 2: validated 56b80dadef3 standalone / builder 23 / layer-cfg / timing; 0 = the 712 KB layout):
# 1: -96 KB static CBs per QSA core: CHMAX 3 (CB_KV 96 KB; the plan's cp was 3 at B=1 / 32 anyway) and the PREST v /
# gate inputs read into the q / k input regions once the TRISC has consumed those (qsa_dm.hpp in2_vg); 2: also XQK /
# XV / ROPE at offsets inside CB_KVRM's region and S / E next to TMP2 / M4: 580 KB (-132 KB)
DIET2 = int(os.environ.get("QSA_DIET2", "2"))
# K1-0 (tbperf): QWEN4_KV_FQ = 0 off | 1 bfp8_b | 2 int8 per-row scale | 3 e4m3: the owner's new k / v row is rounded to
# that format's value grid and stored as bf16 (qsa_common.hpp fq_row); qsa_prefill.py rounds its cache rows the same way
KV_FQ = int(os.environ.get("QWEN4_KV_FQ", "0"))
CHMAX = 3 if DIET2 else 4
MINCH = 3
MAXSTACK = 3  # partial stacks per user (qsa_common.hpp MAXPART = 8 MAXSTACK)
MAXTR = 256
N_CONST = 19 + 32
C_WQK, C_WIX, C_WKC, C_MASK4, C_W01, C_ZERO, C_MASKV = 0, 8, 12, 16, 17, 18, 19
FP32, BF16, U32, BFP8 = ttnn.float32, ttnn.bfloat16, ttnn.uint32, ttnn.bfloat8_b
KC_PAGES = int(os.environ.get("QSA_KC_PAGES", "32"))  # CB_KC request (tiles); it aliases OST (96 KB): <= 48 free
SCR_BYTES = 32768
N_SEM = 8  # (id 7: SEM_CH, chain mode only)
# top-k round-1 histogram reducers (qsa_common.hpp QSA_RED_MODE): 0 off, 1 two dependent pulls, 2 one pull per reducer,
# 3 reducers push to the owner
RED_MODE = int(os.environ.get("QSA_RED", "0"))
# kernel text: the stage's code at -Os (qsa_compute.hpp / qsa_dm.hpp QSA_OS; bit 1 TRISC, bit 2 BRISC / NCRISC)
OS_MASK = int(os.environ.get("QSA_OS", "0"))
KV_PAGES = 16 * CHMAX + (16 if RED_MODE else 0)  # CB_KV (qsa_dm.hpp QSA_KV_PAGES: its scratch layout must fit)
# W4: selection straight to the attention cores + Q read before barrier 2 (qsa_common.hpp QSA_W4)
W4 = int(os.environ.get("QSA_W4", "1"))
# CB_KVRM ring in chunks (qsa_common.hpp QSA_KVR): gathers double-buffered against the TRISC tilize
KVR = int(os.environ.get("QSA_KVR", "2"))
# dual-NoC reads (qsa_common.hpp QSA_DUAL): gather pages j < DUAL of 8, score tiles d < DUAL / 2 of 4 on the NCRISC's NoC
DUAL = int(os.environ.get("QSA_DUAL", "0"))
assert 0 <= DUAL <= 8 and DUAL % 2 == 0, DUAL
# top-k histogram lists (qsa_common.hpp QSA_HLIST): a contributor's round with >= HLIST touched bins goes to the owner
# as one bulk list write instead of per-bin NoC atomics (0: off)
HLIST = int(os.environ.get("QSA_HLIST", "0"))
# prologue part 2's v / gate inputs read while the owner waits on the top-k rounds (qsa_dm.hpp QSA_VGEARLY; DIET2
# without helpers: else after the top-k)
VGEARLY = int(os.environ.get("QSA_VGEARLY", "0"))
# round 1 over the threshold digit's bucket only (qsa_dm.hpp QSA_BUCKET: the contributors counting-sort their keys by
# round-1 digit while the owner gathers the round-1 histograms)
BUCKET = int(os.environ.get("QSA_BUCKET", "0"))
POISON = int(os.environ.get("QSA_POISON", "0"))  # test only: qsa_dm.hpp poison_step every step
assert not (BUCKET and HLIST), "QSA_BUCKET with QSA_HLIST"
SELORD = int(os.environ.get("QSA_SELORD", "1"))
# indexer split by sequence over the 4 chips (QsaMk only; qsa_common.hpp Plan::split, qsa_dm.hpp br_coordinate): each
# chip scores a contiguous quarter of every sparse user's compressed keys; the owners merge the top-512 exactly over 5
# integer exchanges on the fabric all-reduce lanes (tt/mk/qxg.py). B = 1 only for now. QMK_QSA_SPLIT=1
SPLIT = os.environ.get("QMK_QSA_SPLIT", "0") == "1"
SPLIT_NT = int(
    os.environ.get("QMK_QSA_SPLIT_NT", 66)
)  # exchange row: 2112 words (round-3 fine 2048 + coarse 64); <66: debug only
assert 1 <= KVR <= CHMAX, KVR
W2 = int(os.environ.get("QSA_W2", "0"))
KEEPQ = int(
    os.environ.get("QSA_KEEPQ", "0")
)  # consecutive partials of one user on a core share one Q read  # attention exp of <= 3 chunks in one DST acquire (qsa_compute.hpp)
SEM_NAMES = ("BAR", "REL", "NC", "BR", "OWN", "PART", "X")

# CB groups: the members of one group share an L1 region (lifetimes: prologue | score | attention / combine)
# (name, dtype, page bytes, pages)
CB_GROUPS = [
    # prologue part 2 inputs live until after the score (part 2 overlaps the score / top-k): no alias with the score
    *(
        [[("WQK", FP32, 4096, 8), ("XG", FP32, 4096, 8), ("O", FP32, 4096, 8)]]  # XQK / XV: in KVRM's region
        if DIET2 >= 2
        else (
            [  # DIET2: XV / XG reuse the XQK / WQK regions (read after the TRISC popped those)
                [("XQK", FP32, 4096, 8), ("XV", FP32, 4096, 8), ("S", FP32, 4096, CHMAX)],
                [("WQK", FP32, 4096, 8), ("XG", FP32, 4096, 8), ("O", FP32, 4096, 8)],
            ]
            if DIET2
            else [
                [("XQK", FP32, 4096, 8), ("S", FP32, 4096, CHMAX)],
                [("XG", FP32, 4096, 8), ("P", FP32, 4096, CHMAX)],
                [("XV", FP32, 4096, 8), ("E", FP32, 4096, CHMAX)],
                [("WQK", FP32, 4096, 8), ("O", FP32, 4096, 8)],
            ]
        )
    ),
    [("QIS", FP32, 4096, 4), ("LST", FP32, 4096, MAXSTACK)],
    # score-phase CBs share regions with the owner's combine stacks (init_stacks after the score at sparse steps)
    [("SR", FP32, 4096, 4), ("MST", FP32, 4096, MAXSTACK)],
    # PIX-only inputs (WIX, XIX, XCM, WKC: the owner, before barrier 1; the PREST inputs load alongside, the KC
    # prefetch too) share regions with CBs first used after the PIX on that core
    [("SC", FP32, 4096, 8), ("WS", FP32, 4096, 2 * MAXSTACK), ("WIX", FP32, 4096, 4)],  # WS: W_s, then W_s / l
    [("KC", BF16, 2048, KC_PAGES), ("OST", FP32, 4096, 8 * MAXSTACK)],
    [("TMP", FP32, 4096, 8), ("QA", FP32, 4096, 8)],
    *([] if DIET2 >= 2 else [[("ROPE", FP32, 4096, 4)] + ([("E", FP32, 4096, CHMAX)] if DIET2 else [])]),
    [("MX", FP32, 4096, 1)],  # read by the TRISC (no pop) and the NCRISC (pop): one page, so both stay at the base
    [("WKC", FP32, 4096, 4), ("MASK", FP32, 4096, 2), ("EW", FP32, 4096, 3)],  # EW: combine, 3 stacks per acquire
    # K1 bfp8 KV: KVRM holds 16 KVR bfp8_b tiles (1088 B; the kernels set that page, the descriptor's 64-B page is
    # a placeholder: 1088 does not divide the region) + 9 raw group pages of staging past them
    [
        ("QK16", BF16, 2048, 8),
        ("KVRM", BFP8, 64, 1024) if KV_BFP8 else ("KVRM", BF16, 2048, 16 * KVR),
        ("XIX", FP32, 4096, 4),
    ]
    # DIET2 >= 2: prologue CBs at offsets inside KVRM's region (attention only; CB_OFF, rebased in-kernel: qsa_cb_shift)
    + ([("XQK", FP32, 4096, 8), ("XV", FP32, 4096, 8), ("ROPE", FP32, 4096, 4)] if DIET2 >= 2 else []),
    [("V16", BF16, 2048, 8), ("OUT", BF16, 2048, 8), ("XCM", FP32, 4096, 4)],
    [("KC16", BF16, 2048, 4), ("L", FP32, 4096, 1)],
    [("CMD", U32, 16, 8)],
    [("M4", FP32, 4096, 1)] + ([("E", FP32, 4096, CHMAX)] if DIET2 >= 2 else []),
    [("TMP2", FP32, 4096, 2)] + ([("S", FP32, 4096, CHMAX)] if DIET2 >= 2 else []),
    [("Q32", FP32, 4096, 8)],
    [("QI", FP32, 4096, 4)] + ([("P", FP32, 4096, CHMAX)] if DIET2 else []),
    [("G", FP32, 4096, 8)],
    # (+ 16 pages with the histogram reducers: the owner's KV_RED, 8 x 4.2 KB, past the 96 KB of DIET2's CHMAX 3)
    [("KV", BF16, 2048, KV_PAGES)],
    [("MB", FP32, 4096, 1)],
    [("W01", FP32, 4096, 1)],
    [("LINV", FP32, 4096, 1)],
    [("ZERO", U32, 4096, 1)],
    [("SCR", U32, SCR_BYTES, 1)],
]
# byte offsets of CBs inside their group's region (the group's largest member at 0 must cover them)
CB_OFF = {"XQK": 16384, "XV": 16384, "ROPE": 49152} if DIET2 >= 2 else {}
if DIET2 >= 2:
    assert KVR == 2, "DIET2 >= 2 packs XQK / XV / ROPE into the 64 KB CB_KVRM region"
for _g in CB_GROUPS:
    _big = max(page * pages for _, _, page, pages in _g)
    for _n, _, _page, _pages in _g:
        assert CB_OFF.get(_n, 0) + _page * _pages <= _big, (_n, _g)
# a group member's fifo is the whole region from its base (ttnn: every index of a CB descriptor gets total_size), so
# its ring wraps at region / page, not at its request: the kernel's KC ring arithmetic (kc_wr / kc_rd, never
# straddling the end) must use that capacity (KC_PAGES 32 in a 96 KB region wraps at 48: straddling batches wrote
# past the region and scored garbage keys, B >= 16 at 32K)
CB_SZ = {_n: _page * _pages for _g in CB_GROUPS for _n, _, _page, _pages in _g if _n in CB_OFF}


def kc_ring_pages(kc_pages):
    """CB_KC's ring capacity (tiles) when its request is kc_pages: its group's region / 2048 (builder.py
    _alias_size: the largest member, rounded to a multiple of every member's page)"""
    g = next(_g for _g in CB_GROUPS if any(_m[0] == "KC" for _m in _g))
    sz = [(page, kc_pages if n == "KC" else pages) for n, _, page, pages in g]
    step = math.lcm(*[page for page, _ in sz])
    region = -(-max(page * n for page, n in sz) // step) * step
    cap = region // 2048
    assert cap % 4 == 0 and cap >= kc_pages, (cap, kc_pages)
    return cap


# CB ring guard (check_rings, run wherever the CBs are created). A member's capacity is its region / page (or its own
# bytes / page when shifted, CB_OFF); a CB the kernels push without rewinding must take pushes that sum to the
# capacity over one cycle: a constant push must divide it, and a kernel ring with its own wrap arithmetic must assume
# the real capacity. PUSH: the kernels' push sizes (pages); REWOUND: CBs rewound to their base before each use cycle
# (cb_rewind / tc_rewind), any push size. KC (4-page multiples, never straddling KC_PAGES) and KVRM (16-page chunks,
# a ring of 16 KVR pages) are checked against their kernel ring sizes.
PUSH = {"CMD": 1, "G": 8, "KC16": 4, "L": 1, "LINV": 1, "M4": 1, "MASK": 1, "MB": 1, "MX": 1, "O": 8, "OUT": 8,
        "Q32": 8, "QA": 8, "QI": 4, "QIS": 4, "QK16": 8, "ROPE": 4, "SC": 1, "TMP2": 1, "V16": 8, "W01": 1, "WIX": 4,
        "WKC": 4, "WQK": 8, "XCM": 4, "XG": 8, "XIX": 4, "XQK": 8, "XV": 8, "KC": 4, "KVRM": 16}  # fmt: skip
REWOUND = {"E", "EW", "KV", "P", "S", "SR", "TMP", "WS", "MST", "LST", "OST"}
NOT_A_RING = {"SCR", "ZERO"}  # addressed directly, never pushed


def check_rings(region_of, kc_pages):
    """region_of(group index) -> the region bytes the CB descriptor really gets; raises if a ring's capacity does not
    match the kernels' pushes (the class of the KC_PAGES 32-in-48 overflow)"""
    for gi, g in enumerate(CB_GROUPS):
        region = region_of(gi)
        for n, _, page, pages in g:
            if n in NOT_A_RING or n in REWOUND:
                continue
            assert n in PUSH, f"CB {n}: no push size in qsa_stage.PUSH (add it, or REWOUND)"
            if n in CB_OFF:
                assert CB_OFF[n] + CB_SZ[n] <= region, (n, CB_OFF[n], CB_SZ[n], region)
                cap = CB_SZ[n] // page
            else:
                cap = region // page
            assert cap % PUSH[n] == 0, f"CB {n}: capacity {cap} pages (region {region} B), push {PUSH[n]}"
            if n == "KC":
                assert cap == kc_ring_pages(kc_pages), f"CB KC: capacity {cap} vs kernel KC_PAGES"
            if n == "KVRM" and KV_BFP8:
                assert region >= 16 * KVR * 1088 + 9 * 2304, region  # tile ring + raw staging (qsa_dm.hpp)
                continue
            if n == "KVRM":
                assert cap == 16 * KVR, f"CB KVRM: capacity {cap} vs the kernel ring 16 KVR = {16 * KVR}"


UNPACK_TO_DEST = {"XQK", "XG", "XV", "XIX", "XCM", "ROPE", "WQK", "WIX", "WKC", "M4", "TMP", "TMP2", "SR", "MASK", "S",
                  "MX", "E", "MST", "MB", "LINV", "G"}  # fmt: skip
CB = {}
for _g in CB_GROUPS:
    for _m in _g:
        CB[_m[0]] = len(CB)
assert len(CB) <= 64


def pack_xy(xys):
    """NoC (x, y) of the stage's cores -> runtime-arg words, three cores per word (10 bits each: x << 5 | y)"""
    out = [0] * ((len(xys) + 2) // 3)
    for i, (x, y) in enumerate(xys):
        assert 0 <= x < 32 and 0 <= y < 32, (x, y)
        out[i // 3] |= (x << 5 | y) << (10 * (i % 3))
    return out


def mc_rects(xys):
    """the multicast rectangle words of the stage's cores (qsa_dm.hpp DmArgs::mc, x0 | y0 << 8 | x1 << 16 | y1 << 24)
    if they are exactly 1 or 2 NoC rectangles (column runs over the same rows; e.g. an 8 x 8 grid around Blackhole's
    non-Tensix columns), else [0, 0] (unicast)"""
    pts = set(xys)
    if len(pts) != len(xys) or len(xys) < 2:
        return [0, 0]
    xs = sorted({x for x, _ in xys})
    ys = sorted({y for _, y in xys})
    runs = [[xs[0]]]
    for x in xs[1:]:
        if x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    if len(runs) > 2 or ys != list(range(ys[0], ys[-1] + 1)) or len(pts) != len(xs) * len(ys):
        return [0, 0]
    out = [r[0] | ys[0] << 8 | r[-1] << 16 | ys[-1] << 24 for r in runs]
    return out + [0] * (2 - len(out))


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def const_tiles(w: R.Weights) -> torch.Tensor:
    """[N_CONST * 32, 32] fp32: the stage's constant tiles (qsa_common.hpp C_*)."""
    t = torch.zeros(N_CONST, 32, 32)
    for d in range(8):
        t[C_WQK + d, 0:4] = (1.0 + w.q_norm[32 * d : 32 * d + 32]) / 16.0
        t[C_WQK + d, 4] = 1.0 + w.k_norm[32 * d : 32 * d + 32]
    for d in range(4):
        t[C_WIX + d, 0:4] = 1.0 + w.iq_norm[32 * d : 32 * d + 32]
        t[C_WKC + d, :] = 1.0 + w.ik_norm[32 * d : 32 * d + 32]
    t[C_MASK4, 0:4] = 1.0
    for h in range(4):
        t[C_W01, h, h::4] = 1.0
    for v in range(32):
        t[C_MASKV + v, :, v:] = -1.0e30
    return t.reshape(N_CONST * 32, 32)


class QsaStage:
    def __init__(self, mesh, *, num_blocks: int, max_blocks: int, max_pos: int, grid=(8, 8), B: int = 32,chain: int = 1):  # fmt: skip
        """chain > 1: speculative verify rows in chains of `chain` (qsa_common.hpp QSA_CHAIN)"""
        assert max_blocks % 16 == 0
        assert 1 <= chain <= 4, chain  # (rows past the last whole chain must be inactive)
        self.chain = chain
        self.mesh = mesh
        self.num_blocks, self.max_blocks, self.max_pos = num_blocks, max_blocks, max_pos
        self.gx, self.gy = grid
        self.NC = self.gx * self.gy
        assert self.NC >= B and self.NC <= 64
        self.B = B
        self.cores = [ttnn.CoreCoord(i % self.gx, i // self.gx) for i in range(self.NC)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        self.ndev = mesh.get_num_devices() if hasattr(mesh, "get_num_devices") else 1
        self.mcast = os.environ.get("QSA_NO_MCAST", "0") != "1"  # A/B switch: unicast messages and barrier release

    # ------------------------------------------------------------------------------------------------ tensors
    def _put(self, per_chip, dtype, layout):
        """per_chip: list (one per device) of torch tensors of the same shape -> a mesh tensor sharded on dim 0."""
        full = torch.cat([p for p in per_chip], 0)
        t = ttnn.from_torch(full, dtype=dtype, layout=layout,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))  # fmt: skip
        return ttnn.to_device(t, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _zeros(self, shape, dtype, layout):
        """a per-chip zero tensor of shape (allocated on device: no host upload)"""
        return ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=self.mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

    def alloc(
        self,
        w: R.Weights,
        kv=None,
        kc=None,
        tail=None,
        bt=None,
        pos=None,
        x=None,
        debug_sel=True,
        debug_ts=False,
        rope_t=None,
        roff=False,
    ):
        """Device tensors; each argument is a list of per-chip torch tensors (or None: zeros on device). rope_t: an
        existing rope table device tensor to share (the table is the same for every layer: [max_pos, 64] fp32, 268 MB
        per chip at 1M context)"""
        n = self.ndev
        t = {}
        put = lambda v, shape, dt, lay: (self._put(v, dt, lay) if v is not None else self._zeros(shape, dt, lay))
        t["kv"] = (put(kv, (self.num_blocks * KV_PAGES_PER_BLOCK, KV_PAGE), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT) if KV_BFP8
                   else put(kv, (self.num_blocks * PAGES_PER_BLOCK, 2048), BF16, ttnn.ROW_MAJOR_LAYOUT))  # fmt: skip
        t["kc"] = put(kc, (self.num_blocks * PAGES_PER_BLOCK, 128), BF16, ttnn.TILE_LAYOUT)
        t["tail"] = put(tail, (32, 128 * TAIL_SLOTS), FP32, ttnn.ROW_MAJOR_LAYOUT)
        t["bt"] = self._put(bt or [torch.zeros(32, self.max_blocks, dtype=torch.int32)] * n, ttnn.int32,
                            ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
        t["pos"] = self._put(pos or [torch.full((1, 32), -1, dtype=torch.int32)] * n, ttnn.int32,
                             ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
        t["rope"] = rope_t if rope_t is not None else self._put([R.rope_table(self.max_pos)] * n, FP32,
                                                                ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
        if roff:  # image input (QWEN4_VISION): per-user RoPE offset (M-RoPE decode delta), int32 [1, 32], 0 = text
            t["roff"] = self._put([torch.zeros((1, 32), dtype=torch.int32)] * n, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        t["cst"] = self._put([const_tiles(w)] * n, FP32, ttnn.TILE_LAYOUT)
        t["x"] = put(x, (32, R.XW), FP32, ttnn.TILE_LAYOUT)
        t["out"] = self._zeros((32, 1024), BF16, ttnn.ROW_MAJOR_LAYOUT)
        if debug_ts:
            t["ts"] = self._put([torch.zeros(64, 64, dtype=torch.int32)] * n, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        if debug_sel:
            t["sel"] = self._put([torch.zeros(32, 512, dtype=torch.int32)] * n, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        return t

    def write(self, t: dict, key: str, per_chip: list):
        """overwrite device tensor t[key] in place (same shape / dtype / layout) from per-chip torch tensors"""
        d = t[key]
        h = ttnn.from_torch(torch.cat(per_chip, 0), dtype=d.dtype, layout=d.layout,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, d)

    def read(self, t: dict, key: str) -> list:
        """per-chip torch copies of t[key]"""
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t[key])]

    # ------------------------------------------------------------------------------------------------ program
    def program(self, t: dict, loops: int = 1):
        cbs = []
        sizes = [max(page * pages for _, _, page, pages in g) for g in CB_GROUPS]
        check_rings(lambda gi: sizes[gi], KC_PAGES)
        for g, size in zip(CB_GROUPS, sizes):
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB[name], data_format=dt, page_size=page)
                for name, dt, page, _ in g]))  # fmt: skip
        defines = [(f"QSA_CB_{k}", str(v)) for k, v in CB.items()] + [("QSA_KC_PAGES", str(kc_ring_pages(KC_PAGES)))]
        defines += (
            [
                ("QSA_RED_MODE", str(RED_MODE)),
                ("QSA_OS", str(OS_MASK)),
                ("QSA_KV_PAGES", str(KV_PAGES)),
                ("QSA_W4", str(W4)),
                ("QSA_KVR", str(KVR)),
                ("QSA_DUAL", str(DUAL)),
                ("QSA_HLIST", str(HLIST)),
                ("QSA_VGEARLY", str(VGEARLY)),
                ("QSA_BUCKET", str(BUCKET)),
                ("QSA_POISON", str(POISON)),
                ("QSA_SELORD", str(SELORD)),
                ("QSA_DIET2", str(DIET2)),
                ("QSA_KV_FQ", str(KV_FQ)),
                ("QSA_KV_BFP8", str(int(KV_BFP8))),
                ("QSA_K1DBG", os.environ.get("QSA_K1DBG", "0")),
                ("QSA_CHAIN", str(self.chain)),
                ("QSA_TAIL_SLOTS", str(TAIL_SLOTS)),
            ]
            + [(f"QSA_CBOFF_{k}", str(v)) for k, v in CB_OFF.items()]
            + [(f"QSA_CBSZ_{k}", str(v)) for k, v in CB_SZ.items()]
            + [
                ("QSA_W2", str(W2)),
                ("QSA_KEEPQ", str(KEEPQ)),
            ]
        )
        defines += [(d, "1") for d in qsa_ablations()]
        if "ts" in t:
            defines.append(("QSA_DEBUG_TS", "1"))
            if os.environ.get("QSA_TRISC_TS") == "1":
                defines.append(("QSA_DEBUG_TS_TRISC", "1"))
        if "sel" in t:
            defines.append(("QSA_DEBUG_SEL", "1"))
        if "roff" in t:
            defines.append(("QSA_ROFF", "1"))
        xys = [(lambda v: (int(v.x), int(v.y)))(self.mesh.worker_core_from_logical_core(c)) for c in self.cores]
        xy = pack_xy(xys)
        addr = lambda k: int(t[k].buffer_address())
        base = [self.NC, self.B, addr("x"), addr("kv"), addr("kc"), addr("tail"), addr("bt"), addr("pos"),
                addr("rope"), addr("cst"), addr("out"), self.max_blocks * 4, loops,
                addr("sel") if "sel" in t else 0, 0, 32, 0, 0, 0, 32, 0,
                addr("ts") if "ts" in t else 0] + (mc_rects(xys) if self.mcast else [0, 0])  # fmt: skip
        if "roff" in t:
            base.append(addr("roff"))
        self.last_mc = mc_rects(xys) if self.mcast else [0, 0]
        rows = {(c.x, c.y): [i] + base + xy for i, c in enumerate(self.cores)}
        rt = ttnn.RuntimeArgs()
        for c in self.cores:
            rt[c.x][c.y] = rows[(c.x, c.y)]
        rt_c = ttnn.RuntimeArgs()
        for c in self.cores:
            rt_c[c.x][c.y] = []
        kd = lambda src, rta, cfg, crs=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=inline_source(os.path.join(MODEL_DIR, "kernels", "stages", src)),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=crs or self.crs, compile_time_args=[], runtime_args=rta, defines=defines, config=cfg)  # fmt: skip
        dm = lambda proc, noc: ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)  # noqa: E731
        fid = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3}
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid.get(os.environ.get("QSA_FID", ""), ttnn.MathFidelity.HiFi4),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )  # fmt: skip (QSA_FID: experiment)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for k in UNPACK_TO_DEST:
            modes[CB[k]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kernels = [kd("qsa_main_trisc.cpp", rt_c, cc)]
        # experiment QSA_NOC_ALT=1: the cores of odd rows run their BRISC on NOC 1 and NCRISC on NOC 0 (both NoCs carry
        # the score / gather reads); default: BRISC NOC 0, NCRISC NOC 1 everywhere
        alt = os.environ.get("QSA_NOC_ALT") == "1"
        for flip in (False, True) if alt else (False,):
            cs = [c for c in self.cores if (c.y % 2 == 1) == flip] if alt else self.cores
            if not cs:
                continue
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs]) if alt else self.crs
            rtg = ttnn.RuntimeArgs()
            for c in cs:
                rtg[c.x][c.y] = rows[(c.x, c.y)]
            n0, n1 = (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0) if flip else (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
            for src, proc, noc in (("qsa_main_brisc.cpp", ttnn.DataMovementProcessor.RISCV_0, n0),
                                   ("qsa_main_ncrisc.cpp", ttnn.DataMovementProcessor.RISCV_1, n1)):  # fmt: skip
                kernels.append(kd(src, rtg if alt else rt, dm(proc, noc), crs))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(N_SEM)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def run(self, t: dict, loops: int = 1):
        io = [t[k] for k in ("x", "kv", "kc", "tail", "bt", "pos", "rope", "cst", "out", "sel", "ts", "roff") if k in t]
        ttnn.generic_op(io, self.program(t, loops))
        return t["out"]


# ---------------------------------------------------------------------------------------------------- host helpers
def paged_caches(users: list, bt: torch.Tensor, num_blocks: int, stale: float = 0.0, seed: int = 0):
    """Oracle UserCaches (qsa_ref.UserCache, one per batch slot; None = empty) + block table [32, max_blocks] ->
    the device layouts (kv [num_blocks*32, 2048], kc [num_blocks*32, 128], tail [32, 512]) as torch tensors.
    stale > 0: every entry no user wrote (kv rows >= n, kc groups >= cg, tail rows >= n % 4, free blocks) holds
    finite random values of scale `stale` instead of zeros (a slot reused after another request)."""
    if stale:
        g = torch.Generator().manual_seed(seed)
        kv = (torch.randn(num_blocks * PAGES_PER_BLOCK, 4, 512, generator=g) * stale).bfloat16().float()
        kc = (torch.randn(num_blocks * PAGES_PER_BLOCK, 128, generator=g) * stale).bfloat16().float()
        tail = torch.randn(32, TAIL_SLOTS, 128, generator=g) * stale
    else:
        kv = torch.zeros(num_blocks * PAGES_PER_BLOCK, 4, 512)
        kc = torch.zeros(num_blocks * PAGES_PER_BLOCK, 128)
        tail = torch.zeros(32, TAIL_SLOTS, 128)
    for u, uc in enumerate(users):
        if uc is None:
            continue
        n = uc.n
        tok = torch.arange(n)
        page = bt[u, tok // BLOCK_TOK].long() * PAGES_PER_BLOCK + (tok % BLOCK_TOK) // 4
        kv[page, tok % 4] = uc.kv[:n]
        cg = uc.kc.shape[0]
        g = torch.arange(cg)
        kc[bt[u, g // 32].long() * 32 + g % 32] = uc.kc
        t0 = 4 * ((n // 4) % (TAIL_SLOTS // 4))  # the open group's first slot (ring of TAIL_SLOTS)
        tail[u, t0 : t0 + n % 4] = uc.tail[: n % 4]
        if not stale:
            tail[u, t0 : t0 + 4] = uc.tail
    if KV_BFP8:  # [num_blocks * 32 groups, 4, 512] -> bfp8_b group pages, 2 per 4608-B page
        e, m = kvfmt.encode(kv)
        return kvfmt.to_pages(e, m).reshape(-1, KV_PAGE), kc, tail.reshape(32, -1)
    return kv.reshape(-1, 2048), kc, tail.reshape(32, -1)


def kv_rows(kv_dev: torch.Tensor) -> torch.Tensor:
    """a chip's kv tensor as read back (bf16 [N, 2048] or bfp8 uint8 [N, 4608]) -> fp32 [num_blocks * 32, 4, 512]
    (selection-id order: group = block * 32 + group % 32)"""
    if KV_BFP8:
        e, m = kvfmt.from_pages(kv_dev.reshape(-1, kvfmt.GP).to(torch.uint8))
        return kvfmt.decode(e, m)
    return kv_dev.float().reshape(-1, 4, 512)


# timing ablations (wrong output; payload / math skipped, every sync kept): QMK_ABL_QSA=<bitmask> (the shared
# QMK_ABL_<STAGE> scheme) or the old names. Bit 1: QSA_DBG_NOKC (no compressed-key reads), 2: QSA_DBG_NOGATHER (no
# attention KV reads), 4: QSA_DBG_NOCOMPUTE (attention gathers only, no math), 8: QSA_DBG_QUARTER (score / top-k over
# a quarter of each sparse user's compressed-key tile rows: the per-chip work of an indexer split over 4 chips)
ABL_BITS = {1: "QSA_DBG_NOKC", 2: "QSA_DBG_NOGATHER", 4: "QSA_DBG_NOCOMPUTE", 8: "QSA_DBG_QUARTER"}
_abl_said = set()


def qsa_ablations() -> list:
    """The ablation defines this build gets (prints one [abl] line per distinct set)."""
    mask = int(os.environ.get("QMK_ABL_QSA", "0"), 0)
    for bit, name in ABL_BITS.items():
        mask |= bit if os.environ.get(name) == "1" else 0
    names = [n for b, n in ABL_BITS.items() if mask & b]
    if names and mask not in _abl_said:
        _abl_said.add(mask)
        print(f"[abl] qsa mask {mask:#x}: {' '.join(names)} (timing only, output invalid)", flush=True)
    return names


def qsa_score_cores(Bh: int, B: int, NC: int) -> int:
    """Score cores NS of a step with Bh = 1 + the last active slot (qsa_common.hpp Plan::make: NC - hlp Bh)."""
    hlp = 2 if (8 * Bh <= NC and NC >= 2 * Bh + B) else (1 if (4 * Bh <= NC and NC >= Bh + B) else 0)
    return NC - hlp * Bh


def qsa_tile_rows(n: int) -> int:
    """Compressed-key tile rows of a user holding n tokens (0: dense, cg <= 512 groups)."""
    cg = n // 4
    return (cg + 31) // 32 if cg > 512 else 0


def qsa_max_tile_rows(B: int, NC: int) -> int:
    """Tile rows (sum of qsa_tile_rows over the active users) every step of a B-slot batch on NC QSA cores admits:
    MAXTR per score core at the fewest score cores over the active spans. Over it, Plan::make caps the users' rows and
    the step's QSA outputs are NaN (qsa_common.hpp err)."""
    return MAXTR * min(qsa_score_cores(bh, B, NC) for bh in range(1, B + 1))


def qsa_ctx_fits(B: int, NC: int, ctx_tokens: int) -> bool:
    """Every step fits when at most ctx_tokens are in flight over B slots (each active user adds <= 1 partial row)."""
    return -(-ctx_tokens // BLOCK_TOK) + B <= qsa_max_tile_rows(B, NC)


def qsa_cores_for(B: int, ctx_tokens: int, nmin: int) -> int:
    """QSA cores a layer asks for: nmin, raised to 64 (every core there is; the layer gets 59 at B=1) when ctx_tokens
    in flight would exceed the tile-row limit on nmin cores (B=1 on 23 cores: ~688K tokens; on 59: ~1.87M), and at
    B=1 from 131072 tokens (speed: l1m_dec262k / l1m_dec1m, B=1 262K 8.108 -> 7.499 ms/step, 32K 6.481 vs 6.521).
    B=1 only: B > 1 keeps nmin (B 8-16 already 64; B 2-7 at 23, the served layout, never validated on 64 cores; a
    served B=4 172032 start that got 59 cores here hung in decode, cause unknown). The generator warns at B 2-7."""
    if B <= qsa_long_maxb() and (ctx_tokens >= 131072 or not qsa_ctx_fits(B, nmin, ctx_tokens)):
        return max(nmin, 64)
    return nmin


def qsa_long_maxb() -> int:
    """largest B whose stacks take the long-context QSA cores (qsa_cores_for): QMK_QSA_LONG_MAXB, default 4 (wsb; 1 = release d7524e49808:
    B=1 only). 4 / 7: the B 2-4 / 2-7 bucket stacks too (workstream B; gen_core.qsa_pool_cap follows it)"""
    return int(os.environ.get("QMK_QSA_LONG_MAXB", "4"))


def qsa_step_fits(pos, B: int, NC: int) -> bool:
    """Exact check of one step (pos[i] < 0: inactive), as Plan::make does it."""
    pos = [int(p) for p in pos][:B]
    bh = max([i + 1 for i, p in enumerate(pos) if p >= 0], default=0)
    if bh == 0:
        return True
    ns = qsa_score_cores(bh, B, NC)
    tr = sum(qsa_tile_rows(p + 1) for p in pos if p >= 0)
    return (tr + ns - 1) // ns <= MAXTR


def unpage_selection(page_ids: torch.Tensor, bt_row: torch.Tensor) -> torch.Tensor:
    """KV page ids of one user -> group ids (inverse block table)."""
    inv = {}
    for i, b in enumerate(bt_row.tolist()):
        inv.setdefault(int(b), i)  # first occurrence (unused trailing entries are 0)
    return torch.tensor([inv[int(p) // PAGES_PER_BLOCK] * 32 + int(p) % PAGES_PER_BLOCK for p in page_ids])


def floor_us(B: int, ctx: int) -> float:
    """DRAM floor of the stage per chip: selected KV rows + compressed keys at 512 GB/s."""
    tok = min(ctx + 1, 2051)
    cg = (ctx + 1) // 4
    kc = cg * 128 * 2 if cg > 512 else 0
    return B * (tok * 512 * 2 + kc) / 512e9 * 1e6


if __name__ == "__main__":
    print({k: v for k, v in CB.items()})
    print("floors us:", {(b, c): round(floor_us(b, c), 1) for b in (1, 32) for c in (4096, 32768, 1 << 20)})
    print(math.sqrt(128))


# ---------------------------------------------------------------------------------------------------- builder stage
class XL1:
    """x (or out) in L1 of one core: tiles [tr, 32] (x: fp32, 100 tiles; out: bf16, 32 tiles) at `buf` (an L1 tensor or
    an address). For x: the producer's semaphore `sem_key` on `core` reaches `target` (int or callable, resolved at
    build) when x is complete; core must be the QSA stage's core 0. For out: every owner slot u < B increments
    `sem_key` on `core` once per step (QsaMk.out_target: the consumer's cumulative target)."""

    def __init__(self, core, buf, tr: int, sem_key=None, target=None, ncores: int = 1):
        self.core, self.buf, self.tr, self.sem_key, self.target = tuple(core), buf, tr, sem_key, target
        # x only: ncores > 1 splits the 100 x tiles over the QSA stage's cores 0..ncores-1 (100 / ncores each, at the
        # same address: an L1 tensor sharded over those cores, shard [tr, 3200 / ncores]); 1/ncores of the lockstep L1.
        # The producer signals `sem_key` on core 0 (= self.core) after all its writes (matvec OutL1 dests).
        assert 100 % ncores == 0, ncores
        self.ncores = ncores

    def addr(self):
        return int(self.buf.buffer_address()) if hasattr(self.buf, "buffer_address") else int(self.buf)


# debug timestamp marks (kernels/stages/qsa_dm.hpp ts_mark / qsa_compute.hpp tts)
BR_MARKS = [
    "start",
    "prologue cmd",
    "prologue done",
    "barrier1",
    "score issued",
    "top-k done",
    "barrier2",
    "gathers",
    "own:h1 in",
    "own:h2 in",
    "own:h3 in",
    "own:tie reports",
    "own:sel in",
]
NC_MARKS = [
    "start",
    "zeroed",
    "prologue",
    "barrier1",
    "score",
    "barrier2",
    "partials sent",
    "combine",
    "pro1:ix inputs",
    "pro1:qi packed",
    "pro2:start",
    "pro2:done",
    "comb:partials in",
    "comb:out packed",
]


TR_MARKS = ["pix done", "score done", "prest done", "att m", "att l", "att O", "comb 1/l", "comb out"]


def phase_report(ts, B, us=None):
    """per phase: the latest core's arrival, relative to the earliest BRISC start (last loop of the timed program).
    ts: the "ts" tensor (QsaStage.alloc(debug_ts=True); QsaMk builds with the marks when its tensors carry it), one
    chip, as torch. us: the step's measured time (calibrates ticks); None: AICLK 1.35 GHz."""
    a = ts.reshape(64, 64).to(torch.int64) & 0xFFFFFFFF
    br, nc = a[:, : len(BR_MARKS)], a[:, 32 : 32 + len(NC_MARKS)]
    t0 = br[:, 0][br[:, 0] > 0].min()
    rel = lambda v: [(int(x) - int(t0)) for x in v]  # noqa: E731
    end = max(int(nc[:B, 7].max()), int(br[:, 7].max())) - int(t0)
    if us is None:
        us = end / 1350.0
    scale = us / end if end > 0 else 0  # us per tick (calibrated: the step spans start .. last combine)
    out = []
    tr = a[:, 48 : 48 + len(TR_MARKS)]
    # BRISC marks 8-12 (own:*) are written only by owner cores (row = QSA core index < B), before that core's mark 7;
    # other rows hold whatever the scratch word held (not zeroed: a garbage word can land in the window)
    own = br[:B, 8:13].clone()
    own[(own - br[:B, 7:8]) > 0] = int(t0) - 1
    for name, col in (
        [(f"br:{n}", br[:, i] if i < 8 or i > 12 else own[:, i - 8]) for i, n in enumerate(BR_MARKS)]
        + [(f"nc:{n}", nc[:, i]) for i, n in enumerate(NC_MARKS)]
        + [(f"tr:{n}", tr[:, i]) for i, n in enumerate(TR_MARKS)]
    ):
        v = [x for x in rel(col) if x >= 0 and x < 50 * end]
        if v:
            out.append(f"{name} {max(v) * scale:.1f}")
    print(f"   phases (us, latest core; {end} ticks = {us:.1f} us): " + ", ".join(out))
    for c in [int(v) for v in os.environ.get("QSA_PERCORE", "").split(",") if v]:  # per-core marks (debug)
        row = [f"br{i} {(int(br[c, i]) - int(t0)) * scale:.1f}" for i in range(len(BR_MARKS))]
        row += [f"nc{i} {(int(nc[c, i]) - int(t0)) * scale:.1f}" for i in range(len(NC_MARKS))]
        print(f"   core {c}: " + ", ".join(row))


def _make_qsa_mk():
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import Call, Stage

    DT = {FP32: "fp32", BF16: "bf16", U32: "u32", BFP8: "bf8"}

    class QsaMk(Stage):
        """The QSA stage inside an MkBuilder program (tt/mk/builder.py). Same kernels as the standalone QsaStage
        (kernels/stages/qsa.hpp -> qsa_dm.hpp / qsa_compute.hpp), role `name` on `cores` (default: the first
        `ncores` worker cores outside the reader rectangles, row-major). Device tensors: QsaStage.alloc (self.t;
        caches, page table, positions, rope, constants). x: the stage's DRAM tensor self.t["x"] (default) or an XL1
        (the q|gate|k|v|indexer projection output landing on core 0); out: DRAM self.t["out"] (default) or an XL1.
        CBs are NOT aliased here (the builder has one region per index): ~1.05 MB L1 per QSA core."""

        headers: tuple = ()

        def __init__(self, name, weights, *, num_blocks, max_blocks, max_pos, cores=None, ncores=64, x=None,out=None, tensors=None, kc_pages=None, chain=1):  # fmt: skip
            self.name, self.w = name, weights
            self.chain = int(chain)  # > 1: speculative verify rows (qsa_common.hpp QSA_CHAIN)
            self.kc_pages = kc_pages  # CB_KC ring (tiles, multiple of 4); None: 32 (it aliases OST)
            self.num_blocks, self.max_blocks, self.max_pos = num_blocks, max_blocks, max_pos
            self.cores, self.ncores, self.x, self.out = cores, ncores, x, out
            self.t = tensors

        def setup(self, b):
            if self.cores is None:
                used = set(b.rect_cores) | {c for cs in b.roles.values() for c in cs}
                gx, gy = b.grid
                free = [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in used]
                self.cores = free[: self.ncores]
            self.cores = [tuple(c) for c in self.cores]
            assert b.batch <= len(self.cores) <= 64, (b.batch, len(self.cores))
            b.role(self.name, self.cores)
            self.st = QsaStage(b.mesh, num_blocks=self.num_blocks, max_blocks=self.max_blocks, max_pos=self.max_pos,
                               grid=(len(self.cores), 1), B=b.batch, chain=self.chain)  # fmt: skip
            if self.t is None:
                self.t = self.st.alloc(self.w, debug_sel=False)
            if self.kc_pages is None:
                self.kc_pages = KC_PAGES  # (KC aliases OST, 128 KB: fewer pages save nothing)
            assert self.kc_pages % 4 == 0 and 8 <= self.kc_pages <= 64, self.kc_pages
            self.cb = {}
            for gi, g in enumerate(CB_GROUPS):
                for name, dt, page, pages in g:
                    if name == "KC":
                        pages = self.kc_pages
                    kw = {}
                    if name in ("CMD", "SCR", "ZERO") or (name == "KVRM" and KV_BFP8):
                        kw["page_bytes"] = page
                    if len(g) > 1:  # one L1 region per group (lifetimes disjoint, as in the standalone program)
                        kw["alias"] = (self.name, gi)
                    self.cb[name] = b.cb((self.name, name), self.cores, DT[dt], pages,
                                         fp32_dest=name in UNPACK_TO_DEST, **kw)  # fmt: skip
            ag = b._alias_groups()
            check_rings(lambda gi: (b._alias_size(ag[(self.name, gi)]) if len(CB_GROUPS[gi]) > 1 else
                                    b._cb_page(b.cb_reqs[(self.name, CB_GROUPS[gi][0][0])]) *
                                    b.cb_reqs[(self.name, CB_GROUPS[gi][0][0])]["pages"]), self.kc_pages)  # fmt: skip
            self.sem = {n: b.sem((self.name, n), self.cores) for n in SEM_NAMES + (("CH",) if self.chain > 1 else ())}
            self.xg = None
            # QMK_QSA_SPLIT_MAXB: the split's largest bucket; larger buckets build the plain path (one served
            # QMK_QSA_SPLIT=1 covers every bucket stack); spec chain stacks (B = 3U) build the plain path too
            if SPLIT and self.chain <= 1 and b.batch <= int(os.environ.get("QMK_QSA_SPLIT_MAXB", 1)):
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qxg import Xchg

                self.xg = Xchg(b, f"{self.name}_xg", self.cores[: b.batch], nt=SPLIT_NT, e=5, skippable=True)
            if isinstance(self.out, XL1):
                self.out_target = b.sem_add(self.out.sem_key, self.out.core, b.batch)
            if isinstance(self.x, XL1):
                assert self.x.core == self.cores[0], "x must land on the QSA stage's core 0"

        def tensors(self):
            out = list(self.t.values()) + (self.xg.tensors() if self.xg is not None else [])
            for io in (self.x, self.out):
                if isinstance(io, XL1) and hasattr(io.buf, "buffer_address"):
                    out.append(io.buf)
            return out

        def _gen_header(self, b=None):
            lines = ["// generated by tt/mk/qsa_stage.py QsaMk"]
            if self.xg is not None:
                lines.append("#define QSA_SPLIT 1")
                # a step splits iff some user is at >= SPLIT_MIN tokens (below: the plain path, the lanes skip the
                # exchanges); per bucket: QMK_QSA_SPLIT_MIN_B<B> overrides QMK_QSA_SPLIT_MIN
                smin = int(os.environ.get(f"QMK_QSA_SPLIT_MIN_B{b.batch}", os.environ.get("QMK_QSA_SPLIT_MIN", 131072)))
                lines.append(f"#define QSA_SPLIT_MIN_CG {max(smin // 4, 513)}")
                lines += [f"#define QSA_{k} {v}" for k, v in self.xg.consts(b).items()]
            lines += [f"#define QSA_CB_{k} {v}" for k, v in self.cb.items()]
            lines += [f"#define QSA_SEM_{k} {v}" for k, v in self.sem.items()]
            lines.append(f"#define QSA_KC_PAGES {kc_ring_pages(self.kc_pages)}")
            lines.append(f"#define QSA_RED_MODE {RED_MODE}")
            lines.append(f"#define QSA_OS {OS_MASK}")
            lines.append(f"#define QSA_KV_PAGES {KV_PAGES}")
            lines.append(f"#define QSA_W4 {W4}")
            lines.append(f"#define QSA_KVR {KVR}")
            lines.append(f"#define QSA_DUAL {DUAL}")
            lines.append(f"#define QSA_HLIST {HLIST}")
            lines.append(f"#define QSA_VGEARLY {VGEARLY}")
            lines.append(f"#define QSA_BUCKET {BUCKET}")
            lines.append(f"#define QSA_POISON {POISON}")
            lines.append(f"#define QSA_SELORD {SELORD}")
            lines.append(f"#define QSA_DIET2 {DIET2}")
            lines.append(f"#define QSA_KV_FQ {KV_FQ}")
            lines.append(f"#define QSA_KV_BFP8 {int(KV_BFP8)}")
            lines.append(f"#define QSA_CHAIN {self.chain}")
            lines.append(f"#define QSA_TAIL_SLOTS {TAIL_SLOTS}")
            lines += [f"#define QSA_CBOFF_{k} {v}" for k, v in CB_OFF.items()]
            lines += [f"#define QSA_CBSZ_{k} {v}" for k, v in CB_SZ.items()]
            lines.append(f"#define QSA_W2 {W2}")
            lines.append(f"#define QSA_KEEPQ {KEEPQ}")
            lines.append("#define QSA_ONE_STEP 1")
            lines += [f"#define {d} 1" for d in qsa_ablations()]  # timing ablations (wrong output)
            if "sel" in self.t:  # the selection dump (tests): QsaStage.alloc(debug_sel=True)
                lines.append("#define QSA_DEBUG_SEL 1")
            if "ts" in self.t:  # phase timestamps (QsaStage.alloc(debug_ts=True); read back: phase_report)
                lines.append("#define QSA_DEBUG_TS 1")
            if "roff" in self.t:  # per-user RoPE offsets (image input, QsaStage.alloc(roff=True))
                lines.append("#define QSA_ROFF 1")
            text = "\n".join(lines) + "\n"
            import hashlib

            d = os.path.join(os.path.expanduser("~"), ".cache", "qsa_gen")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"qsa_cfg_{hashlib.sha1(text.encode()).hexdigest()[:12]}.hpp")
            if not os.path.exists(path):
                with open(path, "w") as f:
                    f.write(text)
            return path

        def calls(self, b):
            self.headers = (
                (self._gen_header(b),) + (("stages/qxg.hpp",) if self.xg is not None else ()) + ("stages/qsa.hpp",)
            )
            t = self.t
            addr = lambda k: int(t[k].buffer_address())  # noqa: E731
            nocw = lambda c: (lambda xy: xy[0] << 16 | xy[1])(b.noc_xy(c))  # noqa: E731
            if isinstance(self.x, XL1):
                tgt = self.x.target() if callable(self.x.target) else int(self.x.target or 0)
                xa, xs, xtr = self.x.addr(), nocw(self.x.core), self.x.tr
                if self.x.ncores > 1:
                    assert self.x.ncores <= len(self.cores)
                    xtr |= (100 // self.x.ncores) << 16
                xw = (b.sem(self.x.sem_key, [self.x.core]), tgt) if self.x.sem_key is not None else (0, 0)
            else:
                xa, xs, xtr, xw = addr("x"), 0, 32, (0, 0)
            if isinstance(self.out, XL1):
                oa, os_, otr = self.out.addr(), nocw(self.out.core), self.out.tr
                osem = b.sem(self.out.sem_key, [self.out.core])
            else:
                oa, os_, otr, osem = addr("out"), 0, 32, 0
            NC = len(self.cores)
            xys = [tuple(b.noc_xy(c)) for c in self.cores]
            base = [NC, b.batch, xa, addr("kv"), addr("kc"), addr("tail"), addr("bt"), addr("pos"), addr("rope"),
                    addr("cst"), oa, self.max_blocks * 4, 1, addr("sel") if "sel" in t else 0, xs, xtr, xw[0], xw[1], os_, otr, osem,
                    addr("ts") if "ts" in t else 0] + mc_rects(
                    xys) + ([addr("roff")] if "roff" in t else [])  # fmt: skip
            xy = pack_xy(xys)
            idx = {c: i for i, c in enumerate(self.cores)}
            if self.xg is not None:  # (qsa_dm.hpp read_args: chip, result landing, the 5 targets after the core list)
                owners = set(self.xg.cores)
                xres = self.xg.res_addr()
                sp = lambda chip, core: [chip, xres] + (
                    self.xg.targets(core) if core in owners else [0] * 5
                )  # noqa: E731
            else:
                sp = lambda chip, core: []  # noqa: E731
            rt = lambda chip, core: [idx[core]] + base + xy + sp(chip, core)  # noqa: E731
            hw = dict(HW_A=self.cb["QA"], HW_B=self.cb["KV"], HW_OUT=self.cb["S"])
            return [
                Call(self.name, "br", "qsa_br", {}, rt=rt),
                Call(self.name, "nc", "qsa_nc", {}, rt=rt),
                Call(self.name, "tr", "qsa_tr", hw),
            ]

    return QsaMk


def QsaMk(*args, **kw):
    """builder stage factory (imports tt/mk/builder lazily); see _make_qsa_mk"""
    return _make_qsa_mk()(*args, **kw)
