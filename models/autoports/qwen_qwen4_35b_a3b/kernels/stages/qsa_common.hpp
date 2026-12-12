// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA decode stage (tt/mk/qsa_stage.py): shared constants and the per-step PLAN that every data-movement RISC of every
// core computes identically from the users' positions (no host work per step: the plan follows the device positions).
//
// Per user u (B <= 32; pos[u] < 0 = inactive slot): n = pos + 1 tokens after the append, cg = n / 4 complete groups;
//   dense  (cg <= 512): attend tokens 0 .. pos                                    -> nch = ceil(n / 32) chunks
//   sparse (cg  > 512): score the cg groups (ntr = ceil(cg / 32) compressed-key tile rows), top-512 groups
//                       -> 64 chunks of 8 groups, + 1 tail chunk if n % 4 (tokens 4 cg .. pos)
// Score work: the flattened list of all sparse users' tile rows, split evenly over the NC cores (core c takes
// [qt c, qt (c + 1)) with qt = ceil(TR / NC): a prefix of the cores, so each user's contributors are consecutive).
// Attention work: each user's chunks cut into PARTIALS of cp chunks from the user's own start (online-softmax
// partials combined by the user's owner core u in partial order); the flattened partial list split qp per core.
#pragma once

#include <cstdint>

namespace qsa {

constexpr uint32_t BMAX = 32;
constexpr uint32_t GROUP = 4;
constexpr uint32_t TOPK_G = 512;          // groups selected (2048 tokens)
constexpr uint32_t BLOCK_TOK = 128;       // KV block (vLLM block_size): 128 tokens
constexpr uint32_t PAGES_PER_BLOCK = 32;  // KV pages (one group of 4 tokens, 4 KiB) per block
#ifndef QSA_KV_BFP8
#define QSA_KV_BFP8 0
#endif
#if QSA_KV_BFP8
// K1 (tbperf) QWEN4_KV_FMT=bfp8: a kv page holds 2 bfp8_b group pages (tt/kvfmt.py): group id g (= block * 32 + group,
// as the selection ids) is page g / 2 at byte (g % 2) * KV_GP; in a group page: exponents at (t * 2 + h) * 4 + r,
// mantissas at 128 + (t * 2 + h) * 64 + r * 16 + c (tile t, face column half h, token r, dim c)
constexpr uint32_t KV_PAGE = 4608;
constexpr uint32_t KV_GP = 2304;
constexpr uint32_t KV_TB = 1088;  // bfp8_b tile: 64 B exponents (face f row i at f * 16 + i), 4 x 256 B mantissas
#else
constexpr uint32_t KV_PAGE = 4096;        // 4 tokens x (k 256 | v 256) bf16
#endif
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/kv_bfp8.hpp"
constexpr uint32_t ROW = 1024;            // one token row
constexpr uint32_t KC_TILES = 4;          // compressed-key tiles per tile row (128 dims)
#ifndef QSA_DIET2
#define QSA_DIET2 0
#endif
// DIET2 >= 2: CBs placed at byte offsets inside their alias region (qsa_stage.py CB_OFF; QSA_CBSZ_*: their own bytes);
// every RISC moves its local CB interface once at kernel start (qsa_cb_shift): [base + off, base + off + size), so
// the ring wraps inside the CB's own bytes (a group member's fifo is otherwise the whole region from its base)
#ifndef QSA_CBOFF_XQK
#define QSA_CBOFF_XQK 0
#endif
#ifndef QSA_CBOFF_XV
#define QSA_CBOFF_XV 0
#endif
#ifndef QSA_CBOFF_ROPE
#define QSA_CBOFF_ROPE 0
#endif
#ifndef QSA_CBSZ_XQK
#define QSA_CBSZ_XQK 0
#endif
#ifndef QSA_CBSZ_XV
#define QSA_CBSZ_XV 0
#endif
#ifndef QSA_CBSZ_ROPE
#define QSA_CBSZ_ROPE 0
#endif
constexpr uint32_t CHMAX = QSA_DIET2 ? 3 : 4;  // chunks (32 tokens) per partial (max)
constexpr uint32_t MINCH = 3;                  // min chunks per partial (bounds partials per user)
constexpr uint32_t MAXPART = 24;               // partials per user (3 stacks of 8; the plan keeps nparts <= it)
constexpr uint32_t MAXSTACK = MAXPART / 8;     // 8 partials x 4 heads = 32 rows per stack tile
constexpr uint32_t MAXTR = 256;                // compressed-key tile rows one core may score
constexpr uint32_t MAXK = MAXTR * 32;          // keys one core may hold
constexpr uint32_t T32 = 4096, T16 = 2048;     // fp32 / bf16 tile bytes
constexpr uint32_t XW_TILES = 100;             // input row tiles (3200 fp32)
// input column tiles (x [32, 3200] fp32, users as rows)
constexpr uint32_t X_Q = 0;    // q head h dim tile d: h * 16 + d
constexpr uint32_t X_G = 8;    // gate head h dim tile d: h * 16 + 8 + d
constexpr uint32_t X_K = 64;   // k: 64 + d
constexpr uint32_t X_V = 72;   // v: 72 + d
constexpr uint32_t X_IQ = 80;  // indexer q head h tile d: 80 + 4 h + d
constexpr uint32_t X_IK = 96;  // indexer k: 96 + d
// constant tiles (cst [N_CONST * 32, 32] fp32 TILE)
constexpr uint32_t C_WQK = 0;     // 8: rows 0-3 (1 + q_norm) / 16, row 4 (1 + k_norm)
constexpr uint32_t C_WIX = 8;     // 4: rows 0-3 (1 + q_layernorm)
constexpr uint32_t C_WKC = 12;    // 4: all rows (1 + k_layernorm)
constexpr uint32_t C_MASK4 = 16;  // rows 0-3 = 1, else 0
constexpr uint32_t C_W01 = 17;    // W01[h, c] = (c % 4 == h) for h < 4
constexpr uint32_t C_ZERO = 18;
constexpr uint32_t C_MASKV = 19;  // + v (v = 1..31): 0 in columns < v, -1e30 in columns >= v
constexpr uint32_t N_CONST = C_MASKV + 32;
// TRISC commands (CB_CMD pages: op, a, b, c)
enum : uint32_t { OP_END = 0, OP_PIX = 1, OP_SCORE = 2, OP_ATT = 3, OP_COMB = 4, OP_PREST = 5 };
// semaphores (ids: QSA_SEM_* from the builder's generated header; standalone: 0-6)
#ifndef QSA_SEM_BAR
#define QSA_SEM_BAR 0
#define QSA_SEM_REL 1
#define QSA_SEM_NC 2
#define QSA_SEM_BR 3
#define QSA_SEM_OWN 4
#define QSA_SEM_PART 5
#define QSA_SEM_X 6
#endif
#ifndef QSA_SEM_CH
#define QSA_SEM_CH 7  // (builder: allocated only in chain mode)
#endif
// QSA_CHAIN (speculative verify, doc/SPEC_DESIGN.md 3c): rows come in chains of QSA_CHAIN consecutive rows (one user's
// committed token + drafts at consecutive positions; same block-table row). The user's indexer tail lives in
// row u / QSA_CHAIN (the user's index = its row in the plain stacks: spec on / off share the tails). A row completing a group takes this step's earlier keys from the x rows of its chain and older
// ones from the tail; tail writes wait until after barrier 1 (no row reads a slot another row of the step writes);
// with the bfp8 KV format the group-page read-modify-write is handed along the chain (SEM_CH)
#ifndef QSA_CHAIN
#define QSA_CHAIN 1
#endif
// indexer tail ring (gen_core.TAIL_SLOTS): position p's raw key in slot p % QSA_TAIL_SLOTS (8: two groups, so a chain
// row past a completing row never overwrites a key of the open group)
#ifndef QSA_TAIL_SLOTS
#define QSA_TAIL_SLOTS 4
#endif
static_assert(QSA_TAIL_SLOTS == 4 || QSA_TAIL_SLOTS == 8, "QSA tail ring: 4 or 8 slots");
static_assert(QSA_CHAIN >= 1 && QSA_CHAIN <= 4, "QSA chain: K <= 3 (tail ring of 4, one group completion per chain)");
constexpr uint32_t SEM_BAR = QSA_SEM_BAR;    // barrier master: arrivals
constexpr uint32_t SEM_REL = QSA_SEM_REL;    // barrier release count
constexpr uint32_t SEM_NC = QSA_SEM_NC;      // NCRISC -> BRISC (local): phase done
constexpr uint32_t SEM_BR = QSA_SEM_BR;      // BRISC -> NCRISC (local): barrier passed
constexpr uint32_t SEM_OWN = QSA_SEM_OWN;    // owner: contributor round reports
constexpr uint32_t SEM_PART = QSA_SEM_PART;  // owner: partial arrivals
constexpr uint32_t SEM_X = QSA_SEM_X;        // owner: the input rows are ready (builder mode: from core 0)
constexpr uint32_t SEM_CH = QSA_SEM_CH;      // chain mode: the previous row's KV read-modify-write is done
// owner scratch layout (words): histograms of the three radix rounds (fine | coarse), contributor reports
constexpr uint32_t H1F = 0, H1C = 1024, H2F = 1056, H2C = 2080, H3F = 2112, H3C = 4160, HREP = 4224;  // + 4 NC
constexpr uint32_t OWN_WORDS = HREP + 4 * 64;
constexpr uint32_t NRED = 8;  // histogram reducer cores (Plan::red)
// reducer mode (define QSA_RED_MODE, env QSA_RED at build): 0 off, 1 two dependent pulls (coarse, then the threshold's
// fine block), 2 one pull per reducer (round-1 fine + coarse words, 4.2 KB) summed on the owner, 3 PUSH: each reducer
// waits for its contributors (their SEM_PART increments on it) and writes its 4.2 KB into the owner's KV_RED slot (no
// pull round trip on the owner's path; the owner's round-1 wait counts NRED reducers instead of the contributors)
#ifndef QSA_RED_MODE
#define QSA_RED_MODE 0
#endif
constexpr bool QSA_RED_ON = QSA_RED_MODE != 0;
// W4 (define QSA_W4, env QSA_W4): one active user whose attention cores hold one partial each (q <= CHMAX): the top-k
// contributors write the final page ids straight into the attention cores' SCR_SELL (not only the owner's list) and
// the attention cores read their first partial's Q before barrier 2: no dependent reads between barrier 2 and the
// gathers
// W2 (define QSA_W2, env QSA_W2): the attention's P = exp(S - m) of <= 3 chunks in one DST acquire
#ifndef QSA_W2
#define QSA_W2 0
#endif
#ifndef QSA_W4
#define QSA_W4 0
#endif
// KEEPQ (define QSA_KEEPQ, env QSA_KEEPQ): a core's consecutive partials of one user share one Q read (B > 1)
// CB_KVRM ring in chunks (env QSA_KVR, default 2): chunk j + QSA_KVR is gathered once chunk j is tilized
// selection list in key order (batch invariance; env QSA_SELORD=0: the old contributor order, for bisecting)
#ifndef QSA_SELORD
#define QSA_SELORD 1
#endif
#ifndef QSA_KVR
#define QSA_KVR 2
#endif
#ifndef QSA_KEEPQ
#define QSA_KEEPQ 0
#endif
// dual-NoC reads (env QSA_DUAL, default 0 = off): the BRISC issues gather pages j < QSA_DUAL (of 8 per chunk) and score
// KC tiles d < QSA_DUAL / 2 (of 4 per tile row) on the other NoC (the NCRISC's), on read command buffer 1 with
// transaction ids (outstanding counts per id: no shared counter). The NCRISC issues no reads while the BRISC owns that
// buffer (score after barrier 1, gathers after barrier 2) and re-syncs its read counter after each window.
#ifndef QSA_DUAL
#define QSA_DUAL 0
#endif
// histogram lists (env QSA_HLIST, default 0 = off): a contributor whose round touched >= QSA_HLIST fine bins sends them
// to its owner as one bulk write of (bin << 21 | count) words into its slot of the owner's list region, instead of one
// NoC atomic per bin (B >= 8: ~1000 atomics per user per round, serialized at the contributor); the owner adds the
// lists into its histograms before the pick. Below the threshold, or when the list does not fit the slot: atomics.
#ifndef QSA_HLIST
#define QSA_HLIST 0
#endif
// early v / gates (env QSA_VGEARLY, default 0): DIET2 without helpers reads prologue part 2's v / gate inputs after
// the top-k (they reuse the q / k input regions); with the flag the owner reads them while it waits on the rounds
#ifndef QSA_VGEARLY
#define QSA_VGEARLY 0
#endif
// bucketed round 1 (env QSA_BUCKET, default 0): a contributor's first two segments counting-sort their key indices by
// round-1 digit (descending) while the owner gathers the round-1 histograms; the round-1 pass then reads the threshold
// digit's bucket only (the keys above it are the bucket prefix) instead of every key. Exact (same selections).
#ifndef QSA_BUCKET
#define QSA_BUCKET 0
#endif
// contributor mailbox: per (user, round 0..3) 16 B {a, b, c, tag}
constexpr uint32_t MB_BYTES = BMAX * 4 * 16;
constexpr float NEG_BIG = -1.0e30f;
constexpr uint32_t SCR_TS_OFF = 27648;  // scratch: debug timestamps (BRISC words 0-31, NCRISC 32-47, TRISC 48-63)

struct UserPlan {
    uint32_t n, cg, ntr, nch, tr0, ch0, pp0, np;  // np partials, the first one at index pp0 of the flattened list
    bool active() const { return n != 0; }        // (pos < 0: inactive slot, n = 0)
    bool sparse() const { return ntr != 0; }      // (cg > TOPK_G)
};

struct Plan {
    uint32_t B, NC, TR, CH, P, cp, qp, qt, any_sparse;  // attention: cp chunks per partial, qp partials per core
    uint32_t Bh;   // 1 + the last active slot (slots are often mostly empty: helpers follow the active span, not B)
    uint32_t err;  // the batch's tile rows exceed MAXTR per score core: rows capped, every output row NaN (fail loud)
    // indexer split by sequence over the 4 chips (QSA_SPLIT; tt/mk/qsa_stage.py): this chip scores the contiguous
    // quarter [trb(i), trb(i) + ntr) of user i's ntr_g = ceil(cg / 32) compressed-key tile rows; the owner merges the
    // top-k over the chips (br_coordinate). chip / split are set before make() (Ctx::load_plan)
    uint32_t chip, split_en, split;  // split: split_en (build) and this step needs it (QSA_SPLIT_MIN_CG, make())
    uint32_t hlp;  // helpers per user: 2 (Bh <= NC / 8): core NC - 1 - u runs user u's prologue part 2a (q, k row),
                   // core NC - 1 - Bh - u part 2b (v row, gates); 1 (Bh <= NC / 4): core NC - 1 - u both; 0: the
                   // owner does. Helpers score nothing (the score cores are [0, NC - hlp Bh)) and never are an owner
                   // slot's core (NC - hlp Bh >= B)
    UserPlan u[BMAX];

    void make(const volatile int32_t* pos, uint32_t B_, uint32_t NC_) {
        B = B_;
        NC = NC_;
        TR = CH = 0;
        any_sparse = 0;
        Bh = 0;
        split = 0;
#if defined(QSA_SPLIT)
        if (split_en) {  // the step splits iff some user has >= QSA_SPLIT_MIN_CG compressed groups (same on every chip)
            for (uint32_t i = 0; i < B; ++i) {
                const int32_t ps = pos[i];
                if (ps >= 0 && (static_cast<uint32_t>(ps) + 1) / GROUP >= QSA_SPLIT_MIN_CG) {
                    split = 1;
                }
            }
        }
#endif
        for (uint32_t i = 0; i < B; ++i) {
            UserPlan& p = u[i];
            const int32_t ps = pos[i];
            p.n = ps >= 0 ? static_cast<uint32_t>(ps) + 1 : 0;
            p.cg = p.n / GROUP;
            p.ntr = p.cg > TOPK_G ? (p.cg + 31) / 32 : 0;
            if (split && p.ntr) {  // this chip's quarter (>= 4 rows each: cg > 512 -> ntr_g >= 17)
                p.ntr = (chip + 1) * p.ntr / 4 - chip * p.ntr / 4;
            }
#if defined(QSA_DBG_QUARTER)  // timing ablation: score / top-k over the first quarter of the tile rows (the per-chip
                              // key work of an indexer split by sequence over 4 chips, without its exchange)
            if (p.ntr > 4 * (TOPK_G / 32 + 1)) {
                p.ntr = (p.ntr + 3) / 4;
            }
#endif
            p.nch = !p.active() ? 0 : (p.sparse() ? TOPK_G / 8 + ((p.n % GROUP) ? 1 : 0) : (p.n + 31) / 32);
            TR += p.ntr;
            CH += p.nch;
            any_sparse |= p.sparse();
            Bh = p.active() ? i + 1 : Bh;
        }
        hlp = (8 * Bh <= NC && NC >= 2 * Bh + B) ? 2 : ((4 * Bh <= NC && NC >= Bh + B) ? 1 : 0);
        const uint32_t NS = NC - hlp * Bh;
        // a score core holds at most MAXTR tile rows (keys / candidates / page-table scratch): over that, cap every
        // user's rows at MAXTR NS / Bh (>= 16 = TOPK_G / 32 for NC >= B) so nothing overruns, and flag the step (the
        // host admits only batches that fit: qsa_stage.qsa_max_tile_rows)
        err = (TR + NS - 1) / NS > MAXTR ? 1 : 0;
        const uint32_t cap = err ? MAXTR * NS / Bh : 0xFFFFFFFF;
        TR = 0;
        for (uint32_t i = 0; i < B; ++i) {
            UserPlan& p = u[i];
            p.ntr = p.ntr < cap ? p.ntr : cap;
            p.tr0 = TR;
            TR += p.ntr;
        }
        qt = (TR + NS - 1) / NS;  // tile rows per score core (a prefix of the cores: contributors are consecutive)
        // attention: every user's chunk list is cut into partials of cp chunks from ITS OWN start (the last one
        // shorter), and the flattened partial list is split qp partials per core. A user's partials (their chunk
        // split and the owner's combine order) do not depend on its slot or on the other users (batch invariance:
        // identical rows give bit-identical outputs); cp in [MINCH, CHMAX] minimizes the chunks per core
        uint32_t best = 0xFFFFFFFF;
        for (uint32_t c = MINCH; c <= CHMAX; ++c) {
            uint32_t np = 0, mx = 0;
            for (uint32_t i = 0; i < B; ++i) {
                const uint32_t n = (u[i].nch + c - 1) / c;
                np += n;
                mx = n > mx ? n : mx;
            }
            const uint32_t cost = (np + NC - 1) / NC * c;
            if (mx <= MAXPART && cost <= best) {  // (ties: the larger cp, fewer partials)
                best = cost;
                cp = c;
            }
        }
        CH = P = 0;
        for (uint32_t i = 0; i < B; ++i) {
            u[i].ch0 = CH;
            u[i].pp0 = P;
            u[i].np = (u[i].nch + cp - 1) / cp;
            CH += u[i].nch;
            P += u[i].np;
        }
        qp = (P + NC - 1) / NC;
    }
    // core c holds attention partials
    bool has_ch(uint32_t c) const { return qp * c < P; }
    // the cores holding user u's q (part 2a) and gates (part 2b); the user whose part 2 core c runs (or B) and which
    // parts (mask: 1 = q / k, 2 = v / gates)
    uint32_t qcore(uint32_t u) const { return hlp ? NC - 1 - u : u; }
    uint32_t gcore(uint32_t u) const { return hlp == 2 ? NC - 1 - Bh - u : qcore(u); }
    // top-k histogram reducers (one active user, enough cores): contributor c adds its per-bin counts on core
    // 1 + c % NRED instead of the owner (the owner's NoC endpoint serializes the atomics), the owner pulls the sums
    // OFF: measured round 1 -2.4 / -9.5 µs (4K / 32K) but the owner's two dependent pulls added ~6.5 µs to round 2
    // (net +5 / -1); kept for a one-shot pull (coarse + all fine bins in one read per reducer)
    uint32_t red() const { return (QSA_RED_ON && Bh == 1 && NC >= (QSA_RED_MODE == 3 ? 2 * NRED : 24)) ? NRED : 0; }
    bool w4() const { return QSA_W4 && !split && Bh == 1 && qp == 1; }
    // split: global tile-row index of user i's first local tile row, and whether this chip holds its last tile row
    uint32_t trb(uint32_t i) const { return split ? chip * ((u[i].cg + 31) / 32) / 4 : 0; }
    bool last_tr(uint32_t i) const { return !split || chip == 3; }
    uint32_t p2_user(uint32_t c, uint32_t& mask) const {
        uint32_t v = B;
        mask = 3;
        if (hlp == 0) {
            v = c < B ? c : B;
        } else if (c + Bh >= NC) {
            v = NC - 1 - c;
            mask = hlp == 2 ? 1 : 3;
        } else if (hlp == 2 && c + 2 * Bh >= NC) {
            v = NC - 1 - Bh - c;
            mask = 2;
        }
        return (v < B && u[v].active()) ? v : B;
    }
    // score range of core c: [tr_lo(c), tr_lo(c + 1))
    uint32_t tr_lo(uint32_t c) const {
        const uint32_t v = qt * c;
        return v < TR ? v : TR;
    }
    // first chunk of core c's attention range (the chunk of its first partial; CH if none)
    __attribute__((noinline)) uint32_t ch_lo(uint32_t c) const {
        const uint32_t g = qp * c;
        for (uint32_t i = 0; i < B; ++i) {
            if (g < u[i].pp0 + u[i].np) {
                return u[i].ch0 + (g - u[i].pp0) * cp;
            }
        }
        return CH;
    }
    // contributors (score cores) of user i: [first, first + count)
    __attribute__((noinline)) void contributors(uint32_t i, uint32_t& first, uint32_t& count) const {
        first = 0;
        count = 0;
        const uint32_t a = u[i].tr0, b = u[i].tr0 + u[i].ntr;
        for (uint32_t c = 0; c < NC; ++c) {
            const uint32_t lo = tr_lo(c), hi = tr_lo(c + 1);
            if (lo < b && hi > a) {
                if (count == 0) {
                    first = c;
                }
                ++count;
            }
        }
    }
    // partials of user i: number, and the index of the first partial of core c (count of partials on cores < c)
    uint32_t parts_before(uint32_t i, uint32_t c_end) const {
        const uint32_t g = qp * c_end;
        return g <= u[i].pp0 ? 0 : (g - u[i].pp0 < u[i].np ? g - u[i].pp0 : u[i].np);
    }
    uint32_t nparts(uint32_t i) const { return u[i].np; }
    // user owning flattened tile row t / chunk k
    __attribute__((noinline)) uint32_t user_of_tr(uint32_t t) const {
        for (uint32_t i = 0; i < B; ++i) {
            if (t < u[i].tr0 + u[i].ntr) {
                return i;
            }
        }
        return B;
    }
    __attribute__((noinline)) uint32_t user_of_ch(uint32_t k) const {
        for (uint32_t i = 0; i < B; ++i) {
            if (k < u[i].ch0 + u[i].nch) {
                return i;
            }
        }
        return B;
    }
};

// K1-0 fake-quant (QSA_KV_FQ, workstream A tbperf): the owner's new k or v row (256 bf16, natural dim order) is rounded
// in place to an 8-bit format's value grid and stored as bf16 (layout unchanged). 0: off (release), 1: bfp8_b (one
// shared exponent per 16 consecutive dims = a tile face row of a [tokens, dims] tile; 7-bit magnitude, nearest-even,
// clamp 127 = tools/blockfloat.py), 2: int8 with a per-row scale amax / 127 (q * scale rounded to bf16), 3: fp8 e4m3.
#ifndef QSA_KV_FQ
#define QSA_KV_FQ 0
#endif
inline uint32_t fq_bfp8_one(uint32_t h, uint32_t E) {
    const uint32_t e = (h >> 7) & 0xFF;
    if (e == 0) {
        return 0;
    }
    const uint32_t full = 0x80 | (h & 0x7F), sh = E - e + 1;
    if (sh > 9) {
        return 0;
    }
    uint32_t q = full >> sh;
    const uint32_t rem = full & ((1u << sh) - 1), half = (1u << sh) >> 1;
    if (rem > half || (rem == half && (q & 1))) {
        q++;
    }
    if (q > 127) {
        q = 127;
    }
    if (q == 0) {
        return 0;
    }
    uint32_t L = 0;
    while ((q >> (L + 1)) != 0) {
        L++;
    }
    const int32_t ef = (int32_t)E + (int32_t)L - 6;
    if (ef <= 0) {
        return 0;
    }
    return (h & 0x8000) | ((uint32_t)ef << 7) | ((q << (7 - L)) & 0x7F);
}
inline float fq_bf2f(uint32_t h) {
    union {
        uint32_t u;
        float f;
    } c;
    c.u = h << 16;
    return c.f;
}
inline uint32_t fq_f2bf(float f) {  // nearest-even
    union {
        uint32_t u;
        float f;
    } c;
    c.f = f;
    const uint32_t u = c.u;
    return (u + 0x7FFF + ((u >> 16) & 1)) >> 16;
}
inline uint32_t fq_e4m3_to_bf16(uint32_t b) {
    const uint32_t s = (b & 0x80) << 8, E = (b >> 3) & 0xF, m = b & 7;
    if (E == 0) {
        if (m == 0) {
            return s;
        }
        uint32_t L = 0;  // subnormal: m * 2^-9
        while ((m >> (L + 1)) != 0) {
            L++;
        }
        return s | ((127 - 9 + L) << 7) | (((m << (3 - L)) & 7) << 4);
    }
    return s | ((E + 120) << 7) | (m << 4);
}
inline uint32_t fq_e4m3(uint32_t h) {
    const uint32_t s = (h >> 8) & 0x80, E = (h >> 7) & 0xFF, m = h & 0x7F;
    uint32_t b;
    if (E > 120) {
        const uint32_t m3 = m >> 4, r = m & 0xF;
        uint32_t v = ((E - 120) << 3) | m3;
        if (r > 8 || (r == 8 && (m3 & 1))) {
            v++;
        }
        b = s | (v > 0x7E ? 0x7E : v);
    } else {
        const uint32_t sh = 125 - E;
        if (E == 0 || sh >= 9) {
            b = s;
        } else {
            const uint32_t full = 0x80 | m;
            uint32_t q = full >> sh;
            const uint32_t rem = full & ((1u << sh) - 1), half = 1u << (sh - 1);
            if (rem > half || (rem == half && (q & 1))) {
                q++;
            }
            b = s | q;
        }
    }
    return fq_e4m3_to_bf16(b);
}
// io: 128 words = 256 bf16 (one k or v row)
inline void fq_row(volatile uint32_t* io) {
#if QSA_KV_FQ == 1
    for (uint32_t blk = 0; blk < 16; ++blk) {
        volatile uint32_t* w = io + blk * 8;
        uint32_t E = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t a = w[i], e0 = (a >> 7) & 0xFF, e1 = (a >> 23) & 0xFF;
            E = e0 > E ? e0 : E;
            E = e1 > E ? e1 : E;
        }
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t a = w[i];
            w[i] = fq_bfp8_one(a & 0xFFFF, E) | (fq_bfp8_one(a >> 16, E) << 16);
        }
    }
#elif QSA_KV_FQ == 2
    float amax = 0.f;
    for (uint32_t i = 0; i < 128; ++i) {
        const uint32_t a = io[i];
        const float x0 = fq_bf2f(a & 0x7FFF), x1 = fq_bf2f((a >> 16) & 0x7FFF);
        amax = x0 > amax ? x0 : amax;
        amax = x1 > amax ? x1 : amax;
    }
    if (amax > 0.f) {
        const float sc = fq_bf2f(fq_f2bf(amax / 127.f)), inv = 1.f / sc;
        for (uint32_t i = 0; i < 128; ++i) {
            const uint32_t a = io[i];
            uint32_t r = 0;
            for (uint32_t j = 0; j < 2; ++j) {
                const float x = fq_bf2f((a >> (16 * j)) & 0xFFFF) * inv;
                float q = (float)(int32_t)(x + (x >= 0.f ? 0.5f : -0.5f));
                q = q > 127.f ? 127.f : (q < -127.f ? -127.f : q);
                r |= fq_f2bf(q * sc) << (16 * j);
            }
            io[i] = r;
        }
    }
#elif QSA_KV_FQ == 3
    for (uint32_t i = 0; i < 128; ++i) {
        const uint32_t a = io[i];
        io[i] = fq_e4m3(a & 0xFFFF) | (fq_e4m3(a >> 16) << 16);
    }
#endif
}

// tile-row-in-face offsets: row r (0..31) of a tile, element column half (0: cols 0-15, 1: cols 16-31)
inline uint32_t row_off32(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * 1024 + (r & 15) * 64; }
inline uint32_t row_off16(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * 512 + (r & 15) * 32; }
// the same for a [tr, 32] tile (tr = 8 / 16 / 32) of esz-byte elements
inline uint32_t row_off_tr(uint32_t r, uint32_t half, uint32_t tr, uint32_t esz) {
    const uint32_t fr = tr < 16 ? tr : 16;
    return ((r >> 4) * 2 + half) * fr * 16 * esz + (r & 15) * 16 * esz;
}

}  // namespace qsa
