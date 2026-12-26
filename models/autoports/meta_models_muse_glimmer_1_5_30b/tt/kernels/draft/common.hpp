// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Drafter program (DRAFT.md): L1 layout, sync words, positions. tt/draft.py builds the descriptors from the same numbers.
// Defines from the host: ROWS, LAYERS, HALVES (of the last layer: 1 attention only, 3 both), STAGE_A, STAGE_B, HEAD, CHIP, SYNC, POSV, PT_W, UA, UM, UH; ROW0: 16 for the second half of a lane of 32 rows,
// else 0; TAPS32: the taps are such a lane's, in DRAM (tt/decode.py).
//
// Data lie in one ARENA per core, the first CB of every core (same base everywhere), and are addressed by tile index: its pointers never
// move. What has arrived is counted by token CBs. A second or third format of the arena is another CB id over the same L1.
#pragma once
#include <cstdint>

namespace d {
constexpr uint32_t R = ROWS, STREAMS = 26, HC = 8, HT = 208, FC = 6, FT = 156, TC = 10, TT = 260;
constexpr uint32_t TB16 = R * 64, TB32 = R * 128, NAR_B = STAGE_B * (2 * LAYERS - (HALVES == 1)), NAR = STAGE_A + NAR_B;  // all-reduces per launch
// ---- CBs
constexpr uint32_t A16 = 0, F32 = 1, T16 = 2;     // the arena as R x 32 bf16 / fp32 and 32 x 32 bf16 tiles
constexpr uint32_t KV = 4;                        // SDPA cores: 20 K, V blocks of 32 bfp8 tiles (slot())
constexpr uint32_t P8 = 5;                        // stream cores: 4 bfp8 16 x 32 tiles, context k or v
constexpr uint32_t E4 = 6;                        // stream cores: 16 bfp4 tiles: channel group -> its 16 channels, for side 0 and side 1
constexpr uint32_t O16 = 7, O32 = 13;             // owners: the arena as 16 x 32 bf16 / fp32 tiles
constexpr uint32_t T_ACT = 8, T_EV = 9, T_OUT = 10, T_IN = 11, T_KV = 12, T_FREE = 14;  // tokens: activations landed; events to / from compute; pack -> unpack; blocks of a layer landed, done with
constexpr uint32_t SUM = 15, INV_OUT = 17;        // root
constexpr uint32_t RING = 18, WA = 19, WM = 20, WH = 25;
// ---- arena, in units of TB16 (byte offset = value * TB16)
constexpr uint32_t ACT_H = 0, ACT_F = 208;        // strips and the collector: hidden 208 (taps 260), gated FFN 156 / attention output 32 / logits
constexpr uint32_t Q = 364, INV = 396, LAND = 400, HUBIN = 400;  // every core: queries [8 heads][4]; 2 x fp32 1 / rms; [2][4 chips][8]; hubs [2][13][8]
constexpr uint32_t X = 464, Y = 480, HN = 498, DK = 508, G = 510, S = 534, SQ = 546, M1 = 548, MX = 550, KG = 568, B = 576;
constexpr uint32_t ROPE = 320;                    // strips: the context's cos x 2, sin x 2, fp32, in ACT_F before its first use (other cores of the strips get it too)
// X 8 fp32 | Y pad, 8 fp32 | HN pad, 8 bf16 (+ 1) | DK 2 bf16 | G 12 fp32 | S 12 bf16 | SQ, M1 1 fp32 | MX 2 fp32 | KG 4 fp32
constexpr uint32_t B_BYTES = 2 * 8 * 2048;        // B: [2][8] 32 x 32 bf16 tiles
constexpr uint32_t YT = Y / 2 + 1, HT0 = HN + 1;  // first Y tile (fp32 index), first HN tile (bf16 index)
constexpr uint32_t B0 = B * TB16 / 2048;       // first B tile
// rows of a B tile: base kernels [conv][side][tap], gains of the two pre norms, hidden_norm (layer 0), final norm / the target's (last layer)
constexpr uint32_t ROW_GAIN = 8, ROW_C = 10, ROW_OUT = 11, NSEL = 12;
// prep core of q head h
constexpr uint32_t P_Q = 0, P_K = 4, P_ROPE = 8, P_E = 16, P_GM = 17, P_Z = 18, P_OUT = 20, P_SLOT = 24, P_GAIN = 152;  // slots: [25][5]; gains fp32 [5][q 4, k 4]
constexpr uint32_t P_V32 = 240, P_K32 = P_V32 + 4 * 2048 / TB16;  // 4 x 32 x 32 bf16 tiles each
constexpr uint32_t NS = 24;                       // SDPA cores per KV head
// SDPA core (may lie in the strips: the first 400 units are not its own)
constexpr uint32_t S_CTX = 400, S_MASK = 424, S_E = 448, S_OUT = 472;  // [5 layers][k, v][4 bfp8 tiles] | [MAXB][4] | [MAXB][4] | [4 heads][5]
constexpr uint32_t KVB = 34816, BLOCK = 128, WINDOW = 2048, P8B = ROWS * 34, SDPA_T = 64;
constexpr uint32_t SPAN = (WINDOW - 1 + BLOCK - 2) / BLOCK + 1;      // most blocks a group's context touches
constexpr uint32_t KV_SLOTS = 20, GROUPS = 8, MAXB = 6, DEEP = 3;  // with more than 4 groups: groups, blocks of a layer on a core, layers held at once
static_assert(SPAN <= NS && (GROUPS * SPAN + NS - 1) / NS <= MAXB && DEEP * MAXB <= KV_SLOTS && 5 * 4 <= KV_SLOTS);
// rope core
constexpr uint32_t R_TAB = 0, R_OUT = 32, R_TMP = 48;  // [2 sets][8] fp32: cos A x 2, sin A x 2, cos B x 2, sin B x 2 | [2][4] fp32 | rows
// row owner (bytes): [8 blocks][26 streams][16] row maxima | its row of the selector projection, 8 fp32 tiles | the four chips' lists |
// own list | candidates of the row before | values | codebook rows [16 predecessors, 16 successors][256] | tiles of them | P * g | U, scores
constexpr uint32_t OWN_MX = 0, OWN_G = 16384, OWN_LISTS = 32768, OWN_LIST = 33280, OWN_PREV = 33408, OWN_OUT = 33536, OWN_VAL = 34816, LIST_B = 128;
constexpr uint32_t OWN_ROWS = 40960, OWN_T = 57344, OWN_PG = 73728, OWN_U = 81920, OWN_S = 83968;

// ---- sync words (16 B each), one L1 tensor at the same address on every core; counters only grow. Programs may share the tensor (stages
// A + B or B alone, 8 or 16 rows) and be launched in any order: what they have counted follows from two numbers every RISC keeps, its
// launches and those among them that ran stage A. So every RISC of every core of a program must call launch() once, idle owners too.
constexpr uint32_t F_ACT = 0;     // collector: + stream: slices handed over
constexpr uint32_t F_OUT = 26;    // collector: + head: attention output delivered
constexpr uint32_t F_COL = 34;    // strips: slices landed
constexpr uint32_t F_COLO = 35;   // strips: attention outputs landed
constexpr uint32_t F_INV = 36;    // strips: 1 / rms landed
constexpr uint32_t F_LAND = 37;   // streams: + chip
constexpr uint32_t F_READY = 41;  // hubs
constexpr uint32_t F_PROD = 42;   // hubs: + producer
constexpr uint32_t F_QK = 56;     // prep: + stream
constexpr uint32_t F_Q = 80;      // collector: + head: queries delivered
constexpr uint32_t F_R = 88;      // prep: + SDPA core
constexpr uint32_t F_ROPE = 112;  // strips (context positions), prep cores (block positions)
constexpr uint32_t F_CTX = 113;   // SDPA: + 2 * layer + (k, v)
constexpr uint32_t F_POS = 123;   // inputs landed
constexpr uint32_t F_SEEN = 124;  // + RISC: launches, launches with stage A
constexpr uint32_t F_BASE = 129;  // arena base, for tests
constexpr uint32_t F_MX = 130;    // owners: + stream: blocks of maxima
constexpr uint32_t F_GP = 156;    // owners: + stream (8)
constexpr uint32_t F_LIST = 164;  // hub 0: + row: this chip's candidates; owners: F_LIST: the four chips' lists, F_LIST + 1: the row before's
constexpr uint32_t F_PEER = 180;  // hub 0: + chip
constexpr uint32_t F_NEXT = 184;  // walk core: + row
constexpr uint32_t F_QALL = 212;  // every core: queries of all heads landed
constexpr uint32_t F_TMP = 200;   // + RISC slot: sources of flags
constexpr uint32_t F_PAGE = 213;  // SDPA: + block (MAXB): its page in the cache, from BRISC to NCRISC
constexpr uint32_t INPUTS = 3584; // byte offset: verified positions, next positions, tokens, leaders, starts: 16 words each
constexpr uint32_t MARKS = 3904;  // byte offset: 3 x 64 words, in test builds (MARKED) only

#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t RISC = 0;
#elif defined(COMPILE_FOR_NCRISC)
constexpr uint32_t RISC = 1;
#else
constexpr uint32_t RISC = 2 + COMPILE_FOR_TRISC;
#endif
inline volatile uint32_t* raw(uint32_t i) { return reinterpret_cast<volatile uint32_t*>(SYNC + 16 * i); }
// number of this launch, from 1; every RISC of the program calls it once
inline uint32_t with_a = 0;  // launches with stage A before this one
inline uint32_t launch() {
    asm volatile("fence");
    volatile uint32_t* seen = raw(F_SEEN + RISC);
    const uint32_t n = seen[0] + 1;
    seen[0] = n;
    with_a = seen[1];
    seen[1] = with_a + STAGE_A;
    return n;
}
// a counter's value before launch n: `b` per launch from stage B, `a` more from stage A
inline uint32_t counted(uint32_t n, uint32_t b, uint32_t a) { return (n - 1) * b + with_a * a; }
inline int32_t input(uint32_t k, uint32_t r) { return reinterpret_cast<volatile int32_t*>(SYNC + INPUTS)[16 * k + r]; }
inline int32_t vpos(uint32_t r) { return input(0, r); }
inline int32_t npos(uint32_t r) { return input(1, r); }
inline uint32_t token_of(uint32_t r) { return input(2, r); }
inline uint32_t leader(uint32_t r) { return input(3, r); }
inline uint32_t starts(uint32_t r) { return input(4, r); }
inline bool is_leader(uint32_t r) { return leader(r) == r; }
inline bool crowded = false;  // more than 4 groups, idle ones included, led by rows q * R / GROUPS
inline void look() {
    uint32_t n = 0;
    for (uint32_t r = 0; r < R; ++r) {
        n += is_leader(r);
    }
    crowded = n > 4;
}
inline void await_inputs(uint32_t n) {
    while (static_cast<int32_t>(*raw(F_POS) - n) < 0) {
        asm volatile("fence");
    }
    asm volatile("fence");
    look();
}
// context of the group led by row g: positions [from, to), blocks lo .. lo + n - 1
struct Ctx {
    uint32_t from, to, lo, n;
};
inline Ctx context(uint32_t g) {
    const int32_t a = npos(g);
    if (!is_leader(g) || a <= 0 || (crowded && g * GROUPS % R)) {
        return {0, 0, 0, 0};
    }
    uint32_t from = a > static_cast<int32_t>(WINDOW) - 1 ? a - (WINDOW - 1) : 0;
    from = starts(g) > from ? starts(g) : from;
    if (from >= static_cast<uint32_t>(a)) {
        return {0, 0, 0, 0};
    }
    return {from, static_cast<uint32_t>(a), from / BLOCK, (a - 1) / BLOCK - from / BLOCK + 1};
}
// Block j of group g is on SDPA core (j + turn(c, g)) % NS of each KV head: at most one block of a group on a core. More than 4 groups lie
// end to end, SPAN places each, so that no core gets more than MAXB, wherever the contexts are.
inline uint32_t turn(const Ctx& c, uint32_t g) { return crowded ? (g * GROUPS / R * SPAN + NS - c.lo % NS) % NS : g * NS / R; }
inline uint32_t sdpa_of(const Ctx& c, uint32_t g, uint32_t j) { return (j + turn(c, g)) % NS; }
// where block b of a core's blocks of layer l is in KV: all 5 layers at once, or with more than 4 groups DEEP of them (sdpa_b.cpp)
inline uint32_t slot(uint32_t l, uint32_t b) { return crowded ? l % DEEP * MAXB + b : 4 * l + b; }
// the block of group g on core i, or -1
inline int32_t block_on(const Ctx& c, uint32_t g, uint32_t i) {
    if (!c.n) {
        return -1;
    }
    const uint32_t o = (i + 2 * NS - turn(c, g) - c.lo % NS) % NS;
    return o < c.n ? static_cast<int32_t>(c.lo + o) : -1;
}
inline uint32_t blocks_on(uint32_t i) {
    uint32_t n = 0;
    for (uint32_t g = 0; g < R; ++g) {
        if (is_leader(g)) {
            n += block_on(context(g), g, i) >= 0;
        }
    }
    return n;
}
// verified row r is stored: below its group's next anchor and inside its context
inline bool stored(uint32_t r) {
    const Ctx c = context(leader(r));
    return vpos(r) >= 0 && c.n && static_cast<uint32_t>(vpos(r)) < c.to && static_cast<uint32_t>(vpos(r)) >= c.from;
}

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SYNC + 16 * i); }
FORCE_INLINE volatile tt_l1_ptr uint32_t* at(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
FORCE_INLINE bool reached(uint32_t w, uint32_t v) { return static_cast<int32_t>(*word(w) - v) >= 0; }
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    do {
        invalidate_l1_cache();
    } while (!reached(w, v));
}
FORCE_INLINE uint32_t addr(uint32_t unit) { return get_write_ptr(A16) + unit * TB16; }
FORCE_INLINE void push(uint32_t t, uint32_t n = 1) { cb_push_back(t, n); }
FORCE_INLINE void take(uint32_t t, uint32_t n = 1) {
    cb_wait_front(t, n);
    cb_pop_front(t, n);
}
// flag word w on core (x, y) = v, after everything written before on the same path; src: a word of my own nobody else writes
FORCE_INLINE void flag(uint32_t x, uint32_t y, uint32_t w, uint32_t v) {
    volatile tt_l1_ptr uint32_t* s = word(F_TMP + RISC);
    noc_async_writes_flushed();
    *s = v;
    noc_async_write(reinterpret_cast<uint32_t>(s), get_noc_addr(x, y, SYNC + 16 * w), 4);
    noc_async_writes_flushed();
}
constexpr uint32_t MARK0 = RISC * 64;
FORCE_INLINE void mark(uint32_t i) {
    if constexpr (MARKED) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SYNC + MARKS)[MARK0 + i] = static_cast<uint32_t>(get_timestamp());
    }
}
#endif
}  // namespace d
