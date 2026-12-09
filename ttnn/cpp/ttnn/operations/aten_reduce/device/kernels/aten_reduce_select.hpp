// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce: the SFPU block operations of the index_carrying_select regime (Refinement 4: amax, amin, max, min,
// argmax, argmin). Compute kernel only (TRISC_MATH). Each body runs ONCE per call under
// _llk_math_eltwise_unary_sfpu_params_(..., dst 0, VectorMode::RC_custom) and addresses four fixed DEST tiles:
//
//   KEY  (tile 0): the running ORDER KEY of every lane (below).
//   IDX  (tile 1): the running index of every lane, int32 (stream: the winning tile's index base; after
//                  add_lane_offsets: the element's index along the reduced dims).
//   NEW  (tile 2): the incoming tile: x's float32 tile (fold_tile) or a member's key tile (merge_tile); scratch
//                  during the collapses.
//   NIDX (tile 3): a member's index tile (merge_tile); scratch during the collapses.
//
// ORDER KEY: x's float32 bits made canonical, compared as SIGN-MAGNITUDE integers by Blackhole's SFPGT (one native,
// full-range compare; sign-magnitude order is float order):
//   every NaN -> 0x7FFFFFFF (above +inf: NaN wins; NaN vs NaN ties), -0.0 -> +0.0 (they tie, as in torch),
//   min ops use the bits of -x (argmin(x) = argmax(-x)).
//   IDENTITY = 0xFFFFFFFF (sign-magnitude -(2^31 - 1), below -inf): x's tile padding along a reduced dim (masked in
//   compute, by selection: the padding may hold NaN) and the lanes a group member's partial does not cover. It loses
//   every comparison, ties included. In transit to the root (a member's partial tile) keys travel as ~key, so the
//   writer's zero-filled staging tile reads as the identity.
// Selection: the stream runs in increasing index order, so a tile's lane wins iff its key is STRICTLY larger (ties
// keep the earlier index; the first NaN stays). Across lanes (the within-tile collapses) a pair wins iff its key is
// larger, or equal with a smaller index. Values leave as float bits (keys_to_values): exact, except -0.0 -> +0.0 and
// NaN payloads -> one quiet NaN (torch's check: NaN matches NaN, -0.0 equals +0.0); the identity leaves as +0.0.
//
// INT KEYS (Refinement 7, an int32 x; CT INT_KEYS): the key of an int32 v (v = x, or ~x for min ops: ~ reverses int32
// order bijectively) is v for v >= 0 and v ^ 0x7FFFFFFF for v < 0 (negatives flip their low 31 bits), an
// order-preserving map onto sign-magnitude keys in which only x = -1 (key 0x80000000, sign-magnitude -0) and x = 0 (+0)
// tie under SFPGT; key_gt breaks that one tie (+0 above -0) with two exact equality tests. Every bit pattern is then a
// real key, so the identity 0xFFFFFFFF (the key of INT_MIN for max, of INT_MAX for min) ties with one real value. That
// tie is harmless inside a stream and its collapses (a padded lane's index is larger than the first real element's),
// but a group root seeded by a member that does not cover a lane would keep that member's index: so with indices a
// member's IDX travels as ~IDX (the zero-filled staging decodes to the marker -1) and the root lets an equal key
// replace a marker. The identity never leaves as a value: the writer zeroes every output padding lane
// (zero_root_padding).
//
// Compiler notes (this SFPI): integer ordering compares (vInt / vUInt <, >) are lowered as "nearby" (subtract, test
// the sign: wrong when the operands differ by >= 2^31; sfpi_funcs.h: "always presumed (that's a bug)"), so key order
// uses the sign-magnitude SFPGT and only small integers (indices, lane ids, thresholds) use vInt compares; a chain of
// v_if blocks that conditionally reassign the same register was miscompiled (later blocks dropped), so every v_if
// body below only issues predicated DEST stores (each value is (re)loaded unconditionally); and || / && of vector
// conditions (an internal compiler error) are written as nested v_ifs.
//
// DEST geometry (fp32 DEST, sfpi units): a tile is 32 vectors; face f (0 TL, 1 TR, 2 BL, 3 BR) starts at 8 f; inside
// it vector 2 b + p holds rows 4 b .. 4 b + 3 x columns of parity p. Lane element e (vConstTileId = 2 e) is row
// 4 b + e / 8 and column 2 (e % 8) + p of its face. Hence for vector i of a tile:
//   row = 16 (i >> 4) + 4 ((i >> 1) & 3) + (vConstTileId >> 4),  col = 16 ((i >> 3) & 1) + (i & 1) + (vConstTileId &
//   14).

#pragma once

#include <cstdint>
#include <utility>

#ifdef TRISC_MATH
#include "sfpi.h"

namespace aten_reduce_select {

using sfpi::DataLayout;
using sfpi::dst_reg;
using sfpi::vConstTileId;
using sfpi::vInt;

constexpr int TILE_V = 32;  // sfpi vectors per DEST tile
constexpr int KEY = 0 * TILE_V;
constexpr int IDX = 1 * TILE_V;
constexpr int NEW = 2 * TILE_V;
constexpr int NIDX = 3 * TILE_V;
constexpr int SIGN = static_cast<int>(0x80000000u);
constexpr int INF_BITS = 0x7F800000;
constexpr int NAN_KEY = 0x7FFFFFFF;
constexpr int IDENTITY = -1;          // 0xFFFFFFFF
constexpr int NO_INDEX = 0x7FFFFFFF;  // R8 point gather: an uncovered lane's index (loses every tie)

#define ARS_LD(addr) vInt(dst_reg[(addr)].mode<DataLayout::I32>())
#define ARS_ST(addr, v) (dst_reg[(addr)].mode<DataLayout::I32>() = (v))
// v_if condition: key a > key b, the native full-range sign-magnitude compare (SFPGT).
#define ARS_KEY_GT(a, b) sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>((a), (b))

// Advance the SFPU dest base by N vectors (one TTINCRWC encodes at most 3).
template <int N>
sfpi_inline void advance_rows() {
    if constexpr (N > 3) {
        dst_reg += 3;
        advance_rows<N - 3>();
    } else if constexpr (N > 0) {
        dst_reg += N;
    }
}

template <int N>
sfpi_inline vInt rotate_right(vInt v) {
#pragma GCC unroll 4
    for (int s = 0; s < N; ++s) {
        v = vInt(sfpi::subvec_shflror1(v));
    }
    return v;
}

// The order key of the float32 (int32: INT_KEYS) lanes at row A, written back to row A (in place).
template <bool IS_MIN, bool INT_KEYS, int A>
sfpi_inline void canonicalize_key() {
    vInt b = ARS_LD(A);
    if constexpr (INT_KEYS) {
        if constexpr (IS_MIN) {
            b = ~b;  // reverses int32 order, bijective
            ARS_ST(A, b);
        }
        v_if(b < 0) { ARS_ST(A, b ^ 0x7FFFFFFF); }  // a sign test (compare with 0: exact)
        v_endif;
        return;
    }
    if constexpr (IS_MIN) {
        b = b ^ SIGN;  // -x, bit-exact (NaN stays NaN)
        ARS_ST(A, b);
    }
    const vInt mag = b & 0x7FFFFFFF;
    v_if(mag > INF_BITS) { ARS_ST(A, vInt(NAN_KEY)); }  // every NaN (both operands < 2^31: the compare is exact)
    v_endif;
    v_if(b == SIGN) { ARS_ST(A, vInt(0)); }  // -0.0 -> +0.0
    v_endif;
}

// store() on the lanes where key b > key a. INT_KEYS: also where b = +0 and a = -0 (x = 0 against x = -1, a tie
// under sign-magnitude SFPGT); equality tests on vInt are exact.
template <bool INT_KEYS, typename Store>
sfpi_inline void if_key_gt(const vInt b, const vInt a, Store store) {
    v_if(ARS_KEY_GT(b, a)) { store(); }
    v_endif;
    if constexpr (INT_KEYS) {
        v_if(b == 0) {
            v_if(a == SIGN) { store(); }
            v_endif;
        }
        v_endif;
    }
}

// Rows (KA, IA) <- the larger of (KA, IA) and (KB, IB): larger key, or (WITH_IDX) equal key and smaller index.
template <bool WITH_IDX, bool INT_KEYS, int KA, int IA, int KB, int IB>
sfpi_inline void pick() {
    const vInt ka = ARS_LD(KA);
    const vInt kb = ARS_LD(KB);
    if constexpr (WITH_IDX) {
        const vInt xa = ARS_LD(IA);
        const vInt xb = ARS_LD(IB);
        v_if(kb == ka) {
            v_if(xb < xa) { ARS_ST(IA, xb); }
            v_endif;
        }
        v_endif;
        if_key_gt<INT_KEYS>(kb, ka, [&]() {
            ARS_ST(KA, kb);
            ARS_ST(IA, xb);
        });
    } else {
        if_key_gt<INT_KEYS>(kb, ka, [&]() { ARS_ST(KA, kb); });
    }
}

// fold_tile: KEY / IDX <- select(KEY / IDX, key(NEW) with index `base`), lane by lane. FIRST seeds them.
// MASK_COLS: tile columns >= col_cut are x's padding (the last W tile of a reduced, non-aligned W); MASK_ROWS: tile
// rows >= row_cut (the last H tile of a reduced H). Their keys become the identity, by selection.
// (A row_packed page is not folded here: see walk_page below.)
template <bool IS_MIN, bool INT_KEYS, bool WITH_IDX, bool FIRST, bool MASK_COLS, bool MASK_ROWS>
inline void fold_tile(const uint32_t base, const int col_cut, const int row_cut) {
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        canonicalize_key<IS_MIN, INT_KEYS, NEW>();
        if constexpr (MASK_COLS) {
            const int thr = col_cut - 16 * ((i >> 3) & 1) - (i & 1);
            v_if((vConstTileId & 14) >= thr) { ARS_ST(NEW, vInt(IDENTITY)); }
            v_endif;
        }
        if constexpr (MASK_ROWS) {
            const int thr = row_cut - 16 * (i >> 4) - 4 * ((i >> 1) & 3);
            v_if((vConstTileId >> 4) >= thr) { ARS_ST(NEW, vInt(IDENTITY)); }
            v_endif;
        }
        const vInt kn = ARS_LD(NEW);
        if constexpr (FIRST) {
            ARS_ST(KEY, kn);
            if constexpr (WITH_IDX) {
                ARS_ST(IDX, vInt(static_cast<int>(base)));
            }
        } else {
            const vInt kc = ARS_LD(KEY);
            if_key_gt<INT_KEYS>(kn, kc, [&]() {
                ARS_ST(KEY, kn);
                if constexpr (WITH_IDX) {
                    ARS_ST(IDX, vInt(static_cast<int>(base)));
                }
            });
        }
        dst_reg++;
    }
}

// keys_in_transit: KEY <- ~KEY (a group member's partial: the identity travels as 0, so the writer's zero-filled
// staging tile reads as the identity on the root). IDX_TOO (INT_KEYS with indices): IDX <- ~IDX as well (an uncovered
// lane then decodes to the marker -1 on the root).
template <bool IDX_TOO>
inline void keys_in_transit() {
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        ARS_ST(KEY, ~ARS_LD(KEY));
        if constexpr (IDX_TOO) {
            ARS_ST(IDX, ~ARS_LD(IDX));
        }
        dst_reg++;
    }
}

// merge_tile (group root): KEY / IDX <- select(KEY / IDX, ~NEW / NIDX), lane by lane, NEW / NIDX a member's collapsed
// partial (keys in transit, final indices). Members arrive in member order = stream order, so a strictly larger key
// wins (equal keys keep the earlier member's, smaller, index).
// INT_KEYS with indices: NIDX travels as ~index (decoded here; an uncovered lane decodes to the marker -1), and an
// equal key replaces a marker (the identity ties with one real int32 key).
template <bool WITH_IDX, bool INT_KEYS, bool FIRST>
inline void merge_tile() {
    constexpr bool MARKERS = INT_KEYS && WITH_IDX;
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        const vInt kn = ~ARS_LD(NEW);
        if constexpr (MARKERS) {
            ARS_ST(NIDX, ~ARS_LD(NIDX));
        }
        if constexpr (FIRST) {
            ARS_ST(KEY, kn);
            if constexpr (WITH_IDX) {
                ARS_ST(IDX, ARS_LD(NIDX));
            }
        } else {
            const vInt kc = ARS_LD(KEY);
            if_key_gt<INT_KEYS>(kn, kc, [&]() {
                ARS_ST(KEY, kn);
                if constexpr (WITH_IDX) {
                    ARS_ST(IDX, ARS_LD(NIDX));
                }
            });
            if constexpr (MARKERS) {
                v_if(kn == kc) {
                    v_if(ARS_LD(IDX) == -1) { ARS_ST(IDX, ARS_LD(NIDX)); }
                    v_endif;
                }
                v_endif;
            }
        }
        dst_reg++;
    }
}

// add_lane_offsets: IDX (the winning tile's index base, per lane) += the lane's own offset row * s_h + col * s_w along
// the reduced dims (s_h, s_w: the index strides of x's H / W inside the reduced dims, 0 when kept; s_w is 0 or 1).
inline void add_lane_offsets(const uint32_t s_h, const uint32_t s_w) {
    // the lane's row-in-band * s_h, built in a scratch row of NEW (free here) by predicated stores
    const vInt row_q = vConstTileId >> 4;
    ARS_ST(NEW, vInt(0));
    v_if(row_q == 1) { ARS_ST(NEW, vInt(static_cast<int>(s_h))); }
    v_endif;
    v_if(row_q == 2) { ARS_ST(NEW, vInt(static_cast<int>(2 * s_h))); }
    v_endif;
    v_if(row_q == 3) { ARS_ST(NEW, vInt(static_cast<int>(3 * s_h))); }
    v_endif;
    vInt lane = ARS_LD(NEW);
    if (s_w != 0) {
        lane = lane + (vConstTileId & 14);
    }
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        const int fixed =
            static_cast<int>((16 * (i >> 4) + 4 * ((i >> 1) & 3)) * s_h + (16 * ((i >> 3) & 1) + (i & 1)) * s_w);
        ARS_ST(IDX, ARS_LD(IDX) + lane + fixed);
        dst_reg++;
    }
}

// Rows (KEY + 0, IDX + 0) <- the pick of themselves and their copy rotated right by S columns (within each row's 8
// columns), staged through scratch rows of NEW / NIDX.
template <bool WITH_IDX, bool INT_KEYS, int S>
sfpi_inline void butterfly_step() {
    ARS_ST(NEW, rotate_right<S>(ARS_LD(KEY)));
    if constexpr (WITH_IDX) {
        ARS_ST(NIDX, rotate_right<S>(ARS_LD(IDX)));
    }
    pick<WITH_IDX, INT_KEYS, KEY, IDX, NEW, NIDX>();
}

// collapse_rows (ROW: W reduced): every row's 32 lanes -> one (key, index), written to every column of the row's
// even-parity vector in the left face of its face pair (so column 0 holds it).
template <bool WITH_IDX, bool INT_KEYS>
inline void collapse_rows() {
#pragma GCC unroll 0
    for (int fp = 0; fp < 2; ++fp) {
#pragma GCC unroll 0
        for (int b = 0; b < 4; ++b) {
            // base: face 2 fp, band b, even parity. +1: odd parity; +8 / +9: the right face.
            pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 1, IDX + 1>();
            pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 8, IDX + 8>();
            pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 9, IDX + 9>();
            // butterfly over the 8 columns of the vector: every column ends with the row's pick
            butterfly_step<WITH_IDX, INT_KEYS, 4>();
            butterfly_step<WITH_IDX, INT_KEYS, 2>();
            butterfly_step<WITH_IDX, INT_KEYS, 1>();
            advance_rows<2>();
        }
        advance_rows<8>();
    }
}

// collapse_col_group: the 32 rows of one column group (the base points at face fc, band 0, parity p) -> one
// (key, index) per column in rows 0..3 of that vector (so row 0 holds it). Rows of different bands / face halves are
// separate vectors (elementwise picks); the 4 rows inside a vector are its 4 sub-vectors, exchanged by one SFPTRANSP
// of 4 copies (register j then holds row j, broadcast), staged through rows 0..3 of NEW / NIDX.
// collapse_vector_rows: the 4 rows of the vector at the base (KEY / IDX) -> one (key, index) per column, in every row
// of it: one SFPTRANSP of 4 copies (register j then holds row j, broadcast), staged through rows 0..3 of NEW / NIDX.
template <bool WITH_IDX, bool INT_KEYS>
sfpi_inline void collapse_vector_rows() {
    {
        vInt a = ARS_LD(KEY);
        vInt b = a, c = a, d = a;
        vInt e = WITH_IDX ? ARS_LD(IDX) : a;
        vInt f = e, g = e, h = e;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        ARS_ST(NEW + 0, a);
        ARS_ST(NEW + 1, b);
        ARS_ST(NEW + 2, c);
        ARS_ST(NEW + 3, d);
        if constexpr (WITH_IDX) {
            ARS_ST(NIDX + 0, e);
            ARS_ST(NIDX + 1, f);
            ARS_ST(NIDX + 2, g);
            ARS_ST(NIDX + 3, h);
        }
    }
    pick<WITH_IDX, INT_KEYS, NEW + 0, NIDX + 0, NEW + 1, NIDX + 1>();
    pick<WITH_IDX, INT_KEYS, NEW + 2, NIDX + 2, NEW + 3, NIDX + 3>();
    pick<WITH_IDX, INT_KEYS, NEW + 0, NIDX + 0, NEW + 2, NIDX + 2>();
    ARS_ST(KEY, ARS_LD(NEW));
    if constexpr (WITH_IDX) {
        ARS_ST(IDX, ARS_LD(NIDX));
    }
}

template <bool WITH_IDX, bool INT_KEYS>
sfpi_inline void collapse_col_group() {
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 2, IDX + 2>();
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 4, IDX + 4>();
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 6, IDX + 6>();
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 16, IDX + 16>();
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 18, IDX + 18>();
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 20, IDX + 20>();
    pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + 22, IDX + 22>();
    collapse_vector_rows<WITH_IDX, INT_KEYS>();
}

// collapse_cols (COL: H reduced): every column's 32 rows -> row 0.
template <bool WITH_IDX, bool INT_KEYS>
inline void collapse_cols() {
#pragma GCC unroll 0
    for (int fc = 0; fc < 2; ++fc) {
        collapse_col_group<WITH_IDX, INT_KEYS>();  // parity 0
        dst_reg++;
        collapse_col_group<WITH_IDX, INT_KEYS>();  // parity 1
        advance_rows<7>();
    }
}

// collapse_first_col (SCALAR, after collapse_rows in a separate call: H and W reduced): column 0's rows -> element
// (0, 0). After collapse_rows every column of the left faces' even vectors holds its row's pick, so one column group
// (face 0, parity 0) carries all 32 row results.
template <bool WITH_IDX, bool INT_KEYS>
inline void collapse_first_col() {
    collapse_col_group<WITH_IDX, INT_KEYS>();
}

// R8: the point collapse (SCALAR) as a tree. pick is a max under one total order (larger key, then smaller index),
// so any pairing of lanes gives the same winner: first elementwise across vectors (collapse_tree_step<S> for
// S = n/2 .. 1: vectors [0, S) <- the pick of vector i and vector i + S), then inside vector 0 (collapse_vector0:
// a butterfly over each row's 8 columns, then its 4 rows). 31 + 6 picks for a whole tile, against 8 x 6 + 10 for
// collapse_rows + collapse_first_col. A padded lane (identity key) has a larger index than lane (0, 0) of its own
// tile, so with int keys (where the identity ties with INT_MIN) a tie still resolves to a real element.
template <bool WITH_IDX, bool INT_KEYS, int S>
inline void collapse_tree_step() {
#pragma GCC unroll 0
    for (int i = 0; i < S; ++i) {
        pick<WITH_IDX, INT_KEYS, KEY, IDX, KEY + S, IDX + S>();
        dst_reg++;
    }
}

template <bool WITH_IDX, bool INT_KEYS>
inline void collapse_vector0() {
    butterfly_step<WITH_IDX, INT_KEYS, 4>();
    butterfly_step<WITH_IDX, INT_KEYS, 2>();
    butterfly_step<WITH_IDX, INT_KEYS, 1>();
    collapse_vector_rows<WITH_IDX, INT_KEYS>();
}

// point_finish (R8, point gather root, after root_walk): lane (0, 0) holds the group's (key, index); KEY -> its value
// (VALUES), and every other lane of both tiles -> 0 (the output tile's padding), so the writer stores it as it is.
// Perf 2: the 31 other vectors' zero stores are unrolled (compile-time DEST addresses).
template <int... Is>
sfpi_inline void zero_vectors_after(const int t, std::integer_sequence<int, Is...>) {
    ((ARS_ST(t + 1 + Is, vInt(0))), ...);
}

template <bool IS_MIN, bool INT_KEYS, bool WITH_IDX, bool VALUES>
inline void point_finish() {
    if constexpr (VALUES) {
        const vInt k = ARS_LD(KEY);
        if constexpr (INT_KEYS) {
            v_if(k < 0) { ARS_ST(KEY, k ^ 0x7FFFFFFF); }
            v_endif;
            if constexpr (IS_MIN) {
                ARS_ST(KEY, ~ARS_LD(KEY));
            }
        } else {
            if constexpr (IS_MIN) {
                ARS_ST(KEY, k ^ SIGN);
            }
            v_if(k == IDENTITY) { ARS_ST(KEY, vInt(0)); }
            v_endif;
        }
    }
    v_if(vConstTileId != 0) {
        if constexpr (VALUES) {
            ARS_ST(KEY, vInt(0));
        }
        if constexpr (WITH_IDX) {
            ARS_ST(IDX, vInt(0));
        }
    }
    v_endif;
    if constexpr (VALUES) {
        zero_vectors_after(KEY, std::make_integer_sequence<int, TILE_V - 1>{});
    }
    if constexpr (WITH_IDX) {
        zero_vectors_after(IDX, std::make_integer_sequence<int, TILE_V - 1>{});
    }
}

// =====================================================================================================================
// Perf 2 (perf_experiments/point_gather_compute + point_gather_signal), RAW-LLK STEP 11: the row_packed unit and the
// point_gather root as lane-wise LINEAR WALKS in index order. Measured (BH p150b, device ns): bf16 max (1,32000)
// 7176-7241 -> 5606-5616 (walks) -> 5235 (+ one (key, index) chunk per member, flush + atomic); greedy argmax f32
// (1,151936) 18733 -> 17445 -> 17122; f32 max (1,32000) 7957 -> 6424 -> 6067. Helper bypassed:
// compute_kernel_lib::reduce<MAX> (no index, no first-index ties, NaN not above +inf, tf32 on its FPU path).
// The mechanism is the ORDER of the lanes: visiting the vectors of a packed page in row order (band, face half,
// parity) gives every lane position a strictly increasing element index, and so does visiting a gather tile's chunk
// heads in member order. A running (key, index) vector that a visited vector replaces where its key is STRICTLY
// larger then holds, per lane, the first extreme of its lane position: one key compare per LIVE vector (a short
// block's dead bands are never read), no index compare, no 32-vector tree; one in-vector collapse (collapse_vector0:
// larger key, then smaller index) finishes.
// Member, walk_page: band B (rows 4 B .. 4 B + 3 of the page) is the four vectors (face column half f, parity p) =
// 16 (B >> 2) + 2 (B & 3) + 8 f + p; lane e of it holds element 32 (4 B + e / 8) + 16 f + 2 (e % 8) + p of the block.
// The accumulator is KEY / IDX vector 0 (page 0 is unpacked straight into KEY: its vector 0 seeds it). Lanes at / past
// the linear cut (a short block's missing rows, x's W padding in its last row) get the identity key; only the last
// live band can hold them. Index = the block's base + the lane's offset (fused: no lane-offset pass).
// Root, root_walk: member m's 16-B chunk (key in word 0, index in word 1) is chunk m of ONE gather tile; chunk heads
// sit in the even vectors (chunk = 16 k + 4 (e / 8) + (e % 8) / 2 in vector 2 k), indices in the odd vector beside
// them (word 1 = the next column). Only the last visited vector can hold chunks >= members (masked). The in-vector
// collapse skips the rotate-by-1 butterfly step (chunk heads are the even positions), so the chunks' other lanes never
// reach lane (0, 0) and need no mask.
// -0 must still become +0: Blackhole's SFPGT (sign-magnitude) ranks +0 ABOVE -0 (measured: an argmin over +-0 picked
// the later -0 lane otherwise).
// =====================================================================================================================

// KEY / IDX vector 0 <- (kn, idx) where kn > ka (INT_KEYS: also kn = +0 over ka = -0, x = 0 over x = -1). No lambda:
// a lambda called twice is outlined, and an SFPU value cannot live in memory.
template <bool INT_KEYS, bool WITH_IDX>
sfpi_inline void take_if_gt(const vInt kn, const vInt ka, const vInt idx) {
    v_if(ARS_KEY_GT(kn, ka)) {
        ARS_ST(KEY, kn);
        if constexpr (WITH_IDX) {
            ARS_ST(IDX, idx);
        }
    }
    v_endif;
    if constexpr (INT_KEYS) {
        v_if(kn == 0) {
            v_if(ka == SIGN) {
                ARS_ST(KEY, kn);
                if constexpr (WITH_IDX) {
                    ARS_ST(IDX, idx);
                }
            }
            v_endif;
        }
        v_endif;
    }
}

// canonicalize_key of row A with its constants held in registers across the walk (0x7FFFFFFF, +inf, the sign bit).
template <bool IS_MIN, bool INT_KEYS, int A>
sfpi_inline void canonicalize_key_reg(const vInt c7f, const vInt cinf, const vInt csign) {
    vInt b = ARS_LD(A);
    if constexpr (INT_KEYS) {
        if constexpr (IS_MIN) {
            b = ~b;
            ARS_ST(A, b);
        }
        v_if(b < 0) { ARS_ST(A, b ^ c7f); }
        v_endif;
        return;
    }
    if constexpr (IS_MIN) {
        b = b ^ csign;
        ARS_ST(A, b);
    }
    v_if((b & c7f) > cinf) { ARS_ST(A, c7f); }  // both operands in [0, 2^31): the nearby compare is exact
    v_endif;
    v_if(b == csign) { ARS_ST(A, vInt(0)); }  // -0.0 -> +0.0
    v_endif;
}

// One vector V of the page in tile SRC: canonical key in place, the cut, then the seed (page 0 vector 0) or the fold
// into the accumulator (KEY / IDX vector 0).
template <bool IS_MIN, bool INT_KEYS, bool WITH_IDX, int SRC, int V, bool SEED>
sfpi_inline void walk_vector(
    const vInt idx, const vInt cutv, const bool masked, const vInt c7f, const vInt cinf, const vInt csign) {
    canonicalize_key_reg<IS_MIN, INT_KEYS, SRC + V>(c7f, cinf, csign);
    if (masked) {
        v_if(idx >= cutv) { ARS_ST(SRC + V, vInt(IDENTITY)); }
        v_endif;
    }
    if constexpr (SEED) {
        if constexpr (WITH_IDX) {
            ARS_ST(IDX, idx);
        }
    } else {
        const vInt kn = ARS_LD(SRC + V);
        const vInt ka = ARS_LD(KEY);
        take_if_gt<INT_KEYS, WITH_IDX>(kn, ka, idx);
    }
}

template <bool IS_MIN, bool INT_KEYS, bool WITH_IDX, int SRC, bool FIRST, int B>
sfpi_inline void walk_bands(
    const vInt linb, const vInt cutv, const int cut, const int nb, const vInt c7f, const vInt cinf, const vInt csign) {
    if constexpr (B < 8) {
        if (B < nb) {
            constexpr int V = 16 * (B >> 2) + 2 * (B & 3);
            const bool masked = 128 * (B + 1) > cut;
            walk_vector<IS_MIN, INT_KEYS, WITH_IDX, SRC, V, FIRST && B == 0>(linb, cutv, masked, c7f, cinf, csign);
            walk_vector<IS_MIN, INT_KEYS, WITH_IDX, SRC, V + 1, false>(linb + 1, cutv, masked, c7f, cinf, csign);
            walk_vector<IS_MIN, INT_KEYS, WITH_IDX, SRC, V + 8, false>(linb + 16, cutv, masked, c7f, cinf, csign);
            walk_vector<IS_MIN, INT_KEYS, WITH_IDX, SRC, V + 9, false>(linb + 17, cutv, masked, c7f, cinf, csign);
            walk_bands<IS_MIN, INT_KEYS, WITH_IDX, SRC, FIRST, B + 1>(linb + 128, cutv, cut, nb, c7f, cinf, csign);
        }
    }
}

// walk_page: FIRST = page 0 of the unit (unpacked into KEY: its vector 0 seeds the accumulator), else a later page
// (unpacked into NEW). base: the block's first stream tile's index base; cut: lanes >= cut are not x's; nb: the live
// bands, ceil(rows / 4).
template <bool IS_MIN, bool INT_KEYS, bool WITH_IDX, bool FIRST>
inline void walk_page(const uint32_t base, const int cut, const int nb) {
    const vInt lane = ((vConstTileId >> 4) << 5) + (vConstTileId & 14);
    const vInt basev = vInt(static_cast<int>(base));
    const vInt linb = lane + basev;
    const vInt cutv = basev + vInt(cut);
    const vInt c7f = vInt(0x7FFFFFFF);
    const vInt cinf = vInt(INF_BITS);
    const vInt csign = vInt(SIGN);
    walk_bands<IS_MIN, INT_KEYS, WITH_IDX, FIRST ? KEY : NEW, FIRST, 0>(linb, cutv, cut, nb, c7f, cinf, csign);
}

template <bool WITH_IDX, bool INT_KEYS, int K>
sfpi_inline void root_walk_k(const vInt chunk, const int members) {
    if constexpr (K < 16) {
        if (16 * K < members) {
            constexpr int V = 2 * K;
            if constexpr (K == 0 && WITH_IDX) {
                ARS_ST(IDX, ARS_LD(KEY + 1));  // the seed's indices (chunk word 1)
            }
            if (16 * (K + 1) > members) {  // the last visited vector: chunks >= members are stale L1
                v_if(chunk >= members - 16 * K) {
                    ARS_ST(KEY + V, vInt(IDENTITY));
                    if constexpr (K == 0 && WITH_IDX) {
                        ARS_ST(IDX, vInt(NO_INDEX));  // the seed's uncovered lanes lose every tie
                    }
                }
                v_endif;
            }
            if constexpr (K > 0) {
                const vInt kn = ARS_LD(KEY + V);
                const vInt ka = ARS_LD(KEY);
                const vInt xn = WITH_IDX ? ARS_LD(KEY + V + 1) : kn;
                take_if_gt<INT_KEYS, WITH_IDX>(kn, ka, xn);
            }
            root_walk_k<WITH_IDX, INT_KEYS, K + 1>(chunk, members);
        }
    }
}

// root_walk: the members' chunks (ONE gather tile in KEY) -> KEY / IDX vector 0 (per lane position), then the
// in-vector collapse over the chunk heads (rotate 4, 2: the even positions; then the 4 rows).
template <bool WITH_IDX, bool INT_KEYS>
inline void root_walk(const uint32_t members) {
    const vInt chunk = ((vConstTileId >> 4) << 2) + ((vConstTileId & 12) >> 2);
    root_walk_k<WITH_IDX, INT_KEYS, 0>(chunk, static_cast<int>(members));
    butterfly_step<WITH_IDX, INT_KEYS, 4>();
    butterfly_step<WITH_IDX, INT_KEYS, 2>();
    collapse_vector_rows<WITH_IDX, INT_KEYS>();
}

// keys_to_values: KEY's order keys -> float32 bits (the identity -> +0.0). INT_KEYS: -> int32 (the inverse map; the
// identity is a real key there, so it is not special-cased: every lane it can reach is output padding, which the
// writer zeroes).
template <bool IS_MIN, bool INT_KEYS>
inline void keys_to_values() {
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        const vInt k = ARS_LD(KEY);
        if constexpr (INT_KEYS) {
            v_if(k < 0) { ARS_ST(KEY, k ^ 0x7FFFFFFF); }
            v_endif;
            if constexpr (IS_MIN) {
                ARS_ST(KEY, ~ARS_LD(KEY));
            }
            dst_reg++;
            continue;
        }
        if constexpr (IS_MIN) {
            ARS_ST(KEY, k ^ SIGN);
        }
        v_if(k == IDENTITY) { ARS_ST(KEY, vInt(0)); }  // padding / uncovered lanes
        v_endif;
        dst_reg++;
    }
}

#undef ARS_LD
#undef ARS_ST
#undef ARS_KEY_GT

}  // namespace aten_reduce_select
#endif  // TRISC_MATH
