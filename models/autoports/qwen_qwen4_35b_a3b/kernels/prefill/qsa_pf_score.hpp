// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill indexer scores (tt/qsa_prefill.py): for the sparse query tile-rows of a chunk, the fp32 score rows
//   s[q, g] = sum_h relu(q_idx[q, h, :] . kc[g, :]) / sqrt(128)  (HiFi4, fp32 DST), written ROW_MAJOR [n, Gp] fp32.
// One program on NC cores; tile-row k of the chunk (rows 32 k .. 32 k + 31) goes to core k % NC when it is sparse.
// BRISC: q_idx tiles (16 per tile-row, fp32, from [1, 4, Sp, 128] TILE) -> CB_Q; compressed-key tiles straight from the
//        paged kc cache (tile row j of the user = cache tile row bt[j]) -> CB_KC.
// TRISC: per group tile j: 4 heads x 4 K-tiles matmuls into DST 0..3, relu, head sum, * 1/sqrt(128) -> CB_SC.
// NCRISC: score tile -> 64 face-row segments of 64 B into the ROW_MAJOR score rows.
// Shared runtime args (all RISCs): me, NC, nrow_tiles (chunk tile-rows), c0 (chunk's first row, chunk-local to the
// call), p0 (position of call row 0), S (valid rows of the call), G (complete groups of the context), iq_addr, Spt
// (tile-rows of q_idx per head), kc_addr, bt_addr (u32 row of block ids), nbt (entries), sc_addr, Gp, chip, nchip
// (rows split across chips: this chip does the tile-rows k = chip (mod nchip); 0, 1 = all).
#pragma once
#include <cstdint>

namespace qpf {
constexpr uint32_t CB_Q = 0, CB_KC = 1, CB_SC = 2, CB_SCR = 3, CB_BM = 4;
constexpr uint32_t TOPK_G = 512;

struct ScoreArgs {
    uint32_t me, NC, ntr, c0, p0, S, G, iq_addr, Spt, kc_addr, bt_addr, nbt, sc_addr, Gp, chip, nchip;
};

#define QPF_READ_SCORE_ARGS(a)             \
    a.me = get_arg_val<uint32_t>(0);       \
    a.NC = get_arg_val<uint32_t>(1);       \
    a.ntr = get_arg_val<uint32_t>(2);      \
    a.c0 = get_arg_val<uint32_t>(3);       \
    a.p0 = get_arg_val<uint32_t>(4);       \
    a.S = get_arg_val<uint32_t>(5);        \
    a.G = get_arg_val<uint32_t>(6);        \
    a.iq_addr = get_arg_val<uint32_t>(7);  \
    a.Spt = get_arg_val<uint32_t>(8);      \
    a.kc_addr = get_arg_val<uint32_t>(9);  \
    a.bt_addr = get_arg_val<uint32_t>(10); \
    a.nbt = get_arg_val<uint32_t>(11);     \
    a.sc_addr = get_arg_val<uint32_t>(12); \
    a.Gp = get_arg_val<uint32_t>(13);      \
    a.chip = get_arg_val<uint32_t>(14);    \
    a.nchip = get_arg_val<uint32_t>(15);

// this core's tile-rows of the chunk (of this chip's share)
#define QPF_FOR_ROWS(a, k) for (uint32_t k = (a).chip + (a).nchip * (a).me; k < (a).ntr; k += (a).nchip * (a).NC)

// group tiles of chunk tile-row k: the complete groups of its last valid row (0 = not sparse: skipped)
inline uint32_t row_tiles(const ScoreArgs& a, uint32_t k) {
    const uint32_t r0 = a.c0 + 32 * k;  // first row (call-local)
    if (r0 >= a.S) {
        return 0;
    }
    uint32_t rl = r0 + 31;
    if (rl >= a.S) {
        rl = a.S - 1;
    }
    const uint32_t cg = (a.p0 + rl + 1) / 4;
    if (cg <= TOPK_G) {
        return 0;
    }
    return (cg + 31) / 32;
}

// qsa_pf_score2_*: work units of (tile-rows k, k + nchip, .. (QPF_R of them, those < ntr), group tiles j0 .. j1 - 1 of
// the longest), at most JU tiles each, numbered over this chip's tile-rows in order; core me takes the units u = me
// (mod NC). The unit's K tiles are read once for its nr rows (QSA_PF_SCORE2_R). K tiles move in batches of KB tiles
// (4 bf16 pages each; CB_KC holds 2 batches); the last batch of a unit is padded: its unread pages are not used).
// Tiles past a row's own row_tiles are computed but not written (the same region as QPF_R 1).
#ifndef QPF_R
#define QPF_R 1
#endif
constexpr uint32_t JU = 64, KB = 4;
inline uint32_t unit_rows(const ScoreArgs& a, uint32_t k) {
    uint32_t n = 0;
    for (uint32_t r = 0; r < QPF_R && k + r * a.nchip < a.ntr; r++) {
        n++;
    }
    return n;
}
inline uint32_t unit_tiles(const ScoreArgs& a, uint32_t k, uint32_t nr) {
    uint32_t m = 0;
    for (uint32_t r = 0; r < nr; r++) {
        const uint32_t t = row_tiles(a, k + r * a.nchip);
        m = t > m ? t : m;
    }
    return m;
}
#define QPF_FOR_UNITS(a, k, nr, j0, j1)                                                                   \
    for (uint32_t k = (a).chip, _u = 0; k < (a).ntr; k += (a).nchip * QPF_R)                              \
        for (uint32_t nr = unit_rows(a, k), _nj = unit_tiles(a, k, nr), j0 = 0; j0 < _nj; j0 += JU, _u++) \
            if (_u % (a).NC == (a).me)                                                                    \
                for (uint32_t j1 = (j0 + JU < _nj ? j0 + JU : _nj), _once = 1; _once; _once = 0)
}  // namespace qpf
