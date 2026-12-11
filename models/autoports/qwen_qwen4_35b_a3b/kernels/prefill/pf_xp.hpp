// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts on the DECODE expert bank layout (tt/mk/experts.py, ks 2): per chip, Y[rows, 2048] (fp32,
// this chip's 128-column intermediate slice) = swiglu(X[rows] @ GU_e) @ D_e for row blocks of each expert's rows.
//
// X: bf16 TILE [Rp, 2048] DRAM interleaved, rows sorted by expert (each expert's rows padded to 32).
// W: the decode experts tensor (DRAM width-sharded over the 8 banks; per expert slot and bank 96 weight tiles at the
//    bank-local address w_base + slot * 96 * W_TB): bank b = j + 4 h holds gate column tile j over K tiles 32h..32h+31
//    (tiles 0..31), up column tile j (32..63), then D output columns 8b..8b+7 (64..95, order (n half, k, n4)).
// Y: fp32 TILE DRAM interleaved: [Rp, 2048] (sorted rows), or with -DPFXP_SCATTER each sorted row r goes to row dst[r]
//    of the token-major slabs [8 Sp + 32, 2048] (dst: uint32 per sorted row, pages of 32 = one per row tile).
// Work items (one core each, any number per core): (slot, first row tile, mb row tiles <= MB).
//
// Per item the expert's whole GU (512 tiles, L1 order [k 64][n 8], n = gate 0-3 | up 0-3) and D (256 tiles, [k 4][n
// 64]) stay in L1; x streams per row tile in K chunks of 16. GU: per row tile one DST block of 8 fp32 tiles (DST full
// sync) accumulated over all 64 K tiles (no partial reload), then silu(g) * u -> act [mb, 4] bf16. D: per row tile and
// bank group of 8 output columns, 8 fp32 tiles over 4 K tiles -> Y.
//
// -DPFXP_RMOUT (with PFXP_SCATTER): the table pages are 64 words (32 destination rows, then the 32 rows' routing
//    weights as fp32 bits); D is computed in groups of 4 output tiles, scaled by the row weight in fp32 DST (SFPU) and
//    packed UNTILIZED as bf16 rows: y = ROW_MAJOR bf16 [8 Sp + 32, 2048], each 256-B row segment written to its row.
//
// -DPFXP_XRM (with PFXP_RMOUT): X is the ROW_MAJOR bf16 activations [Sp, 2048] (no gathered copy): the table pages
//    are 96 words (destination rows, weights, then the 32 sorted rows' token indices); the reader DMAs each row tile's
//    32 token rows in K chunks of 16 tiles (1 KB per row) into CB_XRM and compute tilizes them into CB_X before the GU.
// runtime args (all three RISCs): x_addr, w_base, y_addr, dst_addr, n_items, then per item: slot, rt0, mb
// -DPFXP_ITEMS_DRAM (fixed args, traceable): x_addr, w_base, y_addr, dst_addr, items_addr, rank; the core's item list
//    [n_items, (slot, rt0, mb) x n] is row `rank` (PFXP_IW words) of a uint32 ROW_MAJOR DRAM tensor. The reader DMAs it
//    into CB_IT and pushes it (compute reads it with read_tile_value), the writer into CB_ITW.
// -DPFXP_GU_STREAM: the reader pushes GU per K chunk (XC K tiles, read in K order) and D per bank; compute's first
//    row tile of an item waits for each chunk / bank as it reaches it, so the math overlaps the expert's weight reads
//    (otherwise each item waits for its whole 835 KB first). Same math order: bitwise equal to the default.
#pragma once

#include <cstdint>

namespace pfxp {
constexpr uint32_t CB_X = 0, CB_W = 1, CB_IT = 2, CB_ACT = 3, CB_DW = 4, CB_OUT = 5, CB_DST = 6, CB_WT = 7, CB_ITW = 8,
                   CB_XRM = 9, CB_TOK = 10, CB_DYN = 11;
constexpr uint32_t KT = 64, XC = 16;                           // K tiles, x chunk (tiles)
constexpr uint32_t NT = 64;                                    // output column tiles
constexpr uint32_t X_TB = 2048, Y_TB = 4096, W_TB = PFXP_WTB;  // weight tile bytes: bf8 1088, bf16 2048
constexpr uint32_t ARG_ITEMS = 5;
#if defined(PFXP_XRM)
constexpr uint32_t TABW = 96;  // table words per row tile
#elif defined(PFXP_RMOUT)
constexpr uint32_t TABW = 64;  // table words per row tile
#else
constexpr uint32_t TABW = 32;
#endif
#if defined(PFXP_ITEMS_DRAM)
constexpr uint32_t IW = PFXP_IW;  // item-table words per core (multiple of 16)
#endif
constexpr uint32_t MB = PFXP_MB;  // max row tiles per item; ACT blocks are always MB rows (CB pushes sum to capacity)
}  // namespace pfxp
