// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts on the DECODE expert bank layout (tt/mk/experts.py, ks 2): per chip, Y[rows, 2048] (fp32,
// this chip's 128-column intermediate slice) = swiglu(X[rows] @ GU_e) @ D_e for row blocks of each expert's rows.
//
// X: bf16 TILE [Rp, 2048] DRAM interleaved, rows sorted by expert (each expert's rows padded to 32).
// W: the decode experts tensor (DRAM width-sharded over the 8 banks; per expert slot and bank 96 bf8 tiles at the
//    bank-local address w_base + slot * 96 * W_TB; bf8 or bf16 tiles): bank b = j + 4 h holds gate column tile j over K
//    tiles 32h..32h+31 (tiles 0..31), up column tile j (32..63), then D output columns 8b..8b+7 (64..95, order (n half,
//    k, n4)).
// Y: fp32 TILE [Rp, 2048] DRAM interleaved.
// Work items (one core each, any number per core): (slot, first row tile, mb row tiles <= MB).
//
// Per item: GU over 8 K blocks of 8 tiles (x [mb, 8] bf16 + w 64 tiles ordered [n 8][k 8], n = gate 0-3, up 0-3),
// fp32 partials reloaded per block (4-tile subblocks: gate j, j+1, up j, j+1); the last block applies silu(g) * u ->
// act [mb, 4] bf16; then D in 16 groups (bank b, n half): 16 bf8 tiles [k 4][n4 4] -> Y tiles of 4 columns per row.
//
// runtime args (all three RISCs): x_addr, w_base, y_addr, n_items, then per item: slot, rt0, mb
#pragma once

#include <cstdint>

namespace pfxp {
constexpr uint32_t CB_X = 0, CB_W = 1, CB_INT = 2, CB_ACT = 3, CB_DW = 4, CB_OUT = 5;
constexpr uint32_t KT = 64, KB = 8, KBT = 8;  // K tiles, K blocks, tiles per K block
constexpr uint32_t NT = 64;                   // output column tiles
constexpr uint32_t X_TB = 2048, Y_TB = 4096, W_TB = PFXP_WTB;  // weight tile bytes: bf8 1088, bf16 2048
constexpr uint32_t ARG_ITEMS = 4;
constexpr uint32_t MB =
    PFXP_MB;  // max row tiles per item; X / ACT blocks are always MB rows (CB pushes sum to the capacity)
}  // namespace pfxp
