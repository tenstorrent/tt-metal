// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve: the verify rows' recurrence solved at once (ttnn/fused/gdn_rows_solve/__init__.py has the math and
// the data flow).  Constants shared by its kernels; the Python side mirrors them.
//
// "Short" tiles are ROWS x 32: the valid rows of face 0, then of face 1.

#pragma once

#include <cstdint>

namespace gdn_solve {

constexpr uint32_t ROWS = 4;
constexpr uint32_t HEADS = 12;  // value heads per device; one key head per HEADS_PER_KEY of them
constexpr uint32_t HEADS_PER_KEY = 3;
constexpr uint32_t HEAD_TILES = 4;              // 128 / 32: the k rows (tiles) and the column blocks (cores) of a head
constexpr uint32_t ITEMS = HEADS * HEAD_TILES;  // one (value head, column block) per core
constexpr uint32_t GROUP = HEADS_PER_KEY * HEAD_TILES;  // the cores sharing a key head
constexpr uint32_t QK_TILES = 2 * HEAD_TILES;  // a key head's q and k tiles, each convolved by one core of the group
constexpr uint32_t NO_QK = QK_TILES;
constexpr uint32_t TAPS = 4, HISTORY = 3;  // FIR taps; the window is HISTORY + ROWS rows

// Define SOLVE_LANES (default 1): the users in the pass, each with its own cores.  User u's rows are rows u x ROWS ..
// of the projection's tiles and of the gated short tiles (LANES x ROWS rows); its state, window and record are its own.
#ifndef SOLVE_LANES
#define SOLVE_LANES 1
#endif
constexpr uint32_t LANES = SOLVE_LANES;
// More than two users share the cores of two: a core has the same item of USERS users, CORE_LANES apart.  Its buffers
// hold them one behind the other (the item's constants once), and its kernels take every step for all of them in turn.
constexpr uint32_t CORE_LANES = LANES < 2 ? LANES : 2, USERS = LANES / CORE_LANES;

constexpr uint32_t S16 = ROWS * 64, S32 = ROWS * 128, T16 = 2048, T32 = 4096;  // short and full tiles, bf16 and fp32
constexpr uint32_t ROW = 32;                                                   // one bf16 row of a face
constexpr uint32_t STAGE16 = LANES * S16;                                      // a gated tile of every user's rows
constexpr uint32_t RUN16 = ROWS * ROW, RUN32 = ROWS * 64, FACE16 = 512, FACE32 = 1024;

// CBs of the solving cores
constexpr uint32_t CB_SLOT = 0;      // [conv tile][tap] short bf16: the rows each tap multiplies
constexpr uint32_t CB_TAP = 1;       // [conv tile][tap] short bf16: the tap in row 0
constexpr uint32_t CB_Z = 2;         // short bf16
constexpr uint32_t CB_AB = 3;        // 2 short bf16
constexpr uint32_t CB_CONST = 4;     // fp32 words: dt bias, -exp(A) of the head
constexpr uint32_t CB_W = 5;         // short bf16: the norm weight's columns in row 0
constexpr uint32_t CB_STATE_IN = 6;  // HEAD_TILES fp32: the base state's columns (exact unpack to dest)
constexpr uint32_t CB_KCOL = 7;      // HEAD_TILES bf16: the previous pass's k rows as columns 0..3
constexpr uint32_t CB_DELTA_IN = 8;  // short fp32: the previous pass's delta rows
constexpr uint32_t CB_COEF = 9;      // short fp32: column 0 = the rows' coefficients, element 1 = the state's
constexpr uint32_t CB_DELTA = 10;    // fp32
constexpr uint32_t CB_STATE = 11;    // HEAD_TILES fp32: this pass's base state
constexpr uint32_t CB_STATE_TOKEN = 12;
constexpr uint32_t CB_QK = 13;         // short bf16: the item's own q / k tile
constexpr uint32_t CB_V = 14;          // short bf16
constexpr uint32_t CB_X = 15;          // HEAD_TILES bf16: rows 0..3 = k, 4..7 = q of the key head
constexpr uint32_t CB_GRAM = 16;       // 2 fp32: X X^T; (diagonal + eps)^-1/2 (x 128^-1/2 for the q rows)
constexpr uint32_t CB_GATE = 17;       // 3 short fp32: beta, decay, cumulative decay; element (row, head)
constexpr uint32_t CB_O = 18;          // short fp32
constexpr uint32_t CB_OSQ = 19;        // short fp32
constexpr uint32_t CB_DELTA_OUT = 20;  // short fp32: this pass's delta rows
constexpr uint32_t CB_ONES = 21;       // bf16: column 0 all ones
constexpr uint32_t CB_SUM = 22;        // short fp32: column 0 = the block's row sums of o^2
constexpr uint32_t CB_SUMS = 23;       // HEAD_TILES short fp32: every block's
constexpr uint32_t CB_U = 24;          // short fp32: o x w
constexpr uint32_t CB_RS = 25;         // short fp32: column 0
constexpr uint32_t CB_GATED = 26;      // short bf16
constexpr uint32_t CB_KROW = 27;       // HEAD_TILES bf16: the previous pass's k rows as rows 0..3, zeros below
constexpr uint32_t CB_SCRATCH = 28, CB_SCRATCH_W = 29;  // data movement staging, reader and writer
constexpr uint32_t CB_GATE_COPY = 30;                   // 3 short fp32: the gates for the writer's coefficients

// the per-item constants page
constexpr uint32_t CONST_TAPS = 0, CONST_W = 2 * TAPS * S16, CONST_WORDS = CONST_W + S16,
                   CONST_BYTES = CONST_WORDS + 64;
// the record's coefficients page: for every accept count a, [D_a, c_a0 .. c_a3] at a x 64
constexpr uint32_t COEF_ROW = 64;
constexpr uint32_t SCRATCH_BYTES = 64 + ROWS * COEF_ROW + 4 * 256, SCRATCH_W_BYTES = ROWS * COEF_ROW;  // a user's

// the projection's tiles, and the window's: q | k | v columns
constexpr uint32_t K_TILE0 = 16, V_TILE0 = 32, Z_TILE0 = 80, A_TILE = 128, B_TILE = 129, WINDOW_TILES = 80;
constexpr uint32_t WINDOW_RUN = 256;  // the window's rows of one face, whole DRAM words

// an item's inputs from DRAM in the L1 of a core that read them before (define SOLVE_HELD): the state's column tiles,
// the delta rows, the coefficients, the k rows, the window's runs, the constants' page
constexpr uint32_t HELD_STATE = 0, HELD_DELTA = HELD_STATE + HEAD_TILES * T32, HELD_COEFS = HELD_DELTA + S32;
constexpr uint32_t HELD_KROWS = HELD_COEFS + ROWS * COEF_ROW, HELD_WINDOW = HELD_KROWS + 2 * HEAD_TILES * RUN16;
constexpr uint32_t HELD_CONSTS = HELD_WINDOW + 4 * WINDOW_RUN, HELD_BYTES = HELD_CONSTS + (CONST_BYTES + 63) / 64 * 64;

constexpr uint32_t state_page(uint32_t lane, uint32_t head, uint32_t kt, uint32_t block) {
    return ((lane * HEADS + head) * HEAD_TILES + kt) * HEAD_TILES + block;
}

// The columns (projection and window tiles) this item convolves: its q / k tile, if any, then its v tile.
constexpr uint32_t conv_tiles(uint32_t head, uint32_t block, uint32_t own, uint32_t* pages) {
    uint32_t tiles = 0;
    if (own != NO_QK) {
        const uint32_t key = head / HEADS_PER_KEY * HEAD_TILES;
        pages[tiles++] = own < HEAD_TILES ? key + own : K_TILE0 + key + own - HEAD_TILES;
    }
    pages[tiles++] = V_TILE0 + head * HEAD_TILES + block;
    return tiles;
}

constexpr uint32_t sem_qk(uint32_t user) { return 2 * user; }
constexpr uint32_t sem_sums(uint32_t user) { return 2 * user + 1; }

}  // namespace gdn_solve
