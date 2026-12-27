// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_rows: the PLE injection of the verify's four rows as one program (ttnn/fused/ple_rows/__init__.py has the math and
// the data flow).  Constants shared by its kernels.
#pragma once

#include <cstdint>

namespace ple_rows {

constexpr uint32_t DEVICES = 4, BRANCHES = 4, ROWS = 4, WORKERS = 20, K_TILES = 80;
constexpr uint32_t TAPS = 4, HISTORY = 9, DILATION = 3;
constexpr uint32_t ROW16 = 32, HALF16 = ROWS * ROW16, HALF32 = 2 * HALF16;  // a row, the valid rows, of one face
constexpr uint32_t S16 = 2 * HALF16, S32 = 2 * HALF32;                      // short tiles: ROWS x 32
constexpr uint32_t T16 = 2048, T32 = 4096, FACE16 = 512, FACE32 = 1024;
constexpr uint32_t SLICE_BYTES = WORKERS * S16;  // a device's embedding rows: per tile the rows of face 0, then of face 1

// A worker's weights [K tile][branch] of the key projection's four columns, then [K tile] of the value's: blocks of
// BLOCK tiles, each in BANKS runs of RUN tiles.
constexpr uint32_t BANKS = 8, RUN = 5, BLOCK = BANKS * RUN, KEY_BLOCKS = BRANCHES * K_TILES / BLOCK;
constexpr uint32_t VALUE_BLOCKS = K_TILES / BLOCK, BLOCKS = KEY_BLOCKS + VALUE_BLOCKS, DEPTH = 3;

// The statistics: per quantity a run of 64 B of every worker, element (r x BRANCHES + b): the sums over the worker's
// 32 columns of k^2, q^2, k q gamma_k gamma_q and v^2 (the same for every branch).
constexpr uint32_t QUANTITIES = 4, STAT_RUN = 64, STATS_BYTES = QUANTITIES * WORKERS * STAT_RUN;
constexpr uint32_t SCALES_BYTES = 2 * STAT_RUN;  // the gate's coefficient, then the reciprocal rms of the gated value

constexpr uint32_t PACKET_MAX = 4096, ROUND_SLOTS = 2, ROUNDS = 2;

constexpr uint32_t PAGE_WORKERS = 2;  // of gr_span's constant tiles: row 0 has WORKERS ones

// semaphores (monotonic within a launch)
constexpr uint32_t SEM_FLAG = 0;   // workers: 1 = the embedding rows are in CB_E, 2 = the scales in CB_LAND
constexpr uint32_t SEM_COUNT = 1;  // hub: workers whose statistics landed
constexpr uint32_t SEM_SENT = 2, SEM_PACKED = 3;  // hub: BRISC is done; BRISC's half of the own slice is packed

// CBs.  E and LAND come first, on the hub and the workers alike: one address on all of them.
constexpr uint32_t CB_E = 0, CB_LAND = 1;
constexpr uint32_t CB_W = 2, CB_X = 3, CB_G = 4, CB_C = 5, CB_T = 6, CB_SLOT = 7, CB_ONE = 8, CB_KEY = 9, CB_V = 10;
constexpr uint32_t CB_SQ = 11, CB_SUMS = 12, CB_COEF = 13, CB_RC = 14, CB_GATED = 15, CB_MID = 16, CB_NORM = 17;
constexpr uint32_t CB_XNEW = 18, CB_SCRATCH = 19, CB_SCRATCH_W = 20, CB_NORM_ROWS = 21, CB_XTOK = 22;
// hub
constexpr uint32_t CB_STATS = 2, CB_ONES = 3, CB_TOTAL = 4, CB_GATE = 5, CB_SCALES = 6, CB_ROWS_N = 7, CB_ROWS_B = 8;

}  // namespace ple_rows
