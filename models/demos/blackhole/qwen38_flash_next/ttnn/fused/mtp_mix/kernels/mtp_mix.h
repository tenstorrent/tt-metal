// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mix: the MTP input mixer as one program (ttnn/fused/mtp_mix/__init__.py has the math and the data flow).
// Constants shared by its kernels.

#pragma once

#include <cstdint>

namespace mtp_mix {

constexpr uint32_t DEVICES = 4;
constexpr uint32_t BRANCHES = 4;
#ifndef MTP_MIX_TILE_ROWS
#define MTP_MIX_TILE_ROWS 4
#endif
constexpr uint32_t TILE_ROWS =
    MTP_MIX_TILE_ROWS;            // 4 or 8: the kernels' tiles are TILE_ROWS x 32, the rows of face 0, then of face 1
constexpr uint32_t WORKERS = 20;  // worker j has local input tile column j and local output tile column j
constexpr uint32_t K_TILES = DEVICES * WORKERS;
constexpr uint32_t WEIGHT_TILES = 2 * K_TILES;  // the hidden projection's K tiles, then the embedding's
constexpr uint32_t DRAM_BANKS = 8;
constexpr uint32_t BANK_RUN = WEIGHT_TILES / DRAM_BANKS;
constexpr uint32_t T16 = 2048, T32 = 4096, FACE16 = 512, FACE32 = 1024;
constexpr uint32_t HALF16 = TILE_ROWS * 32, HALF32 = TILE_ROWS * 64;
constexpr uint32_t PIECE16 = 2 * HALF16, PIECE32 = 2 * HALF32;
constexpr uint32_t SLICE_BYTES = WORKERS * PIECE16;  // one group's rows of one device
constexpr uint32_t SUMS = 2 * TILE_ROWS;             // per tile row: the hidden's sum of squares, the embedding's
constexpr uint32_t SUM_BYTES = SUMS * 4;
static_assert(SUM_BYTES <= 64, "a worker's sums are one row of a tile's face");
// a round's counter increments per device, and its largest packet
constexpr uint32_t ROUND_SLOTS = TILE_ROWS == 4 ? 2 : 12, PACKET_MAX = 4096;

// The groups of one tile row set: `rows` = 1: the hidden's four branches as the rows of one group, then the embedding
// (its row repeated); `rows` = TILE_ROWS: the token rows of each branch, then of the embedding.
constexpr uint32_t groups_of(uint32_t rows) { return rows == 1 ? 2 : BRANCHES + 1; }

// semaphores (monotonic within a launch)
constexpr uint32_t SEM_FLAG =
    0;  // workers: 1 = the hub runs, 2 + g = group g of every device is in CB_LAND, then the scales
constexpr uint32_t SEM_COUNT = 1;  // hub: workers whose rows and sums landed
constexpr uint32_t SEM_DONE = 2;   // hub: rounds NCRISC has finished
constexpr uint32_t SEM_SUMS = 3;   // hub: this device's sums stand behind its last slice
constexpr uint32_t SEM_SENT = 4;   // hub: BRISC is done

// CBs.  The first three are on the hub and the workers alike, so their addresses agree.
constexpr uint32_t CB_LAND = 0;                     // [group][device][tile]; on the hub only this device's slices
constexpr uint32_t CB_SCALES_IN = 1, CB_STATS = 2;  // the scales; row j = worker j's sums
constexpr uint32_t CB_W = 3, CB_GAMMA = 4, CB_X = 5, CB_ONE = 6, CB_SQ = 7, CB_SUMS = 8, CB_Y = 9, CB_A = 10;
constexpr uint32_t CB_SCALE = 11, CB_OUT = 12, CB_SCRATCH = 13;
// hub
constexpr uint32_t CB_ONES = 3, CB_LOCAL = 4, CB_TOTALS = 5, CB_RECIP = 6;

// constant tiles (bf16): row 0 starts with 32, 20 (the workers' rows), 16 ones
constexpr uint32_t PAGE_ONE = 0, PAGE_ONES = 1;

}  // namespace mtp_mix
