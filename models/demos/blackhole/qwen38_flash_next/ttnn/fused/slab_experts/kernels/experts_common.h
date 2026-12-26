// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab experts: shared layout. One job = up to JOB_TILES x 32 routed rows of one local expert, computed by one core in
// one pass over the expert's weights. Weights (moe_compute_utils.py, hidden 80 x intermediate 20 tiles over 8 DRAM
// banks), in tiles, per expert:
//   W0/W1: one stream of 3200 tiles, 400 per bank; position p holds 3 (even p) or 2 (odd p) intermediate columns as a
//   full
//          group (columns c, c + 1: 80 K rows of W0 c, W1 c, W0 c+1, W1 c+1), then for even p a half group (80 K rows
//          of W0, W1)
//   W2:    200 tiles in bank p: output tiles 10 p + 0..3, + 4..7 (20 K rows of 4 tiles each), + 8..9 (20 K rows of 2);
//   the
//          K rows are the intermediate columns of position p, then of p - 1, p - 2, ... (mod 8)
// Every run is cut into units of UNIT tiles; a unit never crosses a bank.
// Weights (split; bf4.py split_local_shape: every expert, a quarter of its intermediate columns, 5 tiles), per expert:
//   W0/W1: 40 runs of 20 K tiles; run q = 4 c + quarter lies in bank q % 8 (c 0..4 the W0 columns, 5..9 the W1
//   columns), an
//          expert's 5 runs of a bank are contiguous. A batch holds column c's four W0 runs, then its four W1 runs: one
//          per bank
//   W2:    output column m's 5 K tiles lie in bank m % 8, an expert's 10 columns of a bank are contiguous. Batch u
//   holds from
//          each bank b the columns b + 8 (4 u + 0..3) (u = 2: + 0..1), bank b's from tile 20 b on
#pragma once
#include <cstdint>

constexpr bool SPLIT = get_named_compile_time_arg_val("split") != 0;
constexpr uint32_t HIDDEN = 80, INTERMEDIATE = SPLIT ? 5 : 20, POSITIONS = 8, UNIT = 80;
constexpr uint32_t BATCH = 2;                                                                      // units per barrier
constexpr uint32_t BANKS = 8, GU_RUN = 20, GU_BANK_TILES = 100, D_BANK_TILES = 50, D_BATCHES = 3;  // split
constexpr uint32_t D_BATCH_COLUMNS = GU_RUN / INTERMEDIATE;  // split: output columns per bank in a full W2 batch
constexpr uint32_t PIECE = 400, W2_SLICE = 200, OUT_PER_POSITION = 10;
constexpr uint32_t JOB_TILES = get_named_compile_time_arg_val("job_tiles");
constexpr uint32_t JOBS_MAX = get_named_compile_time_arg_val("jobs_max");  // per core
constexpr uint32_t PART = 20;                                              // tiles of a ROW_MAJOR row segment
constexpr uint32_t PARTS = HIDDEN / PART, PART_BYTES = PART * 64;

constexpr uint32_t columns_of(uint32_t p) { return (p & 1) ? 2 : 3; }
constexpr uint32_t first_column(uint32_t p) { return (p >> 1) * 5 + (p & 1) * 3; }
constexpr uint32_t first_weight_tile(uint32_t p) { return first_column(p) * 160; }

// circular buffers
constexpr uint32_t cb_x = 0;  // the job's tilized rows [row tile][hidden tile], then its output tiles in the same place
constexpr uint32_t cb_rm = 1, cb_w = 2, cb_partials = 3, cb_act = 4, cb_ctl = 5, cb_shared = 6, cb_scratch = 7,
                   cb_rows = 16;

// a job of the assignment: expert | (first row / JOB_ROWS) << 10 | rows << 17 | chain flags << 25; 0 = none. The jobs
// of an expert with several take consecutive cores (a chain): the first reads the weights, each passes them on.
constexpr uint32_t JOB_ROWS = JOB_TILES * 32;
static_assert(JOB_ROWS < 256);
constexpr uint32_t FROM_PREVIOUS = 1u << 25, TO_NEXT = 1u << 26;
constexpr uint32_t job_expert(uint32_t j) { return j & 0x3FF; }
constexpr uint32_t job_first(uint32_t j) { return ((j >> 10) & 0x7F) * JOB_ROWS; }
constexpr uint32_t job_rows(uint32_t j) { return (j >> 17) & 0xFF; }
// the position its weight stream starts at: spreads the readers over the banks
constexpr uint32_t job_start(uint32_t j) { return job_expert(j) % POSITIONS; }
