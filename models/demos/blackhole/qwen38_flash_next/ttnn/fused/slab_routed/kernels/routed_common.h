// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routed experts: shared layout.  A job is up to 32 routed rows of one expert.
//
// Phase 0: every core loads its share of the input rows into L1, untilized: each is read ten times.  The 16 rows of a
// tile's upper or lower faces stay together (row t on core t / 16 % CORES).
// Phase 1, per job: h = silu(x W0) * (x W1) * score, one row tile of five tiles, sent to the core that takes it through
// phase 2: the jobs of an expert are spread over the cores, which pass its weights along; the h of an expert come
// together again, up to PIECE row tiles on a core, which reads W2 once for all of them. Phase 2, per output pass of 16
// columns and per row tile of h: h W2, one 1 KB row segment per routed row, sent to the core that owns the token's row
// tile; owners add the segments in fp32, then the gated shared partial, and write the pass's output tiles.
//
// Weights (bf4.py split_local_shape: a quarter of every expert's intermediate columns, 5 tiles), per expert over 8 DRAM
// banks:
//   W0/W1: 40 runs of 20 K tiles; run q = 4 c + quarter lies in bank q % 8 (c 0..4 the W0 columns, 5..9 the W1
//   columns), an
//          expert's 5 runs of a bank are contiguous
//   W2:    output column m's 5 K tiles lie in bank m % 8, an expert's 10 columns of a bank are contiguous
// A batch is 80 tiles: half the K tiles of a W0 column, then those of its W1 column; or the 16 W2 columns of a pass,
// bank by bank (two of each).  Compute multiplies columns a fixed distance apart together: one unpack of an input tile
// serves them all.
#pragma once
#include <cstdint>

constexpr uint32_t HIDDEN = 80, INTERMEDIATE = 5, BATCH = 80, BANKS = 8, RUN = 20;
// W0 and W1 travel in batches of STREAM tiles: a part of the K tiles of a W0 column, then of its W1 column
constexpr uint32_t STREAM = get_named_compile_time_arg_val("stream_tiles"), K_PART = STREAM / 2,
                   K_PARTS = HIDDEN / K_PART,
                   WEIGHT_SLOTS = get_named_compile_time_arg_val("weight_tiles") / STREAM;  // in cb_w
constexpr uint32_t W2_SLOTS = get_named_compile_time_arg_val("weight_tiles") / BATCH;
constexpr uint32_t GU_BANK_TILES = 100, D_BANK_TILES = 50;
constexpr uint32_t PASSES = 5, PASS_COLUMNS = 16;  // output tile columns
constexpr uint32_t JOB_ROWS = 32;
constexpr uint32_t PART = get_named_compile_time_arg_val("part_tiles"), PARTS = HIDDEN / PART,
                   PART_BYTES = PART * 64;  // a ROW_MAJOR input row is read in parts
constexpr uint32_t ROW_BYTES = HIDDEN * 64;
constexpr uint32_t JOBS_MAX = get_named_compile_time_arg_val("jobs_max");  // jobs of a core
constexpr uint32_t H_ROWS = get_named_compile_time_arg_val("h_rows");      // row tiles of h on a core
constexpr uint32_t PIECE = 8;
constexpr uint32_t CORES = get_named_compile_time_arg_val("cores"), TOKENS = get_named_compile_time_arg_val("tokens");
constexpr uint32_t FIRST_TOKEN = get_named_compile_time_arg_val("first_token"),
                   FIRST_BLOCK = FIRST_TOKEN / 32;  // of the tensors: a call may take a part of the slab
constexpr uint32_t FACE_ROWS = 16;
constexpr uint32_t HALVES = TOKENS / FACE_ROWS;  // halves of row tiles, the unit of the input rows' and the sums' owners
constexpr uint32_t halves_of(uint32_t core) { return HALVES / CORES + (core < HALVES % CORES); }
// An owner's halves (half h is on core h % CORES), two by two, make its blocks: tiles whose upper faces are one half's and
// whose lower faces the next one's, the last perhaps without
constexpr uint32_t blocks_of(uint32_t core) { return (halves_of(core) + 1) / 2; }
constexpr uint32_t BLOCKS_MAX = blocks_of(0);
constexpr uint32_t half_at(uint32_t core, uint32_t i) { return i * CORES + core; }  // an owner's i-th
// Half a bfp8 tile: its exponents, then its mantissas behind both halves' exponents
constexpr uint32_t HALF_EXPONENTS = 32, HALF_MANTISSAS = 512, MANTISSAS = 2 * HALF_EXPONENTS;

// circular buffers
constexpr uint32_t cb_x = 0, cb_acc = 1, cb_land = 2, cb_acc_rm = 3,
                   cb_sum = 18;                       // one allocation: phase 1 (then input rows) | phase 2
constexpr uint32_t cb_rows = 5;                       // input rows | phase 2
constexpr uint32_t cb_last = 20;                      // phase 1: input rows
constexpr uint32_t cb_faces = 21, cb_faces_rm = 22, cb_read = 23, cb_untilized = 24;  // phase 0
constexpr uint32_t cb_rm = 4;                         // phase 1: input rows on their way to cb_x
constexpr uint32_t cb_act = 7, cb_out = 16;           // one allocation: phase 1 | phase 2, finished tiles
constexpr uint32_t OUT_PAGE = 1280;                   // bfp8 tiles at a pitch that fills cb_act
constexpr uint32_t cb_w = 6, cb_score = 8, cb_h = 9, cb_ctl = 10, cb_cmd = 11;
constexpr uint32_t cb_shared = 12, cb_table = 13;  // one allocation: phase 2 | the job table of the start
constexpr uint32_t cb_gate = 14, cb_sync = 15, cb_scratch = 17, cb_packed = 19;

// The jobs of all experts in the experts' order go round the cores: job s is job s / CORES of core s % CORES.  An
// expert's jobs form chains of `links`: the first of a chain reads the weights, each passes them to the next core.  A
// core runs its jobs in order, so a chain only waits for jobs before it. a job: expert | (first row / JOB_ROWS) << 10 |
// rows << 18 | chain flags << 25; 0 = none
constexpr uint32_t FROM_PREVIOUS = 1u << 25, TO_NEXT = 1u << 26;
constexpr uint32_t job_expert(uint32_t j) { return j & 0x3FF; }
constexpr uint32_t job_first(uint32_t j) { return ((j >> 10) & 0xFF) * JOB_ROWS; }
constexpr uint32_t job_rows(uint32_t j) { return (j >> 18) & 0x3F; }

// cb_scratch: a mask per kernel turn (two), a job's ids and scores, a gate tile, TOKEN_LISTS jobs' tokens on their way
// out, then the tokens of this core's h, 32 a row tile
constexpr uint32_t PITCH = 64, MASK_WORDS = TOKENS / 32, MASK_BYTES = (TOKENS / 8 + 63) & ~63u, TOKEN_LISTS = 4;
constexpr uint32_t SCRATCH_MASKS = 0, SCRATCH_IDS = 2 * MASK_BYTES, SCRATCH_SCORES = SCRATCH_IDS + JOB_ROWS * PITCH,
                   SCRATCH_GATE = SCRATCH_SCORES + JOB_ROWS * PITCH, SCRATCH_OUT = SCRATCH_GATE + 2048,
                   SCRATCH_TOKENS = SCRATCH_OUT + TOKEN_LISTS * PITCH;

// cb_table after the experts' counts: the lists the weights kernel makes for the rows kernel
constexpr uint32_t LIST_JOBS = 0;                           // their number, then the jobs
constexpr uint32_t LIST_PLACES = LIST_JOBS + 1 + JOBS_MAX;  // per job the place of its h: core | row tile << 8
constexpr uint32_t LIST_PIECES =
    LIST_PLACES + JOBS_MAX;  // their number, then this core's pieces: expert | row tiles << 16
constexpr uint32_t LIST_NEXT = LIST_PIECES + 1 + H_ROWS;  // (the maker's scratch)
constexpr uint16_t NO_TOKEN = 0xFFFF;                     // fills up a row tile's 32 tokens

// A row segment on the NoC: 512 bf16 values, then its head (owner's row | pass << 8 | number << 16), the segments of a
// sender to an owner numbered from 1.  Every core has one landing slot on every owner.  Both sides keep a bit per core
// that the other flips by adding or subtracting it.  `arrived`, on the owner: a bit that differs from the owner's
// record announces a segment; it may overtake it, so the segment is there once its number is.  `credit`, on the sender:
// the slot is free while the bit differs from the sender's record, which it flips with every segment.
constexpr uint32_t SEGMENT = 1024, MESSAGE = SEGMENT + 64, ROWS_PAGES = 20, ROW_PITCH = ROWS_PAGES * 64;
// (cb_rows' pages of a row tile's segments: 16 tiles wide, 20 apart; the message's last word lies in the gap)
constexpr uint32_t ACC_BYTES = BLOCKS_MAX * 32 * 2 * SEGMENT;
constexpr uint32_t LAND_FIRST =
    (ACC_BYTES + MESSAGE - 1) / MESSAGE;  // landing slots after the sums, in units of MESSAGE
constexpr uint32_t SUM_FIRST =
    ((LAND_FIRST + CORES) * MESSAGE + 4095) / 4096;  // then half a block's tilized sums, in fp32 tiles
constexpr uint32_t X_PAGES = get_named_compile_time_arg_val("x_pages"), X_TILE = 1088;  // of the allocation: bfp8 tiles
constexpr uint32_t STORE_FIRST =
    (2 * HIDDEN * X_TILE + 63) & ~63u;  // the input rows behind two jobs' tiles; others lie in cb_rows and cb_last
constexpr uint32_t STORE_ROWS = (X_PAGES * X_TILE - STORE_FIRST) / ROW_BYTES, MORE_ROWS = 60 * 2048 / ROW_BYTES;
static_assert(STORE_FIRST >= 2 * HIDDEN * 1024);  // phase 0 has two halves of a tile row there
static_assert((SUM_FIRST + PASS_COLUMNS / 2) * 4096 <= X_PAGES * X_TILE);
// Words that take atomics share no 64-byte line with words written otherwise: such a write can undo an atomic on its
// line.
constexpr uint32_t SYNC_CREDIT = 0, SYNC_ARRIVED = 64, SYNC_ROOM = SYNC_ARRIVED + 64,
                   SYNC_OUT = SYNC_ROOM + ((WEIGHT_SLOTS * JOBS_MAX * 4 + 63) & ~63u),
                   SYNC_BYTES = SYNC_OUT + (WEIGHT_SLOTS + 3) / 4 * 64;
static_assert(CORES <= 128 && BLOCKS_MAX * 32 <= 256);

// commands to the compute kernel in phase 2: word 0 = op | a << 8 | b << 16
constexpr uint32_t OP_DOWN = 1;   // a: row tile of h, b: the weights' last
constexpr uint32_t OP_ADD = 2;    // a: segments; from word 1 two 16-bit entries a word: slot | row << 8
constexpr uint32_t OP_FINAL = 3;  // a: the core's block
constexpr uint32_t OP_CLEAR = 4;
constexpr uint32_t OP_END = 5;
constexpr uint32_t CORE_WORDS = (CORES + 31) / 32;
constexpr uint32_t head_of(uint32_t row, uint32_t pass, uint32_t number) { return row | (pass << 8) | (number << 16); }
constexpr uint32_t ADD_MAX = 4, CMD_PAGES = 8;
