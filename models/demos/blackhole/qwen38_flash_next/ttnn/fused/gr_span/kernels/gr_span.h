// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span: everything between one half's local partial and the next half's gathered input, as one program
// (ttnn/fused/gr_span/__init__.py has the layout and the data flow).  Constants shared by its kernels.

#pragma once

#include <cstdint>

namespace gr_span {

constexpr uint32_t DEVICES = 4;
constexpr uint32_t BRANCHES = 4;
#ifndef GR_SPAN_ROWS
#define GR_SPAN_ROWS 4
#endif
constexpr uint32_t ROWS =
    GR_SPAN_ROWS;                  // 4, 8 or 16: the valid rows of every tile; the rows past them are never exported
constexpr uint32_t WORKERS = 20;   // worker j owns local hidden tile column j of all four residual branches
constexpr uint32_t REDUCERS = 11;  // workers 0..10 also reduce partial column tile c (10 rank tiles, 1 injection tile)
constexpr uint32_t RANK_TILES = 10;
constexpr uint32_t GROUPS = 3;  // the partial's columns in groups of BRANCHES dest tiles (the last holds 3)
constexpr uint32_t DOWN_TILES = GROUPS * 4 * BRANCHES;  // [group][branch][column]
constexpr uint32_t UP_TILES = RANK_TILES * BRANCHES;    // [rank tile][branch]
constexpr uint32_t WEIGHT_TILES = DOWN_TILES + UP_TILES;
constexpr uint32_t DRAM_BANKS = 8;
constexpr uint32_t BANK_RUN = WEIGHT_TILES / DRAM_BANKS;  // a worker's tiles are one contiguous run per bank

constexpr uint32_t T16 = 2048, T32 = 4096, T8 = 1088;
constexpr uint32_t FACE16 = 512, FACE32 = 1024;
constexpr uint32_t HALF16 = ROWS * 32, HALF32 = ROWS * 64;  // the valid rows of one face
constexpr uint32_t STAT_BYTES = ROWS * BRANCHES * 4;        // one worker's row sums of x^2, [row][branch] fp32
constexpr uint32_t INJ_BYTES = ROWS * BRANCHES * 4;         // the injection column's partial, [row][branch] fp32
// CB_SCRATCH: the reader's injection rows and call number, the writer's half, two faces of zeros
constexpr uint32_t CALL_AT = ROWS * 32, WRITER_AT = ROWS <= 8 ? 512 : 640, ZEROS_AT = 1024;
// the workers' tiles are ROWS x 32: the valid rows of face 0, then of face 1, as they travel
constexpr uint32_t PIECE16 = 2 * HALF16, PIECE32 = 2 * HALF32;

constexpr uint32_t SLICE_BYTES = WORKERS * PIECE16;  // a hidden slice's rows (row_ccl's packed row)
constexpr uint32_t STATS_BYTES = WORKERS * STAT_BYTES;
// a worker's sums travel as runs of 64 B, one row of a stats tile's face each: run h of all workers lies together
constexpr uint32_t STAT_RUN = 64, STAT_RUNS = STAT_BYTES / STAT_RUN;
constexpr uint32_t STAT_TILES = (STAT_RUNS + 1) / 2;  // a device's stats tiles on the hub, and the recip's
static_assert(STAT_RUNS * STAT_RUN == STAT_BYTES && STAT_RUNS <= 4);
// a round's counter increments per device: at least its packets
constexpr uint32_t PACKET_MAX = 4096, ROUND_SLOTS = ROWS == 4 ? 2 : 12;
constexpr uint32_t PARTIAL_BYTES = RANK_TILES * PIECE32 + INJ_BYTES;  // the largest landing slot

// Round 3 with OUTPUT_STAGE: a slice arrives with a tag behind it (written after it), so that the hub can hand each one
// on alone: {the round's call number, its complement}.  Behind the gathered rows the stage of every core of the grid
// has a mark per hand-over, in the hub's order: the device whose slice is there, + 1.  A consumer that follows the
// marks clears them before it raises the hub's started count.
#ifndef GR_SPAN_LINKS
#define GR_SPAN_LINKS 1
#endif
constexpr uint32_t LINKS = GR_SPAN_LINKS;  // a round's packets take the hub's fabric links in turn
constexpr uint32_t TAG_BYTES = 16;         // one for each link, behind that link's packets
constexpr uint32_t STAGE_MARKS = DEVICES * SLICE_BYTES, MARK_BYTES = 16;

// where the hidden rows go: the consumer's stage, a tensor of the gathered rows, a tensor of this device's slice
enum Output : uint32_t { OUTPUT_STAGE = 0, OUTPUT_GATHERED = 1, OUTPUT_LOCAL = 2 };

// semaphores (monotonic within a launch)
constexpr uint32_t SEM_FLAG =
    0;  // workers: 1 = the reduced slices landed on the hub, 2 = recip here, 3 = partials on
        // the hub, 4 = the low-rank tiles here; the consumer's cores: 1 = the gathered hidden rows are in the stage
constexpr uint32_t SEM_COUNT = 1;   // hub: worker posts; the consumer's cores: 1 = the workers' weights are read
constexpr uint32_t SEM_PIECES = 2;  // reducers: workers whose partial pieces landed
constexpr uint32_t SEM_SENT = 3;    // hub: BRISC is done

// CBs.  LAND_* come first on the hub and the workers alike, so their addresses agree on all of them.
constexpr uint32_t CB_LAND_RECIP = 0, CB_LAND_LR = 1, CB_LAND_PIECES = 2;
constexpr uint32_t CB_W = 3, CB_GAMMA = 4, CB_X = 5, CB_INJ = 6, CB_P = 7, CB_ONE = 8, CB_RECIP = 9, CB_Q = 10;
constexpr uint32_t CB_BLOCK = 11, CB_XNEW = 12, CB_XTOK = 13, CB_SUMS = 14, CB_U = 15, CB_N = 16, CB_PART = 17;
constexpr uint32_t CB_RED = 18, CB_LR_OUT = 19, CB_GATE = 20, CB_H = 21, CB_SCRATCH = 22, CB_SQ = 23;
// hub
constexpr uint32_t CB_STAGE = 3, CB_STATS = 4, CB_ONES = 5, CB_RECIP_OUT = 6;

// constant tile pages (bf16): row 0 all ones, its first 16, its first WORKERS
constexpr uint32_t PAGE_ONES = 0;

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "../../kernels/bulk_read.h"
// A run of a DRAM weight for the next program, into this core's persistent L1: the banks are idle for most of this one.
// Runtime args from `first`: bytes (0: none here), bank, address in the bank, L1 address.
struct Preload {
    static constexpr uint32_t ARGS = 4;
    uint32_t bytes, bank, from, to;
    explicit Preload(uint32_t first) :
        bytes(get_arg_val<uint32_t>(first)),
        bank(get_arg_val<uint32_t>(first + 1)),
        from(get_arg_val<uint32_t>(first + 2)),
        to(get_arg_val<uint32_t>(first + 3)) {}
    void start() const {
        if (bytes != 0) {
            bulk_read(get_noc_addr_from_bank_id<true>(bank, from), to, bytes);
        }
    }
};
#endif

}  // namespace gr_span

// Measurement (host: Resources.stamps): GR_SPAN_MARK(i) notes the wall clock as mark i of this RISC; GR_SPAN_FLUSH
// writes the marks to the RISC's 64 B row of the stamps page.
#if defined(GR_SPAN_STAMPS)
#define GR_SPAN_MARK(i) stamp_marks[i] = get_timestamp_32b()
#define GR_SPAN_MARKS uint32_t stamp_marks[16] = {}
#define GR_SPAN_FLUSH(row, scratch)                                                                    \
    do {                                                                                               \
        for (uint32_t w = 0; w < 16; ++w) {                                                            \
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[w] = stamp_marks[w];               \
        }                                                                                              \
        noc_async_write(scratch, get_noc_addr_from_bank_id<true>(0, GR_SPAN_STAMPS + (row) * 64), 64); \
        noc_async_write_barrier();                                                                     \
    } while (0)
#else
#define GR_SPAN_MARK(i)
#define GR_SPAN_MARKS
#define GR_SPAN_FLUSH(row, scratch)
#endif
