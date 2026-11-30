// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The reader (NCRISC) is idle while the writer (BRISC) runs the first cross-core radix select, so on an
// owner core it takes half of each pass's histogram reduction: it reads the owner's bins from the upper
// half of the active cores on its own NoC and sums them, while the writer does the lower half.
//
// The writer posts a job in the helper mailbox (dfb::helper, shared by both kernels): it writes the job
// words, then kHelperCmd, then bumps kHelperSeq last, so a reader that sees the new sequence number sees
// the whole job. The reader writes its partial sums into hist_scatter entry `split` (the first entry of
// its half), then kHelperDone = that sequence number. The reader zeroes kHelperSeq and kHelperDone before
// it pushes cur_pos, which the writer waits on before its first job, so a stale mailbox from an earlier
// launch is never read. Every launch ends the loop with exactly one kHelperExit.
constexpr uint32_t kHelperSeq = 0;
constexpr uint32_t kHelperCmd = 1;
constexpr uint32_t kHelperDone = 2;
constexpr uint32_t kHelperLive = 3;
constexpr uint32_t kHelperNumActive = 4;
constexpr uint32_t kHelperSplit = 5;
constexpr uint32_t kHelperFirstWord = 6;
constexpr uint32_t kHelperMyWords = 7;
constexpr uint32_t kHelperFirstSlice = 8;
constexpr uint32_t kHelperScatterAddr = 9;
constexpr uint32_t kHelperHistAddr = 10;
constexpr uint32_t kHelperChunkWords = 11;
constexpr uint32_t kHelperRowSlices = 12;
constexpr uint32_t kHelperWords = 16;

constexpr uint32_t kHelperCmdSum = 1;
constexpr uint32_t kHelperCmdExit = 2;

// Below this many active cores the handshake costs more than half the reads and adds save.
constexpr uint32_t kHelperMinActive = 8;

// Sums one 4-bin slice over `count` consecutive hist_scatter entries `chunk_words` words apart, two
// entries per iteration. L1 loads do not block until their register is read, so all eight loads issue
// before the first add. Kept out of line: inlined into the select its loads get one spare register and
// each add waits on the load just before it.
__attribute__((noinline)) void sum_slice(const uint32_t* entry, uint32_t chunk_words, uint32_t count, uint32_t out[4]) {
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    uint32_t c = 0;
    for (; c + 2 <= count; c += 2, entry += 2 * chunk_words) {
        const uint32_t* next = entry + chunk_words;
        const uint32_t x0 = entry[0];
        const uint32_t x1 = entry[1];
        const uint32_t x2 = entry[2];
        const uint32_t x3 = entry[3];
        const uint32_t y0 = next[0];
        const uint32_t y1 = next[1];
        const uint32_t y2 = next[2];
        const uint32_t y3 = next[3];
        // Keeps the compiler from sinking each load down to its add.
        asm volatile("" ::"r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1), "r"(y2), "r"(y3));
        a0 += x0;
        a1 += x1;
        a2 += x2;
        a3 += x3;
        b0 += y0;
        b1 += y1;
        b2 += y2;
        b3 += y3;
    }
    if (c < count) {
        a0 += entry[0];
        a1 += entry[1];
        a2 += entry[2];
        a3 += entry[3];
    }
    out[0] = a0 + b0;
    out[1] = a1 + b1;
    out[2] = a2 + b2;
    out[3] = a3 + b3;
}
