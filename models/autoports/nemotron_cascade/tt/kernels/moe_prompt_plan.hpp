// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The head of each wave lists up to six expert shards and up to 32
// original rows. A dense BF16 gate per (expert, packed row) follows.
namespace prompt_moe {
#ifdef LONG_PROMPT
constexpr uint32_t blocks = LONG_PROMPT;
#ifdef SINGLE_PAGE_BUCKETS
#if !defined(BATCH_ROUTER) || !defined(PARALLEL_BUCKET) || RETAIN_DOWN != 2
#error "Independent page buckets need paired router blocks and retained down columns"
#endif
static_assert(blocks == 4);
#else
static_assert(blocks == 8 || blocks == 16 || blocks == 32);
#endif
#else
constexpr uint32_t blocks = 4;
#endif
constexpr uint32_t stride = 136;
constexpr uint32_t header = 16;
using Words = volatile tt_l1_ptr uint32_t*;
using Halves = volatile tt_l1_ptr uint16_t*;
inline Words words(uint32_t p) { return reinterpret_cast<Words>(p); }
inline Halves halves(uint32_t p) { return reinterpret_cast<Halves>(p); }
inline void clear(uint32_t p, uint32_t size) {
    for (uint32_t i = 0; i < size; i += MEM_ZEROS_SIZE) {
        uint32_t left = size - i;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + i, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
}
inline uint32_t offset(uint32_t t) { return (t >> 5) * 1024 + ((t >> 4) & 1) * 512 + (t & 15) * 16; }
#ifdef CARRY_EXPERT
// Maps a contiguous sequence of logical slices onto a circular set of
// six worker groups. When a routed slice crosses a 32-row boundary, its
// final worker becomes the initial worker of the next wave.
struct WaveOwners {
    uint32_t first = 0;
    bool held = false;
    uint32_t column(uint32_t core) const {
#if PAGE_BALANCE == 3
        // One complete 15-column slice on workers without down tiles.
        if (core >= 84) {
            return core < 99 ? core - 84 : 90;
        }
        return 15 + (core >= first ? core - first : 84 + core - first);
#elif PAGE_BALANCE == 2
        return core >= first ? core - first : 100 + core - first;
#else
        if (core >= 90) {
            return 90;
        }
        const auto offset = first * 15;
        return core >= offset ? core - offset : 90 + core - offset;
#endif
    }
    bool advance(Words wave, bool more) {
        const auto n = wave[0];
        held = more && wave[2 + n - 1] < 128 && wave[2 + n - 1] == wave[stride + 2];
#ifdef PAGE_BALANCE
        // Keep the shared up columns in place across all tail blocks.
        // Logical column indices and accumulation order never change.
        if (more && wave[stride + 2] < 128) {
#if PAGE_BALANCE == 3
            first = (first + (n - 1) * 15) % 84;
#elif PAGE_BALANCE == 2
            first = (first + n * 15) % 100;
#else
            first = (first + n) % 6;
#endif
        } else {
            first = 0;
        }
#elif CARRY_EXPERT & 2
        first = held ? (first + n - 1) % 6 : 0;
#endif
        return held;
    }
};
#endif
#ifdef SHARE_UP
// Records of one expert are contiguous. Count partners from the start
// of each run, ignoring any columns still resident at this wave.
inline uint32_t partner(Words plan, uint32_t begin, uint32_t n, uint32_t j) {
    auto row = plan + 1 + begin;
    const auto expert = row[j] >> 24;
    auto load = [&](uint32_t i) {
        return i < n && (row[i] >> 24) == expert && (!begin || (plan[begin + i + 1 - 6] >> 24) != expert);
    };
#if SHARE_UP == 1
    return load(j ^ 1) ? j ^ 1 : j;
#else
    auto first = j;
    while (first && load(first - 1)) {
        --first;
    }
    if ((j - first) & 1) {
        return j - 1;
    }
    return load(j + 1) ? j + 1 : j;
#endif
}
#endif
}  // namespace prompt_moe
