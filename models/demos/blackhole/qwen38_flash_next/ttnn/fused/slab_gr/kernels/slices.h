// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The sliced GR programs (down_*, up_*): a core serves one slice (a branch's half: 10 hidden tiles) of the row tiles of
// its group.  The slice's cores share its weight block.
#pragma once
#include "streams.h"

// Runtime arguments from `arg`: is this the reading core, its NoC x, y, the number of rectangles, then x0, y0, x1, y1,
// receivers. Every core of the slice reads a share of the block (barrier the reads) and `share` sends it to the other
// cores, one by one: fifteen overlapping multicasts wait for each other's paths five times as long.  The writers do it,
// on the NoC without the row reads. Runtime arguments from `arg`: this core's place in the slice, the slice's NoC xs,
// then its ys.
struct WeightBlock {
    static constexpr uint32_t XS = 3, YS = 5, CORES = XS * YS;
    uint32_t cb, tiles, arg, self, l1, flag_addr;

    uint32_t share_first(uint32_t core) const { return core * tiles / CORES; }

    template <typename Accessor>
    WeightBlock(
        uint32_t cb,
        const Accessor& weight,
        uint32_t first,
        uint32_t rows,
        uint32_t columns,
        uint32_t stride,
        uint32_t semaphore,
        uint32_t arg) :
        cb(cb), tiles(rows * columns), arg(arg), self(get_arg_val<uint32_t>(arg)), flag_addr(get_semaphore(semaphore)) {
        cb_reserve_back(cb, tiles);
        l1 = get_write_ptr(cb);
        const uint32_t bytes = get_tile_size(cb);
        for (uint32_t i = share_first(self); i < share_first(self + 1); ++i) {
            noc_async_read(weight.get_noc_addr(first + i / columns * stride + i % columns), l1 + i * bytes, bytes);
        }
    }
    void share() const {
        const uint32_t bytes = get_tile_size(cb), at = l1 + share_first(self) * bytes,
                       size = (share_first(self + 1) - share_first(self)) * bytes;
        const auto to = [&](uint32_t core, uint32_t addr) {
            return get_noc_addr(
                get_arg_val<uint32_t>(arg + 1 + core % XS), get_arg_val<uint32_t>(arg + 1 + XS + core / XS), addr);
        };
        for (uint32_t i = 1; i < CORES; ++i) {  // each core starts at another peer
            const uint32_t core = (self + i) % CORES;
            if (size) {
                noc_async_write(at, to(core, at), size);
            }
            noc_semaphore_inc(to(core, flag_addr), 1);
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr), CORES - 1);
        cb_push_back(cb, tiles);
    }
};

// The sum over the members of a group, writer side: row r's partial tiles go to member r % MEMBERS, into slot `self` of
// its sum buffer; that member's compute adds the slots half a round of rows later (`sums` in both kernels), so that
// neither a member that lags nor a buffer still in use holds the others up.  Semaphores: `arrived`, then one per
// member: the rows it has reduced.
template <uint32_t MEMBERS, uint32_t TILES, uint32_t CB_PART, uint32_t CB_SUM, uint32_t SEM_ARRIVED>
struct GroupSum {
    static constexpr uint32_t bytes = get_tile_size(CB_PART);
    uint32_t self, xy;  // the members' NoC x, y start at runtime argument xy
    uint32_t base = get_write_ptr(CB_SUM);

    uint64_t at(uint32_t member, uint32_t addr) const {
        return get_noc_addr(get_arg_val<uint32_t>(xy + 2 * member), get_arg_val<uint32_t>(xy + 2 * member + 1), addr);
    }
    void send(uint32_t r) const {
        const uint32_t member = r % MEMBERS;
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARRIVED + 1 + member)), r / MEMBERS);
        cb_wait_front(CB_PART, TILES);
        noc_async_write(get_read_ptr(CB_PART), at(member, base + self * TILES * bytes), TILES * bytes);
        noc_semaphore_inc(at(member, get_semaphore(SEM_ARRIVED)), 1);
        noc_async_writes_flushed();
        cb_pop_front(CB_PART, TILES);
    }
    // the rows to reduce after sending row r of `count`
    template <typename Reduce>
    void sums(uint32_t r, uint32_t count, Reduce&& reduce) const {
        for (uint32_t q = r < MEMBERS / 2 ? 0 : r - MEMBERS / 2; q < count && (q + MEMBERS / 2 == r || r + 1 == count);
             ++q) {
            if (q % MEMBERS == self) {
                reduce(q);
            }
        }
    }
    void collect(uint32_t r) const {
        cb_reserve_back(CB_SUM, MEMBERS * TILES);
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARRIVED)), (r / MEMBERS + 1) * MEMBERS);
        cb_push_back(CB_SUM, MEMBERS * TILES);
    }
    void release() const {  // once compute has packed the sum
        for (uint32_t m = 0; m < MEMBERS; ++m) {
            noc_semaphore_inc(at(m, get_semaphore(SEM_ARRIVED + 1 + self)), 1);
        }
    }
};
