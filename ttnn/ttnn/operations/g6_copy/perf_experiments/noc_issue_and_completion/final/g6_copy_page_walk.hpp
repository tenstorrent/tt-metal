// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace g6_copy {

// A block's pages [block_first, block_first + block_len) move as one NoC transfer per bank run (pages
// p, p + num_banks, ... sit contiguously in one bank). Runs are walked starting at run
// walk_rotation % num_runs (cores start on different banks) and land back to back in L1 in walk
// order, so the reader and the writer must walk a block with the same arguments.

template <typename Accessor>
FORCE_INLINE uint32_t num_runs_of(const Accessor& accessor, uint32_t block_len) {
    const uint32_t num_banks = accessor.contiguous_page_stride();
    return block_len < num_banks ? block_len : num_banks;
}

// The first run's index; a 1-run block (every 1-page core) skips the remu.
FORCE_INLINE uint32_t first_run_index(uint32_t walk_rotation, uint32_t num_runs) {
    return num_runs == 1 ? 0 : walk_rotation % num_runs;
}

// Transaction ids are 1..15: a block of more runs falls back to the untagged block barrier.
constexpr uint32_t MAX_TAGGED_RUNS = 15;

// A run that fits one NoC packet takes the one-packet path (no burst loop).
template <bool IsRead>
FORCE_INLINE void issue(uint64_t noc_addr, uint32_t l1_addr, uint32_t bytes) {
    if (bytes <= NOC_MAX_BURST_SIZE) {
        if constexpr (IsRead) {
            noc_async_read_one_packet(noc_addr, l1_addr, bytes);
        } else {
            noc_async_write_one_packet(l1_addr, noc_addr, bytes);
        }
    } else {
        if constexpr (IsRead) {
            noc_async_read(noc_addr, l1_addr, bytes);
        } else {
            noc_async_write(l1_addr, noc_addr, bytes);
        }
    }
}

// The writer arms a block's first write before it waits on the CB: it computes the first run and
// programs the write command buffer with it (one-packet set_state), so after the wait the write is
// a single with_state trigger. Address math, the contiguity query and the command-buffer setup all
// hide under the reader's DRAM read latency. bytes == 0: not armed (the run exceeds one packet).
struct ArmedWrite {
    uint32_t bytes;
    uint32_t addr_lo;
};

template <typename Accessor>
FORCE_INLINE ArmedWrite
arm_first_write(const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t walk_rotation) {
    const uint32_t page = block_first + first_run_index(walk_rotation, num_runs_of(accessor, block_len));
    const uint32_t bytes =
        accessor.num_contiguous_pages(page, block_first + block_len) * accessor.get_aligned_page_size();
    if (bytes > NOC_MAX_BURST_SIZE) {
        return {0, 0};
    }
    const uint64_t noc_addr = accessor.get_noc_addr(page);
    noc_async_write_one_packet_set_state(noc_addr, bytes);
    return {bytes, static_cast<uint32_t>(noc_addr)};
}

// Moves a whole block between DRAM and L1 at l1_base, every run untagged. skip_first_bytes != 0
// (writer only): the caller already fired the first run, skip_first_bytes long, from the armed state.
template <bool IsRead, typename Accessor>
FORCE_INLINE void transfer_block(
    const Accessor& accessor,
    uint32_t block_first,
    uint32_t block_len,
    uint32_t walk_rotation,
    uint32_t l1_base,
    uint32_t skip_first_bytes = 0) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    // A run must stop at this block's end: bank contiguity continues into other blocks and other cores.
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs = num_runs_of(accessor, block_len);
    uint32_t k = first_run_index(walk_rotation, num_runs);
    uint32_t l1_addr = l1_base;
    uint32_t i = 0;
    if (skip_first_bytes != 0) {
        l1_addr += skip_first_bytes;
        i = 1;
        if (++k == num_runs) {
            k = 0;
        }
    }
    for (; i < num_runs; ++i) {
        const uint32_t page = block_first + k;
        const uint32_t run_bytes = accessor.num_contiguous_pages(page, block_end) * page_bytes;
        issue<IsRead>(accessor.get_noc_addr(page), l1_addr, run_bytes);
        l1_addr += run_bytes;
        if (++k == num_runs) {
            k = 0;
        }
    }
}

// Reader, multi-run block: run i carries transaction id i + 1, so the runs retire one by one.
template <typename Accessor>
FORCE_INLINE void read_runs_tagged(
    const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t walk_rotation, uint32_t l1_base) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs = num_runs_of(accessor, block_len);
    uint32_t k = first_run_index(walk_rotation, num_runs);
    uint32_t l1_addr = l1_base;
    for (uint32_t i = 0; i < num_runs; ++i) {
        const uint32_t page = block_first + k;
        const uint32_t run_bytes = accessor.num_contiguous_pages(page, block_end) * page_bytes;
        noc_async_read_set_trid(i + 1);
        issue<true>(accessor.get_noc_addr(page), l1_addr, run_bytes);
        l1_addr += run_bytes;
        if (++k == num_runs) {
            k = 0;
        }
    }
    noc_async_read_set_trid(0);  // later reads go out untagged
}

// Reader, multi-run block: wait for run i alone and push its pages, in walk order, so the writer
// starts on run 0 while runs 1.. are still on the wire.
template <typename Accessor>
FORCE_INLINE void retire_runs_tagged(
    const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t walk_rotation, uint32_t cb) {
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs = num_runs_of(accessor, block_len);
    uint32_t k = first_run_index(walk_rotation, num_runs);
    for (uint32_t i = 0; i < num_runs; ++i) {
        const uint32_t run = accessor.num_contiguous_pages(block_first + k, block_end);
        noc_async_read_barrier_with_trid(i + 1);
        cb_push_back(cb, run);
        if (++k == num_runs) {
            k = 0;
        }
    }
}

// Writer twin of retire_runs_tagged: wait for run i (pages landed so far, in walk order), write it.
template <typename Accessor>
FORCE_INLINE void write_runs_as_they_land(
    const Accessor& accessor,
    uint32_t block_first,
    uint32_t block_len,
    uint32_t walk_rotation,
    uint32_t cb,
    ArmedWrite armed) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs = num_runs_of(accessor, block_len);
    uint32_t k = first_run_index(walk_rotation, num_runs);
    uint32_t landed = 0;
    uint32_t l1_addr = 0;
    for (uint32_t i = 0; i < num_runs; ++i) {
        const uint32_t page = block_first + k;
        const uint32_t run = accessor.num_contiguous_pages(page, block_end);
        landed += run;
        cb_wait_front(cb, landed);
        if (i == 0) {
            l1_addr = get_read_ptr(cb);
        }
        if (i == 0 && armed.bytes != 0) {
            noc_async_write_one_packet_with_state(l1_addr, armed.addr_lo);
        } else {
            issue<false>(accessor.get_noc_addr(page), l1_addr, run * page_bytes);
        }
        l1_addr += run * page_bytes;
        if (++k == num_runs) {
            k = 0;
        }
    }
}

}  // namespace g6_copy
