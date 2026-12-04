// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace g6_copy {

// noc_issue_and_completion: a run that fits one NoC packet takes the one-packet path (no burst loop).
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

// Moves the pages [block_first, block_first + block_len) between DRAM and the L1 region at l1_base,
// one NoC transfer per bank run (pages p, p + num_banks, ... sit contiguously in one bank).
// A page's L1 slot follows walk order, not page order, so the reader and the writer must both walk
// through this function with the same arguments.
// noc_issue_and_completion (prearm): the first run of a block, the one transfer_block issues first.
// The writer computes it and programs the write command buffer with it (one-packet set_state) BEFORE
// it waits on the CB, so after the wait the write is one with_state trigger: address math, the
// contiguity query and the command-buffer setup all hide under the reader's DRAM read latency.
struct FirstRun {
    uint64_t noc_addr;
    uint32_t bytes;
};

template <typename Accessor>
FORCE_INLINE FirstRun
first_run(const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t walk_rotation) {
    const uint32_t num_banks = accessor.contiguous_page_stride();
    const uint32_t num_runs = block_len < num_banks ? block_len : num_banks;
    const uint32_t k = num_runs == 1 ? 0 : walk_rotation % num_runs;
    const uint32_t page = block_first + k;
    return {
        accessor.get_noc_addr(page),
        accessor.num_contiguous_pages(page, block_first + block_len) * accessor.get_aligned_page_size()};
}

// skip_first_bytes != 0: the first run (skip_first_bytes long) was already issued by the caller.
template <bool IsRead, typename Accessor>
FORCE_INLINE void transfer_block(
    const Accessor& accessor,
    uint32_t block_first,
    uint32_t block_len,
    uint32_t walk_rotation,
    uint32_t l1_base,
    uint32_t skip_first_bytes = 0) {
    // The bank stride of the accessor's default page size; the CB page size matches it on the host.
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    // A run must stop at this block's end: bank contiguity continues into other blocks and other cores.
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_banks = accessor.contiguous_page_stride();
    const uint32_t num_runs = block_len < num_banks ? block_len : num_banks;

    // noc_issue_and_completion: a 1-run block (every 1-page core) skips the remu.
    uint32_t k = num_runs == 1 ? 0 : walk_rotation % num_runs;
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

// noc_issue_and_completion (runpush): per-run transaction ids, so a block's runs retire one by one.
template <typename Accessor>
FORCE_INLINE void read_runs_tagged(
    const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t walk_rotation, uint32_t l1_base) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs =
        block_len < accessor.contiguous_page_stride() ? block_len : accessor.contiguous_page_stride();
    uint32_t k = walk_rotation % num_runs;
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

template <typename Accessor>
FORCE_INLINE void retire_runs_tagged(
    const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t walk_rotation, uint32_t cb) {
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs =
        block_len < accessor.contiguous_page_stride() ? block_len : accessor.contiguous_page_stride();
    uint32_t k = walk_rotation % num_runs;
    for (uint32_t i = 0; i < num_runs; ++i) {
        const uint32_t run = accessor.num_contiguous_pages(block_first + k, block_end);
        noc_async_read_barrier_with_trid(i + 1);
        cb_push_back(cb, run);
        if (++k == num_runs) {
            k = 0;
        }
    }
}

// Writer twin: wait for run i (cumulative pages in walk order), then write it. The first run may
// have been armed by the caller (armed_bytes != 0, set_state done; addr_lo is its local address).
template <typename Accessor>
FORCE_INLINE void write_runs_as_they_land(
    const Accessor& accessor,
    uint32_t block_first,
    uint32_t block_len,
    uint32_t walk_rotation,
    uint32_t cb,
    uint32_t armed_bytes,
    uint32_t armed_addr_lo) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_runs =
        block_len < accessor.contiguous_page_stride() ? block_len : accessor.contiguous_page_stride();
    uint32_t k = walk_rotation % num_runs;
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
        const uint32_t run_bytes = run * page_bytes;
        if (i == 0 && armed_bytes != 0) {
            noc_async_write_one_packet_with_state(l1_addr, armed_addr_lo);
        } else {
            issue<false>(accessor.get_noc_addr(page), l1_addr, run_bytes);
        }
        l1_addr += run_bytes;
        if (++k == num_runs) {
            k = 0;
        }
    }
}

// Bank-major enumeration (BANK_AFFINITY): position j walks every page of bank 0 in bank order, then
// bank 1, ... With N pages over B banks, bank b holds n_b = q + (b < r) pages (q = N / B, r = N % B),
// so a core's contiguous j range sits in one bank (two at a boundary) and each block is one long
// run per bank touched instead of one short run per bank. Moves positions [j_first, j_first + len)
// to / from the L1 region at l1_base in j order.
template <bool IsRead, typename Accessor>
FORCE_INLINE void transfer_block_bank_major(
    const Accessor& accessor, uint32_t j_first, uint32_t len, uint32_t tensor_pages, uint32_t l1_base) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t num_banks = accessor.contiguous_page_stride();
    const uint32_t q = tensor_pages / num_banks;
    const uint32_t r = tensor_pages % num_banks;
    const uint32_t big_banks_end = r * (q + 1);  // positions held by the r banks with q + 1 pages

    const uint32_t j_end = j_first + len;
    uint32_t j = j_first;
    uint32_t l1_addr = l1_base;
    while (j < j_end) {
        uint32_t bank, slot, bank_pages;
        if (j < big_banks_end) {
            bank = j / (q + 1);
            slot = j - bank * (q + 1);
            bank_pages = q + 1;
        } else {
            const uint32_t rest = j - big_banks_end;
            bank = r + rest / q;
            slot = rest - (bank - r) * q;
            bank_pages = q;
        }
        const uint32_t want = (j_end - j) < (bank_pages - slot) ? (j_end - j) : (bank_pages - slot);
        const uint32_t page = slot * num_banks + bank;
        // == want when bank pages are contiguous; 1 when the accessor says they are not.
        const uint32_t run = accessor.num_contiguous_pages(page, page + (want - 1) * num_banks + 1);
        const uint32_t run_bytes = run * page_bytes;
        if constexpr (IsRead) {
            noc_async_read(accessor.get_noc_addr(page), l1_addr, run_bytes);
        } else {
            noc_async_write(l1_addr, accessor.get_noc_addr(page), run_bytes);
        }
        l1_addr += run_bytes;
        j += run;
    }
}

// The one walk both kernels call: same arguments on both sides keep a page's L1 slot identical.
template <bool IsRead, typename Accessor>
FORCE_INLINE void walk_block(
    const Accessor& accessor,
    uint32_t block_first,
    uint32_t block_len,
    uint32_t walk_rotation,
    uint32_t bank_major,
    uint32_t tensor_pages,
    uint32_t l1_base) {
    if (bank_major) {
        transfer_block_bank_major<IsRead>(accessor, block_first, block_len, tensor_pages, l1_base);
    } else {
        transfer_block<IsRead>(accessor, block_first, block_len, walk_rotation, l1_base);
    }
}

}  // namespace g6_copy
