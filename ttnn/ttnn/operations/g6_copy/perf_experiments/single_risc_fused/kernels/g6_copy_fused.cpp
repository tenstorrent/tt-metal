// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// single_risc_fused: the whole one_block copy of a core's pages on ONE RISC.
//   walk read (bank runs) -> noc_async_read_barrier -> walk write (same walk, same L1 slots)
//   -> noc_async_write_barrier.
// No CB handshake (no reserve/push/wait/pop), no second RISC on the critical path. The CB is used
// only as an L1 allocation (its base address); nothing produces into or consumes from it.
// Raw dataflow: no kernel-lib helper does a fused read+write of DRAM bank runs on one RISC (bypasses
// nothing the op uses: the op's reader/writer are raw dataflow already).
//
// Runtime args: [first_page, num_pages, walk_rotation, l1_byte_offset]. split2 hands each RISC its
// own page range and its own byte offset inside the shared staging region, so the two never touch
// the same L1 bytes and need no synchronization.
// Common runtime args: [src_addr, dst_addr].
//
// Defines:
//   G6SR_CHUNKS=N (N>1)  1-page sub-page pipelining: the page is read as N chunks with trids 1..N;
//                        chunk i is written as soon as trid i lands, while later chunks are in flight.
//   G6SR_PAGE_TRIDS      2..15 pages: page k (walk order) is read with trid k+1 and written as soon
//                        as it lands (per-page pipelining instead of one drain-all read barrier).
//   G6SR_RD_NOC / G6SR_WR_NOC  (kernel built with NOC_MODE DM_DYNAMIC_NOC) reads on one NoC and
//                        writes on the other from the same RISC.
//   G6SR_XNOC            (dedicated mode, no second kernel) reads on noc_index, writes on the other NoC.
//   G6SR_FLUSH_ONLY      end with noc_async_writes_flushed instead of noc_async_write_barrier
//                        (measurement only: NOT a safe end of program, writes may be un-acked).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#if defined(G6SR_WR_NOC)
constexpr uint8_t RD_NOC = G6SR_RD_NOC;
constexpr uint8_t WR_NOC = G6SR_WR_NOC;
#elif defined(G6SR_XNOC)
// Dedicated NoC mode, NO kernel on the other RISC: this RISC reads on its own NoC and writes on the
// other one (whose command buffers noc_init already programmed, and whose owner RISC is idle this
// program). The software counters of the borrowed NoC are synced from the NIU at kernel start.
#define RD_NOC noc_index
#define WR_NOC (1 - noc_index)
#else
#define RD_NOC noc_index
#define WR_NOC noc_index
#endif

// The op's bank-run walk (g6_copy_page_walk.hpp transfer_block), with the NoC as a parameter.
template <bool IsRead, typename Accessor>
FORCE_INLINE void walk(
    const Accessor& acc, uint32_t first, uint32_t len, uint32_t rotation, uint32_t l1_base, uint8_t noc) {
    const uint32_t page_bytes = acc.get_aligned_page_size();
    const uint32_t end = first + len;
    const uint32_t num_banks = acc.contiguous_page_stride();
    const uint32_t num_runs = len < num_banks ? len : num_banks;
    uint32_t k = rotation % num_runs;
    uint32_t l1 = l1_base;
    for (uint32_t i = 0; i < num_runs; ++i) {
        const uint32_t page = first + k;
        const uint32_t run_bytes = acc.num_contiguous_pages(page, end) * page_bytes;
        if constexpr (IsRead) {
            noc_async_read(acc.get_noc_addr(page, 0, noc), l1, run_bytes, noc);
        } else {
            noc_async_write(l1, acc.get_noc_addr(page, 0, noc), run_bytes, noc);
        }
        l1 += run_bytes;
        if (++k == num_runs) {
            k = 0;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_page = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rotation = get_arg_val<uint32_t>(2);
    const uint32_t l1_offset = get_arg_val<uint32_t>(3);
    if (num_pages == 0) {
        return;
    }

#if defined(G6SR_XNOC)
    // Only the counters noc_async_write / noc_async_write_barrier use (non-posted writes) on the
    // borrowed NoC: the full noc_local_state_init (5 NIU reads) measured ~24 ns on the 1-page cell.
    noc_nonposted_writes_num_issued[WR_NOC] = NOC_STATUS_READ_REG(WR_NOC, NIU_MST_NONPOSTED_WR_REQ_SENT);
    noc_nonposted_writes_acked[WR_NOC] = NOC_STATUS_READ_REG(WR_NOC, NIU_MST_WR_ACK_RECEIVED);
#endif
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    const uint32_t l1_base = get_write_ptr(cb_page_staging) + l1_offset;

#if defined(G6SR_CHUNKS) && G6SR_CHUNKS > 1
    if (num_pages == 1) {
        const uint32_t page_bytes = src.get_aligned_page_size();
        // Chunks start on 64 B (DRAM alignment) boundaries; the last one takes the remainder.
        // The host only defines G6SR_CHUNKS when page_bytes >= 64 * G6SR_CHUNKS.
        const uint32_t chunk = (page_bytes / G6SR_CHUNKS) & ~63u;
        const uint64_t src_noc = src.get_noc_addr(first_page, 0, RD_NOC);
        const uint64_t dst_noc = dst.get_noc_addr(first_page, 0, WR_NOC);
        for (uint32_t c = 0; c < G6SR_CHUNKS; ++c) {
            const uint32_t len = c + 1 < G6SR_CHUNKS ? chunk : page_bytes - c * chunk;
            noc_async_read_set_trid(c + 1, RD_NOC);
            noc_async_read(src_noc + c * chunk, l1_base + c * chunk, len, RD_NOC);
        }
        noc_async_read_set_trid(0, RD_NOC);
        for (uint32_t c = 0; c < G6SR_CHUNKS; ++c) {
            const uint32_t len = c + 1 < G6SR_CHUNKS ? chunk : page_bytes - c * chunk;
            noc_async_read_barrier_with_trid(c + 1, RD_NOC);
            noc_async_write(l1_base + c * chunk, dst_noc + c * chunk, len, WR_NOC);
        }
        noc_async_write_barrier(WR_NOC);
        return;
    }
#endif

#if defined(G6SR_PAGE_TRIDS)
    if (num_pages >= 2 && num_pages <= 15) {
        const uint32_t page_bytes = src.get_aligned_page_size();
        const uint32_t rot = walk_rotation % num_pages;
        uint32_t k = rot;
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_read_set_trid(i + 1, RD_NOC);
            noc_async_read(src.get_noc_addr(first_page + k, 0, RD_NOC), l1_base + i * page_bytes, page_bytes, RD_NOC);
            if (++k == num_pages) {
                k = 0;
            }
        }
        noc_async_read_set_trid(0, RD_NOC);
        k = rot;
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_read_barrier_with_trid(i + 1, RD_NOC);
            noc_async_write(l1_base + i * page_bytes, dst.get_noc_addr(first_page + k, 0, WR_NOC), page_bytes, WR_NOC);
            if (++k == num_pages) {
                k = 0;
            }
        }
        noc_async_write_barrier(WR_NOC);
        return;
    }
#endif

    walk<true>(src, first_page, num_pages, walk_rotation, l1_base, RD_NOC);
    noc_async_read_barrier(RD_NOC);
    walk<false>(dst, first_page, num_pages, walk_rotation, l1_base, WR_NOC);
#if defined(G6SR_FLUSH_ONLY)
    noc_async_writes_flushed(WR_NOC);
#else
    noc_async_write_barrier(WR_NOC);
#endif
}
