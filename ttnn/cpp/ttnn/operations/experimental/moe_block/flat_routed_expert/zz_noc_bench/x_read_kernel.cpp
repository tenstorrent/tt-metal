// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// MEASUREMENT ONLY: the x relay's DRAM read pattern (x_injector_reader.cpp) and DRAM hogs, one program.
// arg 0 role: 0 x reader, 1 hog.
// x reader: x is [rows, H] bf16 row major, DRAM interleaved (a row a page). Per sub-block of MT x 32 rows, per
// super-block j (sbt x 32 columns, 2 KB of a row) the reader takes (g % stride == soff, g counting (sub-block, j)), per
// row tile one chunk of 32 rows: a 2 KB read a row, the rows from a row index (the gather: rows from anywhere), a
// barrier every `batch` chunks. fast 0: TensorAccessor::get_noc_addr + noc_async_read (as the kernel), 1: per-bank NoC
// bases precomputed + noc_async_read_one_packet (its first reads checked against 0's: zone XR-MISMATCH data).
//   args: 1 x address, 2 rows, 3 soff, 4 stride, 5 nsb, 6 mt, 7 batch, 8 fast, 9 idx address
// hog: reads its DRAM bank's pages of the hog buffer (pages bank, bank + 8, ...: interleaved), page_bytes each,
// `inflight` reads then a barrier, `reads` reads in all. args: 1 hog address, 2 bank, 3 pages in its bank, 4 page
// bytes, 5 reads, 6 inflight
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr auto ax = TensorAccessorArgs<0>();
    constexpr auto ai = TensorAccessorArgs<ax.next_compile_time_args_offset()>();
    constexpr auto ah = TensorAccessorArgs<ai.next_compile_time_args_offset()>();
    constexpr uint32_t row_bytes = get_compile_time_arg_val(ah.next_compile_time_args_offset());
    constexpr uint32_t seg = 2048;
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t ring = get_write_ptr(tt::CBIndex::c_0);
    if (role == 0) {
        const uint32_t rows = get_arg_val<uint32_t>(2), soff = get_arg_val<uint32_t>(3),
                       stride = get_arg_val<uint32_t>(4);
        const uint32_t nsb = get_arg_val<uint32_t>(5), mt = get_arg_val<uint32_t>(6), batch = get_arg_val<uint32_t>(7);
        const uint32_t fast = get_arg_val<uint32_t>(8);
        const auto xg = TensorAccessor(ax, get_arg_val<uint32_t>(1), row_bytes);
        // the row index into L1 (one page)
        const uint32_t idx_l1 = get_write_ptr(tt::CBIndex::c_1);
        const auto ig = TensorAccessor(ai, get_arg_val<uint32_t>(9), rows * 4);
        noc_async_read(ig.get_noc_addr(0), idx_l1, rows * 4);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
        uint64_t base[8];
        for (uint32_t b = 0; b < 8; ++b) {
            base[b] = get_noc_addr_from_bank_id<true>(b, get_arg_val<uint32_t>(1));
        }
        // (the fast path's address check: its first 4 reads against the TensorAccessor's)
        uint32_t mism = 0;
        if (fast) {
            const uint32_t chk = get_write_ptr(tt::CBIndex::c_2);
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t row = idx[t * 7 % rows], j = t % nsb;
                noc_async_read(xg.get_noc_addr(row, j * seg), chk, seg);
                noc_async_read_one_packet(base[row & 7] + (row >> 3) * row_bytes + j * seg, chk + seg, seg);
                noc_async_read_barrier();
                for (uint32_t w = 0; w < seg / 4; ++w) {
                    mism += reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chk)[w] !=
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chk + seg)[w];
                }
            }
        }
        {
            DeviceZoneScopedN("XR");
            uint32_t g = 0, in_batch = 0;
            const uint32_t sub_rows = mt * 32, subs = rows / sub_rows;
            for (uint32_t s = 0; s < subs; ++s) {
                for (uint32_t j = 0; j < nsb; ++j, ++g) {
                    if (g % stride != soff) {
                        continue;
                    }
                    for (uint32_t m = 0; m < mt; ++m) {
                        const uint32_t dst = ring + in_batch * 32 * seg, r0 = s * sub_rows + m * 32;
                        if (fast) {
                            for (uint32_t r = 0; r < 32; ++r) {
                                const uint32_t row = idx[r0 + r];
                                noc_async_read_one_packet(
                                    base[row & 7] + (row >> 3) * row_bytes + j * seg, dst + r * seg, seg);
                            }
                        } else {
                            for (uint32_t r = 0; r < 32; ++r) {
                                noc_async_read(xg.get_noc_addr(idx[r0 + r], j * seg), dst + r * seg, seg);
                            }
                        }
                        if (++in_batch == batch) {
                            noc_async_read_barrier();
                            in_batch = 0;
                        }
                    }
                }
            }
            noc_async_read_barrier();
        }
        DeviceTimestampedData("XR-MISMATCH", mism);
    } else {
        const uint32_t bank = get_arg_val<uint32_t>(2), npages = get_arg_val<uint32_t>(3);
        const uint32_t pbytes = get_arg_val<uint32_t>(4), reads = get_arg_val<uint32_t>(5),
                       inflight = get_arg_val<uint32_t>(6);
        const auto hg = TensorAccessor(ah, get_arg_val<uint32_t>(1), pbytes);
        DeviceZoneScopedN("HOG");
        uint32_t p = 0;
        for (uint32_t i = 0; i < reads; ++i) {
            noc_async_read(hg.get_noc_addr(bank + 8 * p), ring + (i % inflight) * pbytes, pbytes);
            p = p + 1 == npages ? 0 : p + 1;
            if ((i + 1) % inflight == 0) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
    }
}
