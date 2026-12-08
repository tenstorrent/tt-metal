// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split perf experiment A — source-owner copy (permute regime, x in L1).
//
// Every x page is handled by the core whose L1 holds it (L1-interleaved: the bank's core;
// sharded: the shard owner). The page is NoC-written to its destination piece page straight
// from its local L1 address: no NoC read, no CB, no cross-RISC handoff. The same source runs
// on BRISC (NoC1) and/or NCRISC (NoC0); each RISC gets its own list of runs.
//
// Raw dataflow API: no kernel_lib helper covers "write my resident pages to a permuted
// destination" (the op's reader/writer use raw noc_async_read_page/noc_async_write_page too,
// and there is no CB here to hand to a helper). Mechanism exploited: the source is local L1,
// so the read half of the op (NoC read + read barrier + CB push/wait) disappears.
//
// Run (per-core RT): pages p0, p0 + pstride, ..., n of them, at local L1 addresses
// x_addr + off0, + apsz, + 2*apsz, ... (one run per core for interleaved and height-sharded x).
//
// Destination address (CT DST_MODE):
//   0  piece TensorAccessor (same software path as the op's writer), destination decoded
//      per page from p (constant divisions).
//   1  host-precomputed per page: (virtual x | y << 16, offset from piece base | k << 24) in
//      the per-core RT args after the run table; the kernel only adds the piece base address.
//
// CT args: [0] A_d, [1] inner, [2] page_bytes, [3] num_groups, [4] x_apsz, [5] DST_MODE,
//          [6..13] piece table CT (g6_split_pieces.hpp), [14..] PIECE_ACC_GROUPS x TensorAccessorArgs
// Common RT: [0] x_addr, [1..K] piece addresses, then piece table tail
// Per-core RT: [0] n_runs, then n_runs x (p0, pstride, n, off0), then (mode 1) 2 words per page

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../../kernels/g6_split_pieces.hpp"

void kernel_main() {
    constexpr uint32_t A_d = get_compile_time_arg_val(0);
    constexpr uint32_t inner = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t num_groups = get_compile_time_arg_val(3);
    constexpr uint32_t x_apsz = get_compile_time_arg_val(4);
    constexpr uint32_t dst_mode = get_compile_time_arg_val(5);
    using Pieces = PieceTable<6, 1>;
    constexpr uint32_t K = Pieces::K;
    constexpr auto acc0 = TensorAccessorArgs<6 + PIECE_TABLE_CT_ARGS>();
    constexpr auto acc1 = TensorAccessorArgs<acc0.next_compile_time_args_offset()>();
    constexpr auto acc2 = TensorAccessorArgs<acc1.next_compile_time_args_offset()>();
    constexpr auto acc3 = TensorAccessorArgs<acc2.next_compile_time_args_offset()>();
    constexpr uint32_t slab = A_d * inner;
    constexpr uint32_t table_mode = get_compile_time_arg_val(6 + 1);
    constexpr uint32_t len_reg = get_compile_time_arg_val(6 + 2);
    constexpr uint32_t len_last = get_compile_time_arg_val(6 + 3);

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n_runs = get_arg_val<uint32_t>(0);

    if constexpr (dst_mode == 1) {
        uint32_t a = 1 + 4 * n_runs;
        for (uint32_t run = 0; run < n_runs; ++run) {
            const uint32_t n = get_arg_val<uint32_t>(1 + 4 * run + 2);
            uint32_t src = x_addr + get_arg_val<uint32_t>(1 + 4 * run + 3);
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t xy = get_arg_val<uint32_t>(a);
                const uint32_t ko = get_arg_val<uint32_t>(a + 1);
                a += 2;
                const uint32_t dst = Pieces::addr(ko >> 24) + (ko & 0x00FFFFFFu);
                noc_async_write(src, get_noc_addr(xy & 0xFFFFu, xy >> 16, dst), page_bytes);
                src += x_apsz;
            }
        }
    } else {
        for (uint32_t run = 0; run < n_runs; ++run) {
            uint32_t p = get_arg_val<uint32_t>(1 + 4 * run + 0);
            const uint32_t pstride = get_arg_val<uint32_t>(1 + 4 * run + 1);
            const uint32_t n = get_arg_val<uint32_t>(1 + 4 * run + 2);
            uint32_t src = x_addr + get_arg_val<uint32_t>(1 + 4 * run + 3);
            for (uint32_t t = 0; t < n; ++t) {
                // p = (o*A_d + i)*inner + r; piece k covers i in [S_k, S_k + Lt_k)
                const uint32_t o = p / slab;
                const uint32_t rem = p - o * slab;
                const uint32_t i = rem / inner;
                const uint32_t r = rem - i * inner;
                uint32_t k, j, lt;
                if constexpr (table_mode == 0) {
                    constexpr uint32_t L = len_reg;
                    k = i / L;
                    if (k > K - 1) {
                        k = K - 1;
                    }
                    j = i - k * L;
                    lt = (k + 1 < K) ? L : len_last;
                } else {
                    k = 0;
                    uint32_t start = 0;
                    while (k + 1 < K && i >= start + Pieces::len(k)) {
                        start += Pieces::len(k);
                        ++k;
                    }
                    j = i - start;
                    lt = Pieces::len(k);
                }
                const uint32_t q = (o * lt + j) * inner + r;
                with_piece_accessor<num_groups>(
                    acc0, acc1, acc2, acc3, Pieces::group(k), Pieces::addr(k), Pieces::apsz(k), [&](const auto& acc) {
                        noc_async_write(src, acc.get_noc_addr(q), page_bytes);
                    });
                src += x_apsz;
                p += pstride;
            }
        }
    }
    noc_async_write_barrier();
}
