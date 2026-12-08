// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split source-owner copy (Perf 1) — permute regime, x in L1 (interleaved or sharded).
//
// Every x page is handled by the core whose L1 holds it (L1-interleaved: the bank's core;
// sharded: the shard owner) and NoC-written to its destination piece page straight from
// its local L1 address: no NoC read, no CB, no cross-RISC handoff. The same source runs on
// BRISC (NoC1) and NCRISC (NoC0); a core's pages are split between them (BRISC takes the
// larger half, one-page cores use BRISC only) so two write streams are in flight.
//
// Measured (Perf 1, changelog.md): tile_small 702 -> 461 ns, tile_hs_in 720 -> 219 ns,
// tile_l1_to_dram 1494 -> 1108 ns, 512-1024-tile L1 cells 2-12x; the reader -> CB -> writer
// path (g6_split_reader/writer.cpp) stays for DRAM inputs, which have no owner core.
//
// Raw dataflow API: kernel_lib has no helper for "write my resident pages to a permuted
// destination", and with no CB there is nothing for a stream helper to wrap.
//
// Run (per-core RT): pages p0, p0 + pstride, ..., n of them, at local L1 addresses
// x_addr + off0, + x_apsz, + 2*x_apsz, ...  Destination decoded per page from p with the
// same piece table / accessor groups as the permute writer (g6_split_pieces.hpp).
//
// CT args: [0] A_d, [1] inner, [2] page_bytes, [3] num_groups, [4] x_apsz, [5] unused (0),
//          [6..13] piece table CT block, [14..] PIECE_ACC_GROUPS x TensorAccessorArgs
// Common RT: [0] x_addr, [1..K] piece addresses, then piece table tail
// Per-core RT: [0] n_runs, then n_runs x (p0, pstride, n, off0)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_split_pieces.hpp"
#include "g6_split_zones.hpp"

void kernel_main() {
    constexpr uint32_t A_d = get_compile_time_arg_val(0);
    constexpr uint32_t inner = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t num_groups = get_compile_time_arg_val(3);
    constexpr uint32_t x_apsz = get_compile_time_arg_val(4);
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

    {
        G6_ZONE("owner_issue");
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
    G6_ZONE("owner_barrier");
    noc_async_write_barrier();
}
