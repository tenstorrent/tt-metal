// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// pone rebuild at bind (tt/p_views.py KVCache.rebuild_all, PONE_STORE_REBUILD_BATCH=1): DMA-only copy of contiguous row
// RUNS into K destination tensors (the replicated views of several sources), one dispatch for a whole staging piece:
//   dst_{k_j}[d0_j + i] = src[s0_j + i]   for i < n_j, runs j < J
// bytes as they are (ROW_B a row). Eager only (a bind, outside every trace): the runs are runtime values, the program
// one per (K, JMAX, cores, geometries).
//   common runtime args: [src, J, dst_0 .. dst_{K-1}, (k, s0, d0, n) x JMAX]   (runs past J ignored; unused dsts repeat
//   dst_0)
// Rows of the concatenated runs go round-robin to the cores (row t of the concatenation on core t % NCORES), G in
// flight.
// RUNS_DEV (compile-time, after the accessors; pone rebuild lever 1, PONE_STORE_REBUILD_TRACE=1): the runs from a
// DEVICE table instead (a captured rebuild piece replays with this piece's runs):
//   common runtime args: [src, runs, dst_0 .. dst_{K-1}]
//   runs  uint32 ROW_MAJOR [1, H + 4 JMAX] (one page): word 0 = J, words [H + 4 j, H + 4 j + 4) = (k, s0, d0, n)

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t NCORES = get_compile_time_arg_val(0);
    constexpr uint32_t cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_B = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t JMAX = get_compile_time_arg_val(5);
    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t RUNS_DEV = get_compile_time_arg_val(dst_args.next_compile_time_args_offset());
    constexpr auto runs_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset() + 1>();
    constexpr uint32_t H = 16;  // (the runs table's header words: word 0 = J; keeps the runs 64-byte aligned)
    constexpr uint32_t TAB_W = H + 4 * JMAX;
    constexpr uint32_t TAB_B = RUNS_DEV ? ((TAB_W * 4 + 63) / 64) * 64 : 0;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_src = get_common_arg_val<uint32_t>(0);
    Noc noc;
    const auto src_acc = TensorAccessor(src_args, a_src, ROW_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
    uint32_t J;
    if constexpr (RUNS_DEV) {
        const auto runs_acc = TensorAccessor(runs_args, get_common_arg_val<uint32_t>(1), TAB_W * 4);
        noc.async_read(runs_acc, cb, TAB_W * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        J = tab[0];
    } else {
        J = get_common_arg_val<uint32_t>(1);
    }
    uint32_t off = 0;  // rows of the runs before run j
    for (uint32_t j = 0; j < J && j < JMAX; ++j) {
        uint32_t k, s0, d0, n;
        if constexpr (RUNS_DEV) {
            k = tab[H + 4 * j];
            s0 = tab[H + 4 * j + 1];
            d0 = tab[H + 4 * j + 2];
            n = tab[H + 4 * j + 3];
        } else {
            const uint32_t w = 2 + K + 4 * j;
            k = get_common_arg_val<uint32_t>(w);
            s0 = get_common_arg_val<uint32_t>(w + 1);
            d0 = get_common_arg_val<uint32_t>(w + 2);
            n = get_common_arg_val<uint32_t>(w + 3);
        }
        const auto dst_acc = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(2 + k), ROW_B);
        uint32_t i = (core + NCORES - (off % NCORES)) % NCORES;  // this core's first row of the run
        while (i < n) {
            uint32_t g = 0;
            for (uint32_t ii = i; g < G && ii < n; ++g, ii += NCORES) {
                noc.async_read(
                    src_acc, cb, ROW_B, {.page_id = s0 + ii, .offset_bytes = 0}, {.offset_bytes = TAB_B + g * ROW_B});
            }
            noc.async_read_barrier();
            g = 0;
            for (uint32_t ii = i; g < G && ii < n; ++g, ii += NCORES) {
                noc.async_write(
                    cb, dst_acc, ROW_B, {.offset_bytes = TAB_B + g * ROW_B}, {.page_id = d0 + ii, .offset_bytes = 0});
            }
            noc.async_write_barrier();
            i += G * NCORES;
        }
        off += n;
    }
}
