// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker compute of gdn_in: one row tile (in0, k_tiles BF16 tiles, pushed kb at a time by the writer) times
// this core's weight columns (in1, streamed chunk by chunk), FP32 accumulation in dest, nc output tiles per chunk.
// GDN_MM_SLICES (with GDN_MM_CT; in1 holds all the chunks): in0 comes in slices of k_tiles / GDN_MM_SLICES tiles, each
// at its place, in the order that the pages of CB GDN_MM_ORDER name; one order for every pass, so the sums are
// reproducible. Compile-time args: 0 in0 cb, 1 in1 cb, 2 out cb, 3 k_tiles, 4 kb, 5 chunks, 6 nc, 7 do_mm.

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"

// the fp32 tiles of dest: 4, or 8 where the program's compute config takes dest whole
#ifndef GDN_MM_DEST
#define GDN_MM_DEST 4
#endif

void kernel_main() {
    constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t c_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t c_out = get_compile_time_arg_val(2);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t kb = get_compile_time_arg_val(4);
    constexpr uint32_t chunks = get_compile_time_arg_val(5);
    constexpr uint32_t nc = get_compile_time_arg_val(6);
    constexpr uint32_t do_mm = get_compile_time_arg_val(7);
    static_assert(k_tiles % kb == 0 && nc <= GDN_MM_DEST, "whole K blocks; as many outputs as fp32 dest tiles");
    if constexpr (do_mm) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(c_in0, c_in1, c_out);
#if defined(GDN_MM_CT)
        // one call per K tile covers the nc output columns (the weight tiles k x [0, nc) are contiguous in the block)
        matmul_block_init(c_in0, c_in1, 0, nc, 1, kb);
#else
        matmul_block_init(c_in0, c_in1, 0, 1, 1, 1);
#endif
        DataflowBuffer in0(c_in0);
        DataflowBuffer in1(c_in1);
        DataflowBuffer out(c_out);
        for (uint32_t c = 0; c < chunks; ++c) {
            tile_regs_acquire();
#if defined(GDN_MM_SLICES)
            constexpr uint32_t slice = k_tiles / GDN_MM_SLICES;
            static uint32_t starts[GDN_MM_SLICES];
            for (uint32_t s = 0; s < GDN_MM_SLICES; ++s) {
                if (c == 0) {
                    cb_wait_front(GDN_MM_ORDER, s + 1);
                    starts[s] = read_tile_value(GDN_MM_ORDER, s, 0) * slice;
                    in0.wait_front((s + 1) * slice);
                }
                const uint32_t k0 = starts[s];
                in1.wait_front((c * k_tiles + k0 + slice) * nc);
                for (uint32_t k = k0; k < k0 + slice; ++k) {
                    matmul_block(c_in0, c_in1, k, (c * k_tiles + k) * nc, 0, 0, nc, 1, kb);
                }
            }
#else
            for (uint32_t k = 0; k < k_tiles; k += kb) {
                if (c == 0) {
                    in0.wait_front(k + kb);
                }
                in1.wait_front(kb * nc);
                for (uint32_t kk = 0; kk < kb; ++kk) {
#if defined(GDN_MM_CT)
                    matmul_block(c_in0, c_in1, k + kk, kk * nc, 0, 0, nc, 1, kb);
#else
                    for (uint32_t j = 0; j < nc; ++j) {
                        matmul_block(c_in0, c_in1, k + kk, kk * nc + j, j, 0, 1, 1, 1);
                    }
#endif
                }
                in1.pop_front(kb * nc);
            }
#endif
            tile_regs_commit();
            out.reserve_back(nc);
            tile_regs_wait();
            for (uint32_t j = 0; j < nc; ++j) {
                pack_tile(j, c_out);
            }
            tile_regs_release();
            out.push_back(nc);
        }
        in0.pop_front(k_tiles);
#if defined(GDN_MM_SLICES)
        in1.pop_front(chunks * k_tiles * nc);
        cb_pop_front(GDN_MM_ORDER, GDN_MM_SLICES);
#endif
    }
}
