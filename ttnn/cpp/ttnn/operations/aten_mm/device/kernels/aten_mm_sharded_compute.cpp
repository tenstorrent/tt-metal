// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm, height-sharded mode — compute.
//
// The core's rows of A (mt tile-rows x kt), of the residual and of the output (mt x nt) are its shards, waited /
// reserved whole and addressed directly (tile (r, c) at r * width + c). Per B chunk (nc columns, the reader's ring)
// and per output tile-row, the chunk's columns go in sub-blocks of at most w_max tiles (nc split evenly), each:
// DEST seeded with residual + bias row (one FPU add: the residual in SrcA, the bias row broadcast from SrcB), or the
// residual, or the bias row alone (exact bfloat16 values in fp32 DEST), then the whole K's tile products accumulated
// onto it (matmul_block), then packed once to the output's slot (relu: the packer's own), as the interleaved
// epilogue rounds (aten_mm_compute.cpp epi_seed_dest / panel_rows_epi_chunk).
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t mt = get_named_compile_time_arg_val("mt");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t nt = get_named_compile_time_arg_val("nt");
    constexpr uint32_t nc = get_named_compile_time_arg_val("nc");
    constexpr uint32_t num_chunks = get_named_compile_time_arg_val("num_chunks");
    constexpr uint32_t w_max = get_named_compile_time_arg_val("w_max");
    constexpr uint32_t chunk_tiles = get_named_compile_time_arg_val("chunk_tiles");
    constexpr bool transpose_b = get_named_compile_time_arg_val("transpose_b") != 0;
    constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
    constexpr bool has_residual = get_named_compile_time_arg_val("has_residual") != 0;
    constexpr bool relu = get_named_compile_time_arg_val("relu") != 0;
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_b = get_named_compile_time_arg_val("cb_b");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t groups = (nc + w_max - 1) / w_max;
    constexpr uint32_t bias0 = kt * nc;  // the chunk's bias tiles follow its B tiles

    // Matmul maps in0 -> SrcB and in1 -> SrcA: boot once with SrcOrder::Reverse.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out);

    cb_wait_front(cb_a, mt * kt);
    if constexpr (has_residual) {
        cb_wait_front(cb_res, mt * nt);
    }
    cb_reserve_back(cb_out, mt * nt);
    pack_reconfig_data_format(cb_out);
    PACK((llk_pack_reconfig_l1_acc(0)));
    if constexpr (relu) {
        PACK((llk_pack_relu_config(ReluConfig::zero())));
    }

    for (uint32_t c = 0; c < num_chunks; ++c) {
        MaybeDeviceZoneScope("compute_chunk");  // includes the wait on the chunk's multicast
        cb_wait_front(cb_b, chunk_tiles);
        for (uint32_t r = 0; r < mt; ++r) {
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t c0 = g * nc / groups;
                const uint32_t w = ((g + 1) * nc / groups) - c0;
                const uint32_t col0 = c * nc + c0;  // the sub-block's first output column (tile)
                tile_regs_acquire();
                if constexpr (has_residual) {
                    if constexpr (has_bias) {
                        reconfig_data_format(cb_res, cb_b);
                        add_bcast_rows_init(cb_res, cb_b);
                        for (uint32_t j = 0; j < w; ++j) {
                            add_tiles_bcast_rows(cb_res, cb_b, r * nt + col0 + j, bias0 + c0 + j, j);
                        }
                    } else {
                        reconfig_data_format_srca(cb_res);
                        copy_init(cb_res);
                        for (uint32_t j = 0; j < w; ++j) {
                            copy_tile(cb_res, r * nt + col0 + j, j);
                        }
                    }
                } else if constexpr (has_bias) {
                    reconfig_data_format_srcb(cb_a, cb_b);
                    unary_bcast_init<BroadcastType::ROW>(cb_b);
                    for (uint32_t j = 0; j < w; ++j) {
                        unary_bcast<BroadcastType::ROW>(cb_b, bias0 + c0 + j, j);
                    }
                    unary_bcast_uninit<BroadcastType::ROW>(cb_b);
                }
                reconfig_data_format(cb_b, cb_a);  // matmul: SrcA <- in1 (B), SrcB <- in0 (A)
                ckernel::matmul_block_init(cb_a, cb_b, transpose_b, w, 1, kt);
                uint32_t in0_index = r * kt;
                uint32_t in1_index = c0;
                for (uint32_t k = 0; k < kt; ++k) {
                    ckernel::matmul_block(cb_a, cb_b, in0_index, in1_index, 0, transpose_b, w, 1, kt);
                    ++in0_index;
                    in1_index += nc;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < w; ++j) {
                    pack_tile</*out_of_order_output=*/true>(j, cb_out, r * nt + col0 + j);
                }
                tile_regs_release();
            }
        }
        cb_pop_front(cb_b, chunk_tiles);
    }
    if constexpr (relu) {
        PACK((llk_pack_relu_config(ReluConfig::none())));
    }
    cb_push_back(cb_out, mt * nt);
    cb_pop_front(cb_a, mt * kt);
    if constexpr (has_residual) {
        cb_pop_front(cb_res, mt * nt);
    }
}
