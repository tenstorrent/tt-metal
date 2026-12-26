// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR norm, compute: recip = rsqrt(sum of the devices' statistics / hidden size + eps) (fp32), then x * recip * gamma in
// one DEST pass per tile, packed bf16.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows");
    constexpr uint32_t blocks = hidden / get_named_compile_time_arg_val("block");
    constexpr uint32_t block = get_named_compile_time_arg_val("block"),
                       devices = get_named_compile_time_arg_val("devices");
    constexpr uint32_t inv_width = get_named_compile_time_arg_val("inv_width"),
                       eps = get_named_compile_time_arg_val("eps");
    constexpr uint32_t cb_x = 0, cb_stats = 1, cb_gamma = 2, cb_recip = 3, cb_pick = 4, cb_out = 16;
    CircularBuffer x(cb_x), stats(cb_stats), gamma(cb_gamma), recip(cb_recip), out(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_stats, cb_pick, cb_recip);
    CircularBuffer(cb_pick).wait_front(4);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t q = u % blocks, bt = u / blocks;
        if (u == first || q == 0) {
            stats.wait_front(devices);
            reconfig_data_format<SrcOrder::Reverse>(cb_stats, cb_pick);
            pack_reconfig_data_format(cb_recip);
            matmul_init(cb_stats, cb_pick);
            tile_regs_acquire();
            for (uint32_t d = 0; d < devices; ++d) {
                matmul_tiles(cb_stats, cb_pick, d, bt / tile_rows, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_width, VectorMode::C);
            add_unary_tile(0, eps, VectorMode::C);
            rsqrt_tile_init();
            rsqrt_tile(0, VectorMode::C);
            tile_regs_commit();
            tile_regs_wait();
            recip.reserve_back(1);
            pack_tile(0, cb_recip);
            tile_regs_release();
            recip.push_back(1);
            stats.pop_front(devices);
            if (u == first || bt % tile_rows == 0) {
                if (u != first) {
                    gamma.pop_front(hidden);
                }
                gamma.wait_front(hidden);
            }
        }
        recip.wait_front(1);
        x.wait_front(block);
        pack_reconfig_data_format(cb_out);
        out.reserve_back(block);
        for (uint32_t i = 0; i < block; i += 4) {
            const uint32_t n = block - i < 4 ? block - i : 4;
            tile_regs_acquire();
            reconfig_data_format(cb_x, cb_recip);
            mul_bcast_cols_init(cb_x, cb_recip);
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_x, cb_recip, i + j, 0, j);
            }
            reconfig_data_format_srca(cb_gamma);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gamma);
            for (uint32_t j = 0; j < n; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gamma, q * block + i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        out.push_back(block);
        x.pop_front(block);
        if (q + 1 == blocks || u + 1 == first + count) {
            recip.pop_front(1);
        }
    }
}
