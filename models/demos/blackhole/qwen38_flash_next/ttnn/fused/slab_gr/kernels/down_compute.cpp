// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR down, compute: per row tile recip = rsqrt(sum of the devices' statistics / hidden size + eps) (fp32), the slice's
// normalized tiles x * recip * gamma (bf16, resident in L1: the up program multiplies them with the gate), their
// product with the weight block (fp32), and the group sum of the row tiles this member adds.
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "slices_compute.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0), self = get_arg_val<uint32_t>(1);
    constexpr uint32_t slice = get_named_compile_time_arg_val("slice"),
                       columns = get_named_compile_time_arg_val("columns"),
                       devices = get_named_compile_time_arg_val("devices"),
                       members = get_named_compile_time_arg_val("members"),
                       inv_width = get_named_compile_time_arg_val("inv_width"),
                       eps = get_named_compile_time_arg_val("eps");
    constexpr uint32_t cb_x = 0, cb_stats = 1, cb_gamma = 2, cb_recip = 3, cb_pick = 4, cb_weight = 5, cb_norm = 6,
                       cb_part = 7, cb_sum = 8, cb_out = 16;
    CircularBuffer x(cb_x), stats(cb_stats), recip(cb_recip), norm(cb_norm), part(cb_part);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_stats, cb_pick, cb_recip);
    CircularBuffer(cb_pick).wait_front(1);
    CircularBuffer(cb_gamma).wait_front(slice);
    for (uint32_t r = 0; r < count; ++r) {
        stats.wait_front(devices);
        reconfig_data_format<SrcOrder::Reverse>(cb_stats, cb_pick);
        pack_reconfig_data_format(cb_recip);
        matmul_init(cb_stats, cb_pick);
        tile_regs_acquire();
        for (uint32_t d = 0; d < devices; ++d) {
            matmul_tiles(cb_stats, cb_pick, d, 0, 0);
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

        recip.wait_front(1);
        x.wait_front(slice);
        pack_reconfig_data_format(cb_norm);
        for (uint32_t i = 0; i < slice; i += 4) {
            const uint32_t n = slice - i < 4 ? slice - i : 4;
            tile_regs_acquire();
            reconfig_data_format(cb_x, cb_recip);
            mul_bcast_cols_init(cb_x, cb_recip);
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_x, cb_recip, i + j, 0, j);
            }
            reconfig_data_format_srca(cb_gamma);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gamma);
            for (uint32_t j = 0; j < n; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gamma, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            norm.reserve_back(n);
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_norm);
            }
            tile_regs_release();
            norm.push_back(n);
        }
        x.pop_front(slice);
        recip.pop_front(1);

        CircularBuffer(cb_weight).wait_front(slice * columns);
        norm.wait_front((r + 1) * slice);
        reconfig_data_format<SrcOrder::Reverse>(cb_norm, cb_weight);
        pack_reconfig_data_format(cb_part);
        for (uint32_t c = 0; c < columns; c += 4) {
            const uint32_t n = columns - c < 4 ? columns - c : 4;
            if (c == 0 || n != 4) {
                matmul_block_init<true>(cb_norm, cb_weight, 0, n, 1, 1);
            }
            tile_regs_acquire();
            matmul_block_k<true>(cb_norm, cb_weight, r * slice, c, 0, 0, n, 1, 1, slice, columns);
            tile_regs_commit();
            tile_regs_wait();
            part.reserve_back(n);
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_part);
            }
            tile_regs_release();
            part.push_back(n);
        }
        group_sums<members, columns>(self, r, count, cb_sum, cb_out);
    }
}
