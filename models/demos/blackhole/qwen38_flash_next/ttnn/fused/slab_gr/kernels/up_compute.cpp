// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR up, compute: for this member's row tiles the low rank: the sum of the devices' partials, silu on the rank tiles, 2
// sigmoid(x) on the injection tile.  Then per row tile of the group sigmoid(low rank x weight) x normalized in one DEST
// pass (the normalized tiles stay in L1 from the down program), and the group sum over the branches, packed bf16.
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "slices_compute.h"
#include "sigmoid_polynomial.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0), self = get_arg_val<uint32_t>(1), branch = get_arg_val<uint32_t>(2);
    constexpr uint32_t slice = get_named_compile_time_arg_val("slice"), rank = get_named_compile_time_arg_val("rank"),
                       devices = get_named_compile_time_arg_val("devices"),
                       members = get_named_compile_time_arg_val("members"),
                       branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t cb_partial = 0, cb_rank = 1, cb_inject = 2, cb_low = 3, cb_weight = 5, cb_norm = 6, cb_part = 7,
                       cb_sum = 8, cb_out = 16;
    CircularBuffer partial(cb_partial), low(cb_low), part(cb_part);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_low, cb_weight, cb_rank);
    const auto low_rank = [&]() {
        reconfig_data_format(cb_partial, cb_partial);
        pack_reconfig_data_format(cb_rank);
        partial.wait_front(devices * (rank + 1));
        for (uint32_t c = 0; c <= rank; ++c) {
            static_assert(devices % 2 == 0);
            add_init(cb_partial, cb_partial, true);
            tile_regs_acquire();
            for (uint32_t d = 0; d < devices; d += 2) {
                add_tiles(cb_partial, cb_partial, c * devices + d, c * devices + d + 1, 0);
            }
            if (c == rank) {
                sigmoid_tile_init<false>();
                sigmoid_tile<VectorMode::RC, false, false>(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x40000000u);
            } else {
                silu_tile_init();
                silu_tile<false>(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            const uint32_t cb = c == rank ? cb_inject : cb_rank;
            CircularBuffer(cb).reserve_back(1);
            pack_tile(0, cb);
            tile_regs_release();
            CircularBuffer(cb).push_back(1);
        }
        partial.pop_front(devices * (rank + 1));
    };
    for (uint32_t r = 0; r < count; ++r) {
        if (r % members == 0) {
            if (r + self < count) {
                low_rank();
            }
            low.wait_front(members * rank);
            CircularBuffer(cb_weight).wait_front(rank * slice);
        }
        pack_reconfig_data_format(cb_part);
        for (uint32_t c = 0; c < slice; c += 4) {
            const uint32_t n = slice - c < 4 ? slice - c : 4;
            reconfig_data_format<SrcOrder::Reverse>(cb_low, cb_weight);
            matmul_block_init<true>(cb_low, cb_weight, 0, n, 1, 1);
            tile_regs_acquire();
            matmul_block_k<true>(cb_low, cb_weight, r % members * rank, c, 0, 0, n, 1, 1, rank, slice);
            MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_polynomial_init, (0)));
            for (uint32_t j = 0; j < n; ++j) {
                MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sigmoid_polynomial, (8), j, VectorMode::RC));
            }
            reconfig_data_format_srca(cb_norm);  // the weight may be bf8
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_norm);
            for (uint32_t j = 0; j < n; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_norm, r * slice + c + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            part.reserve_back(n);
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_part);
            }
            tile_regs_release();
            part.push_back(n);
        }
        if (r % members == members - 1) {
            low.pop_front(members * rank);
        }
        group_sums<branches, slice>(branch, r, count, cb_sum, cb_out);
    }
}
