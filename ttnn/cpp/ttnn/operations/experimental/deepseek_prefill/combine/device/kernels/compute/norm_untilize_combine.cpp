// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// untilize_combine.cpp for expert outputs that still need their RMSNorm: each tile row y of the dispatched
// buffer becomes y * rsqrt(mean(y^2) + epsilon) * scale, packed as row-major rows. A tile row stays in
// cb_dispatched_buffer for two passes:
//   1. y * y of every tile accumulates in one DEST tile, which is reduced along the row, scaled by 1 / hidden
//      and turned into the inverse RMS, spread over a whole tile;
//   2. block by block, y * scale and then the inverse RMS, both in DEST, untilized by the packer.
// The expert and batch walk must match reader_untilize.cpp and writer_untilize.cpp.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reduce.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tile_constants.h"
#include "ttnn/operations/experimental/deepseek_prefill/combine/device/kernels/untilizer_batches.hpp"
#include "ttnn/operations/normalization/kernel_util/generic/bit.h"

void kernel_main() {
    constexpr uint32_t cb_untilize_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_experts_tok_counter_id = get_compile_time_arg_val(2);
    constexpr uint32_t experts_per_chip = get_compile_time_arg_val(4);
    constexpr uint32_t counter_offset = get_compile_time_arg_val(5);
    constexpr uint32_t max_dispatch_buffer_token_size = get_compile_time_arg_val(6);
    constexpr uint32_t tile_height = get_compile_time_arg_val(7);
    constexpr uint32_t full_ct_dim = get_compile_time_arg_val(8);
    constexpr uint32_t block_ct_dim = get_compile_time_arg_val(9);
    constexpr uint32_t cb_counter_total_pages = get_compile_time_arg_val(10);
    constexpr uint32_t cb_scale_id = get_named_compile_time_arg_val("cb_norm_scale");
    constexpr uint32_t cb_reduce_scaler_id = get_named_compile_time_arg_val("cb_reduce_scaler");
    constexpr uint32_t cb_square_sum_id = get_named_compile_time_arg_val("cb_square_sum");
    constexpr uint32_t cb_inverse_rms_id = get_named_compile_time_arg_val("cb_inverse_rms");
    constexpr uint32_t norm_read_tiles = get_named_compile_time_arg_val("norm_read_tiles");
    constexpr uint32_t epsilon = get_named_compile_time_arg_val("epsilon");
    constexpr uint32_t num_blocks = full_ct_dim / block_ct_dim;
    constexpr float inverse_width = 1.0f / (full_ct_dim * tt::constants::TILE_WIDTH);
    constexpr auto DEST_TO_SRCA = EltwiseBinaryReuseDestType::DEST_TO_SRCA;

    const uint32_t untilizer_global_pos = get_arg_val<uint32_t>(4);
    const uint32_t total_untilizers = get_arg_val<uint32_t>(5);

    CircularBuffer cb_untilize(cb_untilize_id);
    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_experts_tok_counter(cb_experts_tok_counter_id);
    CircularBuffer cb_scale(cb_scale_id);
    CircularBuffer cb_reduce_scaler(cb_reduce_scaler_id);
    CircularBuffer cb_square_sum(cb_square_sum_id);
    CircularBuffer cb_inverse_rms(cb_inverse_rms_id);

    compute_kernel_hw_startup(cb_in_id, cb_reduce_scaler_id, cb_square_sum_id);
    cb_reduce_scaler.wait_front(1);
    // Never popped: the other two kernels read it too.
    cb_experts_tok_counter.wait_front(cb_counter_total_pages);

    auto normalize_tile_row = [&]() {
        reconfig_data_format(cb_in_id, cb_in_id);
        pack_reconfig_data_format(cb_square_sum_id);
        mul_init(cb_in_id, cb_in_id);
        tile_regs_acquire();
        for (uint32_t tile = 0; tile < full_ct_dim; tile++) {
            if (tile % norm_read_tiles == 0) {
                cb_in.wait_front(tile + norm_read_tiles);
            }
            // ELWMUL adds into DEST: sums y^2.
            mul_tiles(cb_in_id, cb_in_id, tile, tile, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_square_sum.reserve_back(1);
        pack_tile(0, cb_square_sum_id);
        tile_regs_release();
        cb_square_sum.push_back(1);

        cb_square_sum.wait_front(1);
        reconfig_data_format(cb_reduce_scaler_id, cb_square_sum_id);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_square_sum_id, cb_reduce_scaler_id, cb_inverse_rms_id);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_square_sum_id, cb_reduce_scaler_id, 0, 0, 0);
        reduce_uninit();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, norm::kernel_util::generic::bit_cast<uint32_t>(inverse_width));
        add_unary_tile(0, epsilon);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_inverse_rms.reserve_back(1);
        pack_reconfig_data_format(cb_inverse_rms_id);
        pack_tile(0, cb_inverse_rms_id);
        tile_regs_release();
        cb_inverse_rms.push_back(1);
        cb_square_sum.pop_front(1);

        // DEST reuse takes no broadcast: spread column 0.
        cb_inverse_rms.wait_front(1);
        reconfig_data_format(cb_inverse_rms_id, cb_inverse_rms_id);
        unary_bcast_init<BroadcastType::COL>(cb_inverse_rms_id);
        tile_regs_acquire();
        unary_bcast<BroadcastType::COL>(cb_inverse_rms_id, 0, 0);
        tile_regs_commit();
        unary_bcast_uninit<BroadcastType::COL>(cb_inverse_rms_id);
        cb_inverse_rms.pop_front(1);
        tile_regs_wait();
        cb_inverse_rms.reserve_back(1);
        pack_tile(0, cb_inverse_rms_id);
        tile_regs_release();
        cb_inverse_rms.push_back(1);

        cb_inverse_rms.wait_front(1);
        cb_untilize.reserve_back(tile_height);
        pack_untilize_dest_init<block_ct_dim, full_ct_dim>(cb_untilize_id);
        reconfig_data_format_srca(cb_in_id);
        for (uint32_t block = 0; block < num_blocks; block++) {
            cb_scale.wait_front(block_ct_dim);
            tile_regs_acquire();
            reconfig_data_format_srcb(cb_scale_id);
            mul_bcast_rows_init(cb_in_id, cb_scale_id);
            for (uint32_t i = 0; i < block_ct_dim; i++) {
                mul_tiles_bcast_rows(cb_in_id, cb_scale_id, i, i, i);
            }
            reconfig_data_format_srcb(cb_inverse_rms_id);
            mul_reuse_dest_init<DEST_TO_SRCA>(cb_inverse_rms_id);
            for (uint32_t i = 0; i < block_ct_dim; i++) {
                mul_reuse_dest_tiles<DEST_TO_SRCA>(cb_inverse_rms_id, 0, i);
            }
            tile_regs_commit();
            cb_in.pop_front(block_ct_dim);
            cb_scale.pop_front(block_ct_dim);
            tile_regs_wait();
            pack_untilize_dest<block_ct_dim, full_ct_dim>(cb_untilize_id, 1, block);
            tile_regs_release();
        }
        pack_untilize_uninit(cb_untilize_id);
        cb_untilize.push_back(tile_height);
        cb_inverse_rms.pop_front(1);
    };

    uint32_t start_tile_row = 0;
    for (uint32_t e = 0; e < experts_per_chip; e++) {
        uint32_t tokens = read_tile_value(cb_experts_tok_counter_id, 0, counter_offset + e);
        // Same overflow guard as reader_untilize.
        const uint32_t start_token = start_tile_row * tile_height;
        const uint32_t room =
            start_token < max_dispatch_buffer_token_size ? max_dispatch_buffer_token_size - start_token : 0;
        tokens = tokens < room ? tokens : room;
        const uint32_t batches = (tokens + tile_height - 1) / tile_height;
        for (uint32_t batch = first_untilizer_batch(start_tile_row, untilizer_global_pos, total_untilizers);
             batch < batches;
             batch += total_untilizers) {
            normalize_tile_row();
        }
        start_tile_row += batches;
    }
}
