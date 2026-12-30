// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/tile_constants.h"
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#ifdef GN_RUNTIME_SIZE_ARGS
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#endif
#if defined(MASK_SYNTHESIZE)
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/groupnorm_mask_synthesize.hpp"
#endif

// Queue the DRAM read of a gamma/beta row (TILE_WIDTH datums) into face 0; byte offsets scale with
// datum size (2B bf16 / 4B fp32). Full row goes to face 0 (Blackhole DRAM reads need 64B granularity).
template <typename AccessorType>
void async_read_row_face0(
    const Noc& noc, const AccessorType& accessor, uint32_t page_id, uint32_t l1_dst_addr, uint32_t element_bytes) {
    const uint32_t row_bytes = tt::constants::TILE_WIDTH * element_bytes;
    noc.async_read(accessor, CoreLocalMem<uint32_t>(l1_dst_addr), row_bytes, {.page_id = page_id}, {});
}

namespace {

// L1->L1-copy the row's second half into face 1. Only legal after the face-0 read barrier.
void copy_row_half_to_face1(const Noc& noc, uint32_t l1_dst_addr, uint32_t element_bytes) {
    const uint32_t face_bytes = tt::constants::FACE_HW * element_bytes;
    const uint32_t half_row_bytes = tt::constants::FACE_WIDTH * element_bytes;
    const UnicastEndpoint self;
    noc.async_read(
        self,
        CoreLocalMem<uint32_t>(l1_dst_addr + face_bytes),
        half_row_bytes,
        {.noc_x = my_x[0], .noc_y = my_y[0], .addr = l1_dst_addr + half_row_bytes},
        {});
}

}  // namespace

void kernel_main() {
    constexpr bool is_mcast_sender = get_arg(args::is_mcast_sender) == 1;
#ifdef FUSE_GAMMA
    constexpr bool fuse_gamma = true;
#else
    constexpr bool fuse_gamma = false;
#endif
#ifdef FUSE_BETA
    constexpr bool fuse_beta = true;
#else
    constexpr bool fuse_beta = false;
#endif

    constexpr uint32_t num_cols_tile_gamma_beta = get_arg(args::num_cols_tile_gamma_beta);

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    constexpr uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    constexpr uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);

    constexpr uint32_t num_groups_per_core = get_arg(args::num_groups_per_core);
    constexpr uint32_t num_batches_per_core = get_arg(args::num_batches_per_core);

    constexpr uint32_t num_cols_per_group = get_arg(args::num_cols_per_group);

    constexpr uint32_t block_w_last = get_arg(args::block_w_last);
    constexpr bool GROUP_SIZE_IS_POWER_OF_2 = get_arg(args::GROUP_SIZE_IS_POWER_OF_2) == 1;
    constexpr bool GROUP_SIZE_SMALLER_THAN_TILE_W = get_arg(args::GROUP_SIZE_SMALLER_THAN_TILE_W) == 1;
    constexpr uint32_t group_row_offset = get_arg(args::group_row_offset);
    const uint32_t num_out_blocks = get_arg(args::num_out_blocks);

    constexpr uint32_t block_w = get_arg(args::block_w);

    constexpr bool use_welford = get_arg(args::groupnorm_mode) > 0;

    constexpr uint32_t tile_width = get_arg(args::tile_width);

    constexpr uint32_t block_w_minus_one = block_w - 1;
    constexpr uint32_t block_w_minus_two = block_w - 2;
    constexpr uint32_t tile_w_minux_group_size = tile_width - num_cols_per_group;

    const uint32_t eps_val = get_arg(args::eps);
    const uint32_t num_channels_tiles = get_arg(args::num_channels_tiles);
#ifdef GN_RUNTIME_SIZE_ARGS
    // This core's tile rows, split as the host splits them (runtime_length.hpp), by the core's
    // slot in its group and its column of the channels, both fixed when the program is built.
    const auto [first_row, end_row] = ttnn::runtime_length::balanced_range(
        get_arg(args::tile_row_slot), get_arg(args::num_tile_rows), get_arg(args::num_mcast_cores));
    const uint32_t block_h = end_row - first_row;
    const uint32_t num_tiles_per_batch = block_h * num_channels_tiles;
    const uint32_t out_start_id = (first_row * num_channels_tiles) + (per_core_N * get_arg(args::channel_slot));
#else
    const uint32_t block_h = get_arg(args::block_h);
    const uint32_t num_tiles_per_batch = get_arg(args::num_tiles_per_batch);
    const uint32_t out_start_id = get_arg(args::out_start_id);
#endif
    const uint32_t gamma_tile_start_id = get_arg(args::gamma_tile_start_id);
    const uint32_t beta_tile_start_id = get_arg(args::beta_tile_start_id);
#if !defined(MASK_SYNTHESIZE)
    const uint32_t input_mask_tile_start_id = get_arg(args::input_mask_tile_start_id);
#endif

#ifdef FUSE_GAMMA
    constexpr uint32_t dfb_gamma_id = dfb::gamma;
#endif
#ifdef FUSE_BETA
    constexpr uint32_t dfb_beta_id = dfb::beta;
#endif
    constexpr uint32_t dfb_input_mask_id = dfb::input_mask;

#ifdef UNTILIZE_OUT
    constexpr uint32_t dfb_out_id = dfb::out_rm;
#elif defined(FUSE_GAMMA) || defined(FUSE_BETA)
    constexpr uint32_t dfb_out0_id = dfb::out0;
    constexpr uint32_t dfb_out_id = dfb_out0_id;
#else
    constexpr uint32_t dfb_reread_write_out_id = dfb::reread_write_out;
    constexpr uint32_t dfb_out_id = dfb_reread_write_out_id;
#endif

    const Noc noc;
    DataflowBuffer dfb_input_mask(dfb_input_mask_id);
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb_gamma_id);
#endif
#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb_beta_id);
#endif
    DataflowBuffer dfb_out(dfb_out_id);

    constexpr uint32_t single_tile_size_bytes = get_tile_size(dfb_out_id);
    constexpr uint32_t input_mask_single_tile_size_bytes = get_tile_size(dfb_input_mask_id);

#if !defined(MASK_SYNTHESIZE)
    const auto mask = TensorAccessor(tensor::input_mask);
#endif

#if defined(MASK_SYNTHESIZE)
    // Full group size, distinct from num_cols_per_group above, which is that value
    // mod tile width. The row_offset recurrence mirrors groupnorm_input_mask.cpp:60-72.
    constexpr uint32_t num_channels_per_group = get_arg(args::num_channels_per_group);
    constexpr uint32_t MASK_TILE_W = tt::constants::TILE_WIDTH;
    constexpr uint32_t MASK_GROUP_SIZE_MOD_TILE_W = num_channels_per_group % MASK_TILE_W;
#endif

    const uint32_t out_block_h_normal = block_h / num_out_blocks;
    uint32_t num_out_blocks_padded = num_out_blocks;
    bool extra_out_block = false;
    uint32_t out_block_h_last = out_block_h_normal;
    if (block_h % num_out_blocks != 0) {
        extra_out_block = true;
        const uint32_t residual = block_h - (num_out_blocks * out_block_h_normal);
        num_out_blocks_padded += (residual / out_block_h_normal + 1);
        out_block_h_last = residual % out_block_h_normal;
    }

    // Send eps, mask, gamma, and beta to the compute kernel
    DataflowBuffer dfb_eps(dfb::eps);
    generate_bcast_col_scalar(dfb_eps, eps_val);

    dfb_input_mask.reserve_back(block_w * num_groups_per_core);
    uint32_t l1_write_addr_input_mask = dfb_input_mask.get_write_ptr();
#if defined(MASK_SYNTHESIZE)
    // start_stride for the first group on this core is 0. Subsequent groups
    // advance row_offset by group_size_mod_tile_w with wrapping.
    uint32_t mask_row_offset = 0;
#else
    uint32_t input_mask_tile_id = input_mask_tile_start_id;
#endif
    for (uint32_t i = 0; i < num_groups_per_core; ++i) {
#if defined(MASK_SYNTHESIZE)
        tt::tt_metal::groupnorm::synthesize_group_mask_tiles_bf16(
            l1_write_addr_input_mask,
            mask_row_offset,
            num_channels_per_group,
            block_w,
            input_mask_single_tile_size_bytes,
            MASK_TILE_W,
            tt::tt_metal::groupnorm::BF16_ONE,
            tt::tt_metal::groupnorm::BF16_ZERO);
        mask_row_offset =
            tt::tt_metal::groupnorm::advance_row_offset(mask_row_offset, MASK_GROUP_SIZE_MOD_TILE_W, MASK_TILE_W);
        l1_write_addr_input_mask += block_w * input_mask_single_tile_size_bytes;
#else
        for (uint32_t j = 0; j < block_w; ++j) {
            noc.async_read(
                mask,
                CoreLocalMem<uint32_t>(l1_write_addr_input_mask),
                input_mask_single_tile_size_bytes,
                {.page_id = input_mask_tile_id},
                {});
            input_mask_tile_id += 1;
            noc.async_read_barrier();
            l1_write_addr_input_mask += input_mask_single_tile_size_bytes;
        }
#endif  // MASK_SYNTHESIZE
    }
    dfb_input_mask.push_back(block_w * num_groups_per_core);

#ifdef FUSE_GAMMA
    if constexpr (fuse_gamma) {
        constexpr uint32_t gamma_tile_bytes = get_tile_size(dfb_gamma_id);
        constexpr uint32_t gamma_element_bytes = gamma_tile_bytes / tt::constants::TILE_HW;
        const auto gamma = TensorAccessor(tensor::gamma);

        dfb_gamma.reserve_back(num_cols_tile_gamma_beta);
        const uint32_t base_l1_write_addr_gamma = dfb_gamma.get_write_ptr();

        uint32_t l1_write_addr_gamma = base_l1_write_addr_gamma;
        for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
            async_read_row_face0(noc, gamma, gamma_tile_start_id + w, l1_write_addr_gamma, gamma_element_bytes);
            l1_write_addr_gamma += gamma_tile_bytes;
        }
        noc.async_read_barrier();

        l1_write_addr_gamma = base_l1_write_addr_gamma;
        for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
            copy_row_half_to_face1(noc, l1_write_addr_gamma, gamma_element_bytes);
            l1_write_addr_gamma += gamma_tile_bytes;
        }
        noc.async_read_barrier();
        dfb_gamma.push_back(num_cols_tile_gamma_beta);
    }
#endif

#ifdef FUSE_BETA
    if constexpr (fuse_beta) {
        constexpr uint32_t beta_tile_bytes = get_tile_size(dfb_beta_id);
        constexpr uint32_t beta_element_bytes = beta_tile_bytes / tt::constants::TILE_HW;
        const auto beta = TensorAccessor(tensor::beta);

        dfb_beta.reserve_back(num_cols_tile_gamma_beta);
        const uint32_t base_l1_write_addr_beta = dfb_beta.get_write_ptr();

        uint32_t l1_write_addr_beta = base_l1_write_addr_beta;
        for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
            async_read_row_face0(noc, beta, beta_tile_start_id + w, l1_write_addr_beta, beta_element_bytes);
            l1_write_addr_beta += beta_tile_bytes;
        }
        noc.async_read_barrier();

        l1_write_addr_beta = base_l1_write_addr_beta;
        for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
            copy_row_half_to_face1(noc, l1_write_addr_beta, beta_element_bytes);
            l1_write_addr_beta += beta_tile_bytes;
        }
        noc.async_read_barrier();
        dfb_beta.push_back(num_cols_tile_gamma_beta);
    }
#endif

    const auto dst_a = TensorAccessor(tensor::out);

    uint32_t index_b_offset = 0;
    for (uint32_t b = 0; b < num_batches_per_core; ++b) {
        uint32_t out_block_index_offset = 0;
        for (uint32_t out_block_index = 0; out_block_index < num_out_blocks_padded; out_block_index++) {
            uint32_t out_block_h_actual;
            if (extra_out_block && (out_block_index == (num_out_blocks_padded - 1))) {
                out_block_h_actual = out_block_h_last;
            } else {
                out_block_h_actual = out_block_h_normal;
            }

            uint32_t mt_offset = 0;
            for (uint32_t mt = 0; mt < out_block_h_actual; mt++) {
                for (uint32_t nt = 0; nt < per_core_N; ++nt) {
                    dfb_out.wait_front(1);
                    const uint32_t l1_read_addr = dfb_out.get_read_ptr();
                    noc.async_write(
                        CoreLocalMem<uint32_t>(l1_read_addr),
                        dst_a,
                        single_tile_size_bytes,
                        {},
                        {.page_id = out_start_id + index_b_offset + out_block_index_offset + mt_offset + nt});
                    noc.async_write_barrier();
                    dfb_out.pop_front(1);
                }
                mt_offset += num_channels_tiles;
            }
            out_block_index_offset += out_block_h_actual * num_channels_tiles;
        }
        index_b_offset += num_tiles_per_batch;
    }
}
