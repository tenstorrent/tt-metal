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
#if defined(MASK_SYNTHESIZE)
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/groupnorm_mask_synthesize.hpp"
#endif

void kernel_main() {
    constexpr uint32_t TILE_HW = TILE_HW_VAL;

    constexpr bool is_mcast_sender = get_arg(args::is_mcast_sender) == 1;

    constexpr uint32_t num_cols_tile_gamma_beta = get_arg(args::num_cols_tile_gamma_beta);

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    constexpr uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    constexpr uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);

    constexpr uint32_t num_groups_per_core = get_arg(args::num_groups_per_core);
    constexpr uint32_t num_batches_per_core = get_arg(args::num_batches_per_core);
    constexpr uint32_t block_w = get_arg(args::block_w);

    // compile time arg gamma_beta_stick_size: size (unused in welford path)
    // compile time arg reduce_factor_w: (unused in welford path)
    // compile time arg reduce_factor_c: (unused in welford path)

    const uint32_t gamma_tile_start_id = get_arg(args::gamma_tile_start_id);
    const uint32_t beta_tile_start_id = get_arg(args::beta_tile_start_id);
    const uint32_t input_mask_tile_start_id = get_arg(args::input_mask_tile_start_id);

    const Noc noc;
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb::gamma);
#endif
#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb::beta);
#endif
    DataflowBuffer dfb_input_mask(dfb::input_mask);

    const uint32_t input_mask_single_tile_size_bytes = dfb_input_mask.get_tile_size();

#if !defined(MASK_SYNTHESIZE)
    const auto mask = TensorAccessor(tensor::input_mask);
#endif

#if defined(MASK_SYNTHESIZE)
    // Full group size (num_channels / num_groups). The row_offset wrapping
    // recurrence mirrors groupnorm_input_mask.cpp:60-72.
    constexpr uint32_t num_channels_per_group = get_arg(args::num_channels_per_group);
    constexpr uint32_t MASK_TILE_W = tt::constants::TILE_WIDTH;
    constexpr uint32_t MASK_GROUP_SIZE_MOD_TILE_W = num_channels_per_group % MASK_TILE_W;
#endif

    DataflowBuffer dfb_eps(dfb::eps);
    const uint32_t eps = get_arg(args::eps);
    generate_bcast_col_scalar(dfb_eps, eps);

    uint32_t input_mask_tile_id = input_mask_tile_start_id;
#if defined(MASK_SYNTHESIZE)
    // start_stride for the first group on this core is 0. Subsequent
    // groups advance row_offset by group_size_mod_tile_w with wrapping.
    uint32_t mask_row_offset = 0;
#endif
    for (uint32_t i = 0; i < num_groups_per_core; ++i) {
        dfb_input_mask.reserve_back(block_w);
        uint32_t l1_write_addr_input_mask = dfb_input_mask.get_write_ptr();
#if defined(MASK_SYNTHESIZE)
        // Write face 0 row 0 + face 1 row 0 of each of the block_w mask
        // tiles directly, no DRAM read.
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
#else
        for (uint32_t j = 0; j < block_w; ++j) {
            noc.async_read(
                mask,
                CoreLocalMem<uint32_t>(l1_write_addr_input_mask),
                input_mask_single_tile_size_bytes,
                {.page_id = input_mask_tile_id},
                {});
            l1_write_addr_input_mask += input_mask_single_tile_size_bytes;
            input_mask_tile_id += 1;
        }
        noc.async_read_barrier();
#endif  // MASK_SYNTHESIZE
        dfb_input_mask.push_back(block_w);
    }

#ifdef FUSE_GAMMA
    {
        constexpr uint32_t gamma_tile_bytes = get_tile_size(dfb::gamma);
        constexpr uint32_t gamma_element_bytes = gamma_tile_bytes / TILE_HW;
        constexpr uint32_t gamma_face_bytes = gamma_element_bytes * tt::constants::FACE_HW;
        constexpr uint32_t gamma_face_w_bytes = gamma_element_bytes * tt::constants::FACE_WIDTH;
        const auto gamma = TensorAccessor(tensor::gamma);

        dfb_gamma.reserve_back(num_cols_tile_gamma_beta);
        auto l1_write_addr_gamma = dfb_gamma.get_write_ptr();

        // We want this data to appear as the first row of the tile.
        // This is 32B at the start of the first face, 32B at the start of the second face
        // However we must read at a 64 byte granularity for Blackhole NOC compatibility on DRAM reads
        // So instead of two 32B reads to the correct addresses, we read 64 bytes into the first face here
        // Then later, copy the second set of 32 bytes into the start of the second face
        // L1-L1 NOC transactions only need 16 byte alignment on BH, so this is legal after data is loaded
        // to L1
        for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
            const uint32_t tile_id = gamma_tile_start_id + w;

            // Read the first 64 bytes of the tile into the first face
#ifdef ARCH_BLACKHOLE
            noc.async_read(
                gamma, CoreLocalMem<uint32_t>(l1_write_addr_gamma), gamma_face_w_bytes * 2, {.page_id = tile_id}, {});
            noc.async_read_barrier();
            // Copy the second set of 32 bytes into the second face
            UnicastEndpoint self_ep;
            noc.async_read(
                self_ep,
                CoreLocalMem<uint32_t>(l1_write_addr_gamma + gamma_face_bytes),
                gamma_face_w_bytes,
                {.noc_x = my_x[0], .noc_y = my_y[0], .addr = l1_write_addr_gamma + gamma_face_w_bytes},
                {});
#else
            noc.async_read(
                gamma, CoreLocalMem<uint32_t>(l1_write_addr_gamma), gamma_face_w_bytes, {.page_id = tile_id}, {});
            // Copy the second set of 32 bytes into the second face
            noc.async_read(
                gamma,
                CoreLocalMem<uint32_t>(l1_write_addr_gamma + gamma_face_bytes),
                gamma_face_w_bytes,
                {.page_id = tile_id, .offset_bytes = gamma_face_w_bytes},
                {});
#endif
            l1_write_addr_gamma += gamma_tile_bytes;
        }
        noc.async_read_barrier();
        dfb_gamma.push_back(num_cols_tile_gamma_beta);
    }
#endif

#ifdef FUSE_BETA
    {
        // Just like gamma, we read at a 64 byte granularity for Blackhole NOC compatibility
        // Then copy the second set of 32 bytes into the second face
        constexpr uint32_t beta_tile_bytes = get_tile_size(dfb::beta);
        constexpr uint32_t beta_element_bytes = beta_tile_bytes / TILE_HW;
        constexpr uint32_t beta_face_bytes = beta_element_bytes * tt::constants::FACE_HW;
        constexpr uint32_t beta_face_w_bytes = beta_element_bytes * tt::constants::FACE_WIDTH;
        const auto beta = TensorAccessor(tensor::beta);

        dfb_beta.reserve_back(num_cols_tile_gamma_beta);
        auto l1_write_addr_beta = dfb_beta.get_write_ptr();

        for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
            const uint32_t tile_id = beta_tile_start_id + w;

            // Read the first 64 bytes of the tile into the first face
#ifdef ARCH_BLACKHOLE
            noc.async_read(
                beta, CoreLocalMem<uint32_t>(l1_write_addr_beta), beta_face_w_bytes * 2, {.page_id = tile_id}, {});
            noc.async_read_barrier();
            // Copy the second set of 32 bytes into the second face
            UnicastEndpoint self_ep;
            noc.async_read(
                self_ep,
                CoreLocalMem<uint32_t>(l1_write_addr_beta + beta_face_bytes),
                beta_face_w_bytes,
                {.noc_x = my_x[0], .noc_y = my_y[0], .addr = l1_write_addr_beta + beta_face_w_bytes},
                {});
#else
            noc.async_read(
                beta, CoreLocalMem<uint32_t>(l1_write_addr_beta), beta_face_w_bytes, {.page_id = tile_id}, {});
            // Copy the second set of 32 bytes into the second face
            noc.async_read(
                beta,
                CoreLocalMem<uint32_t>(l1_write_addr_beta + beta_face_bytes),
                beta_face_w_bytes,
                {.page_id = tile_id, .offset_bytes = beta_face_w_bytes},
                {});
#endif
            l1_write_addr_beta += beta_tile_bytes;
        }
        noc.async_read_barrier();
        dfb_beta.push_back(num_cols_tile_gamma_beta);
    }
#endif
}
