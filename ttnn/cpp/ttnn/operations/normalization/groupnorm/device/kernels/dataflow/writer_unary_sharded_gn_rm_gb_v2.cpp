// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/tile_constants.h"
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#if defined(MASK_SYNTHESIZE) || defined(NEGATIVE_MASK_SYNTHESIZE) || defined(PAD_CORRECTION)
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/groupnorm_mask_synthesize.hpp"
#endif

namespace {

template <typename DFB>
void generate_tile_with_packed_bfloat16_values(DFB& dfb, uint32_t packed_bf16_value) {
    dfb.reserve_back(1);
    CoreLocalMem<uint32_t> ptr(dfb.get_write_ptr());
    for (uint32_t i = 0; i < 512U; ++i) {
        *ptr++ = packed_bf16_value;
    }
    dfb.push_back(1);
}

}  // namespace

// Load one row-major gamma/beta stick (TILE_WIDTH datums) into the first row of a tile's two 16x16 faces;
// byte offsets scale with datum size (2B bf16 / 4B fp32). Blackhole (64B-granular DRAM reads): read the full
// row into face 0 then L1->L1-copy its second half-row into face 1; else two direct reads, one per face.
template <typename AccessorType>
void async_read_row_to_tile(
    const Noc& noc, const AccessorType& accessor, uint32_t page_id, uint32_t l1_dst_addr, uint32_t element_bytes) {
    const uint32_t face_bytes = tt::constants::FACE_HW * element_bytes;
    const uint32_t half_row_bytes = tt::constants::FACE_WIDTH * element_bytes;
#ifdef ARCH_BLACKHOLE
    // Blackhole DRAM reads need 64B granularity: read both face-rows into face 0, then rearrange the
    // second face-row into face 1 with an L1->L1 copy (legal at 16B alignment on BH once resident in L1).
    noc.async_read(accessor, CoreLocalMem<uint32_t>(l1_dst_addr), 2 * half_row_bytes, {.page_id = page_id}, {});
    noc.async_read_barrier();
    UnicastEndpoint self;
    noc.async_read(
        self,
        CoreLocalMem<uint32_t>(l1_dst_addr + face_bytes),
        half_row_bytes,
        {.noc_x = my_x[0], .noc_y = my_y[0], .addr = l1_dst_addr + half_row_bytes},
        {});
#else
    // Two direct DRAM reads: face-row 0 -> face 0, face-row 1 -> face 1.
    noc.async_read(accessor, CoreLocalMem<uint32_t>(l1_dst_addr), half_row_bytes, {.page_id = page_id}, {});
    noc.async_read(
        accessor,
        CoreLocalMem<uint32_t>(l1_dst_addr + face_bytes),
        half_row_bytes,
        {.page_id = page_id, .offset_bytes = half_row_bytes},
        {});
#endif
}

void kernel_main() {
    constexpr bool is_mcast_sender = get_arg(args::is_mcast_sender) == 1;

    // Used only if negative mask is passed in kernel, i.e. if define FUSE_NEGATIVE_MASK is defined
    constexpr uint32_t num_cols_tile_gamma_beta = get_arg(args::num_cols_tile_gamma_beta);

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    constexpr uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    constexpr uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);

    constexpr uint32_t num_groups_per_core = get_arg(args::num_groups_per_core);
    constexpr uint32_t num_batches_per_core = get_arg(args::num_batches_per_core);
    constexpr uint32_t block_w = get_arg(args::block_w);

    // compile time arg gamma_beta_stick_size: size (unused here)
    constexpr uint32_t reduce_factor_w = get_arg(args::reduce_factor_w);
    constexpr uint32_t reduce_factor_c = get_arg(args::reduce_factor_c);

    const uint32_t gamma_tile_start_id = get_arg(args::gamma_tile_start_id);
    const uint32_t beta_tile_start_id = get_arg(args::beta_tile_start_id);
    const uint32_t input_mask_tile_start_id = get_arg(args::input_mask_tile_start_id);
#ifdef GN_SPLIT_GROUPS
    // (start, width) of each channel segment on this core, in processing order.
    const auto split_segments = get_arg(args::split_segments);
#endif

#ifdef PAD_CORRECTION
    // Non-tile-aligned H*W: input_mask still carries only the row-0-only column selector; the row
    // exclusion on each batch's final row-tile is applied by the compute kernel, which composes
    // the selector with the once-per-core rowvalid tile synthesized below. Arg 9 carries the
    // per-core valid-row count: rows_in_last_tile on the core holding a batch's final row-tile,
    // and tile_height elsewhere (an all-ones rowvalid tile, making the composition a no-op there).
    const uint32_t rows_valid_this_core = get_arg(args::rows_valid_this_core);
#endif
    // input_mask ships one row-0-only column-selector set per (batch, group) in every build.
    constexpr uint32_t mask_tiles_per_group = block_w;

    const Noc noc;
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb::gamma);
#endif
#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb::beta);
#endif
    DataflowBuffer dfb_input_mask(dfb::input_mask);
    constexpr uint32_t dfb_in_2 = dfb::scaler;
    constexpr uint32_t dfb_in_4 = dfb::scaler_global;
    DataflowBuffer dfb_scaler(dfb_in_2);
    DataflowBuffer dfb_scaler_c(dfb_in_4);
    DataflowBuffer dfb_ones(dfb::ones);
    DataflowBuffer dfb_eps(dfb::eps);
#ifdef PAD_CORRECTION
    DataflowBuffer dfb_rowvalid(dfb::rowvalid);
#endif

    const uint32_t input_mask_single_tile_size_bytes = dfb_input_mask.get_tile_size();

#if !defined(MASK_SYNTHESIZE)
    const auto mask = TensorAccessor(tensor::input_mask);
#endif

#if defined(FUSE_NEGATIVE_MASK)
    DataflowBuffer dfb_input_negative_mask(dfb::negative_mask);
    const uint32_t input_negative_mask_single_tile_size_bytes = dfb_input_negative_mask.get_tile_size();

#if !defined(NEGATIVE_MASK_SYNTHESIZE)
    const auto negative_mask_tensor_accessor = TensorAccessor(tensor::negative_mask);
#endif
#endif

#if defined(MASK_SYNTHESIZE) || defined(NEGATIVE_MASK_SYNTHESIZE) || defined(PAD_CORRECTION)
    constexpr uint32_t MASK_TILE_W = tt::constants::TILE_WIDTH;
#endif
#if defined(MASK_SYNTHESIZE) || defined(NEGATIVE_MASK_SYNTHESIZE)
    // Full group size (num_channels / num_groups, e.g. 10 for SDXL C=320,
    // num_groups=32). The row_offset wrapping recurrence mirrors
    // groupnorm_input_mask.cpp:60-72.
    constexpr uint32_t num_channels_per_group = get_arg(args::num_channels_per_group);
    constexpr uint32_t MASK_GROUP_SIZE_MOD_TILE_W = num_channels_per_group % MASK_TILE_W;
#endif

    for (uint32_t b = 0; b < num_batches_per_core; ++b) {
        uint32_t input_mask_tile_id = input_mask_tile_start_id;
#if defined(FUSE_NEGATIVE_MASK)
        uint32_t input_negative_mask_tile_id = input_mask_tile_start_id;
#endif
#if defined(MASK_SYNTHESIZE) || defined(NEGATIVE_MASK_SYNTHESIZE)
        // start_stride for the first group on this core is 0. Subsequent
        // groups advance row_offset by group_size_mod_tile_w with wrapping.
        uint32_t mask_row_offset = 0;
#endif
        for (uint32_t i = 0; i < num_groups_per_core; ++i) {
            // The matching push_back below must use the same count, or the compute kernel's
            // wait_front(mask_tiles_per_group) starves. Every build ships exactly block_w
            // row-0-only column-selector tiles per (batch, group).
            dfb_input_mask.reserve_back(mask_tiles_per_group);
            uint32_t l1_write_addr_input_mask = dfb_input_mask.get_write_ptr();
#if defined(MASK_SYNTHESIZE) && defined(GN_SPLIT_GROUPS)
            // Groups that span channel cores (#40280): segment i of this core = channels [start, start + width),
            // split_segments[2i] and split_segments[2i + 1].
            tt::tt_metal::groupnorm::synthesize_group_mask_tiles_bf16(
                l1_write_addr_input_mask,
                split_segments[2 * i] % MASK_TILE_W,
                split_segments[(2 * i) + 1],
                block_w,
                input_mask_single_tile_size_bytes,
                MASK_TILE_W,
                tt::tt_metal::groupnorm::BF16_ONE,
                tt::tt_metal::groupnorm::BF16_ZERO);
#elif defined(MASK_SYNTHESIZE)
            tt::tt_metal::groupnorm::synthesize_group_mask_tiles_bf16(
                l1_write_addr_input_mask,
                mask_row_offset,
                num_channels_per_group,
                block_w,
                input_mask_single_tile_size_bytes,
                MASK_TILE_W,
                tt::tt_metal::groupnorm::BF16_ONE,
                tt::tt_metal::groupnorm::BF16_ZERO);
#else
            // Only the first (row-0-only column selector) set of the caller's mask is read.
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
            dfb_input_mask.push_back(mask_tiles_per_group);

#if defined(FUSE_NEGATIVE_MASK)
            dfb_input_negative_mask.reserve_back(block_w);
            uint32_t l1_write_addr_input_negative_mask = dfb_input_negative_mask.get_write_ptr();
#if defined(NEGATIVE_MASK_SYNTHESIZE) && defined(GN_SPLIT_GROUPS)
            // Segment i's negative mask: 0s on [start, start + width), 1s elsewhere.
            tt::tt_metal::groupnorm::synthesize_group_mask_tiles_bf16(
                l1_write_addr_input_negative_mask,
                split_segments[2 * i] % MASK_TILE_W,
                split_segments[(2 * i) + 1],
                block_w,
                input_negative_mask_single_tile_size_bytes,
                MASK_TILE_W,
                tt::tt_metal::groupnorm::BF16_ZERO,
                tt::tt_metal::groupnorm::BF16_ONE);
#elif defined(NEGATIVE_MASK_SYNTHESIZE)
            // Negative mask: same start_stride as positive mask but inverted
            // fill values (1s outside the group, 0s inside).
            tt::tt_metal::groupnorm::synthesize_group_mask_tiles_bf16(
                l1_write_addr_input_negative_mask,
                mask_row_offset,
                num_channels_per_group,
                block_w,
                input_negative_mask_single_tile_size_bytes,
                MASK_TILE_W,
                tt::tt_metal::groupnorm::BF16_ZERO,
                tt::tt_metal::groupnorm::BF16_ONE);
#else
            for (uint32_t j = 0; j < block_w; ++j) {
                noc.async_read(
                    negative_mask_tensor_accessor,
                    CoreLocalMem<uint32_t>(l1_write_addr_input_negative_mask),
                    input_negative_mask_single_tile_size_bytes,
                    {.page_id = input_negative_mask_tile_id},
                    {});
                l1_write_addr_input_negative_mask += input_negative_mask_single_tile_size_bytes;
                input_negative_mask_tile_id += 1;
            }
            noc.async_read_barrier();
#endif  // NEGATIVE_MASK_SYNTHESIZE
            dfb_input_negative_mask.push_back(block_w);
#endif

#if defined(MASK_SYNTHESIZE) || defined(NEGATIVE_MASK_SYNTHESIZE)
            // Advance row_offset for the next group (same recurrence as
            // groupnorm_input_mask.cpp:64-70).
            mask_row_offset =
                tt::tt_metal::groupnorm::advance_row_offset(mask_row_offset, MASK_GROUP_SIZE_MOD_TILE_W, MASK_TILE_W);
#endif

            if (i == 0 and b == 0) {
#ifdef PAD_CORRECTION
                // Host-precomputed corrected reduce scaler: the row mask fixes the numerator,
                // this fixes the denominator.
                const float pad_corrected_scaler = __builtin_bit_cast(float, get_arg(args::pad_scaler_bits));
                dataflow_kernel_lib::
                    prepare_reduce_scaler<dfb_in_2, ckernel::PoolType::AVG, ckernel::ReduceDim::REDUCE_SCALAR>(
                        dfb_scaler, pad_corrected_scaler);
#else
                dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                    dfb_in_2,
                    ckernel::PoolType::AVG,
                    ckernel::ReduceDim::REDUCE_SCALAR,
                    reduce_factor_w>(dfb_scaler);
#endif

                constexpr uint32_t ones = 0x3F803F80;  // 2 packed bfloat16 into 1 uint32_t of value 1.0
                generate_tile_with_packed_bfloat16_values(dfb_ones, ones);

#ifdef PAD_CORRECTION
                // Once-per-core rowvalid tile: rows < rows_valid_this_core all-ones,
                // the rest zero. Compute composes it with the input_mask column selectors to build
                // each batch's final row-tile mask.
                dfb_rowvalid.reserve_back(1);
                tt::tt_metal::groupnorm::synthesize_mask_tile_full_bf16(
                    dfb_rowvalid.get_write_ptr(),
                    0,            // start_col_in_tile: the whole width is "inside", ...
                    MASK_TILE_W,  // ... so every valid row comes out all-ones
                    rows_valid_this_core,
                    tt::tt_metal::groupnorm::BF16_ONE,
                    tt::tt_metal::groupnorm::BF16_ZERO);
                dfb_rowvalid.push_back(1);
#endif

                if constexpr (is_mcast_sender) {
                    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                        dfb_in_4,
                        ckernel::PoolType::AVG,
                        ckernel::ReduceDim::REDUCE_SCALAR,
                        reduce_factor_c>(dfb_scaler_c);
                }

                const uint32_t eps = get_arg(args::eps);
                generate_bcast_col_scalar(dfb_eps, eps);

#ifdef FUSE_GAMMA
                {
                    const uint32_t gamma_tile_bytes = dfb_gamma.get_tile_size();
                    const uint32_t gamma_element_bytes = gamma_tile_bytes / tt::constants::TILE_HW;
                    const auto gamma = TensorAccessor(tensor::gamma);

                    dfb_gamma.reserve_back(num_cols_tile_gamma_beta);
                    uint32_t l1_write_addr_gamma = dfb_gamma.get_write_ptr();
                    for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
                        async_read_row_to_tile(
                            noc, gamma, gamma_tile_start_id + w, l1_write_addr_gamma, gamma_element_bytes);
                        l1_write_addr_gamma += gamma_tile_bytes;
                    }
                    noc.async_read_barrier();
                    dfb_gamma.push_back(num_cols_tile_gamma_beta);
                }
#endif

#ifdef FUSE_BETA
                {
                    const uint32_t beta_tile_bytes = dfb_beta.get_tile_size();
                    const uint32_t beta_element_bytes = beta_tile_bytes / tt::constants::TILE_HW;
                    const auto beta = TensorAccessor(tensor::beta);

                    uint32_t l1_write_addr_beta = dfb_beta.get_write_ptr();
                    dfb_beta.reserve_back(num_cols_tile_gamma_beta);
                    for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
                        async_read_row_to_tile(
                            noc, beta, beta_tile_start_id + w, l1_write_addr_beta, beta_element_bytes);
                        l1_write_addr_beta += beta_tile_bytes;
                    }
                    noc.async_read_barrier();
                    dfb_beta.push_back(num_cols_tile_gamma_beta);
                }
#endif
            }
        }
    }
}
