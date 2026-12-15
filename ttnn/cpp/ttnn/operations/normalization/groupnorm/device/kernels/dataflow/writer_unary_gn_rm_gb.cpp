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

// Writes the scalar at element 0 of the front tile into one element of an output tile. Moving it to the
// same in-tile offset keeps source and destination aligned alike; other cores' elements stay untouched.
// The DFB type is a template parameter: on Quasar DataflowBuffer is a class template.
template <typename AccessorType, typename Dfb>
void write_stat_element(
    const Noc& noc, Dfb& dfb, const AccessorType& accessor, uint32_t page_id, uint32_t idx_in_tile, bool owner) {
    dfb.wait_front(1);
    if (owner) {
        // get_entry_size(), not get_tile_size(): the JIT descriptor get_tile_size() reads is stale on Quasar DM.
        const uint32_t element_bytes = dfb.get_entry_size() / tt::constants::TILE_HW;
        const uint32_t offset_bytes = idx_in_tile * element_bytes;
        CoreLocalMem<uint16_t> tile(dfb.get_read_ptr());
        for (uint32_t k = 0; k < element_bytes / sizeof(uint16_t); ++k) {
            tile[(offset_bytes / sizeof(uint16_t)) + k] = tile[k];
        }
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
        asm volatile("fence" ::: "memory");  // Quasar's NoC reads L1 directly: order the stores above first
#endif
        noc.async_write(
            dfb,
            accessor,
            element_bytes,
            {.offset_bytes = offset_bytes},
            {.page_id = page_id, .offset_bytes = offset_bytes});
        noc.async_writes_flushed();
    }
    dfb.pop_front(1);
}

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

    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    constexpr uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    constexpr uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);

    constexpr uint32_t num_groups_per_core = get_arg(args::num_groups_per_core);
    constexpr uint32_t num_batches_per_core = get_arg(args::num_batches_per_core);

    constexpr uint32_t num_cols_per_group = get_arg(args::num_cols_per_group);
    constexpr uint32_t num_tiles_per_batch = get_arg(args::num_tiles_per_batch);

    constexpr uint32_t block_w_last = get_arg(args::block_w_last);
    constexpr bool GROUP_SIZE_IS_POWER_OF_2 = get_arg(args::GROUP_SIZE_IS_POWER_OF_2) == 1;
    constexpr bool GROUP_SIZE_SMALLER_THAN_TILE_W = get_arg(args::GROUP_SIZE_SMALLER_THAN_TILE_W) == 1;
    constexpr uint32_t group_row_offset = get_arg(args::group_row_offset);
    constexpr uint32_t num_out_blocks = get_arg(args::num_out_blocks);

    constexpr uint32_t block_h = get_arg(args::block_h);
    constexpr uint32_t block_w = get_arg(args::block_w);
    constexpr uint32_t block_hw = get_arg(args::block_hw);

    constexpr bool use_welford = get_arg(args::groupnorm_mode) > 0;

    // Non-tile-aligned H*W: host-precomputed corrected reduce scaler, plus a second, row-masked set
    // of mask tiles streamed behind the normal one. See compute/groupnorm.cpp.
    constexpr uint32_t logical_hw = get_arg(args::logical_hw);
    constexpr uint32_t padded_hw = get_arg(args::padded_hw);
    constexpr bool has_pad_correction = padded_hw != logical_hw;
    constexpr uint32_t pad_scaler_bits = get_arg(args::pad_scaler_bits);
    constexpr bool has_row_mask = get_arg(args::has_row_mask) == 1;
    constexpr uint32_t mask_tiles_per_group = has_row_mask ? 2 * block_w : block_w;

    constexpr uint32_t block_w_minus_one = block_w - 1;
    constexpr uint32_t tile_width = get_arg(args::tile_width);
    constexpr uint32_t tile_w_minux_group_size = tile_width - num_cols_per_group;
    // Rebuild group_size; the host sent group_row_offset = group_size - (block_w - 1) * tile_width (may be negative).
    constexpr uint32_t full_group_size = (block_w_minus_one * tile_width) + group_row_offset;
    constexpr uint32_t full_tiles_per_group = full_group_size / tile_width;
    uint32_t row_offset = num_cols_per_group;
    uint32_t index_g_offset = 0;
    uint32_t index_b_offset = 0;

    const uint32_t out_start_id = get_arg(args::out_start_id);
    const uint32_t gamma_tile_start_id = get_arg(args::gamma_tile_start_id);
    const uint32_t beta_tile_start_id = get_arg(args::beta_tile_start_id);
    const uint32_t input_mask_tile_start_id = get_arg(args::input_mask_tile_start_id);
    const uint32_t num_channels_tiles = get_arg(args::num_channels_tiles);
    // Only read when has_row_mask. Under synthesis it is the per-core valid-row count; on the
    // DRAM-read path it is where to read the row-masked set from. Both encode "does this core hold
    // a batch's final row-tile" -- cores that do not get data making compute's switch a no-op.
#if defined(MASK_SYNTHESIZE)
    const uint32_t mask_rows_valid = get_arg(args::mask_rows_valid);
#else
    const uint32_t input_mask_row_tile_start_id = get_arg(args::input_mask_row_tile_start_id);
#endif

#if defined(MEAN_OUT) || defined(RSTD_OUT)
    const bool stats_owner = get_arg(args::stats_owner) != 0;
    const uint32_t stats_first_batch = get_arg(args::stats_first_batch);
    const uint32_t stats_first_group = get_arg(args::stats_first_group);
    const uint32_t stats_width_tiles = get_arg(args::stats_width_tiles);
#endif
#ifdef MEAN_OUT
    DataflowBuffer dfb_mean_out(dfb::mean_out);
    const auto mean_out = TensorAccessor(tensor::mean);
#endif
#ifdef RSTD_OUT
    DataflowBuffer dfb_rstd_out(dfb::rstd_out);
    const auto rstd_out = TensorAccessor(tensor::rstd);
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
    constexpr uint32_t dfb_in_2 = dfb::scaler;
    constexpr uint32_t dfb_in_4 = dfb::scaler_global;
    DataflowBuffer dfb_scaler(dfb_in_2);
    DataflowBuffer dfb_scaler_c(dfb_in_4);
    DataflowBuffer dfb_eps(dfb::eps);

    const uint32_t single_tile_size_bytes = dfb_out.get_entry_size();
    const uint32_t input_mask_single_tile_size_bytes = dfb_input_mask.get_entry_size();
#ifdef UNTILIZE_OUT
    constexpr uint32_t tile_hw = get_arg(args::tile_hw);
    constexpr uint32_t tile_height = tile_hw / tile_width;
    const uint32_t datum_size_bytes = single_tile_size_bytes / tile_hw;
#endif

#if !defined(MASK_SYNTHESIZE)
    const auto mask = TensorAccessor(tensor::input_mask);
#endif

    constexpr uint32_t out_block_h_normal = block_h / num_out_blocks;
    const uint32_t out_block_hw_normal = out_block_h_normal * block_w;
    uint32_t num_out_blocks_padded = num_out_blocks;
    bool extra_out_block = false;
    uint32_t out_block_h_last = out_block_h_normal;
    if constexpr (block_h % num_out_blocks != 0) {
        extra_out_block = true;
        const uint32_t residual = block_h - (num_out_blocks * out_block_h_normal);
        num_out_blocks_padded += (residual / out_block_h_normal + 1);
        out_block_h_last = residual % out_block_h_normal;
    }

    index_b_offset = 0;
    constexpr uint32_t row_tile_max_index = num_cols_tile_gamma_beta;

#if defined(MASK_SYNTHESIZE)
    // Group sizing for in-kernel mask synthesis — mirrors the host
    // start_stride recurrence in groupnorm_input_mask.cpp:60-72.
    //
    // num_cols_per_group (above) is num_channels_per_group_mod_tile_w, used by
    // the existing index_g_offset arithmetic. The mask synthesis path needs
    // the FULL group size (num_channels_per_group) to compute end_stride
    // correctly when block_wt > 1.
    constexpr uint32_t num_channels_per_group = get_arg(args::num_channels_per_group);
    constexpr uint32_t MASK_GROUP_SIZE_MOD_TILE_W = num_channels_per_group % tile_width;
#endif

    for (uint32_t b = 0; b < num_batches_per_core; ++b) {
        uint32_t input_mask_tile_id = input_mask_tile_start_id;
#if !defined(MASK_SYNTHESIZE)
        uint32_t input_mask_row_tile_id = input_mask_row_tile_start_id;
#endif
        index_g_offset = 0;
        row_offset = num_cols_per_group;
#if defined(MASK_SYNTHESIZE)
        uint32_t mask_row_offset = 0;
#endif

        for (uint32_t i = 0; i < num_groups_per_core; ++i) {
            dfb_input_mask.reserve_back(mask_tiles_per_group);
            uint32_t l1_write_addr_input_mask = dfb_input_mask.get_write_ptr();
#if defined(MASK_SYNTHESIZE)
            if constexpr (has_row_mask) {
                // Compute consumes the mask with a full-tile mul_tiles here and selects a second,
                // row-masked set on each batch's final row-tile, so both sets need all 32 rows.
                // Set 1 zeroes rows >= mask_rows_valid, which is tile_width on cores that do not
                // hold that row-tile -- making their second set identical to the first.
                tt::tt_metal::groupnorm::synthesize_group_mask_tiles_full_bf16(
                    l1_write_addr_input_mask,
                    mask_row_offset,
                    num_channels_per_group,
                    block_w,
                    input_mask_single_tile_size_bytes,
                    tile_width,
                    tile_width,  // set 0: every row valid
                    tt::tt_metal::groupnorm::BF16_ONE,
                    tt::tt_metal::groupnorm::BF16_ZERO);
                tt::tt_metal::groupnorm::synthesize_group_mask_tiles_full_bf16(
                    l1_write_addr_input_mask + (block_w * input_mask_single_tile_size_bytes),
                    mask_row_offset,
                    num_channels_per_group,
                    block_w,
                    input_mask_single_tile_size_bytes,
                    tile_width,
                    mask_rows_valid,  // set 1: the row-masked set
                    tt::tt_metal::groupnorm::BF16_ONE,
                    tt::tt_metal::groupnorm::BF16_ZERO);
            } else {
                tt::tt_metal::groupnorm::synthesize_group_mask_tiles_bf16(
                    l1_write_addr_input_mask,
                    mask_row_offset,
                    num_channels_per_group,
                    block_w,
                    input_mask_single_tile_size_bytes,
                    tile_width,
                    tt::tt_metal::groupnorm::BF16_ONE,
                    tt::tt_metal::groupnorm::BF16_ZERO);
            }
            mask_row_offset =
                tt::tt_metal::groupnorm::advance_row_offset(mask_row_offset, MASK_GROUP_SIZE_MOD_TILE_W, tile_width);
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
            // Row-masked set, immediately behind the normal one: compute selects it with +block_w.
            if constexpr (has_row_mask) {
                for (uint32_t j = 0; j < block_w; ++j) {
                    noc.async_read(
                        mask,
                        CoreLocalMem<uint32_t>(l1_write_addr_input_mask),
                        input_mask_single_tile_size_bytes,
                        {.page_id = input_mask_row_tile_id},
                        {});
                    l1_write_addr_input_mask += input_mask_single_tile_size_bytes;
                    input_mask_row_tile_id += 1;
                }
            }
            noc.async_read_barrier();
#endif  // MASK_SYNTHESIZE
            dfb_input_mask.push_back(mask_tiles_per_group);

            if (i == 0 and b == 0) {
                if constexpr (!use_welford) {
                    if constexpr (has_pad_correction) {
                        // 1 / sqrt(reduce_factor_w * logical_hw / padded_hw), precomputed on host.
                        // The row mask fixes the numerator; this fixes the denominator.
                        const float pad_corrected_scaler = __builtin_bit_cast(float, pad_scaler_bits);
                        dataflow_kernel_lib::
                            prepare_reduce_scaler<dfb_in_2, ckernel::PoolType::AVG, ckernel::ReduceDim::REDUCE_SCALAR>(
                                dfb_scaler, pad_corrected_scaler);
                    } else {
                        constexpr uint32_t reduce_factor_w = get_arg(args::reduce_factor_w);
                        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                            dfb_in_2,
                            ckernel::PoolType::AVG,
                            ckernel::ReduceDim::REDUCE_SCALAR,
                            reduce_factor_w>(dfb_scaler);
                    }
                }

                if constexpr (!use_welford && is_mcast_sender) {
                    constexpr uint32_t reduce_factor_c = get_arg(args::reduce_factor_c);
                    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                        dfb_in_4,
                        ckernel::PoolType::AVG,
                        ckernel::ReduceDim::REDUCE_SCALAR,
                        reduce_factor_c>(dfb_scaler_c);
                }

                const uint32_t eps = get_arg(args::eps);
                generate_bcast_col_scalar(dfb_eps, eps);

#ifdef FUSE_GAMMA
                if constexpr (fuse_gamma) {
                    const uint32_t gamma_tile_bytes = dfb_gamma.get_entry_size();
                    const uint32_t gamma_element_bytes = gamma_tile_bytes / tt::constants::TILE_HW;
                    const auto gamma = TensorAccessor(tensor::gamma);

                    dfb_gamma.reserve_back(num_cols_tile_gamma_beta);
                    const uint32_t base_l1_write_addr_gamma = dfb_gamma.get_write_ptr();

                    uint32_t l1_write_addr_gamma = base_l1_write_addr_gamma;
                    for (uint32_t w = 0; w < num_cols_tile_gamma_beta; w++) {
                        async_read_row_face0(
                            noc, gamma, gamma_tile_start_id + w, l1_write_addr_gamma, gamma_element_bytes);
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
                    const uint32_t beta_tile_bytes = dfb_beta.get_entry_size();
                    const uint32_t beta_element_bytes = beta_tile_bytes / tt::constants::TILE_HW;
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
            }

            // add or copy with previous output results
            const uint32_t block_w_curr = index_g_offset == (per_core_N - block_w_last) ? block_w_last : block_w;

            const auto dst_a = TensorAccessor(tensor::out);

            uint32_t out_block_start_id_offset = 0;
            for (uint32_t out_block_index = 0; out_block_index < num_out_blocks_padded; out_block_index++) {
                uint32_t out_block_h_actual;
                if (extra_out_block && (out_block_index == (num_out_blocks_padded - 1))) {
                    out_block_h_actual = out_block_h_last;
                } else {
                    out_block_h_actual = out_block_h_normal;
                }
                dfb_out.wait_front(static_cast<uint16_t>(out_block_hw_normal));
                uint32_t l1_read_addr = dfb_out.get_read_ptr();

#ifdef UNTILIZE_OUT
                // Row-major output: write back one tile-wide row chunk at a time.
                const uint32_t row_chunk_bytes = tile_width * datum_size_bytes;
                for (uint32_t mt = 0; mt < out_block_h_actual; mt++) {
                    for (uint32_t r = 0; r < tile_height; r++) {
                        for (uint32_t nt = 0; nt < block_w_curr; nt++) {
                            // Skip columns past the channel width (last group only).
                            if ((index_g_offset + nt) < row_tile_max_index) {
                                const uint32_t out_tile_id = out_start_id + out_block_start_id_offset +
                                                             (mt * num_channels_tiles) + nt + index_b_offset +
                                                             index_g_offset;
                                const uint32_t tile_row = out_tile_id / num_channels_tiles;
                                const uint32_t tile_col = out_tile_id % num_channels_tiles;
                                const uint32_t rm_row = (tile_row * tile_height) + r;
                                const uint32_t col_off_bytes = tile_col * row_chunk_bytes;
                                const uint32_t l1_addr =
                                    l1_read_addr + ((((mt * tile_height) + r) * block_w + nt) * row_chunk_bytes);
                                noc.async_write(
                                    CoreLocalMem<uint32_t>(l1_addr),
                                    dst_a,
                                    row_chunk_bytes,
                                    {},
                                    {.page_id = rm_row, .offset_bytes = col_off_bytes});
                            }
                        }
                    }
                }
#else
                for (uint32_t mt = 0; mt < out_block_h_actual; mt++) {
                    for (uint32_t nt = 0; nt < block_w_curr; nt++) {
                        // Checks, only relevant to the last group, that we are not indexing out of bounds
                        // for the cases where our last group does not span the length of our max tile span for a group
                        if ((index_g_offset + nt) < row_tile_max_index) {
                            noc.async_write(
                                CoreLocalMem<uint32_t>(l1_read_addr),
                                dst_a,
                                single_tile_size_bytes,
                                {},
                                {.page_id = out_start_id + out_block_start_id_offset + (mt * num_channels_tiles) + nt +
                                            index_b_offset + index_g_offset});
                        }
                        l1_read_addr += single_tile_size_bytes;
                    }
                }
#endif
                out_block_start_id_offset += out_block_h_actual * num_channels_tiles;
                noc.async_write_barrier();
                dfb_out.pop_front(static_cast<uint16_t>(out_block_hw_normal));
            }

#if defined(MEAN_OUT) || defined(RSTD_OUT)
            {
                // Element (n, g) of the [1, 1, N, num_groups] mean/rstd: its tile, then its face-ordered index.
                using namespace tt::constants;
                const uint32_t n = stats_first_batch + b;
                const uint32_t g = stats_first_group + i;
                const uint32_t page_id = ((n / TILE_HEIGHT) * stats_width_tiles) + (g / TILE_WIDTH);
                const uint32_t h = n % TILE_HEIGHT;
                const uint32_t w = g % TILE_WIDTH;
                const uint32_t idx_in_tile = ((h / FACE_HEIGHT) * 2 * FACE_HW) + ((w / FACE_WIDTH) * FACE_HW) +
                                             ((h % FACE_HEIGHT) * FACE_WIDTH) + (w % FACE_WIDTH);
#ifdef MEAN_OUT
                write_stat_element(noc, dfb_mean_out, mean_out, page_id, idx_in_tile, stats_owner);
#endif
#ifdef RSTD_OUT
                write_stat_element(noc, dfb_rstd_out, rstd_out, page_id, idx_in_tile, stats_owner);
#endif
            }
#endif

            if constexpr (GROUP_SIZE_IS_POWER_OF_2) {
                if (row_offset == tile_width) {
                    index_g_offset += block_w;
                    row_offset = num_cols_per_group;

                } else {
                    index_g_offset += block_w_minus_one;
                    row_offset += num_cols_per_group;
                }
            } else if constexpr (GROUP_SIZE_SMALLER_THAN_TILE_W) {
                if (row_offset == tile_width) {
                    index_g_offset += block_w_minus_one;
                    row_offset = num_cols_per_group;

                } else if (row_offset > tile_width) {
                    index_g_offset += block_w_minus_one;
                    row_offset = row_offset + group_row_offset;

                } else {
                    row_offset += num_cols_per_group;
                }
            } else {
                if (row_offset >= tile_width) {
                    index_g_offset += full_tiles_per_group + 1;
                    row_offset = row_offset - tile_w_minux_group_size;
                } else {
                    row_offset += num_cols_per_group;
                    index_g_offset += full_tiles_per_group;
                }
            }
        }
        index_b_offset += num_tiles_per_batch;
    }
#if defined(MEAN_OUT) || defined(RSTD_OUT)
    noc.async_write_barrier();
#endif
}
