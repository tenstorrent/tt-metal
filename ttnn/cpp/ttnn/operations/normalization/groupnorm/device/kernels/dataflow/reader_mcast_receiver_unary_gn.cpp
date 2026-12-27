// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "groupnorm_reader_rm.hpp"

void kernel_main() {
    // clang-format off
    // Definitions
    //   block_h: This the length of the row we wish to processes in terms of tiles
    //
    //   out_block_...: This is the length of our Circular Buffer, sometimes the length of out tensors(block_h) are larger than L1 space, so we
    //   have to process chunks of this data at a time
    //   this chunk is called an out_block
    //
    //   num_out_blocks: This is the number of chunks specified by the use, such that a CBs (length defined by out_block) fit in L1
    //   (Users should minimize the number of num_out_blocks for better perf)
    //
    //   ...normal:  If num_out_blocks evenly divides block_h, then all chunks are the size normal
    //
    //   ...last: If num_out_blocks does not divides block_h, the leftovers are put into a chunk of length last
    //
    //   sender: This refers to a core that does aggregation calculations
    //   for the group of cores
    //
    //   receiver: This the cores that receive the aggregated results from sender, they only do
    //   local computations that they send to the sender for final aggregation
    //
    // GROUPNORM RECEIVER DESCRIPTION
    // This is a high level description of the stages of this kernel, tags will be added to show where in the code each
    // stage starts and ends
    //
    // Batch Loop:
    //   Group Loop:
    //     This is the process which repeats for every group
    //     First Read of data:
    //       If Receiver:
    //           Send partial reduction of Average to Sender Core
    //       If Sender:
    //           Pack Partials:
    //               Accumulate partial reductions into single tile
    //               Calculates the Global average sum
    //           Send Global:
    //               Send Global Average to all Receiver cores
    //     Second Read of data:
    //       If Receiver:
    //           Send partial reduction of Variance to Sender Core
    //       If Sender:
    //           Pack Partials:
    //               Accumulate partial reductions into single tile
    //               Calculates the Global Variance sum
    //           Send Global:
    //               Send Global Variance to all Receiver cores
    //          Third Read of data:
    //
    //      // clang-format on

    constexpr uint32_t num_batch_group = get_arg(args::num_batch_group);
    constexpr uint32_t num_batches = get_arg(args::num_batches);

    constexpr uint32_t num_groups = num_batch_group / num_batches;

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    const uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    const uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);
    constexpr uint32_t datum_size_bytes = get_arg(args::datum_size_bytes);
    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t tile_height = get_arg(args::tile_height);

    constexpr uint32_t block_h = get_arg(args::block_h);
    constexpr uint32_t block_w = get_arg(args::block_w);
    constexpr uint32_t block_hw = get_arg(args::block_hw);

    constexpr uint32_t num_cols_per_group = get_arg(args::num_cols_per_group);
    constexpr uint32_t num_tiles_per_batch = get_arg(args::num_tiles_per_batch);

    constexpr uint32_t block_w_last = get_arg(args::block_w_last);
    constexpr bool GROUP_SIZE_IS_POWER_OF_2 = get_arg(args::GROUP_SIZE_IS_POWER_OF_2) == 1;
    constexpr bool GROUP_SIZE_SMALLER_THAN_TILE_W = get_arg(args::GROUP_SIZE_SMALLER_THAN_TILE_W) == 1;
    constexpr uint32_t group_row_offset = get_arg(args::group_row_offset);
    constexpr uint32_t num_out_blocks = get_arg(args::num_out_blocks);

    constexpr uint32_t block_w_minus_one = block_w - 1;
    constexpr uint32_t tile_width = get_arg(args::tile_width);
    constexpr uint32_t tile_w_minux_group_size = tile_width - num_cols_per_group;
    // Rebuild group_size; the host sent group_row_offset = group_size - (block_w - 1) * tile_width (may be negative).
    constexpr uint32_t full_group_size = (block_w_minus_one * tile_width) + group_row_offset;
    constexpr uint32_t full_tiles_per_group = full_group_size / tile_width;
    uint32_t row_offset = num_cols_per_group;
    uint32_t index_g_offset = 0;
    uint32_t index_b_offset = 0;

    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t out_start_id = get_arg(args::out_start_id);
    const uint32_t num_channels_tiles = get_arg(args::num_channels_tiles);
    const uint32_t mcast_sender_noc_x = get_arg(args::mcast_sender_noc_x);
    const uint32_t mcast_sender_noc_y = get_arg(args::mcast_sender_noc_y);

    constexpr uint32_t dfb_ex_partial_id = dfb::ex_partial;    // E[x] partial reduce
    constexpr uint32_t dfb_ex2_partial_id = dfb::ex2_partial;  // E[x] partial reduce
    constexpr uint32_t dfb_ex_id = dfb::ex;                    // E[x] partial reduce
    constexpr uint32_t dfb_ex_global_id = dfb::ex_global;      // E[x] global reduce
    constexpr uint32_t dfb_ex2_id = dfb::ex2;                  // E[x]^2 partial reduce
    constexpr uint32_t dfb_ex2_global_id = dfb::ex2_global;    // E[x]^2 global reduce
    constexpr uint32_t dfb_in0_id = dfb::in0;                  // input dfb
#ifdef READER_REPACK
    constexpr uint32_t dfb_repack_id = dfb::repack;
    constexpr uint32_t dfb_repack_out_id = dfb::repack_out;
#endif
#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    constexpr uint32_t dfb_out0_id = dfb::out0;
#endif
#ifdef UNTILIZE_OUT
    // Scratch for the row-major output reread; compute tilizes it into reread_out.
    constexpr uint32_t dfb_reread_rm_id = dfb::reread_rm;
#else
    constexpr uint32_t dfb_reread_out_id = dfb::reread_out;
#endif

    const Noc noc;
    Semaphore<> reduce_receiver_sem(sem::reduce_receiver);
    Semaphore<> reduce_sender_sem(sem::reduce_sender);
    DataflowBuffer dfb_ex_partial(dfb_ex_partial_id);
    DataflowBuffer dfb_ex2_partial(dfb_ex2_partial_id);
    DataflowBuffer dfb_ex_global(dfb_ex_global_id);
    DataflowBuffer dfb_ex2_global(dfb_ex2_global_id);
    DataflowBuffer dfb_in0(dfb_in0_id);
#ifdef READER_REPACK
    DataflowBuffer dfb_repack(dfb_repack_id);
    DataflowBuffer dfb_repack_out(dfb_repack_out_id);
#endif
#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    const DataflowBuffer dfb_out0(dfb_out0_id);
#endif
#ifdef UNTILIZE_OUT
    DataflowBuffer dfb_reread_rm(dfb_reread_rm_id);
#else
    DataflowBuffer dfb_reread_out(dfb_reread_out_id);
#endif

    const uint32_t single_tile_size_bytes = dfb_ex_partial.get_tile_size();

#if defined(READER_REPACK) and defined(TILIZE_IN)
    uint32_t in0_l1_read_addr = dfb_in0.get_read_ptr();
    uint32_t src_addr_in0 = in0_l1_read_addr;
    UnicastEndpoint self_ep;
    for (uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack.reserve_back(per_core_N);
        uint32_t l1_write_addr_repack = dfb_repack.get_write_ptr();
        for (uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(self_ep, CoreLocalMem<uint32_t>(l1_write_addr_repack), per_core_N_bytes, {.noc_x = my_x[0], .noc_y = my_y[0], .addr = src_addr_in0}, {});
            src_addr_in0 += per_core_N_bytes;
            l1_write_addr_repack += per_core_N_bytes_with_stride;
        }
        noc.async_read_barrier();
        dfb_repack.push_back(per_core_N);
    }
#endif

    constexpr uint32_t out_block_h_normal = block_h / num_out_blocks;
    const uint32_t out_block_hw_normal = out_block_h_normal * block_w;
    uint32_t num_out_blocks_padded = num_out_blocks;
    bool extra_out_block = false;
    uint32_t out_block_h_last = out_block_h_normal;
    const uint32_t num_reads_of_input = 3;
    if constexpr (block_h % num_out_blocks != 0) {
        extra_out_block = true;
        const uint32_t residual = block_h - (num_out_blocks * out_block_h_normal);
        num_out_blocks_padded += (residual / out_block_h_normal + 1);
        out_block_h_last = residual % out_block_h_normal;
    }

    index_b_offset = 0;

    // Start Batch Loop:
    for (uint32_t b = 0; b < num_batches; ++b) {
        index_g_offset = 0;
        row_offset = num_cols_per_group;

        // Start Group Loop:
        for (uint32_t i = 0; i < num_groups; ++i) {
            //The following loop is for the 3 passes of input tensor required for GroupNorm
            //First Pass: Calculates average value
            //Second Pass: Calculates the Variance value
            //Third Pass: Calculates final value
            //Definition: num_read_of_input = 3
            for (uint32_t cur_read_iteration = 0; cur_read_iteration < num_reads_of_input; ++cur_read_iteration) {
                uint32_t out_block_start_id_offset = 0;
                for (uint32_t out_block_index = 0; out_block_index < num_out_blocks_padded; out_block_index++) {
                    uint32_t out_block_h_actual;
                    if (extra_out_block && (out_block_index == (num_out_blocks_padded - 1))) {
                        out_block_h_actual = out_block_h_last;
                    } else {
                        out_block_h_actual = out_block_h_normal;
                    }
#if !defined(READER_REPACK) or !defined(TILIZE_IN)
#ifdef TILIZE_IN
                    // Read once: the tilized group stays in L1 for all three passes.
                    if (cur_read_iteration == 0) {
                        const auto src_a = TensorAccessor(tensor::src);
                        groupnorm_gather_rm_block<tile_width, tile_height, block_w, datum_size_bytes>(
                            noc,
                            src_a,
                            dfb_in0,
                            start_id,
                            out_block_start_id_offset,
                            index_b_offset,
                            index_g_offset,
                            num_channels_tiles,
                            out_block_h_actual,
                            out_block_hw_normal);
                    }
#else
                    const uint32_t src0_tile_bytes = dfb_in0.get_tile_size();
                    const auto src_a = TensorAccessor(tensor::src);
                    uint32_t l1_write_addr;
                    l1_write_addr = dfb_in0.get_write_ptr();
                    dfb_in0.reserve_back(static_cast<uint16_t>(out_block_hw_normal));
                    for (uint32_t mt = 0; mt < out_block_h_actual; mt++) {
                        for (uint32_t nt = 0; nt < block_w; nt++) {
                            noc.async_read(
                                src_a,
                                CoreLocalMem<uint32_t>(l1_write_addr),
                                src0_tile_bytes,
                                {.page_id = start_id + out_block_start_id_offset + (mt * num_channels_tiles) + nt + index_b_offset +
                                    index_g_offset},
                                {});
                            l1_write_addr += src0_tile_bytes;
                            noc.async_read_barrier();
                        }
                    }
                    dfb_in0.push_back(static_cast<uint16_t>(out_block_hw_normal));
#endif

#endif
                    if (cur_read_iteration == 0 || cur_read_iteration == 1) {
                        //Section for waiting for local reduce to be pushed to a dfb_ex_partial
                        reduce_sender_sem.set(INVALID);
                        if (cur_read_iteration == 0) {
                            //Wait for local avg calculation
                            dfb_ex_partial.wait_front(1);
                        } else {
                            //Wait for local variance calculation
                            dfb_ex2_partial.wait_front(1);
                        }
                        reduce_receiver_sem.up(noc, mcast_sender_noc_x, mcast_sender_noc_y, 1);

                        reduce_sender_sem.wait_min(VALID);
                        if (cur_read_iteration == 0) {
                            dfb_ex_partial.pop_front(1);
                        } else {
                            dfb_ex2_partial.pop_front(1);
                        }
                    } else if (cur_read_iteration == 2) {
                        // add or copy with previous output results
                        const auto dst_a = TensorAccessor(tensor::out);

                        const uint32_t block_w_curr = index_g_offset == (per_core_N - block_w_last) ? block_w_last : block_w;

#ifdef UNTILIZE_OUT
                        // Reread the rows written; the next group accumulates onto them.
                        groupnorm_gather_rm_block<tile_width, tile_height, block_w, datum_size_bytes>(
                            noc,
                            dst_a,
                            dfb_reread_rm,
                            out_start_id,
                            out_block_start_id_offset,
                            index_b_offset,
                            index_g_offset,
                            num_channels_tiles,
                            out_block_h_actual,
                            out_block_hw_normal);
#else
                        const uint32_t dst_tile_bytes = dfb_reread_out.get_tile_size();
                        uint32_t l1_write_addr_reread;
                        l1_write_addr_reread = dfb_reread_out.get_write_ptr();
                        dfb_reread_out.reserve_back(static_cast<uint16_t>(out_block_hw_normal));

                        for (uint32_t mt = 0; mt < out_block_h_actual; mt++) {
                            for (uint32_t nt = 0; nt < block_w_curr; nt++) {
                                // Skip tiles the writer never wrote; rereading them pulls uninitialized DRAM (fp32 = huge garbage). Keep advancing l1_write_addr_reread to stay aligned.
                                if ((index_g_offset + nt) < per_core_N) {
                                    noc.async_read(
                                        dst_a,
                                        CoreLocalMem<uint32_t>(l1_write_addr_reread),
                                        single_tile_size_bytes,
                                        {.page_id = out_start_id + out_block_start_id_offset + (mt * num_channels_tiles) + nt +
                                            index_b_offset + index_g_offset},
                                        {});
                                    noc.async_read_barrier();
                                }
                                l1_write_addr_reread += dst_tile_bytes;
                            }
                        }
                        dfb_reread_out.push_back(static_cast<uint16_t>(out_block_hw_normal));
#endif
                    }
                    out_block_start_id_offset += out_block_h_actual * num_channels_tiles;
                }

                if (cur_read_iteration == 0 || cur_read_iteration == 1) {
                    if (cur_read_iteration == 0) {
                        dfb_ex_global.reserve_back(1);
                        reduce_sender_sem.wait(VALID + 1);
                        dfb_ex_global.push_back(1);
                    } else if (cur_read_iteration == 1) {
                        dfb_ex2_global.reserve_back(1);
                        reduce_sender_sem.wait(VALID + 1);
                        dfb_ex2_global.push_back(1);
                    }
                }
            }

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

#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    uint32_t l1_write_addr_repack = dfb_out0.get_write_ptr();
    for (uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack_out.wait_front(per_core_N);
        uint32_t in0_l1_read_addr = dfb_repack_out.get_read_ptr();
        uint32_t src_addr_in0 = in0_l1_read_addr;
        UnicastEndpoint self_ep;
        for (uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(self_ep, CoreLocalMem<uint32_t>(l1_write_addr_repack), per_core_N_bytes, {.noc_x = my_x[0], .noc_y = my_y[0], .addr = src_addr_in0}, {});
            src_addr_in0 += per_core_N_bytes_with_stride;
            l1_write_addr_repack += per_core_N_bytes;
        }
        noc.async_read_barrier();
        dfb_repack_out.pop_front(per_core_N);
    }
#endif
}
