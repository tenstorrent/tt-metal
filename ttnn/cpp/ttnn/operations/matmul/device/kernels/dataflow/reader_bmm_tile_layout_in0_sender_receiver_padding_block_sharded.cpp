// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded_metal2.cpp. Ops ported to Metal 2.0 bind the fork;
// this file serves the consumers still on the legacy API. Until the last of them migrates and this file is retired,
// changes here likely belong in the fork too.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"
#include "ttnn/operations/kernel_helper_functions/pad_tile.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

void kernel_main() {
    constexpr bool core_has_output_block_work = static_cast<bool>(get_compile_time_arg_val(0));

    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t in0_block_size_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t in0_last_ktile_w = get_compile_time_arg_val(3);
    constexpr uint32_t in0_last_ktile_h = get_compile_time_arg_val(4);

    // in0/in1 common args
    constexpr uint32_t num_blocks_inner_dim = get_compile_time_arg_val(5);
    constexpr uint32_t num_blocks_w_dim = get_compile_time_arg_val(6);
    constexpr uint32_t num_blocks_h_dim = get_compile_time_arg_val(7);
    constexpr uint32_t shard_width_in_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t shard_height_in_tiles = get_compile_time_arg_val(9);
    constexpr uint32_t in0_block_w = get_compile_time_arg_val(10);
    constexpr uint32_t in0_block_h = get_compile_time_arg_val(11);
    constexpr uint32_t batch = get_compile_time_arg_val(12);
    constexpr bool fuse_op = static_cast<bool>(get_compile_time_arg_val(13));
#ifdef FUSED_OP_SIGNALS_EVERY_SLICE
    constexpr bool fused_op_signals_every_slice = true;
#else
    constexpr bool fused_op_signals_every_slice = false;
#endif

    uint32_t operation_rt_args_idx = 0;
    const uint32_t sender_id = get_arg_val<uint32_t>(static_cast<int>(operation_rt_args_idx++));

    constexpr uint32_t dfb_id_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t dfb_id_in2 = get_named_compile_time_arg_val("cb_in0_sharded");  // Sharded cb

    constexpr uint32_t in0_single_tile_size_bytes = get_tile_size(dfb_id_in0);
    constexpr DataFormat in0_data_format = get_dataformat(dfb_id_in0);

    constexpr uint32_t num_blocks_per_shard = shard_width_in_tiles / in0_block_w;
    // In case we need to send multiple blocks per shard, and shard height in tiles is greater than 1
    // Than we first need to extract the sub-blocks from the shard, and then send them to the destinations
    constexpr bool extract_shard_sub_blocks = shard_height_in_tiles > 1 && num_blocks_per_shard > 1;
    constexpr uint32_t out_block_h = shard_height_in_tiles / num_blocks_h_dim;
    constexpr uint32_t shard_read_stride = shard_width_in_tiles * in0_single_tile_size_bytes;
    constexpr uint32_t shard_read_width = in0_single_tile_size_bytes * in0_block_w;
    constexpr uint32_t in0_tensor_next_h_dim_block_stride = shard_read_stride * in0_block_h;

    // Multicast arguments follow the operation-owned argument setup.
    constexpr dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("in0_mcast_ct_offset"),
        get_named_compile_time_arg_val("in0_mcast_rt_offset")>
        in0_mcast_args;
    static_assert(in0_mcast_args.active);

    // Only shard owners wait for all-gather slices; the other cores are ordered behind them by the multicast.
    MatmulOpReceiver fused_op_receiver;
    if constexpr (fuse_op) {
        fused_op_receiver = MatmulOpReceiver(
            in0_mcast_args.can_send(), /* wait_for_op_signal */
            operation_rt_args_idx,
            num_blocks_inner_dim,
            in0_block_w /* tiles_per_block (in the same dimension as tensor slice) */
        );
    }

    const Noc noc;
    DataflowBuffer dfb_in0(dfb_id_in0);
    DataflowBuffer dfb_in2(dfb_id_in2);
    auto in0_sender_pipe = in0_mcast_args.optional_sender(noc);
    auto in0_receiver_pipe = in0_mcast_args.optional_receiver(noc);

    dfb_in2.reserve_back(batch * in0_block_num_tiles);

    const uint32_t in0_tensor_shard_read_addr = dfb_in2.get_read_ptr();
    uint32_t in0_tensor_read_addr = 0;

    for (uint32_t b = 0; b < batch; ++b) {
        uint32_t in0_tensor_current_h_dim_block_start_addr = in0_tensor_shard_read_addr;
        for (uint32_t bh = 0; bh < num_blocks_h_dim; ++bh) {
            for (uint32_t bw = 0; bw < num_blocks_w_dim; ++bw) {
                uint32_t in0_tensor_current_inner_dim_block_start_addr = in0_tensor_current_h_dim_block_start_addr;
                for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
                    uint32_t block_id = block / num_blocks_per_shard;
                    // If used fused op, make block_id conform to ordering of tensor slices from all
                    // gather
                    if constexpr (fuse_op) {
                        block_id =
                            fused_op_receiver.align_to_slice_and_sync<fused_op_signals_every_slice>(block, sender_id);
                    }
                    // Senders and receivers both select the rotating sender as block_id % num_senders.
                    ASSERT(!in0_mcast_args.rotating || block_id < in0_mcast_args.num_senders);

                    dfb_in0.reserve_back(in0_block_num_tiles);

                    if (in0_mcast_args.should_send(block_id)) {
                        // Operand 0
                        const uint32_t in0_tensor_local_l1_write_addr = dfb_in0.get_write_ptr();

                        if constexpr (extract_shard_sub_blocks) {
                            in0_tensor_read_addr = in0_tensor_local_l1_write_addr;

                            uint32_t l1_write_extract_shard_in0 = in0_tensor_local_l1_write_addr;
                            const UnicastEndpoint self_ep;
                            uint32_t noc_shard_read_l1_addr = in0_tensor_current_inner_dim_block_start_addr;

                            for (uint32_t i = 0; i < out_block_h; i++) {
                                noc.async_read(
                                    self_ep,
                                    CoreLocalMem<uint32_t>(l1_write_extract_shard_in0),
                                    shard_read_width,
                                    {.noc_x = my_x[0], .noc_y = my_y[0], .addr = noc_shard_read_l1_addr},
                                    {});
                                l1_write_extract_shard_in0 += shard_read_width;
                                noc_shard_read_l1_addr += shard_read_stride;
                            }

                            in0_tensor_current_inner_dim_block_start_addr += shard_read_width;

                            noc.async_read_barrier();

                            if constexpr (in0_last_ktile_w > 0) {
                                if (block == num_blocks_inner_dim - 1) {
                                    for (uint32_t h = 0; h < out_block_h; ++h) {
                                        auto in0_last_ktile_w_ptr =
                                            in0_tensor_read_addr +
                                            ((h * in0_block_w + in0_block_w - 1) * in0_single_tile_size_bytes);
                                        pad_last_ktile<in0_data_format, in0_last_ktile_w>(in0_last_ktile_w_ptr);
                                    }
                                }
                            }
                            if constexpr (in0_last_ktile_h > 0) {
                                if (block == num_blocks_inner_dim - 1) {
                                    for (uint32_t w = 0; w < in0_block_w; ++w) {
                                        auto in0_last_ktile_h_ptr =
                                            in0_tensor_read_addr +
                                            ((out_block_h - 1) * in0_block_w * in0_single_tile_size_bytes) +
                                            (w * in0_single_tile_size_bytes);
                                        pad_last_transposed_ktile<in0_data_format, in0_last_ktile_h>(
                                            in0_last_ktile_h_ptr);
                                    }
                                }
                            }
                        } else {
                            in0_tensor_read_addr = in0_tensor_current_inner_dim_block_start_addr;
                            in0_tensor_current_inner_dim_block_start_addr += in0_block_size_bytes;

                            if constexpr (in0_last_ktile_w > 0) {
                                if (block == num_blocks_inner_dim - 1) {
                                    for (uint32_t h = 0; h < in0_block_h; ++h) {
                                        auto in0_last_ktile_w_ptr =
                                            in0_tensor_read_addr +
                                            ((h * in0_block_w + in0_block_w - 1) * in0_single_tile_size_bytes);
                                        pad_last_ktile<in0_data_format, in0_last_ktile_w>(in0_last_ktile_w_ptr);
                                    }
                                }
                            }
                            if constexpr (in0_last_ktile_h > 0) {
                                if (block == num_blocks_inner_dim - 1) {
                                    for (uint32_t w = 0; w < in0_block_w; ++w) {
                                        auto in0_last_ktile_h_ptr =
                                            in0_tensor_read_addr +
                                            (((in0_block_h - 1) * in0_block_w + w) * in0_single_tile_size_bytes);
                                        pad_last_transposed_ktile<in0_data_format, in0_last_ktile_h>(
                                            in0_last_ktile_h_ptr);
                                    }
                                }
                            }
                        }

                        in0_sender_pipe->send(
                            in0_tensor_read_addr, in0_tensor_local_l1_write_addr, in0_block_size_bytes);
                    } else if (in0_receiver_pipe) {
                        in0_receiver_pipe->receive(block_id);
                    }
                    dfb_in0.push_back(in0_block_num_tiles);

                    // If core does not produce output block work, free dfb_id_in0 immediately.
                    // This is necessary since mcast is in lockstep; this ensures write ptr addresses are synced
                    // properly for cores that only send and have no compute / writer active. Technically, don't have to
                    // do this if dfb_id_in0 is not double buffered.
                    if constexpr (!core_has_output_block_work) {
                        dfb_in0.pop_front(in0_block_num_tiles);
                    }
                }
            }
            in0_tensor_current_h_dim_block_start_addr += in0_tensor_next_h_dim_block_stride;
        }
    }

    noc.async_write_barrier();

    // The sharded in0 buffer is reserved only to take its address; the shard already sits in this
    // core's SRAM. Push the reserved tiles so the buffer is left balanced.
    dfb_in2.push_back(batch * in0_block_num_tiles);
}
