// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of reader_conv_activations_padded_with_halo_3x3_weights_v2.cpp (height-sharded conv2d).
// Algorithm body identical to the legacy kernel; only the host-binding surface is migrated:
//   - CB-index CTAs -> dfb:: tokens (act / act_sharded / reader_indices)
//   - remaining positional CTAs -> get_arg(args::name)
//   - RTAs (core_index, remaining_tiles_to_push) -> get_arg(args::name)
//   - DRAM config-tensor read uses tensor::reader_indices (CONFIG_TENSOR_IN_DRAM path)
//   - conv_reader_common.hpp helpers are templated on the CB-object type, so the DataflowBuffer
//     constructed here from the dfb:: constexpr index is passed to them directly.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "api/scratchpad.h"
#include "conv_reader_common.hpp"

void kernel_main() {
    constexpr uint32_t dilation_h = get_arg(args::dilation_h);
    constexpr uint32_t dilation_w = get_arg(args::dilation_w);
    constexpr uint32_t stride_w = get_arg(args::stride_w);
    constexpr uint32_t conv_act_c_read_bytes = get_arg(args::conv_act_c_read_bytes);
    // need to have these as compile-time, they are inner loop bounds / unroll loops / constexpr conditionals based on
    // them
    constexpr uint32_t window_outer = get_arg(args::window_outer);
    constexpr uint32_t act_block_num_tiles = get_arg(args::act_block_num_tiles);
    constexpr uint32_t weight_size_h = get_arg(args::weight_size_h);
    constexpr uint32_t weight_size_w = get_arg(args::weight_size_w);
    constexpr uint32_t conv_act_size_w_padded = get_arg(args::conv_act_size_w_padded);
    constexpr uint32_t act_block_w_extra_align_bytes = get_arg(args::act_block_w_extra_align_bytes);
    constexpr uint32_t act_num_blocks_h = get_arg(args::act_num_blocks_h);

    constexpr bool needs_act_block_zero_out = get_arg(args::needs_act_block_zero_out) == 1;
    constexpr uint32_t cb_id_act = dfb::act;

    constexpr bool split_reader_enabled = get_arg(args::split_reader_enabled);
    constexpr bool activation_reuse_enabled = get_arg(args::activation_reuse_enabled);

    DataflowBuffer cb_act(cb_id_act);

    uint32_t core_index = get_arg(args::core_index);

    // Reader-indices base. On the resident (L1) path the config slice already lives in L1, so it is
    // reached by base address from a local TensorAccessor (tensor::reader_indices) — no borrowed CB.
    // On the DRAM-config path the slice is DMA'd into a private L1 scratchpad (scratch::reader_indices_scratch)
    // first.
    volatile tt_l1_ptr uint32_t* packed_reader_indices_ptr;
#ifdef CONFIG_TENSOR_IN_DRAM
    Scratchpad<uint32_t> reader_idx_scratch(scratch::reader_indices_scratch);
    {
        const auto config_accessor = TensorAccessor(tensor::reader_indices);
        constexpr uint32_t config_page_size = get_arg(args::config_page_size);
        Noc().async_read(
            config_accessor, reader_idx_scratch, config_page_size, {.page_id = core_index}, {.offset_bytes = 0});
        Noc().async_read_barrier();
    }
    // The indices were written by the NoC, so the CPU must not read them from its caches. The lock drops the
    // cached lines when taken and lasts until kernel_main returns; the indices are read-only.
    const auto reader_idx_lock = reader_idx_scratch.scoped_lock(0, reader_idx_scratch.size());
    packed_reader_indices_ptr = &reader_idx_scratch[0];
#else
    packed_reader_indices_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        noc_address_backend::extract_local_address(TensorAccessor(tensor::reader_indices).get_noc_addr(0)));
    (void)core_index;
#endif

    // Activation reuse args
    constexpr uint32_t act_reuse_cb_tiles = get_arg(args::act_reuse_cb_tiles);
    constexpr uint32_t act_block_w_tiles = get_arg(args::act_block_w_tiles);
    constexpr bool readers_process_full_image_widths = get_arg(args::readers_process_full_image_widths) == 1;
    constexpr uint32_t image_width_tiles = get_arg(args::image_width_tiles);
    constexpr uint32_t output_image_width = get_arg(args::output_image_width);
    constexpr uint32_t window_reuse_offset = get_arg(args::window_reuse_offset);
    constexpr bool need_to_push_remaining_tiles = get_arg(args::need_to_push_remaining_tiles) == 1;
    constexpr bool single_core_processes_multiple_batches = get_arg(args::single_core_processes_multiple_batches) == 1;

    uint32_t remaining_tiles_to_push = get_arg(args::remaining_tiles_to_push);

    Noc noc;

    if constexpr (needs_act_block_zero_out) {
        zero_out_tiles<cb_id_act>(noc, cb_act);
    }

    constexpr uint32_t window_outer_offset = conv_act_size_w_padded * conv_act_c_read_bytes * dilation_h;

    // LOOP TO FILL READER INDICES

    uint32_t reader_idx = 0;

    // Coalesce the weight_size_w sticks of a kernel row into a single read when they are contiguous on both src/dst
    // side and fit in one NoC burst; otherwise fall back to one read per stick.
    // the conditional selecting between coalescing and no-colescing must be constexpr to that compiler can optimized
    // the other path away this has shown to be a big perf win
    constexpr bool coalesce_reads = coalesce_kernel_w_reads<dilation_w, weight_size_w, conv_act_c_read_bytes>();
    constexpr uint32_t num_coalesced_reads = coalesce_reads ? weight_size_w : 1;
    constexpr uint32_t coalesced_read_bytes = num_coalesced_reads * conv_act_c_read_bytes;
    // Activation reuse lays out full kernel rows; split them into per-stick reads when they cannot be coalesced.
    constexpr uint32_t kernel_w_num_reads = (dilation_w == 1) ? weight_size_w / num_coalesced_reads : 1;

    // The resident activation shard is reached by L1 base address
    // from a local TensorAccessor (tensor::act_sharded), not a borrowed self-loop CB.
    uint32_t act_l1_read_addr = noc_address_backend::extract_local_address(TensorAccessor(tensor::act_sharded).get_noc_addr(0));

    static_assert(coalesced_read_bytes <= NOC_MAX_BURST_SIZE);
    experimental::set_read_state<coalesced_read_bytes>(noc, act_l1_read_addr);

    constexpr uint32_t stride_w_bytes = dilation_w * conv_act_c_read_bytes;
    // Vertical (kernel-row) stride in the halo'd L1 shard: one padded input row. Same value as
    // window_outer_offset; used by the full-window gather (read_channels<weight_size_h>) to step between
    // kernel rows within a single K-block.
    // Vertical (kernel-row) stride in the halo'd L1 shard: one padded input row. Same value as
    // window_outer_offset; used by the full-window gather (read_channels<weight_size_h>) to step between
    // kernel rows within a single K-block. (ISOLATION with stride_h_bytes=0 showed the pack fault PERSISTS,
    // so it's the dest/compute path (ACT_TILIZED self-loop / pack), NOT a source over-read — restored.)
    constexpr uint32_t stride_h_bytes = window_outer_offset;
    // window_outer == 1  <=> the whole reduction window is kept in ONE K-block (full_inner_dim / Quasar
    //                        "no-spill" path): the full window (all weight_size_h kernel rows) must be
    //                        gathered per stick here.
    // window_outer > 1   <=> sliced per kernel row (normal spilling path): read one kernel row per outer
    //                        block, unchanged from before.
    // Mirrors reader_conv_activations_2d_mcast_..._metal2.cpp (block-sharded), which derives the same flag.
    constexpr bool sliced_inner_dim = window_outer > 1;
    uint32_t start_reader_idx = 0;
    uint32_t l1_write_addr_act = 0;
    const uint32_t cb_start_addr = cb_act.get_write_ptr();
    // Reader thread t fills the height blocks t, t + T, ... for engine t (one ACT entry per chunk); it steps over
    // the indices of the other threads' blocks.
    const uint32_t num_lanes = get_num_threads();
    const uint32_t lane = get_my_thread_id();
    uint32_t block_lane = 0;  // the thread that owns block bh, counted to avoid a divide per block
    for (uint32_t bh = 0; bh < act_num_blocks_h; bh++) {
        const bool other_lane = block_lane != lane;
        block_lane = block_lane + 1 == num_lanes ? 0 : block_lane + 1;
        if (other_lane) {
            start_reader_idx += (packed_reader_indices_ptr[start_reader_idx] & 0xffff) + 1;
            continue;
        }
        if constexpr (activation_reuse_enabled) {
            l1_write_addr_act = cb_start_addr;
#ifndef ARCH_QUASAR
            // evil_set_write_ptr is WH/BH-only FIFO-cursor surgery (dataflow_buffer.h: "Not declared on
            // Quasar"). cb_act is a concrete DataflowBuffer here, so two-phase lookup name-checks this even
            // though the branch is dead on Quasar (activation_reuse is force-off in the factory). Guard it.
            cb_act.evil_set_write_ptr(l1_write_addr_act);
#endif
        }
        uint32_t reader_offset = act_l1_read_addr;
        for (uint32_t outer = 0; outer < window_outer; outer++) {
            reader_idx = start_reader_idx;

            if constexpr (!activation_reuse_enabled) {
                cb_act.reserve_back(1);  // one entry = the chunk's act_block_num_tiles tiles
                l1_write_addr_act = cb_act.get_write_ptr();

                // read_activation_data branches on sliced_inner_dim:
                //   sliced_inner_dim == true  -> per-kernel-row read_sticks (unchanged spilling path;
                //                                the outer loop supplies filter_h blocks).
                //   sliced_inner_dim == false -> full-window read_channels<weight_size_h> gather: for each
                //                                stick it reads all weight_size_h kernel rows (each a
                //                                coalesced weight_size_w * Cin burst, stepping by
                //                                stride_h_bytes), laying the K columns out as [r][s][c] to
                //                                match the reuse=true full-window weight layout
                //                                (to_weight_special_padding_tile_layout). This is the Quasar
                //                                no-spill path (window_outer == 1, num_blocks_act_w == 1).
                // In both cases read_activation_data issues the async_read_barrier and advances reader_offset
                // by window_outer_offset internally.
                read_activation_data<
                    sliced_inner_dim,
                    coalesce_reads,
                    coalesced_read_bytes,
                    conv_act_c_read_bytes,
                    act_block_w_extra_align_bytes,
                    stride_w_bytes,
                    weight_size_w,
                    stride_w,
                    weight_size_h,
                    window_outer_offset>(
                    noc,
                    packed_reader_indices_ptr,
                    reader_offset,
                    l1_write_addr_act,
                    reader_idx,
                    act_l1_read_addr,
                    stride_h_bytes);

                cb_act.push_back(1);
            } else {
                read_sticks_activation_reuse<
                    dilation_w,
                    coalesced_read_bytes,
                    kernel_w_num_reads,
                    conv_act_c_read_bytes,
                    act_block_w_extra_align_bytes,
                    window_outer_offset,
                    weight_size_w,
                    stride_w,
                    weight_size_h,
                    cb_id_act,
                    act_reuse_cb_tiles,
                    act_block_w_tiles,
                    readers_process_full_image_widths,
                    image_width_tiles,
                    output_image_width,
                    window_reuse_offset,
                    single_core_processes_multiple_batches>(
                    noc,
                    cb_act,
                    packed_reader_indices_ptr,
                    act_l1_read_addr,
                    l1_write_addr_act,
                    reader_idx,
                    cb_start_addr);
            }
        }

        start_reader_idx = reader_idx;
        if constexpr (split_reader_enabled) {
            // Increment reader index for the next number of segments (number of segments for other reader)
            start_reader_idx += (static_cast<uint32_t>(packed_reader_indices_ptr[reader_idx] & 0xffff) + 1);
        }
    }

    if constexpr (activation_reuse_enabled) {
        // Last core sometimes has less work to do, but we still need to push the same number of tiles
        // to avoid blocking compute kernels
        if constexpr (need_to_push_remaining_tiles) {
            push_remaining_tiles<cb_id_act, act_block_w_tiles, image_width_tiles>(
                cb_act, remaining_tiles_to_push, cb_start_addr);
        }
    }

    // Drain outstanding NOC reads/writes/atomics before returning (Metal 2.0 FW epilogue does not).
    noc.async_full_barrier();
}
