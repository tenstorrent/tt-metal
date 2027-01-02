// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Strided all-gather reader, Metal 2.0. The fused strided_all_gather_minimal_matmul_async still uses
// minimal_default_reader.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/experimental/ccl/strided_all_gather_async/device/kernels/strided_all_gather_common_metal2.hpp"
#include "experimental/kernel_args.h"
#include <cstdint>

using ttnn::ccl::Topology;

constexpr uint32_t max_tiles_per_packet = get_arg(args::max_tiles_per_packet);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_targets_forward_direction = get_arg(args::num_targets_forward_direction);
constexpr uint32_t num_targets_backward_direction = get_arg(args::num_targets_backward_direction);
constexpr Topology topology = static_cast<Topology>(get_arg(args::topology));
constexpr bool direction = get_arg(args::direction);  // 1 is forward, 0 is backward
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t ag_worker_cores = get_arg(args::ag_worker_cores);

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    const uint32_t ag_worker_id = get_arg(args::ag_worker_id);  // also the worker's first tile in a chunk
    const uint32_t my_chip_id = get_arg(args::my_chip_id);
    const uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
    const uint32_t input_tensor_Ht = get_arg(args::input_tensor_Ht);
    const uint32_t output_tensor_Wt = get_arg(args::output_tensor_Wt);
    const uint32_t num_batches = get_arg(args::num_batches);
    const uint32_t mm_block_ht = get_arg(args::mm_block_ht);
    const uint32_t mm_cores_y = get_arg(args::mm_cores_y);
    const uint32_t device_max_chunks = get_arg(args::device_max_chunks);
    // device_max_chunks widths per device, of which the first device_k_block_counts[device] are used
    const auto device_k_block_counts = get_arg(args::device_k_block_counts);
    const auto device_chunk_widths = get_arg(args::device_chunk_widths);

    Noc noc_obj;
    DataflowBuffer dfb_output(dfb::output);
    GlobalSemaphore out_ready_sem(global_sem::out_ready);
    const auto input_accessor = TensorAccessor(tensor::input);
    const auto output_accessor = TensorAccessor(tensor::output);

    uint32_t slices_expected = 0;
    uint32_t writes_expected = 0;
    if (topology == Topology::Linear) {
        if (direction == 1) {
            slices_expected = num_targets_forward_direction;
            writes_expected = num_targets_backward_direction ? num_targets_forward_direction : 0;
        } else {
            slices_expected = num_targets_backward_direction;
            writes_expected = num_targets_forward_direction ? num_targets_backward_direction : 0;
        }
    } else if (topology == Topology::Ring) {
        if (direction == 1) {
            slices_expected = num_targets_backward_direction;
        } else {
            slices_expected = num_targets_forward_direction;
        }
        writes_expected = slices_expected - 1;
    }

    // Mirror the writer's split-forwarding: on an even ring the diametric slice arrives in halves from both links
    constexpr bool split_forwarding_enabled = (topology == Topology::Ring) && (ring_size % 2 == 0) && (ring_size > 2);
    if (split_forwarding_enabled && direction == 1) {
        slices_expected++;
        writes_expected++;
    }

    uint32_t batch_input_start_page = 0;
    uint32_t batch_output_start_page = 0;
    uint32_t sem_target = 0;

    uint32_t M_tiles_per_core = div_up(input_tensor_Ht, mm_cores_y);
    uint32_t M_blocks_per_core = div_up(M_tiles_per_core, mm_block_ht);

    for (uint32_t b_idx = 0; b_idx < num_batches; b_idx++) {
        uint32_t global_tile_index = 0;
        for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
            // Send out local
            uint32_t input_chunk_start_tile = global_tile_index;
            for (uint32_t chunk_idx = 0; chunk_idx < device_k_block_counts[my_chip_id]; chunk_idx++) {
                uint32_t actual_chunk_w = device_chunk_widths[my_chip_id * device_max_chunks + chunk_idx];
                uint32_t actual_chunk_h = next_mm_aligned_chunk_height(
                    input_chunk_start_tile, M_tiles_per_core, input_tensor_Wt, mm_block_ht);
                uint32_t tiles_in_current_chunk = actual_chunk_w * actual_chunk_h * mm_cores_y;
                read_chunk(
                    noc_obj,
                    input_chunk_start_tile,
                    batch_input_start_page,
                    dfb_output,
                    tiles_in_current_chunk,
                    actual_chunk_w,
                    actual_chunk_h,
                    M_tiles_per_core,
                    max_tiles_per_packet,
                    ag_worker_id,
                    ag_worker_cores,
                    input_accessor,
                    output_accessor,
                    page_size,
                    input_tensor_Wt,
                    input_tensor_Ht,
                    output_tensor_Wt,
                    my_chip_id,
                    /*read_output=*/false);
            }

            // Receive remote chunks
            uint32_t slices_received = 0;
            uint32_t slices_forwarded = 0;
            uint32_t last_input_chunk_start_tile = input_chunk_start_tile;
            while (slices_received < slices_expected) {
                uint32_t actual_sender_chip_id = get_sender_id(direction, my_chip_id, slices_received, ring_size);
                uint32_t num_chunks = device_k_block_counts[actual_sender_chip_id];

                bool should_forward = (topology == Topology::Linear && writes_expected > 0) ||
                                      (topology == Topology::Ring && ((slices_received + 1) < (writes_expected + 1)));
                // The diametric slice (last one received) arrives split across both links.
                bool is_split_received_slice =
                    split_forwarding_enabled && (slices_received == slices_expected - 1) && (num_chunks >= 2);
                // The last slice we relay is sent on in halves, one per link.
                bool is_split_forwarded_slice = split_forwarding_enabled && should_forward &&
                                                (slices_forwarded == writes_expected - 1) && (num_chunks >= 2);
                uint32_t first_half_chunks = num_chunks / 2;

                input_chunk_start_tile = global_tile_index;
                for (uint32_t chunk_idx = 0; chunk_idx < num_chunks; chunk_idx++) {
                    // For a split diametric slice each link delivers only its half
                    bool receive_this_chunk =
                        !is_split_received_slice ||
                        (direction == 0 ? (chunk_idx < first_half_chunks) : (chunk_idx >= first_half_chunks));
                    if (receive_this_chunk) {
                        out_ready_sem.wait_min(sem_target + 1);
                        sem_target++;
                    }

                    if (should_forward) {
                        uint32_t actual_chunk_w =
                            device_chunk_widths[actual_sender_chip_id * device_max_chunks + chunk_idx];
                        uint32_t actual_chunk_h = next_mm_aligned_chunk_height(
                            input_chunk_start_tile, M_tiles_per_core, input_tensor_Wt, mm_block_ht);
                        // A split-forwarded slice is received whole but relayed in halves
                        bool relay_this_chunk =
                            !is_split_forwarded_slice ||
                            (direction == 0 ? (chunk_idx < first_half_chunks) : (chunk_idx >= first_half_chunks));
                        if (relay_this_chunk) {
                            uint32_t tiles_in_current_chunk = actual_chunk_w * actual_chunk_h * mm_cores_y;
                            read_chunk(
                                noc_obj,
                                input_chunk_start_tile,
                                batch_output_start_page,
                                dfb_output,
                                tiles_in_current_chunk,
                                actual_chunk_w,
                                actual_chunk_h,
                                M_tiles_per_core,
                                max_tiles_per_packet,
                                ag_worker_id,
                                ag_worker_cores,
                                input_accessor,
                                output_accessor,
                                page_size,
                                input_tensor_Wt,
                                input_tensor_Ht,
                                output_tensor_Wt,
                                actual_sender_chip_id,
                                /*read_output=*/true);
                        } else {
                            advance_chunk_start_tile(
                                input_chunk_start_tile, actual_chunk_w, actual_chunk_h, input_tensor_Wt);
                        }
                        last_input_chunk_start_tile = input_chunk_start_tile;
                    }
                }
                if (should_forward) {
                    slices_forwarded++;
                }
                slices_received++;
            }
            global_tile_index = last_input_chunk_start_tile;
        }
        batch_input_start_page += input_tensor_Wt * input_tensor_Ht;
        batch_output_start_page += output_tensor_Wt * input_tensor_Ht;
    }
    out_ready_sem.set(0);
}
