// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/kernels/all_gather_worker_split.hpp"
#include <cstdint>
#include <utility>
#include "api/tensor/noc_traits.h"

using ttnn::ccl::Topology;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t num_tiles_to_write_per_packet = get_arg(args::num_tiles_to_write_per_packet);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_targets_forward_direction = get_arg(args::num_targets_forward_direction);
constexpr uint32_t num_targets_backward_direction = get_arg(args::num_targets_backward_direction);
constexpr Topology topology = static_cast<Topology>(get_arg(args::topology));
constexpr uint32_t gather_dim = get_arg(args::gather_dim);
constexpr uint32_t input_batch_head_count = get_arg(args::input_batch_head_count);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t input_tensor_C = get_arg(args::input_tensor_C);
constexpr uint32_t output_tensor_Wt = get_arg(args::output_tensor_Wt);
constexpr uint32_t output_tensor_C = get_arg(args::output_tensor_C);
constexpr uint32_t reverse = get_arg(args::reverse_order) == 1;

void kernel_main() {
    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////

    // Input rows in tiles is the one runtime length word; the output row count follows from the gather dim.
    const uint32_t input_tensor_Ht = get_arg(args::input_tensor_Ht);
    const uint32_t output_tensor_Ht = gather_dim == 2 ? input_tensor_Ht * ring_size : input_tensor_Ht;
    const bool direction = get_arg(args::direction);  // 0 is forward, 1 is backward
    GlobalSemaphore out_ready_sem(direction ? global_sem::semaphore_1 : global_sem::semaphore_0);
    const auto global_worker_id = get_arg(args::global_worker_id);
    const auto global_worker_count = get_arg(args::global_worker_count);
    const auto chunks_per_sync_or_zero = get_arg(args::chunks_per_sync);
    const AllGatherWorkerSplit split = all_gather_worker_split(
        global_worker_id,
        global_worker_count,
        input_tensor_Ht,
        input_tensor_Wt,
        output_tensor_Wt,
        num_tiles_to_write_per_packet,
        chunks_per_sync_or_zero);
    const uint32_t input_tile_id_start = split.input_tile_id_start;
    const uint32_t input_tile_id_end = split.input_tile_id_end;
    const uint32_t start_pages_read_in_row = split.start_pages_read_in_row;
    const uint32_t start_row_offset = split.start_row_offset;
    const uint32_t chunks_per_sync = split.chunks_per_sync;

    const auto input_tensor_addrgen = TensorAccessor(tensor::input);
    const auto output_tensor_addrgen = TensorAccessor(tensor::output);

    Noc noc_obj;
    DataflowBuffer in0(dfb::in0);

    // Push out our local slice
    uint32_t tiles_read = input_tile_id_start;
    uint32_t tiles_to_read = input_tile_id_end;
    uint32_t output_tile_id_start = 0;
    for (uint32_t bh_idx = 0; bh_idx < input_batch_head_count; bh_idx++) {
        while (tiles_read < tiles_to_read) {
            uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
            uint32_t num_tiles_to_read = std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);

            in0.reserve_back(num_tiles_to_write_per_packet);
            size_t l1_write_addr = in0.get_write_ptr();
            for (uint32_t j = 0; j < num_tiles_to_read; ++j) {
                uint32_t tile_id = output_tile_id_start + tiles_read;
                noc_obj.async_read<NocOptions::DEFAULT, page_size>(
                    PrecomposedUnicastEndpoint{},
                    CoreLocalMem<uint32_t>(l1_write_addr),
                    page_size,
                    {.noc_addr = input_tensor_addrgen.get_noc_addr(tile_id)},
                    {});

                l1_write_addr += page_size;
                tiles_read++;
            }

            noc_obj.async_read_barrier();
            in0.push_back(num_tiles_to_write_per_packet);
        }
        tiles_read = input_tile_id_start;
        tiles_to_read = input_tile_id_end;
        output_tile_id_start += input_tensor_Wt * input_tensor_Ht;
    }

    uint32_t slices_received = 0;
    uint32_t slices_expected = 0;
    uint32_t writes_expected = 0;
    if constexpr (topology == Topology::Linear) {
        if (direction == 1) {
            slices_expected = num_targets_forward_direction;
            writes_expected = num_targets_backward_direction ? num_targets_forward_direction : 0;
        } else {
            slices_expected = num_targets_backward_direction;
            writes_expected = num_targets_forward_direction ? num_targets_backward_direction : 0;
        }
    } else if constexpr (topology == Topology::Ring) {
        if (direction == 1) {
            slices_expected = num_targets_backward_direction;
            writes_expected = num_targets_backward_direction - 1;
        } else {
            slices_expected = num_targets_forward_direction;
            writes_expected = num_targets_forward_direction - 1;
        }
    }

    // Split forwarding for even-sized ring devices: each direction handles only its half of the split slice
    // This must match the writer's split-forwarding logic
    //
    // Take a 4-device ring as an example: num_targets_forward=2, num_targets_backward=1
    // Without split-forwarding:
    //   - Forward receives 2 slices: device at -1 hop, device at -2 hops (opposite)
    //   - Backward receives 1 slice: device at +1 hop
    // With split-forwarding:
    //   - Forward receives 2 slices: device at -1 hop (full), device at -2 hops (FIRST HALF)
    //   - Backward receives 2 slices: device at +1 hop (full), device at +2 hops (SECOND HALF)
    //   Note: backward needs to receive an ADDITIONAL slice for the second half!
    bool split_forwarding_enabled = false;
    if constexpr (topology == Topology::Ring) {
        if (ring_size % 2 == 0 && ring_size > 2 &&
            input_tile_id_end - input_tile_id_start >= 2) {  // if ring size is even, we need to write the first half of
                                                             // the tiles, otherwise we write the entire packet
            split_forwarding_enabled = true;
            // in split forwarding, we need to receive an additional slice for the second half of the data
            if (direction == 1) {
                slices_expected++;  // Receive additional slice for second half of split data
                writes_expected++;  // Forward the first slice (device at +1 hop)
            }
        }
    }

    uint32_t chunk_count = 0;
    uint32_t sem_target = 0;
    uint32_t slices_forwarded = 0;  // Track forwarded slices separately for split-forwarding
    while (slices_received < slices_expected) {
        // Check if this is the last slice and split forwarding applies
        bool is_last_slice = (slices_received == slices_expected - 1);
        bool is_split_slice = split_forwarding_enabled && is_last_slice;
        // Do i expect more from the backward direction?
        // In the linear case, I expect num_targets_backward_direction slices from the left
        // In the ring case, I expect num_targets_backward_direction slices from the right, (keep in mind this differs
        // for odd/even chips)
        // Do i expect more from the forward direction?
        // In the linear case, I expect num_targets_forward_direction slices from the right
        // In the ring case, I expect num_targets_forward_direction slices from the right (keep in mind this differs for
        // odd/even chips)

        int sender_chip_id;
        uint32_t actual_sender_chip_id;
        if (direction == 1) {
            sender_chip_id = my_chip_id + slices_received + 1;
            actual_sender_chip_id = (sender_chip_id >= (int)ring_size) ? sender_chip_id - ring_size : sender_chip_id;
        } else {
            sender_chip_id = my_chip_id - (slices_received + 1);
            actual_sender_chip_id = (sender_chip_id < 0) ? ring_size + sender_chip_id : sender_chip_id;
        }
        if constexpr (reverse) {
            actual_sender_chip_id = (ring_size - 1) - actual_sender_chip_id;
        }
        // Direction == backward: Should I forward what I got from the left to my right?
        // In the linear case, if I have any targets to my right, always forward
        // In the ring case, if I have received on the left less than my targets on the right, forward
        // Direction == forward: Should I forward what I got from the right to my left?
        // In the linear case, if I have any targets to my left, always forward
        // In the ring case, if I have received on the right less than my targets on the left, forward
        bool should_forward = false;
        if constexpr (topology == Topology::Linear) {
            should_forward = (writes_expected > 0);
        } else if constexpr (topology == Topology::Ring) {
            should_forward = ((slices_received + 1) < (writes_expected + 1));
        }

        // CRITICAL: For split-forwarding, the writer's split condition is based on FORWARDED slice count
        // (slice_writes == writes_expected - 1), not RECEIVED slice count.
        // We must match the writer's logic to avoid CB deadlock.
        bool is_last_forwarded_slice = should_forward && (slices_forwarded == writes_expected - 1);
        bool is_split_forwarded_slice = split_forwarding_enabled && is_last_forwarded_slice;

        if (should_forward) {
            // read the next slice out of memory, and put it in CB for writer to forward
            uint32_t output_tile_id_start = 0;
            uint32_t slice_Wt = input_tensor_Wt;
            uint32_t stride_Wt = output_tensor_Wt;

            // For split-forwarding: both directions iterate over FULL slice for semaphore sync
            // but only push CB data for their respective half
            // Forward (direction==0): CB for first half, Backward (direction==1): CB for second half
            uint32_t total_tiles = input_tile_id_end - input_tile_id_start;
            uint32_t first_half_tiles = is_split_forwarded_slice ? total_tiles / 2 : 0;

            if constexpr (gather_dim == 3) {
                output_tile_id_start = actual_sender_chip_id * input_tensor_Wt;
            } else if constexpr (gather_dim == 2) {
                output_tile_id_start = actual_sender_chip_id * input_tensor_Ht * input_tensor_Wt;
            } else if constexpr (gather_dim == 1) {
                output_tile_id_start = actual_sender_chip_id * input_tensor_C * input_tensor_Ht * input_tensor_Wt;
            } else {
                output_tile_id_start =
                    actual_sender_chip_id * input_batch_head_count * input_tensor_Ht * input_tensor_Wt;
            }

            uint32_t num_channels_processed_in_current_batch = 0;

            for (uint32_t bh_idx = 0; bh_idx < input_batch_head_count; bh_idx++) {
                chunk_count = 0;

                // For split-forwarding, backward direction needs position to start at second half
                uint32_t cb_row_offset = start_row_offset;
                uint32_t cb_pages_read_in_row = start_pages_read_in_row;

                if (is_split_forwarded_slice && direction == 1) {
                    // Skip position past first half for backward reader
                    uint32_t tiles_to_skip = first_half_tiles;
                    while (tiles_to_skip > 0) {
                        if (tiles_to_skip < slice_Wt - cb_pages_read_in_row) {
                            cb_pages_read_in_row += tiles_to_skip;
                            tiles_to_skip = 0;
                        } else {
                            tiles_to_skip -= (slice_Wt - cb_pages_read_in_row);
                            cb_row_offset += stride_Wt;
                            cb_pages_read_in_row = 0;
                        }
                    }
                }

                // CB tile range (writer's expected pattern)
                uint32_t cb_tile_start = is_split_forwarded_slice && direction == 1
                                             ? input_tile_id_start + first_half_tiles
                                             : input_tile_id_start;
                uint32_t cb_tile_end = is_split_forwarded_slice && direction == 0
                                           ? input_tile_id_start + first_half_tiles
                                           : input_tile_id_end;
                uint32_t cb_tiles_pushed = cb_tile_start;

                // Iterate over FULL slice for semaphores, push CB when tiles are covered
                uint32_t sem_iter_pos = input_tile_id_start;
                while (sem_iter_pos < input_tile_id_end) {
                    // Wait for semaphore (sender's full slice pattern)
                    if (chunk_count % chunks_per_sync == 0) {
                        out_ready_sem.wait_min(sem_target + 1);
                        sem_target++;
                    }
                    chunk_count++;

                    uint32_t tiles_remaining = input_tile_id_end - sem_iter_pos;
                    sem_iter_pos += std::min(tiles_remaining, num_tiles_to_write_per_packet);

                    // Push CB entries for tiles now covered by semaphores (writer's half pattern)
                    while (cb_tiles_pushed < cb_tile_end) {
                        uint32_t cb_tiles_remaining = cb_tile_end - cb_tiles_pushed;
                        uint32_t num_tiles_to_read = std::min(cb_tiles_remaining, num_tiles_to_write_per_packet);

                        // Check if all tiles for this CB entry are ready
                        if (cb_tiles_pushed + num_tiles_to_read <= sem_iter_pos) {
                            in0.reserve_back(num_tiles_to_write_per_packet);
                            size_t l1_write_addr = in0.get_write_ptr();

                            for (uint32_t j = 0; j < num_tiles_to_read; ++j) {
                                uint32_t tile_id = output_tile_id_start + cb_row_offset + cb_pages_read_in_row;
                                noc_obj.async_read<NocOptions::DEFAULT, page_size>(
                                    PrecomposedUnicastEndpoint{},
                                    CoreLocalMem<uint32_t>(l1_write_addr),
                                    page_size,
                                    {.noc_addr = output_tensor_addrgen.get_noc_addr(tile_id)},
                                    {});

                                l1_write_addr += page_size;
                                cb_pages_read_in_row++;
                                if (cb_pages_read_in_row >= slice_Wt) {
                                    cb_row_offset += stride_Wt;
                                    cb_pages_read_in_row = 0;
                                }
                            }

                            noc_obj.async_read_barrier();
                            in0.push_back(num_tiles_to_write_per_packet);
                            cb_tiles_pushed += num_tiles_to_read;
                        } else {
                            // Need more semaphores before we can push this CB entry
                            break;
                        }
                    }
                }

                num_channels_processed_in_current_batch++;
                if (gather_dim == 1 && num_channels_processed_in_current_batch == input_tensor_C) {
                    output_tile_id_start +=
                        output_tensor_Wt * output_tensor_Ht * (output_tensor_C - input_tensor_C + 1);
                } else {
                    output_tile_id_start += output_tensor_Wt * output_tensor_Ht;
                }

                if (num_channels_processed_in_current_batch == input_tensor_C) {
                    num_channels_processed_in_current_batch = 0;
                }
            }

            slices_forwarded++;  // Track forwarded slices for split-forwarding logic
        } else {
            // Not forwarding - just wait for semaphores indicating data has arrived
            for (uint32_t bh_idx = 0; bh_idx < input_batch_head_count; bh_idx++) {
                chunk_count = 0;
                tiles_read = input_tile_id_start;
                tiles_to_read = input_tile_id_end;

                // For split slices, each direction only waits for its half's semaphores
                if (is_split_slice) {
                    uint32_t total_tiles = input_tile_id_end - input_tile_id_start;
                    uint32_t first_half_tiles = total_tiles / 2;
                    if (direction == 0) {
                        tiles_to_read = input_tile_id_start + first_half_tiles;
                    } else {
                        tiles_read = input_tile_id_start + first_half_tiles;
                    }
                }

                while (tiles_read < tiles_to_read) {
                    if (chunk_count % chunks_per_sync == 0) {
                        out_ready_sem.wait_min(sem_target + 1);
                        sem_target++;
                    }
                    chunk_count++;
                    uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                    uint32_t num_tiles_to_read = std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);
                    tiles_read += num_tiles_to_read;
                }
            }
        }

        slices_received++;
    }

    // Subtract only this launch's ready credits instead of resetting. The semaphore is shared by
    // every launch of the cached op, and a persistent output lets a faster rank send the next
    // launch's increments before this reader exits; a reset would erase them and the next launch
    // would wait forever (the host-side startup barrier is skipped for persistent outputs).
    out_ready_sem.down(sem_target);

    // Flush any outstanding NOC transactions before the kernel exits.
    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();
}
