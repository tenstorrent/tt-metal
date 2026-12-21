// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/debug/assert.h"
#include "api/debug/dprint.h"
#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include <array>

FORCE_INLINE bool is_master(uint32_t master_x, uint32_t master_y, uint32_t worker_x, uint32_t worker_y) {
    return master_x == worker_x && master_y == worker_y;
}

uint32_t increment_arg_idx(uint32_t& arg_idx, uint32_t num_args = 1) {
    uint32_t old_arg_idx = arg_idx;
    arg_idx += num_args;
    return old_arg_idx;
}

// Used to signal an operation that it can start processing data, resulting in overlapping
struct OpSignaler {
    Noc noc;
    uint32_t num_workers_to_sync = 0;
    uint32_t* workers_noc_coords = nullptr;  // Worker NOC coordinates [x1, y1, x2, y2...], first one is for master
    Semaphore<> worker_sync_sem{0};

    uint32_t num_fused_op_cores_to_signal = 0;
    uint32_t* signal_op_cores_noc_coords = nullptr;
    Semaphore<> signal_op_sem{0};
    bool mcast_signal_op_cores = true;
    uint32_t curr_worker_is_master = 0;
    uint32_t curr_worker_index = 0;  // this worker's row-major core id (selects its per-core counter slot)

    bool initialized = false;

    OpSignaler() {}

    OpSignaler(uint32_t& rt_args_idx) {
        // Runtime args
        this->num_workers_to_sync = get_arg_val<uint32_t>(rt_args_idx++);
        this->curr_worker_index = get_arg_val<uint32_t>(rt_args_idx++);
        this->worker_sync_sem = Semaphore<>(get_arg_val<uint32_t>(rt_args_idx++));
        this->workers_noc_coords = (uint32_t*)get_arg_addr(
            increment_arg_idx(rt_args_idx, this->num_workers_to_sync * 2));  // Skip over the number of workers

        this->num_fused_op_cores_to_signal = get_arg_val<uint32_t>(rt_args_idx++);
        this->signal_op_cores_noc_coords =
            (uint32_t*)get_arg_addr(increment_arg_idx(rt_args_idx, this->num_fused_op_cores_to_signal * 2));
        this->signal_op_sem = Semaphore<>(get_arg_val<uint32_t>(rt_args_idx++));
        this->mcast_signal_op_cores = get_arg_val<uint32_t>(rt_args_idx++) == 1;

        this->init_master();
        this->initialized = true;
    }

    // The same signaler with its core-invariant args (worker count, sync semaphore, worker NOC list, signal-op core
    // count and NOC list, signal semaphore, mcast flag: the constructor above's order, keep the two in sync) in the
    // kernel's common runtime args from common_args_idx on, and only this worker's index in its own runtime args.
    OpSignaler(uint32_t& rt_args_idx, uint32_t common_args_idx) {
        this->curr_worker_index = get_arg_val<uint32_t>(rt_args_idx++);
        this->num_workers_to_sync = get_common_arg_val<uint32_t>(common_args_idx++);
        this->worker_sync_sem = Semaphore<>(get_common_arg_val<uint32_t>(common_args_idx++));
        this->workers_noc_coords = (uint32_t*)get_common_arg_addr(common_args_idx);
        common_args_idx += this->num_workers_to_sync * 2;

        this->num_fused_op_cores_to_signal = get_common_arg_val<uint32_t>(common_args_idx++);
        this->signal_op_cores_noc_coords = (uint32_t*)get_common_arg_addr(common_args_idx);
        common_args_idx += this->num_fused_op_cores_to_signal * 2;
        this->signal_op_sem = Semaphore<>(get_common_arg_val<uint32_t>(common_args_idx++));
        this->mcast_signal_op_cores = get_common_arg_val<uint32_t>(common_args_idx++) == 1;

        this->init_master();
        this->initialized = true;
    }

    void init_master() {
        this->curr_worker_is_master = is_master(
            this->workers_noc_coords[0],
            this->workers_noc_coords[1],
            this->workers_noc_coords[this->curr_worker_index * 2],
            this->workers_noc_coords[this->curr_worker_index * 2 + 1]);
    }

    void synchronize_workers_and_signal_op(uint32_t fused_op_core_idx) {
        ASSERT(this->initialized);
        if (this->curr_worker_is_master) {
            // Wait for all the slaves to finish their work
            if (this->num_workers_to_sync > 1) {
                this->worker_sync_sem.wait(this->num_workers_to_sync - 1);
            }

            // Send signal to op
            if (this->mcast_signal_op_cores) {
                for (uint32_t i = 0; i < this->num_fused_op_cores_to_signal; i++) {
                    this->signal_op_sem.up(
                        this->noc,
                        this->signal_op_cores_noc_coords[i * 2],
                        this->signal_op_cores_noc_coords[i * 2 + 1],
                        1);
                }
            } else {
                this->signal_op_sem.up(
                    this->noc,
                    this->signal_op_cores_noc_coords[fused_op_core_idx * 2],
                    this->signal_op_cores_noc_coords[fused_op_core_idx * 2 + 1],
                    1);
            }

            if (this->num_workers_to_sync > 1) {
                // Clear the master semaphore, so that it can be used again
                this->worker_sync_sem.set(0);

                // Clear the slave semaphores, so that they can continue processing
                for (uint32_t i = 1; i < this->num_workers_to_sync;
                     i++) {  // Skip the first set of coords because they are for master worker
                    this->worker_sync_sem.up(
                        this->noc, this->workers_noc_coords[i * 2], this->workers_noc_coords[i * 2 + 1], 1);
                }
            }
        } else {
            // Signal the master that this slave has finished its work
            this->worker_sync_sem.up(this->noc, this->workers_noc_coords[0], this->workers_noc_coords[1], 1);

            // Wait for the master to signal that this slave is ready to continue
            this->worker_sync_sem.wait(1);

            // Clear the slave semaphore, so that it can be used again
            this->worker_sync_sem.set(0);
        }
    }

    // Per-core fused-op signaling (NO worker barrier)
    void signal_op_per_core(uint32_t counter_base_l1) {
        ASSERT(this->initialized);
        const uint32_t counter_addr = counter_base_l1 + this->curr_worker_index * sizeof(uint32_t);
        for (uint32_t i = 0; i < this->num_fused_op_cores_to_signal; i++) {
            const uint64_t dst_noc_addr = ::get_noc_addr(
                this->signal_op_cores_noc_coords[i * 2],
                this->signal_op_cores_noc_coords[i * 2 + 1],
                counter_addr,
                this->noc.get_noc_id());
            noc_semaphore_inc(dst_noc_addr, 1, this->noc.get_noc_id());
        }
    }
};

// Used by datacopy kernel
FORCE_INLINE void advance_start_page_idx(
    uint32_t& start_page_idx,
    uint32_t& curr_ring_index,
    const uint32_t ring_size,
    const uint32_t is_clockwise_direction,
    const uint32_t output_page_offset,
    const uint32_t last_output_page_offset) {
    if (is_clockwise_direction) {
        bool is_wraparound_ring_index = curr_ring_index == 0;
        if (is_wraparound_ring_index) {
            start_page_idx += last_output_page_offset;
            curr_ring_index = ring_size - 1;
        } else {
            start_page_idx -= output_page_offset;
            curr_ring_index--;
        }
    } else {
        // counter clockwise direction
        bool is_wraparound_ring_index = curr_ring_index == ring_size - 1;
        if (is_wraparound_ring_index) {
            start_page_idx -= last_output_page_offset;
            curr_ring_index = 0;
        } else {
            start_page_idx += output_page_offset;
            curr_ring_index++;
        }
    }
}

struct MatmulOpReceiver {
    static constexpr uint32_t num_directions = 2;  // ASSUMPTION: Always 2 directions
    uint32_t num_tensor_slices = 0;

    bool wait_for_op_signal = 0;
    uint32_t num_transfers = 0;
    uint32_t ring_size = 0;
    uint32_t tensor_slice_shape_width = 0;  // In tiles
    uint32_t output_page_offset = 0;
    uint32_t last_output_page_offset = 0;

    uint32_t num_blocks = 0;
    uint32_t num_blocks_per_slice = 0;

    // Used to track internal state
    std::array<uint32_t, num_directions> ring_idxs = {};
    std::array<uint32_t, num_directions> start_page_idxs = {};
    std::array<bool, num_directions> is_clockwise_dirs = {};
    std::array<uint32_t, num_directions> signal_op_semaphore_ids = {};
    uint32_t curr_dir = 0;
    uint32_t curr_transfer_idx = 0;

    bool initialized = false;

    MatmulOpReceiver() {}

    MatmulOpReceiver(
        bool wait_for_op_signal,
        uint32_t& rt_args_idx,
        uint32_t num_blocks,
        uint32_t tiles_per_block  // Across the same dimension as tensor_slice_shape_width
        ) :
        wait_for_op_signal(wait_for_op_signal), num_blocks(num_blocks) {
        // Runtime args
        this->num_transfers = get_arg_val<uint32_t>(rt_args_idx++);
        this->ring_size = get_arg_val<uint32_t>(rt_args_idx++);
        uint32_t start_ring_index = get_arg_val<uint32_t>(rt_args_idx++);
        this->tensor_slice_shape_width = get_arg_val<uint32_t>(rt_args_idx++);
        this->output_page_offset = get_arg_val<uint32_t>(rt_args_idx++);
        this->last_output_page_offset = get_arg_val<uint32_t>(rt_args_idx++);
        uint32_t is_clockwise_direction = get_arg_val<uint32_t>(rt_args_idx++);

        if (this->wait_for_op_signal) {
            this->signal_op_semaphore_ids[0] = get_arg_val<uint32_t>(rt_args_idx++);
            this->signal_op_semaphore_ids[1] = get_arg_val<uint32_t>(rt_args_idx++);
        }

        this->num_tensor_slices = this->num_transfers * this->num_directions;

        // Setup internal states for bi-direction
        this->ring_idxs[0] = start_ring_index;
        this->ring_idxs[1] = start_ring_index;

        this->start_page_idxs[0] = this->ring_idxs[0] * this->output_page_offset;
        this->start_page_idxs[1] = this->ring_idxs[1] * this->output_page_offset;

        this->is_clockwise_dirs[0] = is_clockwise_direction;
        this->is_clockwise_dirs[1] = !is_clockwise_direction;

        this->num_blocks_per_slice = this->tensor_slice_shape_width / tiles_per_block;
        ASSERT(this->num_tensor_slices * this->num_blocks_per_slice == this->num_blocks);

        this->curr_dir =
            is_clockwise_direction ? 1 : 0;  // Anti-clockwise direction is the first since it has local slice
        this->curr_transfer_idx = 0;

        this->initialized = true;
    }

    void update_current_block_start_tile_id(
        const uint32_t& block_idx, uint32_t& curr_block_start_tile_id, const uint32_t& tensor_start_tile_id) {
        ASSERT(this->initialized);
        if (block_idx % this->num_blocks_per_slice == 0) {  // Aligned to the start of a tensor slice
            if (this->curr_transfer_idx != 0) {  // Skip update for local slice

                // Update the start page idx of the tensor slice in curr_direction
                advance_start_page_idx(
                    this->start_page_idxs[this->curr_dir],
                    this->ring_idxs[this->curr_dir],
                    this->ring_size,
                    this->is_clockwise_dirs[this->curr_dir],
                    this->output_page_offset,
                    this->last_output_page_offset);
            }

            // Use the new start page idx to find the start tile id of the current tensor slice
            curr_block_start_tile_id = tensor_start_tile_id + this->start_page_idxs[this->curr_dir];

            // Index of the current tensor slice in a certain direction
            uint32_t tensor_slice_cnt = (this->curr_transfer_idx) / this->num_directions;

            // Wait for a semaphore signal to start processing the tensor slice
            if (this->wait_for_op_signal) {
                Semaphore<>(this->signal_op_semaphore_ids[this->curr_dir]).wait_min(tensor_slice_cnt + 1);
            }

            // Update the relevant internal states
            this->curr_transfer_idx++;
            this->curr_dir = !this->curr_dir;  // Change direction
        }
    }

    // every_slice_signalled: the all-gather signals this core once per slice in each direction, not only for the
    // slice this core holds, so the owner waits for its slice's count. Otherwise it gets exactly one signal.
    template <bool every_slice_signalled = false>
    uint32_t align_to_slice_and_sync(uint32_t block_idx, uint32_t sender_id) {
        ASSERT(this->initialized);

        // Align the id to the start of the tensor slice in order of processing from all gather
        uint32_t block_id = this->ring_idxs[this->curr_dir];

        if (block_idx % this->num_blocks_per_slice == 0) {  // Aligned to the start of a tensor slice

            if (this->curr_transfer_idx != 0) {  // Skip update for local slice
                // Change direction
                this->curr_dir = !this->curr_dir;

                // Update the start page idx of the tensor slice in curr_direction
                // We only want to know the update for the ring index
                advance_start_page_idx(
                    this->start_page_idxs[this->curr_dir],
                    this->ring_idxs[this->curr_dir],
                    this->ring_size,
                    this->is_clockwise_dirs[this->curr_dir],
                    this->output_page_offset,
                    this->last_output_page_offset);
            }

            // Update the alignment
            block_id = this->ring_idxs[this->curr_dir];

            // Wait for a semaphore signal to start processing the tensor slice
            if (this->wait_for_op_signal && block_id == sender_id) {
                if constexpr (every_slice_signalled) {
                    // Every slice has arrived once the first pass over the ring is done.
                    if (this->curr_transfer_idx < this->ring_size) {
                        uint32_t tensor_slice_cnt = (this->curr_transfer_idx) / this->num_directions;
                        Semaphore<>(this->signal_op_semaphore_ids[this->curr_dir]).wait_min(tensor_slice_cnt + 1);
                    }
                } else {
                    Semaphore<>(this->signal_op_semaphore_ids[this->curr_dir]).wait_min(1);
                }
            }

            this->curr_transfer_idx++;
        }

        return block_id;
    }
};

struct ReduceScatterOpReceiver {
    uint32_t signal_op_semaphore_id = 0;

    bool initialized = false;

    ReduceScatterOpReceiver() {}

    ReduceScatterOpReceiver(uint32_t& rt_args_idx) {
        // Runtime args
        this->signal_op_semaphore_id = get_arg_val<uint32_t>(rt_args_idx++);

        this->initialized = true;
    }

    void wait_for_matmul_batch(const uint32_t& batch_idx) {
        ASSERT(this->initialized);
        Semaphore<>(this->signal_op_semaphore_id).wait_min(batch_idx + 1);
    }
};
