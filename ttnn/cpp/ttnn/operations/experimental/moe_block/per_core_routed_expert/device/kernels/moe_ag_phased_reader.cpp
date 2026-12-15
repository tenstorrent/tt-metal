// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The minimal default all-gather's reader (all_gather_async/device/kernels/minimal_default_reader.cpp: interleaved
// tensors, no fused-op signaling) run for several tensors in a row on the same workers and fabric connections: phase 0
// the all-gather's own tensor (its compile-time shape), then further tensors of the same page size gathered on dim 2
// (common args after AllGatherCommonArgs: their count, then per tensor: input, output, input_Ht, input_Wt,
// batch_head_count, a local semaphore and the count it must reach before the tensor's local slice is read (0: no
// wait), e.g. when its producers run in the same program).

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/kernels/all_gather_worker_split.hpp"
#include <cstdint>
#include <utility>
#include "api/tensor/noc_traits.h"

using address_t = uint32_t;
using ttnn::ccl::Topology;

constexpr uint32_t ring_size = get_compile_time_arg_val(0);
constexpr uint32_t my_chip_id = get_compile_time_arg_val(1);
constexpr uint32_t cb_output_id = get_compile_time_arg_val(2);
constexpr uint32_t num_tiles_to_write_per_packet = get_compile_time_arg_val(3);
constexpr uint32_t page_size = get_compile_time_arg_val(4);
constexpr uint32_t num_targets_forward_direction = get_compile_time_arg_val(5);
constexpr uint32_t num_targets_backward_direction = get_compile_time_arg_val(6);
constexpr Topology topology = static_cast<Topology>(get_compile_time_arg_val(7));
constexpr uint32_t gather_dim = get_compile_time_arg_val(8);
constexpr uint32_t input_batch_head_count0 = get_compile_time_arg_val(9);
constexpr uint32_t input_tensor_Wt0 = get_compile_time_arg_val(10);
constexpr uint32_t input_tensor_C0 = get_compile_time_arg_val(11);
constexpr uint32_t output_tensor_Wt0 = get_compile_time_arg_val(12);
constexpr uint32_t output_tensor_C0 = get_compile_time_arg_val(13);
constexpr bool fuse_op = get_compile_time_arg_val(14);
constexpr uint32_t reverse = get_compile_time_arg_val(15) == 1;
static_assert(!fuse_op && !reverse && topology == Topology::Ring, "the phased all-gather: plain ring only");

constexpr uint32_t ct_idx = 16;
constexpr auto input_tensor_args = TensorAccessorArgs<ct_idx>();
constexpr auto output_tensor_args = TensorAccessorArgs<ct_idx + input_tensor_args.num_compile_time_args()>();

// the later phases' common args: their count, then per phase PHASE_ARGS words
constexpr uint32_t P1 = ttnn::ccl::AllGatherCommonArgs::count;
constexpr uint32_t PHASE_ARGS = 7;

struct Phase {
    uint32_t input_address, output_address;
    uint32_t gather_dim, batch_head_count, input_Wt, input_C, output_Wt, output_C, input_Ht;
};

template <typename InAcc, typename OutAcc>
FORCE_INLINE void run_phase(
    const Phase& ph,
    const InAcc& input_addrgen,
    const OutAcc& output_addrgen,
    CircularBuffer& cb_output,
    Noc& noc_obj,
    bool direction,
    size_t out_ready_sem,
    uint32_t global_worker_id,
    uint32_t global_worker_count,
    uint32_t chunks_per_sync_or_zero,
    uint32_t& sem_target,
    uint32_t local_ready_sem,
    uint32_t local_ready_count) {
    const AllGatherWorkerSplit split = all_gather_worker_split(
        global_worker_id,
        global_worker_count,
        ph.input_Ht,
        ph.input_Wt,
        ph.output_Wt,
        num_tiles_to_write_per_packet,
        chunks_per_sync_or_zero);
    const uint32_t input_tile_id_start = split.input_tile_id_start;
    const uint32_t input_tile_id_end = split.input_tile_id_end;
    const uint32_t start_pages_read_in_row = split.start_pages_read_in_row;
    const uint32_t start_row_offset = split.start_row_offset;
    const uint32_t chunks_per_sync = split.chunks_per_sync;
    const uint32_t output_tensor_Ht = ph.gather_dim == 2 ? ph.input_Ht * ring_size : ph.input_Ht;

    if (local_ready_count > 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_ready_sem), local_ready_count);
    }

    // Push out our local slice
    uint32_t tiles_read = input_tile_id_start;
    uint32_t tiles_to_read = input_tile_id_end;
    uint32_t output_tile_id_start = 0;
    for (uint32_t bh_idx = 0; bh_idx < ph.batch_head_count; bh_idx++) {
        while (tiles_read < tiles_to_read) {
            uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
            uint32_t num_tiles_to_read = std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);

            cb_output.reserve_back(num_tiles_to_write_per_packet);
            size_t l1_write_addr = cb_output.get_write_ptr();
            for (uint32_t j = 0; j < num_tiles_to_read; ++j) {
                uint32_t tile_id = output_tile_id_start + tiles_read;
                uint64_t noc_read_addr = input_addrgen.get_noc_addr(tile_id);
                noc_async_read(noc_read_addr, l1_write_addr, page_size);
                l1_write_addr += page_size;
                tiles_read++;
            }
            noc_obj.async_read_barrier();
            cb_output.push_back(num_tiles_to_write_per_packet);
        }
        tiles_read = input_tile_id_start;
        tiles_to_read = input_tile_id_end;
        output_tile_id_start += ph.input_Wt * ph.input_Ht;
    }

    uint32_t slices_received = 0;
    uint32_t slices_expected = 0;
    uint32_t writes_expected = 0;
    if (direction == 1) {
        slices_expected = num_targets_backward_direction;
        writes_expected = num_targets_backward_direction - 1;
    } else {
        slices_expected = num_targets_forward_direction;
        writes_expected = num_targets_forward_direction - 1;
    }

    bool split_forwarding_enabled = false;
    if (ring_size % 2 == 0 && ring_size > 2 && input_tile_id_end - input_tile_id_start >= 2) {
        split_forwarding_enabled = true;
        if (direction == 1) {
            slices_expected++;
            writes_expected++;
        }
    }

    uint32_t chunk_count = 0;
    uint32_t slices_forwarded = 0;
    while (slices_received < slices_expected) {
        bool is_last_slice = (slices_received == slices_expected - 1);
        bool is_split_slice = split_forwarding_enabled && is_last_slice;

        int sender_chip_id;
        uint32_t actual_sender_chip_id;
        if (direction == 1) {
            sender_chip_id = my_chip_id + slices_received + 1;
            actual_sender_chip_id = (sender_chip_id >= (int)ring_size) ? sender_chip_id - ring_size : sender_chip_id;
        } else {
            sender_chip_id = my_chip_id - (slices_received + 1);
            actual_sender_chip_id = (sender_chip_id < 0) ? ring_size + sender_chip_id : sender_chip_id;
        }
        bool should_forward = ((slices_received + 1) < (writes_expected + 1));
        bool is_last_forwarded_slice = should_forward && (slices_forwarded == writes_expected - 1);
        bool is_split_forwarded_slice = split_forwarding_enabled && is_last_forwarded_slice;

        if (should_forward) {
            uint32_t output_tile_id_start = 0;
            uint32_t slice_Wt = ph.input_Wt;
            uint32_t stride_Wt = ph.output_Wt;
            uint32_t total_tiles = input_tile_id_end - input_tile_id_start;
            uint32_t first_half_tiles = is_split_forwarded_slice ? total_tiles / 2 : 0;

            if (ph.gather_dim == 3) {
                output_tile_id_start = actual_sender_chip_id * ph.input_Wt;
            } else if (ph.gather_dim == 2) {
                output_tile_id_start = actual_sender_chip_id * ph.input_Ht * ph.input_Wt;
            } else if (ph.gather_dim == 1) {
                output_tile_id_start = actual_sender_chip_id * ph.input_C * ph.input_Ht * ph.input_Wt;
            } else {
                output_tile_id_start = actual_sender_chip_id * ph.batch_head_count * ph.input_Ht * ph.input_Wt;
            }

            uint32_t num_channels_processed_in_current_batch = 0;
            for (uint32_t bh_idx = 0; bh_idx < ph.batch_head_count; bh_idx++) {
                chunk_count = 0;
                uint32_t cb_row_offset = start_row_offset;
                uint32_t cb_pages_read_in_row = start_pages_read_in_row;
                if (is_split_forwarded_slice && direction == 1) {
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
                uint32_t cb_tile_start = is_split_forwarded_slice && direction == 1
                                             ? input_tile_id_start + first_half_tiles
                                             : input_tile_id_start;
                uint32_t cb_tile_end = is_split_forwarded_slice && direction == 0
                                           ? input_tile_id_start + first_half_tiles
                                           : input_tile_id_end;
                uint32_t cb_tiles_pushed = cb_tile_start;
                uint32_t sem_iter_pos = input_tile_id_start;
                while (sem_iter_pos < input_tile_id_end) {
                    if (chunk_count % chunks_per_sync == 0) {
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ready_sem), sem_target + 1);
                        sem_target++;
                    }
                    chunk_count++;
                    uint32_t tiles_remaining = input_tile_id_end - sem_iter_pos;
                    sem_iter_pos += std::min(tiles_remaining, num_tiles_to_write_per_packet);
                    while (cb_tiles_pushed < cb_tile_end) {
                        uint32_t cb_tiles_remaining = cb_tile_end - cb_tiles_pushed;
                        uint32_t num_tiles_to_read = std::min(cb_tiles_remaining, num_tiles_to_write_per_packet);
                        if (cb_tiles_pushed + num_tiles_to_read <= sem_iter_pos) {
                            cb_output.reserve_back(num_tiles_to_write_per_packet);
                            size_t l1_write_addr = cb_output.get_write_ptr();
                            for (uint32_t j = 0; j < num_tiles_to_read; ++j) {
                                uint32_t tile_id = output_tile_id_start + cb_row_offset + cb_pages_read_in_row;
                                uint64_t noc_read_addr = output_addrgen.get_noc_addr(tile_id);
                                noc_async_read(noc_read_addr, l1_write_addr, page_size);
                                l1_write_addr += page_size;
                                cb_pages_read_in_row++;
                                if (cb_pages_read_in_row >= slice_Wt) {
                                    cb_row_offset += stride_Wt;
                                    cb_pages_read_in_row = 0;
                                }
                            }
                            noc_obj.async_read_barrier();
                            cb_output.push_back(num_tiles_to_write_per_packet);
                            cb_tiles_pushed += num_tiles_to_read;
                        } else {
                            break;
                        }
                    }
                }
                num_channels_processed_in_current_batch++;
                if (ph.gather_dim == 1 && num_channels_processed_in_current_batch == ph.input_C) {
                    output_tile_id_start += ph.output_Wt * output_tensor_Ht * (ph.output_C - ph.input_C + 1);
                } else {
                    output_tile_id_start += ph.output_Wt * output_tensor_Ht;
                }
                if (num_channels_processed_in_current_batch == ph.input_C) {
                    num_channels_processed_in_current_batch = 0;
                }
            }
            slices_forwarded++;
        } else {
            for (uint32_t bh_idx = 0; bh_idx < ph.batch_head_count; bh_idx++) {
                chunk_count = 0;
                tiles_read = input_tile_id_start;
                tiles_to_read = input_tile_id_end;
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
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ready_sem), sem_target + 1);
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
}

void kernel_main() {
    uint32_t arg_idx = 0;
    const bool direction = get_arg_val<uint32_t>(arg_idx++);  // 0 is forward, 1 is backward
    size_t out_ready_sem = get_common_arg_val<uint32_t>(ttnn::ccl::AllGatherCommonArgs::semaphore_0 + direction);
    const auto global_worker_id = get_arg_val<uint32_t>(arg_idx++);
    const auto global_worker_count = get_arg_val<uint32_t>(arg_idx++);
    const auto chunks_per_sync_or_zero = get_arg_val<uint32_t>(arg_idx++);

    Noc noc_obj;
    CircularBuffer cb_output(cb_output_id);
    uint32_t sem_target = 0;

    const Phase p0{
        .input_address = get_common_arg_val<address_t>(ttnn::ccl::AllGatherCommonArgs::input),
        .output_address = get_common_arg_val<address_t>(ttnn::ccl::AllGatherCommonArgs::output),
        .gather_dim = gather_dim,
        .batch_head_count = input_batch_head_count0,
        .input_Wt = input_tensor_Wt0,
        .input_C = input_tensor_C0,
        .output_Wt = output_tensor_Wt0,
        .output_C = output_tensor_C0,
        .input_Ht = get_common_arg_val<uint32_t>(ttnn::ccl::AllGatherCommonArgs::input_Ht)};
    {
        const auto in = TensorAccessor(input_tensor_args, p0.input_address);
        const auto out = TensorAccessor(output_tensor_args, p0.output_address);
        run_phase(
            p0,
            in,
            out,
            cb_output,
            noc_obj,
            direction,
            out_ready_sem,
            global_worker_id,
            global_worker_count,
            chunks_per_sync_or_zero,
            sem_target,
            0,
            0);
    }
    // the later phases: their tensors are interleaved in DRAM like phase 0's (checked on the host)
    const uint32_t phases = get_common_arg_val<uint32_t>(P1);
    for (uint32_t i = 0; i < phases; ++i) {
        const uint32_t a = P1 + 1 + i * PHASE_ARGS;
        const uint32_t wt = get_common_arg_val<uint32_t>(a + 3);
        const Phase p{
            .input_address = get_common_arg_val<address_t>(a + 0),
            .output_address = get_common_arg_val<address_t>(a + 1),
            .gather_dim = 2,
            .batch_head_count = get_common_arg_val<uint32_t>(a + 4),
            .input_Wt = wt,
            .input_C = 1,
            .output_Wt = wt,
            .output_C = 1,
            .input_Ht = get_common_arg_val<uint32_t>(a + 2)};
        const auto in = TensorAccessor(input_tensor_args, p.input_address);
        const auto out = TensorAccessor(output_tensor_args, p.output_address);
        const uint32_t wait = get_common_arg_val<uint32_t>(a + 6);
        run_phase(
            p,
            in,
            out,
            cb_output,
            noc_obj,
            direction,
            out_ready_sem,
            global_worker_id,
            global_worker_count,
            chunks_per_sync_or_zero,
            sem_target,
            wait > 0 ? get_semaphore(get_common_arg_val<uint32_t>(a + 5)) : 0,
            wait);
    }

    noc_semaphore_inc(get_noc_addr(out_ready_sem), uint32_t{0} - sem_target);
    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();
    // done targets (common args after the phases: count, semaphore id, then NoC x | y << 16 each): every slice this
    // worker waits for has landed; one increment on each target (e.g. the cores that read the gathered tensor)
    const uint32_t done_at = P1 + 1 + phases * PHASE_ARGS;
    const uint32_t done_targets = get_common_arg_val<uint32_t>(done_at);
    if (done_targets > 0) {
        const uint32_t sem = get_semaphore(get_common_arg_val<uint32_t>(done_at + 1));
        for (uint32_t c = 0; c < done_targets; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(done_at + 2 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
        }
        noc_obj.async_atomic_barrier();
    }
}
