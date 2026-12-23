// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"

#include <cstdint>

#include "all_gather_common.hpp"

namespace ag = ttnn::operations::ccl::all_gather_walk;

// Store-and-forward reader: CB producer, no fabric. It starts at once: the init handshake gates only the writer's
// remote sends, so the first slots and the local copy overlap it. Iteration 0 reads this worker's slice of our
// contribution from the input; iteration i >= 1 re-reads the slice upstream relayed into our output in its iteration
// i - 1, gated on data_valid. Each slot carries up to packets_per_slot packets behind one read barrier (see
// ag::fill_slots and the protocol note in all_gather_common.hpp).
void kernel_main() {
    ///////////////////////////////////////////////////
    // COMPILE TIME ARGS
    ///////////////////////////////////////////////////
    constexpr ag::WalkGeometry geo = ag::walk_geometry_from_ct_args();
    constexpr uint32_t packet_cap = ag::packet_cap_from_ct_args<geo>();
    constexpr uint32_t packets_per_slot = get_named_compile_time_arg_val("packets_per_slot");
    constexpr uint32_t packet_header_size = get_named_compile_time_arg_val("packet_header_size");
    constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");

    constexpr uint32_t unit_bytes = geo.unit_bytes;
    constexpr uint32_t element_units = geo.element_units;
    constexpr uint32_t num_devices = geo.num_devices;
    constexpr ag::SlotLayout slot_layout =
        ag::checked_slot_layout<packets_per_slot, unit_bytes, packet_header_size, packet_cap, slot_bytes>();
    // The most units one slot carries.
    constexpr uint32_t slot_units = packets_per_slot * (packet_cap / unit_bytes);

    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////
    const uint32_t initial_device_index = get_arg(args::device_idx);  // iteration 0's contribution
    const uint32_t device_index_step = get_arg(args::device_index_step);
    const uint32_t num_iters = get_arg(args::num_iters);
    const uint32_t total_units = get_arg(args::total_units);  // units upstream delivers (completion wait)
    const uint32_t slice_start = get_arg(args::slice_start);  // walk elements [start, start + count)
    const uint32_t slice_count = get_arg(args::slice_count);
    const uint32_t final_skip = get_arg(args::final_skip);  // last iteration: walk positions skipped, taken
    const uint32_t final_count = get_arg(args::final_count);
    const bool local_copy = get_arg(args::local_copy) != 0;

    const auto input_tensor_accessor = TensorAccessor(tensor::input);
    const auto output_tensor_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer in0(dfb::in0);
    GlobalSemaphore data_valid_sem(global_sem::data_valid);

    ag::Walk walk(output_tensor_accessor, geo);
    ag::InputPieces<decltype(input_tensor_accessor)> input_pieces(input_tensor_accessor, geo);
    ag::RelayPieces relay_pieces(geo);
    ag::PacketBuilder input_builder(walk, input_pieces, packet_cap);
    ag::PacketBuilder relay_builder(walk, relay_pieces, packet_cap);

    ///////////////////////////////////////////////////
    // MAIN
    ///////////////////////////////////////////////////

    const uint32_t iter_units = slice_count * element_units;
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const bool last = iter + 1 == num_iters;
        const uint32_t skip = last ? final_skip : 0;
        const uint32_t take = last ? final_count : slice_count;
        walk.init(
            (initial_device_index + iter * device_index_step) % num_devices, slice_start, slice_count, skip, take);
        if (iter == 0) {
            // Local data (our own input tensor)
            ag::fill_slots(noc, in0, slot_layout, unit_bytes, input_builder, local_copy, [](uint32_t) {});
        } else {
            // Relay: upstream sent its iteration iter - 1 in walk order and signals cumulative units, so the first
            // `skip` elements of that pass precede ours. Wait before reserving: a slot holds at most slot_units, all
            // of this iteration, so the target covers every read of the slot and is reached without holding one (a
            // ring would deadlock otherwise).
            const uint32_t relay_base = (iter - 1) * iter_units + skip * element_units;
            const uint32_t take_units = take * element_units;
            ag::fill_slots(noc, in0, slot_layout, unit_bytes, relay_builder, false, [&](uint32_t consumed) {
                data_valid_sem.wait_min(relay_base + std::min(consumed + slot_units, take_units));
            });
        }
    }

    ///////////////////////////////////////////////////
    // CLEANUP
    ///////////////////////////////////////////////////

    // Completion: wait for every unit upstream sends us, then subtract only this launch's; a reset could drop the
    // next's.
    data_valid_sem.down(total_units);
    noc.async_atomic_barrier();
    // The local copy has landed in our output before the op completes.
    noc.async_write_barrier();
}
