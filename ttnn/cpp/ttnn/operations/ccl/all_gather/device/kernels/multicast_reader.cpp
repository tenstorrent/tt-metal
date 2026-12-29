// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"

#include <cstdint>

#include "all_gather_common_metal2.hpp"

namespace ag = ttnn::operations::ccl::all_gather_walk;

// Multicast reader: CB producer, no fabric. Reads this worker's slice of our input once, packet by packet, writes it
// into our own output and hands the slots to the writer, which multicasts them. Then waits for every other device's
// done credit (see the protocol note in all_gather_common.hpp).
void kernel_main() {
    ///////////////////////////////////////////////////
    // COMPILE TIME ARGS
    ///////////////////////////////////////////////////
    constexpr ag::WalkGeometry geo = ag::walk_geometry_from_ct_args();
    constexpr uint32_t packet_cap = ag::packet_cap_from_ct_args<geo>();
    constexpr uint32_t packets_per_slot = get_named_compile_time_arg_val("packets_per_slot");
    constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");

    constexpr uint32_t unit_bytes = geo.unit_bytes;
    // The multicast writer keeps no fabric headers in the slot.
    constexpr ag::SlotLayout slot_layout =
        ag::checked_slot_layout<packets_per_slot, unit_bytes, 0, packet_cap, slot_bytes>();

    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////
    const uint32_t slice_start = get_arg(args::slice_start);  // walk elements [start, start + count)
    const uint32_t slice_count = get_arg(args::slice_count);
    const uint32_t device_idx = get_arg(args::device_idx);
    const uint32_t num_done_credits = get_arg(args::num_done_credits);  // one per route from every other device

    const auto input_tensor_accessor = TensorAccessor(tensor::input);
    const auto output_tensor_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer in0(dfb::in0);
    GlobalSemaphore done_sem(global_sem::done);

    ag::Walk walk(output_tensor_accessor, geo);
    ag::InputPieces<decltype(input_tensor_accessor)> input_pieces(input_tensor_accessor, geo);
    ag::PacketBuilder builder(walk, input_pieces, packet_cap);

    ///////////////////////////////////////////////////
    // MAIN
    ///////////////////////////////////////////////////

    walk.init(device_idx, slice_start, slice_count, 0, slice_count);
    ag::fill_slots(noc, in0, slot_layout, unit_bytes, builder, /*local_copy=*/true, [](uint32_t) {});

    ///////////////////////////////////////////////////
    // CLEANUP
    ///////////////////////////////////////////////////

    // Every other device's done credit has landed (each follows that device's data); take only this launch's.
    done_sem.down(num_done_credits);
    // The local copy has landed in our output before the op completes.
    noc.async_write_barrier();
}
