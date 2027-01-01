// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// All-gather of a group's sums of squares around the ring on one link: collect them from the group's cores, send them to
// the other chips' forwarders, and multicast the blocks of all chips to the group.
//
// The blocks lie in a buffer that outlives the program, at the same address on every chip: a peer that is ahead may
// write before this program starts. For the same reason successive programs alternate between two buffers and semaphores.
//
// Compile-time args: 0 semaphore "arrived", 1 semaphore "gathered", 2 cores of the group.
// Runtime args: 0 buffer, 1 global semaphore, 2 this chip, 3-4 hops forward and backward, 5-8 noc x, y of the group's
// first and last corner in the order of this NoC, 9 cores in the rectangle without this one, 10.. fabric connections.

#include "api/dataflow/dataflow_api.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "layout.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

using namespace residual_norm;

namespace {

volatile tt_l1_ptr uint32_t* word(uint32_t l1) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1); }

volatile PACKET_HEADER_TYPE* make_header(uint32_t l1, uint32_t hops) {
    auto* header = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(l1);
    header->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(hops)});
    return header;
}

void send(
    tt::tt_fabric::WorkerToFabricEdmSender& to,
    volatile PACKET_HEADER_TYPE* header,
    uint32_t l1,
    uint64_t destination,
    uint64_t semaphore) {
    header->to_noc_fused_unicast_write_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{destination, semaphore, 1, /*flush=*/true}, PACKET_BYTES);
    perform_payload_send(to, l1, PACKET_BYTES, header);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t ARRIVED = get_compile_time_arg_val(0), GATHERED = get_compile_time_arg_val(1);
    constexpr uint32_t GROUP_CORES = get_compile_time_arg_val(2);
    size_t arg = 0;
    const uint32_t buffer = get_arg_val<uint32_t>(arg++);
    const uint32_t received = get_arg_val<uint32_t>(arg++);
    const uint32_t chip = get_arg_val<uint32_t>(arg++);
    const uint32_t hops_forward = get_arg_val<uint32_t>(arg++), hops_backward = get_arg_val<uint32_t>(arg++);
    const uint32_t x0 = get_arg_val<uint32_t>(arg++), y0 = get_arg_val<uint32_t>(arg++);
    const uint32_t x1 = get_arg_val<uint32_t>(arg++), y1 = get_arg_val<uint32_t>(arg++);
    const uint32_t receivers = get_arg_val<uint32_t>(arg++);

    auto fabric =
        FabricConnectionManager::build_from_args<FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    const uint32_t headers = get_write_ptr(CB_HEADERS), header_bytes = get_tile_size(CB_HEADERS);
    volatile PACKET_HEADER_TYPE* forward[PACKETS];
    volatile PACKET_HEADER_TYPE* backward[PACKETS];
    for (uint32_t p = 0; p < PACKETS; ++p) {
        forward[p] = make_header(headers + 2 * p * header_bytes, hops_forward);
        backward[p] = make_header(headers + (2 * p + 1) * header_bytes, hops_backward);
    }
    fabric.open_finish();

    auto* arrived = word(get_semaphore(ARRIVED));
    noc_semaphore_wait(arrived, GROUP_CORES);
    noc_semaphore_set(arrived, 0);  // a trace replay does not initialize it again

    const uint32_t mine = buffer + chip * CHIP_BYTES;
    const uint64_t semaphore = safe_get_noc_addr(my_x[0], my_y[0], received, 0);  // fabric writes use NoC 0's x, y
    for (uint32_t p = 0; p < PACKETS; ++p) {
        const uint32_t l1 = mine + p * PACKET_BYTES;
        const uint64_t destination = safe_get_noc_addr(my_x[0], my_y[0], l1, 0);
        send(fabric.get_forward_connection(), forward[p], l1, destination, semaphore);
        send(fabric.get_backward_connection(), backward[p], l1, destination, semaphore);
    }
    noc_semaphore_wait(word(received), (CHIPS - 1) * PACKETS);
    noc_semaphore_set(word(received), 0);

    const uint32_t gathered = get_write_ptr(CB_GATHERED);  // the same address on the group's cores
    for (uint32_t c = 0; c < CHIPS; ++c) {
        const uint32_t offset = c * CHIP_BYTES;
        noc_async_write_multicast(
            buffer + offset, get_noc_multicast_addr(x0, y0, x1, y1, gathered + offset), USED_BYTES, receivers);
    }
    noc_async_writes_flushed();
    const uint32_t flag = get_semaphore(GATHERED);
    noc_semaphore_set(word(flag), 1);
    // Read it back: only then is the store sure to land before the NoC takes the word. The group would wait forever for
    // an old value.
    while (*word(flag) != 1) {
    }
    noc_semaphore_set_multicast(flag, get_noc_multicast_addr(x0, y0, x1, y1, flag), receivers);
    fabric.close_start();
    noc_async_write_barrier();
    noc_semaphore_set(word(flag), 0);
    fabric.close_finish();
}
