// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Hub, sender: this direction's packets over its link into the writing cores' L1, each with an increment of the core's
// count of what has landed from this device.
//
// A device's buffers are free once its program runs, and it says so: `ready`, on the hubs that send to it, two
// persistent counters for even and odd calls that are never reset.  Call n + 2 of a device starts after its call n + 1,
// which needed every peer's call n + 1, so an even call never counts in with the next.  The landing counts are reset by
// the writing cores: no packet of the next call comes before the device is ready for it.  A count needs no flush at the
// last router: it follows its packet's data to the same core over the same NoC and virtual channel, so it cannot arrive
// first; waiting for each packet's acknowledgement would cost a third of the rate.
#include "scatter_common.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
using namespace tt::tt_fabric::linear::experimental;

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), link = get_arg_val<uint32_t>(1), forward = get_arg_val<uint32_t>(2),
                   parts_addr = get_arg_val<uint32_t>(3), opposite_x = get_arg_val<uint32_t>(4),
                   opposite_y = get_arg_val<uint32_t>(5), calls_addr = get_arg_val<uint32_t>(6);
    constexpr uint32_t READY = 7, LANDED = 9,
                       CORES = LANDED + DEVICES - 1;  // [parity]; [sender, without the owner]; x | y << 16
    size_t connection_arg = CORES + WRITERS;
    constexpr uint32_t bytes = get_named_compile_time_arg_val("tile_bytes"), HEADERS = 4;
    const auto word = [](uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); };

    invalidate_l1_cache();
    const uint32_t call = *word(calls_addr), parity = call & 1, range = forward ? DEVICES - 1 - rank : rank;
    if (range) {
        auto connection =
            tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
        connection.open();
        PacketHeaderPool::reset();
        volatile PACKET_HEADER_TYPE* headers[HEADERS];
        for (auto& header : headers) {
            header = PacketHeaderPool::allocate_header();
        }
        // to the peers this way: their hub for the way back may send here
        fabric_multicast_noc_unicast_atomic_inc(
            &connection,
            headers[0],
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                safe_get_noc_addr(opposite_x, opposite_y, get_arg_val<uint32_t>(READY + parity), 0), 1, false},
            1,
            range);
        noc_async_writes_flushed();
        noc_semaphore_wait_min(word(get_arg_val<uint32_t>(READY + parity)), range * (call / 2 + 1));
        uint32_t held = 0;
        for_packets(rank, link, forward, [&](uint32_t peer, uint32_t hops, uint32_t unit) {
            cb_wait_front(cb_packets, held + 1);
            const uint32_t source = rank < peer ? rank : rank - 1, xy = get_arg_val<uint32_t>(CORES + unit % WRITERS),
                           dst = parts_addr + (unit / WRITERS * DEVICES + 1 + source) * UNIT_TILES * bytes;
            fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &connection,
                headers[held],
                get_read_ptr(cb_packets) + held * UNIT_TILES * bytes,
                unit_tiles(unit) * bytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(xy & 0xFFFF, xy >> 16, dst, 0),
                    safe_get_noc_addr(xy & 0xFFFF, xy >> 16, get_arg_val<uint32_t>(LANDED + source), 0),
                    1,
                    false},
                static_cast<uint8_t>(hops));
            if (++held == HEADERS) {
                noc_async_writes_flushed();  // the headers and the packets' slots are free
                cb_pop_front(cb_packets, HEADERS);
                held = 0;
            }
        });
        noc_async_writes_flushed();
        cb_pop_front(cb_packets, held);
        connection.close();
    }
    *word(calls_addr) = call + 1;
    noc_async_full_barrier();
}
