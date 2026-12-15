// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"

#include <cstdint>
#include <type_traits>

#include "all_gather_common.hpp"

using address_t = uint32_t;
namespace fabric_api = tt::tt_fabric::linear::experimental;
namespace ag = ttnn::operations::ccl::all_gather_walk;

namespace {

// Store-and-forward: every packet goes to the immediate neighbor.
constexpr uint8_t num_hops = 1;

// The 2D route rides in the header; on 1D the hop count set by set_state is the whole route. Keyed on the header type
// because a mux client never gets the FABRIC_2D define.
FORCE_INLINE void set_route(volatile PACKET_HEADER_TYPE* hdr, uint16_t chip, uint16_t mesh) {
    if constexpr (std::is_base_of_v<tt::tt_fabric::HybridMeshPacketHeader, PACKET_HEADER_TYPE>) {
        fabric_set_unicast_route(reinterpret_cast<volatile tt::tt_fabric::HybridMeshPacketHeader*>(hdr), chip, mesh);
    }
}

// When to signal data_valid: after every `slots_per_sync` slots, and always after the last slot of an iteration, so a
// downstream wait target (capped at the iteration's units) is always reached.
class SyncCounter {
public:
    explicit SyncCounter(uint32_t slots_per_sync) : every_(slots_per_sync) {}

    // Accounts one popped slot; returns the units to signal now (0: not yet).
    uint32_t on_slot(const ag::SlotInfo& info) {
        pending_ += info.units;
        if (info.iter_end == 0 && ++slots_ < every_) {
            return 0;
        }
        slots_ = 0;
        const uint32_t units = pending_;
        pending_ = 0;
        return units;
    }

private:
    uint32_t every_, slots_ = 0, pending_ = 0;
};

// The writer's fabric connection: straight to its direction's fabric router, or (use_mux) one channel of the
// direction's fabric mux.
template <bool use_mux, uint8_t mux_num_buffers_per_channel>
class FabricConnection {
    using MuxSender = tt::tt_fabric::FabricMuxV2Sender<false, mux_num_buffers_per_channel>;
    using Connection = std::conditional_t<use_mux, MuxSender, tt::tt_fabric::RoutingPlaneConnectionManager>;

public:
    // Builds and opens the connection from its runtime args at arg_idx; advances arg_idx past them.
    explicit FabricConnection(size_t& arg_idx) : connection_(open(arg_idx)) {}

    FORCE_INLINE auto* sender() {
        if constexpr (use_mux) {
            return &connection_;
        } else {
            return &connection_.get(0).sender;
        }
    }

    FORCE_INLINE void close() {
        if constexpr (use_mux) {
            connection_.close();
        } else {
            tt::tt_fabric::common::experimental::close_connections(connection_);
        }
    }

private:
    // Reads the connection's runtime args at arg_idx, advancing arg_idx past them, and opens the connection.
    static FORCE_INLINE Connection open(size_t& arg_idx) {
        if constexpr (use_mux) {
            MuxSender mux = MuxSender::build_from_args(arg_idx);
            mux.open();
            return mux;
        } else {
            tt::tt_fabric::RoutingPlaneConnectionManager router;
            tt::tt_fabric::common::experimental::open_connections(router, 1, arg_idx);
            return router;
        }
    }

    Connection connection_;
};

}  // namespace

// Store-and-forward writer: CB consumer, connected straight to its direction's fabric router when it is the direction's
// only worker, else to one channel of the direction's fabric mux. Its one semaphore wait is the init handshake, before
// its first send, after it has sent its own (see the protocol note in all_gather_common.hpp); otherwise its progress
// depends only on the CB and the fabric connection. Per slot: encode each packet record into the slot's own
// header with the fabric setters, send header + payload, signal data_valid every slots_per_sync slots, flush, pop.
// Headers live in the slot, so flushing before the pop is what lets both the payload and its header be reused.
void kernel_main() {
    ///////////////////////////////////////////////////
    // COMPILE TIME ARGS
    ///////////////////////////////////////////////////
    constexpr uint32_t unit_bytes = get_named_compile_time_arg_val("unit_bytes");
    constexpr uint32_t packet_cap = get_named_compile_time_arg_val("packet_cap");
    constexpr uint32_t packets_per_slot = get_named_compile_time_arg_val("packets_per_slot");
    constexpr uint32_t packet_header_size = get_named_compile_time_arg_val("packet_header_size");
    constexpr uint32_t cb0_id = get_named_compile_time_arg_val("cb0_id");
    constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");
    constexpr uint32_t mux_num_buffers_per_channel = get_named_compile_time_arg_val("mux_num_buffers_per_channel");
    constexpr bool use_mux = get_named_compile_time_arg_val("use_mux") != 0;  // else straight to the fabric router

    constexpr ag::SlotLayout slot_layout =
        ag::checked_slot_layout<packets_per_slot, unit_bytes, packet_header_size, packet_cap, slot_bytes>();
    static_assert(
        sizeof(PACKET_HEADER_TYPE) <= slot_layout.header_stride, "the slot has no room for the fabric packet headers");

    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////
    size_t arg_idx = 0;
    const uint32_t num_iters = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t slice_count = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t final_count = get_arg_val<uint32_t>(arg_idx++);
    const address_t barrier_sem = get_arg_val<uint32_t>(arg_idx++);
    const address_t data_valid_sem = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t barrier_sem_noc0_x = get_arg_val<uint32_t>(arg_idx++);  // neighbor opposite-direction core
    const uint32_t barrier_sem_noc0_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t data_valid_sem_noc0_x = get_arg_val<uint32_t>(arg_idx++);  // mirror core (data_valid_sem target)
    const uint32_t data_valid_sem_noc0_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t slots_per_sync = get_arg_val<uint32_t>(arg_idx++);  // signal data_valid every this many slots
    const uint16_t neighbor_chip_id = get_arg_val<uint32_t>(arg_idx++);
    const uint16_t neighbor_mesh_id = get_arg_val<uint32_t>(arg_idx++);

    // A direction with no neighbor (a line endpoint) relays nothing; no fabric connection was made for it. Every other
    // writer runs to close, even with nothing to send: a mux hangs if a declared channel is never closed.
    if (num_iters == 0) {
        return;
    }

    ///////////////////////////////////////////////////
    // FABRIC INIT
    ///////////////////////////////////////////////////

    Noc noc;
    CircularBuffer cb(cb0_id);
    FabricConnection<use_mux, mux_num_buffers_per_channel> connection(arg_idx);
    auto* sender = connection.sender();

    // One signal header, re-encoded per signal; a flush always separates two uses.
    auto* signal = PacketHeaderPool::allocate_header(1);
    fabric_api::fabric_unicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        signal, num_hops, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, 1});
    set_route(signal, neighbor_chip_id, neighbor_mesh_id);
    // Tell the neighbor's opposite-direction worker we are alive: our output exists, and we are done reading the
    // previous launch's.
    fabric_api::fabric_unicast_noc_unicast_atomic_inc_with_state<
        UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
        sender,
        signal,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            ag::noc0_addr(barrier_sem_noc0_x, barrier_sem_noc0_y, barrier_sem), 1});
    noc.async_writes_flushed();

    // The headers of every slot are ours for the whole op (the reader never writes them), so each gets its command
    // type and route once: a unicast-write and a scatter-write header per packet. The CB starts at its base, and its
    // pages follow one another.
    for (uint32_t s = 0, slot = cb.get_read_ptr(); s < ag::kNumSlots; ++s, slot += slot_bytes) {
        for (uint32_t j = 0; j < packets_per_slot; ++j) {
            auto* unicast_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot_layout.unicast_header(slot, j));
            fabric_api::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::None>(unicast_hdr, num_hops);
            set_route(unicast_hdr, neighbor_chip_id, neighbor_mesh_id);
            auto* scatter_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot_layout.scatter_header(slot, j));
            fabric_api::fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::None>(
                scatter_hdr, num_hops);
            set_route(scatter_hdr, neighbor_chip_id, neighbor_mesh_id);
        }
    }
    // Our data goes into the neighbor's output: wait until it is alive (it sent its init the same way). Our reader
    // fills the slots meanwhile.
    ag::wait_and_consume(barrier_sem, 1);
    const uint64_t data_valid_addr = ag::noc0_addr(data_valid_sem_noc0_x, data_valid_sem_noc0_y, data_valid_sem);

    ///////////////////////////////////////////////////
    // MAIN
    ///////////////////////////////////////////////////

    SyncCounter sync(slots_per_sync);
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const uint32_t count = (iter + 1 == num_iters) ? final_count : slice_count;
        // An empty pass (empty slice, or an even-ring half of nothing) pushes no slot.
        for (bool iter_end = count == 0; !iter_end;) {
            cb.wait_front(1);
            const uint32_t slot = cb.get_read_ptr();
            ag::slot_acquire();
            const ag::SlotInfo info = *reinterpret_cast<const ag::SlotInfo*>(slot);
            for (uint32_t j = 0; j < info.packets; ++j) {
                const auto& rec = *reinterpret_cast<const ag::PacketRecord*>(slot_layout.record(slot, j));
                const uint32_t payload = slot_layout.payload(slot, j);
                if (rec.num_chunks == 1) {
                    fabric_api::fabric_unicast_noc_unicast_write_with_state<
                        UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                        sender,
                        reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot_layout.unicast_header(slot, j)),
                        payload,
                        tt::tt_fabric::NocUnicastCommandHeader{rec.dst[0]},
                        rec.payload_bytes);
                } else {
                    fabric_api::fabric_unicast_noc_scatter_write_with_state<
                        UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::ChunkSizes |
                        UnicastScatterWriteUpdateMask::PayloadSize>(
                        sender,
                        reinterpret_cast<volatile PACKET_HEADER_TYPE*>(slot_layout.scatter_header(slot, j)),
                        payload,
                        tt::tt_fabric::NocUnicastScatterCommandHeader(
                            rec.dst, rec.chunk_bytes, static_cast<uint8_t>(rec.num_chunks)),
                        rec.payload_bytes);
                }
            }
            // Same sender as the data, so the channel's FIFO lands the signal after the units it counts.
            if (const uint32_t units = sync.on_slot(info)) {
                fabric_api::fabric_unicast_noc_unicast_atomic_inc_with_state<
                    UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
                    sender, signal, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{data_valid_addr, units});
            }
            // Payload, headers and the signal have left L1 before the reader may refill the slot.
            noc.async_writes_flushed();
            cb.pop_front(1);
            iter_end = info.iter_end != 0;
        }
    }

    ///////////////////////////////////////////////////
    // CLEANUP
    ///////////////////////////////////////////////////

    noc.async_write_barrier();
    noc.async_atomic_barrier();
    connection.close();
}
