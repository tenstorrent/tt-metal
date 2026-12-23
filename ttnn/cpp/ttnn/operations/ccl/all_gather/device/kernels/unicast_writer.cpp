// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"

#include <cstdint>
#include <type_traits>

#include "all_gather_common.hpp"

namespace fabric_api = tt::tt_fabric::linear::experimental;
namespace ag = ttnn::operations::ccl::all_gather_walk;

namespace {

// Store-and-forward: every packet goes to the immediate neighbor.
constexpr uint8_t num_hops = 1;

// The 2D route rides in the header; on 1D the hop count set by set_state is the whole route. Keyed on the header type,
// which a writer without a fabric binding (a line endpoint's, no FABRIC_2D define) also has.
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

// The host binds one of the two: the direction's fabric mux, or a connection straight to its fabric router. The writer
// of a direction with no neighbor binds neither.
constexpr auto* mux_token = fabric_mux::v2::get_token_if_present<"mux">();
constexpr auto* router_token = fabric::get_token_if_present<"router">();
constexpr uint8_t mux_num_buffers_per_client = [] {  // 0: no mux
    if (const auto* mux = fabric_mux::v2::get_token_if_present<"mux">()) {
        return mux->num_buffers_per_client();
    }
    return uint8_t{0};
}();

// The writer's fabric connection: straight to its direction's fabric router, or (mux_num_buffers > 0) one channel of
// the direction's fabric mux.
template <uint8_t mux_num_buffers>
class FabricConnection {
    static constexpr bool use_mux = mux_num_buffers > 0;
    using MuxSender = tt::tt_fabric::FabricMuxV2Sender<false, use_mux ? mux_num_buffers : 1>;
    using Connection = std::conditional_t<use_mux, MuxSender, tt::tt_fabric::RoutingPlaneConnectionManager>;

public:
    // Builds and opens the connection from its binding.
    FabricConnection() : connection_(open()) {}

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
    static FORCE_INLINE Connection open() {
        if constexpr (use_mux) {
            MuxSender mux = MuxSender::build_from_binding(*mux_token);
            mux.open();
            return mux;
        } else {
            tt::tt_fabric::RoutingPlaneConnectionManager router;
            tt::tt_fabric::common::experimental::open_connections(router, *router_token);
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
    constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");

    constexpr ag::SlotLayout slot_layout =
        ag::checked_slot_layout<packets_per_slot, unit_bytes, packet_header_size, packet_cap, slot_bytes>();
    static_assert(
        sizeof(PACKET_HEADER_TYPE) <= slot_layout.header_stride, "the slot has no room for the fabric packet headers");

    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////
    const uint32_t num_iters = get_arg(args::num_iters);
    const uint32_t slice_count = get_arg(args::slice_count);
    const uint32_t final_count = get_arg(args::final_count);
    const uint32_t barrier_sem_noc0_x = get_arg(args::barrier_sem_noc0_x);  // neighbor opposite-direction core
    const uint32_t barrier_sem_noc0_y = get_arg(args::barrier_sem_noc0_y);
    const uint32_t data_valid_sem_noc0_x = get_arg(args::data_valid_sem_noc0_x);  // mirror core (data_valid_sem target)
    const uint32_t data_valid_sem_noc0_y = get_arg(args::data_valid_sem_noc0_y);
    const uint32_t slots_per_sync = get_arg(args::slots_per_sync);  // signal data_valid every this many slots
    const uint16_t neighbor_chip_id = get_arg(args::neighbor_chip_id);
    const uint16_t neighbor_mesh_id = get_arg(args::neighbor_mesh_id);

    // A direction with no neighbor (a line endpoint) relays nothing; its writer binds no fabric connection. Every other
    // writer runs to close, even with nothing to send: a mux hangs if a declared channel is never closed.
    if (num_iters == 0) {
        return;
    }

    ///////////////////////////////////////////////////
    // FABRIC INIT
    ///////////////////////////////////////////////////

    Noc noc;
    DataflowBuffer in0(dfb::in0);
    GlobalSemaphore barrier_sem(global_sem::barrier);
    GlobalSemaphore data_valid_sem(global_sem::data_valid);
    FabricConnection<mux_num_buffers_per_client> connection;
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
            ag::noc0_addr(barrier_sem_noc0_x, barrier_sem_noc0_y, barrier_sem.address()), 1});
    noc.async_writes_flushed();

    // The headers of every slot are ours for the whole op (the reader never writes them), so each gets its command
    // type and route once: a unicast-write and a scatter-write header per packet. The CB starts at its base, and its
    // pages follow one another.
    for (uint32_t s = 0, slot = in0.get_read_ptr(); s < ag::kNumSlots; ++s, slot += slot_bytes) {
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
    barrier_sem.down();
    const uint64_t data_valid_addr =
        ag::noc0_addr(data_valid_sem_noc0_x, data_valid_sem_noc0_y, data_valid_sem.address());

    ///////////////////////////////////////////////////
    // MAIN
    ///////////////////////////////////////////////////

    SyncCounter sync(slots_per_sync);
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const uint32_t count = (iter + 1 == num_iters) ? final_count : slice_count;
        // An empty pass (empty slice, or an even-ring half of nothing) pushes no slot.
        for (bool iter_end = count == 0; !iter_end;) {
            in0.wait_front(1);
            const uint32_t slot = in0.get_read_ptr();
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
            in0.pop_front(1);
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
