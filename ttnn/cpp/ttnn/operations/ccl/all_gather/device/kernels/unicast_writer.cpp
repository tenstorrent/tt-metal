// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"

#include <cstdint>
#include <utility>

#include "unicast_common.hpp"

using address_t = uint32_t;

// The number of packet slots of the fabric mux channel that `token` points to, or 1 when the kernel binds no mux.
template <typename Token>
constexpr uint8_t fabric_mux_num_buffers_per_channel_or_one(const Token* token) {
    return token != nullptr ? token->num_buffers_per_channel() : 1;
}

// Store-and-forward writer: DFB consumer, owns all fabric. It only ever sends (never waits on a semaphore --
// its sole backpressure is wait_front). Each iteration drains the DFB and unicasts the stripe one hop to the
// neighbor's output (same address); iteration 0 also writes this device's local data into local output.
// Maintains the downstream reader's data_valid (= chunks delivered; see the note in unicast_common.hpp), and
// sends its one-shot "alive" barrier inc up front.
void kernel_main() {
    ///////////////////////////////////////////////////
    // COMPILE TIME ARGS
    ///////////////////////////////////////////////////
    constexpr uint32_t output_chunk_size = get_arg(args::output_chunk_size);
    constexpr uint32_t output_chunks_per_page = get_arg(args::output_chunks_per_page);
    constexpr uint32_t output_chunks_per_stripe = get_arg(args::output_chunks_per_stripe);
    constexpr uint32_t num_devices = get_arg(args::num_devices);
    constexpr uint32_t cb_page_size = get_arg(args::cb_page_size);
    constexpr uint32_t packet_size = get_arg(args::packet_size);
    constexpr bool do_init_barrier = get_arg(args::do_init_barrier) != 0;
    constexpr uint32_t data_valid_granularity = get_arg(args::data_valid_granularity);

#ifdef USE_WORKER_MUX
    // The workers of a direction with no neighbor bind no fabric mux.
    constexpr uint8_t fabric_mux_num_buffers_per_channel =
        fabric_mux_num_buffers_per_channel_or_one(fabric_mux::v1::get_token_if_present<"fabric_mux">());
#endif

    constexpr uint32_t outputs_per_cb_page = cb_page_size / output_chunk_size;

    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////
    const uint32_t initial_stripe = get_arg(args::initial_stripe);
    const uint32_t stripe_step = get_arg(args::stripe_step);
    const uint32_t num_iters = get_arg(args::num_iters);
    const uint32_t slice_start = get_arg(args::slice_start);
    const uint32_t slice_count = get_arg(args::slice_count);
    const uint32_t final_start = get_arg(args::final_start);
    const uint32_t final_count = get_arg(args::final_count);
    const uint32_t do_local_write = get_arg(args::do_local_write);
    [[maybe_unused]] const address_t barrier_sem =
        GlobalSemaphore(global_sem::barrier_sem).address();  // used only if do_init_barrier
    const address_t data_valid_sem = GlobalSemaphore(global_sem::data_valid_sem).address();
    [[maybe_unused]] const uint8_t barrier_sem_noc_x = get_arg(args::barrier_sem_noc_x);  // neighbor opposite-dir core
    [[maybe_unused]] const uint8_t barrier_sem_noc_y = get_arg(args::barrier_sem_noc_y);
    const uint8_t data_valid_sem_noc_x = get_arg(args::data_valid_sem_noc_x);  // mirror core (data_valid_sem target)
    const uint8_t data_valid_sem_noc_y = get_arg(args::data_valid_sem_noc_y);
    const uint32_t num_granular_sends = get_arg(args::num_granular_sends);  // leading sends the downstream relays
    const uint16_t neighbor_chip_id = get_arg(args::neighbor_chip_id);
    const uint16_t neighbor_mesh_id = get_arg(args::neighbor_mesh_id);

    // A direction with no neighbor (a line endpoint) relays nothing; its workers bind no fabric mux or connection.
    if (num_iters == 0) {
        return;
    }

    auto output_tensor_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer dfb(dfb::relay);

    ///////////////////////////////////////////////////
    // FABRIC INIT
    ///////////////////////////////////////////////////

#ifdef USE_WORKER_MUX
    // Multiple workers per direction share one fabric link through a fabric mux. Connect to our channel on the
    // mux instead of opening a direct connection to the neighbor's ERISC.
    using SenderT = tt::tt_fabric::WorkerToFabricMuxSender<fabric_mux_num_buffers_per_channel>;
    const auto* fabric_mux_token = fabric_mux::v1::get_token_if_present<"fabric_mux">();
    // Waits for the mux to be ready to accept connections.
    SenderT mux_connection =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux_num_buffers_per_channel>(
            *fabric_mux_token);
    tt::tt_fabric::fabric_client_connect(mux_connection);
    SenderT* sender = &mux_connection;
#else
    // Single worker per direction: connect directly to the neighbor's ERISC.
    tt::tt_fabric::RoutingPlaneConnectionManager fabric_connection;
    open_connections(fabric_connection, *fabric::get_token_if_present<"fabric">());
    using SenderT = tt::tt_fabric::WorkerToFabricEdmSender;
    SenderT* sender = &fabric_connection.get(0).sender;
#endif

    FabricWriter<output_chunk_size, packet_size, SenderT> fabric(noc, sender, neighbor_chip_id, neighbor_mesh_id);

    // Init handshake (send only): tell the neighbor's opposite-direction reader we're alive, so it lets its
    // paired writer start writing into our output. Our own reader does the matching wait.
    if constexpr (do_init_barrier) {
        fabric.atomic_inc(safe_get_noc_addr(barrier_sem_noc_x, barrier_sem_noc_y, barrier_sem, 0), 1);
    }

    const uint64_t downstream_data_valid_addr =
        safe_get_noc_addr(data_valid_sem_noc_x, data_valid_sem_noc_y, data_valid_sem, 0);
    auto signal = [&](uint32_t chunks) { fabric.atomic_inc(downstream_data_valid_addr, chunks); };

    ///////////////////////////////////////////////////
    // MAIN
    ///////////////////////////////////////////////////

    OutputStripeIterator<output_chunks_per_stripe, output_chunks_per_page, output_chunk_size, num_devices> it;

    uint32_t stripe = initial_stripe;
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
        const bool last = (iter == num_iters - 1);
        const uint32_t start = last ? final_start : slice_start;
        const uint32_t count = last ? final_count : slice_count;
        const bool granular = (iter < num_granular_sends);  // downstream relays this stripe -> signal fine-grained
        const bool local_copy = (iter == 0) && (do_local_write != 0);
        it.init(stripe, start, count);

        uint32_t pending_chunks = 0, pending_pages = 0;
        for (uint32_t chunks_sent = 0; chunks_sent < count;) {
            const uint32_t batch = std::min(outputs_per_cb_page, count - chunks_sent);
            dfb.wait_front(1);
            uint32_t l1_read_addr = dfb.get_read_ptr();
            for (uint32_t i = 0; i < batch; ++i) {
                auto [page_id, byte_off] = it.next();
                uint64_t neighbor_addr =
                    tt::tt_fabric::addrgen_detail::get_noc_address(output_tensor_accessor, page_id, byte_off);
                fabric.async_write(l1_read_addr, neighbor_addr);

                if (local_copy) {
                    // Local data -> our output stripe (same address). Posted write on a separate VC so it
                    // doesn't contend with the fabric writes on the same NOC.
                    noc.async_write<NocOptions::POSTED | NocOptions::CUSTOM_VC>(
                        CoreLocalMem<uint32_t>(l1_read_addr),
                        output_tensor_accessor,
                        output_chunk_size,
                        {},
                        {.page_id = page_id, .offset_bytes = byte_off},
                        {.vc = NOC_UNICAST_WRITE_VC + 1});
                }
                l1_read_addr += output_chunk_size;
            }
            if (local_copy) {
                noc.async_writes_flushed<NocOptions::POSTED>();
            }
            fabric.async_writes_flushed();
            dfb.pop_front(1);

            pending_chunks += batch;
            if (granular && ++pending_pages == data_valid_granularity) {
                signal(pending_chunks);
                pending_chunks = 0;
                pending_pages = 0;
            }
            chunks_sent += batch;
        }
        // Trailing chunks of a relayed stripe, or the whole of a sink stripe (granular == false).
        if (pending_chunks > 0) {
            signal(pending_chunks);
        }
        stripe = (stripe + stripe_step) % num_devices;
    }

    ///////////////////////////////////////////////////
    // CLEANUP
    ///////////////////////////////////////////////////

    // Commit our own NOC writes (the iter-0 local copy, plus the packet writes into the mux buffer) before
    // teardown.
    noc.async_write_barrier();
    noc.async_atomic_barrier();

#ifdef USE_WORKER_MUX
    // The mux forwards our buffered packets asynchronously, and close()/graceful-termination do NOT wait for
    // in-flight packets to drain. Spin until the mux has forwarded everything (all channel slots freed).
    // get_num_free_write_slots() invalidates the L1 cache internally.
    while (mux_connection.get_num_free_write_slots() != fabric_mux_num_buffers_per_channel) {
    }

    // Disconnect from the mux. The termination master waits for every peer to disconnect, then tells the mux to
    // gracefully terminate (drain, then exit); the rest just signal the master.
    tt::tt_fabric::fabric_client_disconnect(mux_connection);
    tt::tt_fabric::fabric_endpoint_terminate(*fabric_mux_token);
#else
    close_connections(fabric_connection);
#endif
    noc.async_write_barrier();
}
