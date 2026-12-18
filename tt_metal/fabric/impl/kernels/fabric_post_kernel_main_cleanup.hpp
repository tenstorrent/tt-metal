// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <initializer_list>

#include "api/dataflow/fabric_mux_binding_token.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/impl/kernels/fabric_mux_binding_support.hpp"

// Runtime interface of the fabric library: the cleanup that the data-movement firmware runs after kernel_main()
// returns, for a Metal 2.0 kernel with fabric mux bindings. Only the runtime uses this header, through FabricCleanup()
// (internal/fabric_cleanup.hpp).
// The kernel's binding tokens must be declared before this header: ::fabric_mux_internal::v1_bindings and
// ::fabric_mux_internal::v2_bindings, which the runtime generates for the kernel.
namespace tt::tt_fabric::runtime_interface {

// Ends the client of a binding to a V1 mux if the kernel did not end it, and only if the client is the termination
// master exactly when `termination_master` is true. Disconnects the client first if the kernel left it connected.
// precondition: the kernel has returned from kernel_main().
// postcondition: when termination_master is false, the call does not wait for other clients.
inline void cleanup_binding(FabricMuxV1BindingToken token, bool termination_master) {
    using namespace fabric_mux_v1_binding;
    if (client_state(token).state == FabricMuxClientState::ENDED) {
        return;
    }
    if ((arg(token, IS_TERMINATION_MASTER) != 0) != termination_master) {
        return;
    }
    if (client_state(token).connected) {
        // The disconnect waits until the writes of the client to the mux (packets and credits) arrive, so they arrive
        // before the mux ends. The rebuilt sender does not have the kernel's write cursor, so the disconnect stores a
        // wrong cursor for the next connection on the channel: there is none, because the mux ends next.
        auto sender = build_connection_to_program_local_fabric_mux(token);
        sender.close();
    }
    end_client(token);
}

// Ends the client of a binding to a V2 mux if the kernel did not end it: opens the client if the kernel did not open
// it, connects it and sends its staged packets if the kernel left it staging, then closes it.
// precondition: the kernel has returned from kernel_main().
inline void cleanup_binding(FabricMuxV2BindingToken token) {
    FabricMuxV2Sender<> sender = FabricMuxV2Sender<>::build_from_binding(token);
    switch (sender.binding_client_state->state) {
        case FabricMuxClientState::ENDED: return;
        case FabricMuxClientState::NOT_STARTED: sender.open_blocking(); break;
        case FabricMuxClientState::STAGING:
            // A status read of the kernel can still write the scratch (the teardown semaphore).
            noc_async_read_barrier(noc_index);
            sender.resolve_l1_base();
            sender.deferred_count = sender.binding_client_state->num_staged_packets;
            sender.wait_until_ready_blocking();
            sender.open_finish();
            break;
        case FabricMuxClientState::STARTED:
            // The address poll uses the teardown semaphore as scratch, and close() waits for the mux to count it up
            // from 0.
            sender.resolve_l1_base();
            *sender.teardown_ptr = 0;
            break;
    }
    sender.close();
}

// Ends each fabric mux client of this kernel instance that the kernel did not end.
// The termination masters of V1 muxes go last: a kernel ends all its other clients first, and only a termination
// master waits for other clients, so no kernel waits for a client that another kernel ends after its own wait.
// precondition: the kernel has returned from kernel_main().
inline void post_kernel_main_cleanup() {
    for (const FabricMuxV2BindingToken token : ::fabric_mux_internal::v2_bindings) {
        cleanup_binding(token);
    }
    for (const bool termination_master : {false, true}) {
        for (const FabricMuxV1BindingToken token : ::fabric_mux_internal::v1_bindings) {
            cleanup_binding(token, termination_master);
        }
    }
}

}  // namespace tt::tt_fabric::runtime_interface
