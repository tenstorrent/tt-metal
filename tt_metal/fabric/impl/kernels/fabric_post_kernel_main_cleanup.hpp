// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/debug/assert.h"
#include "api/dataflow/fabric_mux_binding_token.h"
#include "tt_metal/fabric/impl/kernels/fabric_mux_binding_support.hpp"

// Runtime interface of the fabric library: the check that the data-movement firmware runs with the watcher after
// kernel_main() returns, for a Metal 2.0 kernel with fabric mux bindings. Only the runtime uses this header, through
// FabricCleanup() (internal/fabric_cleanup.hpp).
// The kernel's binding tokens must be declared before this header: ::fabric_mux_internal::v1_bindings and
// ::fabric_mux_internal::v2_bindings, which the runtime generates for the kernel.
namespace tt::tt_fabric::runtime_interface {

// Asserts that the kernel ended each of its fabric mux clients: a V1 client is disconnected and ended, and a V2 client
// is closed.
// precondition: the kernel has returned from kernel_main().
inline void post_kernel_main_check() {
    for (const FabricMuxV1BindingToken token : ::fabric_mux_internal::v1_bindings) {
        const FabricMuxV1ClientState& client = fabric_mux_v1_binding::client_state(token);
        ASSERT(!client.connected);
        ASSERT(client.ended);
    }
    for (const FabricMuxV2BindingToken token : ::fabric_mux_internal::v2_bindings) {
        ASSERT(fabric_mux_v2_binding::client_state(token).ended);
    }
}

}  // namespace tt::tt_fabric::runtime_interface
