// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_mux_binding_token.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux.hpp"

// Runtime interface of the fabric library: how the fabric library reads a Metal 2.0 fabric mux binding token that the
// runtime generates. Only the fabric library and the runtime use this header. Kernels use the binding tokens through
// tt_fabric_mux_interface.hpp and tt_fabric_mux_v2_sender.hpp.
namespace tt::tt_fabric::runtime_interface::fabric_mux_v1_binding {

// The runtime args of the mux client of a binding to a V1 mux, from the first runtime arg of the binding.
enum Word : uint32_t {
    MUX_NOC_X,
    MUX_NOC_Y,
    CHANNEL_ID,
    NUM_BUFFERS_PER_CLIENT,
    CHANNEL_BUFFER_SIZE_BYTES,
    L1_BASE_SEMAPHORE_ID,
    CHANNEL_BASE_OFFSET,
    CONNECTION_INFO_OFFSET,
    CONNECTION_HANDSHAKE_OFFSET,
    FLOW_CONTROL_OFFSET,
    BUFFER_INDEX_OFFSET,
    LOCAL_FLOW_CONTROL_SEMAPHORE_ID,
    LOCAL_TEARDOWN_SEMAPHORE_ID,
    LOCAL_BUFFER_INDEX_SEMAPHORE_ID,
    LOCAL_SCRATCH_SEMAPHORE_ID,
    TERMINATION_SIGNAL_OFFSET,
    TERMINATION_MASTER_NOC_X,
    TERMINATION_MASTER_NOC_Y,
    TERMINATION_COUNT_SEMAPHORE_ID,
    NUM_CLIENTS,
    IS_TERMINATION_MASTER,
};

// The value of `word` of the binding of `token`.
FORCE_INLINE uint32_t arg(FabricMuxV1BindingToken token, Word word) {
    return get_arg_val<uint32_t>(token.rta_word() + word);
}

// The state of the mux client of the binding of `token` in this kernel instance.
FORCE_INLINE FabricMuxV1ClientState& client_state(FabricMuxV1BindingToken token) { return *token.client_state(); }

// Ends the mux client of the binding of `token`.
FORCE_INLINE void end_client(FabricMuxV1BindingToken token) {
#if defined(WATCHER_ENABLED)
    client_state(token).ended = true;
#endif
    const uint32_t termination_count_address = get_semaphore(arg(token, TERMINATION_COUNT_SEMAPHORE_ID));
    if (arg(token, IS_TERMINATION_MASTER) == 0) {
        noc_semaphore_inc(
            get_noc_addr(
                arg(token, TERMINATION_MASTER_NOC_X), arg(token, TERMINATION_MASTER_NOC_Y), termination_count_address),
            1);
        noc_async_atomic_barrier();
        return;
    }
    noc_semaphore_wait(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(termination_count_address), arg(token, NUM_CLIENTS) - 1);
    const auto mux_x = static_cast<uint8_t>(arg(token, MUX_NOC_X));
    const auto mux_y = static_cast<uint8_t>(arg(token, MUX_NOC_Y));
    const uint32_t fabric_mux_l1_base = poll_fabric_mux_l1_base(
        mux_x,
        mux_y,
        arg(token, L1_BASE_SEMAPHORE_ID),
        get_semaphore(arg(token, LOCAL_SCRATCH_SEMAPHORE_ID)),
        noc_index);
    noc_inline_dw_write(
        get_noc_addr(mux_x, mux_y, fabric_mux_l1_base + arg(token, TERMINATION_SIGNAL_OFFSET)),
        tt::tt_fabric::TerminationSignal::GRACEFULLY_TERMINATE);
    noc_async_write_barrier();
}

}  // namespace tt::tt_fabric::runtime_interface::fabric_mux_v1_binding

namespace tt::tt_fabric::runtime_interface::fabric_mux_v2_binding {

// The state of the mux client of the binding of `token` in this kernel instance.
FORCE_INLINE FabricMuxV2ClientState& client_state(FabricMuxV2BindingToken token) { return *token.client_state(); }

}  // namespace tt::tt_fabric::runtime_interface::fabric_mux_v2_binding
