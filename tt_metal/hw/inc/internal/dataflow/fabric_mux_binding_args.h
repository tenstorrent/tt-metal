// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_mux_binding_token.h"

// How the fabric library reads the args of a Metal 2.0 fabric mux binding token that the runtime generates. Only the
// fabric library uses this header. Kernels use the binding tokens through tt_fabric_mux_interface.hpp and
// tt_fabric_mux_v2_sender.hpp.
//
// Constructs within this namespace are reserved for metal 2.0 binding infrastructure and is subject to change without
// notice.
namespace binding_details {

namespace fabric_mux_v1 {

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

// Everything the fabric library needs to build and terminate the mux client of a binding to a V1 mux.
// The offsets are from the L1 address that the mux publishes in semaphore l1_base_semaphore_id.
struct ClientArgs {
    uint8_t mux_noc_x;
    uint8_t mux_noc_y;
    uint8_t channel_id;
    uint8_t num_buffers_per_client;
    uint32_t channel_buffer_size_bytes;
    // A semaphore id of the program; it has the same address on every core of the program.
    uint32_t l1_base_semaphore_id;
    uint32_t channel_base_offset;
    uint32_t connection_info_offset;
    uint32_t connection_handshake_offset;
    uint32_t flow_control_offset;
    uint32_t buffer_index_offset;
    uint32_t local_flow_control_address;
    uint32_t local_teardown_address;
    uint32_t local_buffer_index_address;
    // A word of this core's L1 to read into.
    uint32_t local_scratch_address;
    uint32_t termination_signal_offset;
    uint32_t termination_master_noc_x;
    uint32_t termination_master_noc_y;
    // The L1 address, on every core of the program, of the count of the clients that have ended.
    uint32_t termination_count_address;
    uint32_t num_clients;
    bool is_termination_master;
};

// The value of `word` of the binding whose first runtime arg is `first_rta_word`.
FORCE_INLINE uint32_t arg(uint32_t first_rta_word, Word word) { return get_arg_val<uint32_t>(first_rta_word + word); }

// The client args of the binding of `token`, read from the kernel's runtime args.
FORCE_INLINE ClientArgs get_args(FabricMuxV1BindingToken token) {
    const uint32_t first_rta_word = token.rta_word();
    ClientArgs args;
    args.mux_noc_x = static_cast<uint8_t>(arg(first_rta_word, MUX_NOC_X));
    args.mux_noc_y = static_cast<uint8_t>(arg(first_rta_word, MUX_NOC_Y));
    args.channel_id = static_cast<uint8_t>(arg(first_rta_word, CHANNEL_ID));
    args.num_buffers_per_client = static_cast<uint8_t>(arg(first_rta_word, NUM_BUFFERS_PER_CLIENT));
    args.channel_buffer_size_bytes = arg(first_rta_word, CHANNEL_BUFFER_SIZE_BYTES);
    args.l1_base_semaphore_id = arg(first_rta_word, L1_BASE_SEMAPHORE_ID);
    args.channel_base_offset = arg(first_rta_word, CHANNEL_BASE_OFFSET);
    args.connection_info_offset = arg(first_rta_word, CONNECTION_INFO_OFFSET);
    args.connection_handshake_offset = arg(first_rta_word, CONNECTION_HANDSHAKE_OFFSET);
    args.flow_control_offset = arg(first_rta_word, FLOW_CONTROL_OFFSET);
    args.buffer_index_offset = arg(first_rta_word, BUFFER_INDEX_OFFSET);
    args.local_flow_control_address = get_semaphore(arg(first_rta_word, LOCAL_FLOW_CONTROL_SEMAPHORE_ID));
    args.local_teardown_address = get_semaphore(arg(first_rta_word, LOCAL_TEARDOWN_SEMAPHORE_ID));
    args.local_buffer_index_address = get_semaphore(arg(first_rta_word, LOCAL_BUFFER_INDEX_SEMAPHORE_ID));
    args.local_scratch_address = get_semaphore(arg(first_rta_word, LOCAL_SCRATCH_SEMAPHORE_ID));
    args.termination_signal_offset = arg(first_rta_word, TERMINATION_SIGNAL_OFFSET);
    args.termination_master_noc_x = arg(first_rta_word, TERMINATION_MASTER_NOC_X);
    args.termination_master_noc_y = arg(first_rta_word, TERMINATION_MASTER_NOC_Y);
    args.termination_count_address = get_semaphore(arg(first_rta_word, TERMINATION_COUNT_SEMAPHORE_ID));
    args.num_clients = arg(first_rta_word, NUM_CLIENTS);
    args.is_termination_master = arg(first_rta_word, IS_TERMINATION_MASTER) != 0;
    return args;
}

}  // namespace fabric_mux_v1

namespace fabric_mux_v2 {

// Where the fabric library finds the mux client of a binding to a V2 mux in the kernel's runtime args.
// The fabric library owns the layout of the runtime args from first_rta_word on
// (FabricMuxV2Config::append_client_connection_rt_args).
struct ClientArgs {
    // The index of the binding's first word in the kernel's runtime args.
    uint32_t first_rta_word;
};

// The client args of the binding of `token`.
FORCE_INLINE ClientArgs get_args(FabricMuxV2BindingToken token) {
    ClientArgs args;
    args.first_rta_word = token.rta_word();
    return args;
}

}  // namespace fabric_mux_v2

}  // namespace binding_details
