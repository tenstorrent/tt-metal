// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Codegen-emitted handles for a Metal 2.0 kernel's fabric mux bindings (KernelAdvancedOptions::FabricMuxBinding).
// The user never constructs these types. The generated token is in fabric_mux::v1 or fabric_mux::v2, after the version
// of the bound FabricMuxSpec, and takes the place of the mux client's runtime args:
//   constexpr auto token = fabric_mux::v1::to_receiver;
//   auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<token.num_buffers_per_client()>(token);
//   tt::tt_fabric::fabric_client_connect(mux);
//   ...
//   tt::tt_fabric::fabric_client_disconnect(mux);
//   tt::tt_fabric::fabric_endpoint_terminate(token);
//
//   constexpr auto token = fabric_mux::v2::to_receiver;
//   auto mux = tt::tt_fabric::FabricMuxV2Sender<false, token.num_buffers_per_client()>::build_from_binding(token);
//   mux.open();
//   ...
//   mux.close();
// A kernel source that is used with and without the binding gets a pointer to the token, or nullptr:
//   if (const auto* token = fabric_mux::v1::get_token_if_present<"to_receiver">()) { ... }
//
// When a kernel instance returns, the runtime ends each of its mux clients that it did not end.

// How far a kernel instance has taken the mux client of one of its bindings.
// Invariant: it only moves forward, from NOT_STARTED to STAGING (V2 only) to STARTED to ENDED.
enum class FabricMuxClientState : uint8_t {
    NOT_STARTED = 0,  // the kernel has not connected the client (V2 only: not opened)
    STAGING = 1,      // V2 with EAGER_STAGING only: the kernel opened the client and it is not connected yet
    STARTED = 2,      // the kernel has connected the client and has not ended it
    ENDED = 3,        // the client has ended its lifetime
};

// The state of the mux client of a binding to a V1 mux, in one kernel instance.
struct FabricMuxV1ClientState {
    FabricMuxClientState state = FabricMuxClientState::NOT_STARTED;  // V1: NOT_STARTED or ENDED
    // Whether the kernel has connected the client and has not disconnected it.
    bool connected = false;
};

// The state of the mux client of a binding to a V2 mux, in one kernel instance.
struct FabricMuxV2ClientState {
    FabricMuxClientState state = FabricMuxClientState::NOT_STARTED;
    // In STAGING: the number of packets in the mux's buffers that the client has not told the mux about.
    uint8_t num_staged_packets = 0;
};

class FabricMuxV1BindingToken;

namespace tt::tt_fabric {
template <bool EAGER_STAGING, uint8_t NUM_BUFFERS>
class FabricMuxV2Sender;
namespace runtime_interface::fabric_mux_v1_binding {
enum Word : uint32_t;
uint32_t arg(FabricMuxV1BindingToken token, Word word);
FabricMuxV1ClientState& client_state(FabricMuxV1BindingToken token);
}  // namespace runtime_interface::fabric_mux_v1_binding
}  // namespace tt::tt_fabric

// The binding of a kernel to a V1 fabric mux.
class FabricMuxV1BindingToken {
public:
    explicit constexpr FabricMuxV1BindingToken(
        uint32_t rta_word, uint8_t num_buffers_per_client, FabricMuxV1ClientState* client_state) noexcept :
        rta_word_(rta_word), num_buffers_per_client_(num_buffers_per_client), client_state_(client_state) {}

    // The FabricMuxSpec's num_buffers_per_client.
    constexpr uint8_t num_buffers_per_client() const noexcept { return num_buffers_per_client_; }

private:
    // The index of the binding's first word in the kernel's runtime args.
    constexpr uint32_t rta_word() const noexcept { return rta_word_; }

    // The state of the binding's mux client in this kernel instance.
    constexpr FabricMuxV1ClientState* client_state() const noexcept { return client_state_; }

    friend uint32_t tt::tt_fabric::runtime_interface::fabric_mux_v1_binding::arg(
        FabricMuxV1BindingToken token, tt::tt_fabric::runtime_interface::fabric_mux_v1_binding::Word word);
    friend FabricMuxV1ClientState& tt::tt_fabric::runtime_interface::fabric_mux_v1_binding::client_state(
        FabricMuxV1BindingToken token);

    uint32_t rta_word_;
    uint8_t num_buffers_per_client_;
    FabricMuxV1ClientState* client_state_;
};

// The binding of a kernel to a V2 fabric mux.
class FabricMuxV2BindingToken {
public:
    explicit constexpr FabricMuxV2BindingToken(
        uint32_t rta_word, uint8_t num_buffers_per_client, FabricMuxV2ClientState* client_state) noexcept :
        rta_word_(rta_word), num_buffers_per_client_(num_buffers_per_client), client_state_(client_state) {}

    // The FabricMuxSpec's num_buffers_per_client.
    constexpr uint8_t num_buffers_per_client() const noexcept { return num_buffers_per_client_; }

private:
    // The index of the binding's first word in the kernel's runtime args.
    constexpr uint32_t rta_word() const noexcept { return rta_word_; }

    // The state of the binding's mux client in this kernel instance.
    constexpr FabricMuxV2ClientState* client_state() const noexcept { return client_state_; }

    template <bool EAGER_STAGING, uint8_t NUM_BUFFERS>
    friend class tt::tt_fabric::FabricMuxV2Sender;

    uint32_t rta_word_;
    uint8_t num_buffers_per_client_;
    FabricMuxV2ClientState* client_state_;
};
