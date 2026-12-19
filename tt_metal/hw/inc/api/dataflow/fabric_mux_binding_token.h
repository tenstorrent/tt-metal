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

class FabricMuxV1BindingToken;
class FabricMuxV2BindingToken;

namespace binding_details {
namespace fabric_mux_v1 {
struct ClientArgs;
ClientArgs get_args(FabricMuxV1BindingToken token);
}  // namespace fabric_mux_v1
namespace fabric_mux_v2 {
struct ClientArgs;
ClientArgs get_args(FabricMuxV2BindingToken token);
}  // namespace fabric_mux_v2
}  // namespace binding_details

// The binding of a kernel to a V1 fabric mux.
//
// Terminate its mux client with fabric_endpoint_terminate(token), after fabric_client_disconnect() if the client is
// connected. Failure to terminate the mux clients before kernel exit will put the runtime in an undefined state.
class FabricMuxV1BindingToken {
public:
    explicit constexpr FabricMuxV1BindingToken(uint32_t rta_word, uint8_t num_buffers_per_client) noexcept :
        rta_word_(rta_word), num_buffers_per_client_(num_buffers_per_client) {}

    // The FabricMuxSpec's num_buffers_per_client.
    constexpr uint8_t num_buffers_per_client() const noexcept { return num_buffers_per_client_; }

private:
    // The index of the binding's first word in the kernel's runtime args.
    constexpr uint32_t rta_word() const noexcept { return rta_word_; }

    friend binding_details::fabric_mux_v1::ClientArgs binding_details::fabric_mux_v1::get_args(
        FabricMuxV1BindingToken token);

    uint32_t rta_word_;
    uint8_t num_buffers_per_client_;
};

// The binding of a kernel to a V2 fabric mux.
//
// Terminate its mux client with open() and then close() on its sender. Failure to terminate the mux clients before
// kernel exit will put the runtime in an undefined state.
class FabricMuxV2BindingToken {
public:
    explicit constexpr FabricMuxV2BindingToken(uint32_t rta_word, uint8_t num_buffers_per_client) noexcept :
        rta_word_(rta_word), num_buffers_per_client_(num_buffers_per_client) {}

    // The FabricMuxSpec's num_buffers_per_client.
    constexpr uint8_t num_buffers_per_client() const noexcept { return num_buffers_per_client_; }

private:
    // The index of the binding's first word in the kernel's runtime args.
    constexpr uint32_t rta_word() const noexcept { return rta_word_; }

    friend binding_details::fabric_mux_v2::ClientArgs binding_details::fabric_mux_v2::get_args(
        FabricMuxV2BindingToken token);

    uint32_t rta_word_;
    uint8_t num_buffers_per_client_;
};
