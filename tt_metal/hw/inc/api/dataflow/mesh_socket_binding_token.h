// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

struct SocketSenderInterface;
struct SocketReceiverInterface;

class MeshSocketBindingToken;

SocketSenderInterface create_sender_socket_interface(const MeshSocketBindingToken& token);
SocketReceiverInterface create_receiver_socket_interface(const MeshSocketBindingToken& token);

// A codegen-emitted handle for a Metal 2.0 kernel's MeshSocket binding
// (KernelAdvancedOptions::MeshSocketBinding).
// The user never constructs this type; they build the socket interface of the bound endpoint from the generated
// token, with the function that matches the endpoint:
//   SocketSenderInterface sender = create_sender_socket_interface(mesh_socket::out);
//   SocketReceiverInterface receiver = create_receiver_socket_interface(mesh_socket::in);
class MeshSocketBindingToken {
public:
    explicit constexpr MeshSocketBindingToken(uint32_t crta_word) noexcept : crta_word_(crta_word) {}

private:
    friend SocketSenderInterface create_sender_socket_interface(const MeshSocketBindingToken& token);
    friend SocketReceiverInterface create_receiver_socket_interface(const MeshSocketBindingToken& token);

    uint32_t crta_word_;  // Index of the common runtime arg that holds the socket's config address.
};
