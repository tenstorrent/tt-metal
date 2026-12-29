// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Codegen-emitted handles for a Metal 2.0 kernel's host-device socket bindings
// (KernelAdvancedOptions::HostDeviceSocketBinding).
// The user never constructs these types; they build the socket interface from the generated token. The type of the
// token is the direction that the HostDeviceSocketParameter declares, so only the function for that direction compiles:
//   For an H2DSocket:
//     SocketReceiverInterface receiver = create_receiver_socket_interface(host_device_socket::in);
//   For a D2HSocket:
//     SocketSenderInterface sender = create_sender_socket_interface(host_device_socket::out);

struct SocketSenderInterface;
struct SocketReceiverInterface;

class H2DSocketBindingToken;
class D2HSocketBindingToken;

SocketReceiverInterface create_receiver_socket_interface(const H2DSocketBindingToken& token);
SocketSenderInterface create_sender_socket_interface(const D2HSocketBindingToken& token);

// The binding of a kernel to an H2DSocket.
class H2DSocketBindingToken {
public:
    explicit constexpr H2DSocketBindingToken(uint32_t crta_word) noexcept : crta_word_(crta_word) {}

private:
    friend SocketReceiverInterface create_receiver_socket_interface(const H2DSocketBindingToken& token);

    uint32_t crta_word_;  // Index of the common runtime arg that holds the socket's config address.
};

// The binding of a kernel to a D2HSocket.
class D2HSocketBindingToken {
public:
    explicit constexpr D2HSocketBindingToken(uint32_t crta_word) noexcept : crta_word_(crta_word) {}

private:
    friend SocketSenderInterface create_sender_socket_interface(const D2HSocketBindingToken& token);

    uint32_t crta_word_;  // Index of the common runtime arg that holds the socket's config address.
};
