// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

struct SocketSenderInterface;
struct SocketReceiverInterface;

class HostDeviceSocketBindingToken;

SocketSenderInterface create_sender_socket_interface(const HostDeviceSocketBindingToken& token);
SocketReceiverInterface create_receiver_socket_interface(const HostDeviceSocketBindingToken& token);

// A codegen-emitted handle for a Metal 2.0 kernel's host-device socket binding
// (KernelAdvancedOptions::HostDeviceSocketBinding).
// The user never constructs this type; they build the socket interface from the generated token, with the function
// that matches the bound socket:
//   For an H2DSocket:
//     SocketReceiverInterface receiver = create_receiver_socket_interface(host_device_socket::in);
//   For a D2HSocket:
//     SocketSenderInterface sender = create_sender_socket_interface(host_device_socket::out);
class HostDeviceSocketBindingToken {
public:
    explicit constexpr HostDeviceSocketBindingToken(uint32_t crta_word) noexcept : crta_word_(crta_word) {}

private:
    friend SocketSenderInterface create_sender_socket_interface(const HostDeviceSocketBindingToken& token);
    friend SocketReceiverInterface create_receiver_socket_interface(const HostDeviceSocketBindingToken& token);

    uint32_t crta_word_;  // Index of the common runtime arg that holds the socket's config address.
};
