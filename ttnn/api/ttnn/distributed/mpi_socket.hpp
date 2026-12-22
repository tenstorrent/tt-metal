// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/distributed/isocket.hpp"

namespace ttnn::distributed {

/**
 * @brief MPI-based implementation of distributed tensor communication.
 *
 * Provides point-to-point tensor communication between MPI ranks using the Message
 * Passing Interface. Tensor data moves between hosts over the distributed context, so no
 * device socket or fabric connection is needed. Supports blocking send/recv operations.
 *
 * The socket talks to one remote rank. Only tensor data is transmitted: the receiving
 * tensor must already have the shape, dtype and layout of the sent one.
 */
class MPISocket : public ISocket {
public:
    explicit MPISocket(const tt::tt_metal::distributed::SocketConfig& socket_config);
    [[deprecated(
        "MPISocket(const MeshSocket&) is deprecated and will be removed. Use MPISocket(const SocketConfig&).")]]
    MPISocket(const tt::tt_metal::distributed::MeshSocket& mesh_socket);
    ~MPISocket() override = default;

    void send(const ttnn::Tensor& tensor) override;
    void recv(ttnn::Tensor& tensor) override;

    tt::tt_metal::distributed::multihost::Rank get_rank() const override;
    std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext> get_distributed_context() const override;

    static std::unique_ptr<MPISocket> create(
        const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
        tt::tt_metal::distributed::multihost::Rank rank,
        tt::tt_metal::distributed::SocketConfig socket_config);

private:
    tt::tt_metal::distributed::SocketConfig socket_config_;
};

}  // namespace ttnn::distributed
