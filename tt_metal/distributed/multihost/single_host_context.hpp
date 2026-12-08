// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/tt-metalium/mesh/multihost/distributed_context.hpp"

namespace tt::tt_metal::distributed::multihost {
// ---------------------------------------------------------------------
//                       Main distributed context
// ---------------------------------------------------------------------
class SingleHostContext : public DistributedContext {
public:
    /* ----------------- single host constructor ---------------- */
    explicit SingleHostContext();

    // factory
    static void create(int argc, char** argv);

    // destructor – no-op
    ~SingleHostContext() override = default;

    /* ---------------- basic info ---------------- */
    [[nodiscard]] Rank rank() const override;
    [[nodiscard]] Size size() const override;
    [[nodiscard]] bool supports_fault_tolerance() const override;
    [[nodiscard]] bool is_revoked() override;

    void abort(int error_code) const override;

    void barrier(OperationTimeout timeout = std::nullopt) const override;

    /* ---------------- point‑to‑point ------------------- */
    void send(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout = std::nullopt) const override;
    void ssend(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout = std::nullopt) const override;
    void recv(ttsl::Span<std::byte> buf, Rank source, Tag tag, OperationTimeout timeout = std::nullopt) const override;

    [[nodiscard]] RequestPtr isend(ttsl::Span<std::byte> buf, Rank dest, Tag tag) const override;
    [[nodiscard]] RequestPtr irecv(ttsl::Span<std::byte> buf, Rank source, Tag tag) const override;

    /* ---------------- collectives ---------------------- */
    void broadcast(ttsl::Span<std::byte> buf, Rank root, OperationTimeout timeout = std::nullopt) const override;
    void all_reduce(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        OperationTimeout timeout = std::nullopt) const override;
    void reduce(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        Rank root,
        OperationTimeout timeout = std::nullopt) const override;
    void gather(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        Rank root,
        OperationTimeout timeout = std::nullopt) const override;
    void scatter(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        Rank root,
        OperationTimeout timeout = std::nullopt) const override;
    void all_gather(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        OperationTimeout timeout = std::nullopt) const override;
    void all_to_all(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        OperationTimeout timeout = std::nullopt) const override;
    void reduce_scatter(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        OperationTimeout timeout = std::nullopt) const override;
    void scan(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        OperationTimeout timeout = std::nullopt) const override;

    void translate_ranks_to_other_ctx(
        ttsl::Span<int> ranks, const ContextPtr& other_ctx, ttsl::Span<int> translated_ranks) const override;

    /* ------------- communicator management ------------- */
    [[nodiscard]] ContextPtr duplicate(OperationTimeout timeout = std::nullopt) const override;
    [[nodiscard]] ContextPtr split(Color color, Key key, OperationTimeout timeout = std::nullopt) const override;
    [[nodiscard]] ContextPtr create_sub_context(
        ttsl::Span<int> ranks, OperationTimeout timeout = std::nullopt) const override;
    void revoke_and_shrink() override;

    /* ------------- message snooping ------------- */
    std::size_t snoop_incoming_msg_size(Rank source, Tag tag, OperationTimeout timeout = std::nullopt) const override;

private:
    int rank_{0};
    int size_{1};
};

}  // namespace tt::tt_metal::distributed::multihost
