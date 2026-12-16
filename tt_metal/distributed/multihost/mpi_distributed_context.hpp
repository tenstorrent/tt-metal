// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mpi.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
#include "api/tt-metalium/mesh/multihost/distributed_context.hpp"

namespace tt::tt_metal::distributed::multihost {

class MPIContext;
class MPIRequest;
class InterruptibleWait;

/// The one thing MPIContext throws. `peers()` is empty for an MPI error (`error_string()` has MPI's text) and for a
/// stop of the job; it names the peers that ended a wait otherwise (see DistributedException).
class MPIDistributedException : public DistributedException {
public:
    /// An MPI call failed: appends MPI_Error_string to the message.
    MPIDistributedException(Rank rank, int mpi_error_code, std::string call);
    /// Peers ended a wait: they exited, MPI reported them failed, they are finalizing or never arrived.
    MPIDistributedException(Rank rank, std::vector<Peer> peers, std::string what);
    /// The job is stopping (128 + the signal), or this rank's own wait timed out (code 1).
    MPIDistributedException(Rank rank, std::string what, int code = 128 + 15);

    const std::string& error_string() const noexcept;

private:
    std::string error_string_;
};

// ---------------------------------------------------------------------
//                           Non‑blocking request
// ---------------------------------------------------------------------
class MPIRequest : public Request {
public:
    MPIRequest(MPI_Request req, MPI_Comm comm);
    ~MPIRequest() override;

    Status wait(OperationTimeout timeout = std::nullopt) override;
    std::optional<Status> test() override;
    void cancel() override;
    bool active() const override;

private:
    enum class Poll { Once, UntilComplete };
    std::optional<Status> poll(Poll mode, OperationTimeout timeout);
    std::unique_ptr<InterruptibleWait> progress_;
    MPI_Request req_{};
    MPI_Group group_{MPI_GROUP_NULL};
    bool done_{};
};

// ---------------------------------------------------------------------
//                       Main distributed context
// ---------------------------------------------------------------------
class MPIContext : public DistributedContext {
public:
    // factory (initialises MPI environment once per process)
    static void create(int argc, char** argv);
    bool is_runtime_initialized() const override;
    /// MPI communicator spanning the full job (`MPI_COMM_WORLD`). Rank/size are global even when
    /// `get_current_world()` was split via `TT_RUN_SUBCONTEXT_ID`. Safe to use for cross-subcontext p2p.
    ContextPtr job_world() const override;

    [[nodiscard]] std::optional<SubcontextId> subcontext_id() const override;
    [[nodiscard]] int subcontext_count() const override;
    [[nodiscard]] Size subcontext_size(SubcontextId subcontext_id) const override;
    [[nodiscard]] ttsl::Span<const int> subcontext_sizes() const override;
    [[nodiscard]] Rank local_to_world_rank(SubcontextId subcontext_id, Rank local_rank) const override;

    // destructor – communicator MPI_COMM_WORLD is freed automatically by MPI_Finalize
    // All other communicators are freed here
    ~MPIContext() override;

    /* ---------------- basic info / sync ---------------- */
    [[nodiscard]] Rank rank() const override;
    [[nodiscard]] Size size() const override;
    [[nodiscard]] bool supports_fault_tolerance() const override;
    void barrier(OperationTimeout timeout = std::nullopt) const override;

    /* ---------------- point‑to‑point ------------------- */
    void send(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout = std::nullopt) const override;
    void ssend(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout = std::nullopt) const override;
    void recv(ttsl::Span<std::byte> buf, Rank src, Tag tag, OperationTimeout timeout = std::nullopt) const override;

    [[nodiscard]] RequestPtr isend(ttsl::Span<std::byte> buf, Rank dest, Tag tag) const override;
    [[nodiscard]] RequestPtr irecv(ttsl::Span<std::byte> buf, Rank src, Tag tag) const override;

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
    void abort(int error_code) const override;
    void revoke_and_shrink() override;
    [[nodiscard]] bool is_revoked() override;

    /* ------------- message snooping ------------- */
    std::size_t snoop_incoming_msg_size(Rank source, Tag tag, OperationTimeout timeout = std::nullopt) const override;

    /* ----------------- mpi constructors ---------------- */
    // Collective over `comm`, like the call that created it: the timed barrier's channel is duplicated here.
    explicit MPIContext(MPI_Comm comm);
    explicit MPIContext(MPI_Comm comm, MPI_Group group);
    const MPI_Comm& comm() const { return comm_; }
    const MPI_Group& group() const { return group_; }

private:
    // The timed barrier runs over point-to-point messages on a duplicate of comm_ reserved for it, so its
    // messages can never match application traffic on comm_. The channel is a context without a channel of its
    // own; `sequence` keys each timed barrier's messages and advances in lockstep on every rank.
    struct BarrierChannelTag {};
    MPIContext(MPI_Comm comm, BarrierChannelTag);
    void open_barrier_channel();

    MPI_Comm comm_{MPI_COMM_NULL};
    MPI_Group group_{MPI_GROUP_NULL};
    int rank_{0};
    int size_{0};
    std::shared_ptr<MPIContext> barrier_channel_;
    mutable std::atomic<unsigned> barrier_sequence_{0};
    // MPI cannot cancel or free a live nonblocking collective. Complete interrupted barriers after revoke.
    mutable std::mutex interrupted_barriers_mutex_;
    mutable std::vector<MPI_Request> interrupted_barriers_;

    // View of MPI_COMM_WORLD, created by create() (not freed in destructor).
    inline static ContextPtr mpi_job_world_;
};

}  // namespace tt::tt_metal::distributed::multihost
