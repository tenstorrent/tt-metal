// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <tt_stl/strong_type.hpp>
#include <tt_stl/span.hpp>
#include <cstddef>
#include <cstdint>
#include <complex>
#include <type_traits>

namespace tt::tt_metal::distributed::multihost {

enum class ReduceOp : std::uint8_t { SUM, MAX, MIN, PROD, LAND, LOR, BAND, BOR };

enum class DType : std::uint8_t {
    INT8,
    UINT8,
    INT16,
    UINT16,
    INT32,
    UINT32,
    INT64,
    UINT64,
    FLOAT32,
    FLOAT64,
    BOOL,
    BYTE,
    COMPLEX_FLOAT,
    COMPLEX_DOUBLE,
};

template <typename T, typename = void>
struct dtype_of;  // intentionally incomplete – gives a clear error on unknown T

template <>
struct dtype_of<std::int8_t> {
    static constexpr DType value = DType::INT8;
};
template <>
struct dtype_of<std::uint8_t> {
    static constexpr DType value = DType::UINT8;
};
template <>
struct dtype_of<std::int16_t> {
    static constexpr DType value = DType::INT16;
};
template <>
struct dtype_of<std::uint16_t> {
    static constexpr DType value = DType::UINT16;
};
template <>
struct dtype_of<std::int32_t> {
    static constexpr DType value = DType::INT32;
};
template <>
struct dtype_of<std::uint32_t> {
    static constexpr DType value = DType::UINT32;
};
template <>
struct dtype_of<std::int64_t> {
    static constexpr DType value = DType::INT64;
};
template <>
struct dtype_of<std::uint64_t> {
    static constexpr DType value = DType::UINT64;
};
template <>
struct dtype_of<float> {
    static constexpr DType value = DType::FLOAT32;
};
template <>
struct dtype_of<double> {
    static constexpr DType value = DType::FLOAT64;
};
template <>
struct dtype_of<bool> {
    static constexpr DType value = DType::BOOL;
};
template <>
struct dtype_of<std::complex<float>> {
    static constexpr DType value = DType::COMPLEX_FLOAT;
};
template <>
struct dtype_of<std::complex<double>> {
    static constexpr DType value = DType::COMPLEX_DOUBLE;
};

template <typename T>
inline constexpr DType dtype_of_v = dtype_of<T>::value;

template <typename T, typename = void>
struct is_supported_dtype : std::false_type {};

template <typename T>
struct is_supported_dtype<T, std::void_t<decltype(dtype_of_v<T>)>> : std::true_type {};

template <typename T>
inline constexpr bool is_supported_dtype_v = is_supported_dtype<T>::value;

using Rank = ttsl::StrongType<int, struct RankTag>;
using Tag = ttsl::StrongType<int, struct TagTag>;
using Color = ttsl::StrongType<int, struct ColorTag>;
using Key = ttsl::StrongType<int, struct KeyTag>;
using Size = ttsl::StrongType<int, struct SizeTag>;
using SubcontextId = ttsl::StrongType<int, struct SubcontextIdTag>;
using DistributedContextId = ttsl::StrongType<int, struct DistributedContextIdTag>;

class DistributedException : public std::exception {
public:
    virtual Rank rank() const noexcept = 0;
    virtual int error_code() const noexcept = 0;
    virtual const std::string& message() const noexcept = 0;
    virtual const std::string& error_string() const noexcept = 0;

    const char* what() const noexcept override { return message().c_str(); }
    ~DistributedException() override = default;
};

/// Thrown by a context wait when another rank exited and the job goes on (tt-run-rank --on-peer-exit notify).
class PeerExitError : public DistributedException {
public:
    PeerExitError(Rank rank, int peer_rank, int peer_code, std::string msg) :
        rank_(rank), peer_rank_(peer_rank), peer_code_(peer_code), message_(std::move(msg)) {}
    Rank rank() const noexcept override { return rank_; }
    int error_code() const noexcept override { return peer_code_; }
    const std::string& message() const noexcept override { return message_; }
    const std::string& error_string() const noexcept override { return message_; }
    int peer_rank() const noexcept { return peer_rank_; }

private:
    Rank rank_;
    int peer_rank_;
    int peer_code_;
    std::string message_;
};

struct Status {
    Rank source = Rank(0);
    Tag tag = Tag(0);
    int count = 0;
};

/// Per-call limit for a blocking context operation. std::nullopt waits indefinitely, with signal and peer-exit checks.
using OperationTimeout = std::optional<std::chrono::duration<double>>;

class Request {
public:
    virtual ~Request() = default;

    /// Wait for completion, a peer exit, SIGTERM, or the supplied timeout, then return the Status on success.
    [[nodiscard]] virtual Status wait(OperationTimeout timeout = std::nullopt) = 0;

    /// Poll for completion. If done, return Status; otherwise return std::nullopt.
    [[nodiscard]] virtual std::optional<Status> test() = 0;

    /// Cancel the pending operation (if supported).
    virtual void cancel() = 0;

    /// Is the request still active (i.e. not yet completed or cancelled)?
    [[nodiscard]] virtual bool active() const = 0;
};

class DistributedContext;

using RequestPtr = std::shared_ptr<Request>;
using ContextPtr = std::shared_ptr<DistributedContext>;
class DistributedContext {
public:
    constexpr static const int SPLIT_COLOR_UNDEFINED = -1;

    static void create(int argc, char** argv);
    /// Returns the sub-context communicator (after an optional MPI_Comm_split via TT_RUN_SUBCONTEXT_ID).
    static const ContextPtr& get_current_world();

    /// A rank that is ending on a signal (the launcher's SIGTERM, a Ctrl-C at tt-run) is marked terminating: every
    /// context wait polls the flag and throws. Sticky for the life of the process.
    static void mark_terminating();
    static bool is_terminating();
    /// Installs the SIGTERM handler of a launched rank: it marks the process terminating and chains to the handler
    /// that was there (Python's). The default disposition is not re-raised: the context's waits watch the flag and
    /// throw. Re-installs over a handler set after it; a no-op under a simulator.
    static void install_termination_handler();
    /// This rank failed: marks it terminating, so every later wait throws, and tells its tt-run-rank wrapper why
    /// ("failed <code> <reason>" on TT_RUN_RANK_FD). The wrapper reports the failure, stops the job and holds the
    /// exits; the rank itself never signals its peers. Only the first call acts; returns false after that.
    static bool fail_rank(int exit_code, const std::string& reason);
    /// The one place a rank goes to leave a job that is stopping (a SIGTERM reached it). For now it only says so on
    /// stderr and exits through leave_job; closing the devices and the grace come later.
    [[noreturn]] static void teardown(const std::string& reason);
    /// The exit of a launched rank that is not clean: ends the process with the rank's code (its failure's, else
    /// 128 + SIGTERM). MPI_Finalize is skipped: it is collective and the peers are not all in it.
    [[noreturn]] static void leave_job();
    /// Another rank of the job exited and the job goes on (tt-run-rank --on-peer-exit notify): the wrapper wrote an
    /// "exit <rank> <code> <signal> <reason>" line on TT_RUN_RANK_EVENTS_FD and sent SIGUSR1. The handler only sets
    /// a flag; every context wait then throws PeerExitError, and peer_exits() lists every exit seen so far.
    struct PeerExit {
        int rank = -1;
        int exit_code = 0;
        int signal = 0;
        std::string reason;
        std::string describe() const;
    };
    static bool peer_exited();
    static std::vector<PeerExit> peer_exits();
    /// Returns the unsplit world communicator (MPI_COMM_WORLD). rank() and size() on this handle
    /// are global launcher ranks. Identical to get_current_world() when MPI is disabled or no split occurred.
    static ContextPtr get_world_context();
    static void set_current_world(const ContextPtr& ctx);

    // Returns true if the distributed context has already been initialized.
    static bool is_initialized();

    DistributedContextId id() const;

    //--- Topology ------------------------------------------------------------
    [[nodiscard]] virtual Rank rank() const = 0;
    [[nodiscard]] virtual Size size() const = 0;
    [[nodiscard]] virtual bool supports_fault_tolerance() const = 0;

    //--- Sub-context layout (split jobs: TT_RUN_SUBCONTEXT_ID + TT_RUN_SUBCONTEXT_SIZES from launcher) ---
    /// This process's sub-context id, or nullopt for a normal single-context job.
    [[nodiscard]] virtual std::optional<SubcontextId> subcontext_id() const { return std::nullopt; }
    /// Number of sub-contexts in the merged job (1 when not split).
    [[nodiscard]] virtual int subcontext_count() const { return 1; }
    /// Number of MPI ranks in the given sub-context (valid for 0 .. subcontext_count()-1).
    [[nodiscard]] virtual Size subcontext_size(SubcontextId subcontext_id) const;
    /// All sub-context sizes in ascending sub-context id order.
    [[nodiscard]] virtual ttsl::Span<const int> subcontext_sizes() const;
    /// Translate a (subcontext_id, local_rank) pair to the corresponding world Rank.
    [[nodiscard]] virtual Rank local_to_world_rank(SubcontextId subcontext_id, Rank local_rank) const;

    //--- Synchronization ----------------------------------------------------
    virtual void barrier(OperationTimeout timeout = std::nullopt) const = 0;

    //--- Point-to-point (blocking) -----------------------------------------
    virtual void send(
        ttsl::Span<std::byte> buffer, Rank dest, Tag tag, OperationTimeout timeout = std::nullopt) const = 0;

    virtual void ssend(
        ttsl::Span<std::byte> buffer, Rank dest, Tag tag, OperationTimeout timeout = std::nullopt) const = 0;

    virtual void recv(
        ttsl::Span<std::byte> buffer, Rank source, Tag tag, OperationTimeout timeout = std::nullopt) const = 0;

    //--- Point-to-point (non-blocking) -------------------------------------
    [[nodiscard]] virtual RequestPtr isend(ttsl::Span<std::byte> buffer, Rank dest, Tag tag) const = 0;

    [[nodiscard]] virtual RequestPtr irecv(ttsl::Span<std::byte> buffer, Rank source, Tag tag) const = 0;

    //--- Collective operations ---------------------------------------------
    virtual void broadcast(ttsl::Span<std::byte> buffer, Rank root, OperationTimeout timeout = std::nullopt) const = 0;

    virtual void gather(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        Rank root,
        OperationTimeout timeout = std::nullopt) const = 0;

    virtual void scatter(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        Rank root,
        OperationTimeout timeout = std::nullopt) const = 0;

    virtual void all_gather(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        OperationTimeout timeout = std::nullopt) const = 0;

    virtual void all_to_all(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        OperationTimeout timeout = std::nullopt) const = 0;

    /// --- Reduce functions ------------------------------------------------
    virtual void all_reduce(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        OperationTimeout timeout = std::nullopt) const = 0;

    virtual void reduce(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        Rank root,
        OperationTimeout timeout = std::nullopt) const = 0;

    virtual void reduce_scatter(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        OperationTimeout timeout = std::nullopt) const = 0;

    virtual void scan(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        OperationTimeout timeout = std::nullopt) const = 0;

    // --- Reduce functions with type deduction -------------------------------
    template <class T>
        requires is_supported_dtype_v<T>
    void all_reduce(
        ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op, OperationTimeout timeout = std::nullopt) const {
        all_reduce(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>, timeout);
    }
    template <class T>
        requires is_supported_dtype_v<T>
    void reduce(
        ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op, Rank root, OperationTimeout timeout = std::nullopt)
        const {
        reduce(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>, root, timeout);
    }
    template <class T>
        requires is_supported_dtype_v<T>
    void scan(
        ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op, OperationTimeout timeout = std::nullopt) const {
        scan(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>, timeout);
    }
    template <class T>
        requires is_supported_dtype_v<T>
    void reduce_scatter(
        ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op, OperationTimeout timeout = std::nullopt) const {
        reduce_scatter(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>, timeout);
    }

    //--- Communicator management -------------------------------------------
    [[nodiscard]] virtual ContextPtr duplicate(OperationTimeout timeout = std::nullopt) const = 0;
    [[nodiscard]] virtual ContextPtr split(Color color, Key key, OperationTimeout timeout = std::nullopt) const = 0;
    [[nodiscard]] virtual ContextPtr create_sub_context(
        ttsl::Span<int> ranks, OperationTimeout timeout = std::nullopt) const = 0;
    virtual void translate_ranks_to_other_ctx(
        ttsl::Span<int> ranks, const ContextPtr& other_ctx, ttsl::Span<int> translated_ranks) const = 0;
    //--- Error handling -----------------------------------------------------
    virtual void abort(int error_code) const = 0;

    virtual void revoke_and_shrink() = 0;
    [[nodiscard]] virtual bool is_revoked() = 0;

    //--- Message snooping -----------------------------------------------
    // Probe for an incoming message from 'source' with 'tag'. Return the size of the message in bytes
    virtual std::size_t snoop_incoming_msg_size(
        Rank source, Tag tag, OperationTimeout timeout = std::nullopt) const = 0;

    virtual ~DistributedContext() = default;

protected:
    // This function is used to generate a unique ID for each DistributedContext instance.
    // It allows tracking which contexts are in use, and can be used for creating context specific resources.
    // This function is not thread-safe.
    static DistributedContextId generate_unique_id();
    DistributedContextId id_{0};  // Unique identifier for the context

    // This process's world, written by whichever backend's create() runs.
    inline static ContextPtr current_world_;
    // The unsplit job this context belongs to (see get_world_context()); MPI overrides this after a split.
    virtual ContextPtr job_world() const { return current_world_; }
    // Whether the runtime behind this context is up; MPI overrides this with MPI_Initialized().
    virtual bool is_runtime_initialized() const { return true; }
};

}  // namespace tt::tt_metal::distributed::multihost
