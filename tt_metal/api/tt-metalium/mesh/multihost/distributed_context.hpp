// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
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

struct Status {
    Rank source = Rank(0);
    Tag tag = Tag(0);
    int count = 0;
};

class Request {
public:
    virtual ~Request() = default;

    /// Block until the operation completes, then return its Status.
    [[nodiscard]] virtual Status wait() = 0;

    /// Poll for completion. If done, return Status; otherwise return std::nullopt.
    [[nodiscard]] virtual std::optional<Status> test() = 0;

    /// Cancel the pending operation (if supported).
    virtual void cancel() = 0;

    /// Is the request still active (i.e. not yet completed or cancelled)?
    [[nodiscard]] virtual bool active() const = 0;
};

class DistributedContext;

}  // namespace tt::tt_metal::distributed::multihost

// The experimental tagged sub-context (tt-metalium/experimental/distributed_context.hpp), declared here so that
// DistributedContext can befriend it.
namespace tt::tt_metal::experimental::DistributedContext {
[[nodiscard]] std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext> create_sub_context(
    const tt::tt_metal::distributed::multihost::DistributedContext& context,
    ttsl::Span<int> ranks,
    std::string_view string_tag);
[[nodiscard]] bool supports_tagged_sub_context(const tt::tt_metal::distributed::multihost::DistributedContext& context);
}  // namespace tt::tt_metal::experimental::DistributedContext

namespace tt::tt_metal::distributed::multihost {

using RequestPtr = std::shared_ptr<Request>;
using ContextPtr = std::shared_ptr<DistributedContext>;
class DistributedContext {
public:
    constexpr static const int SPLIT_COLOR_UNDEFINED = -1;

    static void create(int argc, char** argv);
    /// Returns the sub-context communicator (after an optional MPI_Comm_split via TT_RUN_SUBCONTEXT_ID).
    static const ContextPtr& get_current_world();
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
    virtual void barrier() const = 0;

    //--- Point-to-point (blocking) -----------------------------------------
    virtual void send(ttsl::Span<std::byte> buffer, Rank dest, Tag tag) const = 0;

    virtual void ssend(ttsl::Span<std::byte> buffer, Rank dest, Tag tag) const = 0;

    virtual void recv(ttsl::Span<std::byte> buffer, Rank source, Tag tag) const = 0;

    //--- Point-to-point (non-blocking) -------------------------------------
    [[nodiscard]] virtual RequestPtr isend(ttsl::Span<std::byte> buffer, Rank dest, Tag tag) const = 0;

    [[nodiscard]] virtual RequestPtr irecv(ttsl::Span<std::byte> buffer, Rank source, Tag tag) const = 0;

    //--- Collective operations ---------------------------------------------
    virtual void broadcast(ttsl::Span<std::byte> buffer, Rank root) const = 0;

    virtual void gather(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, Rank root) const = 0;

    virtual void scatter(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, Rank root) const = 0;

    virtual void all_gather(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf) const = 0;

    virtual void all_to_all(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf) const = 0;

    /// --- Reduce functions ------------------------------------------------
    virtual void all_reduce(
        ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const = 0;

    virtual void reduce(
        ttsl::Span<std::byte> send_buf,
        ttsl::Span<std::byte> recv_buf,
        ReduceOp op,
        DType dtype,
        Rank root) const = 0;

    virtual void reduce_scatter(
        ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const = 0;

    virtual void scan(
        ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const = 0;

    // --- Reduce functions with type deduction -------------------------------
    template <class T>
        requires is_supported_dtype_v<T>
    void all_reduce(ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op) const {
        all_reduce(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>);
    }
    template <class T>
        requires is_supported_dtype_v<T>
    void reduce(ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op, Rank root) const {
        reduce(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>, root);
    }
    template <class T>
        requires is_supported_dtype_v<T>
    void scan(ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op) const {
        scan(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>);
    }
    template <class T>
        requires is_supported_dtype_v<T>
    void reduce_scatter(ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf, ReduceOp op) const {
        reduce_scatter(as_writable_bytes(send_buf), as_writable_bytes(recv_buf), op, dtype_of_v<T>);
    }

    // --- All-gather with typed buffers ---------------------------------------
    // recv_buf holds send_buf.size() elements per rank, in rank order.
    template <class T>
        requires std::is_trivially_copyable_v<T>
    void all_gather(ttsl::Span<T> send_buf, ttsl::Span<T> recv_buf) const {
        all_gather(as_writable_bytes(send_buf), as_writable_bytes(recv_buf));
    }

    //--- Communicator management -------------------------------------------
    [[nodiscard]] virtual ContextPtr duplicate() const = 0;
    [[nodiscard]] virtual ContextPtr split(Color color, Key key) const = 0;
    // A context of `ranks`, distinct ranks of this context that include this one, numbered in list order. Only the
    // listed ranks call it, each with the same list; a bad list throws std::invalid_argument before any message. Under
    // MPI the members agree on the new context with point-to-point messages under tag 0 on this context, so a tag-0
    // message pending between them can be taken by the creation, which then fails, hangs or swallows it: where one can
    // be pending, use the experimental tagged sub-context (tt-metalium/experimental/distributed_context.hpp).
    // Concurrent calls from several threads of one process must be on different contexts.
    [[nodiscard]] virtual ContextPtr create_sub_context(ttsl::Span<int> ranks) const = 0;
    virtual void translate_ranks_to_other_ctx(
        ttsl::Span<int> ranks, const ContextPtr& other_ctx, ttsl::Span<int> translated_ranks) const = 0;
    //--- Error handling -----------------------------------------------------
    virtual void abort(int error_code) const = 0;

    virtual void revoke_and_shrink() = 0;
    [[nodiscard]] virtual bool is_revoked() = 0;

    //--- Message snooping -----------------------------------------------
    // Probe for an incoming message from 'source' with 'tag'. Return the size of the message in bytes
    virtual std::size_t snoop_incoming_msg_size(Rank source, Tag tag) const = 0;

    virtual ~DistributedContext() = default;

protected:
    // This function is used to generate a unique ID for each DistributedContext instance.
    // It allows tracking which contexts are in use, and can be used for creating context specific resources.
    // Thread-safe.
    static DistributedContextId generate_unique_id();
    DistributedContextId id_{0};  // Unique identifier for the context

    // This process's world, written by whichever backend's create() runs.
    inline static ContextPtr current_world_;
    // The unsplit job this context belongs to (see get_world_context()); MPI overrides this after a split.
    virtual ContextPtr job_world() const { return current_world_; }
    // Whether the runtime behind this context is up; MPI overrides this with MPI_Initialized().
    virtual bool is_runtime_initialized() const { return true; }

private:
    // The experimental tagged sub-context reaches the two hooks below through these. A context that doesn't override
    // them makes no tagged sub-context of several ranks.
    friend ContextPtr tt::tt_metal::experimental::DistributedContext::create_sub_context(
        const DistributedContext& context, ttsl::Span<int> ranks, std::string_view string_tag);
    friend bool tt::tt_metal::experimental::DistributedContext::supports_tagged_sub_context(
        const DistributedContext& context);
    // A context of `ranks` (several, already checked, as is the tag) that the members agree on under `string_tag`.
    [[nodiscard]] virtual ContextPtr create_tagged_sub_context(
        ttsl::Span<int> ranks, std::string_view string_tag) const;
    [[nodiscard]] virtual bool supports_tagged_sub_context() const { return false; }
};

}  // namespace tt::tt_metal::distributed::multihost
