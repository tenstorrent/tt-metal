// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mpi_distributed_context.hpp"
#include "dtype_size.hpp"
#include "sub_context_checks.hpp"
#include <mpi.h>
#include <mpi-ext.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include <fmt/format.h>
#include <tt-metalium/experimental/distributed_context.hpp>
#include <tt_stl/assert.hpp>

// Use MPIX_ERR_PROC_FAILED as a proxy to detect whether OpenMPI was built with
// ULFM extensions.
#if (defined(OPEN_MPI) && OPEN_MPI && defined(MPIX_ERR_PROC_FAILED))
#define OMPI_HAS_ULFM 1
#else
#define OMPI_HAS_ULFM 0
#endif

// MPI_Comm_create_from_group is MPI 4; Open MPI 5 provides it while still reporting MPI_VERSION 3.
#if MPI_VERSION >= 4 || (defined(OMPI_MAJOR_VERSION) && OMPI_MAJOR_VERSION >= 5)
#define TT_HAS_MPI_COMM_CREATE_FROM_GROUP 1
#else
#define TT_HAS_MPI_COMM_CREATE_FROM_GROUP 0
#endif

namespace tt::tt_metal::distributed::multihost {

namespace {

// Sub-context layout comes from tt-run env vars (set per-process, no collectives):
//   TT_RUN_SUBCONTEXT_ID     -> this rank's sub-context id (absent => single-context job)
//   TT_RUN_SUBCONTEXT_SIZES  -> comma-separated sizes of all sub-contexts, in id order
struct MpiLauncherEnvLayout {
    std::optional<int> this_subcontext_id;
    std::vector<int> subcontext_sizes;
    // Prefix sum of subcontext_sizes: world_rank_prefix[s] is the first MPI_COMM_WORLD rank in sub-context s.
    // E.g. sizes {64,1} -> prefix {0,64}; decode local 3 -> world 0+3, prefill local 0 -> world 64+0.
    std::vector<int> world_rank_prefix;
};

MpiLauncherEnvLayout g_mpi_launcher_env_layout{};

// `job_world_size` is MPI_COMM_WORLD (pre-split) rank count; used to validate TT_RUN_SUBCONTEXT_SIZES and
// to build the single-context layout when TT_RUN_SUBCONTEXT_ID is unset.
MpiLauncherEnvLayout parse_launcher_env_layout_from_env(int job_world_size) {
    MpiLauncherEnvLayout m;
    TT_FATAL(job_world_size > 0, "job_world_size must be positive");

    const char* id_env = std::getenv("TT_RUN_SUBCONTEXT_ID");
    if (id_env == nullptr || id_env[0] == '\0') {
        m.subcontext_sizes = {job_world_size};
        m.world_rank_prefix = {0};
        return m;
    }

    const char* sizes_env = std::getenv("TT_RUN_SUBCONTEXT_SIZES");
    TT_FATAL(
        sizes_env != nullptr && sizes_env[0] != '\0',
        "TT_RUN_SUBCONTEXT_ID is set but TT_RUN_SUBCONTEXT_SIZES is missing");

    try {
        m.this_subcontext_id = std::stoi(std::string(id_env));
    } catch (const std::exception&) {
        TT_THROW("Invalid TT_RUN_SUBCONTEXT_ID (expected integer): {}", id_env);
    }
    TT_FATAL(*m.this_subcontext_id >= 0, "TT_RUN_SUBCONTEXT_ID must be non-negative, got {}", *m.this_subcontext_id);

    std::stringstream ss(sizes_env);
    for (std::string tok; std::getline(ss, tok, ',');) {
        const int sz = std::stoi(tok);
        TT_FATAL(sz > 0, "TT_RUN_SUBCONTEXT_SIZES: sizes must be positive, got {}", sz);
        m.subcontext_sizes.push_back(sz);
    }

    const int this_id = *m.this_subcontext_id;
    TT_FATAL(
        this_id < static_cast<int>(m.subcontext_sizes.size()),
        "TT_RUN_SUBCONTEXT_ID {} out of range for {} sub-contexts",
        this_id,
        m.subcontext_sizes.size());

    int sum_sizes = 0;
    for (int s : m.subcontext_sizes) {
        sum_sizes += s;
    }
    TT_FATAL(
        sum_sizes == job_world_size,
        "TT_RUN_SUBCONTEXT_SIZES sum {} does not match MPI_COMM_WORLD size {}",
        sum_sizes,
        job_world_size);

    // world_rank_prefix[i] = sum(subcontext_sizes[0..i-1]) so local rank L in sub-context i maps to
    // MPI world rank world_rank_prefix[i] + L (tt-run merges sub-contexts as contiguous world blocks).
    m.world_rank_prefix.assign(m.subcontext_sizes.size(), 0);
    for (std::size_t i = 1; i < m.subcontext_sizes.size(); ++i) {
        m.world_rank_prefix[i] = m.world_rank_prefix[i - 1] + m.subcontext_sizes[i - 1];
    }
    return m;
}

}  // namespace

/* ----------------------------- helpers ---------------------------------- */

constexpr MPI_Op reduce_to_mpi(ReduceOp op) {
    switch (op) {
        case ReduceOp::SUM: return MPI_SUM;
        case ReduceOp::MAX: return MPI_MAX;
        case ReduceOp::MIN: return MPI_MIN;
        case ReduceOp::PROD: return MPI_PROD;
        case ReduceOp::LAND: return MPI_LAND;
        case ReduceOp::LOR: return MPI_LOR;
        case ReduceOp::BAND: return MPI_BAND;
        case ReduceOp::BOR: return MPI_BOR;
    }
    return MPI_SUM;  // default
}

constexpr MPI_Datatype dtype_to_mpi(DType dt) noexcept {
    switch (dt) {
        case DType::INT8: return MPI_INT8_T;
        case DType::UINT8: return MPI_UINT8_T;
        case DType::INT16: return MPI_INT16_T;
        case DType::UINT16: return MPI_UINT16_T;
        case DType::INT32: return MPI_INT32_T;
        case DType::UINT32: return MPI_UINT32_T;
        case DType::INT64: return MPI_INT64_T;
        case DType::UINT64: return MPI_UINT64_T;
        case DType::FLOAT32: return MPI_FLOAT;
        case DType::FLOAT64: return MPI_DOUBLE;
        case DType::BOOL: return MPI_C_BOOL;
        case DType::BYTE: return MPI_BYTE;
        case DType::COMPLEX_FLOAT: return MPI_C_FLOAT_COMPLEX;
        case DType::COMPLEX_DOUBLE: return MPI_C_DOUBLE_COMPLEX;
    }
    return MPI_DATATYPE_NULL;
}

inline void check_size_fits_int(std::size_t n) {
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        TT_THROW("MPI buffer size > INT_MAX");
    }
}

inline void mpi_check(int error_code, const char* call_text) {
    if (error_code != MPI_SUCCESS) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        // throw with the textual form of the call
        throw MPIDistributedException(Rank{rank}, error_code, std::string(call_text) + " failed");
    }
}

bool was_mpi_finalized() noexcept {
    int flag = 0;
    /* Safe to call at any time—even before MPI_Init() */
    MPI_Finalized(&flag);  // sets flag = 1 if MPI_Finalize has completed
    return flag != 0;
}

#define MPI_CHECK(call) mpi_check((call), #call)

MPIDistributedException::MPIDistributedException(Rank rank, int error_code, std::string msg) :
    rank_(rank), error_code_(error_code), message_(std::move(msg)) {
    // retrieve human-readable MPI error string
    char buf[MPI_MAX_ERROR_STRING] = {0};
    int len = 0;
    MPI_Error_string(error_code_, buf, &len);
    error_string_.assign(buf, len);
    message_ += ": " + error_string_;
}

// implement interface
Rank MPIDistributedException::rank() const noexcept { return rank_; }

int MPIDistributedException::error_code() const noexcept { return error_code_; }

const std::string& MPIDistributedException::message() const noexcept { return message_; }

const std::string& MPIDistributedException::error_string() const noexcept { return error_string_; }

/* -------------------------- MPIRequest ---------------------------------- */

Status MPIRequest::wait() {
    MPI_Status status{};
    MPI_CHECK(MPI_Wait(&req_, &status));
    done_ = true;

    int count = 0;
    MPI_CHECK(MPI_Get_count(&status, MPI_CHAR, &count));
    return Status{Rank(status.MPI_SOURCE), Tag(status.MPI_TAG), count};
}

std::optional<Status> MPIRequest::test() {
    MPI_Status status{};
    int flag = 0;
    MPI_CHECK(MPI_Test(&req_, &flag, &status));
    if (!flag) {
        return std::nullopt;
    }

    done_ = true;
    int count = 0;
    MPI_CHECK(MPI_Get_count(&status, MPI_CHAR, &count));
    return Status{Rank(status.MPI_SOURCE), Tag(status.MPI_TAG), count};
}

void MPIRequest::cancel() {
    if (done_) {
        return;
    }
    MPI_CHECK(MPI_Cancel(&req_));
    switch (kind_) {
        case Kind::Recv:
            // Per MPI-3.1 §3.8.4, MPI_Wait after MPI_Cancel on an irecv completes locally and
            // guarantees MPI will not write to the receive buffer after cancel() returns.
            MPI_CHECK(MPI_Wait(&req_, MPI_STATUS_IGNORE));
            break;
        case Kind::Send:
            // Cancelling an isend is not guaranteed local, so MPI_Wait could block if the peer never posts a matching
            // recv. We simply free the request here to avoid blocking.
            MPI_CHECK(MPI_Request_free(&req_));
            break;
    }
    done_ = true;
}

bool MPIRequest::active() const { return !done_; }

/* -------------------------- MPIContext ---------------------------------- */

inline void init_env(int& argc, char**& argv) {
    static std::once_flag mpi_once;
    static int provided_thread_level = MPI_THREAD_SINGLE;

    std::call_once(mpi_once, [&] {
        // A second MPI_Init aborts the process, so a runtime that something else in the process started is reused.
        // Whoever called MPI_Init owns MPI_Finalize; registering ours as well would finalize twice.
        int already_initialized = 0;
        MPI_Initialized(&already_initialized);
        if (already_initialized != 0) {
            TT_FATAL(!was_mpi_finalized(), "MPI was initialized and then finalized before TT-Metal could use it");
            MPI_Query_thread(&provided_thread_level);
            return;
        }

        int provided = 0;
        if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) {
            TT_THROW("MPI_Init_thread failed");
        }
        provided_thread_level = provided;

        // Ensure MPI_Finalize is called when the program exits
        std::atexit([] { MPI_Finalize(); });
    });

    // Validate AFTER the once-block completes: MPI is initialized exactly once and, when TT-Metal started
    // it, the finalizer is registered even when we reject the runtime. The Python bindings release the GIL around
    // barrier / send_bytes / recv_bytes and the host-socket calls, so several Python threads may be
    // inside MPI at once (DFlash relay + collective teardown). That is only legal at
    // MPI_THREAD_MULTIPLE; MPI_Init_thread may succeed while granting a weaker level.
    TT_FATAL(
        provided_thread_level >= MPI_THREAD_MULTIPLE,
        "MPI runtime provided thread level {} but MPI_THREAD_MULTIPLE ({}) is required for concurrent "
        "host-socket / barrier calls from multiple Python threads. Code that initializes MPI before TT-Metal must "
        "request MPI_THREAD_MULTIPLE",
        provided_thread_level,
        static_cast<int>(MPI_THREAD_MULTIPLE));
}

void MPIContext::create(int argc, char** argv) {
    if (current_world_) {
        return;
    }
    init_env(argc, argv);

    ContextPtr parent = std::make_shared<MPIContext>(MPI_COMM_WORLD)->duplicate();
    const int job_world_size = static_cast<int>(*parent->size());

    g_mpi_launcher_env_layout = parse_launcher_env_layout_from_env(job_world_size);

    if (g_mpi_launcher_env_layout.this_subcontext_id.has_value()) {
        const int color = *g_mpi_launcher_env_layout.this_subcontext_id;
        const auto mpi_parent = std::dynamic_pointer_cast<MPIContext>(parent);
        TT_FATAL(mpi_parent != nullptr, "MPIContext::create: parent must be MPIContext");
        int parent_rank = 0;
        MPI_CHECK(MPI_Comm_rank(mpi_parent->comm(), &parent_rank));
        // Key = rank on parent comm so sub-context ranks follow global (parent) order within each color.
        current_world_ = mpi_parent->split(Color(color), Key(parent_rank));
        TT_FATAL(
            static_cast<int>(*current_world_->size()) ==
                g_mpi_launcher_env_layout.subcontext_sizes[static_cast<std::size_t>(color)],
            "MPI_Comm_split size {} does not match TT_RUN_SUBCONTEXT_SIZES[{}]={}",
            *current_world_->size(),
            color,
            g_mpi_launcher_env_layout.subcontext_sizes[static_cast<std::size_t>(color)]);
    } else {
        current_world_ = std::move(parent);
    }

    if (!mpi_job_world_) {
        mpi_job_world_ = std::make_shared<MPIContext>(MPI_COMM_WORLD);
    }
}

ContextPtr MPIContext::job_world() const {
    // Normally created by create(). Still needed when an application initialized MPI itself and installed its
    // own MPIContext through set_current_world() without ever calling create().
    if (!mpi_job_world_) {
        mpi_job_world_ = std::make_shared<MPIContext>(MPI_COMM_WORLD);
    }
    return mpi_job_world_;
}

bool MPIContext::is_runtime_initialized() const {
    int is_mpi_initialized;
    MPI_CHECK(MPI_Initialized(&is_mpi_initialized));
    return is_mpi_initialized != 0;
}

std::optional<SubcontextId> MPIContext::subcontext_id() const {
    const auto& id = g_mpi_launcher_env_layout.this_subcontext_id;
    if (!id.has_value()) {
        return std::nullopt;
    }
    return SubcontextId{*id};
}

int MPIContext::subcontext_count() const { return static_cast<int>(g_mpi_launcher_env_layout.subcontext_sizes.size()); }

Size MPIContext::subcontext_size(SubcontextId subcontext_id) const {
    const auto& L = g_mpi_launcher_env_layout;
    TT_FATAL(
        *subcontext_id >= 0 && *subcontext_id < static_cast<int>(L.subcontext_sizes.size()),
        "subcontext_id {} out of range [0, {})",
        *subcontext_id,
        L.subcontext_sizes.size());
    return Size(L.subcontext_sizes[*subcontext_id]);
}

ttsl::Span<const int> MPIContext::subcontext_sizes() const {
    const auto& L = g_mpi_launcher_env_layout;
    return {L.subcontext_sizes.data(), L.subcontext_sizes.size()};
}

Rank MPIContext::local_to_world_rank(SubcontextId subcontext_id, Rank local_rank) const {
    const auto& L = g_mpi_launcher_env_layout;
    TT_FATAL(
        *subcontext_id >= 0 && *subcontext_id < static_cast<int>(L.subcontext_sizes.size()),
        "subcontext_id {} out of range [0, {})",
        *subcontext_id,
        L.subcontext_sizes.size());
    TT_FATAL(
        *local_rank >= 0 && *local_rank < L.subcontext_sizes[*subcontext_id],
        "local_rank {} out of range for sub-context {} (size {})",
        *local_rank,
        *subcontext_id,
        L.subcontext_sizes[*subcontext_id]);
    // World rank = start of this sub-context's block + offset within that block.
    return Rank{L.world_rank_prefix[*subcontext_id] + *local_rank};
}

MPIContext::MPIContext(MPI_Comm comm) : comm_(comm) {
    MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN);  // don't abort on error
    // Cache the comm's process group for MPI_Group_incl / MPI_Group_translate_ranks (create_sub_context,
    // translate_ranks_to_other_ctx). Without a stored group those paths would need ad-hoc Comm_group + free
    // at every call. Omitting MPI_Group_free in ~MPIContext leaks one MPI_Group per wrapper instance.
    MPI_CHECK(MPI_Comm_group(comm_, &group_));
    MPI_CHECK(MPI_Comm_rank(comm_, &rank_));
    MPI_CHECK(MPI_Comm_size(comm_, &size_));
    id_ = DistributedContext::generate_unique_id();
}

MPIContext::MPIContext(MPI_Comm comm, MPI_Group group) : comm_(comm), group_(group) {
    MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN);  // don't abort on error
    MPI_CHECK(MPI_Comm_rank(comm_, &rank_));
    MPI_CHECK(MPI_Comm_size(comm_, &size_));
    id_ = DistributedContext::generate_unique_id();
}

Rank MPIContext::rank() const { return Rank(rank_); }
Size MPIContext::size() const { return Size(size_); }
bool MPIContext::supports_fault_tolerance() const { return OMPI_HAS_ULFM; }
void MPIContext::barrier() const { MPI_CHECK(MPI_Barrier(comm_)); }

/* ---- point‑to‑point ---------------------------------------------------- */

void MPIContext::send(ttsl::Span<std::byte> buf, Rank dest, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_CHECK(MPI_Send(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_));
}

void MPIContext::ssend(ttsl::Span<std::byte> buf, Rank dest, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_CHECK(MPI_Ssend(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_));
}

void MPIContext::recv(ttsl::Span<std::byte> buf, Rank src, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_CHECK(MPI_Recv(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *src, *tag, comm_, MPI_STATUS_IGNORE));
}

RequestPtr MPIContext::isend(ttsl::Span<std::byte> buf, Rank dest, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_Request req{};
    MPI_CHECK(MPI_Isend(
        const_cast<std::byte*>(buf.data()), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_, &req));
    return std::make_shared<MPIRequest>(req, MPIRequest::Kind::Send);
}

RequestPtr MPIContext::irecv(ttsl::Span<std::byte> buf, Rank src, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_Request req{};
    MPI_CHECK(MPI_Irecv(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *src, *tag, comm_, &req));
    return std::make_shared<MPIRequest>(req, MPIRequest::Kind::Recv);
}

/* ---- collectives ------------------------------------------------------- */

void MPIContext::broadcast(ttsl::Span<std::byte> buf, Rank root) const {
    check_size_fits_int(buf.size());
    MPI_CHECK(MPI_Bcast(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *root, comm_));
}

void MPIContext::all_reduce(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const {
    check_size_fits_int(send_buf.size());

    TT_FATAL(
        send_buf.size() == recv_buf.size(),
        "all_reduce: send/recv sizes differ ({} vs {})",
        send_buf.size(),
        recv_buf.size());

    const int elem_size = static_cast<int>(dtype_size(dtype));  // e.g. 4 for FLOAT32
    TT_FATAL(
        send_buf.size() % elem_size == 0,
        "all_reduce: buffer size {} is not a multiple of element size {}",
        send_buf.size(),
        elem_size);

    const int count = static_cast<int>(send_buf.size() / elem_size);

    // allow in‑place (send == recv) by switching to MPI_IN_PLACE
    void* send_ptr = (send_buf.data() == recv_buf.data()) ? MPI_IN_PLACE : static_cast<void*>(send_buf.data());

    MPI_CHECK(MPI_Allreduce(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), comm_));
}

void MPIContext::reduce(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype, Rank root) const {
    const int elem_sz = static_cast<int>(dtype_size(dtype));
    TT_FATAL(
        send_buf.size() % elem_sz == 0,
        "reduce: send size {} not multiple of element size {}",
        send_buf.size(),
        elem_sz);

    const int count = static_cast<int>(send_buf.size() / elem_sz);
    check_size_fits_int(count);

    // On non‑root ranks 'recv_buf' can be any pointer (or even nullptr).  On root it must fit.
    if (rank() == root) {
        TT_FATAL(
            recv_buf.size() == send_buf.size(),
            "reduce: on root rank, recv size {} != send size {}",
            recv_buf.size(),
            send_buf.size());
    }

    void* send_ptr = (send_buf.data() == recv_buf.data()) ? MPI_IN_PLACE : send_buf.data();

    MPI_CHECK(MPI_Reduce(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), *root, comm_));
}

void MPIContext::gather(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, Rank root) const {
    const int send_count = static_cast<int>(send_buf.size());
    check_size_fits_int(send_count);

    // Root must have room for 'size()' times the per‑rank payload.
    if (rank() == root) {
        const std::size_t expected = static_cast<std::size_t>(send_count) * (*size());
        TT_FATAL(
            recv_buf.size() == expected, "gather: root recv buffer {} bytes, expected {}", recv_buf.size(), expected);
    }

    MPI_CHECK(MPI_Gather(send_buf.data(), send_count, MPI_CHAR, recv_buf.data(), send_count, MPI_CHAR, *root, comm_));
}

void MPIContext::scatter(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, Rank root) const {
    const int recv_count = static_cast<int>(recv_buf.size());
    check_size_fits_int(recv_count);

    if (rank() == root) {
        const std::size_t expected = static_cast<std::size_t>(recv_count) * (*size());
        TT_FATAL(
            send_buf.size() == expected, "scatter: root send buffer {} bytes, expected {}", send_buf.size(), expected);
    }

    MPI_CHECK(MPI_Scatter(send_buf.data(), recv_count, MPI_CHAR, recv_buf.data(), recv_count, MPI_CHAR, *root, comm_));
}

void MPIContext::all_gather(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf) const {
    const int send_count = static_cast<int>(send_buf.size());
    check_size_fits_int(send_count);

    const std::size_t expected_recv = static_cast<std::size_t>(send_count) * (*size());

    TT_FATAL(
        recv_buf.size() == expected_recv,
        "all_gather: recv buffer {} bytes, expected {} (world × send)",
        recv_buf.size(),
        expected_recv);

    // allow MPI_IN_PLACE if caller wants to receive in the same buffer
    void* send_ptr = (send_buf.data() == recv_buf.data()) ? MPI_IN_PLACE : send_buf.data();

    MPI_CHECK(MPI_Allgather(send_ptr, send_count, MPI_CHAR, recv_buf.data(), send_count, MPI_CHAR, comm_));
}

void MPIContext::all_to_all(ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf) const {
    const int world = *size();

    TT_FATAL(
        send_buf.size() % world == 0 && recv_buf.size() % world == 0,
        "all_to_all: send ({}) or recv ({}) size not divisible by world size {}",
        send_buf.size(),
        recv_buf.size(),
        world);

    TT_FATAL(
        send_buf.size() == recv_buf.size(),
        "all_to_all: send size {} != recv size {}",
        send_buf.size(),
        recv_buf.size());

    const int block = static_cast<int>(send_buf.size() / world);
    check_size_fits_int(block);

    MPI_CHECK(MPI_Alltoall(send_buf.data(), block, MPI_CHAR, recv_buf.data(), block, MPI_CHAR, comm_));
}

void MPIContext::reduce_scatter(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const {
    const int world = *size();
    const int elem_sz = static_cast<int>(dtype_size(dtype));

    TT_FATAL(
        send_buf.size() % elem_sz == 0,
        "reduce_scatter: send size {} is not multiple of element size {}",
        send_buf.size(),
        elem_sz);

    const std::size_t total_elems = send_buf.size() / elem_sz;
    TT_FATAL(
        total_elems % world == 0,
        "reduce_scatter: element count {} not divisible by world size {}",
        total_elems,
        world);

    const std::size_t recv_elems = total_elems / world;
    const std::size_t expected_recv_bytes = recv_elems * elem_sz;

    TT_FATAL(
        recv_buf.size() == expected_recv_bytes,
        "reduce_scatter: recv size {} != expected {}",
        recv_buf.size(),
        expected_recv_bytes);

    const int recv_count = static_cast<int>(recv_elems);  // per-rank element count
    check_size_fits_int(recv_count);

    // --- fixed call -------------------------------------------------------
    MPI_CHECK(MPI_Reduce_scatter_block(
        send_buf.data(),      // sendbuf
        recv_buf.data(),      // recvbuf
        recv_count,           // elements per rank
        dtype_to_mpi(dtype),  // element datatype
        reduce_to_mpi(op),    // operation (SUM, MAX, …)
        comm_));              // communicator
}

void MPIContext::scan(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const {
    TT_FATAL(
        send_buf.size() == recv_buf.size(), "scan: send size {} != recv size {}", send_buf.size(), recv_buf.size());

    const int elem_sz = static_cast<int>(dtype_size(dtype));
    TT_FATAL(
        send_buf.size() % elem_sz == 0,
        "scan: buffer size {} not multiple of element size {}",
        send_buf.size(),
        elem_sz);

    const int count = static_cast<int>(send_buf.size() / elem_sz);
    check_size_fits_int(count);

    void* send_ptr = (send_buf.data() == recv_buf.data()) ? MPI_IN_PLACE : send_buf.data();

    MPI_CHECK(MPI_Scan(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), comm_));
}
/* ---- communicator management ------------------------------------------ */

ContextPtr MPIContext::duplicate() const {
    MPI_Comm dup = MPI_COMM_NULL;
    MPI_CHECK(MPI_Comm_dup(comm_, &dup));
    return std::make_shared<MPIContext>(dup);
}

ContextPtr MPIContext::split(Color color, Key key) const {
    MPI_Comm split_comm;
    if (*color == SPLIT_COLOR_UNDEFINED) {
        color = Color(MPI_UNDEFINED);
    }
    MPI_CHECK(MPI_Comm_split(comm_, *color, *key, &split_comm));
    return std::make_shared<MPIContext>(split_comm);
}

#if TT_HAS_MPI_COMM_CREATE_FROM_GROUP
// The string tag MPI_Comm_create_from_group gets: the caller's, then a digest of the members' MPI_COMM_WORLD ranks in
// list order. Open MPI names the group after the tag, the group's first member and its size alone, so two groups that
// share those would meet under one name and their creations hang; with the members in the tag, each group's is its own.
static std::string group_string_tag(std::string_view string_tag, MPI_Group group) {
    int size = 0;
    mpi_check(MPI_Group_size(group, &size), "MPI_Group_size");
    std::vector<int> ranks(static_cast<std::size_t>(size));
    std::iota(ranks.begin(), ranks.end(), 0);
    std::vector<int> world_ranks(ranks.size());
    MPI_Group world_group = MPI_GROUP_NULL;
    mpi_check(MPI_Comm_group(MPI_COMM_WORLD, &world_group), "MPI_Comm_group");
    const int rc = MPI_Group_translate_ranks(group, size, ranks.data(), world_group, world_ranks.data());
    MPI_Group_free(&world_group);
    mpi_check(rc, "MPI_Group_translate_ranks");
    std::uint64_t digest = 14695981039346656037ULL;  // FNV-1a over the ranks' bytes
    for (const int world_rank : world_ranks) {
        for (int byte = 0; byte < 4; ++byte) {
            digest ^= (static_cast<std::uint32_t>(world_rank) >> (8 * byte)) & 0xFFU;
            digest *= 1099511628211ULL;
        }
    }
    return fmt::format("{}#{:016x}", string_tag, digest);
}
#endif

ContextPtr MPIContext::make_sub_context(ttsl::Span<int> ranks, std::optional<std::string_view> string_tag) const {
    MPI_Group sub_grp = MPI_GROUP_NULL;
    MPI_Comm sub_comm = MPI_COMM_NULL;
    MPI_CHECK(MPI_Group_incl(group_, static_cast<int>(ranks.size()), ranks.data(), &sub_grp));
    const char* call = "MPI_Comm_create_group";
    int rc = MPI_SUCCESS;
    if (!string_tag) {
        rc = MPI_Comm_create_group(comm_, sub_grp, 0 /*tag*/, &sub_comm);
    } else {
#if TT_HAS_MPI_COMM_CREATE_FROM_GROUP
        // Through the runtime, not comm_ (see create_sub_context in tt-metalium/experimental/distributed_context.hpp).
        call = "MPI_Comm_create_from_group";
        const std::string mpi_tag = group_string_tag(*string_tag, sub_grp);
        rc = MPI_Comm_create_from_group(sub_grp, mpi_tag.c_str(), MPI_INFO_NULL, MPI_ERRORS_RETURN, &sub_comm);
#else
        MPI_Group_free(&sub_grp);
        TT_THROW("MPI_Comm_create_from_group is not in this MPI library");
#endif
    }
    MPI_Group_free(&sub_grp);
    mpi_check(rc, call);
    if (sub_comm == MPI_COMM_NULL) {
        throw MPIDistributedException(rank(), MPI_ERR_GROUP, std::string(call) + " returned empty comm");
    }
    return std::make_shared<MPIContext>(sub_comm);
}

ContextPtr MPIContext::create_sub_context(ttsl::Span<int> ranks) const {
    check_sub_context_ranks(ranks, size(), rank());
    return make_sub_context(ranks, std::nullopt);
}

ContextPtr MPIContext::create_tagged_sub_context(ttsl::Span<int> ranks, std::string_view string_tag) const {
    // The same on every rank of the job, so every listed rank refuses alike, before any message.
    TT_FATAL(
        supports_tagged_sub_context(),
        "create_sub_context with a tag needs MPI_Comm_create_from_group (MPI 4 or Open MPI 5) and a job launched by "
        "mpirun, prterun or tt-run; use create_sub_context(ranks)");
#if TT_HAS_MPI_COMM_CREATE_FROM_GROUP
    // The caller's tag, '#' and 16 hex digits, and the NUL.
    static_assert(
        tt::tt_metal::experimental::DistributedContext::kMaxSubContextTagLength + 18 <= MPI_MAX_STRINGTAG_LEN);
#endif
    return make_sub_context(ranks, string_tag);
}

bool MPIContext::supports_tagged_sub_context() const {
#if TT_HAS_MPI_COMM_CREATE_FROM_GROUP
    // Open MPI constructs the group through the launcher's runtime, which only PRRTE (mpirun, prterun, tt-run) provides
    // and marks with PRTE_LAUNCHED: under srun --mpi=pmix, one member is refused and the others wait forever.
    return std::getenv("PRTE_LAUNCHED") != nullptr;
#else
    return false;
#endif
}

void MPIContext::translate_ranks_to_other_ctx(
    ttsl::Span<int> ranks, const ContextPtr& other_ctx, ttsl::Span<int> translated_ranks) const {
    TT_FATAL(
        ranks.size() == translated_ranks.size(),
        "translate_ranks_to_other_ctx: ranks size {} != translated_ranks size {}",
        ranks.size(),
        translated_ranks.size());
    auto mpi_context = std::dynamic_pointer_cast<MPIContext>(other_ctx);
    TT_FATAL(mpi_context != nullptr, "translate_ranks_to_other_ctx: other_ctx is not a MPIContext");

    MPI_CHECK(MPI_Group_translate_ranks(
        group_, static_cast<int>(ranks.size()), ranks.data(), mpi_context->group(), translated_ranks.data()));
}

void MPIContext::abort(int error_code) const { MPI_Abort(comm_, error_code); }

void MPIContext::revoke_and_shrink() {
#if (!OMPI_HAS_ULFM)
    TT_THROW("revoke_and_shrink() requires MPI ULFM support which is not available in this build");
#else
    int rc = MPIX_Comm_revoke(comm_);
    if (rc != MPI_SUCCESS && rc != MPI_ERR_REVOKED) {  // another rank may have revoked first
        abort(rc);
    }

    MPI_Comm new_comm = MPI_COMM_NULL;
    MPI_Group new_group = MPI_GROUP_NULL;
    MPI_CHECK(MPIX_Comm_shrink(comm_, &new_comm));
    MPI_Comm_group(new_comm, &new_group);

    MPI_Comm_set_errhandler(new_comm, MPI_ERRORS_RETURN);

    // overall probably I don't need MPI_CHECK, we are recovering here. If we cannot recover, we should abort
    // and not throw an exception.
    int new_rank = 0;
    int new_size = 0;
    MPI_Comm_rank(new_comm, &new_rank);
    MPI_Comm_size(new_comm, &new_size);

    // Free the old communicator *after* shrink completes
    MPI_Comm old_comm = this->comm_;

    if (old_comm != MPI_COMM_NULL && old_comm != new_comm) {
        MPI_Comm_free(&old_comm);
        MPI_Group_free(&group_);
    }
    this->comm_ = new_comm;
    this->group_ = new_group;
    this->rank_ = new_rank;
    this->size_ = new_size;
#endif
}

bool MPIContext::is_revoked() {
#if (!OMPI_HAS_ULFM)
    TT_THROW("is_revoked() requires MPI ULFM support which is not available in this build");
#else
    int flag = 0;
    // MPI_Comm_test_inter is safe to call even if the communicator is revoked
    // don't need to check error code
    MPI_Comm_test_inter(comm_, &flag);
    return flag != 0;
#endif
}

std::size_t MPIContext::snoop_incoming_msg_size(Rank source, Tag tag) const {
    int size_bytes = 0;
    MPI_Status status;
    MPI_CHECK(MPI_Probe(*source, *tag, comm_, &status));
    MPI_CHECK(MPI_Get_count(&status, MPI_CHAR, &size_bytes));
    return static_cast<std::size_t>(size_bytes);
}

MPIContext::~MPIContext() {
    if (was_mpi_finalized()) {
        return;  // MPI_Finalize() already called
    }
    // comm_ vs group_: different object types. MPI_COMM_WORLD is predefined at MPI_Init; MPI_Finalize tears
    // down the whole runtime — never MPI_Comm_free(MPI_COMM_WORLD). MPI_Comm_group(comm_, &group_) allocates
    // a separate MPI_Group (same process set as comm_) that we own and must MPI_Group_free — not the comm.
    // group_ is kept for APIs that take MPI_Group (e.g. Group_incl, translate_ranks).
    if (group_ != MPI_GROUP_NULL) {
        MPI_Group_free(&group_);
        group_ = MPI_GROUP_NULL;
    }
    // Omitting Group_free above (or dropping group_ without redesign) leaks one MPI_Group per context — handle
    // growth and possible resource exhaustion in long-lived or many-context workloads.
    // Only Comm_dup / Comm_split / … handles; never MPI_COMM_WORLD or MPI_COMM_NULL.
    if (comm_ != MPI_COMM_WORLD && comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_);
        comm_ = MPI_COMM_NULL;
    }
}
}  // namespace tt::tt_metal::distributed::multihost
