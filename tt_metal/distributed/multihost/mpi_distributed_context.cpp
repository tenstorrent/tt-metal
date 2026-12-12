// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mpi_distributed_context.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_run/mpi_rank_control.hpp"
#include "dtype_size.hpp"
#include "mpi_wait.hpp"
#include <mpi.h>
#include <mpi-ext.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <csignal>
#include <unistd.h>
#include <limits>
#include <thread>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/cleanup.hpp>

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

using Peer = DistributedException::Peer;

static int g_world_size = 0;
static bool g_launched = false;  // started by a launcher (PRRTE/PMIx, Slurm, PMI)

inline void check_size_fits_int(std::size_t n) {
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        TT_THROW("MPI buffer size > INT_MAX");
    }
}

MPIDistributedException::MPIDistributedException(Rank rank, int mpi_error_code, std::string call) :
    DistributedException(rank, mpi_error_code, std::move(call)) {
    char buf[MPI_MAX_ERROR_STRING] = {0};
    int len = 0;
    MPI_Error_string(mpi_error_code, buf, &len);
    error_string_.assign(buf, len);
    append_message(": " + error_string_);
}

MPIDistributedException::MPIDistributedException(Rank rank, std::vector<Peer> peers, std::string what) :
    DistributedException(rank, peers.empty() ? -1 : peers.front().exit_code, std::move(what), std::move(peers)) {}

MPIDistributedException::MPIDistributedException(Rank rank, std::string what, int code) :
    DistributedException(rank, code, std::move(what)) {}

const std::string& MPIDistributedException::error_string() const noexcept { return error_string_; }

/* -------------------------- MPIRequest ---------------------------------- */

MPIRequest::MPIRequest(MPI_Request req, MPI_Comm comm) : req_(req) {
    MPI_CHECK(MPI_Comm_group(comm, &group_));
    // A peer that leaves after the post may still have delivered its message: the wait begins now, not at the
    // first poll.
    progress_ = std::make_unique<InterruptibleWait>(MPI_COMM_WORLD, "test", std::nullopt, Kind::PointToPoint, group_);
}
MPIRequest::~MPIRequest() {
    if (!was_mpi_finalized()) {
        MPI_Group_free(&group_);
    }
}

Status MPIRequest::wait(OperationTimeout timeout) { return poll(Poll::UntilComplete, timeout).value(); }

std::optional<Status> MPIRequest::test() { return poll(Poll::Once, std::nullopt); }

std::optional<Status> MPIRequest::poll(Poll mode, OperationTimeout timeout) {
    // test() never waits: the observation that MPI reported a peer gone is kept across calls until the wrapper's
    // report or the 2 s pass.
    if (!progress_) {
        progress_ =
            std::make_unique<InterruptibleWait>(MPI_COMM_WORLD, "test", std::nullopt, Kind::PointToPoint, group_);
    }
    MPI_Status status{};
    try {
        if (mode == Poll::UntilComplete) {
            progress_->restart("wait", timeout);
            progress_->wait_for(req_, &status);
        } else {
            if (!progress_->test_once(req_, &status)) {
                return std::nullopt;
            }
        }
    } catch (...) {
        done_ = req_ == MPI_REQUEST_NULL;
        progress_.reset();
        throw;
    }
    progress_.reset();
    done_ = true;
    int count = 0;
    MPI_CHECK(MPI_Get_count(&status, MPI_CHAR, &count));
    return Status{Rank(status.MPI_SOURCE), Tag(status.MPI_TAG), count};
}

void MPIRequest::cancel() {
    if (req_ != MPI_REQUEST_NULL) {
        MPI_CHECK(MPI_Cancel(&req_));
        // A cancelled receive completes locally. Open MPI does not cancel a send: a large one completes only once
        // the peer receives it. The bounded wait returns the buffer, or a missed deadline fails the rank with the
        // buffer intact; freeing the request instead would leave MPI reading storage the caller is about to drop.
        (void)poll(Poll::UntilComplete, buffer_release_timeout);
    }
    progress_.reset();
    done_ = true;
}

bool MPIRequest::active() const { return !done_; }

/* -------------------------- MPIContext ---------------------------------- */

// A failed rank may have peers blocked in collectives. Only the normal exit path can wait in MPI_Finalize.
static void handle_mpi_process_exit(int status, void*) {
    if (g_launched && g_world_size > 1) {
        if (status != 0 && !job_stop::is_terminating()) {
            // A failure of this rank; the close below skips the peer barrier once it is recorded.
            rank_control::fail(status, "exited with code " + std::to_string(status));
        }
        if (job_stop::is_terminating()) {
            const auto outcome = job_stop::teardown_outcome();
            if (status == outcome.code) {
                rank_process::log_teardown_once(outcome);
                return;  // Let the remaining process-exit hooks close local resources.
            }
            rank_process::exit_rank_immediately();
        }
    }
    // Peers waiting on this rank learn that it is leaving: their calls that include it end instead of hanging.
    rank_control::checkpoint(rank_control::RuntimeCheckpoint::MPI_FINALIZATION, rank_control::CheckpointState::ENTERED);
    MPI_Finalize();
    if (job_stop::stop_signal_seen()) {
        rank_process::exit_rank_immediately();
    }
}

// Report uncaught exceptions before exiting so the wrapper can apply the job's peer-exit policy.
[[noreturn]] static void handle_mpi_terminate() {
    int inited = 0;
    int finalized = 0;
    MPI_Initialized(&inited);
    MPI_Finalized(&finalized);
    const bool active_multi_rank = inited != 0 && finalized == 0 && g_world_size > 1;
    rank_process::report_uncaught_exception(active_multi_rank && g_launched);
    if (active_multi_rank) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    std::_Exit(EXIT_FAILURE);
}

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

        // PRRTE/PMIx (mpirun, prterun), Open MPI, Slurm's srun, and the PMI of other launchers.
        const bool launched = std::getenv("PMIX_RANK") != nullptr || std::getenv("OMPI_COMM_WORLD_SIZE") != nullptr ||
                              std::getenv("SLURM_PROCID") != nullptr || std::getenv("PMI_RANK") != nullptr;
        if (!launched) {
            // A forced singleton has no peers. Avoid a shared-memory segment unless the caller chose a transport.
            setenv("OMPI_MCA_btl", "self", /*overwrite=*/0);
        }
        constexpr auto init = rank_control::RuntimeCheckpoint::MPI_INITIALIZATION;
        rank_control::checkpoint(init, rank_control::CheckpointState::ENTERED);
        const int init_rc = MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
        rank_control::checkpoint(init, rank_control::CheckpointState::COMPLETED);
        if (init_rc != MPI_SUCCESS) {
            TT_THROW("MPI_Init_thread failed");
        }
        provided_thread_level = provided;

        g_launched = launched;
        internal::register_mpi_exit_handlers(handle_mpi_process_exit, handle_mpi_terminate);

        // Teardown plan P20: an error with no communicator (a peer's socket closing across hosts) is consulted on
        // MPI_COMM_SELF, which is MPI_ERRORS_ARE_FATAL by default. Make it return so the survivor sees the failure
        // and can close its device, instead of the process aborting under the fatal handler.
        MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN);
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

    int job_world_size = 0;
    int job_rank = 0;
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &job_world_size));
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &job_rank));
    g_world_size = job_world_size;
    // The same steps as SingleHostContext::create: rank control (a stop unwinds a wait, or exits a C++ rank that has
    // nothing to unwind, 1 s later) and the exit handlers.
    rank_process::attach(Rank{job_rank}, /*self_exit=*/true);
    ContextPtr parent = std::make_shared<MPIContext>(MPI_COMM_WORLD)->duplicate();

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
    // own MPIContext through set_current_world() without ever calling create(): the first call is then collective
    // (the context's constructor duplicates the communicator for the timed barrier), so every rank must make it.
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

static int run_leaveable(
    MPI_Comm comm,
    const char* what,
    OperationTimeout timeout,
    const std::function<int(MPI_Comm&)>& call,
    MPI_Comm& out,
    MPI_Group members);

MPIContext::MPIContext(MPI_Comm comm) : comm_(comm) {
    MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN);  // don't abort on error
    // Cache the comm's process group for MPI_Group_incl / MPI_Group_translate_ranks (create_sub_context,
    // translate_ranks_to_other_ctx). Without a stored group those paths would need ad-hoc Comm_group + free
    // at every call. Omitting MPI_Group_free in ~MPIContext leaks one MPI_Group per wrapper instance.
    MPI_CHECK(MPI_Comm_group(comm_, &group_));
    MPI_CHECK(MPI_Comm_rank(comm_, &rank_));
    MPI_CHECK(MPI_Comm_size(comm_, &size_));
    id_ = DistributedContext::generate_unique_id();
    open_barrier_comm();
}

MPIContext::MPIContext(MPI_Comm comm, MPI_Group group) : comm_(comm), group_(group) {
    MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN);  // don't abort on error
    MPI_CHECK(MPI_Comm_rank(comm_, &rank_));
    MPI_CHECK(MPI_Comm_size(comm_, &size_));
    id_ = DistributedContext::generate_unique_id();
    open_barrier_comm();
}

// Duplicates comm_ for the timed barrier's messages. Collective, and every holder of comm_ is here: they have just
// created it together. Polled like split, so a job stop can still end it. A lone rank has nobody to wait for.
void MPIContext::open_barrier_comm() {
    if (comm_ == MPI_COMM_NULL || size_ <= 1) {
        return;
    }
    const MPI_Comm comm = comm_;
    mpi_check(
        run_leaveable(
            comm_,
            "barrier channel",
            std::nullopt,
            [comm](MPI_Comm& out) { return MPI_Comm_dup(comm, &out); },
            barrier_comm_,
            MPI_GROUP_NULL),
        "MPI_Comm_dup");
    MPI_Comm_set_errhandler(barrier_comm_, MPI_ERRORS_RETURN);
}

Rank MPIContext::rank() const { return Rank(rank_); }
Size MPIContext::size() const { return Size(size_); }
bool MPIContext::supports_fault_tolerance() const { return OMPI_HAS_ULFM; }
void MPIContext::barrier(OperationTimeout timeout) const {
    if (timeout) {
        timed_barrier(*timeout);
        return;
    }
    // A new wait on the failed communicator must still report the peer until the caller shrinks it.
    InterruptibleWait wait{comm_, "barrier", timeout, Kind::Barrier};
    wait.check();
    MPI_Request req{};
    wait.posted(MPI_Ibarrier(comm_, &req), "MPI_Ibarrier");
    // MPI_Test clears a completed request. Keep any outstanding barrier for revoke_and_shrink().
    const auto retain_pending = ttsl::make_cleanup([&] {
        if (req != MPI_REQUEST_NULL) {
            std::lock_guard lock(interrupted_barriers_mutex_);
            interrupted_barriers_.push_back(req);
        }
    });
    wait.wait_for(req);
}

// One arrival byte to every peer and one receive from each, on the communicator reserved for it. The barrier is
// complete when every receive is. When the deadline passes first, this rank names the peers it has not heard
// from and stops the job, as any timed call does on its own deadline: the ranks share no clock, so the names are
// this rank's view and a late peer may have seen the barrier complete.
void MPIContext::timed_barrier(std::chrono::duration<double> timeout) const {
    if (barrier_comm_ == MPI_COMM_NULL) {
        return;  // a lone rank
    }
    static constexpr std::byte arrived{0xB1};  // static: a send still pending on leaving is freed with it
    const auto peers = static_cast<std::size_t>(size_ - 1);
    std::vector<std::byte> arrivals(peers);
    std::vector<MPI_Request> requests(2 * peers, MPI_REQUEST_NULL);  // the receives, then the sends
    const auto release = ttsl::make_cleanup([&] {
        for (std::size_t i = 0; i < requests.size(); ++i) {
            if (requests[i] == MPI_REQUEST_NULL) {
                continue;
            }
            if (i < peers) {  // a cancelled receive completes locally
                MPI_Cancel(&requests[i]);
                MPI_Wait(&requests[i], MPI_STATUS_IGNORE);
            } else {
                MPI_Request_free(&requests[i]);
            }
        }
    });
    InterruptibleWait wait{comm_, "barrier", std::nullopt, Kind::Barrier};
    wait.check();
    for (int peer = 0, i = 0; peer < size_; ++peer) {
        if (peer == rank_) {
            continue;
        }
        MPI_CHECK(MPI_Irecv(&arrivals[i], 1, MPI_BYTE, peer, 0, barrier_comm_, &requests[i]));
        MPI_CHECK(MPI_Isend(&arrived, 1, MPI_BYTE, peer, 0, barrier_comm_, &requests[peers + i]));
        ++i;
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(timeout);
    while (!wait.test_all(requests)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            std::vector<Peer> missing;
            std::string who;
            for (int peer = 0, i = 0; peer < size_; ++peer) {
                if (peer == rank_) {
                    continue;
                }
                if (requests[i++] != MPI_REQUEST_NULL) {
                    who += (missing.empty() ? "" : ", ") + std::to_string(peer);
                    missing.push_back(
                        Peer{Rank{peer}, ETIMEDOUT, 0, fmt::format("did not arrive within {} s", timeout.count())});
                }
            }
            const std::string reason = fmt::format(
                "barrier did not complete within {} s: rank{} {} never arrived",
                timeout.count(),
                missing.size() == 1 ? "" : "s",
                who);
            rank_control::fail(1, reason);
            rank_control::stop_job(reason);
            throw MPIDistributedException(rank(), std::move(missing), reason);
        }
        wait.pause();
    }
}

/* ---- point‑to‑point ---------------------------------------------------- */

void MPIContext::send(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    InterruptibleWait wait{comm_, "send", timeout, Kind::PointToPoint};
    MPI_Request req{};
    MPI_CHECK(MPI_Isend(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::ssend(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    InterruptibleWait wait{comm_, "ssend", timeout, Kind::PointToPoint};
    MPI_Request req{};
    MPI_CHECK(MPI_Issend(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::recv(ttsl::Span<std::byte> buf, Rank src, Tag tag, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    InterruptibleWait wait{comm_, "recv", timeout, Kind::PointToPoint};
    MPI_Request req{};
    MPI_CHECK(MPI_Irecv(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *src, *tag, comm_, &req));
    wait.wait_for(req);
}

RequestPtr MPIContext::isend(ttsl::Span<std::byte> buf, Rank dest, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_Request req{};
    MPI_CHECK(MPI_Isend(
        const_cast<std::byte*>(buf.data()), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_, &req));
    return std::make_shared<MPIRequest>(req, comm_);
}

RequestPtr MPIContext::irecv(ttsl::Span<std::byte> buf, Rank src, Tag tag) const {
    check_size_fits_int(buf.size());
    MPI_Request req{};
    MPI_CHECK(MPI_Irecv(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *src, *tag, comm_, &req));
    return std::make_shared<MPIRequest>(req, comm_);
}

/* ---- collectives ------------------------------------------------------- */

void MPIContext::broadcast(ttsl::Span<std::byte> buf, Rank root, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    InterruptibleWait wait{comm_, "broadcast", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Ibcast(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *root, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::all_reduce(
    ttsl::Span<std::byte> send_buf,
    ttsl::Span<std::byte> recv_buf,
    ReduceOp op,
    DType dtype,
    OperationTimeout timeout) const {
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

    InterruptibleWait wait{comm_, "all_reduce", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Iallreduce(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), comm_, &req));
    wait.wait_for(req);
}

void MPIContext::reduce(
    ttsl::Span<std::byte> send_buf,
    ttsl::Span<std::byte> recv_buf,
    ReduceOp op,
    DType dtype,
    Rank root,
    OperationTimeout timeout) const {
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

    InterruptibleWait wait{comm_, "reduce", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(
        MPI_Ireduce(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), *root, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::gather(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, Rank root, OperationTimeout timeout) const {
    const int send_count = static_cast<int>(send_buf.size());
    check_size_fits_int(send_count);

    // Root must have room for 'size()' times the per‑rank payload.
    if (rank() == root) {
        const std::size_t expected = static_cast<std::size_t>(send_count) * (*size());
        TT_FATAL(
            recv_buf.size() == expected, "gather: root recv buffer {} bytes, expected {}", recv_buf.size(), expected);
    }

    InterruptibleWait wait{comm_, "gather", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(
        MPI_Igather(send_buf.data(), send_count, MPI_CHAR, recv_buf.data(), send_count, MPI_CHAR, *root, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::scatter(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, Rank root, OperationTimeout timeout) const {
    const int recv_count = static_cast<int>(recv_buf.size());
    check_size_fits_int(recv_count);

    if (rank() == root) {
        const std::size_t expected = static_cast<std::size_t>(recv_count) * (*size());
        TT_FATAL(
            send_buf.size() == expected, "scatter: root send buffer {} bytes, expected {}", send_buf.size(), expected);
    }

    InterruptibleWait wait{comm_, "scatter", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(
        MPI_Iscatter(send_buf.data(), recv_count, MPI_CHAR, recv_buf.data(), recv_count, MPI_CHAR, *root, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::all_gather(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, OperationTimeout timeout) const {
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

    InterruptibleWait wait{comm_, "all_gather", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Iallgather(send_ptr, send_count, MPI_CHAR, recv_buf.data(), send_count, MPI_CHAR, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::all_to_all(
    ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, OperationTimeout timeout) const {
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

    InterruptibleWait wait{comm_, "all_to_all", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Ialltoall(send_buf.data(), block, MPI_CHAR, recv_buf.data(), block, MPI_CHAR, comm_, &req));
    wait.wait_for(req);
}

void MPIContext::reduce_scatter(
    ttsl::Span<std::byte> send_buf,
    ttsl::Span<std::byte> recv_buf,
    ReduceOp op,
    DType dtype,
    OperationTimeout timeout) const {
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

    InterruptibleWait wait{comm_, "reduce_scatter", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Ireduce_scatter_block(
        send_buf.data(),      // sendbuf
        recv_buf.data(),      // recvbuf
        recv_count,           // elements per rank
        dtype_to_mpi(dtype),  // element datatype
        reduce_to_mpi(op),    // operation (SUM, MAX, …)
        comm_,                // communicator
        &req));
    wait.wait_for(req);
}

void MPIContext::scan(
    ttsl::Span<std::byte> send_buf,
    ttsl::Span<std::byte> recv_buf,
    ReduceOp op,
    DType dtype,
    OperationTimeout timeout) const {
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

    InterruptibleWait wait{comm_, "scan", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Iscan(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), comm_, &req));
    wait.wait_for(req);
}
/* ---- communicator management ------------------------------------------ */

ContextPtr MPIContext::duplicate(OperationTimeout timeout) const {
    MPI_Comm dup = MPI_COMM_NULL;
    InterruptibleWait wait{comm_, "duplicate", timeout, Kind::Collective};
    MPI_Request req{};
    MPI_CHECK(MPI_Comm_idup(comm_, &dup, &req));
    wait.wait_for(req);
    return std::make_shared<MPIContext>(dup);
}

// MPI_Comm_split and MPI_Comm_create_group have no non-blocking form, so a blocking call to either is a wait no
// signal can end: a rank whose peer failed mid-open would sit in it until the force. The call runs on a helper
// thread instead and this thread polls it the way wait_for_request polls a request: the stop flag ends the wait at
// once and the operation timeout ends it with a job stop. The helper thread is then abandoned with its own copy
// of the state; a stopping rank leaves through _exit without finalizing MPI, so it never has to return.
namespace {
struct BlockingCallState {
    std::atomic<bool> done{false};
    int rc = MPI_SUCCESS;
    MPI_Comm out = MPI_COMM_NULL;
};
}  // namespace

static int run_leaveable(
    MPI_Comm comm,
    const char* what,
    OperationTimeout timeout,
    const std::function<int(MPI_Comm&)>& call,
    MPI_Comm& out,
    MPI_Group members = MPI_GROUP_NULL) {
    const bool recovery = members == MPI_GROUP_EMPTY;  // a shrink is already handling the failed peers
    InterruptibleWait wait{comm, what, timeout, Kind::Collective, members};
    int thread_level = MPI_THREAD_SINGLE;
    MPI_Query_thread(&thread_level);
    if (thread_level < MPI_THREAD_MULTIPLE) {
        if (timeout) {
            TT_THROW("MPIContext: a timeout for {} requires MPI_THREAD_MULTIPLE", what);
        }
        return call(out);  // no second thread may call MPI: the plain blocking call, as before
    }
    auto state = std::make_shared<BlockingCallState>();
    std::thread([state, call] {
        state->rc = call(state->out);
        state->done.store(true, std::memory_order_release);
    }).detach();
    for (;;) {
        if (state->done.load(std::memory_order_acquire)) {
            if (!recovery) {
                wait.posted(state->rc, what);
            }
            out = state->out;
            return state->rc;
        }
        wait.check();
        wait.pause();
    }
}

ContextPtr MPIContext::split(Color color, Key key, OperationTimeout timeout) const {
    MPI_Comm split_comm = MPI_COMM_NULL;
    if (*color == SPLIT_COLOR_UNDEFINED) {
        color = Color(MPI_UNDEFINED);
    }
    const MPI_Comm comm = comm_;
    const int c = *color;
    const int k = *key;
    mpi_check(
        run_leaveable(
            comm_,
            "split",
            timeout,
            [comm, c, k](MPI_Comm& out) { return MPI_Comm_split(comm, c, k, &out); },
            split_comm),
        "MPI_Comm_split");
    return std::make_shared<MPIContext>(split_comm);
}

ContextPtr MPIContext::create_sub_context(ttsl::Span<int> ranks, OperationTimeout timeout) const {
    MPI_Group sub_grp = MPI_GROUP_NULL;
    MPI_Comm sub_comm = MPI_COMM_NULL;

    MPI_CHECK(MPI_Group_incl(group_, static_cast<int>(ranks.size()), ranks.data(), &sub_grp));
    const MPI_Comm comm = comm_;
    const MPI_Group grp = sub_grp;
    if (run_leaveable(
            comm_,
            "create_sub_context",
            timeout,
            [comm, grp](MPI_Comm& out) { return MPI_Comm_create_group(comm, grp, 0 /*tag*/, &out); },
            sub_comm) != MPI_SUCCESS) {
        // sub_comm is not valid, we are not in the group
        MPI_Group_free(&sub_grp);
        throw MPIDistributedException(rank(), MPI_ERR_GROUP, "MPI_Comm_create_group failed: not in the group");
    }
    if (sub_comm == MPI_COMM_NULL) {
        // we are not in the group
        MPI_Group_free(&sub_grp);
        throw MPIDistributedException(rank(), MPI_ERR_GROUP, "MPI_Comm_create_group returned empty comm");
    }
    MPI_Group_free(&sub_grp);
    return std::make_shared<MPIContext>(sub_comm);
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

void MPIContext::abort(int error_code) const {
    if (size_ <= 1) {
        // A singleton has no peers to abort. Let its normal exit handlers run.
        std::exit(error_code);
    }
    // Leave as a failed rank: this rank exits with the code and its wrapper ends the job, so the other ranks get
    // SIGTERM and close their devices. MPI_Abort (every rank killed where it stands) only without a wrapper.
    if (g_launched) {
        const std::string reason = "abort(" + std::to_string(error_code) + ")";
        rank_control::fail(error_code, reason);
        if (job_stop::in_rank_wrapper()) {
            rank_control::stop_job(reason);
            rank_process::exit_rank_immediately();
        }
    }
    MPI_Abort(comm_, error_code);
}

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
    const MPI_Comm comm = comm_;
    mpi_check(
        run_leaveable(
            comm,
            "shrink",
            std::nullopt,
            [comm](MPI_Comm& out) { return MPIX_Comm_shrink(comm, &out); },
            new_comm,
            MPI_GROUP_EMPTY),
        "MPIX_Comm_shrink");
    {
        std::lock_guard lock(interrupted_barriers_mutex_);
        for (auto& request : interrupted_barriers_) {
            const int rc = MPI_Wait(&request, MPI_STATUS_IGNORE);
            if (rc != MPI_SUCCESS && !peer_failed_error(rc)) {
                mpi_check(rc, "MPI_Wait on revoked barrier");
            }
        }
        interrupted_barriers_.clear();
    }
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
    // The old barrier communicator still spans the failed rank. The survivors, all here, open one over the
    // shrunken communicator together.
    if (barrier_comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&barrier_comm_);
    }
    open_barrier_comm();
#endif
}

bool MPIContext::is_revoked() {
#if (!OMPI_HAS_ULFM)
    TT_THROW("is_revoked() requires MPI ULFM support which is not available in this build");
#else
    int flag = 0;
    MPI_CHECK(MPIX_Comm_is_revoked(comm_, &flag));
    return flag != 0;
#endif
}

std::size_t MPIContext::snoop_incoming_msg_size(Rank source, Tag tag, OperationTimeout timeout) const {
    int size_bytes = 0;
    MPI_Status status;
    // A polled probe, for the same reason as wait_for_request: a blocking MPI_Probe never returns on a signal.
    InterruptibleWait wait{comm_, "probe", timeout, Kind::Collective};
    for (int found = 0; found == 0;) {
        wait.posted(MPI_Iprobe(*source, *tag, comm_, &found, &status), "MPI_Iprobe");
        if (found == 0) {
            wait.check();
            wait.pause();
        }
    }
    MPI_CHECK(MPI_Get_count(&status, MPI_CHAR, &size_bytes));
    return static_cast<std::size_t>(size_bytes);
}

MPIContext::~MPIContext() {
    if (job_stop::is_terminating() || was_mpi_finalized()) {
        return;  // Collective communicator release is unsafe with an absent peer.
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
    if (barrier_comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&barrier_comm_);
    }
}
}  // namespace tt::tt_metal::distributed::multihost
