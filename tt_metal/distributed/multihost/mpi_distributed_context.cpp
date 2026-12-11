// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mpi_distributed_context.hpp"
#include "tt_run/mpi_rank_control.hpp"
#include "dtype_size.hpp"
#include <mpi.h>
#include <mpi-ext.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <csignal>
#include <unistd.h>
#include <limits>
#include <numeric>
#include <thread>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <tt_stl/assert.hpp>
#include <tt_stl/cleanup.hpp>

// Use MPIX_ERR_PROC_FAILED as a proxy to detect whether OpenMPI was built with
// ULFM extensions.
#if (defined(OPEN_MPI) && OPEN_MPI && defined(MPIX_ERR_PROC_FAILED))
#define OMPI_HAS_ULFM 1
#else
#define OMPI_HAS_ULFM 0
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

static int g_world_size = 0;
static bool g_launched = false;  // started by a launcher (PRRTE/PMIx)

static std::atomic<unsigned> interruptible_waits{0};
static std::atomic<bool> owner_handles_stop{false};

void MPIContext::install_stop_handler(bool owner_will_unwind) {
    owner_handles_stop = owner_will_unwind;
    int initialized = 0;
    MPI_Initialized(&initialized);
    rank_control::install_stop_handler(
        [] {
            while (interruptible_waits.load() && !owner_handles_stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!owner_handles_stop.load()) {
                rank_process::teardown();
            }
        },
        initialized != 0);
}

enum class WaitRequest { Collective, Barrier, PointToPoint, Completed, Recovery };

class MpiWait {
public:
    using Clock = std::chrono::steady_clock;
    MpiWait(MPI_Comm comm, const char* what, OperationTimeout timeout, MPI_Group group = MPI_GROUP_NULL) :
        comm(comm), what(what), timeout(timeout), request_group(group) {}

    void check(WaitRequest kind = WaitRequest::Collective, MPI_Request* request = nullptr);
    void check_result(int rc, const char* call, WaitRequest kind = WaitRequest::Collective);
    bool test_once(MPI_Request& request, MPI_Status* status, WaitRequest kind);
    void begin_wait(OperationTimeout budget) {
        what = "wait";
        start = Clock::now();
        timeout = budget;
    }
    void wait_for_request(
        MPI_Request& request, WaitRequest kind = WaitRequest::Collective, MPI_Status* status = MPI_STATUS_IGNORE);

    void pause() {
        using namespace std::chrono_literals;
        if (Clock::now() - start < 200us) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(delay);
            delay = std::min(delay * 2, std::chrono::microseconds{1000});
        }
    }

private:
    MPI_Comm comm;
    const char* what;
    OperationTimeout timeout;
    MPI_Group request_group;
    Clock::time_point start = Clock::now();
    std::chrono::microseconds delay{20};
    rank_control::PeerExitCursor peer_exits{};
    std::optional<rank_control::PeerExit> peer;

    enum class Interruption { None, Stopping, PeerExit, Deadline, MissingReport };
    Interruption interruption(WaitRequest kind);
    // MPI may report failure before the wrapper delivers STOP or NOTIFY. Keep the first observation
    // across test() calls, including when MPI_Test has already cleared the native request handle.
    int peer_error = MPI_SUCCESS;
    const char* failed_call = nullptr;
    Clock::time_point wrapper_deadline{};
    void observe_result(int rc, const char* call);
    void read_peer_exit() {
        if (peer) {
            return;
        }
        while (auto event = peer_exits.next()) {
            MPI_Group world, group = request_group;
            MPI_CHECK(MPI_Comm_group(MPI_COMM_WORLD, &world));
            if (group == MPI_GROUP_NULL) {
                MPI_CHECK(MPI_Comm_group(comm, &group));
            }
            int local = MPI_UNDEFINED;
            MPI_CHECK(MPI_Group_translate_ranks(world, 1, &event->rank, group, &local));
            MPI_Group_free(&world);
            if (request_group == MPI_GROUP_NULL) {
                MPI_Group_free(&group);
            }
            if (local != MPI_UNDEFINED) {
                peer = std::move(event);
                return;
            }
        }
    }
};

static bool peer_failed_error(int rc) {
    int error_class = MPI_SUCCESS;
    MPI_Error_class(rc, &error_class);
#if OMPI_HAS_ULFM
    return error_class == MPIX_ERR_PROC_FAILED || error_class == MPIX_ERR_PROC_FAILED_PENDING ||
           error_class == MPIX_ERR_REVOKED;
#else
    return false;
#endif
}

// The world ranks MPI knows have failed on comm ("1, 3"), "" when it cannot say. Acknowledging them first is what
// lets MPIX_Comm_get_failed report them; the ack also stops MPI_ANY_SOURCE receives from failing pending.
static std::string failed_peers(MPI_Comm comm) {
#if OMPI_HAS_ULFM
    int acked = 0;
    MPIX_Comm_ack_failed(comm, std::numeric_limits<int>::max(), &acked);
    MPI_Group failed = MPI_GROUP_NULL;
    if (MPIX_Comm_get_failed(comm, &failed) != MPI_SUCCESS) {
        return "";
    }
    int n = 0;
    MPI_Group_size(failed, &n);
    std::string out;
    if (n > 0) {
        MPI_Group world = MPI_GROUP_NULL;
        MPI_Comm_group(MPI_COMM_WORLD, &world);
        std::vector<int> local(n), ranks(n, MPI_UNDEFINED);
        std::iota(local.begin(), local.end(), 0);
        MPI_Group_translate_ranks(failed, n, local.data(), world, ranks.data());
        for (int i = 0; i < n; ++i) {
            out += (i ? ", " : "") + (ranks[i] == MPI_UNDEFINED ? std::string("?") : std::to_string(ranks[i]));
        }
        MPI_Group_free(&world);
    }
    MPI_Group_free(&failed);
    return out;
#else
    (void)comm;
    return "";
#endif
}

// No wrapper signal came after MPI reported a peer gone: this rank fails on its own, naming the dead peers.
[[noreturn]] static void throw_peer_failed(MPI_Comm comm, int rc, const char* what) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const std::string who = failed_peers(comm);
    MPIDistributedException error(
        Rank{rank},
        rc,
        std::string(what) + " failed" + (who.empty() ? "" : ": world rank(s) " + who + " gone") +
            " and no stop reached this rank within 2 s");
    // The peer's wrapper may also be gone. Its peers cannot all acknowledge an ordinary exit notification.
    rank_control::fail(1, error.what());
    rank_control::request_job_stop(error.what());
    throw error;
}

// After a deadline, peers are already stopping; give MPI bounded time to release its buffer.
static bool completed_after_interrupt(MPI_Request& request, bool wait_for_peers) {
    const auto until = MpiWait::Clock::now() + std::chrono::seconds(2);
    do {
        int done = 0;
        const int rc = MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (request == MPI_REQUEST_NULL || (rc == MPI_SUCCESS && done)) {
            return true;
        }
        if (!wait_for_peers || rc != MPI_SUCCESS) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (MpiWait::Clock::now() < until);
    return false;
}

// Freeing a request handle does not release MPI's use of its buffer. Before returning control to
// the owner, prove completion; if that is impossible, leave the process with its storage intact.
static void finish_interrupted_p2p(MPI_Request& request, bool timeout_reported) {
    if (request == MPI_REQUEST_NULL) {
        return;
    }
    if (MPI_Cancel(&request) == MPI_SUCCESS && completed_after_interrupt(request, timeout_reported)) {
        return;
    }
    rank_control::request_job_stop("unable to complete interrupted MPI point-to-point request");
    rank_process::teardown();
}

MpiWait::Interruption MpiWait::interruption(WaitRequest kind) {
    if (job_stop::is_terminating()) {
        return Interruption::Stopping;
    }
    if (kind == WaitRequest::Recovery) {
        return Interruption::None;  // Shrink is already handling failed peers. Only STOP interrupts it.
    }
    read_peer_exit();
    if (peer) {
        return Interruption::PeerExit;
    }
    const auto now = Clock::now();
    if (timeout && now - start >= *timeout) {
        return Interruption::Deadline;
    }
    if (peer_error != MPI_SUCCESS && now >= wrapper_deadline) {
        return Interruption::MissingReport;
    }
    return Interruption::None;
}

void MpiWait::check(WaitRequest kind, MPI_Request* request) {
    const auto cause = interruption(kind);
    if (cause == Interruption::None) {
        return;
    }
    std::string reason;
    if (cause == Interruption::Deadline) {
        reason = fmt::format("{} did not complete within {} s (a peer is wedged or gone)", what, timeout->count());
        rank_control::fail(1, reason);
        rank_control::request_job_stop(reason);
    }
    if (kind == WaitRequest::Collective && request && *request != MPI_REQUEST_NULL) {
        // MPI cannot cancel a collective. Revoke a timed-out operation's communicator before releasing its buffers.
#if OMPI_HAS_ULFM
        if (cause == Interruption::Deadline && MPIX_Comm_revoke(comm) == MPI_SUCCESS) {
            completed_after_interrupt(*request, true);
        }
#endif
        if (*request != MPI_REQUEST_NULL) {
            rank_control::request_job_stop(std::string("cannot unwind pending MPI collective: ") + what);
            rank_process::teardown();
        }
    }
    if (kind == WaitRequest::PointToPoint) {
        finish_interrupted_p2p(*request, cause == Interruption::Deadline);
    }
    if (job_stop::stop_signal_seen()) {
        if (kind == WaitRequest::Collective) {
            rank_process::teardown();
        }
        if (::gettid() == ::getpid()) {
            owner_handles_stop = true;
        }
    }
    if (cause == Interruption::Deadline) {
        throw std::runtime_error("[MPIContext] " + reason);
    }
    if (job_stop::is_terminating()) {
        throw std::runtime_error(std::string("[MPIContext] ") + what + " abandoned, the job is stopping");
    }
    if (cause == Interruption::PeerExit) {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        throw PeerExitError(
            Rank{rank},
            peer->rank,
            peer->exit_code,
            "[MPIContext] rank " + std::to_string(rank) + ": " + what + " abandoned, " + peer->describe());
    }
    throw_peer_failed(comm, peer_error, failed_call);
}

void MpiWait::observe_result(int rc, const char* call) {
    if (rc == MPI_SUCCESS) {
        return;
    }
    if (!peer_failed_error(rc) || !job_stop::in_rank_wrapper()) {
        mpi_check(rc, call);
    }
    peer_error = rc;
    failed_call = call;
    wrapper_deadline = Clock::now() + std::chrono::seconds(2);
}

// A posting or communicator-creation error has no pending request to poll for a wrapper report.
void MpiWait::check_result(int rc, const char* call, WaitRequest kind) {
    observe_result(rc, call);
    while (peer_error != MPI_SUCCESS) {
        check(kind);
        pause();
    }
}

bool MpiWait::test_once(MPI_Request& req, MPI_Status* status, WaitRequest kind) {
    if (peer_error == MPI_SUCCESS) {
        int done = 0;
        observe_result(MPI_Test(&req, &done, status), "MPI_Test");
        if (done && peer_error == MPI_SUCCESS) {
            if (job_stop::stop_signal_seen()) {
                check(WaitRequest::Completed);
            }
            return true;
        }
    }
    check(kind, &req);
    return false;
}

void MpiWait::wait_for_request(MPI_Request& req, WaitRequest kind, MPI_Status* status) {
    const bool can_unwind = kind != WaitRequest::Collective;
    static thread_local const bool main_thread = ::gettid() == ::getpid();
    const bool owns_stop = can_unwind && main_thread;
    if (owns_stop) {
        ++interruptible_waits;
    }
    const auto release = ttsl::make_cleanup([owns_stop] {
        if (owns_stop) {
            --interruptible_waits;
        }
    });
    while (!test_once(req, status, kind)) {
        pause();
    }
}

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

MPIRequest::MPIRequest(MPI_Request req, MPI_Comm comm) : req_(req) { MPI_CHECK(MPI_Comm_group(comm, &group_)); }
MPIRequest::~MPIRequest() {
    if (!was_mpi_finalized()) {
        MPI_Group_free(&group_);
    }
}

Status MPIRequest::wait(OperationTimeout timeout) { return poll(Poll::UntilComplete, timeout).value(); }

std::optional<Status> MPIRequest::test() { return poll(Poll::Once, std::nullopt); }

std::optional<Status> MPIRequest::poll(Poll mode, OperationTimeout timeout) {
    if (!progress_) {
        progress_ = std::make_unique<MpiWait>(MPI_COMM_WORLD, "test", std::nullopt, group_);
    }
    MPI_Status status{};
    try {
        if (mode == Poll::UntilComplete) {
            progress_->begin_wait(timeout);
            progress_->wait_for_request(req_, WaitRequest::PointToPoint, &status);
        } else if (!progress_->test_once(req_, &status, WaitRequest::PointToPoint)) {
            return std::nullopt;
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
        (void)wait();
    }
    progress_.reset();
    done_ = true;
}

bool MPIRequest::active() const { return !done_; }

/* -------------------------- MPIContext ---------------------------------- */

// A failed rank may have peers blocked in collectives. Only the normal exit path can wait in MPI_Finalize.
static void handle_mpi_process_exit(int status, void*) {
    if (!job_stop::is_terminating()) {
        owner_handles_stop = false;  // A thread inside MPI_Finalize can no longer unwind.
    }
    if (g_launched && g_world_size > 1) {
        if (status != 0 && !job_stop::is_terminating()) {
            const std::string reason = "exited with code " + std::to_string(status);
            rank_control::fail(status, reason);
            rank_process::teardown();
        }
        if (job_stop::is_terminating()) {
            const auto mode = status == job_stop::teardown_outcome().code ? rank_process::ExitMode::FinishExitHandlers
                                                                          : rank_process::ExitMode::ExitImmediately;
            rank_process::teardown(mode);
            return;  // Let the remaining exit handlers run without fencing on a missing peer.
        }
    }
    MPI_Finalize();
    if (job_stop::stop_signal_seen()) {
        rank_process::teardown();
    }
}

// Report uncaught exceptions before exiting so the wrapper can apply the job's peer-exit policy.
[[noreturn]] static void handle_mpi_terminate() {
    std::string what = "unknown exception";
    bool peer_exited = false;
    if (auto current = std::current_exception()) {
        try {
            std::rethrow_exception(current);
        } catch (const PeerExitError& e) {
            peer_exited = true;
            what = e.what();
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
            what = "an exception that is not a std::exception";
        }
    }
    std::fprintf(stderr, "[MPIContext] std::terminate: uncaught exception: %s\n", what.c_str());
    int inited = 0;
    int finalized = 0;
    MPI_Initialized(&inited);
    MPI_Finalized(&finalized);
    if (inited != 0 && finalized == 0 && g_world_size > 1) {
        if (g_launched) {
            // A wait the stop abandoned throws too: that rank leaves as stopped, not as a failure. A rank
            // that already failed (a timed-out wait) keeps its first reason.
            if (peer_exited) {
                // The wrapper can echo STOP immediately. Let std::exit finish closing the mesh.
                owner_handles_stop = true;
                rank_control::request_job_stop("uncaught C++ exception: " + what);
            } else if (!job_stop::stop_signal_seen()) {
                rank_control::fail(1, "uncaught C++ exception: " + what);
            }
            if (job_stop::in_rank_wrapper()) {
                if (peer_exited) {
                    // std::terminate does not unwind the mesh owner. Run the ordinary process exit handlers.
                    std::exit(job_stop::teardown_outcome().code);
                }
                rank_process::teardown();
            }
        }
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

        const bool launched = std::getenv("PMIX_RANK") != nullptr || std::getenv("OMPI_COMM_WORLD_SIZE") != nullptr;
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
        ::on_exit(handle_mpi_process_exit, nullptr);
        std::set_terminate(handle_mpi_terminate);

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
    // Arm STOP before MPI_Init_thread if Open MPI already identifies this as a multi-rank job.
    const char* launch_size = std::getenv("OMPI_COMM_WORLD_SIZE");
    const bool multi_rank_launch = launch_size && std::atoi(launch_size) > 1;
    if (multi_rank_launch) {
        rank_process::install_termination_handler();
    }
    init_env(argc, argv);

    int job_world_size = 0;
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &job_world_size));
    g_world_size = job_world_size;
    if (job_world_size > 1) {
        int job_rank = 0;
        MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &job_rank));
        rank_process::set_world_rank(Rank{job_rank});
        // The workload can now receive peer exits during MPI operations. Before init it can only stop.
        rank_process::install_termination_handler();
    }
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
void MPIContext::barrier(OperationTimeout timeout) const {
    // A new wait on the failed communicator must still report the peer until the caller shrinks it.
    MpiWait wait{comm_, "barrier", timeout};
    wait.check(WaitRequest::Barrier);
    MPI_Request req{};
    const int rc = MPI_Ibarrier(comm_, &req);
    wait.check_result(rc, "MPI_Ibarrier", WaitRequest::Barrier);
    try {
        wait.wait_for_request(req, WaitRequest::Barrier);
    } catch (const PeerExitError&) {
        if (req != MPI_REQUEST_NULL) {
            std::lock_guard lock(interrupted_barriers_mutex_);
            interrupted_barriers_.push_back(req);
        }
        throw;
    }
}

/* ---- point‑to‑point ---------------------------------------------------- */

void MPIContext::send(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    MpiWait wait{comm_, "send", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Isend(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_, &req));
    wait.wait_for_request(req, WaitRequest::PointToPoint);
}

void MPIContext::ssend(ttsl::Span<std::byte> buf, Rank dest, Tag tag, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    MpiWait wait{comm_, "ssend", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Issend(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *dest, *tag, comm_, &req));
    wait.wait_for_request(req, WaitRequest::PointToPoint);
}

void MPIContext::recv(ttsl::Span<std::byte> buf, Rank src, Tag tag, OperationTimeout timeout) const {
    check_size_fits_int(buf.size());
    MpiWait wait{comm_, "recv", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Irecv(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *src, *tag, comm_, &req));
    wait.wait_for_request(req, WaitRequest::PointToPoint);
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
    MpiWait wait{comm_, "broadcast", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Ibcast(buf.data(), static_cast<int>(buf.size()), MPI_CHAR, *root, comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "all_reduce", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Iallreduce(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "reduce", timeout};
    MPI_Request req{};
    MPI_CHECK(
        MPI_Ireduce(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), *root, comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "gather", timeout};
    MPI_Request req{};
    MPI_CHECK(
        MPI_Igather(send_buf.data(), send_count, MPI_CHAR, recv_buf.data(), send_count, MPI_CHAR, *root, comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "scatter", timeout};
    MPI_Request req{};
    MPI_CHECK(
        MPI_Iscatter(send_buf.data(), recv_count, MPI_CHAR, recv_buf.data(), recv_count, MPI_CHAR, *root, comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "all_gather", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Iallgather(send_ptr, send_count, MPI_CHAR, recv_buf.data(), send_count, MPI_CHAR, comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "all_to_all", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Ialltoall(send_buf.data(), block, MPI_CHAR, recv_buf.data(), block, MPI_CHAR, comm_, &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "reduce_scatter", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Ireduce_scatter_block(
        send_buf.data(),      // sendbuf
        recv_buf.data(),      // recvbuf
        recv_count,           // elements per rank
        dtype_to_mpi(dtype),  // element datatype
        reduce_to_mpi(op),    // operation (SUM, MAX, …)
        comm_,                // communicator
        &req));
    wait.wait_for_request(req);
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

    MpiWait wait{comm_, "scan", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Iscan(send_ptr, recv_buf.data(), count, dtype_to_mpi(dtype), reduce_to_mpi(op), comm_, &req));
    wait.wait_for_request(req);
}
/* ---- communicator management ------------------------------------------ */

ContextPtr MPIContext::duplicate(OperationTimeout timeout) const {
    MPI_Comm dup = MPI_COMM_NULL;
    MpiWait wait{comm_, "duplicate", timeout};
    MPI_Request req{};
    MPI_CHECK(MPI_Comm_idup(comm_, &dup, &req));
    wait.wait_for_request(req);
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
    WaitRequest kind = WaitRequest::Collective) {
    MpiWait wait{comm, what, timeout};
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
            if (state->rc != MPI_SUCCESS && kind != WaitRequest::Recovery) {
                wait.check_result(state->rc, what);
            }
            out = state->out;
            return state->rc;
        }
        wait.check(kind);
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
            rank_control::request_job_stop(reason);
            rank_process::teardown();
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
            WaitRequest::Recovery),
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
    MpiWait wait{comm_, "probe", timeout};
    for (int found = 0; found == 0;) {
        wait.check_result(MPI_Iprobe(*source, *tag, comm_, &found, &status), "MPI_Iprobe");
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
}
}  // namespace tt::tt_metal::distributed::multihost
