// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "tt_run/mpi_rank_control.hpp"
#include "tt_run/mpi_rank_report.hpp"

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <string_view>
#include <sys/eventfd.h>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace tt::tt_metal::distributed::multihost {

namespace {

std::string one_line(const std::string& reason) {
    std::string out = reason.substr(0, reason.find("backtrace:"));
    std::string squeezed;
    for (char c : out) {
        if (c == '\n' || c == '\r' || c == '\t') {
            c = ' ';
        }
        if (!(c == ' ' && (squeezed.empty() || squeezed.back() == ' '))) {
            squeezed += c;
        }
    }
    while (!squeezed.empty() && squeezed.back() == ' ') {
        squeezed.pop_back();
    }
    return squeezed.size() > 400 ? squeezed.substr(0, 400) + "..." : squeezed;
}

struct FailureState {
    std::mutex mutex;
    std::optional<job_stop::RankFailure> first;
    bool stop_requested = false;
};
FailureState& failure_state() {
    static auto* state = new FailureState;
    return *state;
}
std::atomic<bool> failed{false};

int inherited_fd(const char* name) {
    const char* value = std::getenv(name);
    if (!value) {
        return -1;
    }
    const std::string_view text(value);
    int fd = -1;
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), fd);
    return ec == std::errc{} && end == text.data() + text.size() ? fd : -1;
}

bool send_checkpoint(
    RankReportCode checkpoint,
    rank_control::CheckpointState state,
    std::string_view detail,
    std::optional<rank_control::ApplicationCheckpointId> id) {
    const int fd = inherited_fd("TT_RUN_RANK_FD");
    if (fd < 0 || !is_rank_checkpoint(checkpoint)) {
        return false;
    }
    RankReport report;
    report.code = checkpoint;
    report.exit_code = 0;
    report.checkpoint_state = state;
    report.checkpoint_id = id;
    report.detail = detail.substr(0, 400);
    return write_rank_line(fd, encode_rank_report(report) + '\n');
}

bool record_failure(int code, const std::string& reason, RankReportCode report_code) {
    auto& state = failure_state();
    std::lock_guard lock(state.mutex);
    const bool request_stop = report_code == RankReportCode::JOB_STOP_REQUESTED;
    if (job_stop::stop_signal_seen() || (request_stop ? state.stop_requested : state.first.has_value())) {
        return false;
    }
    if (!state.first) {
        state.first = job_stop::RankFailure{code != 0 ? code : 1, one_line(reason)};
        failed.store(true);
    }
    state.stop_requested = request_stop;
    if (const int fd = inherited_fd("TT_RUN_RANK_FD"); fd >= 0) {
        if (!request_stop) {
            // Older wrappers understand this bounded single-line failure report.
            write_rank_line(fd, "failed " + std::to_string(state.first->code) + " " + state.first->reason + "\n");
            return true;
        }
        RankReport report;
        report.code = report_code;
        report.exit_code = state.first->code;
        report.message = state.first->reason;
        write_rank_line(fd, encode_rank_report(report) + '\n');
    }
    return true;
}

}  // namespace

bool rank_control::checkpoint(RuntimeCheckpoint milestone, CheckpointState state, std::string_view detail) {
    switch (milestone) {
        case RuntimeCheckpoint::MPI_INITIALIZATION:
            return send_checkpoint(RankReportCode::MPI_INITIALIZATION, state, detail, std::nullopt);
    }
    return false;
}

bool rank_control::checkpoint(ApplicationCheckpointId id, CheckpointState state, std::string_view detail) {
    return send_checkpoint(RankReportCode::APPLICATION_CHECKPOINT, state, detail, id);
}

bool job_stop::in_rank_wrapper() { return inherited_fd("TT_RUN_RANK_FD") >= 0; }

bool rank_control::fail(int code, const std::string& reason) {
    return record_failure(code, reason, RankReportCode::PROGRAM_FAILED);
}

void rank_control::request_job_stop(const std::string& reason) {
    record_failure(1, reason, RankReportCode::JOB_STOP_REQUESTED);
}

bool job_stop::has_local_failure() noexcept { return failed.load(); }

bool job_stop::is_terminating() noexcept { return has_local_failure() || stop_signal_seen(); }

job_stop::RankFailure job_stop::teardown_outcome() {
    auto& state = failure_state();
    std::lock_guard lock(state.mutex);
    return state.first.value_or(RankFailure{128 + SIGTERM, "SIGTERM"});
}

namespace {
class RankSignalReceiver {
public:
    static RankSignalReceiver& instance() {
        // Exit handlers and MPI_Finalize can still read events after static destructors have run.
        static auto* receiver = new RankSignalReceiver;
        return *receiver;
    }

    void install_stop_handler(void (*on_stop)(), bool receive_peer_exits);
    static bool stop_signal_seen() noexcept { return stopping_.load(); }
    std::optional<rank_control::PeerExit> next(size_t& next_index);
    std::vector<rank_control::PeerExit> peer_exits();

private:
    RankSignalReceiver() = default;
    using Action = struct sigaction;
    static void handle_signal(int sig, siginfo_t* info, void* context);
    static void install_signal(int sig, std::atomic<const Action*>& previous);
    void read_events();

    // sigaction has no user-data pointer. The handler can read this state without calling instance() or locking.
    inline static std::atomic<bool> stopping_{false};
    inline static std::atomic<bool> notified_{false};
    inline static std::atomic<int> wake_fd_{-1};
    inline static std::atomic<pid_t> owner_{0};
    inline static std::atomic<const Action*> previous_term_{nullptr}, previous_usr1_{nullptr};
    static_assert(
        std::atomic<bool>::is_always_lock_free && std::atomic<int>::is_always_lock_free &&
        std::atomic<pid_t>::is_always_lock_free && std::atomic<const Action*>::is_always_lock_free);

    std::mutex mutex_;
    int events_fd_ = -1;
    std::string partial_;
    std::vector<rank_control::PeerExit> events_;
    std::atomic<size_t> count_{0};
};

void RankSignalReceiver::handle_signal(int sig, siginfo_t* info, void* context) {
    const int saved_errno = errno;
    const auto* previous = (sig == SIGTERM ? previous_term_ : previous_usr1_).load();
    if (::getpid() == owner_.load()) {
        if (sig == SIGTERM && !stopping_.exchange(true)) {
            const uint64_t wake = 1;
            ssize_t n;
            do {
                n = ::write(wake_fd_.load(), &wake, sizeof(wake));
            } while (n < 0 && errno == EINTR);
        } else if (sig == SIGUSR1) {
            notified_.store(true);
        }
    } else if (!previous || previous->sa_handler == SIG_DFL) {
        // A forked helper has no dispatcher and must never wake its parent's.
        ::signal(sig, SIG_DFL);
        ::raise(sig);
    }
    if (previous && previous->sa_handler != SIG_IGN && previous->sa_handler != SIG_DFL) {
        if (previous->sa_flags & SA_SIGINFO) {
            previous->sa_sigaction(sig, info, context);
        } else {
            previous->sa_handler(sig);
        }
    }
    errno = saved_errno;
}

void RankSignalReceiver::install_signal(int sig, std::atomic<const Action*>& previous) {
    Action current{};
    if (::sigaction(sig, nullptr, &current) < 0) {
        throw std::system_error(errno, std::generic_category(), "read rank signal handler");
    }
    if ((current.sa_flags & SA_SIGINFO) && current.sa_sigaction == handle_signal) {
        return;
    }
    // A signal on another thread may still be chaining through an earlier installation.
    previous.store(new Action(current));
    Action action{};
    action.sa_sigaction = handle_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    if (::sigaction(sig, &action, nullptr) < 0) {
        throw std::system_error(errno, std::generic_category(), "install rank signal handler");
    }
}

void RankSignalReceiver::read_events() {
    if (!notified_.exchange(false)) {
        return;
    }
    char chunk[512];
    for (;;) {
        const auto n = ::read(events_fd_, chunk, sizeof(chunk));
        if (n > 0) {
            partial_.append(chunk, n);
        } else if (n >= 0 || errno != EINTR) {
            break;
        }
    }
    for (auto nl = partial_.find('\n'); nl != std::string::npos; nl = partial_.find('\n')) {
        std::istringstream line(partial_.substr(0, nl));
        std::string word;
        rank_control::PeerExit event{};
        if (line >> word >> event.rank >> event.exit_code >> event.signal && word == "exit" && event.rank >= 0) {
            std::getline(line >> std::ws, event.reason);
            events_.push_back(std::move(event));
        }
        partial_.erase(0, nl + 1);
    }
    count_.store(events_.size());
}

void RankSignalReceiver::install_stop_handler(void (*on_stop)(), bool receive_peer_exits) {
    std::lock_guard lock(mutex_);
    if (wake_fd_.load() < 0) {
        const int fd = ::eventfd(0, EFD_CLOEXEC);
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "create rank stop eventfd");
        }
        try {
            std::thread([fd, on_stop] {
                uint64_t wake;
                ssize_t n;
                do {
                    n = ::read(fd, &wake, sizeof(wake));
                } while (n < 0 && errno == EINTR);
                if (n == sizeof(wake)) {
                    on_stop();
                }
            }).detach();
        } catch (...) {
            ::close(fd);
            throw;
        }
        owner_.store(::getpid());
        wake_fd_.store(fd);
    }
    install_signal(SIGTERM, previous_term_);
    if (!receive_peer_exits) {
        return;
    }
    if (const int fd = inherited_fd("TT_RUN_RANK_EVENTS_FD"); fd >= 0) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
            throw std::system_error(errno, std::generic_category(), "configure rank event pipe");
        }
        events_fd_ = fd;
        install_signal(SIGUSR1, previous_usr1_);
    }
}

std::optional<rank_control::PeerExit> RankSignalReceiver::next(size_t& next_index) {
    if (!notified_.load() && next_index >= count_.load()) {
        return std::nullopt;
    }
    std::lock_guard lock(mutex_);
    read_events();
    if (next_index >= events_.size()) {
        return std::nullopt;
    }
    auto event = events_[next_index];
    ++next_index;
    return event;
}

std::vector<rank_control::PeerExit> RankSignalReceiver::peer_exits() {
    std::lock_guard lock(mutex_);
    read_events();
    return events_;
}

}  // namespace

void rank_control::install_stop_handler(void (*on_stop)(), bool receive_peer_exits) {
    RankSignalReceiver::instance().install_stop_handler(on_stop, receive_peer_exits);
}

bool job_stop::stop_signal_seen() noexcept { return RankSignalReceiver::stop_signal_seen(); }

namespace rank_control {
std::optional<PeerExit> PeerExitCursor::next() { return RankSignalReceiver::instance().next(next_index_); }

std::vector<PeerExit> peer_exits() { return RankSignalReceiver::instance().peer_exits(); }

std::string PeerExit::describe() const {
    std::ostringstream s;
    s << "rank " << rank << " exited with code " << exit_code;
    if (signal != 0) {
        s << " (signal " << signal << ")";
    }
    if (!reason.empty()) {
        s << ": " << reason;
    }
    return s.str();
}
}  // namespace rank_control

namespace rank_process {
namespace {

// STOP can arrive before MPI assigns this process a rank.
std::atomic<int> world_rank_for_teardown{-1};

std::atomic<unsigned> interruptible_waits{0};
std::atomic<StopOwner> stop_owner{StopOwner::Worker};

}  // namespace

std::optional<WaitGuard> track_interruptible_wait(bool can_unwind) {
    static thread_local const bool main_thread = ::gettid() == ::getpid();
    if (!main_thread || !can_unwind) {
        return std::nullopt;
    }
    ++interruptible_waits;
    return WaitGuard([] { --interruptible_waits; });
}

void set_stop_owner(StopOwner owner) { stop_owner.store(owner); }

void set_world_rank(Rank rank) { world_rank_for_teardown.store(*rank); }

void log_teardown_once(const job_stop::RankFailure& outcome) {
    static std::once_flag teardown_once;
    const auto& [code, reason] = outcome;
    std::call_once(teardown_once, [&] {
        const int rank = world_rank_for_teardown.load();
        const auto rank_label = rank < 0 ? std::string("initializing") : std::to_string(rank);
        const auto line = "[rank " + rank_label + "] teardown initiated: " + reason + "; exiting with code " +
                          std::to_string(code) + "\n";
        // MPI and stdio can be busy on another thread.
        (void)!::write(STDERR_FILENO, line.data(), line.size());
    });
}

[[noreturn]] void exit_rank_immediately() {
    const auto outcome = job_stop::teardown_outcome();
    log_teardown_once(outcome);
    ::_exit(outcome.code);
}

static void on_stop() {
    while (interruptible_waits.load() && stop_owner.load() == StopOwner::Worker) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (stop_owner.load() == StopOwner::Worker) {
        exit_rank_immediately();
    }
}

void install_signal_handlers(Signals signals, bool owner_will_handle_stop) {
    static std::mutex install_mutex;
    std::lock_guard lock(install_mutex);
    set_stop_owner(owner_will_handle_stop ? StopOwner::Application : StopOwner::Worker);
    rank_control::install_stop_handler(on_stop, signals == Signals::StopAndNotify);
}

void report_uncaught_exception(bool launched_multi_rank) {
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
    if (!launched_multi_rank) {
        return;
    }
    // A wait the stop abandoned throws too: that rank leaves as stopped, not as a failure. A rank
    // that already failed (a timed-out wait) keeps its first reason.
    if (peer_exited) {
        // The wrapper can echo STOP immediately. Let std::exit finish closing the mesh.
        set_stop_owner(StopOwner::Application);
        rank_control::request_job_stop("uncaught C++ exception: " + what);
    } else if (!job_stop::stop_signal_seen()) {
        rank_control::fail(1, "uncaught C++ exception: " + what);
    }
    if (job_stop::in_rank_wrapper()) {
        if (peer_exited) {
            // std::terminate does not unwind the mesh owner. Run the ordinary process exit handlers.
            std::exit(job_stop::teardown_outcome().code);
        }
        exit_rank_immediately();
    }
}
}  // namespace rank_process

}  // namespace tt::tt_metal::distributed::multihost
