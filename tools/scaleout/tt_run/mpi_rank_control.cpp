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
#include <optional>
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

// ---- the stop: one word, set once by a signal, claimed once by whoever unwinds --------------------------------

enum class Stop : int { None, Requested, Claimed };

// sigaction has no user-data pointer: the handler reads these without locking.
std::atomic<Stop> stop_state{Stop::None};
std::atomic<int> stop_signal{SIGTERM};  // the signal a stop names in its teardown line and exit code
std::atomic<bool> stop_seen{false};     // a stop arrived (whether or not somebody claimed it first)
std::atomic<int> self_exit{-1};         // 1: the stop thread may exit a process that claims nothing; -1: unset
std::atomic<unsigned> signals_received{0};
std::atomic<unsigned> signals_polled{0};
std::atomic<int> wake_fd{-1};
std::atomic<pid_t> owner_pid{0};
std::atomic<int> world_rank_for_teardown{-1};  // a stop can arrive before MPI assigns this process a rank
using Action = struct sigaction;
std::atomic<const Action*> previous_term{nullptr}, previous_int{nullptr};
static_assert(
    std::atomic<Stop>::is_always_lock_free && std::atomic<int>::is_always_lock_free &&
    std::atomic<pid_t>::is_always_lock_free && std::atomic<const Action*>::is_always_lock_free);

// The first stop names the signal; a later one (an echo, a notification after a Ctrl-C) does not rename it.
void request_stop(int sig) {
    stop_seen.store(true);
    Stop expected = Stop::None;
    if (stop_state.compare_exchange_strong(expected, Stop::Requested)) {
        stop_signal.store(sig);
    }
}

// The wrapper's pipe and the peer exits read from it. Exit handlers and MPI_Finalize can still read events after
// static destructors have run, so the state is never destroyed.
struct Events {
    std::mutex mutex;
    int fd = -1;
    unsigned lines = 0;  // every line the wrapper wrote before one of its signals
    std::string partial;
    std::vector<rank_control::PeerExit> exits;
};
Events& events() {
    static auto* state = new Events;
    return *state;
}

// After a signal, read what the wrapper wrote before sending it: an exit line is a notification, a stop line or a
// signal with no line is a stop. Nothing is read before the handler rang, so a rank that ignores the signal stays
// where it is.
void poll_signal() {
    const unsigned received = signals_received.load();
    if (received == signals_polled.load()) {
        return;
    }
    auto& state = events();
    std::lock_guard lock(state.mutex);
    bool stop_line = false;
    int stop_sig = stop_signal.load();
    if (state.fd >= 0) {
        char chunk[512];
        for (;;) {
            const auto n = ::read(state.fd, chunk, sizeof(chunk));
            if (n > 0) {
                state.partial.append(chunk, n);
            } else if (n >= 0 || errno != EINTR) {
                break;
            }
        }
        for (auto nl = state.partial.find('\n'); nl != std::string::npos; nl = state.partial.find('\n')) {
            std::istringstream line(state.partial.substr(0, nl));
            state.partial.erase(0, nl + 1);
            std::string word;
            line >> word;
            if (word == "exit") {
                rank_control::PeerExit event{};
                if (line >> event.rank >> event.exit_code >> event.signal && event.rank >= 0) {
                    std::getline(line >> std::ws, event.reason);
                    state.exits.push_back(std::move(event));
                    ++state.lines;
                }
            } else if (word == "stop") {
                int sig = 0;
                stop_sig = line >> sig && sig > 0 ? sig : SIGTERM;
                stop_line = true;
                ++state.lines;
            }
        }
    }
    signals_polled.store(received);
    if (stop_line || received > state.lines) {
        request_stop(stop_sig);
    }
}

void handle_signal(int sig, siginfo_t* info, void* context) {
    const int saved_errno = errno;
    const auto* previous = (sig == SIGINT ? previous_int : previous_term).load();
    if (::getpid() == owner_pid.load()) {
        if (stop_state.load() == Stop::None) {
            stop_signal.store(sig);  // what poll_signal names the stop when the pipe has no stop line
        }
        signals_received.fetch_add(1);
        const uint64_t wake = 1;
        ssize_t n;
        do {
            n = ::write(wake_fd.load(), &wake, sizeof(wake));
        } while (n < 0 && errno == EINTR);
    } else if (!previous || previous->sa_handler == SIG_DFL) {
        // A forked helper has no stop thread and must never wake its parent's.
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

// Installs over the current disposition and chains to it. `only_if_default` leaves a signal somebody else owns
// (CPython's SIGINT) alone.
void install_signal(int sig, std::atomic<const Action*>& previous, bool only_if_default) {
    Action current{};
    if (::sigaction(sig, nullptr, &current) < 0) {
        throw std::system_error(errno, std::generic_category(), "read rank signal handler");
    }
    if ((current.sa_flags & SA_SIGINFO) && current.sa_sigaction == handle_signal) {
        return;
    }
    if (only_if_default && current.sa_handler != SIG_DFL) {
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

void install_signals() {
    install_signal(SIGTERM, previous_term, /*only_if_default=*/false);
    // Ctrl-C reaches a process on its own directly; under a wrapper the launcher turns it into SIGTERM, and a SIGINT
    // sent to one rank by hand keeps killing it, which its wrapper reports.
    if (!job_stop::in_rank_wrapper()) {
        install_signal(SIGINT, previous_int, /*only_if_default=*/true);
    }
}

// The stop thread's one job: a stop that nobody claims within 1 s ends a process that allows it (a wrapper's grace
// can be as short as 2 s).
void stop_thread(int fd) {
    for (;;) {
        uint64_t wake;
        ssize_t n;
        do {
            n = ::read(fd, &wake, sizeof(wake));
        } while (n < 0 && errno == EINTR);
        if (n != sizeof(wake)) {
            return;
        }
        poll_signal();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{1};
        while (stop_state.load() == Stop::Requested) {
            if (self_exit.load() == 1 && std::chrono::steady_clock::now() >= deadline) {
                rank_process::exit_rank_immediately();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

// ---- failures ------------------------------------------------------------------------------------------------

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

// A rank that reports its own failure is already unwinding: the stop its wrapper sends back is treated as claimed.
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
    stop_state.store(Stop::Claimed);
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
        case RuntimeCheckpoint::MPI_FINALIZATION:
            return send_checkpoint(RankReportCode::MPI_FINALIZATION, state, detail, std::nullopt);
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

void rank_control::stop_job(const std::string& reason) {
    record_failure(1, reason, RankReportCode::JOB_STOP_REQUESTED);
}

std::vector<rank_control::PeerExit> rank_control::peer_exits() {
    poll_signal();
    auto& state = events();
    std::lock_guard lock(state.mutex);
    return state.exits;
}

bool rank_control::stop_requested() noexcept {
    poll_signal();
    return stop_state.load() == Stop::Requested;
}

bool rank_control::claim_stop() noexcept {
    poll_signal();
    Stop expected = Stop::Requested;
    return stop_state.compare_exchange_strong(expected, Stop::Claimed);
}

std::string rank_control::PeerExit::describe() const {
    std::ostringstream s;
    if (exit_code == 0 && signal == 0) {
        s << "rank " << rank << " " << (reason.empty() ? "finalizing" : reason);
        return s.str();
    }
    s << "rank " << rank << " exited with code " << exit_code;
    if (signal != 0) {
        s << " (signal " << signal << ")";
    }
    if (!reason.empty()) {
        s << ": " << reason;
    }
    return s.str();
}

bool job_stop::stop_signal_seen() noexcept { return stop_seen.load(); }

bool job_stop::has_local_failure() noexcept { return failed.load(); }

bool job_stop::is_terminating() noexcept { return has_local_failure() || stop_signal_seen(); }

job_stop::RankFailure job_stop::teardown_outcome() {
    auto& state = failure_state();
    std::lock_guard lock(state.mutex);
    if (state.first) {
        return *state.first;
    }
    const int sig = stop_signal.load();
    return RankFailure{128 + sig, sig == SIGINT ? "SIGINT" : "SIGTERM"};
}

namespace rank_process {

void attach(Rank rank, bool self_exit_allowed) {
    static std::mutex attach_mutex;
    std::lock_guard lock(attach_mutex);
    world_rank_for_teardown.store(*rank);
    if (std::getenv("TT_METAL_SIMULATOR") != nullptr) {
        return;  // the simulator owns these signals and exits through its own handler
    }
    if (wake_fd.load() < 0) {
        int unset = -1;
        self_exit.compare_exchange_strong(unset, self_exit_allowed ? 1 : 0);
        const int fd = ::eventfd(0, EFD_CLOEXEC);
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "create rank stop eventfd");
        }
        try {
            std::thread(stop_thread, fd).detach();
        } catch (...) {
            ::close(fd);
            throw;
        }
        if (const int events_fd = inherited_fd("TT_RUN_RANK_EVENTS_FD"); events_fd >= 0) {
            const int flags = ::fcntl(events_fd, F_GETFL);
            if (flags < 0 || ::fcntl(events_fd, F_SETFL, flags | O_NONBLOCK) < 0) {
                throw std::system_error(errno, std::generic_category(), "configure rank event pipe");
            }
            events().fd = events_fd;
        }
        owner_pid.store(::getpid());
        wake_fd.store(fd);
    }
    install_signals();
}

void hold_self_exit() {
    int unset = -1;
    self_exit.compare_exchange_strong(unset, 0);
}

void allow_self_exit() {
    self_exit.store(1);
    if (wake_fd.load() >= 0 && ::getpid() == owner_pid.load()) {
        install_signals();
    }
}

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

// Uncaught after a peer failed (reported by its wrapper or by MPI): the job must stop, so this rank asks for it and
// the exit handlers close the mesh. Uncaught because the job is stopping: leave as stopped. Anything else, a peer that
// never arrived at a timed barrier or left cleanly included: this rank failed.
void report_uncaught_exception(bool launched_multi_rank) {
    std::string what = "unknown exception";
    bool peers_named = false;
    if (auto current = std::current_exception()) {
        try {
            std::rethrow_exception(current);
        } catch (const DistributedException& e) {
            for (const auto& peer : e.peers()) {
                peers_named |= (peer.exit_code != 0 && peer.exit_code != ETIMEDOUT) || peer.signal > 0;
            }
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
    if (peers_named) {
        rank_control::stop_job("uncaught C++ exception: " + what);
        // std::terminate does not unwind the mesh owner. Run the ordinary process exit handlers.
        std::exit(job_stop::teardown_outcome().code);
    }
    if (!job_stop::stop_signal_seen()) {
        rank_control::fail(1, "uncaught C++ exception: " + what);  // a rank that already failed keeps its reason
    }
    exit_rank_immediately();
}

}  // namespace rank_process

}  // namespace tt::tt_metal::distributed::multihost
