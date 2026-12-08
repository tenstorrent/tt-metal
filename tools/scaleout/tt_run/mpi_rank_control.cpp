// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "tt_run/mpi_rank_control.hpp"
#include "tt_run/mpi_rank_report.hpp"

#include <atomic>
#include <cerrno>
#include <charconv>
#include <csignal>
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

}  // namespace

bool rank_control::report_mpi_initialization(CheckpointState state) {
    return send_checkpoint(RankReportCode::MPI_INITIALIZATION, state, {}, std::nullopt);
}

bool rank_control::checkpoint(ApplicationCheckpointId id, CheckpointState state, std::string_view detail) {
    return send_checkpoint(RankReportCode::APPLICATION_CHECKPOINT, state, detail, id);
}

bool job_stop::in_rank_wrapper() { return inherited_fd("TT_RUN_RANK_FD") >= 0; }

bool rank_control::fail(int code, const std::string& reason) {
    auto& state = failure_state();
    std::lock_guard lock(state.mutex);
    if (state.first || job_stop::stop_signal_seen()) {
        return false;
    }
    state.first = job_stop::RankFailure{code != 0 ? code : 1, one_line(reason)};
    failed.store(true);
    if (const int fd = inherited_fd("TT_RUN_RANK_FD"); fd >= 0) {
        // Older wrappers also understand this bounded, single-line failure frame.
        write_rank_line(fd, "failed " + std::to_string(state.first->code) + " " + state.first->reason + "\n");
    }
    return true;
}

bool job_stop::is_terminating() noexcept { return failed.load() || stop_signal_seen(); }

std::optional<job_stop::RankFailure> job_stop::rank_failure() {
    auto& state = failure_state();
    std::lock_guard lock(state.mutex);
    return state.first;
}

namespace {
struct Receiver {
    std::mutex mutex;
    int events_fd = -1;
    std::string partial;
    std::vector<rank_control::PeerExit> events;
    std::atomic<size_t> count{0};
};

// Also available during exit handlers and MPI_Finalize, after static destructors may have run.
Receiver& receiver() {
    static auto* instance = new Receiver;
    return *instance;
}

std::atomic<bool> stopping{false};
std::atomic<bool> notified{false};
std::atomic<int> wake_fd{-1};
std::atomic<pid_t> owner{0};
using Action = struct sigaction;
std::atomic<const Action*> previous_term{nullptr}, previous_usr1{nullptr};
static_assert(
    std::atomic<bool>::is_always_lock_free && std::atomic<int>::is_always_lock_free &&
    std::atomic<pid_t>::is_always_lock_free && std::atomic<const Action*>::is_always_lock_free);

void rank_signal(int sig, siginfo_t* info, void* context) {
    const int saved_errno = errno;
    const auto* previous = (sig == SIGTERM ? previous_term : previous_usr1).load();
    if (::getpid() == owner.load()) {
        if (sig == SIGTERM && !stopping.exchange(true)) {
            const uint64_t wake = 1;
            ssize_t n;
            do {
                n = ::write(wake_fd.load(), &wake, sizeof(wake));
            } while (n < 0 && errno == EINTR);
        } else if (sig == SIGUSR1) {
            notified.store(true);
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

void install(int sig, std::atomic<const Action*>& previous) {
    Action current{};
    if (::sigaction(sig, nullptr, &current) < 0) {
        throw std::system_error(errno, std::generic_category(), "read rank signal handler");
    }
    if ((current.sa_flags & SA_SIGINFO) && current.sa_sigaction == rank_signal) {
        return;
    }
    // A signal on another thread may still be chaining through an earlier installation.
    previous.store(new Action(current));
    Action action{};
    action.sa_sigaction = rank_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    if (::sigaction(sig, &action, nullptr) < 0) {
        throw std::system_error(errno, std::generic_category(), "install rank signal handler");
    }
}

void read_events(Receiver& r) {
    if (!notified.exchange(false)) {
        return;
    }
    char chunk[512];
    for (;;) {
        const auto n = ::read(r.events_fd, chunk, sizeof(chunk));
        if (n > 0) {
            r.partial.append(chunk, n);
        } else if (n >= 0 || errno != EINTR) {
            break;
        }
    }
    for (auto nl = r.partial.find('\n'); nl != std::string::npos; nl = r.partial.find('\n')) {
        std::istringstream line(r.partial.substr(0, nl));
        std::string word;
        rank_control::PeerExit event{};
        if (line >> word >> event.rank >> event.exit_code >> event.signal && word == "exit" && event.rank >= 0) {
            std::getline(line >> std::ws, event.reason);
            r.events.push_back(std::move(event));
        }
        r.partial.erase(0, nl + 1);
    }
    r.count.store(r.events.size());
}
}  // namespace

void rank_control::install_stop_handler(void (*on_stop)()) {
    auto& r = receiver();
    std::lock_guard lock(r.mutex);
    if (wake_fd.load() < 0) {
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
        owner.store(::getpid());
        wake_fd.store(fd);
    }
    install(SIGTERM, previous_term);
    if (const int fd = inherited_fd("TT_RUN_RANK_EVENTS_FD"); fd >= 0) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
            throw std::system_error(errno, std::generic_category(), "configure rank event pipe");
        }
        r.events_fd = fd;
        install(SIGUSR1, previous_usr1);
    }
}

bool job_stop::stop_signal_seen() noexcept { return stopping.load(); }

namespace rank_control {
std::optional<PeerExit> PeerExitCursor::next() {
    auto& r = receiver();
    if (!notified.load() && next_index_ >= r.count.load()) {
        return std::nullopt;
    }
    std::lock_guard lock(r.mutex);
    read_events(r);
    if (next_index_ >= r.events.size()) {
        return std::nullopt;
    }
    auto event = r.events[next_index_];
    ++next_index_;
    return event;
}

std::vector<PeerExit> peer_exits() {
    auto& r = receiver();
    std::lock_guard lock(r.mutex);
    read_events(r);
    return r.events;
}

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
}  // namespace tt::tt_metal::distributed::multihost
