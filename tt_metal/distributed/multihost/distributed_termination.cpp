// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "distributed_termination.hpp"
#include "tt_run/mpi_rank_control.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace tt::tt_metal::distributed::multihost {
namespace {
std::atomic<int> job_rank{-1};
std::once_flag teardown_once;
}  // namespace

// Teardown plan P24: a helper this rank forked (a compile worker, a profiler capture) must not outlive the rank. The
// launcher kills a rank's whole process group on an abort but only reaps the rank on a clean exit, so a helper that
// ignores SIGTERM lived on; tt-run's session sweep found it on the launch host only, and turned the clean job into a
// failure. So the rank ends its own group itself, on the clean exit path and the abort path alike: every process in
// the group this rank leads (PRRTE gives each rank its own) and every descendant gets SIGTERM, a short grace, then
// SIGKILL. Only for a launched rank (g_launched); a plain pytest never runs it. The simulators (TT_METAL_SIMULATOR)
// load in-process, so there is no simulator child to end.
// What this rank left behind: every process in the group it leads (PRRTE gives each rank its own) and every
// descendant (a helper forked through a wrapper that did not join the group, or when the rank itself sits inside a
// wrapper's group). Read from /proc; the rank itself is never in the list.
static std::vector<pid_t> own_leftover_processes() {
    const pid_t self = ::getpid();
    std::vector<std::pair<pid_t, pid_t>> parent_of;  // (pid, ppid)
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/proc", ec)) {
        const std::string name = entry.path().filename().string();
        if (name.empty() || name[0] < '0' || name[0] > '9') {
            continue;
        }
        const pid_t pid = static_cast<pid_t>(std::atoi(name.c_str()));
        std::ifstream stat(entry.path() / "stat");
        std::string line;
        if (!std::getline(stat, line)) {
            continue;
        }
        const auto close_paren = line.rfind(')');  // the comm field may hold spaces; ppid is the 4th field after it
        if (close_paren == std::string::npos) {
            continue;
        }
        std::istringstream rest(line.substr(close_paren + 1));
        char state = 0;
        long ppid = 0;
        if (!(rest >> state >> ppid)) {
            continue;
        }
        parent_of.emplace_back(pid, static_cast<pid_t>(ppid));
    }
    std::vector<pid_t> out;
    auto listed = [&](pid_t pid) { return std::find(out.begin(), out.end(), pid) != out.end(); };
    const pid_t group = ::getpgrp();
    for (const auto& [pid, ppid] : parent_of) {
        if (pid != self && group == self && ::getpgid(pid) == self && !listed(pid)) {
            out.push_back(pid);
        }
    }
    bool grew = true;  // descendants: close the parent chain from this rank down
    while (grew) {
        grew = false;
        for (const auto& [pid, ppid] : parent_of) {
            if (pid != self && !listed(pid) && (ppid == self || listed(ppid))) {
                out.push_back(pid);
                grew = true;
            }
        }
    }
    return out;
}

// TODO(teardown P24, CI): on two CI heads the helper outlived the rank and tt-run's backstop ended it, while both
// P24 rows pass on the sandbox; the log line below is the first diagnostic from a CI rank (run 44219417923).
void cleanup_rank_children() {
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    auto leftovers = own_leftover_processes();
    if (leftovers.empty()) {
        return;
    }
    std::string pids;
    for (const pid_t pid : leftovers) {
        pids += (pids.empty() ? "" : " ") + std::to_string(pid);
        ::kill(pid, SIGTERM);
    }
    std::fprintf(
        stderr,
        "[MPIContext] ending %zu process(es) this rank left behind before it exits (pids %s)\n",
        leftovers.size(),
        pids.c_str());
    for (int i = 0; i < 100; ++i) {  // 2 s grace
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (own_leftover_processes().empty()) {
            break;
        }
    }
    const auto to_kill = own_leftover_processes();
    for (const pid_t pid : to_kill) {
        ::kill(pid, SIGKILL);
    }
    // SIGKILL is asynchronous: leave only once every target is gone from /proc, or is a zombie that is not ours to reap
    // (its own parent will). Without this wait the rank exits while the helper is still being torn down and the
    // launcher's census still sees it (seen in CI). Our own children are reaped on the way.
    const pid_t self = ::getpid();
    for (int i = 0; i < 250; ++i) {  // up to 5 s, normally one or two iterations
        bool pending = false;
        for (const pid_t pid : to_kill) {
            ::waitpid(pid, nullptr, WNOHANG);  // reaps a child of ours that has exited; ECHILD for a grandchild
            std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
            std::string line;
            if (!std::getline(stat, line)) {
                continue;  // gone
            }
            const auto close_paren = line.rfind(')');
            std::istringstream rest(close_paren == std::string::npos ? "" : line.substr(close_paren + 1));
            char state = 0;
            long ppid = 0;
            rest >> state >> ppid;
            if (state == 'Z' && static_cast<pid_t>(ppid) != self) {
                continue;  // exited; its parent reaps it
            }
            pending = true;
        }
        if (!pending) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    while (::waitpid(-1, nullptr, WNOHANG) > 0) {  // reap what was ours, so the launcher counts nothing left
    }
}

void initialize_rank_teardown(int rank) {
    job_rank.store(rank);
    install_termination_handler();
}

void install_termination_handler() {
    if (std::getenv("TT_METAL_SIMULATOR") == nullptr) {
        rank_control::install_stop_handler([] { teardown_rank("SIGTERM"); });
    }
}

void teardown_rank(const std::string& reason) {
    std::call_once(teardown_once, [&] {
        const auto failure = job_stop::rank_failure();
        const int code = failure ? failure->code : 128 + SIGTERM;
        const auto line = "[rank " + std::to_string(job_rank.load()) +
                          "] teardown initiated: " + (failure ? failure->reason : reason) + "; exiting with code " +
                          std::to_string(code) + "\n";
        // Use the cached launcher rank and a direct write. MPI and stdio can be busy on another thread.
        (void)!::write(STDERR_FILENO, line.data(), line.size());
        cleanup_rank_children();
        ::_exit(code);
    });
    std::terminate();  // The teardown owner exits the process inside call_once.
}

}  // namespace tt::tt_metal::distributed::multihost
