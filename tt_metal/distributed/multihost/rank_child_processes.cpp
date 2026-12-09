// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "rank_process.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace tt::tt_metal::distributed::multihost::rank_process {
// Include the group when this rank leads it and descendants even if they changed groups.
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

void cleanup_children() {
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

}  // namespace tt::tt_metal::distributed::multihost::rank_process
