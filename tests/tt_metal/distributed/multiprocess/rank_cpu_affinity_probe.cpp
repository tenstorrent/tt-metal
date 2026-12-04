// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A rank program for tests/ttnn/distributed/test_rank_cpu_affinity.py, launched through tt-run. It prints one line:
// the CPUs this process may run on, whether threads it starts may run on the same CPUs, and the CPUs those threads
// actually ran on while they kept busy.

#include <sched.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string cpu_list(const cpu_set_t& cpus) {
    std::string out;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &cpus)) {
            continue;
        }
        int last = cpu;
        while (last + 1 < CPU_SETSIZE && CPU_ISSET(last + 1, &cpus)) {
            ++last;
        }
        out += (out.empty() ? "" : ",") + std::to_string(cpu) + (last > cpu ? "-" + std::to_string(last) : "");
        cpu = last;
    }
    return out;
}

}  // namespace

int main() {
    cpu_set_t process;
    sched_getaffinity(0, sizeof(process), &process);

    constexpr int kThreads = 4;
    constexpr auto kBusyFor = std::chrono::milliseconds(200);
    std::mutex mutex;
    cpu_set_t ran_on;
    CPU_ZERO(&ran_on);
    bool threads_inherit = true;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&] {
            cpu_set_t allowed;
            sched_getaffinity(0, sizeof(allowed), &allowed);
            cpu_set_t seen;
            CPU_ZERO(&seen);
            const auto end = std::chrono::steady_clock::now() + kBusyFor;
            while (std::chrono::steady_clock::now() < end) {
                CPU_SET(sched_getcpu(), &seen);
            }
            std::lock_guard lock(mutex);
            threads_inherit = threads_inherit && CPU_EQUAL(&allowed, &process);
            CPU_OR(&ran_on, &ran_on, &seen);
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    const char* rank = std::getenv("OMPI_COMM_WORLD_RANK");
    std::printf(
        "rank-cpu-affinity rank=%s allowed=%s threads=%s ran_on=%s\n",
        rank != nullptr ? rank : "?",
        cpu_list(process).c_str(),
        threads_inherit ? "inherit" : "differ",
        cpu_list(ran_on).c_str());
    return 0;
}
