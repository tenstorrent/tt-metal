// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/rank_process.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>

#include "tools/scaleout/tt_run/mpi_rank_control.hpp"

namespace tt::tt_metal::distributed::multihost::rank_process {
namespace {

// STOP can arrive before MPI assigns this process a rank.
std::atomic<int> world_rank_for_teardown{-1};

}  // namespace

void set_world_rank(Rank rank) { world_rank_for_teardown.store(*rank); }

void teardown(ExitMode mode) {
    static std::once_flag teardown_once;
    const auto [code, reason] = job_stop::teardown_outcome();
    std::call_once(teardown_once, [&] {
        const int rank = world_rank_for_teardown.load();
        const auto rank_label = rank < 0 ? std::string("initializing") : std::to_string(rank);
        const auto line = "[rank " + rank_label + "] teardown initiated: " + reason + "; exiting with code " +
                          std::to_string(code) + "\n";
        // MPI and stdio can be busy on another thread.
        (void)!::write(STDERR_FILENO, line.data(), line.size());
    });
    if (mode == ExitMode::ExitImmediately) {
        ::_exit(code);
    }
}

void on_stop() {
    while (interruptible_waits.load() && !owner_handles_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!owner_handles_stop.load()) {
        teardown();
    }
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
        teardown();
    }
}

}  // namespace tt::tt_metal::distributed::multihost::rank_process
