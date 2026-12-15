// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Rank program for teardown cases that need another process to observe a fault or job exit.
// Pass --mesh to open a mock MeshDevice around the selected operation.
// Fault settings (PROBE_SCENARIO, PROBE_VICTIM, PROBE_PHASE, PROBE_COLL, PROBE_DELAY_MS,
// PROBE_ON_ERROR, PROBE_SLOW_S, PROBE_MESH_ROWS/COLS, PROBE_FABRIC_RANK, PROBE_PIDDIR),
// with markers ("[probe r=R pid=P t=T] ...") and marker files for the parent harness.
// Arguments: --operation-timeout SECONDS, --open-delay SECONDS (mesh probe's victim rank).
//   scenarios: clean | mesh_open | throw | exit1 | exit0 | exit_nofinalize | abort_n | abort | sigkill | segv | sigint
//              | hang | ignore_sigterm | slow_exit
//   collectives: barrier | barrier_skip | barrier_slow | barrier_dead_peer | recv_dead_peer | send_no_recv
//                | recv_no_send | allgather_skip | split | split_slow | split_peer_throws | recover | sleep
//                | barrier_timeout_recover

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_run/mpi_rank_control.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"

#include <cxxabi.h>

#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

using namespace tt::tt_metal::distributed::multihost;

namespace {
const auto T0 = std::chrono::steady_clock::now();
int g_rank = -1;  // the launch rank until the context exists, then the context's
int g_size = 0;
std::weak_ptr<tt::tt_metal::distributed::MeshDevice> observed_mesh;
std::weak_ptr<tt::tt_metal::distributed::MeshDevice> observed_remote_child;
int g_file_rank = -1;  // the launch rank, for the marker files

struct ProbeOptions {
    OperationTimeout operation_timeout;
    bool open_mesh = false;
    bool open_submeshes = false;
    double open_delay = 0.0;
};

ProbeOptions parse_options(int argc, char** argv) {
    ProbeOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--submeshes") {
            options.open_mesh = true;
            options.open_submeshes = true;
            continue;
        }
        if (option == "--mesh") {
            options.open_mesh = true;
            continue;
        }
        if (option != "--operation-timeout" && option != "--open-delay") {
            throw std::invalid_argument("unknown option " + std::string(option));
        }
        if (i + 1 == argc) {
            throw std::invalid_argument(std::string(option) + " requires seconds");
        }
        const std::string value = argv[++i];
        std::size_t parsed = 0;
        const double seconds = std::stod(value, &parsed);
        if (parsed != value.size() || !std::isfinite(seconds) || seconds < 0) {
            throw std::invalid_argument(std::string(option) + " requires a finite nonnegative duration");
        }
        if (option == "--operation-timeout") {
            options.operation_timeout = std::chrono::duration<double>(seconds);
        } else {
            options.open_delay = seconds;
        }
    }
    return options;
}

std::string env(const char* k, const std::string& d) {
    const char* v = std::getenv(k);
    return (v != nullptr && *v != '\0') ? std::string(v) : d;
}

void mark(const std::string& msg) {
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    std::printf("[probe r=%d pid=%d t=%.3f] %s\n", g_rank, static_cast<int>(::getpid()), t, msg.c_str());
    std::fflush(stdout);
}

void touch(const std::string& name) {
    const std::string d = env("PROBE_PIDDIR", "");
    if (!d.empty()) {
        if (FILE* f = std::fopen((d + "/rank_" + std::to_string(g_file_rank) + "." + name).c_str(), "w")) {
            std::fclose(f);
        }
    }
}

const std::string SCENARIO = env("PROBE_SCENARIO", "clean");
const int VICTIM = std::stoi(env("PROBE_VICTIM", "1"));
const std::string PHASE = env("PROBE_PHASE", "after_open");
const std::string COLL = env("PROBE_COLL", "barrier");
const int DELAY_MS = std::stoi(env("PROBE_DELAY_MS", "300"));
const std::string ON_ERROR = env("PROBE_ON_ERROR", "exit");
const std::string FABRIC_RANK = env("PROBE_FABRIC_RANK", "-1");

bool is_victim() { return VICTIM == -1 || g_rank == VICTIM; }

void sleep_s(double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); }

[[noreturn]] void never_returns() {
    for (;;) {
        sleep_s(3600);
    }
}

void do_fault() {
    sleep_s(DELAY_MS / 1000.0);
    mark("victim acting: " + SCENARIO + " at " + PHASE);
    if (SCENARIO == "throw") {
        throw std::runtime_error("injected failure at " + PHASE);  // uncaught: std::terminate, the TT_FATAL shape
    }
    if (SCENARIO == "exit1") {
        std::exit(1);  // main returning 1, a caught error: on_exit sees the status
    }
    if (SCENARIO == "exit0") {
        std::exit(0);  // a logic bug's early return while the peers still work (P27)
    }
    if (SCENARIO == "exit_nofinalize") {
        ::_exit(1);  // no hook runs
    }
    if (SCENARIO == "abort_n") {
        DistributedContext::get_current_world()->abort(2);
    }
    if (SCENARIO == "abort") {
        std::abort();  // SIGABRT, a core
    }
    if (SCENARIO == "sigkill") {
        ::raise(SIGKILL);
    }
    if (SCENARIO == "sigkill_with_wrapper") {  // the rank and its wrapper die together (a lost node, an OOM sweep)
        ::kill(::getppid(), SIGKILL);
        ::raise(SIGKILL);
    }
    if (SCENARIO == "segv") {
        ::raise(SIGSEGV);
    }
    if (SCENARIO == "sigint") {
        ::raise(SIGINT);  // a user interrupts one pid: the default disposition, 130
        sleep_s(5);
    }
    if (SCENARIO == "hang") {
        mark("hang: sleeping forever outside any context call");
        never_returns();
    }
    if (SCENARIO == "ignore_sigterm") {
        std::signal(SIGTERM, SIG_IGN);  // replaces the context's handler too: nothing reacts
        mark("ignoring SIGTERM");
    }
}

void maybe_fault(const std::string& phase) {
    static const std::vector<std::string> faults = {
        "throw",
        "exit1",
        "exit0",
        "exit_nofinalize",
        "abort_n",
        "abort",
        "sigkill",
        "sigkill_with_wrapper",
        "segv",
        "sigint",
        "hang",
        "ignore_sigterm"};
    for (const auto& f : faults) {
        if (SCENARIO == f && is_victim() && PHASE == phase) {
            do_fault();
        }
    }
}

// One call and what it returned; on error either propagate (the process ends non-zero) or record and go on.
void timed(const std::string& label, const std::function<void()>& fn) {
    const auto t = std::chrono::steady_clock::now();
    mark(label + "_enter");
    auto dt = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    try {
        fn();
        mark(label + "_rc=SUCCESS dt=" + std::to_string(dt()));
    } catch (const std::exception& e) {
        std::string what = e.what();
        what = what.substr(0, what.find('\n')).substr(0, 120);
        int status = 0;
        char* demangled = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
        const std::string type = (status == 0 && demangled != nullptr) ? demangled : typeid(e).name();
        std::free(demangled);
        mark(label + "_rc=" + type + ": " + what + " dt=" + std::to_string(dt()));
        if (ON_ERROR == "exit") {
            throw;
        }
    }
}

void collectives(const DistributedContext& ctx, OperationTimeout timeout) {
    const int rank = g_rank;
    auto barrier = [&] { ctx.barrier(timeout); };
    if (SCENARIO == "ignore_sigterm" && is_victim()) {
        mark("stuck: sleeping 600 s with SIGTERM ignored");
        sleep_s(600);
    }
    if (COLL == "checkpoint") {
        constexpr rank_control::ApplicationCheckpointId weights_loaded{17};
        rank_control::checkpoint(weights_loaded, rank_control::CheckpointState::COMPLETED, "loaded \"weights\"\nready");
    } else if (COLL == "barrier" || COLL == "barrier_without_notify_handler") {
        timed("coll_barrier", barrier);
    } else if (COLL == "disjoint_barriers") {
        auto other = ctx.duplicate();
        timed("coll_barrier", [&] { (rank == 0 ? ctx : *other).barrier(); });
    } else if (COLL == "barrier_skip") {
        if (is_victim()) {
            mark("coll_skip: victim skips the barrier, sleeps 10 s");
            sleep_s(10);
        } else {
            timed("coll_barrier", barrier);
        }
    } else if (COLL == "barrier_slow") {
        if (is_victim()) {
            const double slow = std::stod(env("PROBE_SLOW_S", "4"));
            mark("coll_slow: victim joins the barrier " + std::to_string(slow) + " s late (a slow peer, not a hang)");
            sleep_s(slow);
        }
        timed("coll_barrier", barrier);
    } else if (COLL == "barrier_dead_peer") {
        if (is_victim()) {
            mark("victim acting: sigkill before the peers' barrier");
            ::raise(SIGKILL);
        }
        sleep_s(0.5);
        timed("coll_barrier", barrier);
    } else if (COLL == "recv_dead_peer") {
        if (is_victim()) {
            mark("victim acting: sigkill before the peer's recv");
            ::raise(SIGKILL);
        } else if (rank == 0) {
            sleep_s(0.5);
            std::vector<std::byte> buf(16);
            timed("coll_recv_16B_from_" + std::to_string(VICTIM), [&] {
                ctx.recv(ttsl::Span<std::byte>(buf.data(), buf.size()), Rank{VICTIM}, Tag{7}, timeout);
            });
        }
    } else if (COLL == "send_no_recv") {
        if (is_victim()) {
            std::vector<std::byte> buf(1000000, std::byte{'x'});
            timed("coll_send_1MB_to_0", [&] {
                ctx.send(ttsl::Span<std::byte>(buf.data(), buf.size()), Rank{0}, Tag{7}, timeout);
            });
        } else {
            timed("coll_barrier", [&] { ctx.barrier(); });
        }
    } else if (COLL == "recv_no_send" || COLL == "irecv_no_send") {
        if (rank == 0) {
            std::vector<std::byte> buf(16);
            timed("coll_recv_16B_from_" + std::to_string(VICTIM), [&] {
                const auto bytes = ttsl::Span<std::byte>(buf.data(), buf.size());
                if (COLL == "irecv_no_send") {
                    (void)ctx.irecv(bytes, Rank{VICTIM}, Tag{7})->wait(timeout);
                } else {
                    ctx.recv(bytes, Rank{VICTIM}, Tag{7}, timeout);
                }
            });
        } else if (is_victim()) {
            mark("coll_recv_no_send: victim never sends, waits 10 s, goes to close");
            sleep_s(10);  // so the receiver's timeout fires before this rank's own close barrier does
        }
    } else if (COLL == "allgather_skip") {
        if (is_victim()) {
            mark("coll_skip: victim skips the all_gather, sleeps 30 s");
            sleep_s(30);
        } else {
            int mine = rank;
            std::vector<int> all(static_cast<size_t>(g_size));
            timed("coll_allgather_int", [&] {
                ctx.all_gather(
                    ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(&mine), sizeof mine),
                    ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(all.data()), all.size() * sizeof(int)),
                    timeout);
            });
        }
    } else if (COLL == "poll_lost_peer") {
        // The victim and its wrapper die together. MPI reports the failure but no NOTIFY will arrive.
        std::array<std::byte, 16> buffer{};
        auto request = ctx.irecv(buffer, Rank{VICTIM}, Tag{7});
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        timed("coll_poll_lost_peer", [&] {
            while (true) {
                const auto before = Clock::now();
                try {
                    if (request->test()) {
                        throw std::runtime_error("failed receive reported completion");
                    }
                } catch (...) {
                    if (Clock::now() - before > std::chrono::seconds(1)) {
                        throw std::runtime_error("test() blocked waiting for the wrapper report");
                    }
                    throw;
                }
                if (Clock::now() - before > std::chrono::seconds(1)) {
                    throw std::runtime_error("test() blocked waiting for the wrapper report");
                }
                if (timeout && Clock::now() - started >= std::chrono::seconds(1)) {
                    mark("polled_before_deadline");
                    timed("coll_wait_after_poll", [&] { (void)request->wait(timeout); });
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    } else if (COLL == "recover" || COLL == "recover_receive") {
        if (!is_victim()) {
            if (COLL == "recover_receive") {
                std::array<std::byte, 16> buffer{};
                // Receive from a live rank (self). Only the wrapper event for the third rank can end it.
                auto request = ctx.irecv(buffer, Rank{rank}, Tag{7});
                try {
                    (void)request->wait();
                    throw std::runtime_error("unmatched receive completed");
                } catch (const PeerExitError& error) {
                    if (request->active() || error.peer_rank() != VICTIM) {
                        throw std::runtime_error("peer exit left the receive active or named the wrong peer");
                    }
                    mark("receive_buffer_released");
                }
            } else {
                timed("coll_barrier", barrier);
            }
            // The interrupted wait read this event. A workload reader can still see it exactly once.
            rank_control::PeerExitCursor cursor;
            const auto peer = cursor.next();
            if (!peer || peer->rank != VICTIM || cursor.next()) {
                throw std::runtime_error("unexpected peer-exit history after the barrier");
            }
            try {
                ctx.barrier();
                throw std::runtime_error("barrier on the failed communicator unexpectedly succeeded");
            } catch (const PeerExitError& error) {
                if (*error.rank() != rank || error.peer_rank() != peer->rank || error.error_code() != peer->exit_code) {
                    throw std::runtime_error("PeerExitError did not identify the survivor and the reported peer exit");
                }
                mark("peer_still_failed_before_shrink");
            }
            timed("coll_revoke_and_shrink", [&] { DistributedContext::get_current_world()->revoke_and_shrink(); });
            mark("recover_size=" + std::to_string(*ctx.size()) + " rank=" + std::to_string(*ctx.rank()));
            if (*ctx.rank() > 0) {
                sleep_s(0.5);  // Rank zero must actually wait on the recovered communicator.
            }
            timed("coll_barrier_after_shrink", barrier);
        }
    } else if (COLL == "barrier_timeout_recover") {
        // The victim skips the timed barrier. The ranks that arrived learn its rank from the verdict, form a
        // communicator without it and complete a timed barrier there. Everyone meets again at the untimed close.
        if (is_victim()) {
            mark("coll_skip: victim skips the barrier, sleeps 8 s");
            sleep_s(8);
        } else {
            try {
                ctx.barrier(timeout);
                throw std::runtime_error("the barrier completed without the victim");
            } catch (const BarrierTimeoutError& error) {
                if (*error.rank() != rank || error.missing_ranks() != std::vector<Rank>{Rank{VICTIM}}) {
                    throw std::runtime_error(
                        std::string("BarrierTimeoutError did not name the victim: ") + error.what());
                }
                mark("barrier_timeout_missing=" + std::to_string(VICTIM));
            }
            std::vector<int> survivors;
            for (int r = 0; r < g_size; ++r) {
                if (r != VICTIM) {
                    survivors.push_back(r);
                }
            }
            auto sub = ctx.create_sub_context(ttsl::Span<int>(survivors.data(), survivors.size()), timeout);
            mark("recover_size=" + std::to_string(*sub->size()) + " rank=" + std::to_string(*sub->rank()));
            timed("coll_barrier_after_timeout", [&] { sub->barrier(timeout); });
        }
    } else if (COLL == "sleep") {
        if (!is_victim()) {
            mark("coll_sleep: sleeping 60 s in own code, no collective");
            sleep_s(60);
        }
    } else if (COLL == "split" || COLL == "split_slow" || COLL == "split_peer_throws") {
        if (COLL == "split_peer_throws" && is_victim()) {
            sleep_s(1);
            mark("victim acting: throw while the peers are in split");
            throw std::runtime_error("injected failure while the peers are in split");
        }
        if (COLL == "split_slow" && is_victim()) {
            const double slow = std::stod(env("PROBE_SLOW_S", "4"));
            mark("coll_slow: victim joins the split " + std::to_string(slow) + " s late");
            sleep_s(slow);
        }
        timed("coll_split", [&] { (void)ctx.split(Color{0}, Key{rank}, timeout); });
    }
}
}  // namespace

int main(int argc, char** argv) {
    ProbeOptions options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s: %s\n", argv[0], error.what());
        return 2;
    }
    g_rank = std::stoi(env("TT_RUN_RANK", env("OMPI_COMM_WORLD_RANK", "-1")));
    g_file_rank = g_rank;
    const std::string piddir = env("PROBE_PIDDIR", "");
    if (!piddir.empty()) {
        ::mkdir(piddir.c_str(), 0777);
        if (FILE* f = std::fopen((piddir + "/rank_" + std::to_string(g_file_rank) + ".pid").c_str(), "w")) {
            std::fprintf(f, "%d", static_cast<int>(::getpid()));
            std::fclose(f);
        }
    }
    mark(
        "start scenario=" + SCENARIO + " victim=" + std::to_string(VICTIM) + " phase=" + PHASE + " coll=" + COLL +
        " on_error=" + ON_ERROR + " ppid=" + std::to_string(::getppid()));
    const double sd = std::stod(env("PROBE_START_DELAY_S", "0"));
    if (sd > 0 && g_rank == std::stoi(env("PROBE_START_DELAY_RANK", "1"))) {
        mark("start_delay " + std::to_string(sd) + "s");
        sleep_s(sd);
    }
    mark("import_done");
    touch("import_done");
    maybe_fault("before_init");
    DistributedContext::create(argc, argv);
    if (!options.open_mesh && tt::tt_metal::MetalContext::instance_exists()) {
        throw std::runtime_error("MPI-only startup unexpectedly created a device context");
    }
    const auto& ctx = *DistributedContext::get_current_world();
    g_rank = *ctx.rank();
    g_size = *ctx.size();
    mark("ctx_init rank=" + std::to_string(g_rank) + " size=" + std::to_string(g_size));
    if (COLL == "barrier_without_notify_handler") {
        std::signal(SIGUSR1, SIG_DFL);
    }
    timed("barrier_init", [&] { ctx.barrier(); });
    maybe_fault("after_init");

    // ---- open: the control plane's distributed init (the mesh probe only) ----
    const int rows = std::stoi(env("PROBE_MESH_ROWS", "8"));
    const int cols = std::stoi(env("PROBE_MESH_COLS", options.open_submeshes ? "8" : "4"));
    using namespace tt::tt_metal::distributed;
    std::shared_ptr<MeshDevice> mesh;
    std::vector<std::shared_ptr<MeshDevice>> submeshes;
    const bool fabric_on = options.open_mesh && FABRIC_RANK != "-1" && g_rank == std::stoi(FABRIC_RANK);
    if (options.open_mesh) {
        if (fabric_on) {
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_2D);
            mark("fabric_config_set FABRIC_2D");
        }
        if (is_victim() && options.open_delay > 0) {
            sleep_s(options.open_delay);
        }
        std::thread in_open_fault;
        if ((SCENARIO == "throw" || SCENARIO == "abort" || SCENARIO == "exit_nofinalize") && is_victim() &&
            PHASE == "in_open") {
            in_open_fault = std::thread([] { do_fault(); });  // a throw on this thread is std::terminate too
            in_open_fault.detach();
        }
        // Register before mesh creation so the ordinary MetalContext exit hook runs first (LIFO).
        std::atexit([] {
            if (auto retained = observed_mesh.lock(); retained && retained->impl().is_closed()) {
                mark("retained_mesh_closed_at_exit");
                if (auto child = observed_remote_child.lock(); child && child->impl().is_closed()) {
                    mark("remote_child_and_parent_closed_locally");
                }
            }
        });
        auto t_open = std::chrono::steady_clock::now();
        mark("open_enter shape=" + std::to_string(rows) + "x" + std::to_string(cols));
        touch("open_enter");
        mesh = MeshDevice::create(MeshDeviceConfig(MeshShape(rows, cols)));
        observed_mesh = mesh;
        if (options.open_submeshes) {
            submeshes = mesh->create_submeshes(MeshShape(rows, cols / 2));
            for (const auto& child : submeshes) {
                if (child->is_remote_only()) {
                    observed_remote_child = child;
                }
            }
        }
        mark(
            "open_done dt=" +
            std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_open).count()));
    } else {
        mark("open_enter shape=" + std::to_string(rows) + "x" + std::to_string(cols) + " (no mesh)");
        touch("open_enter");
        mark("open_done dt=0.000");
    }
    timed("barrier_open", [&] { ctx.barrier(); });

    // ---- the collectives section: the fault lands here by default ----
    maybe_fault("after_open");
    touch("coll_ready");
    try {
        collectives(ctx, options.operation_timeout);
    } catch (const std::exception&) {
        if (!job_stop::stop_signal_seen()) {
            throw;
        }
    }

    auto t_close = std::chrono::steady_clock::now();
    mark("close_enter");
    if (mesh) {
        submeshes.clear();
        mesh->close();
        mesh.reset();
        if (fabric_on) {
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
        }
    }
    mark(
        "close_done dt=" +
        std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_close).count()));
    if (job_stop::stop_signal_seen()) {
        return 128 + SIGTERM;
    }
    timed("barrier_close", [&] { ctx.barrier(); });
    if (SCENARIO == "slow_exit" && is_victim()) {
        const double slow = std::stod(env("PROBE_SLOW_S", "8"));
        mark("slow_exit: still working " + std::to_string(slow) + " s after the others finished");
        sleep_s(slow);
    }
    mark("main_exit");
    return 0;
}
