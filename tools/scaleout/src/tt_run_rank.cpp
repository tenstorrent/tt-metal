// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// tt-run-rank [--stop-grace <s>] -- <program> [args...]
//
// Each wrapper supervises one workload. On failure, it broadcasts the rank's identity and exit status to the
// other wrappers. Each writes the peer-exit record to its child's pipe before signaling SIGUSR1. If the child
// cannot receive the notification, or explicitly requests job shutdown, its wrapper sends SIGTERM job-wide.
// During recovery the failing wrapper holds its exit so PRRTE leaves survivors running. During shutdown the
// stop grace bounds cleanup. The first failed rank supplies the job's exit status.
//
// Launcher guard and signal command: tt_run_guard.cpp.

// Without PMIx the wrapper still passes signals on, stops a rank whose daemon died and prints the stop line, but leaves
// ending the job to the launcher.
#include "tt_run_common.hpp"
#include "tt_run/rank_host_checks.hpp"
#include "tt_run/mpi_rank_report.hpp"
#ifdef TT_RUN_RANK_HAS_PMIX
#include <pmix.h>
#include <pmix_tool.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <glob.h>
#include <pthread.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace tt::tt_metal::distributed::multihost;
using namespace tt::scaleout;

namespace {

constexpr int kDumpBoundTicks = 100;  // 10 s: how long a crash may write its core dump before it is cut short
// Every signal tt-run passes on to the ranks. Caught here so it reaches the program, not this wrapper: SIGALRM would
// kill the wrapper (and its program with it) and SIGTSTP would pause only the wrapper.
constexpr int kForwarded[] = {SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1, SIGUSR2, SIGALRM, SIGTSTP, SIGCONT, SIGWINCH};
volatile sig_atomic_t g_child = -1;       // the program while it runs; -1 once reaped (its pid may be reused)
volatile sig_atomic_t g_stop_signal = 0;  // a stop (SIGTERM, SIGINT, SIGHUP) delivered to the program
volatile sig_atomic_t g_reported = 0;     // this wrapper reported its program's failure
volatile sig_atomic_t g_own_stop = 0;     // the job-wide SIGTERM this wrapper sent, still to come back to it
volatile sig_atomic_t g_daemon_lost = 0;  // the PMIx connection to the daemon dropped

void forward(int signal_number) {
    const int saved_errno = errno;                    // the main loop reads errno right after waitpid
    const pid_t child = static_cast<pid_t>(g_child);  // read once: the main loop may reap the program meanwhile
    if (signal_number == SIGTERM && g_own_stop != 0) {
        g_own_stop = 0;  // this wrapper's own stop of the job, back at it: its program is already failing
    } else if (signal_number != SIGTERM || g_stop_signal == 0) {  // a second SIGTERM is the same stop again
        if (signal_number == SIGTERM || signal_number == SIGINT || signal_number == SIGHUP) {
            g_stop_signal = signal_number;
        }
        if (child > 0) {
            ::kill(child, signal_number);
        }
    }
    errno = saved_errno;
}

// After the workload exits, orphaned workers are direct children of this subreaper, even if they
// started a new session. Re-scan as workers exit and their own children are adopted.
void end_orphaned_workers() {
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    const auto term_deadline = Clock::now() + 2s;
    std::set<pid_t> sent_term;
    for (;;) {
        pid_t reaped;
        do {
            reaped = ::waitpid(-1, nullptr, WNOHANG);
            if (reaped > 0) {
                sent_term.erase(reaped);
            }
        } while (reaped > 0 || (reaped < 0 && errno == EINTR));
        if (reaped < 0) {
            if (errno != ECHILD) {
                std::perror("tt-run-rank: waiting for orphaned workers");
            }
            return;
        }

        std::ifstream children("/proc/thread-self/children");
        if (!children) {
            std::fprintf(stderr, "[tt-run-rank] cannot enumerate orphaned workers\n");
            return;
        }
        const auto now = Clock::now();
        for (pid_t pid; children >> pid;) {
            if (now >= term_deadline) {
                ::kill(pid, SIGKILL);
            } else if (sent_term.insert(pid).second) {
                ::kill(pid, SIGTERM);
            }
        }
        if (now >= term_deadline + 5s) {
            std::fprintf(stderr, "[tt-run-rank] timed out reaping orphaned workers\n");
            return;
        }
        ::usleep(20000);
    }
}

// This rank's number: MPI's, else tt-run's own (TT_RUN_RANK, a rank tt-run starts without mpirun), else PMIx's.
const char* rank_name() {
    static const std::string name = [] {
        for (const char* var : {"OMPI_COMM_WORLD_RANK", "TT_RUN_RANK", "PMIX_RANK"}) {
            if (const char* v = std::getenv(var); v != nullptr && *v != '\0') {
                return std::string(v);
            }
        }
        return std::string("?");
    }();
    return name.c_str();
}

// A signal's name without "SIG" (sigabbrev_np needs glibc 2.32).
const char* signal_name(int signal_number) {
    switch (signal_number) {
        case SIGHUP: return "HUP";
        case SIGINT: return "INT";
        case SIGQUIT: return "QUIT";
        case SIGILL: return "ILL";
        case SIGTRAP: return "TRAP";
        case SIGABRT: return "ABRT";
        case SIGBUS: return "BUS";
        case SIGFPE: return "FPE";
        case SIGKILL: return "KILL";
        case SIGUSR1: return "USR1";
        case SIGSEGV: return "SEGV";
        case SIGUSR2: return "USR2";
        case SIGPIPE: return "PIPE";
        case SIGALRM: return "ALRM";
        case SIGTERM: return "TERM";
        case SIGCHLD: return "CHLD";
        case SIGCONT: return "CONT";
        case SIGSTOP: return "STOP";
        case SIGTSTP: return "TSTP";
        case SIGXCPU: return "XCPU";
        case SIGXFSZ: return "XFSZ";
        case SIGSYS: return "SYS";
        default: return "?";
    }
}

// Whether the process is writing a core dump right now (/proc/<pid>/status "CoreDumping: 1").
bool core_dumping(pid_t pid) {
    char path[64];
    std::snprintf(path, sizeof path, "/proc/%d/status", static_cast<int>(pid));
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) {
        return false;
    }
    char line[256];
    bool dumping = false;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, "CoreDumping:", 12) == 0) {
            dumping = std::atoi(line + 12) == 1;
            break;
        }
    }
    std::fclose(f);
    return dumping;
}

// ---- this host's MPI install, as the rank will load it -----------------------------------------------------------
// The Open MPI library this host resolves (dlopen, the same lookup the program's own link will do) and the PMIx library
// this wrapper is running on. The Open MPI version (e.g. 5.0.7rc2) is empty when the host cannot supply it.
std::string host_open_mpi_version() {
    for (const char* name : {"libmpi.so.40", "libmpi.so"}) {
        void* lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) {
            continue;
        }
        // The remote host can load a different MPI build than the one used to compile this wrapper.
        // Open MPI exports its own NUL-terminated version string, including the release suffix.
        const auto* version = static_cast<const char*>(::dlsym(lib, "ompi_version_string"));
        const std::string out = version != nullptr ? version : "";
        ::dlclose(lib);
        if (!out.empty()) {
            return out;
        }
    }
    return "";
}

std::string host_pmix_version() {
#ifdef TT_RUN_RANK_HAS_PMIX
    const char* v = PMIx_Get_version();
    return v != nullptr ? v : "";
#else
    return "";
#endif
}

// One line with this host's versions, and a HARD warning when its Open MPI differs from the launch host's
// (TT_RUN_LAUNCH_MPI, set by tt-run from its own mpirun --version). The job goes on: a mixed install may work, and the
// warning is what names the host when it does not.
void say_versions(const std::string& host) {
    const std::string mpi = host_open_mpi_version();
    const std::string pmix = host_pmix_version();
    if (mpi.empty() && pmix.empty()) {
        return;
    }
    std::fprintf(
        stderr,
        "[rank %s] mpi: Open MPI v%s, PMIx %s (on %s)\n",
        rank_name(),
        mpi.empty() ? "?" : mpi.c_str(),
        pmix.empty() ? "?" : pmix.c_str(),
        host.c_str());
    const char* launch = std::getenv("TT_RUN_LAUNCH_MPI");
    if (launch != nullptr && *launch != '\0' && !mpi.empty() && mpi != launch) {
        std::fprintf(
            stderr,
            "[rank %s] WARNING: this host runs Open MPI v%s but the launch host runs Open MPI v%s: a mixed MPI install "
            "is unsupported and may fail or hang later; the job goes on (on %s)\n",
            rank_name(),
            mpi.c_str(),
            launch,
            host.c_str());
    }
    std::fflush(stderr);
}

// ---- tt-run-rank -- <program>: running one rank -----------------------------------------------------------------
struct Job {
    int me = -1;
    std::string nspace;
    // PMIx event callbacks cannot synchronously call back into PMIx job control.
    std::atomic<bool> stop_requested{false};
    std::atomic<int> first_peer_code{0};
    double grace = kDefaultStopGraceSeconds;  // --stop-grace
    int events_fd = -1;                       // the write end of the program's TT_RUN_RANK_EVENTS_FD
    bool tool = false;                        // connected to the PMIx server as a tool
    bool origin = false;                      // this rank failed first-hand (not a report of a failed peer)
    int reported = 0;                         // the code its stop line gave
    pid_t daemon = -1;                        // the launcher's daemon that started this rank
    std::optional<RankHostChecks> host_checks;
    std::mutex mu;
    std::vector<char> ended;  // the ranks whose program has ended
#ifdef TT_RUN_RANK_HAS_PMIX
    void on_peer(const std::string& what);

private:
    int peer_exit_signal(pid_t child, int rank, int code, int sig, const std::string& reason) const;
#endif
};
Job g_job;

#ifdef TT_RUN_RANK_HAS_PMIX
// Whether the process has a handler for the signal (/proc/<pid>/status SigCgt).
bool catches(pid_t pid, int sig) {
    char path[64];
    std::snprintf(path, sizeof path, "/proc/%d/status", static_cast<int>(pid));
    FILE* f = std::fopen(path, "r");
    unsigned long long caught = 0;
    for (char line[256]; f != nullptr && std::fgets(line, sizeof line, f) != nullptr;) {
        if (std::sscanf(line, "SigCgt: %llx", &caught) == 1) {
            break;
        }
    }
    if (f != nullptr) {
        std::fclose(f);
    }
    return ((caught >> (sig - 1)) & 1ULL) != 0;
}

// Write the exit record before choosing a signal. An undeliverable notification must stop the rank.
int Job::peer_exit_signal(pid_t child, int rank, int code, int sig, const std::string& reason) const {
    const auto line =
        "exit " + std::to_string(rank) + " " + std::to_string(code) + " " + std::to_string(sig) + " " + reason + "\n";
    const bool delivered = events_fd >= 0 && write_rank_line(events_fd, line);
    return delivered && catches(child, SIGUSR1) ? SIGUSR1 : SIGTERM;
}

void Job::on_peer(const std::string& what) {
    if (host_checks && host_checks->on_peer(what)) {
        return;
    }
    char kind[16] = {};
    int rank = -1, code = 0, sig = 0, used = 0;
    if (std::sscanf(what.c_str(), "%15s %d %d %d %n", kind, &rank, &code, &sig, &used) < 3 || rank < 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (std::strcmp(kind, "ended") == 0) {
        if (rank < static_cast<int>(ended.size())) {
            ended[rank] = 1;
        }
        return;
    }
    if (std::strcmp(kind, "failed") != 0 || rank == me || code <= 0 || code > 255) {
        return;
    }
    if (first_peer_code.load() == 0) {
        first_peer_code.store(code);
    }
    const pid_t child = static_cast<pid_t>(g_child);
    if (child > 0 && g_stop_signal == 0) {
        const int sig_to_send = peer_exit_signal(child, rank, code, sig, what.substr(static_cast<size_t>(used)));
        if (sig_to_send == SIGTERM) {
            stop_requested.store(true);
            g_stop_signal = SIGTERM;
        }
        ::kill(child, sig_to_send);
    }
}

void receive_peer(const char* payload) {
    const std::string message = payload;
    if (message.starts_with(g_job.nspace + " ")) {
        g_job.on_peer(message.substr(g_job.nspace.size() + 1));
    }
}

void lost_event(
    size_t,
    pmix_status_t,
    const pmix_proc_t*,
    pmix_info_t*,
    size_t,
    pmix_info_t*,
    size_t,
    pmix_event_notification_cbfunc_fn_t done,
    void* cbdata) {
    g_daemon_lost = 1;
    if (done != nullptr) {
        done(PMIX_EVENT_ACTION_COMPLETE, nullptr, 0, nullptr, nullptr, cbdata);
    }
}
#endif

// Connect to the PMIx server that started this rank (its daemon) as a tool, through the server's rendezvous file.
void connect_tool(pid_t daemon) {
#ifdef TT_RUN_RANK_HAS_PMIX
    const char* dir = std::getenv("PMIX_SERVER_TMPDIR");
    const char* host = std::getenv("PMIX_HOSTNAME");
    const char* ns = std::getenv("PMIX_NAMESPACE");
    if (dir == nullptr || host == nullptr || ns == nullptr) {
        return;  // not launched by PMIx (tt-run's offline mode)
    }
    std::string file = std::string(dir) + "/pmix." + host + ".tool." + std::to_string(daemon);
    if (::access(file.c_str(), F_OK) != 0) {
        // Not the daemon's child (a container's init in between, e.g. mpi-docker): PMIX_SERVER_TMPDIR is the daemon's
        // own directory, with its one tool file.
        glob_t found{};
        const std::string pattern = std::string(dir) + "/pmix." + host + ".tool.[0-9]*";
        if (::glob(pattern.c_str(), 0, nullptr, &found) == 0 && found.gl_pathc == 1) {
            file = found.gl_pathv[0];
        }
        ::globfree(&found);
    }
    const auto uri = read_tool_uri(file);
    g_job.nspace = ns;
    const std::string rank_env = std::getenv("PMIX_RANK") != nullptr ? std::getenv("PMIX_RANK") : "";
    ::unsetenv("PMIX_NAMESPACE");  // a tool, not a second client for the rank
    ::unsetenv("PMIX_RANK");
    char tool_ns[PMIX_MAX_NSLEN + 1];  // unique across hosts (pids repeat across containers)
    std::snprintf(tool_ns, sizeof tool_ns, "tt-run-rank.%s.%s", g_job.nspace.c_str(), rank_name());
    // The PMIx threads started here inherit this mask: the forwarded signals reach the main thread only.
    sigset_t forwarded{};
    sigset_t previous{};
    ::sigemptyset(&forwarded);
    for (const int s : kForwarded) {
        ::sigaddset(&forwarded, s);
    }
    ::pthread_sigmask(SIG_BLOCK, &forwarded, &previous);
    pmix_status_t rc = uri.empty() ? PMIX_ERR_NOT_FOUND : connect_pmix_tool(tool_ns, uri.c_str());
    if (rc == PMIX_SUCCESS) {
        rc = subscribe_rank_events<kPeerPayload, receive_peer>();
        // The daemon is gone when its connection is: the only sign of it in a container, where the parent never
        // changes.
        pmix_status_t lost = PMIX_ERR_LOST_CONNECTION;
        if (rc == PMIX_SUCCESS && PMIx_Register_event_handler(&lost, 1, nullptr, 0, lost_event, nullptr, nullptr) < 0) {
            rc = PMIX_ERROR;
        }
        if (rc != PMIX_SUCCESS) {
            PMIx_tool_finalize();
        }
    }
    ::pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    if (rc != PMIX_SUCCESS) {
        ::setenv("PMIX_NAMESPACE", g_job.nspace.c_str(), 1);  // back to a client, for stop_job
        ::setenv("PMIX_RANK", rank_env.c_str(), 1);
        std::fprintf(
            stderr,
            "[tt-run-rank] rank %s: cannot connect to the PMIx server (%s): the other ranks are not told when it "
            "ends\n",
            rank_name(),
            uri.empty() ? ("no " + file).c_str() : PMIx_Error_string(rc));
        return;
    }
    g_job.tool = true;
#else
    (void)daemon;
    if (std::strcmp(rank_name(), "0") == 0) {
        std::fprintf(
            stderr,
            "[tt-run-rank] built without PMIx: a failed rank is named, but the job is not stopped gracefully and the "
            "other ranks are not told\n");
    }
#endif
}

// Tell every wrapper of the job (this one included) what became of this rank's program; a report rides along for the
// guard ("tt.report", which the other wrappers ignore).
bool tell(const std::string& what, const std::string& report = "") {
#ifdef TT_RUN_RANK_HAS_PMIX
    if (!g_job.tool) {
        return false;
    }
    const std::string payload = g_job.nspace + " " + what;
    pmix_info_t info[2];
    PMIX_INFO_LOAD(&info[0], kPeerPayload, payload.c_str(), PMIX_STRING);
    PMIX_INFO_LOAD(&info[1], kReportPayload, report.c_str(), PMIX_STRING);
    const auto rc =
        PMIx_Notify_event(kPeerEvent, nullptr, PMIX_RANGE_GLOBAL, info, report.empty() ? 1 : 2, nullptr, nullptr);
    PMIX_INFO_DESTRUCT(&info[0]);
    PMIX_INFO_DESTRUCT(&info[1]);
    return rc == PMIX_SUCCESS;
#else
    (void)what;
    (void)report;
    return false;
#endif
}

// SIGTERM to every rank through PRRTE job control: the backstop to the event (a wrapper that missed it), or, without a
// tool connection, the stop itself, sent as the rank's PMIx client once its program is gone.
void send_requested_stop() {
    if (!g_job.stop_requested.load()) {
        return;
    }
#ifdef TT_RUN_RANK_HAS_PMIX
    const bool client = !g_job.tool;
    pmix_proc_t me;
    if (client &&
        (g_child > 0 || std::getenv("PMIX_NAMESPACE") == nullptr || PMIx_Init(&me, nullptr, 0) != PMIX_SUCCESS)) {
        return;  // the launcher ends the job
    }
    g_job.stop_requested.store(false);
    RankReport request;
    request.code = RankReportCode::JOB_STOP_REQUESTED;
    request.rank = g_job.me;
    request.host = host_name();
    request.exit_code = 0;
    request.message = "rank " + std::string(rank_name()) + " requested job-wide STOP";
    (void)write_rank_line(STDERR_FILENO, "[tt-run-rank] report " + encode_rank_report(request) + "\n");
    g_own_stop = 1;
    const auto rc = signal_ranks(SIGTERM, client ? me.nspace : g_job.nspace.c_str());
    if (rc != PMIX_SUCCESS) {
        g_own_stop = 0;
        std::fprintf(stderr, "[tt-run-rank] rank %s: PMIx_Job_control: %s\n", rank_name(), PMIx_Error_string(rc));
    }
    if (client) {
        PMIx_Finalize(nullptr, 0);
    }
#endif
}

// Publish the originating failure once. If publication fails, job control is the fallback.
enum class FailureStage { Workload, Launch };
void report(
    const std::string& how,
    int code,
    int sig,
    pid_t pid,
    FailureStage stage = FailureStage::Workload,
    RankReport what = {}) {
    if (what.code == RankReportCode::NONE) {  // the program's own failure
        what = {sig != 0 ? RankReportCode::PROGRAM_SIGNALED : RankReportCode::PROGRAM_FAILED, host_name(), how};
    }
    what.rank = g_job.me;
    what.exit_code = code;
    what.signal = sig;
    what.message = how;
    const std::string json = encode_rank_report(what);
    g_reported = 1;
    g_job.reported = code;
    g_job.origin = how.find("MPI_ERR_PROC_FAILED") == std::string::npos;  // a dead peer's symptom is not the origin
    const bool published = tell(
        "failed " + std::to_string(g_job.me) + " " + std::to_string(code) + " " + std::to_string(sig) + " " + how,
        json);
    // A launch that could not exec has no complete initial world to recover.
    const bool stop = stage == FailureStage::Launch || !published;
    std::fprintf(
        stderr,
        "[rank %s] %s (on %s, pid %d); %s (exit %d)\n",
        rank_name(),
        how.c_str(),
        host_name().c_str(),
        static_cast<int>(pid),
        stop ? "stopping the job" : "the job goes on",
        code);
    std::fflush(stderr);
    if (stop) {
        g_stop_signal = SIGTERM;
        g_job.stop_requested.store(true);
        send_requested_stop();
    }
}

// A program that failed or was stopped: hold this wrapper's exit until every rank's program has ended, so the launcher
// (which ends the whole job at the first non-zero exit) kills none still running. Bounded by the grace when stopping;
// while peers recover they can run indefinitely. The failed rank leaves first so the launcher reports its code.
void hold() {
    double stopping_for = 0;
    while (g_job.tool && ::getppid() == g_job.daemon) {
        if (g_stop_signal != 0) {
            if (stopping_for >= g_job.grace + 10.0) {
                break;
            }
            stopping_for += 0.1;
        }
        {
            std::lock_guard<std::mutex> lock(g_job.mu);
            if (g_job.me >= 0 && g_job.me < static_cast<int>(g_job.ended.size())) {
                g_job.ended[g_job.me] = 1;
            }
            if (std::find(g_job.ended.begin(), g_job.ended.end(), 0) == g_job.ended.end()) {
                break;
            }
        }
        ::usleep(100000);
    }
    if (!g_job.origin) {
        ::usleep(300000);
    }
}

// Keep each checkpoint in one write. stdio can split even a short JSON line between writes,
// allowing MPI output forwarding to interleave another rank's stderr in the middle of the frame.
void emit_checkpoint(const RankReport& checkpoint, const std::string& prefix = {}) {
    const std::string json = encode_rank_report(checkpoint);
    // Application milestones can arrive in bursts. Use the guard's PMIx report channel so MPI stdout/stderr
    // forwarding cannot splice two events; the guard then delivers the frame to tt-run itself, so the line below
    // is a diagnostic only and carries a prefix tt-run does not decode ("PMIx report"). When submission fails,
    // the ordinary report prefix tells tt-run to relay the frame through guard stdin instead.
    const bool published = checkpoint.code == RankReportCode::APPLICATION_CHECKPOINT && tell("checkpoint", json);
    const std::string line =
        prefix + (published ? "[tt-run-rank] PMIx report " : "[tt-run-rank] report ") + json + "\n";
    if (line.size() > PIPE_BUF) {
        std::fputs("[tt-run-rank] checkpoint exceeds the atomic pipe write limit\n", stderr);
        return;
    }
    (void)write_rank_line(STDERR_FILENO, line);
}

std::optional<RankReport> decode_workload_report(const std::string& line) {
    if (!line.starts_with("failed ")) {
        return decode_rank_report(line);
    }
    int code = 0;
    int used = 0;
    if (std::sscanf(line.c_str(), "failed %d %n", &code, &used) != 1) {
        return std::nullopt;
    }
    RankReport report;
    report.code = RankReportCode::PROGRAM_FAILED;
    report.exit_code = code;
    report.message = line.substr(static_cast<size_t>(used));
    return report;
}

// Workloads report checkpoints and failures on TT_RUN_RANK_FD. Retain the original failure wire format for older ranks.
void read_rank_reports(int fd, std::string& buffer, pid_t child) {
    char chunk[512];
    for (ssize_t n = 0; fd >= 0 && (n = ::read(fd, chunk, sizeof chunk)) > 0;) {
        buffer.append(chunk, static_cast<size_t>(n));
    }
    for (size_t nl = 0; (nl = buffer.find('\n')) != std::string::npos; buffer.erase(0, nl + 1)) {
        if (nl > PIPE_BUF) {
            continue;
        }
        const std::string line = buffer.substr(0, nl);
        if (auto message = decode_workload_report(line)) {
            if (message->code == RankReportCode::JOB_STOP_REQUESTED) {
                if (g_stop_signal == 0) {
                    // The reporting child is already unwinding. Bound its cleanup without interrupting it again.
                    g_stop_signal = SIGTERM;
                    g_job.stop_requested.store(true);
                }
            } else if (message->checkpoint_state && message->code != RankReportCode::PROGRAM_STARTED) {
                // Rank identity comes from the wrapper, never from the workload.
                message->rank = g_job.me;
                message->host = host_name();
                message->exit_code = 0;
                message->signal = 0;
                emit_checkpoint(*message);
            } else if (
                message->code == RankReportCode::PROGRAM_FAILED && g_reported == 0 && message->exit_code > 0 &&
                message->exit_code <= 255) {
                report(message->message.empty() ? "failed" : message->message, message->exit_code, 0, child);
            }
        }
    }
    if (buffer.size() > PIPE_BUF) {
        buffer.clear();
    }
}

// The write end closes on exec or carries one errno on exec failure. A slow exec must
// leave the supervision loop free to notice a stop or the loss of the launcher daemon.
void check_program_start(int& fd, const char* program, pid_t child) {
    int err = 0;
    ssize_t n;
    do {
        n = ::read(fd, &err, sizeof err);
    } while (n < 0 && errno == EINTR);
    if (n < 0 && errno == EAGAIN) {
        return;
    }
    const int read_errno = errno;
    ::close(fd);
    fd = -1;
    if (n == sizeof err) {
        report(std::string("cannot run ") + program + ": " + std::strerror(err), 127, 0, child, FailureStage::Launch);
    } else if (n != 0) {
        report(
            n < 0 ? std::string("cannot read exec status: ") + std::strerror(read_errno) : "incomplete exec status",
            127,
            0,
            child,
            FailureStage::Launch);
    } else if (g_stop_signal == 0) {
        const RankReport started{
            RankReportCode::PROGRAM_STARTED,
            host_name(),
            {},
            g_job.me,
            0,
            0,
            {},
            rank_control::CheckpointState::REACHED};
        emit_checkpoint(
            started,
            "[rank " + std::string(rank_name()) + "] up (on " + started.host + ", pid " + std::to_string(child) + ") ");
        say_versions(host_name());
    }
}

// These descriptors go to the workload across exec. Set up its environment before fork;
// the parent closes its copies before it starts the PMIx tool.
bool export_workload_fd(const char* name, int fd) {
    if (fd < 0) {
        return ::unsetenv(name) == 0;
    }
    return ::fcntl(fd, F_SETFD, 0) == 0 && ::setenv(name, std::to_string(fd).c_str(), 1) == 0;
}

bool startup_interrupted() {
    if (::getppid() != g_job.daemon && g_stop_signal == 0) {
        forward(SIGTERM);
    }
    if (g_stop_signal != 0 || g_reported != 0) {
        return true;
    }
    siginfo_t info{};
    if (::waitid(P_PID, static_cast<pid_t>(g_child), &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid != 0) {
        const int sig = info.si_code == CLD_EXITED ? 0 : info.si_status;
        report(
            "workload process exited while waiting for host checks",
            sig != 0 ? 128 + sig : 1,
            sig,
            info.si_pid,
            FailureStage::Launch);
        return true;
    }
    return false;
}

// Only a successful exchange opens the gate. On rejection, reap the child without
// treating its closed exec-status pipe as a successful exec.
int admit_workload(int gate, pid_t child) {
    const bool passed = g_job.host_checks->passed(
        rank_name(),
        g_job.tool,
        [](const std::string& message) { tell(message); },
        [](const std::string& reason, const RankReport& failure) {
            if (g_reported == 0) {
                report(reason, 1, 0, ::getpid(), FailureStage::Launch, failure);
            }
        },
        startup_interrupted);
    bool released = false;
    if (passed && !startup_interrupted()) {
        ssize_t n;
        do {
            n = ::write(gate, "1", 1);
        } while (n < 0 && errno == EINTR && !startup_interrupted());
        released = n == 1;
        if (!released && !startup_interrupted()) {
            report("cannot release workload after host checks", 127, 0, child, FailureStage::Launch);
        }
    }
    ::close(gate);
    if (released) {
        return 0;
    }
    // A job-control signal may have suspended the child inside the gate. Reap it even then.
    ::kill(child, SIGKILL);
    g_child = -1;
    while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
    }
    send_requested_stop();
    if (g_job.reported != 0) {
        return g_job.reported;
    }
    const int peer = g_job.first_peer_code.load();
    if (peer != 0) {
        return peer;
    }
    return g_stop_signal != 0 ? 128 + g_stop_signal : 1;
}

void disconnect() {
#ifdef TT_RUN_RANK_HAS_PMIX
    if (g_job.tool) {
        PMIx_tool_finalize();
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    bool explicit_grace = false;
    int first = 1;
    for (; first < argc && std::strncmp(argv[first], "--", 2) == 0 && argv[first][2] != '\0'; first += 2) {
        if (std::strcmp(argv[first], "--stop-grace") == 0) {
            explicit_grace = true;
            if (!parse_stop_grace(argv[first + 1], g_job.grace)) {
                return 2;
            }
        } else {
            first = argc;  // an unknown option or value: usage
        }
    }
    if (first < argc && std::strcmp(argv[first], "--") == 0) {
        ++first;
    }
    if (first >= argc) {
        std::fprintf(stderr, "usage: %s [--stop-grace <s>] -- <program> [args...]\n", argv[0]);
        return 2;
    }

    if (!explicit_grace) {
        if (const char* grace = std::getenv("TT_RUN_STOP_GRACE_S")) {
            parse_stop_grace(grace, g_job.grace, "TT_RUN_STOP_GRACE_S");
        }
    }

    ::unsetenv("TT_RUN_STOP_GRACE_S");
    ::signal(SIGCHLD, SIG_DFL);  // inherited as ignored, the kernel would reap the program and hide its status
    ::signal(SIGPIPE, SIG_IGN);  // a dead daemon's pipe must not kill this wrapper before it stops its program
    int status_pipe[2] = {-1, -1};
    int events_pipe[2] = {-1, -1};
    int exec_pipe[2] = {-1, -1};  // the child's errno if its exec fails; closed by a successful exec (O_CLOEXEC)
    if (::pipe2(status_pipe, O_CLOEXEC) != 0) {
        status_pipe[0] = status_pipe[1] = -1;
    }
    if (::pipe2(exec_pipe, O_CLOEXEC | O_NONBLOCK) != 0) {
        std::perror("tt-run-rank: exec status pipe");
        return 127;
    }
    if (::pipe2(events_pipe, O_CLOEXEC) != 0) {
        events_pipe[0] = events_pipe[1] = -1;
    }
    // Held from before the handlers are installed until the child exists, so a signal in between is delivered (and
    // forwarded) once there is a child to forward it to, never dropped.
    sigset_t forwarded{};
    sigset_t previous_mask{};
    ::sigemptyset(&forwarded);
    for (const int s : kForwarded) {
        ::sigaddset(&forwarded, s);
    }
    ::sigprocmask(SIG_BLOCK, &forwarded, &previous_mask);
    struct sigaction action{};
    action.sa_handler = forward;
    ::sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    for (const int s : kForwarded) {
        ::sigaction(s, &action, nullptr);
    }

    const pid_t wrapper = ::getpid();
    const pid_t daemon = ::getppid();  // the launcher's daemon that started this rank
    g_job.me = std::strcmp(rank_name(), "?") == 0 ? -1 : std::atoi(rank_name());
    g_job.daemon = daemon;
    if (const char* n = std::getenv("OMPI_COMM_WORLD_SIZE"); n != nullptr && std::atoi(n) > 0) {
        const auto size = static_cast<size_t>(std::atoi(n));
        g_job.ended.assign(size, 0);
    }
    if (!export_workload_fd("TT_RUN_RANK_FD", status_pipe[1]) ||
        !export_workload_fd("TT_RUN_RANK_EVENTS_FD", events_pipe[0])) {
        std::perror("tt-run-rank: workload descriptors");
        return 127;
    }
    int start_pipe[2] = {-1, -1};
    if (RankHostChecks::required() && ::pipe2(start_pipe, O_CLOEXEC) != 0) {
        std::perror("tt-run-rank: host-check gate");
        return 127;
    }
    if (::prctl(PR_SET_CHILD_SUBREAPER, 1L) < 0) {
        std::perror("tt-run-rank: setting child subreaper");
        return 127;
    }
    const pid_t child = ::fork();
    if (child < 0) {
        std::perror("tt-run-rank: fork");
        ::sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        return 127;
    }
    if (child == 0) {
        for (const int s : kForwarded) {
            ::signal(s, SIG_DFL);
        }
        ::signal(SIGPIPE, SIG_DFL);  // an ignored disposition survives exec
        ::sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        // The launcher kills the process it started, this wrapper, not its child: without this a program the
        // launcher's SIGKILL reached only through the wrapper would outlive the job.
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (::getppid() != wrapper) {
            ::_exit(128 + SIGKILL);  // the wrapper is already gone
        }
        if (start_pipe[0] >= 0) {
            ::close(start_pipe[1]);
            char permit = 0;
            ssize_t n;
            do {
                n = ::read(start_pipe[0], &permit, 1);
            } while (n < 0 && errno == EINTR);
            ::close(start_pipe[0]);
            if (n != 1 || permit != '1') {
                ::_exit(1);  // The parent failed its preflight or closed the gate.
            }
        }
        raise_ucx_memlock_limit();
        ::execvp(argv[first], argv + first);
        const int err = errno;
        if (exec_pipe[1] >= 0) {
            (void)!::write(exec_pipe[1], &err, sizeof err);
        }
        ::_exit(127);
    }
    g_child = child;
    ::unsetenv("TT_RUN_RANK_FD");
    ::unsetenv("TT_RUN_RANK_EVENTS_FD");
    ::sigprocmask(SIG_SETMASK, &previous_mask, nullptr);  // a signal held since startup is forwarded now
    ::close(exec_pipe[1]);
    for (const int fd : {status_pipe[1], events_pipe[0]}) {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    if (status_pipe[0] >= 0) {
        ::fcntl(status_pipe[0], F_SETFL, O_NONBLOCK);
    }
    if (events_pipe[1] >= 0) {
        ::fcntl(events_pipe[1], F_SETFL, O_NONBLOCK);  // a program that never reads them never blocks this wrapper
    }
    g_job.events_fd = events_pipe[1];
    // PMIx starts progress threads and changes the rank environment. Only the supervising
    // parent connects, after forking the still-single-threaded workload with its original environment.
    if (start_pipe[0] >= 0) {
        ::close(start_pipe[0]);
        g_job.host_checks.emplace(g_job.me, g_job.ended.size());
    }
    connect_tool(daemon);
    if (g_job.host_checks) {
        if (const int code = admit_workload(start_pipe[1], child); code != 0) {
            disconnect();
            return code;
        }
    }
    // Wait for the program, reading what it writes on TT_RUN_RANK_FD as it writes it. A crash still writing its core
    // dump is ended after 10 s, at once when the job is stopping. A program still running the stop grace after a stop
    // reached it (or after it reported its own failure) is killed. A program whose daemon is
    // gone is stopped.
    int status = 0;
    bool dump_ended = false;
    bool forced = false;
    int dump_ticks = 0;
    int wait_errno = 0;       // waitpid failed: the program's status is unknown, which is a failure
    int orphaned_ticks = -1;  // 100 ms ticks since the daemon was found gone
    double stop_ticks = -1;   // 100 ms ticks since a stop reached the program
    std::string said;
    for (;;) {
        // Seen ended first, then reaped: no signal is sent to its pid once another process may have it.
        siginfo_t info{};
        const int waited = ::waitid(P_ALL, 0, &info, WEXITED | WNOHANG | WNOWAIT);
        if (waited < 0 && errno != EINTR) {
            wait_errno = errno;
            g_child = -1;
            break;
        }
        if (exec_pipe[0] >= 0) {
            check_program_start(exec_pipe[0], argv[first], child);
        }
        if (waited == 0 && info.si_pid == child) {
            g_child = -1;
            ::waitpid(child, &status, 0);
            break;
        }
        if (waited == 0 && info.si_pid > 0) {
            ::waitpid(info.si_pid, nullptr, WNOHANG);  // an adopted worker exited before the workload
        }
        if (exec_pipe[0] < 0) {
            read_rank_reports(status_pipe[0], said, child);
        }
        send_requested_stop();
        if (orphaned_ticks < 0 && (::getppid() != daemon || g_daemon_lost != 0)) {
            orphaned_ticks = 0;
            std::fprintf(
                stderr,
                "[tt-run-rank] rank %s: the daemon that started it (pid %d) is gone; stopping the rank (SIGTERM)\n",
                rank_name(),
                static_cast<int>(daemon));
            forward(SIGTERM);
        } else if (orphaned_ticks >= 0) {
            ++orphaned_ticks;
            if (orphaned_ticks >= g_job.grace * 10) {  // still there the stop grace later
                ::kill(child, SIGKILL);
            }
        }
        if (!dump_ended && core_dumping(child)) {
            ++dump_ticks;
        }
        if (dump_ticks > 0 && !dump_ended && (g_stop_signal != 0 || dump_ticks >= kDumpBoundTicks)) {
            std::fprintf(
                stderr,
                "[tt-run-rank] rank %s was still writing a core dump %s; ending it (core cut short)\n",
                rank_name(),
                g_stop_signal != 0 ? "when the job stopped" : "10 s after it crashed");
            ::kill(child, SIGKILL);
            dump_ended = true;
        }
        if (g_stop_signal != 0 || g_reported != 0) {
            ++stop_ticks;
        }
        if (!forced && stop_ticks >= g_job.grace * 10) {
            std::fprintf(
                stderr,
                "[rank %s] did not exit within its stop grace of %g s: forced (SIGKILL); the devices may need tt-smi "
                "-r\n",
                rank_name(),
                g_job.grace);
            ::kill(child, SIGKILL);
            forced = true;
        }
        ::usleep(100000);
    }
    read_rank_reports(status_pipe[0], said, child);  // a word written just before the exit
    const bool signalled = wait_errno == 0 && WIFSIGNALED(status);
    const int sig = signalled ? WTERMSIG(status) : 0;
    int code = signalled ? 128 + sig : WEXITSTATUS(status);
    if (wait_errno != 0) {
        code = 1;  // the program's status is unknown: a failure
    }
    if (g_reported != 0 && g_job.reported != 0) {
        code = g_job.reported;  // the code its stop line gave, which tt-run returns too
    }
    send_requested_stop();

    // After a stop, any code is a stopped rank's; with none, a non-zero code is a failure; 0 is a clean exit.
    const bool stopped = g_stop_signal != 0 || forced;
    if (g_reported == 0 && !stopped && code != 0) {
        std::string how;
        if (wait_errno != 0) {
            how = std::string("could not be waited for (waitpid: ") + std::strerror(wait_errno) + ")";
        } else if (dump_ended) {
            how = "crashed and was still writing its core dump (core cut short)";
        } else if (signalled) {
            how = "was killed by signal " + std::to_string(sig) + " (SIG" + signal_name(sig) + ")";
        } else {
            how = "exited with code " + std::to_string(code);
        }
        report(how, code, sig, child);
    }
    end_orphaned_workers();
    tell("ended " + std::to_string(g_job.me) + " " + std::to_string(code));
    if ((stopped || g_reported != 0) && orphaned_ticks < 0) {
        hold();
    }
    disconnect();
    // PRRTE may reap a stopped wrapper first. Keep its child's local teardown status in
    // the ended event, but return the originating failure to a plain mpirun as well.
    const int peer_code = g_job.first_peer_code.load();
    return stopped && !g_job.origin && code != 0 && peer_code != 0 ? peer_code : code;
}
