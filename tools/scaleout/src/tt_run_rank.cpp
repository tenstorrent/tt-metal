// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// tt-run-rank: the wrapper each rank runs in, so a failed rank stops the job gracefully, under tt-run or a plain
// mpirun.
//
//   tt-run-rank [--stop-grace <s>] [--on-peer-exit stop|notify] -- <program> [args...]
//
// It runs the program as its child and passes it every signal the launcher sends. It connects to its PMIx server as a
// tool for the whole run. Before the program starts it checks its host (kRankChecks) and waits for every rank's
// result; if any rank failed, no program starts: the failed rank prints "[rank R] E<code> <NAME>: <message> ..." (codes
// in rank_report.hpp) and the job exits 1. Every failure is also sent, as a JSON report, to the guard. The
// program fails when it writes "failed <code> <reason>" to TT_RUN_RANK_FD (read at once), or ends non-zero without a
// stop having reached it: the wrapper prints "[rank R] <reason> (on HOST, pid P); stopping the job (exit CODE)", which
// tt-run reads, and tells every other wrapper (a PMIx event). Each writes "exit <rank> <code> <signal> <reason>" to its
// program's TT_RUN_RANK_EVENTS_FD, then sends it SIGTERM (stop) or SIGUSR1 (notify: the job goes on; a program with no
// SIGUSR1 handler gets the stop instead). A wrapper whose program failed or was stopped holds its own exit until every
// rank has exited (up to the grace + 10 s when stopping), so the launcher kills no rank still closing; the failed
// rank's wrapper leaves first, so the launcher returns its code. A program still running --stop-grace seconds (120)
// after a stop reached it is killed (137). If the daemon that started this wrapper dies, the program is sent SIGTERM,
// then SIGKILL the stop grace later.
//
//   tt-run-rank --guard <launcher pid> [<signal tool>] [--stop-grace <s>]
//               [--launch-timeout <s> --expected-ranks <count>]
//
// tt-run relays JSON checkpoint reports on stdin. The launch deadline starts when the guard starts and covers
// both starting the programs and completing any pending MPI initialization. The guard reports a timeout as JSON,
// and tt-run stops the job and returns 242.
//
// The guard tt-run starts next to the launcher, so the job still stops gracefully when tt-run itself is killed
// (SIGKILL, an abort, a crash): tt-run cannot act then, and the launcher outlives it in a session of its own. While it
// runs it also attaches to the launcher's PMIx server and writes each rank's report on its stdout, for tt-run. tt-run
// holds the write end of the guard's stdin and writes "done" once the job is over; it also hands the guard the read end
// of the launcher's stderr (TT_RUN_GUARD_DRAIN_FD), which the guard drains once tt-run is gone, so prterun never writes
// into a pipe nobody reads (it aborts the job on SIGPIPE). If stdin closes without "done", tt-run died: while the
// launcher still runs, send SIGTERM to every rank through PRRTE job control (the signal tool, by default this binary's
// --uri mode), wait the stop grace for the job to end, then force it through the launcher, as tt-run would have: SIGINT
// (tt-run starts prterun with SIGTERM blocked), on which prterun kills every rank (SIGTERM, then SIGKILL 250 ms later),
// and SIGKILL 10 s later if prterun is still there.
//
//   tt-run-rank --uri <prterun PMIx server URI> --signal <N>
//
// Send signal N to every rank of a running prterun job, on every host, through PRRTE job control: tt-run's stop
// (SIGTERM) and the signals it passes on. Unlike a signal sent to prterun itself (SIGTERM, then SIGKILL 250 ms later),
// the job is not aborted and no SIGKILL follows. The URI is the first line of prterun's tool rendezvous file. Exit
// code: 0 on success, 1 on a PMIx error, 2 on bad arguments, 3 when built without PMIx.

// Without PMIx the wrapper still passes signals on, stops a rank whose daemon died and prints the stop line, but leaves
// ending the job to the launcher; the --uri mode fails, so tt-run and the guard force a stop instead.
#ifdef TT_RUN_RANK_HAS_PMIX
#include <pmix.h>
#include <pmix_tool.h>
#endif

#include "rank_report_wire.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <set>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rank_report_wire.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <glob.h>
#include <poll.h>
#include <pthread.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace tt::tt_metal::distributed::multihost;

namespace {

constexpr int kDumpBoundTicks = 100;     // 10 s: how long a crash may write its core dump before it is cut short
constexpr double kCheckTimeoutS = 60.0;  // how long a rank waits for every other rank's host checks

// "E101 ROCE_NO_RDMA_PORT: no ACTIVE RDMA port with its verbs device (/dev/infiniband) [mlx5_0/1: DOWN]"
std::string describe(const RankReport& report) {
    const auto* code = std::find_if(std::begin(rank_report_codes), std::end(rank_report_codes), [&](const auto& info) {
        return info.code == report.code;
    });
    const std::string name =
        code == std::end(rank_report_codes) ? "?" : std::string(code->name) + ": " + std::string(code->description);
    return "E" + std::to_string(static_cast<int>(report.code)) + " " + name +
           (report.detail.empty() ? "" : " [" + report.detail + "]");
}

std::string report_json(RankReport report, int rank, int code, int signal, const std::string& message) {
    report.rank = rank;
    report.exit_code = code;
    report.signal = signal;
    report.message = message;
    return encode_rank_report(report);
}

// The guard has two producers: PMIx reports and its startup deadline. Keep each JSON line together.
void write_guard_report(const std::string& report) {
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    std::fputs(report.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

#ifdef TT_RUN_RANK_HAS_PMIX
constexpr pmix_status_t kPeerEvent = PMIX_EXTERNAL_ERR_BASE - 4242;  // payload "tt.peer": "<nspace> <what>"
#endif

// Every signal tt-run passes on to the ranks. Caught here so it reaches the program, not this wrapper: SIGALRM would
// kill the wrapper (and its program with it) and SIGTSTP would pause only the wrapper.
constexpr int kForwarded[] = {SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1, SIGUSR2, SIGALRM, SIGTSTP, SIGCONT, SIGWINCH};
volatile sig_atomic_t g_child = -1;       // the program while it runs; -1 once reaped (its pid may be reused)
volatile sig_atomic_t g_stop_signal = 0;  // a stop (SIGTERM, SIGINT, SIGHUP) delivered to the program
volatile sig_atomic_t g_reported = 0;     // this wrapper reported its program's failure
volatile sig_atomic_t g_own_stop = 0;     // the job-wide SIGTERM this wrapper sent, still to come back to it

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

// The process start time (/proc/<pid>/stat field 22), 0 when the process is gone or a zombie: with the pid, it tells
// the launcher this guard watches from an unrelated process that reused its pid.
unsigned long long start_time(pid_t pid) {
    char path[64];
    std::snprintf(path, sizeof path, "/proc/%d/stat", static_cast<int>(pid));
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) {
        return 0;
    }
    char buf[1024] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    const char* p = std::strrchr(buf, ')');  // the command name can hold spaces and parentheses
    if (p == nullptr || p[1] == '\0' || p[2] == 'Z') {
        return 0;
    }
    p += 2;  // field 3, the state
    for (int field = 3; field < 22 && p != nullptr; ++field) {
        p = std::strchr(p, ' ');
        p = p != nullptr ? p + 1 : nullptr;
    }
    return p != nullptr ? std::strtoull(p, nullptr, 10) : 0;
}

// Whether path is this user's own entry, not a symlink: the only kind read from the shared tmpdir.
bool owned(const char* path) {
    struct stat st{};
    return ::lstat(path, &st) == 0 && st.st_uid == ::getuid() && !S_ISLNK(st.st_mode);
}

// prterun's PMIx server URI for tools: the first line of <tmpdir>/prterun.<host>.<pid>.<uid>/pmix.<host>.tool.<pid>
// (prte.<host>... for a prte launcher; ttrun.py LaunchedJob.prterun_tool_uri), empty while it is not there. Only this
// user's directory and file count (by name and by owner): another user cannot point the stop at a server of theirs.
std::string tool_uri(pid_t pid) {
    const char* tmp = std::getenv("TMPDIR");
    // This host's only (TMPDIR may be shared storage, where another host's prterun can have the same pid). PRRTE names
    // the directory after the host, without its domain by default.
    char host[256] = {};
    ::gethostname(host, sizeof host - 1);
    const std::string full = host, short_name = full.substr(0, full.find('.'));
    std::string uri;
    glob_t found{};
    int globbed = GLOB_NOMATCH;
    // mpirun execs prterun, or prte when Open MPI was built against an external PRRTE (ttrun.py PRRTE_LAUNCHERS)
    for (const char* launcher : {"prterun", "prte"}) {
        for (const std::string& h : {short_name, full}) {
            const std::string pattern = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/" + launcher +
                                        "." + h + "." + std::to_string(pid) + "." + std::to_string(::getuid()) +
                                        "/pmix.*.tool." + std::to_string(pid);
            if (::glob(pattern.c_str(), globbed == 0 ? GLOB_APPEND : 0, nullptr, &found) == 0) {
                globbed = 0;
            }
            if (h == full) {
                break;
            }
        }
    }
    if (globbed == 0) {
        for (size_t i = 0; i < found.gl_pathc && uri.empty(); ++i) {
            const std::string file = found.gl_pathv[i];
            if (!owned(file.substr(0, file.rfind('/')).c_str()) || !owned(file.c_str())) {
                continue;
            }
            if (FILE* f = std::fopen(found.gl_pathv[i], "r")) {
                char line[1024] = {};
                if (std::fgets(line, sizeof line, f) != nullptr) {
                    uri = line;
                    uri.erase(uri.find_last_not_of(" \r\n") + 1);
                }
                std::fclose(f);
            }
        }
    }
    ::globfree(&found);
    return uri;
}

// Run the signal tool (tt-run-rank --uri) to send SIGTERM to every rank; "" when sent, else why not. Bounded.
std::string stop_ranks(const char* helper, pid_t launcher) {
    if (helper == nullptr || *helper == '\0') {
        return "no signal tool";
    }
    std::string uri;
    for (int i = 0; i < 50 && uri.empty(); ++i) {  // a launcher started a moment ago may not have published it yet
        uri = tool_uri(launcher);
        if (uri.empty()) {
            ::usleep(100000);
        }
    }
    if (uri.empty()) {
        return "no rendezvous file for prterun pid " + std::to_string(launcher);
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        return std::string("fork: ") + std::strerror(errno);
    }
    if (pid == 0) {
        ::execl(helper, helper, "--uri", uri.c_str(), "--signal", "15", static_cast<char*>(nullptr));
        ::_exit(127);
    }
    int status = 0;
    for (int i = 0; i < 100; ++i) {  // 10 s
        if (::waitpid(pid, &status, WNOHANG) == pid) {
            return WIFEXITED(status) && WEXITSTATUS(status) == 0
                       ? ""
                       : "the signal tool exited " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
        ::usleep(100000);
    }
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &status, 0);
    return "the signal tool timed out";
}

int signal_job(int argc, char** argv) {
    const char* uri = nullptr;
    int32_t signum = SIGTERM;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--uri") == 0) {
            uri = argv[i + 1];
        } else if (std::strcmp(argv[i], "--signal") == 0) {
            signum = static_cast<int32_t>(std::atoi(argv[i + 1]));
        }
    }
    if (uri == nullptr) {
        std::fprintf(stderr, "usage: %s --uri <prterun PMIx URI> --signal <N>\n", argv[0]);
        return 2;
    }
#ifndef TT_RUN_RANK_HAS_PMIX
    std::fprintf(stderr, "tt-run-rank: built without PMIx; cannot signal the job (signal %d)\n", signum);
    return 3;
#else

    // Identify as a tool with a namespace of our own, the way PRRTE's own tools (pterm) do.
    char nspace[PMIX_MAX_NSLEN + 1];
    std::snprintf(nspace, sizeof nspace, "tt-run-rank.%d", static_cast<int>(::getpid()));
    pmix_rank_t rank = 0;
    pmix_info_t init[3];
    PMIX_INFO_LOAD(&init[0], PMIX_TOOL_NSPACE, nspace, PMIX_STRING);
    PMIX_INFO_LOAD(&init[1], PMIX_TOOL_RANK, &rank, PMIX_PROC_RANK);
    PMIX_INFO_LOAD(&init[2], PMIX_SERVER_URI, uri, PMIX_STRING);
    pmix_proc_t me;
    pmix_status_t rc = PMIx_tool_init(&me, init, 3);
    if (rc != PMIX_SUCCESS) {
        std::fprintf(stderr, "tt-run-rank: PMIx_tool_init(%s): %s\n", uri, PMIx_Error_string(rc));
        for (auto& info : init) {
            PMIX_INFO_DESTRUCT(&info);
        }
        return 1;
    }

    // No targets: every rank of the job this prterun runs.
    pmix_info_t directive;
    PMIX_INFO_LOAD(&directive, PMIX_JOB_CTRL_SIGNAL, &signum, PMIX_INT32);
    rc = PMIx_Job_control(nullptr, 0, &directive, 1, nullptr, nullptr);
    if (rc != PMIX_SUCCESS) {
        std::fprintf(stderr, "tt-run-rank: PMIx_Job_control(signal %d): %s\n", signum, PMIx_Error_string(rc));
    }
    PMIX_INFO_DESTRUCT(&directive);
    for (auto& info : init) {
        PMIX_INFO_DESTRUCT(&info);
    }
    PMIx_tool_finalize();
    return rc == PMIX_SUCCESS ? 0 : 1;
#endif
}

#ifdef TT_RUN_RANK_HAS_PMIX
// Each wrapper's report ("tt.report", a JSON object: a failed rank or a failed host check), one line on this guard's
// stdout, which tt-run reads (ttrun.py RankReport).
void relay_report(
    size_t,
    pmix_status_t,
    const pmix_proc_t*,
    pmix_info_t info[],
    size_t ninfo,
    pmix_info_t*,
    size_t,
    pmix_event_notification_cbfunc_fn_t done,
    void* cbdata) {
    for (size_t i = 0; i < ninfo; ++i) {
        if (std::strcmp(info[i].key, "tt.report") == 0 && info[i].value.type == PMIX_STRING) {
            write_guard_report(info[i].value.data.string);
        }
    }
    if (done != nullptr) {
        done(PMIX_EVENT_ACTION_COMPLETE, nullptr, 0, nullptr, nullptr, cbdata);
    }
}

// Attach to the launcher's PMIx server as a tool and relay the wrappers' reports for as long as this guard runs.
void relay_reports(pid_t launcher) {
    std::string uri;
    for (int i = 0; i < 100 && uri.empty(); ++i) {  // a launcher started a moment ago may not have published it yet
        uri = tool_uri(launcher);
        if (uri.empty()) {
            ::usleep(50000);
        }
    }
    if (uri.empty()) {
        return;  // tt-run reads the ranks' stop lines instead
    }
    char nspace[PMIX_MAX_NSLEN + 1];
    std::snprintf(nspace, sizeof nspace, "tt-run-guard.%d", static_cast<int>(::getpid()));
    pmix_rank_t rank = 0;
    pmix_info_t init[3];
    PMIX_INFO_LOAD(&init[0], PMIX_TOOL_NSPACE, nspace, PMIX_STRING);
    PMIX_INFO_LOAD(&init[1], PMIX_TOOL_RANK, &rank, PMIX_PROC_RANK);
    PMIX_INFO_LOAD(&init[2], PMIX_SERVER_URI, uri.c_str(), PMIX_STRING);
    pmix_proc_t me;
    if (PMIx_tool_init(&me, init, 3) == PMIX_SUCCESS) {
        pmix_status_t code = kPeerEvent;
        (void)PMIx_Register_event_handler(&code, 1, nullptr, 0, relay_report, nullptr, nullptr);
    }
    for (auto& i : init) {
        PMIX_INFO_DESTRUCT(&i);
    }
}
#endif

std::string host_name();

int guard(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(
            stderr,
            "usage: %s --guard <launcher pid> [<signal tool>] [--stop-grace <s>] "
            "[--launch-timeout <s> --expected-ranks <count>]\n",
            argv[0]);
        return 2;
    }
    const pid_t launcher = static_cast<pid_t>(std::atoi(argv[2]));
    const char* helper = argc > 3 && std::strncmp(argv[3], "--", 2) != 0 ? argv[3] : nullptr;
    const pid_t ttrun = ::getppid();
    const unsigned long long started = start_time(launcher);
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGHUP, SIG_IGN);
    ::signal(SIGINT, SIG_IGN);  // tt-run handles user stops while it lives

#ifdef TT_RUN_RANK_HAS_PMIX
    std::thread(relay_reports, launcher).detach();
#endif

    const char* g = std::getenv("TT_RUN_STOP_GRACE_S");
    double grace = (g != nullptr && *g != '\0') ? std::atof(g) : 120.0;
    double launch_timeout = 0.0;
    int expected_ranks = 0;
    for (int i = helper == nullptr ? 3 : 4; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--stop-grace") == 0 && std::atof(argv[i + 1]) > 0) {
            grace = std::atof(argv[i + 1]);
        } else if (std::strcmp(argv[i], "--launch-timeout") == 0) {
            launch_timeout = std::atof(argv[i + 1]);
        } else if (std::strcmp(argv[i], "--expected-ranks") == 0) {
            expected_ranks = std::atoi(argv[i + 1]);
        }
    }

    using Clock = std::chrono::steady_clock;
    const auto started_at = Clock::now();
    std::vector<std::string> rank_hosts(launch_timeout > 0 && expected_ranks > 0 ? expected_ranks : 0);
    std::set<size_t> mpi_init_pending;
    size_t ranks_up = 0;
    std::string said;
    char buf[4096];
    for (;;) {
        const bool waiting_for_programs = ranks_up < rank_hosts.size();
        if (waiting_for_programs || !mpi_init_pending.empty()) {
            const double remaining = launch_timeout - std::chrono::duration<double>(Clock::now() - started_at).count();
            if (remaining <= 0 && waiting_for_programs) {
                std::string missing;
                std::string up;
                for (size_t rank = 0; rank < rank_hosts.size(); ++rank) {
                    const std::string& host = rank_hosts[rank];
                    std::string& list = host.empty() ? missing : up;
                    if (!list.empty()) {
                        list += ", ";
                    }
                    list += std::to_string(rank);
                    if (!host.empty()) {
                        list += " on " + host;
                    }
                }
                std::ostringstream message;
                message << (rank_hosts.size() - ranks_up) << " of " << rank_hosts.size()
                        << " ranks never started within --launch-timeout " << launch_timeout << " s (ranks " << missing
                        << "; started: " << (up.empty() ? "none" : up)
                        << "): a host's daemon did not complete the launch, or the program could not be started there";
                write_guard_report(
                    report_json({RankReportCode::LAUNCH_TIMEOUT, host_name(), missing}, -1, 242, 0, message.str()));
                rank_hosts.clear();
                mpi_init_pending.clear();
            } else if (remaining <= 0) {
                std::string blocked;
                for (const auto rank : mpi_init_pending) {
                    if (!blocked.empty()) {
                        blocked += ", ";
                    }
                    blocked += std::to_string(rank) + " on " + rank_hosts[rank];
                }
                std::ostringstream message;
                message << "MPI_Init_thread did not finish within --launch-timeout " << launch_timeout << " s (ranks "
                        << blocked << ")";
                write_guard_report(
                    report_json({RankReportCode::MPI_INIT_TIMEOUT, host_name(), blocked}, -1, 242, 0, message.str()));
                rank_hosts.clear();
                mpi_init_pending.clear();
            } else {
                pollfd input{STDIN_FILENO, POLLIN, 0};
                const int wait_ms =
                    static_cast<int>(std::min(std::ceil(remaining * 1000.0), static_cast<double>(INT_MAX)));
                const int ready = ::poll(&input, 1, wait_ms);
                if (ready == 0 || (ready < 0 && errno == EINTR)) {
                    continue;
                }
                if (ready < 0) {
                    break;
                }
            }
        }
        const ssize_t n = ::read(STDIN_FILENO, buf, sizeof buf);
        if (n > 0) {
            said.append(buf, static_cast<size_t>(n));
            size_t begin = 0;
            for (size_t end; (end = said.find('\n', begin)) != std::string::npos; begin = end + 1) {
                const std::string line = said.substr(begin, end - begin);
                if (line == "done") {
                    return 0;
                }
                auto checkpoint = decode_rank_report(line);
                if (!checkpoint || !checkpoint->checkpoint_state) {
                    continue;
                }
                const auto rank = static_cast<size_t>(checkpoint->rank);
                if (rank < rank_hosts.size()) {
                    if (checkpoint->code == RankReportCode::PROGRAM_STARTED &&
                        *checkpoint->checkpoint_state == RankCheckpointState::REACHED && !checkpoint->host.empty() &&
                        rank_hosts[rank].empty()) {
                        rank_hosts[rank] = checkpoint->host;
                        ++ranks_up;
                    } else if (checkpoint->code == RankReportCode::MPI_INITIALIZATION && !rank_hosts[rank].empty()) {
                        if (*checkpoint->checkpoint_state == RankCheckpointState::ENTERED) {
                            mpi_init_pending.insert(rank);
                        } else if (*checkpoint->checkpoint_state == RankCheckpointState::COMPLETED) {
                            mpi_init_pending.erase(rank);
                        }
                    }
                }
                write_guard_report(line);
            }
            said.erase(0, begin);
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (said == "done") {
        return 0;
    }
    const auto launcher_running = [&] { return started != 0 && start_time(launcher) == started; };
    if (!launcher_running()) {
        return 0;  // tt-run ended with its job
    }
    // tt-run read the launcher's stderr; with tt-run gone nothing does, and prterun aborts the job (SIGKILL to every
    // rank) after about ten SIGPIPEs. tt-run handed this guard the pipe's read end: drain it to the terminal from now
    // on, for as long as the launcher writes, so the stop below stays graceful and its output is not lost.
    if (const char* fd_text = std::getenv("TT_RUN_GUARD_DRAIN_FD"); fd_text != nullptr && *fd_text != '\0') {
        const int fd = std::atoi(fd_text);
        std::thread([fd] {
            char chunk[4096];
            ssize_t n = 0;
            while ((n = ::read(fd, chunk, sizeof chunk)) > 0 || (n < 0 && errno == EINTR)) {
                if (n > 0) {
                    (void)!::write(STDERR_FILENO, chunk, static_cast<size_t>(n));
                }
            }
        }).detach();
    }

    std::fprintf(
        stderr,
        "[tt-run guard] tt-run (pid %d) ended while its job was still running (prterun pid %d): stopping the job\n",
        static_cast<int>(ttrun),
        static_cast<int>(launcher));
    const std::string why = stop_ranks(helper, launcher);
    if (why.empty()) {
        std::fprintf(
            stderr,
            "[tt-run guard] sent SIGTERM to all ranks; waiting up to %g s for them to exit, then forcing\n",
            grace);
        for (double waited = 0.0; waited < grace; waited += 0.2) {
            if (!launcher_running()) {
                std::fprintf(stderr, "[tt-run guard] the job ended after the stop\n");
                return 0;
            }
            ::usleep(200000);
        }
    }
    if (!launcher_running()) {
        return 0;
    }
    std::fprintf(
        stderr,
        "[tt-run guard] job forced down (%s): the launcher kills every rank (SIGTERM, then SIGKILL 250 ms later) "
        "without "
        "a graceful shutdown, so devices may be left unhealthy. Run tt-smi -r on the job's hosts before the next "
        "run.\n",
        why.empty() ? "ranks did not exit within the stop grace" : why.c_str());
    ::kill(launcher, SIGINT);  // tt-run starts prterun with SIGTERM blocked; SIGINT is its kill path too
    for (int i = 0; i < 100 && launcher_running(); ++i) {  // 10 s, tt-run's SIGNAL_FORWARD_GRACE_S
        ::usleep(100000);
    }
    if (launcher_running()) {
        ::kill(launcher, SIGKILL);
    }
    return 1;
}

// ---- this host's MPI install, as the rank will load it -----------------------------------------------------------
// The Open MPI library this host resolves (dlopen, the same lookup the program's own link will do) and the PMIx library
// this wrapper is running on. The version token after "Open MPI v" (e.g. 5.0.7rc2), empty when there is no libmpi here.
std::string host_open_mpi_version() {
    for (const char* name : {"libmpi.so.40", "libmpi.so"}) {
        void* lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) {
            continue;
        }
        using get_version_t = int (*)(char*, int*);
        auto get_version = reinterpret_cast<get_version_t>(::dlsym(lib, "MPI_Get_library_version"));
        std::string out;
        if (get_version != nullptr) {
            char buf[512] = {};
            int len = 0;
            if (get_version(buf, &len) == 0) {
                const std::string text(buf, static_cast<size_t>(std::max(0, std::min(len, 511))));
                const auto at = text.find("Open MPI v");
                if (at != std::string::npos) {
                    const auto end = text.find_first_of(", \n", at + 10);
                    out = text.substr(at + 10, end == std::string::npos ? std::string::npos : end - (at + 10));
                }
            }
        }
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
    bool notify = false;    // --on-peer-exit notify
    double grace = 120.0;   // --stop-grace
    int events_fd = -1;     // the write end of the program's TT_RUN_RANK_EVENTS_FD
    bool tool = false;      // connected to the PMIx server as a tool
    bool origin = false;    // this rank failed first-hand (not a report of a failed peer)
    int reported = 0;       // the code its stop line gave
    pid_t daemon = -1;      // the launcher's daemon that started this rank
    std::string pmix_rank;  // PMIX_RANK, unset for the tool connection and given back to the program
    std::mutex mu;
    std::condition_variable heard_more;  // a rank's checks or have-all came in
    std::vector<char> ended;             // the ranks whose program has ended
    std::vector<RankReport> checks;      // every rank's host checks (the cross-check before any program starts)
    std::vector<char> heard;     // the ranks whose checks are in
    std::vector<char> have_all;  // the ranks that have every rank's checks
};
Job g_job;

// The host, for every line: RUNNER_NAME (a CI runner) when the kernel's name is a generic container one.
std::string host_name() {
    char host[256] = "?";
    ::gethostname(host, sizeof host - 1);
    const std::string name = host;
    const char* runner = std::getenv("RUNNER_NAME");
    const bool generic = name == "?" || name == "localhost" || name == "localhost.localdomain" || name == "mpirun-host";
    return generic && runner && *runner ? runner : name;
}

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

// What a wrapper says: "check <rank> <code> <host> [<detail>]" (its host checks) and "have-all <rank>" before any
// program starts; then of its program "failed <rank> <code> <signal> <reason>" (stop or notify the others) or
// "ended <rank> <code>" (count it).
void on_peer(const std::string& what) {
    char kind[16] = {};
    int rank = -1, code = 0, sig = 0, used = 0;
    if (std::sscanf(what.c_str(), "check %d %d %n", &rank, &code, &used) == 2) {
        const std::string rest = what.substr(static_cast<size_t>(used));
        const size_t space = rest.find(' ');
        std::lock_guard<std::mutex> lock(g_job.mu);
        if (rank >= 0 && rank < static_cast<int>(g_job.checks.size())) {
            g_job.checks[rank] = {
                static_cast<RankReportCode>(code),
                rest.substr(0, space),
                space == std::string::npos ? "" : rest.substr(space + 1)};
            g_job.heard[rank] = 1;
        }
        g_job.heard_more.notify_all();
        return;
    }
    if (std::sscanf(what.c_str(), "have-all %d", &rank) == 1) {
        std::lock_guard<std::mutex> lock(g_job.mu);
        if (rank >= 0 && rank < static_cast<int>(g_job.have_all.size())) {
            g_job.have_all[rank] = 1;
        }
        g_job.heard_more.notify_all();
        return;
    }
    if (std::sscanf(what.c_str(), "%15s %d %d %d %n", kind, &rank, &code, &sig, &used) < 3 || rank < 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_job.mu);
    if (std::strcmp(kind, "ended") == 0) {
        if (rank < static_cast<int>(g_job.ended.size())) {
            g_job.ended[rank] = 1;
        }
        return;
    }
    const pid_t child = static_cast<pid_t>(g_child);  // read once: the main loop may reap the program meanwhile
    if (rank == g_job.me || child <= 0) {
        return;
    }
    const std::string line = "exit " + std::to_string(rank) + " " + std::to_string(code) + " " + std::to_string(sig) +
                             " " + what.substr(static_cast<size_t>(used)) + "\n";
    if (g_job.events_fd >= 0) {
        (void)!::write(g_job.events_fd, line.data(), line.size());
    }
    if (g_job.notify && catches(child, SIGUSR1)) {
        ::kill(child, SIGUSR1);
    } else if (g_stop_signal == 0) {  // stop mode, or a program that would die of SIGUSR1: the stop
        g_stop_signal = SIGTERM;
        ::kill(child, SIGTERM);
    }
}

void peer_event(
    size_t,
    pmix_status_t,
    const pmix_proc_t*,
    pmix_info_t info[],
    size_t ninfo,
    pmix_info_t*,
    size_t,
    pmix_event_notification_cbfunc_fn_t done,
    void* cbdata) {
    for (size_t i = 0; i < ninfo; ++i) {
        if (std::strcmp(info[i].key, "tt.peer") == 0 && info[i].value.type == PMIX_STRING) {
            const std::string w = info[i].value.data.string;
            if (w.compare(0, g_job.nspace.size() + 1, g_job.nspace + " ") == 0) {
                on_peer(w.substr(g_job.nspace.size() + 1));
            }
        }
    }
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
    const std::string file = std::string(dir) + "/pmix." + host + ".tool." + std::to_string(daemon);
    std::string uri;
    if (FILE* f = owned(file.c_str()) ? std::fopen(file.c_str(), "r") : nullptr) {
        char line[1024] = {};
        if (std::fgets(line, sizeof line, f) != nullptr) {
            uri = line;
            uri.erase(uri.find_last_not_of(" \r\n") + 1);
        }
        std::fclose(f);
    }
    g_job.nspace = ns;
    const std::string rank_env = std::getenv("PMIX_RANK") != nullptr ? std::getenv("PMIX_RANK") : "";
    g_job.pmix_rank = rank_env;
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
    pmix_rank_t zero = 0;
    pmix_info_t init[3];
    PMIX_INFO_LOAD(&init[0], PMIX_TOOL_NSPACE, tool_ns, PMIX_STRING);
    PMIX_INFO_LOAD(&init[1], PMIX_TOOL_RANK, &zero, PMIX_PROC_RANK);
    PMIX_INFO_LOAD(&init[2], PMIX_SERVER_URI, uri.c_str(), PMIX_STRING);
    pmix_proc_t me;
    pmix_status_t rc = uri.empty() ? PMIX_ERR_NOT_FOUND : PMIx_tool_init(&me, init, 3);
    for (auto& i : init) {
        PMIX_INFO_DESTRUCT(&i);
    }
    pmix_status_t code = kPeerEvent;
    if (rc == PMIX_SUCCESS) {
        rc = PMIx_Register_event_handler(&code, 1, nullptr, 0, peer_event, nullptr, nullptr);
        rc = rc < 0 ? rc : PMIX_SUCCESS;  // the blocking form returns the handler's reference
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
void tell(const std::string& what, const std::string& report = "") {
#ifdef TT_RUN_RANK_HAS_PMIX
    if (!g_job.tool) {
        return;
    }
    const std::string payload = g_job.nspace + " " + what;
    pmix_info_t info[2];
    PMIX_INFO_LOAD(&info[0], "tt.peer", payload.c_str(), PMIX_STRING);
    PMIX_INFO_LOAD(&info[1], "tt.report", report.c_str(), PMIX_STRING);
    (void)PMIx_Notify_event(kPeerEvent, nullptr, PMIX_RANGE_GLOBAL, info, report.empty() ? 1 : 2, nullptr, nullptr);
    PMIX_INFO_DESTRUCT(&info[0]);
    PMIX_INFO_DESTRUCT(&info[1]);
#else
    (void)what;
    (void)report;
#endif
}

// SIGTERM to every rank through PRRTE job control: the backstop to the event (a wrapper that missed it), or, without a
// tool connection, the stop itself, sent as the rank's PMIx client once its program is gone.
void stop_job() {
#ifdef TT_RUN_RANK_HAS_PMIX
    const bool client = !g_job.tool;
    pmix_proc_t me;
    if (client &&
        (g_child > 0 || std::getenv("PMIX_NAMESPACE") == nullptr || PMIx_Init(&me, nullptr, 0) != PMIX_SUCCESS)) {
        return;  // the launcher ends the job
    }
    pmix_proc_t all;
    PMIX_LOAD_PROCID(&all, client ? me.nspace : g_job.nspace.c_str(), PMIX_RANK_WILDCARD);
    int32_t signum = SIGTERM;
    pmix_info_t directive;
    PMIX_INFO_LOAD(&directive, PMIX_JOB_CTRL_SIGNAL, &signum, PMIX_INT32);
    g_own_stop = 1;
    const pmix_status_t rc = PMIx_Job_control(&all, 1, &directive, 1, nullptr, nullptr);
    PMIX_INFO_DESTRUCT(&directive);
    if (rc != PMIX_SUCCESS) {
        g_own_stop = 0;
        std::fprintf(stderr, "[tt-run-rank] rank %s: PMIx_Job_control: %s\n", rank_name(), PMIx_Error_string(rc));
    }
    if (client) {
        PMIx_Finalize(nullptr, 0);
    }
#endif
}

// This rank's program failed: say so (tt-run reads the line), tell the other wrappers, and stop the job unless notify.
void report(const std::string& how, int code, int sig, pid_t pid, RankReport what = {}) {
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
    std::fprintf(
        stderr,
        "[rank %s] %s (on %s, pid %d); %s (exit %d)\n",
        rank_name(),
        how.c_str(),
        host_name().c_str(),
        static_cast<int>(pid),
        g_job.notify ? "the job goes on" : "stopping the job",
        code);
    std::fflush(stderr);
    tell(
        "failed " + std::to_string(g_job.me) + " " + std::to_string(code) + " " + std::to_string(sig) + " " + how,
        json);
    if (!g_job.notify) {
        if (g_job.tool) {
            ::usleep(200000);  // the event, with its line, reaches the ranks first
        }
        stop_job();
    }
}

// A program that failed or was stopped: hold this wrapper's exit until every rank's program has ended, so the launcher
// (which ends the whole job at the first non-zero exit) kills none still running. Bounded by the grace when stopping;
// under notify the others run on, so it waits for them. The failed rank leaves first, so the launcher reports its code.
void hold() {
    const double bound = g_job.notify ? 1e18 : g_job.grace + 10.0;
    for (double waited = 0.0; g_job.tool && waited < bound && ::getppid() == g_job.daemon; waited += 0.1) {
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
        if (auto message = decode_rank_report(line)) {
            if (message->checkpoint_state && message->code != RankReportCode::PROGRAM_STARTED) {
                // Rank identity comes from the wrapper, never from the workload.
                message->rank = g_job.me;
                message->host = host_name();
                message->exit_code = 0;
                message->signal = 0;
                std::fprintf(stderr, "[tt-run-rank] report %s\n", encode_rank_report(*message).c_str());
                std::fflush(stderr);
            } else if (
                message->code == RankReportCode::PROGRAM_FAILED && g_reported == 0 && message->exit_code > 0 &&
                message->exit_code <= 255) {
                report(message->message.empty() ? "failed" : message->message, message->exit_code, 0, child);
            }
        } else {
            int code = 0;
            int used = 0;
            if (g_reported == 0 && std::sscanf(line.c_str(), "failed %d %n", &code, &used) == 1) {
                const std::string why = line.substr(static_cast<size_t>(used));
                report(why.empty() ? "failed" : why, code, 0, child);
            }
        }
    }
    if (buffer.size() > PIPE_BUF) {
        buffer.clear();
    }
}

std::string first_line(const std::string& path) {
    std::string line;
    if (FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[256] = {};
        if (std::fgets(buf, sizeof buf, f) != nullptr) {
            line = buf;
            line.erase(line.find_last_not_of(" \r\n") + 1);
        }
        std::fclose(f);
    }
    return line;
}

// A RoCE rank: the UCX PML (the launch line's --mca pml, which mpirun hands every rank) with an RDMA transport in
// UCX_TLS (tt-run --transport roce). A TCP job's inherited UCX_TLS means nothing.
bool on_roce() {
    const char* pml = std::getenv("OMPI_MCA_pml");
    if (pml == nullptr || std::strcmp(pml, "ucx") != 0) {
        return false;
    }
    const char* tls = std::getenv("UCX_TLS");
    bool rdma = false;
    for (std::string rest = tls != nullptr ? tls : ""; !rest.empty() && rest[0] != '^';) {
        const std::string t = rest.substr(0, rest.find(','));
        rdma = rdma || t == "ib" || t.starts_with("rc") || t.starts_with("ud") || t.starts_with("dc");
        rest = rest.find(',') == std::string::npos ? "" : rest.substr(rest.find(',') + 1);
    }
    return rdma;
}

// Whether this host can carry RoCE: an ACTIVE RDMA port whose own verbs device is in /dev/infiniband (tt-run's
// RoceTransport.detect_nic), and UCX. The detail lists each port seen.
RankReport roce_problem() {
    std::vector<std::string> exposed;  // the NICs whose verbs device is in /dev/infiniband
    glob_t verbs{};
    if (::glob("/dev/infiniband/uverbs*", 0, nullptr, &verbs) == 0) {
        for (size_t i = 0; i < verbs.gl_pathc; ++i) {
            const std::string node = verbs.gl_pathv[i];
            exposed.push_back(first_line("/sys/class/infiniband_verbs/" + node.substr(node.rfind('/') + 1) + "/ibdev"));
        }
    }
    ::globfree(&verbs);
    bool usable = false;
    std::string seen;
    glob_t ports{};
    if (::glob("/sys/class/infiniband/*/ports/*/state", 0, nullptr, &ports) == 0) {
        for (size_t i = 0; i < ports.gl_pathc; ++i) {
            const std::string state = ports.gl_pathv[i];
            constexpr size_t kAt = sizeof("/sys/class/infiniband/") - 1;
            const std::string nic = state.substr(kAt, state.find('/', kAt) - kAt);
            const std::string port =
                state.substr(state.find("/ports/") + 7, state.rfind('/') - state.find("/ports/") - 7);
            const bool has_verbs = std::find(exposed.begin(), exposed.end(), nic) != exposed.end();
            const std::string now = first_line(state);
            usable = usable || (now.find("ACTIVE") != std::string::npos && has_verbs);
            seen += (seen.empty() ? "" : ", ") + nic + "/" + port + ": " + now.substr(now.find(' ') + 1) +
                    (has_verbs ? "" : " (no verbs device)");
        }
    }
    ::globfree(&ports);
    if (!usable) {
        return {RankReportCode::ROCE_NO_RDMA_PORT, "", seen.empty() ? "no RDMA device" : seen};
    }
    if (::dlopen("libucp.so.0", RTLD_LAZY | RTLD_LOCAL) == nullptr) {
        const char* why = ::dlerror();
        return {RankReportCode::ROCE_NO_UCX, "", why != nullptr ? why : "libucp.so.0"};
    }
    return {};
}

// The host checks every rank runs before its program starts; a new check is one row: when it applies, and what it
// finds (RankReportCode::NONE when the host is fine).
struct RankCheck {
    bool (*applies)();
    RankReport (*problem)();
};
constexpr RankCheck kRankChecks[] = {
    {on_roce, roce_problem},
};

// Whether any check applies to this job: the same for every rank, since each decides from the launch line's
// environment (a TCP job has none, so it skips the cross-check and starts as fast as without it).
bool any_check_applies() {
    return std::any_of(std::begin(kRankChecks), std::end(kRankChecks), [](const RankCheck& c) { return c.applies(); });
}

RankReport run_checks() {
    for (const RankCheck& check : kRankChecks) {
        if (RankReport r = check.applies() ? check.problem() : RankReport{}; r.code != RankReportCode::NONE) {
            r.host = host_name();
            return r;
        }
    }
    return {RankReportCode::NONE, host_name(), ""};
}

// The cross-check: send this rank's checks to every rank and wait for all of theirs, waking as each comes in. Re-sent
// every 200 ms, so a rank that connects late still gets them; "have-all" goes out as soon as this rank has every
// rank's, and the wait ends once every rank has said it. False on a timeout.
bool exchange(const RankReport& mine) {
    using Clock = std::chrono::steady_clock;
    const size_t n = g_job.checks.size();
    const std::string me = std::to_string(g_job.me);
    const std::string check = "check " + me + " " + std::to_string(static_cast<int>(mine.code)) + " " + mine.host +
                              (mine.detail.empty() ? "" : " " + mine.detail);
    {
        std::lock_guard<std::mutex> lock(g_job.mu);
        g_job.checks[g_job.me] = mine;
        g_job.heard[g_job.me] = 1;
    }
    const auto deadline = Clock::now() + std::chrono::duration<double>(kCheckTimeoutS);
    auto resend = Clock::now();
    bool said_have_all = false;
    std::unique_lock<std::mutex> lock(g_job.mu);
    for (;;) {
        const bool all = static_cast<size_t>(std::count(g_job.heard.begin(), g_job.heard.end(), 1)) == n;
        g_job.have_all[g_job.me] = all ? 1 : 0;
        const bool done = all && static_cast<size_t>(std::count(g_job.have_all.begin(), g_job.have_all.end(), 1)) == n;
        const bool say_have_all = all && !said_have_all;
        const bool resend_now = Clock::now() >= resend;
        lock.unlock();  // tell() must not hold the lock: this rank's own event comes back through on_peer
        if (say_have_all) {
            tell("have-all " + me);  // sent before leaving: a rank waiting on this one's have-all gets it
            said_have_all = true;
        }
        if (done) {
            return true;
        }
        if (Clock::now() >= deadline) {
            return false;
        }
        if (resend_now) {
            tell(check);
            if (said_have_all) {
                tell("have-all " + me);
            }
            resend = Clock::now() + std::chrono::milliseconds(200);
        }
        lock.lock();
        g_job.heard_more.wait_for(lock, std::chrono::milliseconds(20));
    }
}

// Whether this rank may start its program: 0 when every rank's host checks passed, else 1 once this rank has said why
// (a failed rank its own stop line, the lowest healthy rank one line naming them all). Without a PMIx connection only
// this rank's own checks count.
int cross_check(const RankReport& mine) {
    std::vector<RankReport> all{mine};
    std::vector<char> heard{1};
    size_t me = 0;
    if (!g_job.tool && g_job.checks.size() > 1) {
        // No PMIx connection: this rank cannot learn the others' checks, so it must not start alone (another rank's
        // failure would rerun the job, and this program's work with it).
        const RankReport alone{RankReportCode::RANK_NEVER_CHECKED, host_name(), "no PMIx connection to cross-check"};
        report(describe(alone), 1, 0, ::getpid(), alone);
        return 1;
    }
    if (g_job.tool && g_job.me >= 0 && static_cast<size_t>(g_job.me) < g_job.checks.size()) {
        const bool complete = exchange(mine);
        std::lock_guard<std::mutex> lock(g_job.mu);
        all = g_job.checks;
        heard = g_job.heard;
        me = static_cast<size_t>(g_job.me);
        if (!complete && std::find(heard.begin(), heard.end(), 0) == heard.end()) {
            // Every rank's checks came in but not every rank confirmed it had them all: a rank that times out stops
            // the job, so none may start. The ranks that never confirmed count as silent.
            for (size_t r = 0; r < heard.size(); ++r) {
                heard[r] = g_job.have_all[r];
            }
        }
    }
    std::string failed, silent;
    size_t healthy = all.size();  // the lowest rank whose checks passed
    for (size_t r = 0; r < all.size(); ++r) {
        if (heard[r] == 0) {
            silent += (silent.empty() ? "" : ", ") + std::to_string(r);
        } else if (all[r].code != RankReportCode::NONE) {
            failed += (failed.empty() ? "" : ", ") + std::string("rank ") + std::to_string(r) + " on " + all[r].host +
                      " E" + std::to_string(static_cast<int>(all[r].code));
        } else if (healthy == all.size()) {
            healthy = r;
        }
    }
    if (failed.empty() && silent.empty()) {
        return 0;
    }
    if (mine.code != RankReportCode::NONE) {
        report(describe(mine), 1, 0, ::getpid(), mine);
    } else if (me == healthy) {
        if (!failed.empty()) {
            std::fprintf(
                stderr, "[rank %s] not starting the program: host checks failed: %s\n", rank_name(), failed.c_str());
        }
        if (!silent.empty()) {
            const RankReport never{RankReportCode::RANK_NEVER_CHECKED, host_name(), "ranks " + silent};
            report(describe(never), 1, 0, ::getpid(), never);
        }
    }
    ::usleep(500000);  // the failed ranks' reports reach the guard before this rank's exit ends the job
    return 1;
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
    if (argc > 1 && std::strcmp(argv[1], "--guard") == 0) {
        return guard(argc, argv);
    }
    if (argc > 1 && std::strcmp(argv[1], "--uri") == 0) {
        return signal_job(argc, argv);
    }
    int first = 1;
    for (; first + 1 < argc && std::strncmp(argv[first], "--", 2) == 0 && argv[first][2] != '\0'; first += 2) {
        if (std::strcmp(argv[first], "--stop-grace") == 0 && std::atof(argv[first + 1]) > 0) {
            g_job.grace = std::atof(argv[first + 1]);
        } else if (
            std::strcmp(argv[first], "--on-peer-exit") == 0 &&
            (std::strcmp(argv[first + 1], "stop") == 0 || std::strcmp(argv[first + 1], "notify") == 0)) {
            g_job.notify = std::strcmp(argv[first + 1], "notify") == 0;
        } else {
            first = argc;  // an unknown option or value: usage
        }
    }
    if (first < argc && std::strcmp(argv[first], "--") == 0) {
        ++first;
    }
    if (first >= argc) {
        std::fprintf(
            stderr, "usage: %s [--stop-grace <s>] [--on-peer-exit stop|notify] -- <program> [args...]\n", argv[0]);
        return 2;
    }

    ::signal(SIGCHLD, SIG_DFL);  // inherited as ignored, the kernel would reap the program and hide its status
    ::signal(SIGPIPE, SIG_IGN);  // a dead daemon's pipe must not kill this wrapper before it stops its program
    int status_pipe[2] = {-1, -1};
    int events_pipe[2] = {-1, -1};
    int exec_pipe[2] = {-1, -1};  // the child's errno if its exec fails; closed by a successful exec (O_CLOEXEC)
    if (::pipe2(status_pipe, O_CLOEXEC) != 0) {
        status_pipe[0] = status_pipe[1] = -1;
    }
    if (::pipe2(exec_pipe, O_CLOEXEC) != 0) {
        exec_pipe[0] = exec_pipe[1] = -1;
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
        g_job.checks.assign(size, RankReport{});
        g_job.heard.assign(size, 0);
        g_job.have_all.assign(size, 0);
    }
    // This host's checks, cross-checked with every rank's before any program starts: the PMIx connection comes first,
    // and the program gets PMIX_NAMESPACE / PMIX_RANK back (the tool connection unset them). With no check for this
    // job, the connection comes after the fork, while the program starts.
    const bool checking = any_check_applies();
    if (checking) {
        const RankReport mine = run_checks();
        connect_tool(daemon);
        if (const int code = cross_check(mine); code != 0) {
            disconnect();
            return code;
        }
        if (g_job.tool) {
            ::setenv("PMIX_NAMESPACE", g_job.nspace.c_str(), 1);
            ::setenv("PMIX_RANK", g_job.pmix_rank.c_str(), 1);
        }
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
        // A rank on UCX (tt-run --transport roce sets UCX_TLS) registers its RDMA buffers in locked memory: a soft
        // limit below the hard one (Slurm propagates the submitting shell's, often 8 MB) only makes that fail.
        if (struct rlimit lim{}; std::getenv("UCX_TLS") != nullptr && ::getrlimit(RLIMIT_MEMLOCK, &lim) == 0) {
            lim.rlim_cur = lim.rlim_max;
            ::setrlimit(RLIMIT_MEMLOCK, &lim);
        }
        // Without O_CLOEXEC, so the program inherits them; never a variable inherited from outside, pointing at
        // nothing.
        for (const auto& [var, end] :
             {std::pair{"TT_RUN_RANK_FD", status_pipe[1]}, {"TT_RUN_RANK_EVENTS_FD", events_pipe[0]}}) {
            const int fd = end >= 0 ? ::dup(end) : -1;
            if (fd >= 0) {
                ::setenv(var, std::to_string(fd).c_str(), 1);
            } else {
                ::unsetenv(var);
            }
        }
        ::execvp(argv[first], argv + first);
        const int err = errno;
        if (exec_pipe[1] >= 0) {
            (void)!::write(exec_pipe[1], &err, sizeof err);
        }
        ::_exit(127);
    }
    g_child = child;
    ::sigprocmask(SIG_SETMASK, &previous_mask, nullptr);  // a signal held since startup is forwarded now
    // Confirm this rank's exec for the startup guard, or report where the program could not be run.
    std::string exec_error;
    if (exec_pipe[0] >= 0) {
        ::close(exec_pipe[1]);
        int err = 0;
        ssize_t n = 0;
        do {
            n = ::read(exec_pipe[0], &err, sizeof err);
        } while (n < 0 && errno == EINTR);
        ::close(exec_pipe[0]);
        if (n == static_cast<ssize_t>(sizeof err)) {
            exec_error = std::string("cannot run ") + argv[first] + ": " + std::strerror(err);
        }
    }
    if (exec_error.empty()) {
        std::fprintf(
            stderr, "[rank %s] up (on %s, pid %d)\n", rank_name(), host_name().c_str(), static_cast<int>(child));
        std::fflush(stderr);
        say_versions(host_name());
    }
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
    if (!checking) {
        connect_tool(daemon);
    }
    if (!exec_error.empty()) {
        report(
            exec_error, 127, 0, child);  // the program is not on this host (its environment, the checkout, the build)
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
        const int waited = ::waitid(P_PID, child, &info, WEXITED | WNOHANG | WNOWAIT);
        if (waited == 0 && info.si_pid == child) {
            g_child = -1;
            ::waitpid(child, &status, 0);
            break;
        }
        if (waited < 0 && errno != EINTR) {
            wait_errno = errno;
            g_child = -1;
            break;
        }
        read_rank_reports(status_pipe[0], said, child);
        if (orphaned_ticks < 0 && ::getppid() != daemon) {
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
        if (g_stop_signal != 0 || (g_reported != 0 && !g_job.notify)) {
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
    ::signal(SIGTERM, SIG_IGN);  // the job's stop comes back to this wrapper too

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
    } else if (g_reported != 0 && !g_job.tool && !g_job.notify) {
        stop_job();  // its word came while it ran; without a tool connection the stop goes now, as a client
    }
    tell("ended " + std::to_string(g_job.me) + " " + std::to_string(code));
    if ((stopped || g_reported != 0) && orphaned_ticks < 0) {
        hold();
    }
    disconnect();
    return code;
}
