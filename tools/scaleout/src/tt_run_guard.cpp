// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//   tt-run-guard <launcher pid> [<signal tool>] [--stop-grace <s>]
//               [--expected-ranks <count> [--launch-timeout <s>]]
//
// tt-run relays JSON checkpoint reports on stdin. The launch deadline starts when the guard starts and covers
// both starting the programs and completing any pending MPI initialization. The guard reports a timeout as JSON,
// and tt-run stops the job and returns 242.
//
// The guard tt-run starts next to the launcher, so the job still stops gracefully when tt-run itself is killed
// (SIGKILL, an abort, a crash): tt-run cannot act then, and the launcher outlives it in a session of its own. While it
// runs it also attaches to the launcher's PMIx server and writes each rank's report on its stdout, for tt-run. tt-run
// holds the write end of the guard's stdin and writes "done" once the job is over; it also hands the guard the read end
// of the launcher's stderr (--drain-fd), which the guard drains once tt-run is gone, so prterun never writes
// into a pipe nobody reads (it aborts the job on SIGPIPE). If stdin closes without "done", tt-run died: while the
// launcher still runs, send SIGTERM to every rank through PRRTE job control (the signal tool, by default this binary's
// --uri mode), wait the stop grace for the job to end, then force it through the launcher, as tt-run would have: SIGINT
// (tt-run starts prterun with SIGTERM blocked), on which prterun kills every rank (SIGTERM, then SIGKILL 250 ms later),
// and SIGKILL 10 s later if prterun is still there.
//
//   tt-run-guard --uri <prterun PMIx server URI> --signal <N>
//
// Send signal N to every rank of a running prterun job, on every host, through PRRTE job control: tt-run's stop
// (SIGTERM) and the signals it passes on. Unlike a signal sent to prterun itself (SIGTERM, then SIGKILL 250 ms later),
// the job is not aborted and no SIGKILL follows. The URI is the first line of prterun's tool rendezvous file. Exit
// code: 0 on success, 1 on a PMIx error, 2 on bad arguments, 3 when built without PMIx.

#include "tt_run_common.hpp"
#include "tt_run/mpi_rank_report.hpp"
#include <unistd.h>
#ifdef TT_RUN_RANK_HAS_PMIX
#include <pmix.h>
#include <pmix_tool.h>
#endif

#include <algorithm>
#include <cerrno>
#include <limits>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <glob.h>
#include <mutex>
#include <poll.h>
#include <set>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <vector>

using namespace tt::tt_metal::distributed::multihost;

namespace tt::scaleout {
namespace {

// The guard has two producers: PMIx reports and its startup deadline. Keep each JSON line together.
void write_guard_report(const std::string& report) {
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    std::fputs(report.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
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
            if (!is_owned_rendezvous_path(file.substr(0, file.rfind('/')).c_str()) ||
                !is_owned_rendezvous_path(file.c_str())) {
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

std::string wait_for_tool_uri(pid_t launcher) {
    for (int i = 0; i < 100; ++i) {
        auto uri = tool_uri(launcher);
        if (!uri.empty()) {
            return uri;
        }
        ::usleep(50000);
    }
    return {};
}

// Run the signal tool (tt-run-guard --uri) to send SIGTERM to every rank; "" when sent, else why not. Bounded.
std::string stop_ranks(const char* helper, pid_t launcher) {
    if (helper == nullptr || *helper == '\0') {
        return "no signal tool";
    }
    const auto uri = wait_for_tool_uri(launcher);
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
    const auto uri = wait_for_tool_uri(launcher);
    if (uri.empty()) {
        return;  // tt-run reads the ranks' stop lines instead
    }
    char nspace[PMIX_MAX_NSLEN + 1];
    std::snprintf(nspace, sizeof nspace, "tt-run-guard.%d", static_cast<int>(::getpid()));
    if (connect_pmix_tool(nspace, uri.c_str()) == PMIX_SUCCESS) {
        pmix_status_t code = kPeerEvent;
        (void)PMIx_Register_event_handler(&code, 1, nullptr, 0, relay_report, nullptr, nullptr);
    }
}
#endif

}  // namespace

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
    std::fprintf(stderr, "tt-run-guard: built without PMIx; cannot signal the job (signal %d)\n", signum);
    return 3;
#else

    // Identify as a tool with a namespace of our own, the way PRRTE's own tools (pterm) do.
    char nspace[PMIX_MAX_NSLEN + 1];
    std::snprintf(nspace, sizeof nspace, "tt-run-signal.%d", static_cast<int>(::getpid()));
    pmix_status_t rc = connect_pmix_tool(nspace, uri);
    if (rc != PMIX_SUCCESS) {
        std::fprintf(stderr, "tt-run-guard: PMIx_tool_init(%s): %s\n", uri, PMIx_Error_string(rc));
        return 1;
    }

    // No targets: every rank of the job this prterun runs.
    pmix_info_t directive;
    PMIX_INFO_LOAD(&directive, PMIX_JOB_CTRL_SIGNAL, &signum, PMIX_INT32);
    rc = PMIx_Job_control(nullptr, 0, &directive, 1, nullptr, nullptr);
    if (rc != PMIX_SUCCESS) {
        std::fprintf(stderr, "tt-run-guard: PMIx_Job_control(signal %d): %s\n", signum, PMIx_Error_string(rc));
    }
    PMIX_INFO_DESTRUCT(&directive);
    PMIx_tool_finalize();
    return rc == PMIX_SUCCESS ? 0 : 1;
#endif
}

int guard(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(
            stderr,
            "usage: %s <launcher pid> [<signal tool>] [--drain-fd <fd>] [--stop-grace <s>] "
            "[--expected-ranks <count> [--launch-timeout <s>]]\n",
            argv[0]);
        return 2;
    }
    char* end = nullptr;
    const long pid = std::strtol(argv[1], &end, 10);
    if (*end != '\0' || pid <= 0 || pid > std::numeric_limits<pid_t>::max()) {
        std::fprintf(stderr, "tt-run-guard: expected a positive launcher PID\n");
        return 2;
    }
    const auto launcher = static_cast<pid_t>(pid);
    const char* helper = argc > 2 && std::strncmp(argv[2], "--", 2) != 0 ? argv[2] : nullptr;
    int drain_fd = -1;
    double grace = kDefaultStopGraceSeconds;
    double launch_timeout = 120.0;  // Match tt-run's LAUNCH_TIMEOUT_S. Zero disables the deadline.
    int expected_ranks = 0;
    for (int i = helper == nullptr ? 2 : 3; i < argc; i += 2) {
        if (std::strcmp(argv[i], "--drain-fd") == 0) {
            const char* text = argv[i + 1] ? argv[i + 1] : "";
            char* tail = nullptr;
            const long fd = std::strtol(text, &tail, 10);
            if (tail == text || *tail != '\0' || fd < 0 || fd > std::numeric_limits<int>::max()) {
                std::fprintf(stderr, "tt-run-guard: --drain-fd requires a file descriptor\n");
                return 2;
            }
            drain_fd = static_cast<int>(fd);
        } else if (std::strcmp(argv[i], "--stop-grace") == 0) {
            if (!parse_stop_grace(argv[i + 1], grace)) {
                return 2;
            }
        } else if (i + 1 < argc && std::strcmp(argv[i], "--launch-timeout") == 0) {
            launch_timeout = std::atof(argv[i + 1]);
        } else if (i + 1 < argc && std::strcmp(argv[i], "--expected-ranks") == 0) {
            expected_ranks = std::atoi(argv[i + 1]);
        }
    }
    const pid_t ttrun = ::getppid();
    const unsigned long long started = start_time(launcher);
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGHUP, SIG_IGN);
    ::signal(SIGINT, SIG_IGN);  // tt-run handles user stops while it lives

#ifdef TT_RUN_RANK_HAS_PMIX
    std::thread(relay_reports, launcher).detach();
#endif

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
                write_guard_report(encode_rank_report(
                    {RankReportCode::LAUNCH_TIMEOUT, host_name(), missing, -1, 242, 0, message.str()}));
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
                write_guard_report(encode_rank_report(
                    {RankReportCode::MPI_INIT_TIMEOUT, host_name(), blocked, -1, 242, 0, message.str()}));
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
                        *checkpoint->checkpoint_state == rank_control::CheckpointState::REACHED &&
                        !checkpoint->host.empty() && rank_hosts[rank].empty()) {
                        rank_hosts[rank] = checkpoint->host;
                        ++ranks_up;
                    } else if (checkpoint->code == RankReportCode::MPI_INITIALIZATION && !rank_hosts[rank].empty()) {
                        if (*checkpoint->checkpoint_state == rank_control::CheckpointState::ENTERED) {
                            mpi_init_pending.insert(rank);
                        } else if (*checkpoint->checkpoint_state == rank_control::CheckpointState::COMPLETED) {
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
    if (drain_fd >= 0) {
        std::thread([drain_fd] {
            char chunk[4096];
            ssize_t n = 0;
            while ((n = ::read(drain_fd, chunk, sizeof chunk)) > 0 || (n < 0 && errno == EINTR)) {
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

}  // namespace tt::scaleout

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--uri") == 0) {
        return tt::scaleout::signal_job(argc, argv);
    }
    return tt::scaleout::guard(argc, argv);
}
