// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "rank_host_checks.hpp"

#include "src/tt_run_common.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <glob.h>
#include <iterator>
#include <sys/resource.h>
#include <unistd.h>

namespace tt::scaleout {
using tt::tt_metal::distributed::multihost::RankReport;
using tt::tt_metal::distributed::multihost::RankReportCode;

namespace {

constexpr double kCheckTimeoutS = 60.0;

// The least hard RLIMIT_MEMLOCK a RoCE rank can work with: UCX registers its send and receive pools in locked memory
// (6 MB a chunk), so a container's or shell's default of 8 MB fails the first registration and the job hangs.
constexpr rlim_t kMinMemlockBytes = 64ull << 20;

const char* report_label(RankReportCode code) {
    switch (code) {
        case RankReportCode::ROCE_NO_RDMA_PORT:
            return "ROCE_NO_RDMA_PORT: no ACTIVE RDMA port with its verbs device (/dev/infiniband)";
        case RankReportCode::ROCE_NO_UCX: return "ROCE_NO_UCX: UCX (libucp.so.0) cannot be loaded";
        case RankReportCode::ROCE_NO_UCX_PML:
            return "ROCE_NO_UCX_PML: the Open MPI this rank loads has no UCX PML or UCT BTL for RoCE";
        case RankReportCode::ROCE_MEMLOCK:
            return "ROCE_MEMLOCK: the locked-memory limit (ulimit -l) is too small for RDMA buffers; it needs "
                   "unlimited";
        case RankReportCode::PROGRAM_FAILED: return "PROGRAM_FAILED: the program failed";
        case RankReportCode::PROGRAM_SIGNALED: return "PROGRAM_SIGNALED: the program was killed by a signal";
        case RankReportCode::RANK_NEVER_CHECKED: return "RANK_NEVER_CHECKED: the rank never reported its host checks";
        case RankReportCode::LAUNCH_TIMEOUT:
            return "LAUNCH_TIMEOUT: the launch did not complete before the startup deadline";
        case RankReportCode::PROGRAM_STARTED: return "PROGRAM_STARTED: the rank wrapper started the program";
        case RankReportCode::APPLICATION_CHECKPOINT: return "APPLICATION_CHECKPOINT: an application checkpoint";
        default: return "?";
    }
}

std::string describe(const RankReport& report) {
    return "E" + std::to_string(static_cast<int>(report.code)) + " " + report_label(report.code) +
           (report.detail.empty() ? "" : " [" + report.detail + "]");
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

// The hard locked-memory limit (the soft one is raised to it before the program runs, raise_ucx_memlock_limit): below
// kMinMemlockBytes the rank's RDMA registrations fail, so it is a host problem to report before any program starts.
RankReport memlock_problem() {
    struct rlimit lim{};
    if (::getrlimit(RLIMIT_MEMLOCK, &lim) != 0 || lim.rlim_max == RLIM_INFINITY || lim.rlim_max >= kMinMemlockBytes) {
        return {};
    }
    return {
        RankReportCode::ROCE_MEMLOCK,
        "",
        "hard limit " + std::to_string(lim.rlim_max / 1024) + " KiB, soft " +
            (lim.rlim_cur == RLIM_INFINITY ? std::string("unlimited") : std::to_string(lim.rlim_cur / 1024) + " KiB") +
            "; at least " + std::to_string(kMinMemlockBytes >> 20) + " MiB"};
}

bool btl_has_uct();

// A RoCE rank: the UCT BTL on the line (ob1 over UCT, tt-run --transport roce's default), or the UCX PML (the launch
// line's --mca pml, which mpirun hands every rank) with an RDMA transport in UCX_TLS (--transport roce with fault
// tolerance off). A TCP job's inherited UCX_TLS means nothing.
bool on_roce() {
    if (btl_has_uct()) {
        return true;
    }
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

// The launch line's BTL list (--mca btl, which mpirun hands every rank as OMPI_MCA_btl) names the UCT BTL: tt-run
// --transport roce's default, ob1 over UCT, which keeps ULFM.
bool btl_has_uct() {
    const char* btl = std::getenv("OMPI_MCA_btl");
    const std::string list = std::string(",") + (btl != nullptr ? btl : "") + ",";
    return list.find(",uct,") != std::string::npos;
}

// The RDMA device roce_problem() found usable on this host (empty before the check, or when none is): the UCT BTL's
// memory domain, exported to the program by prepare_roce_rank_env().
std::string g_roce_device;

// Whether the Open MPI this rank will load has the RoCE component the line asks for: the UCT BTL (ob1 over UCT) or
// the UCX PML, built in (mca_<kind>_<name>_component in libmpi) or as a plugin (openmpi/mca_<kind>_<name>.so next to
// it). The launcher's own Open MPI may differ (SC4's), so this is the check that counts. A libmpi the wrapper cannot
// find on its library path is not reported: the program may find it by RUNPATH.
RankReport roce_component_problem() {
    const bool uct = btl_has_uct();
    const char* symbol = uct ? "mca_btl_uct_component" : "mca_pml_ucx_component";
    const char* plugin_name = uct ? "/openmpi/mca_btl_uct.so" : "/openmpi/mca_pml_ucx.so";
    void* mpi = ::dlopen("libmpi.so.40", RTLD_LAZY | RTLD_LOCAL);
    if (mpi == nullptr || ::dlsym(mpi, symbol) != nullptr) {
        return {};
    }
    char dir[PATH_MAX] = {};
    const bool plugin =
        ::dlinfo(mpi, RTLD_DI_ORIGIN, dir) == 0 && ::access((std::string(dir) + plugin_name).c_str(), R_OK) == 0;
    return plugin ? RankReport{}
                  : RankReport{
                        RankReportCode::ROCE_NO_UCX_PML,
                        "",
                        std::string(dir) + "/libmpi.so.40 has no " + (uct ? "btl/uct" : "pml/ucx")};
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
    g_roce_device.clear();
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
            if (now.find("ACTIVE") != std::string::npos && has_verbs && !usable) {
                g_roce_device = nic;
            }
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
    if (RankReport r = roce_component_problem(); r.code != RankReportCode::NONE) {
        return r;
    }
    return memlock_problem();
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

RankReport run_checks() {
    for (const RankCheck& check : kRankChecks) {
        if (RankReport r = check.applies() ? check.problem() : RankReport{}; r.code != RankReportCode::NONE) {
            r.host = host_name();
            return r;
        }
    }
    return {RankReportCode::NONE, host_name(), ""};
}

}  // namespace

// Whether any check applies to this job: the same for every rank, since each decides from the launch line's
// environment (a TCP job has none, so it skips the cross-check and starts as fast as without it).
bool RankHostChecks::required() {
    return std::any_of(std::begin(kRankChecks), std::end(kRankChecks), [](const RankCheck& c) { return c.applies(); });
}

RankHostChecks::RankHostChecks(int rank, std::size_t world_size) :
    rank_(rank), local_(run_checks()), checks_(world_size), heard_(world_size), have_all_(world_size) {}

bool RankHostChecks::on_peer(const std::string& message) {
    int rank = -1, code = 0, used = 0;
    if (std::sscanf(message.c_str(), "check %d %d %n", &rank, &code, &used) == 2) {
        const std::string rest = message.substr(static_cast<size_t>(used));
        const size_t space = rest.find(' ');
        std::lock_guard<std::mutex> lock(mutex_);
        if (rank >= 0 && rank < static_cast<int>(checks_.size())) {
            checks_[rank] = {
                static_cast<RankReportCode>(code),
                rest.substr(0, space),
                space == std::string::npos ? "" : rest.substr(space + 1)};
            heard_[rank] = 1;
        }
        heard_more_.notify_all();
        return true;
    }
    if (std::sscanf(message.c_str(), "have-all %d", &rank) == 1) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (rank >= 0 && rank < static_cast<int>(have_all_.size())) {
            have_all_[rank] = 1;
        }
        heard_more_.notify_all();
        return true;
    }
    return false;
}

// The cross-check: send this rank's checks to every rank and wait for all of theirs, waking as each comes in. Re-sent
// every 200 ms, so a rank that connects late still gets them; "have-all" goes out as soon as this rank has every
// rank's, and the wait ends once every rank has said it. False on a timeout.
bool RankHostChecks::exchange(Broadcast broadcast, Interrupted interrupted) {
    using Clock = std::chrono::steady_clock;
    const size_t n = checks_.size();
    const std::string me = std::to_string(rank_);
    const std::string check = "check " + me + " " + std::to_string(static_cast<int>(local_.code)) + " " + local_.host +
                              (local_.detail.empty() ? "" : " " + local_.detail);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        checks_[rank_] = local_;
        heard_[rank_] = 1;
    }
    const auto deadline = Clock::now() + std::chrono::duration<double>(kCheckTimeoutS);
    auto resend = Clock::now();
    bool said_have_all = false;
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        const bool all = static_cast<size_t>(std::count(heard_.begin(), heard_.end(), 1)) == n;
        have_all_[rank_] = all ? 1 : 0;
        const bool done = all && static_cast<size_t>(std::count(have_all_.begin(), have_all_.end(), 1)) == n;
        const bool say_have_all = all && !said_have_all;
        const bool resend_now = Clock::now() >= resend;
        lock.unlock();  // broadcast() must not hold the lock: this rank's own event comes back through on_peer
        if (say_have_all) {
            broadcast("have-all " + me);  // sent before leaving: a rank waiting on this one's have-all gets it
            said_have_all = true;
        }
        if (done) {
            return true;
        }
        if (interrupted() || Clock::now() >= deadline) {
            return false;
        }
        if (resend_now) {
            broadcast(check);
            if (said_have_all) {
                broadcast("have-all " + me);
            }
            resend = Clock::now() + std::chrono::milliseconds(200);
        }
        lock.lock();
        heard_more_.wait_for(lock, std::chrono::milliseconds(20));
    }
}

// A failed rank reports its own check. The lowest healthy rank lists every failed or silent peer.
// Multi-rank jobs require PMIx so that every wrapper can agree before starting its program.
bool RankHostChecks::passed(
    const char* rank_name, bool connected, Broadcast broadcast, ReportFailure report_failure, Interrupted interrupted) {
    if (interrupted()) {
        return false;
    }
    std::vector<RankReport> all{local_};
    std::vector<char> heard{1};
    size_t me = 0;
    if (!connected && checks_.size() > 1) {
        // No PMIx connection: this rank cannot learn the others' checks, so it must not start alone (another rank's
        // failure would rerun the job, and this program's work with it).
        const RankReport alone{RankReportCode::RANK_NEVER_CHECKED, host_name(), "no PMIx connection to cross-check"};
        report_failure(describe(alone), alone);
        return false;
    }
    if (connected && rank_ >= 0 && static_cast<size_t>(rank_) < checks_.size()) {
        const bool complete = exchange(broadcast, interrupted);
        const bool stopped = !complete && interrupted();
        std::lock_guard<std::mutex> lock(mutex_);
        all = checks_;
        heard = heard_;
        me = static_cast<size_t>(rank_);
        const bool heard_all = std::find(heard.begin(), heard.end(), 0) == heard.end();
        if (stopped) {
            // A peer may send STOP immediately after seeing the complete set of failed checks.
            // Preserve that established verdict; cancellation while checks are missing simply ends the wait.
            const auto failed = [](const RankReport& check) { return check.code != RankReportCode::NONE; };
            if (!heard_all || std::none_of(all.begin(), all.end(), failed)) {
                return false;
            }
        } else if (!complete && heard_all) {
            // Every rank's checks came in but not every rank confirmed it had them all: a rank that times out stops
            // the job, so none may start. The ranks that never confirmed count as silent.
            for (size_t r = 0; r < heard.size(); ++r) {
                heard[r] = have_all_[r];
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
        return true;
    }
    if (local_.code != RankReportCode::NONE) {
        report_failure(describe(local_), local_);
    } else if (me == healthy) {
        if (!failed.empty()) {
            std::fprintf(
                stderr, "[rank %s] not starting the program: host checks failed: %s\n", rank_name, failed.c_str());
        }
        if (!silent.empty()) {
            const RankReport never{RankReportCode::RANK_NEVER_CHECKED, host_name(), "ranks " + silent};
            report_failure(describe(never), never);
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));  // allow all failed checks to reach the guard
    return false;
}

void prepare_roce_rank_env() {
    if (!on_roce()) {
        return;
    }
    // A RoCE rank registers its RDMA buffers in locked memory: a soft limit below the hard one (Slurm propagates the
    // submitting shell's, often 8 MB) only makes that fail.
    if (struct rlimit lim{}; ::getrlimit(RLIMIT_MEMLOCK, &lim) == 0) {
        lim.rlim_cur = lim.rlim_max;
        ::setrlimit(RLIMIT_MEMLOCK, &lim);
    }
    // ob1 over UCT: the BTL's memory domain is this host's usable RDMA device (the launch line cannot name it, the
    // devices differ between hosts), unless the line or the environment already chose one.
    if (btl_has_uct() && !g_roce_device.empty() && std::getenv("OMPI_MCA_btl_uct_memory_domains") == nullptr) {
        ::setenv("OMPI_MCA_btl_uct_memory_domains", g_roce_device.c_str(), 0);
    }
}

}  // namespace tt::scaleout
