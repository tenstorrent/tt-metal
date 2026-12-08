// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "tt_run_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>

#ifdef TT_RUN_RANK_HAS_PMIX
#include <pmix.h>
#include <pmix_tool.h>
#endif

namespace tt::scaleout {

bool parse_stop_grace(const char* value, double& grace, const char* source) {
    char* end = nullptr;
    const double seconds = std::strtod(value ? value : "", &end);
    if (!std::isfinite(seconds) || seconds <= 0.0 || *end != '\0') {
        std::fprintf(stderr, "%s requires a finite number of seconds greater than zero\n", source);
        return false;
    }
    grace = seconds;
    return true;
}

#ifdef TT_RUN_RANK_HAS_PMIX
const int kPeerEvent = PMIX_EXTERNAL_ERR_BASE - 4242;  // PMIx event carrying the "tt.peer" payload.

int connect_pmix_tool(const char* tool_namespace, const char* server_uri) {
    pmix_rank_t rank = 0;
    pmix_info_t init[3];
    PMIX_INFO_LOAD(&init[0], PMIX_TOOL_NSPACE, tool_namespace, PMIX_STRING);
    PMIX_INFO_LOAD(&init[1], PMIX_TOOL_RANK, &rank, PMIX_PROC_RANK);
    PMIX_INFO_LOAD(&init[2], PMIX_SERVER_URI, server_uri, PMIX_STRING);
    pmix_proc_t me;
    const auto rc = PMIx_tool_init(&me, init, 3);
    for (auto& info : init) {
        PMIX_INFO_DESTRUCT(&info);
    }
    return rc;
}
#endif

// Whether path is this user's own entry, not a symlink: the only kind read from the shared tmpdir.
bool is_owned_rendezvous_path(const char* path) {
    struct stat st{};
    return ::lstat(path, &st) == 0 && st.st_uid == ::getuid() && !S_ISLNK(st.st_mode);
}

// The host, for every line: RUNNER_NAME (a CI runner) when the kernel's name is a generic container one.
std::string host_name() {
    char host[256] = "?";
    ::gethostname(host, sizeof host - 1);
    const std::string name = host;
    const char* runner = std::getenv("RUNNER_NAME");
    const bool generic = name == "?" || name == "localhost" || name == "localhost.localdomain" || name == "mpirun-host";
    return generic && runner && *runner ? runner : name;
}

}  // namespace tt::scaleout
