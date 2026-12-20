// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#ifdef TT_RUN_RANK_HAS_PMIX
#include <pmix.h>
#include <cstring>
#endif

namespace tt::scaleout {
inline constexpr double kDefaultStopGraceSeconds = 120.0;
bool parse_stop_grace(const char* value, double& grace, const char* source = "--stop-grace");
bool is_owned_rendezvous_path(const char* path);
std::string read_tool_uri(const std::string& path);
std::string host_name();
#ifdef TT_RUN_RANK_HAS_PMIX
extern const int kPeerEvent;
inline constexpr char kPeerPayload[] = "tt.peer";
inline constexpr char kReportPayload[] = "tt.report";

// Subscribe to one string field of a rank event. The blocking PMIx call returns a handler ID on success.
template <const char* Field, void (*Receive)(const char*)>
pmix_status_t subscribe_rank_events() {
    auto receive = [](size_t,
                      pmix_status_t,
                      const pmix_proc_t*,
                      pmix_info_t info[],
                      size_t ninfo,
                      pmix_info_t*,
                      size_t,
                      pmix_event_notification_cbfunc_fn_t done,
                      void* cbdata) {
        for (size_t i = 0; i < ninfo; ++i) {
            if (info[i].value.type == PMIX_STRING && std::strcmp(info[i].key, Field) == 0) {
                Receive(info[i].value.data.string);
            }
        }
        if (done != nullptr) {
            done(PMIX_EVENT_ACTION_COMPLETE, nullptr, 0, nullptr, nullptr, cbdata);
        }
    };
    pmix_status_t code = kPeerEvent;
    const auto rc = PMIx_Register_event_handler(&code, 1, nullptr, 0, receive, nullptr, nullptr);
    return rc < 0 ? rc : PMIX_SUCCESS;
}

// A namespace targets that job's ranks. A launcher tool can target every rank on its server.
pmix_status_t signal_ranks(int32_t signal, const char* job_namespace = nullptr);
int connect_pmix_tool(const char* tool_namespace, const char* server_uri);
#endif
}  // namespace tt::scaleout
