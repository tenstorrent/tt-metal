// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

namespace tt::scaleout {
inline constexpr double kDefaultStopGraceSeconds = 120.0;
bool parse_stop_grace(const char* value, double& grace, const char* source = "--stop-grace");
bool is_owned_rendezvous_path(const char* path);
std::string host_name();
#ifdef TT_RUN_RANK_HAS_PMIX
extern const int kPeerEvent;
int connect_pmix_tool(const char* tool_namespace, const char* server_uri);
#endif
}  // namespace tt::scaleout
