// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <string_view>

// Opt-in switches for models/autoports/google_gemma_4_12b_it. The model's process sets them; when unset, every program
// that reads them is built exactly as before.
namespace ttnn::gemma4 {

inline bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::string_view(value) == "1";
}

// TTNN_GEMMA4_CHUNKED_KV_CHAINS=1: causal chunked (paged) SDPA without a sliding window forwards K/V chunks along the
// causal chains of the Q heads that share a KV head (as the non-paged causal op does), every Q chunk included: at a
// long prefix each Q chunk reads nearly the whole cache, so one DRAM read serves the group.
inline bool chunked_kv_chains() { return env_flag("TTNN_GEMMA4_CHUNKED_KV_CHAINS"); }

}  // namespace ttnn::gemma4
