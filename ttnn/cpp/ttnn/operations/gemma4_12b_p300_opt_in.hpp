// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <string_view>

// Opt-in switches for agentic-models gemma_4_12b_it_p300 (gemma-4-12B-it on one P300). Its process sets them; when unset, every program
// that reads them is built exactly as before.
namespace ttnn::gemma4_12b_p300 {

inline bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::string_view(value) == "1";
}

// TTNN_GEMMA4_12B_P300_CHUNKED_KV_CHAINS=1: causal chunked (paged) SDPA without a sliding window forwards K/V chunks along the
// causal chains of the Q heads that share a KV head (as the non-paged causal op does), every Q chunk included: at a
// long prefix each Q chunk reads nearly the whole cache, so one DRAM read serves the group.
inline bool chunked_kv_chains() { return env_flag("TTNN_GEMMA4_12B_P300_CHUNKED_KV_CHAINS"); }

// TTNN_GEMMA4_12B_P300_CHUNKED_SINGLE_Q=1: causal chunked (paged) SDPA deals Q chunks to cores one at a time (zigzag order)
// instead of in zigzag pairs. Past the first chunk of a prompt (and with a sliding window, past the window) every Q
// chunk reads about the same number of K chunks, so pairs only coarsen the split: 8 heads x 32 Q chunks on 110 cores
// is 4 chunks on the busiest core in pairs, 3 singly.
inline bool chunked_single_q() { return env_flag("TTNN_GEMMA4_12B_P300_CHUNKED_SINGLE_Q"); }

}  // namespace ttnn::gemma4_12b_p300
