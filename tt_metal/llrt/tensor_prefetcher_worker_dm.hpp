// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstdlib>

namespace tt::llrt {

// Whether the DM firmware of every Quasar worker keeps one DM for the Tensor prefetcher
// (hostdev/tensor_prefetcher_worker.h), so user kernels get one DM fewer. Set by
// TT_METAL_TENSOR_PREFETCHER_WORKER_DM=1 and fixed for the process: the firmware build and every check on the user DM
// count read it, and they must agree.
inline bool tensor_prefetcher_worker_dm_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("TT_METAL_TENSOR_PREFETCHER_WORKER_DM");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// DMs of a Quasar worker that firmware keeps from user kernels: DM0 (ISR), DM1 (remapper) and, when enabled, the
// Tensor prefetcher DM.
inline uint32_t quasar_reserved_worker_dm_cores() { return tensor_prefetcher_worker_dm_enabled() ? 3 : 2; }

}  // namespace tt::llrt
