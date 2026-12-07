// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk — base address of piece k, shared by the writers.
//
// common (windowed == false): piece k's address is common runtime arg k (P words per kernel).
// windowed (Refinement 2b, P above the common-arg budget): the core's work walks pieces in
// piece-major order, so it touches the contiguous piece range [k0, k1]; only those addresses
// travel, as per-core runtime args [addr_off + (k - k0)], k0 at per-core arg addr_off - 1.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace g6_chunk {

template <bool windowed, uint32_t addr_off>
struct PieceAddr {
    uint32_t k0 = 0;
    PieceAddr() {
        if constexpr (windowed) {
            k0 = get_arg_val<uint32_t>(addr_off - 1);
        }
    }
    uint32_t operator()(uint32_t k) const {
        if constexpr (windowed) {
            return get_arg_val<uint32_t>(addr_off + (k - k0));
        } else {
            return get_common_arg_val<uint32_t>(k);
        }
    }
};

}  // namespace g6_chunk
