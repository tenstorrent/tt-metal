// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_prefill_common.hpp"

namespace cascade_prefill {
inline void zero_after(uint32_t tile, uint32_t rows) {
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t base = f / 2 * 16;
        const uint32_t used = rows > base ? minimum(rows - base, 16) : 0;
        for (uint32_t i = 32 * used; i < 512; i += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tile + f * 512 + i, minimum(MEM_ZEROS_SIZE, 512 - i));
        }
    }
}

}  // namespace cascade_prefill
