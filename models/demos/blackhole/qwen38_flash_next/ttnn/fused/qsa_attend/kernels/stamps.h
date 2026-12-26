// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend stage stamps (measurement; data-movement kernels only): up to 15 AICLK marks per RISC, staged in this
// RISC's 64 B half of CB_STAMP and flushed to one single-page DRAM buffer (bank 0) at the named compile-time arg
// `stamps`, page ((y * 8 + x) * 2 + which) * 64 for logical core (x, y); word 15 = the mark count. `stamps` 0 (the
// model) compiles every call away.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"

namespace qsa_attend {

constexpr uint32_t STAMP_BASE = get_named_compile_time_arg_val("stamps");

struct StageStamps {
    uint32_t l1 = 0, n = 0, which = 0;
    explicit StageStamps(uint32_t w) : which(w) {
        if constexpr (STAMP_BASE != 0) {
            l1 = get_write_ptr(CB_STAMP) + w * 64;
        }
    }
    FORCE_INLINE void mark() {
        if constexpr (STAMP_BASE != 0) {
            if (n < 15) {
                halfprog::word(l1)[n++] = get_timestamp_32b();
            }
        }
    }
    FORCE_INLINE void flush() {
        if constexpr (STAMP_BASE != 0) {
            halfprog::word(l1)[15] = n;
            const uint32_t page = ((get_absolute_logical_y() * 8 + get_absolute_logical_x()) * 2 + which) * 64;
            noc_async_write(l1, get_noc_addr_from_bank_id<true>(0, STAMP_BASE + page), 64);
            noc_async_write_barrier();
        }
    }
};

}  // namespace qsa_attend
