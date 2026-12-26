// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Unit stage stamps (measurement, named compile-time arg stamp_cb != 0xFF): a 128 B CB per unit core; the reader leaves
// its marks in the second 64 B, the writer appends them to its own and writes one 64 B row (halfprog::Stamps layout:
// words 0-14 marks, word 15 count) to row `page` of the stamps tensor (interleaved DRAM, 64 B pages).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace unit_stamps {

constexpr uint32_t stamp_cb = get_named_compile_time_arg_val("stamp_cb");
constexpr bool on = stamp_cb != 0xFF;
constexpr uint32_t reader_marks = 5;

struct Marks {
    uint32_t marks[15];
    uint32_t n = 0;
    FORCE_INLINE void mark() {
        if constexpr (on) {
            if (n < 15) {
                marks[n++] = get_timestamp_32b();
            }
        }
    }
    // reader: its marks into the CB's second 64 B
    FORCE_INLINE void leave() const {
        if constexpr (on) {
            volatile tt_l1_ptr uint32_t* out =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(stamp_cb) + 64);
            for (uint32_t i = 0; i < reader_marks; ++i) {
                out[i] = i < n ? marks[i] : 0;
            }
        }
    }
    // writer: own marks, then the reader's, to the stamps row
    FORCE_INLINE void flush(uint32_t stamps_addr, uint32_t page) {
        if constexpr (on) {
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(stamp_cb));
            for (uint32_t i = 0; i < reader_marks && n < 15; ++i) {
                marks[n++] = s[16 + i];
            }
            for (uint32_t i = 0; i < 15; ++i) {
                s[i] = i < n ? marks[i] : 0;
            }
            s[15] = n;
            const InterleavedAddrGen<true> rows = {.bank_base_address = stamps_addr, .page_size = 64};
            noc_async_write(get_write_ptr(stamp_cb), rows.get_noc_addr(page), 64);
            noc_async_write_barrier();
        }
    }
};

}  // namespace unit_stamps
