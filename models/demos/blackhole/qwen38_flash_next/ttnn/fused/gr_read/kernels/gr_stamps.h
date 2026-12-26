// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GR stage stamps (measurement, ttnn/fused/gr_stamps.py): with GR_STAMPS defined (the DRAM address of a one-page
// buffer in bank 0) a data-movement RISC keeps up to 15 wall-clock marks and flushes them as one 64 B row, page
// ((GR_STAMP_PROG * 16 + logical y) * 16 + logical x) * 2 + (1 on BRISC, 0 on NCRISC), word 15 = mark count, staged
// through its half of the program's 128 B stamp CB GR_STAMP_CB.  Without GR_STAMPS every call compiles to nothing.

#pragma once

#ifdef GR_STAMPS

#include "api/dataflow/dataflow_api.h"

namespace gr_stamps {

inline uint32_t marks[15];
inline uint32_t count;

FORCE_INLINE void mark() {
    if (count < 15) {
        marks[count++] = get_timestamp_32b();
    }
}

FORCE_INLINE void begin() {
    count = 0;
    mark();
}

FORCE_INLINE void flush() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t half = 1;
#else
    constexpr uint32_t half = 0;
#endif
    const uint32_t scratch = get_write_ptr(GR_STAMP_CB) + half * 64;
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t i = 0; i < 15; ++i) {
        words[i] = i < count ? marks[i] : 0;
    }
    words[15] = count;
    const uint32_t page = ((GR_STAMP_PROG * 16 + get_absolute_logical_y()) * 16 + get_absolute_logical_x()) * 2 + half;
    noc_async_write(scratch, get_noc_addr_from_bank_id<true>(0, GR_STAMPS + page * 64), 64);
    noc_async_write_barrier();
}

}  // namespace gr_stamps

#define GRS_BEGIN() gr_stamps::begin()
#define GRS_MARK() gr_stamps::mark()
#define GRS_FLUSH() gr_stamps::flush()

#else

#define GRS_BEGIN()
#define GRS_MARK()
#define GRS_FLUSH()

#endif
