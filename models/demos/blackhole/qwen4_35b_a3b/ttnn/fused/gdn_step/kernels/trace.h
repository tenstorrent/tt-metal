// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Perf timeline only (QWEN4_GDN_TRACE=1): wall-clock stamps collected in a local array and printed once at the end of
// the kernel (DPRINT, run with TT_METAL_DPRINT_CORES set); free when GDN_TRACE is not defined.
#pragma once
#include <cstdint>

#if defined(GDN_TRACE) && (defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC) || defined(UCK_CHLKC_PACK))
#include "api/debug/dprint.h"
namespace gdn_trace {
inline uint32_t buf[48];
inline uint32_t count = 0;
inline void stamp(uint32_t tag) {
    buf[count++] = tag;
    buf[count++] = *reinterpret_cast<volatile uint32_t*>(0xFFB121F0);
}
}  // namespace gdn_trace
#define GDN_STAMP(tag) gdn_trace::stamp(tag)
#define GDN_DUMP(name)                                                             \
    for (uint32_t gdn_i = 0; gdn_i < gdn_trace::count; gdn_i += 2) {               \
        DPRINT(name " {} {}\n", gdn_trace::buf[gdn_i], gdn_trace::buf[gdn_i + 1]); \
    }
#else
#define GDN_STAMP(tag)
#define GDN_DUMP(name)
#endif
