// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Test helper (simulator): leaves BOTH DEST halves (FP32 DEST: 4 tiles each) holding a junk value: each half is
// released WITHOUT the pack's ZEROACC (_llk_pack_dest_section_done_ with clear_dest = false), so the MATH_PACK credit
// is balanced (the next program's _llk_math_pack_sync_init_ spins while it is > 0: a half left committed would hang it)
// but DEST stays dirty: the state a kernel finds after an abnormal stop of the previous program (custom_mm audit 2
// finding 5; the simulator starts with a zero DEST, so without this the xg / xd reliance on a zero DEST at acquire is
// invisible). Not used by any production path. compile args: [cb (one bf16 tile format, only for the hw startup), junk
// bits]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t junk_bits = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(cb, cb);
    fill_tile_init();
    float junk;
    __builtin_memcpy(&junk, &junk_bits, sizeof(junk));
    for (uint32_t half = 0; half < 2; ++half) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) {
            fill_tile(t, junk);
        }
        tile_regs_commit();
        tile_regs_wait();
        PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));  // no ZEROACC
    }
}
