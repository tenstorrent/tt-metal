// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Test helper (simulator): packs the first 4 DEST tiles of BOTH halves exactly as it finds them at kernel start (no
// zeroing, no math), 8 bf16 tiles in all, through cb_out to dest_probe_writer.cpp: shows whether a DEST left dirty by
// the previous program (dest_dirty.cpp) is still dirty when the next program starts. compile args: [cb_out, junk bits]:
// junk bits != 0 first dirties both halves in THIS kernel the way dest_dirty.cpp does (the detector's positive control)
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t junk_bits = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(cb_out, cb_out);
    if constexpr (junk_bits != 0) {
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
            PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
        }
    }
    for (uint32_t half = 0; half < 2; ++half) {
        tile_regs_acquire();
        tile_regs_commit();
        cb_reserve_back(cb_out, 4);
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) {
            pack_tile(t, cb_out, t);
        }
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }
}
