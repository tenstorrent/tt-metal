// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Probe: cycles per weight tile of a [1 tile row, KT] x [KT, CT] matmul from L1, REP times over the same tiles,
// accumulated in DEST, packed once per ACC blocks. MODE 0: matmul_block; 1: custom_mm_block (LoFi).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/experimental/custom_mm.h"
constexpr uint32_t MODE = get_compile_time_arg_val(0), CT = get_compile_time_arg_val(1), KT = get_compile_time_arg_val(2);
constexpr uint32_t REP = get_compile_time_arg_val(3), ACC = get_compile_time_arg_val(4);
void kernel_main() {
    const uint32_t res = get_arg_val<uint32_t>(0);
    constexpr uint32_t A = 0, W = 1, O = 2;
    if constexpr (MODE == 0) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(A, W, O);
        matmul_block_init(A, W, 0, CT, 1, KT);
    } else {
        custom_mm_block_init<false, CustomMmDestLayout::Default, DST_ACCUM_MODE>(A, W, O, CT);
    }
    cb_reserve_back(A, KT); cb_push_back(A, KT);
    cb_reserve_back(W, KT * CT); cb_push_back(W, KT * CT);
    cb_wait_front(A, KT); cb_wait_front(W, KT * CT);
    PACK(({ tensix_sync(); reinterpret_cast<volatile uint32_t*>(res)[0] = (uint32_t)ckernel::read_wall_clock(); }));
    for (uint32_t r = 0; r < REP; r += ACC) {
        tile_regs_acquire();
        for (uint32_t a = 0; a < ACC; ++a) {
            if constexpr (MODE == 0) {
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(A, W, k, k * CT, 0, 0, CT, 1, KT);
                }
            } else {
                custom_mm_block<CustomMmDestLayout::Default>(A, W, 0, 0, 0, KT, CT);
            }
        }
        tile_regs_commit();
        cb_reserve_back(O, CT);
        tile_regs_wait();
        for (uint32_t i = 0; i < CT; ++i) pack_tile(i, O);
        tile_regs_release();
        cb_push_back(O, CT); if (r + ACC < REP) { cb_wait_front(O, CT); cb_pop_front(O, CT); }
    }
    PACK(({ tensix_sync(); reinterpret_cast<volatile uint32_t*>(res)[1] = (uint32_t)ckernel::read_wall_clock(); }));
}
