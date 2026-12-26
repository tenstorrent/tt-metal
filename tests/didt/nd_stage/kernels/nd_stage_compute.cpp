// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Matmul probe: drives unpack -> FPU -> fp32 DEST -> packer L1 accumulation at high duty and leaves two
// 4-tile fp32 sums in cb_out per iteration, so a fault anywhere on that path persists into bytes the
// dataflow checker compares run-to-run.
//
// Compile-time args: cb_in0, cb_in1, cb_out, rt, ct, kt
// Runtime args:      n_iters, blocks

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

namespace {

// Half-sync fp32 DEST holds four tiles; one matmul block fills exactly that.
constexpr uint32_t DST_TILES = 4;

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t rt = get_compile_time_arg_val(3);
    constexpr uint32_t ct = get_compile_time_arg_val(4);
    constexpr uint32_t kt = get_compile_time_arg_val(5);
    static_assert(rt * ct == DST_TILES, "matmul block must fill DEST exactly");

    const uint32_t n_iters = get_arg_val<uint32_t>(0);
    const uint32_t blocks = get_arg_val<uint32_t>(1);

    // The inputs are pushed once by the checker and never popped: every iteration re-reads the same tiles.
    cb_wait_front(cb_in0, rt * kt);
    cb_wait_front(cb_in1, kt * ct);

    // The production spill path: every k-sweep packs a partial and the packer adds it onto the slot it
    // packed two blocks earlier (cb_out holds two slots, so blocks alternate between them).
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_block_init(cb_in0, cb_in1, 0, ct, rt, kt);
    for (uint32_t it = 0; it < n_iters; ++it) {
        for (uint32_t b = 0; b < blocks; ++b) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_block(cb_in0, cb_in1, k, k * ct, 0, 0, ct, rt, kt);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, DST_TILES);
            tile_regs_wait();
            pack_reconfig_l1_acc(b >= 2 ? 1 : 0);
            for (uint32_t i = 0; i < DST_TILES; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, DST_TILES);
        }
    }
    pack_reconfig_l1_acc(0);
}
