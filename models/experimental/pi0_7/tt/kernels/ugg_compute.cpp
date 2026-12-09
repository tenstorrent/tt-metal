// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused [up | gate] matmul + geglu: compute. One DST block holds the Mt x 2*NCOL outputs (up columns, then gate
// columns) accumulated over K with matmul_block as each h chunk arrives (h k-major: tile (r, k) at k * Mt + r, so the
// row stride passed to matmul_block is 1); then gelu_tanh on the gate tiles and up * gelu(gate) on the SFPU, all in
// fp32 DST, and the Mt x NCOL results are packed once. Needs Mt * 2 * NCOL <= 8 (fp32, full-sync DST).
// With GEGLU = 0 it is a plain matmul: NCOL columns per core, packed as accumulated (fused_mm64.py).
// Compile-time args: Mt, Kt, NCOL, KC, GEGLU
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/gelu.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t NCOL = get_compile_time_arg_val(2);
    constexpr uint32_t KC = get_compile_time_arg_val(3);
    constexpr uint32_t GEGLU = get_compile_time_arg_val(4);
    constexpr uint32_t CT = GEGLU ? 2 * NCOL : NCOL;
    static_assert(Mt * CT <= 8, "outputs must fit one fp32 full-sync DST");
    constexpr uint32_t cb_h = 0, cb_w = 1, cb_out = 16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_h, cb_w, cb_out);
    matmul_block_init(cb_h, cb_w, 0, CT, Mt, 1);
    cb_wait_front(cb_w, Kt * CT);
    tile_regs_acquire();
    for (uint32_t c = 0; c < Kt / KC; ++c) {
        cb_wait_front(cb_h, (c + 1) * KC * Mt);  // cumulative: chunks are never popped until the end
        for (uint32_t k = c * KC; k < (c + 1) * KC; ++k) {
            matmul_block(cb_h, cb_w, k * Mt, k * CT, 0, 0, CT, Mt, 1);
        }
    }
    if constexpr (GEGLU) {
        gelu_tanh_tile_init();
        for (uint32_t r = 0; r < Mt; ++r) {
            for (uint32_t c = 0; c < NCOL; ++c) {
                gelu_tanh_tile(r * CT + NCOL + c);
            }
        }
        mul_binary_tile_init();
        for (uint32_t r = 0; r < Mt; ++r) {
            for (uint32_t c = 0; c < NCOL; ++c) {
                mul_binary_tile(r * CT + c, r * CT + NCOL + c, r * CT + c);
            }
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, Mt * NCOL);
    tile_regs_wait();
    for (uint32_t r = 0; r < Mt; ++r) {
        for (uint32_t c = 0; c < NCOL; ++c) {
            pack_tile(r * CT + c, cb_out);
        }
    }
    tile_regs_release();
    cb_push_back(cb_out, Mt * NCOL);
    cb_pop_front(cb_h, Mt * Kt);
    cb_pop_front(cb_w, Kt * CT);
}
