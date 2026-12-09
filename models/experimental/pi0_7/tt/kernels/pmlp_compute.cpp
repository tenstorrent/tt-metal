// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix gate|up + geglu (fused_pmlp.py): compute. x stays in its CB (k-major: tile (r, k) at k * Mt + r; chunks are
// waited for cumulatively and never popped until the end). Per weight pair (gate column, up column; tile (k, c) at
// 2k + c in the ring CB), rows in blocks of up to 2: the math thread accumulates the block's 2 x rows outputs over all
// of K in one fp32 DST half (matmul_block, ct 2) and hands the half over; the pack thread then runs the epilogue on
// the SFPU, h = gelu_tanh(gate) * up (gelu_mul below, which also zeroes the up tile: only gate tiles are packed, and
// the packer clears only what it packs), and packs h, while the math thread already accumulates the next block in the
// other half (the stock matmul's pack-thread fused activation, bmm_large_block_zm_fused_bias_activation.cpp).
// Compile-time args: Mt, Kt, KX, KW. Runtime args: n_pairs
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/gelu.h"

#ifdef TRISC_PACK
#include "sfpi.h"
namespace ckernel::sfpu {
// dst tile g <- gelu_tanh(g) * u, dst tile u (u_off SFPI rows further) <- 0. gelu_tanh(x) = x sigmoid(z) with
// z = 2 sqrt(2/pi) (x + 0.044715 x^3), since 0.5 (1 + tanh(z / 2)) == sigmoid(z): t = exp(-|z|) = 2^f 2^-k
// (k = round(|z| log2 e) <= 126, |f| <= 0.5, 2^f by a degree-4 minimax polynomial, rel err 3e-6), sigmoid(|z|) =
// 1 / (1 + t) (hardware reciprocal estimate + one Newton step), sigmoid(z) = t / (1 + t) for z < 0.
inline void gelu_mul(int u_off) {
#pragma GCC unroll 4
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat z = (x * x * (1.5957691216f * 0.044715f) + 1.5957691216f) * x;
        sfpi::vFloat a = sfpi::min(sfpi::abs(z) * 1.4426950409f, 126.0f);
        sfpi::vMag m = sfpi::convert<sfpi::vUInt8>(a, sfpi::RoundMode::Nearest);
        sfpi::vInt k = m;
        sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest) - a;
        sfpi::vFloat p = (((9.570105e-3f * f + 5.591786e-2f) * f + 0.24024744f) * f + 0.69312179f) * f + 0.99999928f;
        sfpi::vInt e = 127 - k;
        sfpi::vFloat t = p * sfpi::setexp(sfpi::vFloat(0.0f), e);
        sfpi::vFloat d1 = t + 1.0f;
        sfpi::vFloat r = sfpi::approx_recip(d1);
        r = r * (-d1 * r + 2.0f);
        v_if(z < 0.0f) { r = r * t; }
        v_endif;
        sfpi::dst_reg[0] = x * r * sfpi::dst_reg[u_off];
        sfpi::dst_reg[u_off] = 0.0f;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KX = get_compile_time_arg_val(2);
    constexpr uint32_t KW = get_compile_time_arg_val(3);
    constexpr uint32_t RB = 2;  // rows per DST block: 2 columns x 2 rows = one fp32 DST half
    const uint32_t n_pairs = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_w = 1, cb_out = 16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    gelu_tanh_tile_init_pack();  // the SFPU setup (address modes) for pack-thread SFPU calls
    uint32_t x_ready = 0;        // x tiles known to be in
    for (uint32_t p = 0; p < n_pairs; ++p) {
        for (uint32_t r0 = 0; r0 < Mt; r0 += RB) {
            const uint32_t rt = Mt - r0 < RB ? Mt - r0 : RB;
            if (rt != RB || r0 == 0) {
                matmul_block_init(cb_x, cb_w, 0, 2, rt, 1);
            }
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                if (k % KW == 0) {
                    cb_wait_front(cb_w, (k + KW) * 2);  // cumulative within the pair: popped after its last block
                }
                if (x_ready < (k + 1) * Mt) {
                    x_ready = (k / KX + 1) * KX * Mt;
                    cb_wait_front(cb_x, x_ready);
                }
                matmul_block(cb_x, cb_w, k * Mt + r0, k * 2, 0, false, 2, rt, 1);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, rt);
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG,
                semaphore::t6_sem(semaphore::MATH_PACK),
                p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            for (uint32_t r = 0; r < rt; ++r) {
                PACK(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    DST_SYNC_MODE, DST_ACCUM_MODE, gelu_mul, 2 * r, VectorMode::RC, 32));
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t r = 0; r < rt; ++r) {
                pack_tile(2 * r, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, rt);
        }
        cb_pop_front(cb_w, Kt * 2);
    }
    cb_wait_front(cb_x, Mt * Kt);
    cb_pop_front(cb_x, Mt * Kt);
}
