// user core, compute of the sparse attention (u_dsa.hpp). DEST: full sync, 8 fp32 tiles
#pragma once
#include "u_math.hpp"
#include "att_sfpu.hpp"
#include "u_user_cbs.hpp"
#include "u_give_up.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_uc.hpp"
#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
namespace ckernel::sfpu {
// the token's head weights (values 704.. of tile 3) times half of 1 / sqrt(16 x 128), because relu(x) = (x + |x|) / 2 -> row 0 of tile 4
inline void a_weights() {
    dst_reg[128] = vFloat(dst_reg[118]) * 0.011048543456039806f;
    dst_reg[129] = vFloat(dst_reg[119]) * 0.011048543456039806f;
}
// index query. tiles 0, 1: a face per bank, 4 parts of 64 values [4 x 16] below each other -> their sum, group = bank, in tile 2; odd banks are
// rotated (tile 3: cos, sin)
template <int b>
inline void a_index_bank() {
    vFloat x = dst_reg[8 * b], y = dst_reg[8 * b + 1];
    x = x + dst_reg[8 * b + 2]; y = y + dst_reg[8 * b + 3];
    x = x + dst_reg[8 * b + 4]; y = y + dst_reg[8 * b + 5];
    x = x + dst_reg[8 * b + 6]; y = y + dst_reg[8 * b + 7];
    if constexpr (b & 1) {
        dst_reg[64 + 2 * b] = x * dst_reg[96] - y * dst_reg[99];
        dst_reg[65 + 2 * b] = y * dst_reg[97] + x * dst_reg[98];
    } else {
        dst_reg[64 + 2 * b] = x;
        dst_reg[65 + 2 * b] = y;
    }
}
inline void a_index() { a_index_bank<0>(); a_index_bank<1>(); a_index_bank<2>(); a_index_bank<3>(); a_index_bank<4>(); a_index_bank<5>(); a_index_bank<6>(); a_index_bank<7>(); }
sfpi_inline vFloat a_exp16(vFloat x) {  // exp(x / 16) rounded to bf16 (exp_21f), as in d_c.hpp
    vFloat z = x * vConstFloatPrgm0 + 127.f;
    z = clamp(z, 0.0f, 255.0f);
    z = as<vFloat>(_float_to_int32_for_exp_21f_(z));
    vInt e = exexp(z, ExponentMode::Biased);
    vMag m = exman(z);
    vFloat f = convert<vFloat>(m, RoundMode::Nearest);
    f = (f * vConstFloatPrgm2 + vConstFloatPrgm1) * f + EXP_21F_C0;
    return convert<vFloat16b>(setexp(f, e), RoundMode::Nearest);
}
#if U_ROT > 1
// the query's rotary part (tiles 0, 1) -> U_ROT copies of it (tiles 2p, 2p + 1), copy p with the places p, p + U_ROT .. only, the others 0
inline void a_rotary_split() {
    for (int i = 0; i < 64; ++i) {
        const int odd = i & 1;
        vFloat x = dst_reg[i];
#if U_ROT == 4
        vFloat y = x;
        v_if((vConstTileId & 2) != 0) { x = 0.0f; }
        v_else { y = 0.0f; }
        v_endif;
        dst_reg[i + 64 * (odd + 2)] = y;
        dst_reg[i + 64 * (3 - odd)] = 0.0f;
#endif
        dst_reg[i + 64 * (1 - odd)] = 0.0f;
        dst_reg[i + 64 * odd] = x;
    }
}
#endif
// scores [32 heads x 32 tokens] -> exp(S / 16), 0 for the tokens from `valid` on
inline void a_exp(int valid) {
    for (int f = 0; f < 4; ++f) {
        const int lim = valid - 16 * (f & 1);
        for (int p = 0; p < 8; ++p) {
            vFloat y = a_exp16(dst_reg[0]);
            if (lim < 16) {
                v_if((vConstTileId & 14) >= lim - (p & 1)) { y = 0.0f; }
                v_endif;
            }
            dst_reg[0] = y;
            dst_reg++;
        }
    }
}
// tile 0: divisors of chip c in face c (rows = 8 heads), exp(sink) below those of chip 0 -> 1 / (their sum + sink), four heads a group, in
// groups 0, 1 and 2, 3 of every face of tile 2
template <int g>
inline void a_recip_group() {
    vFloat a = dst_reg[2 * g];
    a = a + dst_reg[8 + 2 * g];
    a = a + dst_reg[16 + 2 * g];
    a = a + dst_reg[24 + 2 * g];
    a = a + dst_reg[4 + 2 * g];
    vFloat y = approx_recip(a);
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    dst_reg[32 + 2 * g] = y;
}
inline void a_recip() {
    a_recip_group<0>();
    a_recip_group<1>();
    for (int f = 0; f < 8; ++f) {
        vFloat x = dst_reg[32], y = dst_reg[34];
        dst_reg[64 + 4 * f] = x;
        dst_reg[66 + 4 * f] = y;
    }
}
// tiles 2 c, 2 c + 1: pieces [8 heads x 16] of chip c, two to a face. Chips 0-2, then chip 3 at tiles 2, 3 and times the reciprocals of tile 7
inline void a_sum3() {
    for (int g = 0; g < 32; ++g) {
        vFloat x = (vFloat(dst_reg[0]) + dst_reg[64]) + dst_reg[128], y = (vFloat(dst_reg[1]) + dst_reg[65]) + dst_reg[129];
        dst_reg[0] = x;
        dst_reg[1] = y;
        dst_reg += 2;
    }
}
template <int r>
inline void a_last_tile() {
    for (int g = 0; g < 16; ++g) {
        vFloat f = dst_reg[r], x = (vFloat(dst_reg[0]) + dst_reg[64]) * f, y = (vFloat(dst_reg[1]) + dst_reg[65]) * f;
        dst_reg[0] = vFloat(convert<vFloat16b>(x, RoundMode::Nearest));
        dst_reg[1] = vFloat(convert<vFloat16b>(y, RoundMode::Nearest));
        dst_reg += 2;
    }
}
inline void a_last() { a_last_tile<224>(); a_last_tile<192>(); }
}  // namespace ckernel::sfpu
#endif
namespace d16 {
struct AttendC {
    uint32_t B, item, seq;
    void stamp_in(uint32_t k) const { UNPACK((*reinterpret_cast<volatile uint32_t*>(B + stamp_at(TR, item, k)) = now())); }
    void stamp_out(uint32_t k) const { PACK((ckernel::tensix_sync(), *reinterpret_cast<volatile uint32_t*>(B + stamp_at(TR, item, k)) = now())); }
    static inline void ready() { PACK((ckernel::tensix_sync())); }
    static inline void tell(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
    static inline void here(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
    static inline void readback() { ready(); tell(bnd::H_X); here(bnd::H_X); }
    static inline void to_pack() { tile_regs_commit(); tile_regs_wait(); }
    static inline void constants() {
        MATH((sfpi::vConstFloatPrgm0 = ckernel::sfpu::EXP_21F_ONE_LN2 / 16));
        MATH((sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_21F_C1));
        MATH((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
    }
    void index() const {
        begin_sfpu();
        tile_regs_acquire();
        load(B + UIQ, 0);
        load(B + UIQ + T32, 1);
        load(B + UROT, 3);
        BSFPU(a_index);
        to_pack();
        pack_reconfig_data_format<true>(A_IN1);
        wr_at(A_IN1, B + UIT);
        pack_tile<true>(2, A_IN1, 0);
        pack_reconfig_data_format<true>(bnd::C_O32);
        tile_regs_release();
    }
#if U_ROT > 1
    void rotary_split() const {
        begin_sfpu(A_IN1);
        pack_reconfig_data_format<true>(A_IN1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 2; ++t) { rd_at(A_IN1, B + UQT + (16 + t) * 2048); copy_tile(A_IN1, 0, t); }
        BSFPU(a_rotary_split);
        to_pack();
        for (uint32_t t = 0; t < 2 * U_ROT; ++t) { wr_at(A_IN1, B + UQM + t * 2048); pack_tile<true>(t, A_IN1, 0); }
        tile_regs_release();
        readback();
    }
#endif
    // S = Q . L^T of n units at once, their exponentials
    void scores(uint32_t units, uint32_t n, uint32_t valid) const {
        reconfig_full_operand<SrcOrder::Reverse>(A_IN0, A_IN1);
        pack_reconfig_data_format<true>(A_IN1);
        matmul_block_init(A_IN0, A_IN1, 1, n, 1, 1);
        UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(2048 >> 4, 18)));
        tile_regs_acquire();
#if U_ROT > 1
        for (uint32_t j = 0; j < 2 * U_ROT; ++j) {
            rd_at(A_IN0, B + UQM + j * 2048);
            rd_at(A_IN1, units + (16 + (j & 1)) * 2048);
            matmul_block(A_IN0, A_IN1, 0, 0, 0, 1, n, 1, 1);
        }
#endif
        for (uint32_t j = U_ROT > 1 ? 2 : 0; j < 18; ++j) {
            const uint32_t t = j < 2 ? 16 + j : j - 2;
            rd_at(A_IN0, B + UQT + t * 2048);
            rd_at(A_IN1, units + t * 2048);
            matmul_block(A_IN0, A_IN1, 0, 0, 0, 1, n, 1, 1);
        }
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((constants()));
        for (uint32_t k = 0; k < n; ++k) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::a_exp, k, VectorMode::RC_custom, valid - k * 32 > 32 ? 32 : (int)(valid - k * 32))));
        to_pack();
        for (uint32_t k = 0; k < n; ++k) { wr_at(A_IN1, B + UPT + k * 2048); pack_tile<true>(k, A_IN1, 0); }
        tile_regs_release();
        UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(2048 >> 4, 1)));
        readback();
    }
    // the n units' P . L (ct tiles from d on) or P . 1, onto the sums so far
    void product(uint32_t in1, uint32_t step, uint32_t n, uint32_t ct, uint32_t to, bool first) const {
        matmul_block_init(A_IN0, A_IN1, 0, ct, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) {
            rd_at(A_IN0, B + UPT + k * 2048);
            rd_at(A_IN1, in1 + k * step);
            matmul_block(A_IN0, A_IN1, 0, 0, 0, 0, ct, 1, 1);
        }
        to_pack();
        pack_reconfig_l1_acc(!first);
        for (uint32_t j = 0; j < ct; ++j) { wr_at(A_O32, to + j * T32); pack_tile<true>(j, A_O32, 0); }
        pack_reconfig_l1_acc(0);
        tile_regs_release();
    }
    void attend() const {
        here(QRD);
        stamp_in(0);
#if U_ROT > 1
        rotary_split();
#endif
        for (uint32_t b = 0;; ++b) {
            here(RD_A);
            here(RD_B);
            stamp_in(b ? 3 : 1);
            volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(B + UBD + (b & 1) * 16);
            const uint32_t t = vs::tag(seq, b + 1);
            [[maybe_unused]] const uint32_t t0 = now();
            do { ckernel::invalidate_data_cache(); } while (d[3] != t  // every thread reads it itself
#ifdef U_BAIL
                && !gave_up(t0, B + UBD + (b & 1) * 16 + 12, t)
#endif
            );
            const uint32_t n = d[0], valid = d[1], last = d[2], units = B + UUN + (b & 1) * BU * UNITB;
            if (n) scores(units, n, valid);
            reconfig_full_operand<SrcOrder::Reverse>(A_IN0, A_IN1);
            pack_reconfig_data_format<true>(A_O32);
            product(units, UNITB, n, 8, B + UOS, b == 0);
            product(units + 8 * 2048, UNITB, n, 8, B + UOS + 8 * T32, b == 0);
            product(B + UONES, 0, n, 1, B + UOS + 16 * T32, b == 0);
            ready();
            tell(FR_A);
            tell(FR_B);
            stamp_out(b ? 4 : 2);
            if (last) break;
        }
        // as bf16 for the owner chips
        readback();
        begin_sfpu();
        pack_reconfig_data_format<true>(A_IN1);
        for (uint32_t k = 0; k < 2; ++k) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 8; ++j) load(B + UOS + (k * 8 + j) * T32, j);
            to_pack();
            for (uint32_t j = 0; j < 8; ++j) { wr_at(A_IN1, B + UOB + (k * 8 + j) * 2048); pack_tile<true>(j, A_IN1, 0); }
            tile_regs_release();
        }
        ready();
        tell(FR_A);
        tell(FR_B);
    }
    // this chip's 8 heads: the four chips' sums / (exp(sink) + their divisors)
    void divide() const {
        stamp_out(5);
        here(RD_A);
        here(RD_B);
        stamp_in(6);
        begin_sfpu();
        pack_reconfig_data_format<true>(bnd::C_O32);
        tile_regs_acquire();
        load(B + UDT, 0);
        BSFPU(a_recip);
        to_pack();
        wr_at(bnd::C_O32, B + URC);
        pack_tile<true>(2, bnd::C_O32, 0);
        tile_regs_release();
        readback();
        pack_reconfig_data_format<true>(A_IN1);
        for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t from = B + UCH + k * OPK;
            begin_sfpu();
            tile_regs_acquire();
            load(B + URC, 7);
            begin_sfpu(A_IN1);
            for (uint32_t c = 0; c < 3; ++c)
                for (uint32_t i = 0; i < 2; ++i) { rd_at(A_IN1, from + c * 2 * OPK + i * 2048); copy_tile(A_IN1, 0, 2 * c + i); }
            BSFPU(a_sum3);
            for (uint32_t i = 0; i < 2; ++i) { rd_at(A_IN1, from + 6 * OPK + i * 2048); copy_tile(A_IN1, 0, 2 + i); }
            BSFPU(a_last);
            to_pack();
            for (uint32_t i = 0; i < 2; ++i) { wr_at(A_IN1, B + UOF + (k * 2 + i) * 2048); pack_tile<true>(i, A_IN1, 0); }
            tile_regs_release();
        }
        ready();
        tell(FR_A);
        tell(FR_B);
        pack_reconfig_data_format<true>(bnd::C_O32);
        begin_sfpu();
    }
};
}  // namespace d16
