// user core, compute: sums of histograms, on the word of the data-movement RISC (v_u.hpp): CMD [2] = faces (0: the item is done) | (1 + the input face that the sums of the result's rows go to) << 8, from, to, tag
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/bnd_compute.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_map.h"
#ifndef V_GIVE_UP
#define V_GIVE_UP(t0, a, v) false
#endif
#ifdef TRISC_MATH
namespace vsum {
using namespace ckernel;
inline void add_faces(uint32_t n) {  // faces 0 .. n - 1 of DEST -> face 28 (tile 7)
    constexpr auto IN = InstrModLoadStore::INT32;
    for (uint32_t p = 0; p < 16; p += 2) {
        TT_SFPLOAD(p_sfpu::LREG0, IN, ADDR_MOD_7, p);
        for (uint32_t f = 1; f < n; ++f) {
            TT_SFPLOAD(p_sfpu::LREG1, IN, ADDR_MOD_7, f * 16 + p);
            TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
        }
        TT_SFPSTORE(p_sfpu::LREG0, IN, ADDR_MOD_7, 448 + p);
    }
}
template <uint32_t P>
inline void add_row() {  // four rows of face 28, two counts in a word -> their sums in every even column of face 24
    constexpr auto IN = InstrModLoadStore::INT32;
    TTI_SFPLOAD(p_sfpu::LREG0, IN, ADDR_MOD_7, 448 + P);
    TTI_SFPLOAD(p_sfpu::LREG1, IN, ADDR_MOD_7, 450 + P);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG3, 0);
    TTI_SFPSHFT((-16) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPSHFT((-16) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);
    TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG2, 0);
    TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG3, 0);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, 4);
    TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG0, 4);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
#define V_ROT                                                      \
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 3);              \
    TTI_SFPNOP;                                                    \
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
    V_ROT V_ROT V_ROT V_ROT V_ROT V_ROT V_ROT
    TTI_SFPSTORE(p_sfpu::LREG0, IN, ADDR_MOD_7, 384 + P);
}
inline void add_rows() {
    TTI_SFPLOADI(p_sfpu::LREG4, 2, 0xFFFF);
    add_row<0>();
    add_row<4>();
    add_row<8>();
    add_row<12>();
}
}  // namespace vsum
#endif
namespace vs {
// needs DEST in full sync, 8 tiles of 32 bits
void sums(uint32_t seq) {
    const uint32_t C = get_common_arg_val<uint32_t>(V_ARG0 + A_VU) + CMD;
    reconfig_full_operand_srca(C_INT);
    copy_init(C_INT);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    pack_reconfig_data_format<true>(C_INTO);
    for (uint32_t i = 1; ; ++i) {
        volatile uint32_t* c = reinterpret_cast<volatile uint32_t*>(C + (i & 1) * 16);
        [[maybe_unused]] const uint32_t t0 = now();
        // every thread reads the command itself. A place is used again after a sum in between, for which all three were here
        do { ckernel::invalidate_data_cache(); } while (c[3] != tag(seq, i) && !(V_GIVE_UP(t0, C + (i & 1) * 16 + 12, tag(seq, i))));
        const uint32_t n = c[0] & 63, rows = c[0] >> 8, from = c[1], to = c[2];
        if (!n) return;
        {
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; k += 4) {
                rd_at(C_INT, from + k * 1024);
                copy_tile(C_INT, 0, k >> 2);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(vsum::add_faces, 0, VectorMode::RC_custom, n)));
            if (rows) MATH((_llk_math_eltwise_unary_sfpu_params_(vsum::add_rows, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            wr_at(C_INTO, to);
            pack_tile<true>(7, C_INTO, 0);
            if (rows) {
                wr_at(C_INTO, from + (rows - 1) * 1024);
                pack_tile<true>(6, C_INTO, 0);
            }
            tile_regs_release();
            PACK((ckernel::tensix_sync()));
            cb_reserve_back(VR, 1);
            cb_push_back(VR, 1);
        }
    }
}
}  // namespace vs
