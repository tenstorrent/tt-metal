// owner of 64 hidden values, compute: sums the partial results that arrive, and its part of every layer boundary
#include "bnd_compute.hpp"
#include "dec.hpp"
using namespace bnd;  // CB ids
constexpr uint32_t C_F16 = 12, C_B32 = 13;
inline void next(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void done() { cb_reserve_back(H_STATS, 1); cb_push_back(H_STATS, 1); }
inline void to_l1() { tile_regs_commit(); tile_regs_wait(); }
inline void readback() {  // what was packed is read by the unpacker of this core
    PACK((ckernel::tensix_sync()));
    cb_reserve_back(H_X, 1);
    cb_push_back(H_X, 1);
    next(H_X);
}
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE), items = get_common_arg_val<uint32_t>(dec::A_ITEMS),
                   ntab = get_common_arg_val<uint32_t>(dec::A_TABLE), chip = get_common_arg_val<uint32_t>(dec::A_CHIP), me = get_arg_val<uint32_t>(0);
    invalidate_l1_cache();
    volatile uint32_t* state = reinterpret_cast<volatile uint32_t*>(B + dec::STATE + 32 * dec::TR);
    const uint32_t item0 = state[7];
    compute_kernel_hw_startup(C_DST, C_O32);
    uint32_t ex = state[0];  // fabric exchanges so far: which buffer P holds this one
    auto sum_in = [&]() {
        next(H_P);
        begin_sfpu();
        tile_regs_acquire();
        load(B + dec::IN, 0);
        load(B + dec::IN + T32, 1);
        BSFPU(owner_sum);
    };
    auto out16 = [&](uint32_t addr) {
        to_l1();
        pack_reconfig_data_format<true>(C_P);
        wr_at(C_P, addr);
        pack_tile<true>(2, C_P, 0);
        tile_regs_release();
        done();
    };
    auto chips = [&](uint32_t e, uint32_t dst) {  // the four chips' parts of exchange e
        begin_sfpu(C_P);
        rd_at(C_P, B + dec::P + e % dec::GENS * 512);
        copy_tile(C_P, 0, dst);
    };
    auto out_v = [&](uint32_t j) {  // tile 0 = streams (and a, o below them), tile 1 = the same rounded for the matmul
        to_l1();
        pack_reconfig_data_format<true>(C_O32);
        wr_at(C_O32, B + dec::V + j * T32);
        pack_tile<true>(0, C_O32, 0);
        wr_at(C_O32, B + dec::VR + j * T32);
        pack_tile<true>(1, C_O32, 0);
        tile_regs_release();
    };
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(B + dec::TABLE + item % ntab * 32);
        const uint32_t kind = t[dec::T_KIND], sub = t[dec::T_SUB], C = B + dec::CONSTS + t[dec::T_CONST] * dec::CONST_BYTES, N = B + dec::NX + (item & 1) * 8192;
        if (kind == dec::HEAD) {
            ++ex;
            continue;
        }
        if (kind == dec::START) {
            next(H_P);
            for (uint32_t j = 0; j < 2; ++j) {
                tile_regs_acquire();
                begin_sfpu(C_P);
                rd_at(C_P, B + dec::X + 128 * me);
                copy_tile(C_P, 0, 1);
                if (j) BSFPU(owner_start<1>) else BSFPU(owner_start<0>)
                out_v(j);
            }
        } else if (kind == dec::ENG) {
            next(H_P);  // this chip's part of the projections
            begin_sfpu();
            tile_regs_acquire();
            load(B + dec::EI, 0);
            load(B + dec::EB4 + sub * T32, 1);
            BSFPU(eng_bias);
            to_l1();
            pack_reconfig_data_format<true>(C_B32);
            wr_at(C_B32, B + dec::ES);
            pack_tile<true>(0, C_B32, 0);
            tile_regs_release();
            done();
            next(H_P);  // all five exchanges are here
            tile_regs_acquire();
            chips(ex, 1); BSFPU(eng_take<0>);
            chips(ex + 1, 1); BSFPU(eng_take<1>);
            chips(ex + 2, 1); BSFPU(eng_take<2>);
            chips(ex + 3, 1); BSFPU(eng_take<3>);
            chips(ex + 4, 1); BSFPU(eng_take<4>);
            begin_sfpu();
            load(B + dec::ECE + sub * T32, 0);
            load(B + dec::V, 3);
            load(B + dec::V + T32, 1);
            BSFPU(eng_dots);
            to_l1();
            pack_reconfig_data_format<true>(C_O32);
            wr_at(C_O32, B + dec::ES);
            pack_tile<true>(2, C_O32, 0);
            tile_regs_release();
            PACK((ckernel::tensix_sync()));
            done();
            ex += 5;
            next(H_K);
            for (uint32_t j = 0; j < 2; ++j) {
                tile_regs_acquire();
                load(B + dec::V + j * T32, 0);
                load(B + dec::K, 1);
                load(B + dec::ES, 2);
                load(B + dec::ECE + sub * T32, 3);
                if (j) BSFPU(eng_add<1>) else BSFPU(eng_add<0>)
                out_v(j);
            }
        } else {
#ifdef Q_XCHG
            if (kind == dec::SWA || kind == dec::DSA) ++ex;
#endif
            if (kind == dec::MOE) {
                if (me < 8) {  // latent in (6 owners), routing scores (2)
                    sum_in();
                    if (me < 6) {
                        out16(B + dec::PO);
                    } else {
                        begin_sfpu(C_F16);
                        rd_at(C_F16, B + dec::BIAS + sub * 256);
                        copy_tile(C_F16, 0, 3);
                        BSFPU(owner_scores);
                        to_l1();
                        pack_reconfig_data_format<true>(C_F16);
                        wr_at(C_F16, B + dec::PO);
                        pack_tile<true>(2, C_F16, 0);
                        tile_regs_release();
                        done();
                    }
                }
                ++ex;
                if (me < 24) {  // sum of the routed experts
                    sum_in();
                    out16(B + dec::PO);
                    if (me / 6 == chip) {
                        next(H_P);
                        tile_regs_acquire();
                        chips(ex, 1);
                        BSFPU(owner_sum4);
                        out16(B + dec::XO);
                    }
                }
                ++ex;
                next(H_P);
                begin_sfpu();
                tile_regs_acquire();
                load(B + dec::IN2, 0);
                BSFPU(owner_sum9);
            } else {
                sum_in();
            }
            out16(B + dec::PO);
            next(H_P);
            for (uint32_t j = 0; j < 2; ++j) {
                tile_regs_acquire();
                chips(ex, 1);
                begin_sfpu();
                load(B + dec::V + j * T32, 0);
                load(N + j * T32, 2);
                if (j) BSFPU(owner_a<1>) else BSFPU(owner_a<0>)
                out_v(j);
            }
            ++ex;
        }
        // products of the streams with themselves and with the next mix (bnd.hpp)
        readback();
        reconfig_full_operand<SrcOrder::Reverse>(C_16, C_32);
        pack_reconfig_data_format<true>(C_O16);
        matmul_block_init(C_16, C_32, 1, 1, 1, 2);
        rd_at(C_16, B + dec::VR);
        tile_regs_acquire();
        rd_at(C_32, B + dec::VR);
        for (uint32_t j = 0; j < 2; ++j) matmul_block(C_16, C_32, 2 * j, j, 0, 1, 1, 1, 2);
        rd_at(C_32, C + dec::C_F);
        for (uint32_t j = 0; j < 2; ++j) matmul_block(C_16, C_32, 2 * j, j, 1, 1, 1, 1, 2);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        BSFPU(owner_f);
        to_l1();
        wr_at(C_O16, B + dec::G);
        pack_tile<true>(0, C_O16, 0);
        wr_at(C_O16, B + dec::FO);
        pack_tile<true>(1, C_O16, 0);
        tile_regs_release();
        done();

        begin_sfpu();
        next(H_K);
        for (uint32_t j = 0; j < 2; ++j) {
            tile_regs_acquire();
            load(B + dec::V + j * T32, 0);
            load(B + dec::K, 1);
            load(N + j * T32, 2);
            BSFPU(owner_b);
            to_l1();
            pack_reconfig_data_format<true>(C_OX);
            wr_at(C_OX, B + dec::XO + j * 64);
            pack_tile<true>(3, C_OX, 0);
            done();
            pack_reconfig_data_format<true>(C_O32);
            wr_at(C_O32, B + dec::V + j * T32);
            pack_tile<true>(0, C_O32, 0);
            tile_regs_release();
        }
    }
    PACK((state[0] = ex));
    PACK((state[7] = item0 + items));
}
