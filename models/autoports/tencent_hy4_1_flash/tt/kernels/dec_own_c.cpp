// owner of 64 hidden values, compute: sums the partial results that arrive, and its part of every layer boundary
#include "bnd_compute.hpp"
#include "dec.hpp"
using namespace bnd;  // CB ids
constexpr uint32_t C_F16 = 12;
inline void next(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void done() { cb_reserve_back(H_STATS, 1); cb_push_back(H_STATS, 1); }
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE), item0 = get_common_arg_val<uint32_t>(dec::A_ITEM0), items = get_common_arg_val<uint32_t>(dec::A_ITEMS),
                   ntab = get_common_arg_val<uint32_t>(dec::A_TABLE), chip = get_common_arg_val<uint32_t>(dec::A_CHIP), me = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(C_DST, C_O32);
    uint32_t ex = 0;  // fabric exchanges so far: which of the two buffers P holds this one
    auto sum_in = [&]() {
        next(H_P);
        begin_sfpu();
        tile_regs_acquire();
        load(B + dec::IN, 0);
        load(B + dec::IN + T32, 1);
        BSFPU(owner_sum);
    };
    auto out16 = [&](uint32_t addr) {
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(C_P);
        wr_at(C_P, addr);
        pack_tile<true>(2, C_P, 0);
        tile_regs_release();
        done();
    };
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(B + dec::TABLE + item % ntab * 32);
        const uint32_t kind = t[dec::T_KIND], C = B + dec::CONSTS + t[dec::T_CONST] * dec::CONST_BYTES;
        if (kind == dec::MOE) {
            if (me < 8) {  // latent in (6 owners), routing scores (2)
                sum_in();
                if (me < 6) {
                    out16(B + dec::PO);
                } else {
                    rd_at(C_F16, B + dec::BIAS + t[dec::T_BIAS] * 256);
                    begin_sfpu(C_F16);
                    copy_tile(C_F16, 0, 3);
                    BSFPU(owner_scores);
                    tile_regs_commit();
                    tile_regs_wait();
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
                    begin_sfpu(C_P);
                    tile_regs_acquire();
                    rd_at(C_P, B + dec::P + (ex & 1) * 512);
                    copy_tile(C_P, 0, 1);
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

        // the boundary (bnd.hpp)
        next(H_P);
        pack_reconfig_data_format<true>(C_O32);
        for (uint32_t j = 0; j < 2; ++j) {
            tile_regs_acquire();
            begin_sfpu(C_P);
            rd_at(C_P, B + dec::P + (ex & 1) * 512);
            copy_tile(C_P, 0, 1);
            begin_sfpu();
            load(B + dec::V + j * T32, 0);
            load(C + dec::C_NW + j * T32, 2);
            if (j) BSFPU(owner_a<1>) else BSFPU(owner_a<0>)
            tile_regs_commit();
            tile_regs_wait();
            wr_at(C_O32, B + dec::V + j * T32);
            pack_tile<true>(0, C_O32, 0);
            wr_at(C_O32, B + dec::VR + j * T32);
            pack_tile<true>(1, C_O32, 0);
            tile_regs_release();
        }
        PACK((ckernel::tensix_sync()));  // VR is read back by the unpacker below
        cb_reserve_back(H_X, 1);
        cb_push_back(H_X, 1);
        next(H_X);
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
        tile_regs_commit();
        tile_regs_wait();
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
            load(C + dec::C_NW + j * T32, 2);
            BSFPU(owner_b);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format<true>(C_OX);
            wr_at(C_OX, B + dec::XO + j * 64);
            pack_tile<true>(3, C_OX, 0);
            done();
            pack_reconfig_data_format<true>(C_O32);
            wr_at(C_O32, B + dec::V + j * T32);
            pack_tile<true>(0, C_O32, 0);
            tile_regs_release();
        }
        ++ex;
    }
}
