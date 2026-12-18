// SPDX-License-Identifier: Apache-2.0
// Same scalar-broadcast accumulation as EP8, on the vertical port worker.
// Arguments: kernel_args.REDUCE_Y_CT (CT_COUNTER, CT_BUF, CT_PAGES, CT_WAVES: reverse_tree.cpp's first four).
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"

// Keep the entire 32x32 BF16 tile in one SrcA bank, instead of flipping
// banks at each face. SrcB still holds a scalar in element 0 of one face.
static inline void init_tile_product() {
    using namespace ckernel;
#ifdef TRISC_UNPACK
    TT_SETADCXX(p_setadc::UNP_A, 1023, 0);
    ckernel_template unpack(
        1, 1, TT_OP_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1));
    unpack.set_start_op(TT_OP_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1));
    unpack.program();
#endif
#ifdef TRISC_MATH
    // Use the LLK scalar init's addrmods. 0 advances A and D by 8 rows,
    // 2 rewinds them and advances fidelity, 3 finishes the product.
    ckernel_template mul(4, 8, TT_OP_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_0, 0));
    mul.set_last_inner_loop_instr(TT_OP_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_2, 0));
    mul.set_last_outer_loop_instr(TT_OP_ELWMUL(p_setrwc::CLR_A, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_3, 0));
    mul.program();
#endif
}

static inline void product(uint32_t q, bool upstream, uint32_t row = 0) {
    {
        UNPACK((llk_unpack_AB<BroadcastType::SCALAR>(0, 1, q, 0)));
    }
#ifdef TRISC_MATH
    using namespace ckernel;
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(q);
    constexpr uint32_t blocks = 8;
    for (uint32_t face = 0; face < 8 / blocks; ++face) {
        // SrcB=1 has no low mantissa bits. Keep phases 0 and 1 for SrcA.
        if (upstream) {
#pragma GCC unroll 8
            for (uint32_t i = 1; i < blocks; ++i) {
                TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_0, 0);
            }
            TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_2, 0);
#pragma GCC unroll 8
            for (uint32_t i = 1; i < blocks; ++i) {
                TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_0, 0);
            }
            TTI_ELWMUL(p_setrwc::CLR_A, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_3, 0);
            continue;
        }
        ckernel_template::run();
    }
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_D);
    math::clear_dst_reg_addr();
#endif
}

static inline void accumulate_tile(uint32_t q, bool upstream) { product(q, upstream); }

// Same arithmetic as the vertical relay. One result per outgoing tree edge.
void kernel_main() {
    constexpr uint32_t cnt = get_compile_time_arg_val(CT_COUNTER), table = get_compile_time_arg_val(CT_BUF) + 4096,
                       waves = get_compile_time_arg_val(CT_WAVES);
    compute_kernel_hw_startup(0, 1, 16);
    mul_bcast_scalar_init(0, 1);
    init_tile_product();
    while (!*reinterpret_cast<volatile uint32_t*>(cnt + 128)) {
    }
    auto* meta = reinterpret_cast<volatile uint32_t*>(table);
    const uint32_t rows = meta[waves];
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t packed = meta[waves + 2 + i * 2];
        auto* op = meta + (packed & 0xffffff);
        tile_regs_acquire();
        for (uint32_t j = 0; j < (packed >> 24); ++j) {
            cb_wait_front(0, 4);
            cb_wait_front(1, 1);
            const bool partial = op[j * 2] & 0x40000000;
            for (uint32_t q = 0; q < 4; ++q) {
                product(q, partial);
            }
            cb_pop_front(0, 4);
            cb_pop_front(1, 1);
        }
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        for (uint32_t q = 0; q < 4; ++q) {
            pack_tile(q, 16, q);
        }
        tile_regs_release();
        cb_push_back(16, 4);
    }
}
