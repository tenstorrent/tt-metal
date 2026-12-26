// Prefill, engram layer, compute (p_e.hpp)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "p_e.hpp"
#define SFPU(fn) { MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, 0, VectorMode::RC_custom))); }
uint32_t B;
inline void begin(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}
inline void load(uint32_t cb, uint32_t off, uint32_t dst) {
    UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = (B + off) >> 4));
    copy_tile(cb, 0, dst);
}
inline void store(uint32_t off, uint32_t dst) {
    PACK((get_local_cb_interface(C_O32).fifo_wr_ptr = (B + off) >> 4));
    pack_tile<true>(dst, C_O32, 0);
}
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void packed() { signal(H_L1); await(H_L1); }
void kernel_main() {
    B = get_common_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(C_B16, C_O32);
    await(H_PAR);
    for (uint32_t m = E_M0; m < E_M1; ++m) {  // all projections, or one per run of this program (2048 tokens: L1)
        for (uint32_t h = 0; h < BN; ++h) {
            begin(C_B16);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; ++c) load(C_B16, E_PART + (((m - E_M0) * 4 + c) * BN + h) * T16, c);
            begin(C_F32);
            load(C_F32, E_C + 3 * h * T32, 4);
            if (m < 4) {
                load(C_F32, B_RES + (m * BN + h) * T32, 5);
                load(C_F32, E_C + (3 * h + 1) * T32, 6);
            }
            if (m == 0) SFPU(key0);
            if (m == 1) SFPU(key1);
            if (m == 2) SFPU(key2);
            if (m == 3) SFPU(key3);
            if (m == 4) SFPU(key4);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            if (m == 4) store(E_VAL + h * T32, 0);
            pack_reconfig_l1_acc(h > 0);
            store(E_SUM + m * T32, 1);
            if (m < 4) {
                store(E_SUM + (5 + m) * T32, 2);
                store(E_SUM + (9 + m) * T32, 3);
            }
            tile_regs_release();
        }
    }
    pack_reconfig_l1_acc(0);
#if E_M1 == 5
    packed();
    tile_regs_acquire();
    SFPU(sums_zero);
    for (uint32_t j = 0; j < NSUM; ++j) {
        load(C_F32, E_SUM + j * T32, 0);
        MATH((ckernel::sfpu::sum_col = 2 * (j % 8)));
        if (j < 8) SFPU(sum_lo) else SFPU(sum_hi)
    }
    tile_regs_commit();
    tile_regs_wait();
    store(E_MSG, 2);
    tile_regs_release();
    signal(H_MSG);
#ifdef ROOT
    await(H_GO);
    tile_regs_acquire();
    SFPU(mix_zero);
    for (uint32_t t = 0; t < BM / 2; ++t) {
        load(C_F32, E_SLOTS + t * T32, t % 6);
        if constexpr (BM == 6) {
            if (t == 2) SFPU(mix_add6);
        } else {
            if (t % 6 == 5) SFPU(mix_add12);
        }
    }
    load(C_F32, E_MASK, 6);
    SFPU(gates);
    tile_regs_commit();
    tile_regs_wait();
    store(E_RES, 0);
    store(E_RES + T32, 1);
    tile_regs_release();
    signal(H_RED);
#endif
    await(H_RET);
    for (uint32_t h = 0; h < BN; ++h) {
        tile_regs_acquire();
        load(C_F32, E_VAL + h * T32, 0);
        for (uint32_t i = 0; i < 4; ++i) load(C_F32, B_RES + (i * BN + h) * T32, 1 + i);
        load(C_F32, E_C + (3 * h + 2) * T32, 5);
        load(C_F32, E_RET, 6);
        load(C_F32, E_RET + T32, 7);
        SFPU(engram_add);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) store(B_RES + (i * BN + h) * T32, 1 + i);
        tile_regs_release();
    }
#endif
}
