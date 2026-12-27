// Prefill, layer boundary, compute. The order of work is the one of PREFILL.md: output norm, stream update, mix, next input.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "p_b.hpp"
#define SFPU(fn) { MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, 0, VectorMode::RC_custom))); }
uint32_t B;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void begin(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}
inline void load(uint32_t cb, uint32_t off, uint32_t dst) {
    UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = (B + off) >> 4));
    copy_tile(cb, 0, dst);
}
inline void store(uint32_t cb, uint32_t off, uint32_t dst) {
    PACK((get_local_cb_interface(cb).fifo_wr_ptr = (B + off) >> 4));
    pack_tile<true>(dst, cb, 0);
}
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void packed() { signal(H_L1); await(H_L1); }  // what was packed so far may be unpacked
inline void stamp(uint32_t i) { PACK((ckernel::tensix_sync(), W32(B + B_CTL + BC_STAMP)[i] = now())); }

void send_row_sums() {  // the squares in S_Q -> this core's message
    packed();
    begin(C_F32);
    tile_regs_acquire();
    load(C_F32, S_Q, 0);
    SFPU(row_sums);
    tile_regs_commit();
    tile_regs_wait();
    store(C_O32, S_MSG, 1);
    tile_regs_release();
    signal(H_MSG);
#ifdef ROOT
    await(H_GO);
    tile_regs_acquire();
    for (uint32_t t = 0; t < (BM + 3) / 4; ++t) load(C_F32, S_SLOTS + t * T32, t);
    SFPU(scales);
    tile_regs_commit();
    tile_regs_wait();
    store(C_O32, S_RES, 0);
    tile_regs_release();
    signal(H_RED);
#endif
    await(H_RET);
}

void kernel_main() {
    B = get_common_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(C_B16, C_FW, C_O32);
    stamp(0);
#ifdef FUSED
    await(H_IN);
#endif
    // 1. the block's output from the four chips' parts, and its square norm
    begin(C_PART);
    for (uint32_t h = 0; h < BN; ++h) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) load(C_PART, B_PART + (c * BN + h) * TPART, c);
        SFPU(sum_parts);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(0);
        store(C_O32, B_OS + h * T32, 0);
        pack_reconfig_l1_acc(h > 0);
        store(C_O32, S_Q, 1);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    send_row_sums();
    stamp(1);
    // 2. streams, their square norm, the products with F
    await(H_PAR);  // norms and F are in L1
    begin(C_F32);
    for (uint32_t h = 0; h < BN; ++h) {
        tile_regs_acquire();
        load(C_F32, B_OS + h * T32, 0);
        for (uint32_t i = 0; i < 4; ++i) load(C_F32, B_RES + (i * BN + h) * T32, 1 + i);
        load(C_F32, B_WN + h * T32, 5);
        load(C_F32, B_POST, 6);
        load(C_F32, S_SCALE, 7);
        SFPU(update);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(0);
        for (uint32_t i = 0; i < 4; ++i) store(C_O32, B_RES + (i * BN + h) * T32, 1 + i);
        pack_reconfig_l1_acc(h > 0);
        store(C_O32, S_Q, 0);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    packed();
    pack_reconfig_data_format(C_O16);
    for (uint32_t h = 0; h < BN; ++h) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) load(C_F32, B_RES + (i * BN + h) * T32, i);
        SFPU(to_bf16);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) store(C_O16, B_V + (h * 4 + i) * T16, i);
        tile_regs_release();
    }
    packed();
    pack_reconfig_data_format(C_O32);
    reconfig_full_operand<SrcOrder::Reverse>(C_B16, C_FW);
    matmul_block_init<true>(C_B16, C_FW, 0, 1, 1, 4);
    UNPACK((get_local_cb_interface(C_B16).fifo_rd_ptr = (B + B_V) >> 4));
    UNPACK((get_local_cb_interface(C_FW).fifo_rd_ptr = (B + B_F) >> 4));
    tile_regs_acquire();
    for (uint32_t h = 0; h < BN; ++h) matmul_block_k<true>(C_B16, C_FW, 4 * h, 4 * h, 0, 0, 1, 1, 4, 4, 1);
    begin(C_F32);
    load(C_F32, S_Q, 1);
    SFPU(mix_message);
    tile_regs_commit();
    tile_regs_wait();
    store(C_O32, S_MSG, 2);
    tile_regs_release();
    signal(H_MSG);
#ifdef ROOT
    await(H_GO);
    tile_regs_acquire();
    SFPU(mix_zero);
    for (uint32_t t = 0; t < BM / 2; ++t) {
        load(C_F32, S_SLOTS + t * T32, t % 6);
        if constexpr (BM == 6) {
            if (t == 2) SFPU(mix_add6);
        } else {
            if (t % 6 == 5) SFPU(mix_add12);
        }
    }
    load(C_F32, B_K, 6);
    SFPU(weights);
    tile_regs_commit();
    tile_regs_wait();
    store(C_O32, S_RES, 0);
    store(C_O32, S_RES + T32, 1);
    tile_regs_release();
    signal(H_RED);
#endif
    await(H_RET);
    stamp(2);
    // 3. the next input, its square norm
    for (uint32_t h = 0; h < BN; ++h) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) load(C_F32, B_RES + (i * BN + h) * T32, i);
        load(C_F32, S_PRE, 4);
        load(C_F32, B_WN + h * T32, 5);
        SFPU(collapse);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(0);
        store(C_O32, B_X + h * T32, 0);
        pack_reconfig_l1_acc(h > 0);
        store(C_O32, S_Q, 1);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    send_row_sums();
    pack_reconfig_data_format(C_O16);
    for (uint32_t h = 0; h < BN; ++h) {
        tile_regs_acquire();
        load(C_F32, B_X + h * T32, 0);
        load(C_F32, S_SCALE, 1);
        SFPU(finish);
        tile_regs_commit();
        tile_regs_wait();
        store(C_O16, B_OUT + h * T16, 0);
        tile_regs_release();
    }
    stamp(3);
#ifdef FUSED
    signal(H_FIN);
#endif
}
