// Prefill sparse attention, stage 1, compute. See p_d.hpp.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "p_d.hpp"
#include "p_d_sfpu.hpp"
#define SFPU(...) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::__VA_ARGS__)))
uint32_t B;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void stamp(uint32_t i) { PACK((ckernel::tensix_sync(), W32(B + STAMP_C)[i] = now())); }
inline void rd(uint32_t cb, uint32_t a) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = (B + a) >> 4)); }
inline void begin(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}
inline void load(uint32_t cb, uint32_t a, uint32_t dst) { rd(cb, a); copy_tile(cb, 0, dst); }
inline void store(uint32_t cb, uint32_t a, uint32_t dst) {
    PACK((get_local_cb_interface(cb).fifo_wr_ptr = (B + a) >> 4));
    pack_tile<true>(dst, cb, 0);
}
inline void math_done() { tile_regs_commit(); tile_regs_wait(); }
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void packed() { signal(H_L1); await(H_L1); }  // what was packed so far may be unpacked

// a row of n fp32 tiles over their rms, times weights (tiles W0 .. of the constants' planes) -> bf16 or fp32; tokens from `valid` on: 0
template <uint32_t n, uint32_t W0, bool BF>
void normalise(uint32_t raw, uint32_t out, uint32_t valid) {
    constexpr uint32_t OUT = BF ? O16 : O32, SIZE = BF ? T16 : T32;
    begin(F32D);
    pack_reconfig_data_format(O32);
    for (uint32_t t = 0; t < n; t += 3) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3; ++i) load(F32D, t + i < n ? raw + (t + i) * T32 : P_ZERO, i);
        SFPU(squares, 0, VectorMode::RC_custom);
        math_done();
        pack_reconfig_l1_acc(t > 0);
        store(O32, P_ACC, 3);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    packed();
    tile_regs_acquire();
    load(F32D, P_ACC, 0);
    SFPU(inverse_rms_n<n * 32>, 0, VectorMode::RC_custom, (int)valid);
    math_done();
    store(O32, P_ACC, 0);
    tile_regs_release();
    packed();
    pack_reconfig_data_format(OUT);
    for (uint32_t t = 0; t < n; t += 2) {
        tile_regs_acquire();
        load(F32D, raw + t * T32, 0);
        load(F32D, raw + (t + 1) * T32, 1);
        load(F32D, P_CONST + (W0 + t) / 8 * T32, 2);
        load(F32D, P_ACC, 3);
        SFPU(scale_n<BF>, 0, VectorMode::RC_custom, (W0 + t) % 8);
        math_done();
        store(OUT, out + t * SIZE, 0);
        store(OUT, out + (t + 1) * SIZE, 1);
        tile_regs_release();
    }
}
// two tiles of rotary values turned by the angles at `rope`
template <bool BF>
void rotate(uint32_t from, uint32_t rope, uint32_t out) {
    begin(F32D);
    pack_reconfig_data_format(BF ? O16 : O32);
    for (uint32_t t = 0; t < 2; ++t) {
        tile_regs_acquire();
        load(F32D, from + t * T32, 0);
        load(F32D, rope + t * T32, 1);
        if (BF) load(F32D, P_ACC, 3);  // 0 in rows behind the end
        SFPU(turn<BF>, 0, VectorMode::RC_custom);
        math_done();
        store(BF ? O16 : O32, out + t * (BF ? T16 : T32), 0);
        tile_regs_release();
    }
}
// four bf16 tiles @ the bf16 [128 x 128] matrix at m -> four fp32 tiles
void product(uint32_t in, uint32_t m, uint32_t out) {
    reconfig_full_operand<SrcOrder::Reverse>(F16, F16);
    pack_reconfig_data_format(O32);
    UNPACK((llk_unpack_AB_matmul_init(F16, F16, 0, 4, 1, 4)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, 0, true>(F16, F16, 0, 4, 1)));
    tile_regs_acquire();
    UNPACK(({ for (uint32_t k = 0; k < 4; ++k) {
        get_local_cb_interface(F16).fifo_rd_ptr = B >> 4;
        llk_unpack_AB_matmul(F16, F16, in / T16 + k, m / T16 + k * 4, 4, 1, 4);
    } }));
    MATH((llk_math_matmul<MathFidelity::HiFi4, 0, true>(0, 4, 1, 4)));
    math_done();
    for (uint32_t t = 0; t < 4; ++t) store(O32, out + t * T32, t);
    tile_regs_release();
}

void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_B);
    const Me me(get_arg_val<uint32_t>(0));
    if (!me.rows()) return;
    do { ckernel::invalidate_data_cache(); } while (W32(B + C_CHUNK)[0] == 0);
    const uint32_t len = chunk(B, 1) - chunk(B, 0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(F16, F16, O32);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    stamp(0);
    pack_reconfig_data_format(O32);
    tile_regs_acquire();
    SFPU(zeros, 0, VectorMode::RC_custom);
    math_done();
    store(O32, P_ZERO, 0);
    tile_regs_release();
    packed();
    auto valid = [&](uint32_t r) { return r * 32 >= len ? 0u : umin(len - r * 32, 32); };
    if (me.k()) {
        const uint32_t v = valid(me.k_row());
        await(H_TASKK);
        stamp(1);
        normalise<16, 32, true>(P_KRAW, P_LN, v);
        rotate<true>(P_KRAW + 16 * T32, P_ROPE, P_LN + 16 * T16);
        signal(H_DONEK);
        stamp(2);
        normalise<4, 48, true>(P_KRAW + 18 * T32, P_TK, v);
        packed();
        product(P_TK, P_CONST + 11 * T32, P_PV);
        product(P_TK, P_CONST + 11 * T32 + 16 * T16, P_PG);
        packed();
        begin(F32D);
        pack_reconfig_data_format(O32);
        for (uint32_t t = 0; t < 4; ++t) {
            tile_regs_acquire();
            load(F32D, P_PG + t * T32, 0);
            load(F32D, P_PV + t * T32, 1);
            load(F32D, P_CONST + (7 + t) * T32, 2);
            SFPU(pool_groups, 0, VectorMode::RC_custom);
            math_done();
            store(O32, P_PO + t * T32, 0);
            tile_regs_release();
        }
        packed();
        normalise<4, 52, false>(P_PO, P_PV, 32);
        packed();
        rotate<false>(P_PV + 2 * T32, P_ROPEK, P_PV + 2 * T32);
        tile_regs_acquire();
        load(F32D, P_KRAW + 22 * T32, 0);
        SFPU(head_weights, 0, VectorMode::RC_custom);
        math_done();
        store(O32, P_HW, 0);
        tile_regs_release();
        signal(H_DONEK);
        stamp(3);
    }
    if (me.q()) {
        await(H_TASKQ);
        normalise<32, 0, true>(P_QRAW, P_QN, valid(me.q_row()));
        signal(H_DONEQ);
    }
    // gates: sigmoid
    begin(F32D);
    pack_reconfig_data_format(O16);
    uint32_t src[4], k = 0, n = 0;
    auto flush = [&]() {
        tile_regs_acquire();
        for (uint32_t i = 0; i < k; ++i) load(F32D, src[i], i);
        SFPU(sigmoids, 0, VectorMode::RC_custom, k);
        math_done();
        for (uint32_t i = 0; i < k; ++i) {
            cb_reserve_back(H_GATE, 1);
            store(O16, P_GN + (n++ % GSLOTS) * T16, i);
            cb_push_back(H_GATE, 1);
        }
        tile_regs_release();
        k = 0;
    };
    for (uint32_t r = 0; r < me.rows(); ++r)
        for (uint32_t c = 0; c < PD_COLS; ++c) {
            if (W32(B + TILECOLS)[c] >> 8 != 3) continue;
            src[k++] = P_IN + (r * PD_COLS + c) * T32;
            if (k == 4) flush();
        }
    if (k) flush();
    stamp(4);
}
