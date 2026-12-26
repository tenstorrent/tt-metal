// Prefill sparse attention, stage 2a, compute: index queries of some heads, scores of some groups. See p_d2.hpp.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "p_d2.hpp"
#include "p_d_sfpu.hpp"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// tiles 0, 1 = 64 rotary values, 2, 3 = cos (even columns), sin (odd) -> rotated, bf16
template <int i> struct turn2_ { static sfpi_inline void run() {
    constexpr int p = 2 * i;
    vFloat x = dst_reg[p], y = dst_reg[p + 1], c = dst_reg[64 + p], s = dst_reg[65 + p];
    vFloat a = x * c - y * s;
    y = y * c + x * s;
    dst_reg[p] = nearest16(a);
    dst_reg[p + 1] = nearest16(y);
} };
inline void turn2() { each<turn2_>(std::make_integer_sequence<int, 32>{}); }
inline void round2() { for (int p = 0; p < 64; ++p) { dst_reg[0] = nearest16(dst_reg[0]); dst_reg++; } }
// tiles 0 .. n - 1: relu times the head's weight (tile 3)
template <int p> struct weigh_ { static sfpi_inline void run() { dst_reg[p] = sfpi::max(vFloat(dst_reg[p]), 0.0f) * dst_reg[96 + p % 32]; } };
template <int T, int... p>
sfpi_inline void weigh_tile(std::integer_sequence<int, p...>) { (weigh_<32 * T + p>::run(), ...); }
inline void weigh(uint32_t n) {
    using S = std::make_integer_sequence<int, 32>;
    weigh_tile<0>(S{});
    if (n > 1) weigh_tile<1>(S{});
    if (n > 2) weigh_tile<2>(S{});
}
inline void plus96(uint32_t n) { for (uint32_t p = 0; p < 32 * n; ++p) { dst_reg[0] = vFloat(dst_reg[0]) + 96.0f; dst_reg++; } }
}  // namespace ckernel::sfpu
#endif
#define SFPU(...) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::__VA_ARGS__)))
constexpr auto M4 = MathFidelity::HiFi4;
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
inline void packed() { signal(H_L1); await(H_L1); }
// [1 x kt] @ [kt x ct] added to DEST 0 .. ct - 1. in1 tile of (k, c): i1 + k * kstride + c * stride
inline void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t kt, uint32_t stride) {
    reconfig_full_operand<SrcOrder::Reverse>(in0, in1);
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, 1, kt)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(in1, stride)));
    MATH((llk_math_matmul_init<M4, 0, true>(in0, in1, transpose, ct, 1)));
}
inline void mm(uint32_t in0, uint32_t in1, uint32_t i1, uint32_t ct, uint32_t kt, uint32_t kstride) {
    UNPACK(({ for (uint32_t k = 0; k < kt; ++k) llk_unpack_AB_matmul(in0, in1, k, i1 + k * kstride, ct, 1, kt); }));
    MATH((llk_math_matmul<M4, 0, true>(0, ct, 1, kt)));
}
void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_B);
    do { ckernel::invalidate_data_cache(); } while (W32(B + C_CHUNK)[0] == 0);
    const Me me(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), chunk(B, 0), chunk(B, 1), get_common_arg_val<uint32_t>(A_ROW0));
    if (!me.on() || !me.scored()) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(F16, F8, O32);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    // 0 queries, 1 waiting for keys, 2 scores; 3: of 1 and 2 the wait for room, seen by the pack thread, whose own clock is the third
    UNPACK(Clock clock(B, 2);)
    PACK(Clock pclock(B, 3);)
    await(H_IN);
    stamp(0);
    for (uint32_t i = 0; i < me.heads(); ++i) {
        const uint32_t out = P_IQ + (me.j + i * TEAM) * 4 * T16, w = P_WQ + (i & 1) * HEADW * WPAGE;
        cb_wait_front(H_W, 1);
        pack_reconfig_data_format(O16);
        for (uint32_t d = 0; d < 4; d += 2) {
            mm_init(F16, F8, 0, 2, 32, 1);
            tile_regs_acquire();
            rd(F16, P_QN);
            rd(F8, w);
            mm(F16, F8, d, 2, 32, 4);
            begin(F32D);
            if (d) {
                load(F32D, P_ROPE, 2);
                load(F32D, P_ROPE + T32, 3);
                SFPU(turn2, 0, VectorMode::RC_custom);
            } else {
                SFPU(round2, 0, VectorMode::RC_custom);
            }
            math_done();
            store(O16, out + d * T16, 0);
            store(O16, out + (d + 1) * T16, 1);
            tile_regs_release();
        }
        cb_pop_front(H_W, 1);
        signal(H_IQ);
    }
    stamp(1);
    // the weight of head h in all columns: weights @ a tile whose row h is ones
    pack_reconfig_data_format(O32);
    mm_init(F32S, F16, 0, 1, 1, 1);
    for (uint32_t h = 0; h < 16; ++h) {
        tile_regs_acquire();
        rd(F32S, P_HW);
        rd(F16, P_ONES + h * T16);
        mm(F32S, F16, 0, 1, 1, 1);
        math_done();
        store(O32, P_WT + h * T32, 0);
        tile_regs_release();
    }
    packed();
    await(H_GO);
    stamp(2);
    const uint32_t n = me.my_tiles();
    UNPACK((clock(0)));
    for (uint32_t i = 0; i < n;) {
        // up to 3 score tiles at once, whose keys lie side by side in the ring
        const uint32_t ct = umin(umin(3, n - i), KSLOTS - i % KSLOTS);
        cb_wait_front(H_KEY, ct);
        UNPACK((clock(1)));
        PACK((pclock(0)));
        cb_reserve_back(H_SC, ct);
        PACK((pclock(3)));
        for (uint32_t h = 0; h < 16; ++h) {
            mm_init(F16, F8, 1, ct, 4, 4);
            tile_regs_acquire();
            rd(F16, P_IQ + h * 4 * T16);
            rd(F8, P_KEYS + i % KSLOTS * 4 * T8);
            mm(F16, F8, 0, ct, 4, 1);
            begin(F32D);
            load(F32D, P_WT + h * T32, 3);
            SFPU(weigh, 0, VectorMode::RC_custom, ct);
            math_done();
            pack_reconfig_l1_acc(h > 0);
            for (uint32_t c = 0; c < ct; ++c) store(O32, P_SC + (i % SCR + c) * T32, c);
            tile_regs_release();
        }
        pack_reconfig_l1_acc(0);
        cb_pop_front(H_KEY, ct);
        packed();
        begin(F32D);
        tile_regs_acquire();
        for (uint32_t c = 0; c < ct; ++c) load(F32D, P_SC + (i % SCR + c) * T32, c);
        SFPU(plus96, 0, VectorMode::RC_custom, ct);
        math_done();
        for (uint32_t c = 0; c < ct; ++c) store(O32, P_SC + (i % SCR + c) * T32, c);
        tile_regs_release();
        for (uint32_t c = 0; c < ct; ++c) signal(H_SC);
        i += ct;
        UNPACK((clock(2)));
    }
    stamp(3);
    UNPACK((clock.end(2)));
    PACK((pclock.end(0)));
}
