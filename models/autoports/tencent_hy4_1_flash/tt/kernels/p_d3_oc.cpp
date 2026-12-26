// Prefill sparse attention, stage 3b, owner of a head, compute. See p_d3.hpp.
#include "p_d3_llk.hpp"
void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    const uint32_t OUT = get_common_arg_val<uint32_t>(A_OUT);
    const Rows w(me.x, get_common_arg_val<uint32_t>(A_ROW0));
    if (me.y >= 8 || w.lo >= w.hi) return;
    compute_kernel_hw_startup(F16, O32);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t r = w.lo; r < w.hi; ++r) {
        cb_wait_front(H_G, 1);
        ckernel::invalidate_data_cache();
        const uint32_t in = P_SUM + (r - w.c0) * 4 * PART;
        for (int t = 8; t >= 0; --t) {  // the exponentials' sums first
            begin(F16);
            pack_reconfig_data_format(O32);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; ++c) load(F16, in + c * PART + t * T16, c);
            SFPU(sum4, 0, VectorMode::RC_custom);
            if (t == 8) SFPU(recip, 0, VectorMode::RC_custom, __builtin_bit_cast(float, (uint32_t)W32(B + SINK)[0]));
            math_done();
            store(O32, t == 8 ? P_REC : P_TMP, 0);
            tile_regs_release();
            packed();
            if (t == 8) continue;
            begin(F32D);
            tile_regs_acquire();
            load(F32D, P_TMP, 0);
            load(F32D, P_REC, 1);
            begin(F16);
            load(F16, P_GATE + ((r - w.lo) & 1) * 8 * T16 + t * T16, 2);
            SFPU(times3, 0, VectorMode::RC_custom);
            math_done();
            pack_reconfig_data_format(O16);
            PACK((get_local_cb_interface(O16).fifo_wr_ptr = (B + OUT + ((r - w.c0) * 8 + t) * T16) >> 4));
            pack_tile<true>(0, O16, 0);
            tile_regs_release();
        }
        cb_pop_front(H_G, 1);
    }
    stamp(4);
}
