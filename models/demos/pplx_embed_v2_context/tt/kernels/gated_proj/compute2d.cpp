// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gate 2D, compute: per owned row, the St-tile output slice in pw-wide halves: x row @ resident weight slice
// (one K loop in DST, bf16 DST as gated_proj's bf16 route), the pw attn tiles copied to DST pw..2pw-1, then
// attn * sigmoid(gate) on the PACK thread (gated_proj's gate_mul_tile, block-float sigmoid unless ACCURATE) and pack.
// CTAs: Kt, pw, St, MMF, ACCURATE. RTAs: nrows

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/swiglu_sfpu.hpp"

// attn * sigmoid(gate) over a gate / attn tile pair in DST, run from the PACK thread (minimal_matmul's swiglu_sfpu.hpp
// pattern, inlined here). ACCURATE: _sfpu_sigmoid_ (fp32 exp + Newton reciprocal); else its block-float sigmoid
// (Schraudolph exp(-gate) + approximate reciprocal, sized for a bfp8 output).
#if defined(TRISC_PACK) || defined(TRISC_MATH)
namespace ckernel::sfpu {
template <bool accurate, int ITERATIONS = 8>
inline void calculate_gate_mul(const uint gate_tile_idx, const uint attn_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat attn = sfpi::dst_reg[attn_tile_idx * dst_tile_size];
        sfpi::vFloat result;
        if constexpr (accurate) {
            result = attn * _sfpu_sigmoid_<DST_ACCUM_MODE>(gate);
        } else {
            sfpi::vFloat xlog2 = sfpi::clamp(gate * -1.4426950216293334961f + 126.9570f, 0.0f, 255.0f);
            sfpi::vFloat exp_neg_gate = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
            result = attn * swiglu_recip(1.0f + exp_neg_gate);
        }
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = result;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
namespace ckernel {
template <bool accurate>
inline void gate_mul_tile(uint32_t gate_tile, uint32_t attn_tile, uint32_t out_tile) {
    SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gate_mul, (accurate, 8), gate_tile, attn_tile, out_tile,
                     VectorMode::RC);
}
}  // namespace ckernel
#endif

constexpr ckernel::MathFidelity MMF = static_cast<ckernel::MathFidelity>(get_compile_time_arg_val(3));

// in1 tile (k, c) of the resident slice = k * st + c0 + c
ALWI void mm_k(uint32_t in0, uint32_t in1, uint32_t c0, uint32_t ct, uint32_t kt, uint32_t st) {
    UNPACK(({
        for (uint32_t k = 0; k < kt; k++) {
            llk_unpack_AB_matmul(in0, in1, k, k * st + c0, ct, 1, kt);
        }
    }));
    MATH((llk_math_matmul<MMF, MM_THROTTLE, true>(0, ct, 1, kt)));
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t St = get_compile_time_arg_val(2);
    constexpr bool ACCURATE = get_compile_time_arg_val(4) != 0;
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    constexpr uint32_t in0 = tt::CBIndex::c_0, in1 = tt::CBIndex::c_1, a_cb = tt::CBIndex::c_2, out = tt::CBIndex::c_16;
    CircularBuffer cb_x(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_a(a_cb);
    CircularBuffer cb_y(out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    PACK((minimal_matmul_swiglu_tile_init()));
    cb_w.wait_front(Kt * St);
    for (uint32_t r = 0; r < nrows; ++r) {
        cb_x.wait_front(Kt);
        cb_a.wait_front(St);
        // St need not be a multiple of pw (uneven slices on all grid rows): passes of w = min(pw, St - c0)
        for (uint32_t c0 = 0; c0 < St; c0 += pw) {
            const uint32_t w = (St - c0 < pw) ? (St - c0) : pw;
            reconfig_data_format(in1, in0);
            UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, w, 1, Kt)));
            MATH((llk_math_matmul_init<MMF, MM_THROTTLE, true>(in0, in1, 0, w, 1)));
            tile_regs_acquire();
#ifndef G2D_DBG_NOMM  // TIMING PROBE ONLY when set
            mm_k(in0, in1, c0, w, Kt, St);
#endif
            reconfig_data_format_srca(a_cb);
            copy_init(a_cb);
            for (uint32_t c = 0; c < w; ++c) {
                copy_tile(a_cb, c0 + c, pw + c);
            }
            tile_regs_commit();
            cb_y.reserve_back(w);
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            for (uint32_t c = 0; c < w; ++c) {
#ifndef G2D_DBG_NOSIG  // TIMING PROBE ONLY when set
                PACK((gate_mul_tile<ACCURATE>(c, pw + c, c)));
#endif
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t c = 0; c < w; ++c) {
                pack_tile(c, out);
            }
            tile_regs_release();
            cb_y.push_back(w);
        }
        cb_x.pop_front(Kt);
        cb_a.pop_front(St);
    }
}
