// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gated = attn * sigmoid(x @ w_gate) in one program (attn role, -PPLX), compute. The matmul is the matmul role's
// row-owning design (tt/kernels/mm_row/compute.cpp): per full-K weight panel (Kt x pw) and owned row one K-loop in
// DST (fp32). Then the panel's pw attn tiles are copied into DST slots pw..2pw-1 and the PACK thread runs
// gate_mul_tile (SFPU, overlapping the math thread's next row, as mm_row's SwiGLU) and packs the pw gated tiles.
// CTAs: Kt, pw, n_panels, MMF (matmul fidelity), ACCURATE, RMAX (attn CB cycles RMAX * pw pages), DBG. RTAs: nrows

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

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t n_panels = get_compile_time_arg_val(2);
    constexpr bool ACCURATE = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t RMAX = get_compile_time_arg_val(5);
    constexpr uint32_t DBG = get_compile_time_arg_val(6);  // probe only: 1 no matmul, 2 no attn copy / SFPU
    // FO = 1: o projection fused: gated tiles are packed (out of order) into the resident cb 3 (RMAX x Nt), then
    // y = gated @ w_o over Nt2 / pw2 panels of Kt2 (= Nt) x pw2 weight tiles, pw2 output tiles per row into cb 17.
    constexpr uint32_t FO = get_compile_time_arg_val(7);
    constexpr uint32_t Nt = get_compile_time_arg_val(8);
    constexpr uint32_t Nt2 = get_compile_time_arg_val(9);
    constexpr uint32_t pw2 = get_compile_time_arg_val(10);
    constexpr uint32_t g_cb = tt::CBIndex::c_3, o_cb = tt::CBIndex::c_17;
    constexpr uint32_t PT = Kt * pw;
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    // UNITS (FO = 0 only): the core owns (row, panel) units from (row 0, panel p_first) to (row nrows-1, p_last)
    const uint32_t p_first = get_arg_val<uint32_t>(1);
    const uint32_t p_last = get_arg_val<uint32_t>(2);
    uint32_t x_waited = 0;
    constexpr uint32_t in0 = tt::CBIndex::c_0, in1 = tt::CBIndex::c_1, a_cb = tt::CBIndex::c_2, out = tt::CBIndex::c_16;
    CircularBuffer cb_x(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_a(a_cb);
    CircularBuffer cb_y(out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    PACK((minimal_matmul_swiglu_tile_init()));
    CircularBuffer cb_g(g_cb);
    if constexpr (FO) {
        pack_reconfig_data_format(g_cb);
        cb_g.reserve_back(RMAX * Nt);
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        cb_w.wait_front(PT);
        if (nrows > 0) {
            cb_a.wait_front(RMAX * pw);
        }
        const uint32_t rb = (nrows == 0 || p >= p_first) ? 0 : 1;
        const uint32_t re = (nrows == 0 || p <= p_last) ? nrows : nrows - 1;
        for (uint32_t r = rb; r < re; ++r) {
            if (r + 1 > x_waited) {
                x_waited = r + 1;
                cb_x.wait_front(x_waited * Kt);  // x rows arrive one at a time; all resident after panel 0
            }
            reconfig_data_format(in1, in0);
            UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, pw, 1, Kt)));
            MATH((llk_math_matmul_init<MMF, MM_THROTTLE, true>(in0, in1, 0, pw, 1)));
            tile_regs_acquire();
            if constexpr (!(DBG & 1)) {
                UNPACK(({
                    for (uint32_t k = 0; k < Kt; k++) {
                        llk_unpack_AB_matmul(in0, in1, r * Kt + k, k * pw, pw, 1, Kt);
                    }
                }));
                MATH((llk_math_matmul<MMF, MM_THROTTLE, true>(0, pw, 1, Kt)));
            }
            if constexpr (!(DBG & 2)) {
                reconfig_data_format_srca(a_cb);
                copy_init(a_cb);
                for (uint32_t c = 0; c < pw; ++c) {
                    copy_tile(a_cb, r * pw + c, pw + c);
                }
            }
            tile_regs_commit();
            if constexpr (!FO) {
                cb_y.reserve_back(pw);
            }
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            if constexpr (!(DBG & 2)) {
                for (uint32_t c = 0; c < pw; ++c) {
                    PACK((gate_mul_tile<ACCURATE>(c, pw + c, c)));
                }
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            if constexpr (FO) {
                for (uint32_t c = 0; c < pw; ++c) {
                    pack_tile<true>(c, g_cb, r * Nt + p * pw + c);
                }
            } else {
                for (uint32_t c = 0; c < pw; ++c) {
                    pack_tile(c, out);
                }
            }
            tile_regs_release();
            if constexpr (!FO) {
                cb_y.push_back(pw);
            }
        }
        if (nrows > 0) {
            cb_a.pop_front(RMAX * pw);
        }
        cb_w.pop_front(PT);
    }
    if constexpr (FO) {
        // phase 2: y = gated @ w_o (K = Nt tiles), bf16/fp32 DST as phase 1, matmul fidelity MMF
        CircularBuffer cb_o(o_cb);
        cb_g.push_back(RMAX * Nt);
        cb_g.wait_front(RMAX * Nt);
        pack_reconfig_data_format(o_cb);
        for (uint32_t q = 0; q < Nt2 / pw2; ++q) {
            cb_w.wait_front(PT);
            for (uint32_t r = 0; r < nrows; ++r) {
                reconfig_data_format(in1, g_cb);
                UNPACK((llk_unpack_AB_matmul_init(g_cb, in1, 0, pw2, 1, Nt)));
                MATH((llk_math_matmul_init<MMF, MM_THROTTLE, true>(g_cb, in1, 0, pw2, 1)));
                tile_regs_acquire();
                if constexpr (!(DBG & 1)) {
                    UNPACK(({
                        for (uint32_t k = 0; k < Nt; k++) {
                            llk_unpack_AB_matmul(g_cb, in1, r * Nt + k, k * pw2, pw2, 1, Nt);
                        }
                    }));
                    MATH((llk_math_matmul<MMF, MM_THROTTLE, true>(0, pw2, 1, Nt)));
                }
                tile_regs_commit();
                cb_o.reserve_back(pw2);
                tile_regs_wait();
                for (uint32_t c = 0; c < pw2; ++c) {
                    pack_tile(c, o_cb);
                }
                tile_regs_release();
                cb_o.push_back(pw2);
            }
            cb_w.pop_front(PT);
        }
        cb_g.pop_front(RMAX * Nt);
    }
}
