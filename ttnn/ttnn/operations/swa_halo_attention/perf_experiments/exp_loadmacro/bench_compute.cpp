// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// exp_fast_accurate bench: the op's exp chain on one core, fp32 tiles resident in L1.
//   P = exp(scale * (S - m)), S [R x C] fp32 tiles, m [R] fp32 col-broadcast tiles, out [R x C] fp32.
// EXP_VARIANT 0 = the op's chain today: BinaryFpu Sub (bcast col) -> MulUnary{scale_bits} -> Exp<> -> PackTile;
// otherwise Sub -> ScaledExpNonPos<EXP_VARIANT> -> PackTile (exp_variants.hpp). CT args: [R, C, iters, scale_bits].

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#if EXP_VARIANT == 22
#include "swa_exp_nonpos_splm.hpp"  // the proposed replacement of the op's kernels/swa_exp_nonpos.hpp
#else
#include "exp_variants.hpp"
#endif

void kernel_main() {
    using namespace compute_kernel_lib;
    constexpr uint32_t cb_s = 0, cb_m = 1, cb_out = 16;
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t C = get_compile_time_arg_val(1);
    constexpr uint32_t iters = get_compile_time_arg_val(2);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(3);
    constexpr uint32_t n = R * C;

    DataflowBuffer s_buf(cb_s), m_buf(cb_m), out_buf(cb_out);
    cb_reserve_back(cb_s, n);
    cb_push_back(cb_s, n);
    cb_reserve_back(cb_m, R);
    cb_push_back(cb_m, R);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s, cb_m, cb_out);

    for (uint32_t it = 0; it < iters; ++it) {
        eltwise_chain(
            IterationShape::grid(R, C),
            BinaryFpu<
                BinaryFpuOp::Sub,
                input(cb_s, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block),
                input(cb_m, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col)>{
                s_buf, m_buf},
#if EXP_VARIANT == 0
            MulUnary<>{scale_bits},
            Exp<>{},
#elif EXP_VARIANT == 22
            ScaledExpNonPos<scale_bits>{},
#else
            ScaledExpNonPosV<EXP_VARIANT, scale_bits>{},
#endif
            PackTile<output(cb_out)>{out_buf});
        if (it + 1 < iters) {
            out_buf.wait_front(n);
            out_buf.pop_front(n);
        }
    }
}
