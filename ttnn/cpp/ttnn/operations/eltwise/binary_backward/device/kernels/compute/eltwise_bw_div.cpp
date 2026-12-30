// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Fused d(a/b)/d? backward: input_grad = grad*(1/other), other_grad = -grad*(input/other)/other.
// cb_other is held across both chains; chain 1 pops it only when chain 2 is skipped. cb_input
// is read by chain 2 only, so its CB + load are elided whenever COMPUTE_OTHER_GRAD is off.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"  // MulBinary
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"         // Recip
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"         // Negative

#ifndef COMPUTE_INPUT_GRAD
#define COMPUTE_INPUT_GRAD 1
#endif
#ifndef COMPUTE_OTHER_GRAD
#define COMPUTE_OTHER_GRAD 1
#endif

namespace ckl = compute_kernel_lib;

void kernel_main() {
    const uint32_t per_core_tile_cnt = get_arg(args::num_tiles);

    constexpr auto cb_grad_out = dfb::grad_out;
    constexpr auto cb_other = dfb::other;  // read by both chains
    DataflowBuffer cb_grad_out_obj(cb_grad_out);
    DataflowBuffer cb_other_obj(cb_other);
#if COMPUTE_INPUT_GRAD
    constexpr auto cb_input_grad = dfb::input_grad;
    DataflowBuffer cb_input_grad_obj(cb_input_grad);
#endif
#if COMPUTE_OTHER_GRAD
    constexpr auto cb_input = dfb::input;  // chain 2 only
    constexpr auto cb_other_grad = dfb::other_grad;
    DataflowBuffer cb_input_obj(cb_input);
    DataflowBuffer cb_other_grad_obj(cb_other_grad);
#endif

#if COMPUTE_INPUT_GRAD
    compute_kernel_hw_startup(cb_grad_out, cb_input_grad);
#else
    compute_kernel_hw_startup(cb_grad_out, cb_other_grad);
#endif

    for (uint32_t tile = 0; tile < per_core_tile_cnt; ++tile) {
#if COMPUTE_INPUT_GRAD
        // Chain 1: input_grad = grad * (1/other). Hold grad and other for chain 2 unless chain 2 is skipped.
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::CopyTile<
                ckl::input(
                    cb_grad_out,
                    ckl::WaitPolicy::PerTile,
#if COMPUTE_OTHER_GRAD
                    ckl::PopPolicy::None,
#else
                    ckl::PopPolicy::PerTile,
#endif
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled),
                ckl::Dst::D0>{cb_grad_out_obj},
            ckl::CopyTile<
                ckl::input(
                    cb_other,
                    ckl::WaitPolicy::PerTile,
#if COMPUTE_OTHER_GRAD
                    ckl::PopPolicy::None,
#else
                    ckl::PopPolicy::PerTile,
#endif
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled),
                ckl::Dst::D1>{cb_other_obj},
            ckl::Recip<ckl::Dst::D1>{},
            ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(
                cb_input_grad,
                ckl::ReservePolicy::PerTile,
                ckl::PushPolicy::PerTile,
                ckl::DataFormatReconfig::Enabled)>{cb_input_grad_obj});
#endif

#if COMPUTE_OTHER_GRAD
        // Chain 2: other_grad = -grad * (input/other) / other. Pops grad, input, other.
        // D2 = 1/other applied twice avoids forming other² (over/underflow at fp32 range edges).
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::CopyTile<
                ckl::input(
                    cb_grad_out,
#if COMPUTE_INPUT_GRAD
                    ckl::WaitPolicy::None,
#else
                    ckl::WaitPolicy::PerTile,
#endif
                    ckl::PopPolicy::PerTile,
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled),
                ckl::Dst::D0>{cb_grad_out_obj},
            ckl::CopyTile<
                ckl::input(
                    cb_input,
                    ckl::WaitPolicy::PerTile,
                    ckl::PopPolicy::PerTile,
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled),
                ckl::Dst::D1>{cb_input_obj},
            ckl::CopyTile<
                ckl::input(
                    cb_other,
#if COMPUTE_INPUT_GRAD
                    ckl::WaitPolicy::None,
#else
                    ckl::WaitPolicy::PerTile,
#endif
                    ckl::PopPolicy::PerTile,
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled),
                ckl::Dst::D2>{cb_other_obj},
            ckl::Recip<ckl::Dst::D2>{},                                  // D2 = 1/other
            ckl::MulBinary<ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>{},  // D1 = input/other
            ckl::MulBinary<ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>{},  // D1 = (input/other)/other
            ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},  // D0 = grad*(input/other²)
            ckl::Negative<ckl::Dst::D0>{},                               // D0 = -grad*input/other²
            ckl::PackTile<ckl::output(
                cb_other_grad,
                ckl::ReservePolicy::PerTile,
                ckl::PushPolicy::PerTile,
                ckl::DataFormatReconfig::Enabled)>{cb_other_grad_obj});
#endif
    }
}
