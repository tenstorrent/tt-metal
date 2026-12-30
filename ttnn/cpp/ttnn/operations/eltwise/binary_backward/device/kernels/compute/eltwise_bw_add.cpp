// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Fused d(a+b)/d? backward: input_grad = grad, other_grad = grad.
// COMPUTE_{INPUT,OTHER}_GRAD gate each chain so partial-mask skips the unused one; defines default to 1.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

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
#if COMPUTE_INPUT_GRAD
    constexpr auto cb_input_grad = dfb::input_grad;
    DataflowBuffer cb_input_grad_obj(cb_input_grad);
#endif
#if COMPUTE_OTHER_GRAD
    constexpr auto cb_other_grad = dfb::other_grad;
    DataflowBuffer cb_other_grad_obj(cb_other_grad);
#endif
    DataflowBuffer cb_grad_out_obj(cb_grad_out);

#if COMPUTE_INPUT_GRAD
    compute_kernel_hw_startup(cb_grad_out, cb_input_grad);
#else
    compute_kernel_hw_startup(cb_grad_out, cb_other_grad);
#endif

    for (uint32_t tile = 0; tile < per_core_tile_cnt; ++tile) {
#if COMPUTE_INPUT_GRAD
        // Chain 1: input_grad = grad. Pops grad only when chain 2 is skipped (otherwise chain 2 pops).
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
            ckl::PackTile<ckl::output(
                cb_input_grad,
                ckl::ReservePolicy::PerTile,
                ckl::PushPolicy::PerTile,
                ckl::DataFormatReconfig::Enabled)>{cb_input_grad_obj});
#endif

#if COMPUTE_OTHER_GRAD
        // Chain 2: other_grad = grad. Waits only when chain 1 is skipped (otherwise chain 1 waited).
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
            ckl::PackTile<ckl::output(
                cb_other_grad,
                ckl::ReservePolicy::PerTile,
                ckl::PushPolicy::PerTile,
                ckl::DataFormatReconfig::Enabled)>{cb_other_grad_obj});
#endif
    }
}
