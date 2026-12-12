// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of matmul_block.cpp (pattern "matmul_block"): per K block, every sub_h x sub_w subblock is one
// llk::matmul of in0's sub_h rows by in1's sub_w columns (a window) into a Dest ring tensor, packed into the
// output block's window, the packer accumulating in L1 from the second K block on.
// Named args: Knb, Mb, Kb, Nb, sub_h, sub_w (harness), in0_format, in1_format, out_format (tt-metal DataFormat
// values). Defines: LLK2_DEST_FP32 and LLK2_MATH_FIDELITY (must match the config), TRANSPOSE_IN1,
// NEGATIVE_CONTROL (the last K block is not accumulated; needs Knb >= 2), RUNTIME_N (in1's and the output's
// subblock columns as a run-time count, sub_w read from runtime arg 5; needs sub_h = 1).

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t Knb = get_named_compile_time_arg_val("Knb");
constexpr std::uint32_t Mb = get_named_compile_time_arg_val("Mb");
constexpr std::uint32_t Kb = get_named_compile_time_arg_val("Kb");
constexpr std::uint32_t Nb = get_named_compile_time_arg_val("Nb");
constexpr std::uint32_t sub_h = get_named_compile_time_arg_val("sub_h");
constexpr std::uint32_t sub_w = get_named_compile_time_arg_val("sub_w");
constexpr llk::DataFormat in0_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat in1_format = LLK2_FORMAT_ARG("in1_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

#ifdef TRANSPOSE_IN1
constexpr llk::matmul_modifiers mm_mods{.transpose_in1 = true};
#else
constexpr llk::matmul_modifiers mm_mods{};
#endif
constexpr llk::pack_modifiers pack_mods{.l1_acc = llk::Toggle::Runtime};

constexpr const llk::Spec& in0_spec = llk::l1_spec<32 * Mb, 32 * Kb, in0_format>;
constexpr const llk::Spec& in1_spec = llk::l1_spec<32 * Kb, 32 * Nb, in1_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32 * Mb, 32 * Nb, out_format>;
using AccRing = llk::DestRing<llk::dst_spec<32 * sub_h, 32 * sub_w, llk::kernel_dest_format>>;

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer in1(1);
    DataflowBuffer out(16);

    auto o = llk::reserve_back<out_spec>(out);
    for (std::uint32_t kb = 0; kb < Knb; ++kb) {
        auto a = llk::wait_front<in0_spec>(in0);
        auto b = llk::wait_front<in1_spec>(in1);
#ifdef NEGATIVE_CONTROL
        const bool skip = kb + 1 == Knb;
#else
        const bool skip = false;
#endif
        for (std::uint32_t m0 = 0; m0 < Mb && !skip; m0 += sub_h) {
            for (std::uint32_t n0 = 0; n0 < Nb; n0 += sub_w) {
#ifdef RUNTIME_N
                const std::uint32_t n = get_arg_val<std::uint32_t>(5);
                auto y = llk::matmul<mm_mods>(
                    llk::rows<sub_h>(a, m0), llk::cols_up_to<sub_w>(b, n0, n), llk::reserve_back<AccRing>());
                llk::pack<pack_mods>(y, llk::cols_up_to<sub_w>(llk::rows<sub_h>(o, m0), n0, n), kb > 0);
#else
                auto y = llk::matmul<mm_mods>(
                    llk::rows<sub_h>(a, m0), llk::cols<sub_w>(b, n0), llk::reserve_back<AccRing>());
                llk::pack<pack_mods>(y, llk::cols<sub_w>(llk::rows<sub_h>(o, m0), n0), kb > 0);
#endif
                llk::release(y);
            }
        }
        llk::release(a);
        llk::release(b);
    }
    llk::release(o);
}
