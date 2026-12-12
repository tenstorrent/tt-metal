// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 identity kernel for the base's end-to-end tests (pattern "eltwise", 1 input): wait_front -> datacopy
// into a Dest ring tensor -> pack, out = in0. Twin of identity_copy.cpp (1.0).
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); DATACOPY_VIA_SRCA (a 32-bit input through SrcA as
// Tf32, as 1.0's Default unpack mode); PACK_RELU_ZERO; PACK_L1_ACC (packed twice, the second pass accumulating:
// out = in0 + in0); NEGATIVE_CONTROL (packs tile 0 of the block everywhere); UNPACK_AB (two inputs: the unpack
// plan streams in0 to SrcA and in1 to SrcB, and the 32-bit-Dest datacopy MOP, ELWADD SrcA + SrcB, adds them:
// out = in0 + in1, against 1.0's add_tiles; needs a 32-bit Dest and DATACOPY_VIA_SRCA for 32-bit inputs).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/datacopy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

#ifdef DATACOPY_VIA_SRCA
constexpr llk::datacopy_modifiers copy_mods{false};
#else
constexpr llk::datacopy_modifiers copy_mods{true};
#endif
constexpr bool straight = llk::datacopy_straight(llk::l1_spec<32, 32, in_format>, copy_mods, llk::kernel_settings);
constexpr llk::DataFormat dest_format =
    straight ? in_format : llk::dest_float_format(in_format, llk::kernel_settings.dest_fp32);

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * block, in_format>;
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * block, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * block, out_format>;
using AccRing = llk::DestRing<acc_spec>;

#ifdef UNPACK_AB
static_assert(llk::kernel_settings.dest_fp32, "UNPACK_AB adds through the 32-bit-Dest datacopy MOP (ELWADD)");
// The resolved datacopy plan with a second stream, in1 -> SrcB, of in0's shape and format.
constexpr llk::Plan make_ab_plan() {
    llk::Plan p = llk::resolved<llk::datacopy_op, in_spec, acc_spec, copy_mods>.plan;
    p.in1 = p.in0;
    p.in1.to = llk::Where::SrcB;
    return p;
}
constexpr llk::Plan ab_plan = make_ab_plan();
constexpr llk::Work ab_work = llk::resolved<llk::datacopy_op, in_spec, acc_spec, copy_mods>.work;
#endif

constexpr llk::pack_modifiers make_pack_mods(const llk::Toggle l1_acc) {
    llk::pack_modifiers m{};
#ifdef PACK_RELU_ZERO
    m.relu = llk::Relu::Zero;
#endif
    m.l1_acc = l1_acc;
    return m;
}
constexpr llk::pack_modifiers pack_mods = make_pack_mods(llk::Toggle::Off);
constexpr llk::pack_modifiers pack_acc_mods = make_pack_mods(llk::Toggle::On);

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);
#ifdef UNPACK_AB
    DataflowBuffer in1(1);
#endif

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
#ifdef UNPACK_AB
        auto w = llk::wait_front<in_spec>(in1);
        const auto counts = llk::work_counts<ab_work>(x, acc);
        llk::llk_lib::unpack<llk::Thread::Unpack, ab_plan>(counts, x.address, w.address);
        llk::llk_lib::datacopy<llk::Thread::Math, ab_plan>(counts, acc.address);
        auto y = llk::as_owned<llk::Thread::Math, llk::Exu::Fpu>(acc);
        llk::release(w);
#else
        auto y = llk::datacopy<copy_mods>(x, acc);
#endif
        llk::release(x);
        auto o = llk::reserve_back<out_spec>(out);
#ifdef NEGATIVE_CONTROL
        for (std::uint32_t i = 0; i < block; ++i) {
            llk::pack<pack_mods>(llk::tile(y, 0), llk::tile(o, i));
        }
#else
        auto z = llk::pack<pack_mods>(y, o);
#ifdef PACK_L1_ACC
        z = llk::pack<pack_acc_mods>(y, z);
#endif
        (void)z;
#endif
        llk::release(o);
        llk::release(y);
    }
}
