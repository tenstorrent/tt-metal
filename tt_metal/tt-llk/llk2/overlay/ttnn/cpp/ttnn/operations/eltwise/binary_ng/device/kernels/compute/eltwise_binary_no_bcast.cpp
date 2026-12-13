// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay drop-in for ttnn's binary_ng eltwise_binary_no_bcast compute kernel
// (ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_no_bcast.cpp).
//
// Covered: the FPU add / sub / mul of two tensors of the same shape with no LHS / RHS / POST activations (with or
// without PACK_RELU). Every other variant (any activation) #includes the original LLK 1.0 kernel.
//
// Same args, defines and CBs as the original: compile-time arg 0 = tiles per cycle, runtime arg 0 = this core's tile
// count; c_0 lhs, c_1 rhs, c_2 out. Same CB traffic (R-12): per block of n tiles (tiles_per_cycle, the last block what
// is left) wait n on c_0 and c_1, reserve and push n on c_2, pop n on c_0 and c_1.
//
// Deliberate differences from 1.0 (no bit changes):
//   - no compute_kernel_hw_startup / binary_tiles_init / pack_relu_config (R-05): every llk2 op configures itself.
//   - the inputs are waited for deferred (R-07): add configures its unpackers, then waits.
//   - the block's n tiles leave Dest in one pack call (R-06), as 1.0 already packed one page group per block.
//   - c_0 / c_1 are popped right after the op has read them, before c_2's push (1.0 pops after the push); counts equal.

#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"

#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST)

#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_no_bcast.cpp"

#else

#include <cstdint>

#include "api/compute/common.h"  // get_arg_val / get_compile_time_arg_val only: no 1.0 compute API call here
#include "api/compute/llk2_kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "llk_defs.h"  // ckernel::EltwiseBinaryType, which BINARY_OP_TYPE names

namespace {

using namespace llk;
using ckernel::EltwiseBinaryType;

constexpr std::uint32_t tiles_per_cycle = get_compile_time_arg_val(0);

constexpr std::uint32_t cb_lhs = tt::CBIndex::c_0;
constexpr std::uint32_t cb_rhs = tt::CBIndex::c_1;
constexpr std::uint32_t cb_out = tt::CBIndex::c_2;

constexpr EltwiseBinaryType binary_op_type = BINARY_OP_TYPE;
static_assert(
    binary_op_type == EltwiseBinaryType::ELWADD || binary_op_type == EltwiseBinaryType::ELWSUB ||
        binary_op_type == EltwiseBinaryType::ELWMUL,
    "LLK 2.0 overlay: add, sub and mul only");

#ifdef PACK_RELU
constexpr bool pack_relu = true;
#else
constexpr bool pack_relu = false;
#endif

// A block of up to tiles_per_cycle tiles of one tile row; how many is each Tensor's (run time).
inline constexpr const auto& lhs_spec =
    runtime_cols<l1_spec<default_tile_dim, tiles_per_cycle * default_tile_dim, LLK2_CB_ID_FORMAT(cb_lhs)>>;
inline constexpr const auto& rhs_spec =
    runtime_cols<l1_spec<default_tile_dim, tiles_per_cycle * default_tile_dim, LLK2_CB_ID_FORMAT(cb_rhs)>>;
inline constexpr const auto& out_spec =
    runtime_cols<l1_spec<default_tile_dim, tiles_per_cycle * default_tile_dim, LLK2_CB_ID_FORMAT(cb_out)>>;
// Dest ring sections of the largest block's size: math writes one block while pack reads the other.
using AccRing = DestRing<dst_spec<default_tile_dim, tiles_per_cycle * default_tile_dim, kernel_dest_format>>;

inline __attribute__((always_inline)) void block(
    DataflowBuffer& lhs, DataflowBuffer& rhs, DataflowBuffer& out, std::uint32_t n) {
    auto a = wait_front_deferred<lhs_spec>(lhs, n);
    auto b = wait_front_deferred<rhs_spec>(rhs, n);
    const auto acc = reserve_back<AccRing>();
    if constexpr (binary_op_type == EltwiseBinaryType::ELWADD) {
        add(a, b, acc);
    } else if constexpr (binary_op_type == EltwiseBinaryType::ELWSUB) {
        sub(a, b, acc);
    } else {
        mul(a, b, acc);
    }
    release(a);
    release(b);
    release(pack<pack_modifiers{.relu = pack_relu}>(acc, reserve_back<out_spec>(out, n)));
    release(acc);
}

}  // namespace

void kernel_main() {
    DataflowBuffer lhs(cb_lhs);
    DataflowBuffer rhs(cb_rhs);
    DataflowBuffer out(cb_out);

    std::uint32_t left = get_arg_val<std::uint32_t>(0);
    while (left > 0) {
        const std::uint32_t n = left < tiles_per_cycle ? left : tiles_per_cycle;
        block(lhs, rhs, out, n);
        left -= n;
    }
}

#endif
