// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// adopt-eval shim (op-local, no change to the base): the forms a tt-op-lib op (pin b5df3ad3989) calls that
// the base 933469be lacks -- kernel_lib helpers taking the kernel's DataflowBuffers, and SFPU scalar ops taking
// a VectorMode -- forwarded to the base's id-only helpers / SFPU_UNARY_CALL. Include it after the kernel_lib
// headers.
#pragma once

#include <type_traits>

#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

namespace ckernel {
#ifndef ARCH_QUASAR
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void add_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, 8, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
}
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, 8, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
}
template <RsqrtMode mode = RsqrtMode::Default, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void rsqrt_tile(uint32_t idst, VectorMode vector_mode) {
    [[maybe_unused]] constexpr bool FAST_APPROX = mode == RsqrtMode::Fast;
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_rsqrt,
        (APPROX, 8, is_fp32_dest_acc_en, FAST_APPROX),
        idst,
        vector_mode));
}
#endif
}  // namespace ckernel

namespace compute_kernel_lib {

template <
    PoolType reduce_type,
    ReduceDim reduce_dim,
    uint32_t input_cb,
    uint32_t scaler_cb,
    uint32_t output_cb,
    ReduceInputPolicy input_policy = ReduceInputPolicy::WaitAndPopPerTile,
    ReduceDataFormatReconfigMode reconfig_mode = ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
    ReduceFp32Mode fp32_mode = ReduceFp32Mode::Fast,
    ReduceAlgorithm algorithm = ReduceAlgorithm::Auto,
    ReduceWithinTile within_tile = ReduceWithinTile::Collapse,
    typename AccumulateT = NoAccumulation,
    typename PostReduceOp = NoOp,
    typename InDFB,
    typename ScDFB,
    typename OutDFB,
    std::enable_if_t<!std::is_same_v<std::decay_t<InDFB>, ReduceInputBlockShape>, int> = 0>
ALWI void reduce(
    InDFB&,
    ScDFB&,
    OutDFB&,
    ReduceInputBlockShape input_block_shape,
    ReduceInputMemoryLayout input_memory_layout = ReduceInputMemoryLayout::contiguous(),
    AccumulateT accumulate = AccumulateT{},
    PostReduceOp post_reduce_op = PostReduceOp{},
    ReducePartialScaler partial_scaler = ReducePartialScaler::none()) {
    reduce<
        reduce_type,
        reduce_dim,
        input_cb,
        scaler_cb,
        output_cb,
        input_policy,
        reconfig_mode,
        fp32_mode,
        algorithm,
        within_tile,
        AccumulateT,
        PostReduceOp>(input_block_shape, input_memory_layout, accumulate, post_reduce_op, partial_scaler);
}

template <
    uint32_t block_width_tiles,
    uint32_t input_dfb,
    uint32_t output_dfb,
    tilize_config::InitUninitMode init_uninit_mode = tilize_config::InitUninitMode::InitAndUninit,
    tilize_config::WaitMode wait_mode = tilize_config::WaitMode::WaitBlock,
    tilize_config::ReconfigureRegisterDatatypeMode reconfig_mode =
        tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
    tilize_config::Fp32Mode fp32_mode = tilize_config::Fp32Mode::Fast,
    tilize_config::RemapMode remap_mode = tilize_config::RemapMode::Configure,
    typename InDFB,
    typename OutDFB>
ALWI void tilize(
    InDFB&, OutDFB&, uint32_t num_blocks, std::optional<uint32_t> total_input_pages = std::nullopt) {
    tilize<block_width_tiles, input_dfb, output_dfb, init_uninit_mode, wait_mode, reconfig_mode, fp32_mode, remap_mode>(
        num_blocks, total_input_pages);
}

template <
    uint32_t block_width_tiles,
    uint32_t input_dfb,
    uint32_t output_dfb,
    untilize_config::InitUninitMode init_uninit_mode = untilize_config::InitUninitMode::InitAndUninit,
    untilize_config::WaitMode wait_mode = untilize_config::WaitMode::WaitBlock,
    untilize_config::ReconfigureRegisterDatatypeMode reconfig_mode =
        untilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
    untilize_config::RemapMode remap_mode = untilize_config::RemapMode::Configure,
    typename InDFB,
    typename OutDFB>
ALWI void untilize(InDFB&, OutDFB&, uint32_t num_blocks) {
    untilize<block_width_tiles, input_dfb, output_dfb, init_uninit_mode, wait_mode, reconfig_mode, remap_mode>(
        num_blocks);
}

}  // namespace compute_kernel_lib
