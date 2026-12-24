// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/special.hpp"    // Where
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"  // FillBitcast / FillInt
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"    // Optional
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

constexpr bool kIsInt = get_arg(args::fill_with_value_int) == 1;
constexpr bool kIsFloat = !kIsInt;

constexpr DataFormat kWhereDF = DataFormat::WHERE_DATA_FORMAT;

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t scalar_value = get_arg(args::scalar);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    constexpr auto dfb_cond_id = dfb::in_a;
    constexpr auto dfb_tensor_id = dfb::in_b;
    constexpr auto dfb_out_id = dfb::out;
    DataflowBuffer dfb_cond(dfb_cond_id);
    DataflowBuffer dfb_tensor(dfb_tensor_id);
    DataflowBuffer dfb_out(dfb_out_id);

#if WHERE_TTS
    // TTS: tensor is true value, goes to dst_reg 1
    // TTS: scalar is false value, goes to dst_reg 2
    constexpr auto kTensorSlot = ckl::Dst::D1;
    constexpr auto kFillSlot = ckl::Dst::D2;
#else
    // TST: tensor is false value, goes to dst_reg 2
    // TST: scalar is true value, goes to dst_reg 1
    constexpr auto kTensorSlot = ckl::Dst::D2;
    constexpr auto kFillSlot = ckl::Dst::D1;
#endif

    compute_kernel_hw_startup(dfb_cond_id, dfb_tensor_id, dfb_out_id);

    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_tiles).block_size(num_tiles_per_cycle),
        // cond -> D0 (block read, init_short for dfb_cond_id).
        ckl::CopyTile<
            ckl::input(
                dfb_cond_id, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block),
            ckl::Dst::D0>{dfb_cond},
        // tensor -> D1 (TTS) / D2 (TST) (block read, init_short for dfb_tensor_id).
        ckl::CopyTile<
            ckl::input(
                dfb_tensor_id,
                ckl::WaitPolicy::PerBlockSize,
                ckl::PopPolicy::PerBlockSize,
                ckl::InputTileMapping::Block),
            kTensorSlot>{dfb_tensor},
        // scalar fill -> the other slot. Inactive flavor folds to a no-op.
        ckl::Optional<kIsInt, ckl::FillInt<kWhereDF, kFillSlot>>{scalar_value},
        ckl::Optional<kIsFloat, ckl::FillBitcast<kFillSlot>>{scalar_value},
        // where(D0, D1, D2) -> D0.
        ckl::Where<kWhereDF, ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D0>{},
        ckl::PackTile<ckl::output(
            dfb_out_id,
            ckl::ReservePolicy::PerBlockSize,
            ckl::PushPolicy::PerBlockSize,
            ckl::DataFormatReconfig::Disabled)>{dfb_out});
}
