// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/special.hpp"
#include "ttnn/kernel/compute/moreh_common.hpp"

namespace ckernel {

constexpr uint32_t dominant_threshold = 0x3f000000;  // 0.5f

constexpr auto dominant_where_data_format = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;

template <const auto& DfbY, const auto& DfbDyMSum, const auto& DfbMask, const auto& DfbOut>
ALWI void non_dominant_dx_to_dfb(
    moreh_dfb_t<DfbY>& dfb_y,
    moreh_dfb_t<DfbDyMSum>& dfb_dy_m_sum,
    moreh_dfb_t<DfbMask>& dfb_mask,
    moreh_dfb_t<DfbOut>& dfb_out,
    uint32_t itile_y,
    bool mask_padding,
    uint32_t pop_y) {
    dfb_y.wait_front(itile_y + 1);
    dfb_dy_m_sum.wait_front(1);

    moreh_retarget_packer(dfb_out.get_id());
    ckl::eltwise_chain(
        ckl::IterationShape::one_tile(),
        ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, moreh_input<DfbY>, moreh_input<DfbDyMSum>>{
            dfb_y, dfb_dy_m_sum, itile_y, 0},
#ifndef SOFTMAX
        ckl::Negative<>{},
#endif
        ckl::CopyTile<moreh_input<DfbY>, ckl::Dst::D1>{dfb_y, itile_y},
        ckl::UnaryLe<ckl::Dst::D1>{dominant_threshold},
        ckl::Mask<>{},
        ckl::runtime_if(mask_padding, ckl::CopyTile<moreh_input<DfbMask>, ckl::Dst::D1>{dfb_mask, 0}, ckl::Mask<>{}),
        ckl::PackTile<moreh_output<DfbOut>>{dfb_out});

    dfb_dy_m_sum.pop_front(1);
    if (pop_y) {
        dfb_y.pop_front(pop_y);
    }
}

// Eq. 7 of arXiv 2610.31642: where y > 0.5, dx is minus the sum of the other entries' dx
template <ckl::BroadcastDim Bcast, const auto& DfbY, const auto& DfbNd, const auto& DfbNdSum, const auto& DfbOut>
ALWI void dominant_dx_to_dfb(
    moreh_dfb_t<DfbY>& dfb_y,
    moreh_dfb_t<DfbNd>& dfb_nd,
    moreh_dfb_t<DfbNdSum>& dfb_nd_sum,
    moreh_dfb_t<DfbOut>& dfb_out,
    uint32_t itile_y,
    uint32_t itile_nd,
    uint32_t pop_y,
    uint32_t pop_nd) {
    dfb_y.wait_front(itile_y + 1);
    dfb_nd.wait_front(itile_nd + 1);
    dfb_nd_sum.wait_front(1);

    moreh_retarget_packer(dfb_out.get_id());
    ckl::eltwise_chain(
        ckl::IterationShape::one_tile(),
        ckl::CopyTile<moreh_input<DfbY>>{dfb_y, itile_y},
        ckl::UnaryGt<>{dominant_threshold},
        ckl::UnaryBcast<Bcast, moreh_input<DfbNdSum>, ckl::Dst::D1>{dfb_nd_sum},
        ckl::Negative<ckl::Dst::D1>{},
        ckl::CopyTile<moreh_input<DfbNd>, ckl::Dst::D2>{dfb_nd, itile_nd},
        ckl::Where<dominant_where_data_format>{},
        ckl::PackTile<moreh_output<DfbOut>>{dfb_out});

    if (pop_y) {
        dfb_y.pop_front(pop_y);
    }
    if (pop_nd) {
        dfb_nd.pop_front(pop_nd);
    }
}

}  // namespace ckernel
