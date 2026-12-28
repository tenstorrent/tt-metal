// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"  // PowerIterative, Recip, Log, Exp
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"  // Mask, Abs
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/kernel/compute/moreh_common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

ALWI bool need_to_do_mask_h(uint32_t tile_idx, uint32_t ht, uint32_t wt) { return (((tile_idx / wt) + 1) % ht) == 0; }

void kernel_main() {
    const auto num_tiles = get_arg(args::num_tiles);
    const auto p = get_arg(args::p);
    const bool p_is_negative = get_arg(args::p_is_negative) == 1;
    const auto origin_h = get_arg(args::origin_h);
    const auto origin_w = get_arg(args::origin_w);

    DataflowBuffer dfb_x_obj(dfb::x);
    DataflowBuffer dfb_one_obj(dfb::one);
    DataflowBuffer dfb_decimal_obj(dfb::decimal);
    DataflowBuffer dfb_mask_h_w_obj(dfb::mask_h_w);

    DataflowBuffer dfb_xabs_obj(dfb::xabs);                  // |x|
    DataflowBuffer dfb_xpow_obj(dfb::xpow);                  // |x|^p
    DataflowBuffer dfb_xpowadd_obj(dfb::xpowadd);            // Add[|x|^p * exp(log(|x|) * decimal)]
    DataflowBuffer dfb_logx_obj(dfb::logx);                  // log(|x|)
    DataflowBuffer dfb_exp_lxmd_obj(dfb::exp_lxmd);          // exp(log(|x|) * decimal)
    DataflowBuffer dfb_correct_xpow_obj(dfb::correct_xpow);  // |x|^p * exp(log(|x|) * decimal)
    DataflowBuffer dfb_y_obj(dfb::y);

    constexpr uint32_t onetile = 1;
    constexpr uint32_t mask_w_tile_index = 1;

#if defined FP32_DEST_ACC_EN
    constexpr auto data_format_reconfig = ckl::DataFormatReconfig::Enabled;
    // With fp32 dest the packer adds each tile's |x|^p onto dfb::xpowadd in L1 in fp32. The FPU add reads the sum
    // back through a 19-bit source register, so small terms are lost once the sum grows. With bf16 dest the FPU add
    // stays: it loses less than the packer's bf16 accumulation.
    constexpr bool accumulate_in_packer = true;
#else
    constexpr auto data_format_reconfig = ckl::DataFormatReconfig::Disabled;
    constexpr bool accumulate_in_packer = false;
#endif

    using CopyMaskH = ckl::CopyTile<
        ckl::input(dfb::mask_h_w, ckl::WaitPolicy::None, ckl::PopPolicy::None, data_format_reconfig),
        ckl::Dst::D1>;
    using CopyMaskW = ckl::CopyTile<
        ckl::input(
            dfb::mask_h_w,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Scalar,
            data_format_reconfig,
            ckl::TileAddressing::Offset),
        ckl::Dst::D1>;

    using CopyCorrectXpow = ckl::CopyTile<ckl::input(
        dfb::correct_xpow, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, data_format_reconfig)>;
    using SeedXpowadd = ckl::PackTile<ckl::output(
        dfb::xpowadd,
        ckl::ReservePolicy::None,
        ckl::PushPolicy::None,
        data_format_reconfig,
        ckl::TileAddressing::Direct,
        ckl::DestAccumulation::Disabled,
        ckl::L1Accumulation::Enabled)>;
    using AddToXpowadd = ckl::PackTile<ckl::output(
        dfb::xpowadd,
        ckl::ReservePolicy::None,
        ckl::PushPolicy::None,
        data_format_reconfig,
        ckl::TileAddressing::Direct,
        ckl::DestAccumulation::Disabled,
        ckl::L1Accumulation::AddToExisting)>;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t TILE_W = 32;

    const bool do_mask_h = (origin_h % TILE_H) != 0;
    const bool do_mask_w = (origin_w % TILE_W) != 0;

    const auto ht = (origin_h + TILE_H - 1) / TILE_H;
    const auto wt = (origin_w + TILE_W - 1) / TILE_W;

    compute_kernel_hw_startup(dfb::logx, dfb::decimal, dfb::y);

    dfb_decimal_obj.wait_front(onetile);  // comes from the reader
    dfb_one_obj.wait_front(onetile);      // comes from the reader

    if (do_mask_h || do_mask_w) {
        dfb_mask_h_w_obj.wait_front(2);  // comes from the reader
    }

    // Compute dfb::xpowadd. In the packer its one tile stays reserved until every tile is added; the first tile seeds
    // it.
    if constexpr (accumulate_in_packer) {
        dfb_xpowadd_obj.reserve_back(onetile);
    }
    for (uint32_t tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        // Comput dfb::xabs and mask(optional)
        const bool mh = do_mask_h && need_to_do_mask_h(tile_idx, ht, wt);
        const bool mw = do_mask_w && ((tile_idx + 1) % wt) == 0;
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::CopyTile<ckl::input(dfb::x, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, data_format_reconfig)>{
                dfb_x_obj},
            ckl::runtime_if(mh, CopyMaskH{dfb_mask_h_w_obj}, ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
            ckl::runtime_if(
                mw, CopyMaskW{dfb_mask_h_w_obj, mask_w_tile_index}, ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
            ckl::Abs<ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(
                dfb::xabs, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, data_format_reconfig)>{dfb_xabs_obj});

        // |x + decimal|^p
        power_tile_to_dfb<dfb::xabs, dfb::xpow, dfb::logx, dfb::decimal, dfb::exp_lxmd, dfb::correct_xpow>(
            dfb_xabs_obj,
            dfb_xpow_obj,
            dfb_logx_obj,
            dfb_decimal_obj,
            dfb_exp_lxmd_obj,
            dfb_correct_xpow_obj,
            p,
            p_is_negative);

        // The padding was zeroed before the power, and 0^p is inf for a negative integer p. Zero it again before the
        // tile is added to the sum, where the final 1/p root would turn the inf into a total of 0.
        if constexpr (!accumulate_in_packer) {
            if (mh || mw) {
                ckl::eltwise_chain(
                    ckl::IterationShape::one_tile(),
                    CopyCorrectXpow{dfb_correct_xpow_obj},
                    ckl::runtime_if(mh, CopyMaskH{dfb_mask_h_w_obj}, ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
                    ckl::runtime_if(
                        mw,
                        CopyMaskW{dfb_mask_h_w_obj, mask_w_tile_index},
                        ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
                    ckl::PackTile<ckl::output(
                        cb_correct_xpow, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, data_format_reconfig)>{
                        dfb_correct_xpow_obj});
            }
        }

        if constexpr (accumulate_in_packer) {
            // The same re-mask, fused into the copy that feeds the packer: no extra trip through L1 on an edge tile.
            if (tile_idx == 0) {
                ckl::eltwise_chain(
                    ckl::IterationShape::one_tile(),
                    CopyCorrectXpow{dfb_correct_xpow_obj},
                    ckl::runtime_if(mh, CopyMaskH{dfb_mask_h_w_obj}, ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
                    ckl::runtime_if(
                        mw,
                        CopyMaskW{dfb_mask_h_w_obj, mask_w_tile_index},
                        ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
                    SeedXpowadd{dfb_xpowadd_obj});
            } else {
                ckl::eltwise_chain(
                    ckl::IterationShape::one_tile(),
                    CopyCorrectXpow{dfb_correct_xpow_obj},
                    ckl::runtime_if(mh, CopyMaskH{dfb_mask_h_w_obj}, ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
                    ckl::runtime_if(
                        mw,
                        CopyMaskW{dfb_mask_h_w_obj, mask_w_tile_index},
                        ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{}),
                    AddToXpowadd{dfb_xpowadd_obj});
            }
        } else if (tile_idx == 0) {
            ckl::copy<
                ckl::input(dfb::correct_xpow, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, data_format_reconfig),
                ckl::output(dfb::xpowadd, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, data_format_reconfig)>(
                ckl::IterationShape::one_tile(), dfb_correct_xpow_obj, dfb_xpowadd_obj);
        } else {
            ckl::add<
                ckl::input(dfb::correct_xpow, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, data_format_reconfig),
                ckl::input(dfb::xpowadd, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, data_format_reconfig),
                ckl::output(dfb::xpowadd, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, data_format_reconfig)>(
                ckl::IterationShape::one_tile(), dfb_correct_xpow_obj, dfb_xpowadd_obj, dfb_xpowadd_obj);
        }
    }
    if constexpr (accumulate_in_packer) {
        dfb_xpowadd_obj.push_back(onetile);
    }

    // Compute dfb::y - reduce single pre-accumulated tile to scalar
    ckl::reduce<REDUCE_OP, REDUCE_DIM, dfb::xpowadd, dfb::one, dfb::y>(
        dfb_xpowadd_obj, dfb_one_obj, dfb_y_obj, ckl::ReduceInputBlockShape::single());

    dfb_decimal_obj.pop_front(onetile);
    dfb_one_obj.pop_front(onetile);
    if (do_mask_h || do_mask_w) {
        dfb_mask_h_w_obj.pop_front(2);
    }
}
