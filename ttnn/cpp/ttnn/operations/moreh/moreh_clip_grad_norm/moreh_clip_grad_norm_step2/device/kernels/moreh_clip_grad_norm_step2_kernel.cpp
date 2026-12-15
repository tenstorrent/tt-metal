// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"        // Power, PowerIterative, Recip, Log, Exp
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"        // CopyDest, Mask, MaskPosInf
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp"  // Isfinite, Isnan, Eqz
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/kernel/compute/moreh_common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    const auto num_tiles = get_arg(args::num_tiles);
    const auto p = get_arg(args::p);
    const bool p_is_negative = get_arg(args::p_is_negative) == 1;
    const auto recip_p = get_arg(args::recip_p);  // 1 / norm_type, as float bits

    DataflowBuffer dfb_input_obj(dfb::input);  // input(==tmp_pow_sum)
    DataflowBuffer dfb_decimal_obj(dfb::decimal);

    // x^p * exp(log(x) * decimal)
    DataflowBuffer dfb_y_obj(dfb::y);                // output(==total_norm)
    DataflowBuffer dfb_x_obj(dfb::x);                // Sum[tmp_pow_sum](==x)
    DataflowBuffer dfb_xpow_obj(dfb::xpow);          // x^p
    DataflowBuffer dfb_logx_obj(dfb::logx);          // log(x)
    DataflowBuffer dfb_exp_lxmd_obj(dfb::exp_lxmd);  // exp(log(x) * decimal)

    constexpr uint32_t onetile = 1;

#if defined FP32_DEST_ACC_EN
    // With fp32 dest the packer adds the partial sums onto dfb::x in L1 in fp32, and the SFPU takes x^(1/p) in fp32.
    // The FPU add and the root through exp(log(x) * decimal) read their operands through 19-bit source registers.
    // With bf16 dest both stay as they were: they lose less than the packer's bf16 accumulation and bf16 SFPU power.
    compute_kernel_hw_startup(dfb::input, dfb::x);

    // Compute dfb::x. The first tile seeds it.
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_tiles),
        ckl::CopyTile<ckl::input(dfb::input)>{dfb_input_obj},
        ckl::PackTile<ckl::output(
            dfb::x,
            ckl::ReservePolicy::OneUpfront,
            ckl::PushPolicy::OneAtEnd,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Direct,
            ckl::DestAccumulation::Disabled,
            ckl::L1Accumulation::Enabled)>{dfb_x_obj});

    // x^(1/p). The SFPU power reads inf and NaN as large finite numbers. For p > 0 a non-finite sum gets an infinite
    // norm, as with bf16 dest, so error_if_nonfinite still sees it. For p < 0 an infinite sum (e.g. a zero element)
    // gives a norm of 0, as in torch, and a NaN sum an infinite norm.
    ckl::eltwise_chain(
        ckl::IterationShape::one_tile(),
        ckl::CopyTile<ckl::input(dfb::x)>{dfb_x_obj},
        ckl::CopyDest<ckl::Dst::D0, ckl::Dst::D1, DataFormat::Float32>{},
        ckl::Power<ckl::Dst::D0>{recip_p},
        ckl::runtime_if(
            p_is_negative,
            ckl::CopyDest<ckl::Dst::D1, ckl::Dst::D2, DataFormat::Float32>{},
            ckl::Isfinite<ckl::Dst::D1>{},
            ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{},
            ckl::Isnan<ckl::Dst::D2>{},
            ckl::Eqz<ckl::Dst::D2>{},
            ckl::CopyDest<ckl::Dst::D2, ckl::Dst::D1, DataFormat::Float32>{})
            .otherwise(ckl::Isfinite<ckl::Dst::D1>{}),
        ckl::MaskPosInf<ckl::Dst::D0>{},
        ckl::PackTile<ckl::output(dfb::y)>{dfb_y_obj});

    // The reader fills decimal for both paths; this one does not use it.
    dfb_decimal_obj.wait_front(onetile);
#else
    if (num_tiles > 1) {
        compute_kernel_hw_startup(dfb::input, dfb::x, dfb::y);
    } else {
        compute_kernel_hw_startup(dfb::logx, dfb::decimal, dfb::y);
    }

    dfb_decimal_obj.wait_front(onetile);  // comes from the reader

    // Compute dfb::x
    for (uint32_t tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        if (tile_idx == 0) {
            copy_tile_to_dfb<dfb::input, dfb::x>(dfb_input_obj, dfb_x_obj);
        } else {
            add_tiles_to_dfb<dfb::input, dfb::x, dfb::x>(dfb_input_obj, dfb_x_obj, dfb_x_obj);
        }
    }
    // x^p
    power_tile_to_dfb<dfb::x, dfb::xpow, dfb::logx, dfb::decimal, dfb::exp_lxmd, dfb::y>(
        dfb_x_obj, dfb_xpow_obj, dfb_logx_obj, dfb_decimal_obj, dfb_exp_lxmd_obj, dfb_y_obj, p, p_is_negative);
#endif
    dfb_decimal_obj.pop_front(onetile);
}
