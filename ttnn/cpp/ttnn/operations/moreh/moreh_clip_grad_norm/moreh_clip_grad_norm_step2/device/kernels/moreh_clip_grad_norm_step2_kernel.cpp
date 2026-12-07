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

namespace ckl = compute_kernel_lib;

void kernel_main() {
    int i{0};
    const auto num_tiles = get_arg_val<uint32_t>(i++);
    const auto p = get_arg_val<uint32_t>(i++);
    const bool p_is_negative = get_arg_val<uint32_t>(i++) == 1;
    const auto recip_p = get_arg_val<uint32_t>(i++);  // 1 / norm_type, as float bits

    static constexpr uint32_t cb_input = 0;  // input(==tmp_pow_sum)
    DataflowBuffer dfb_input_obj(cb_input);
    static constexpr uint32_t cb_decimal = 1;
    DataflowBuffer dfb_decimal_obj(cb_decimal);

    // x^p * exp(log(x) * decimal)
    static constexpr uint32_t cb_y = 16;  // output(==total_norm)

    static constexpr uint32_t cb_x = 24;         // Sum[tmp_pow_sum](==x)
    static constexpr uint32_t cb_xpow = 25;      // x^p
    static constexpr uint32_t cb_logx = 26;      // log(x)
    static constexpr uint32_t cb_exp_lxmd = 27;  // exp(log(x) * decimal)
    DataflowBuffer dfb_y_obj(cb_y);
    DataflowBuffer dfb_x_obj(cb_x);
    DataflowBuffer dfb_xpow_obj(cb_xpow);
    DataflowBuffer dfb_logx_obj(cb_logx);
    DataflowBuffer dfb_exp_lxmd_obj(cb_exp_lxmd);

    constexpr uint32_t onetile = 1;

#if defined FP32_DEST_ACC_EN
    // With fp32 dest the packer adds the partial sums onto cb_x in L1 in fp32, and the SFPU takes x^(1/p) in fp32.
    // The FPU add and the root through exp(log(x) * decimal) read their operands through 19-bit source registers.
    // With bf16 dest both stay as they were: they lose less than the packer's bf16 accumulation and bf16 SFPU power.
    compute_kernel_hw_startup(cb_input, cb_x);

    // Compute cb_x. The first tile seeds it.
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_tiles),
        ckl::CopyTile<ckl::input(cb_input)>{dfb_input_obj},
        ckl::PackTile<ckl::output(
            cb_x,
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
        ckl::CopyTile<ckl::input(cb_x)>{dfb_x_obj},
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
        ckl::PackTile<ckl::output(cb_y)>{dfb_y_obj});

    // Reader still pushes a decimal tile into cb_decimal; drain it before exiting.
    dfb_decimal_obj.wait_front(onetile);
    dfb_decimal_obj.pop_front(onetile);
#else
    if (num_tiles > 1) {
        compute_kernel_hw_startup(cb_input, cb_x, cb_y);
    } else {
        compute_kernel_hw_startup(cb_logx, cb_decimal, cb_y);
    }

    dfb_decimal_obj.wait_front(onetile);  // comes from the reader

    // Compute cb_x
    for (uint32_t tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        if (tile_idx == 0) {
            copy_tile_to_dfb<cb_input, cb_x>(dfb_input_obj, dfb_x_obj);
        } else {
            add_tiles_to_dfb<cb_input, cb_x, cb_x>(dfb_input_obj, dfb_x_obj, dfb_x_obj);
        }
    }
    // x^p
    power_tile_to_dfb<cb_x, cb_xpow, cb_logx, cb_decimal, cb_exp_lxmd, cb_y>(
        dfb_x_obj, dfb_xpow_obj, dfb_logx_obj, dfb_decimal_obj, dfb_exp_lxmd_obj, dfb_y_obj, p, p_is_negative);
    dfb_decimal_obj.pop_front(onetile);
#endif
}
