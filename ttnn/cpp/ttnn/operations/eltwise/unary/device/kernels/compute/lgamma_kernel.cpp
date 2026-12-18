// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"  // FillScalar
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/extended.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp"  // Ltz
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/special.hpp"     // Where, LgammaStirlingFloat, LgammaAdjusted
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/trig.hpp"        // Sin
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/rounding.hpp"    // Floor, Round
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"        // Abs
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"        // Log
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);

    constexpr float M_PI = 3.14159265358979323846f;

    DataflowBuffer dfb_in_obj(dfb::in);
    DataflowBuffer dfb_out_obj(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::out);

    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_tiles),
        // x -> D0 (owns the wait), x -> D1.
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::PerTile, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D0>{dfb_in_obj},
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D1>{dfb_in_obj},
        // D2 = 0.5 ; D1 = x - 0.5 ; D1 = (x-0.5 < 0)
        ckl::FillScalar<ckl::Dst::D2>{0.5f},
        ckl::SubBinary<ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>{},
        ckl::Ltz<ckl::Dst::D1>{},
        // D2 = 1.0 ; D2 = 1 - x
        ckl::FillScalar<ckl::Dst::D2>{1.0f},
        ckl::SubBinary<ckl::Dst::D2, ckl::Dst::D0, ckl::Dst::D2>{},
        // D1 = z = where(cond=D1, a=1-x, b=x)
        ckl::Where<DataFormat::Float32, ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D0, ckl::Dst::D1>{},
        // D1 = log z
        ckl::Log<ckl::Approx::Exact, ckl::Dst::D1>{},
        // D0 = stirling(x=D0, log_z=D1)
        ckl::LgammaStirlingFloat<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
        // D2 = M_PI ; reload x -> D1, D3 ; D3 = round(x) ; D1 = sin((x - round(x)) * M_PI)
        // x - round(x) is the signed distance to the nearest integer, so the sine argument stays in
        // [-pi/2, pi/2] and keeps its relative precision next to a pole, on either side of it. The
        // sign can differ from sin(pi * x), which is fine: only log|sin| is used below.
        ckl::FillScalar<ckl::Dst::D2>{M_PI},
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D1>{dfb_in_obj},
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D3>{dfb_in_obj},
        ckl::Round<ckl::Dst::D3>{},
        ckl::SubBinary<ckl::Dst::D1, ckl::Dst::D3, ckl::Dst::D1>{},
        ckl::MulBinary<ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D1>{},
        ckl::Sin<ckl::Dst::D1>{},
        // reload x -> D2, D3 ; D3 = floor(x) ; D2 = (x == floor(x))
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D2>{dfb_in_obj},
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D3>{dfb_in_obj},
        ckl::Floor<ckl::Dst::D3>{},
        ckl::EqBinary<ckl::Dst::D2, ckl::Dst::D3, ckl::Dst::D2>{},
        // D3 = 0 ; D1 = where(cond=D2, a=0, b=sin) -> 0 at integers else sin
        ckl::FillScalar<ckl::Dst::D3>{0.0f},
        ckl::Where<DataFormat::Float32, ckl::Dst::D2, ckl::Dst::D3, ckl::Dst::D1, ckl::Dst::D1>{},
        // D1 = log|D1|
        ckl::Abs<ckl::Dst::D1>{},
        ckl::Log<ckl::Approx::Exact, ckl::Dst::D1>{},
        // reload x -> D2 (owns the pop) ; D0 = adjusted(stirling=D0, logsin=D1, x=D2)
        ckl::CopyTile<
            ckl::input(dfb::in, ckl::WaitPolicy::None, ckl::PopPolicy::PerTile, ckl::DataFormatReconfig::Disabled),
            ckl::Dst::D2>{dfb_in_obj},
        ckl::LgammaAdjusted<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D2, ckl::Dst::D0>{},
        ckl::PackTile<ckl::output(
            dfb::out, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, ckl::DataFormatReconfig::Disabled)>{
            dfb_out_obj});
}
