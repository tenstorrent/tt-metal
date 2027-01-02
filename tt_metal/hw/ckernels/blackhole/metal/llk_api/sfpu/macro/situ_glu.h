// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_sfpu_situ_glu.h"
#include "cmath_common.h"
#include "sfpu/operation.h"
#include "sfpu/row_loop.h"

namespace llk::sfpu {

/// SituGlu: softcap(gate) * sigmoid(gate) * softcap(up), the gated activation of a SiTU MLP.
class SituGlu : public Operation {
public:
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
        ckernel::sfpu::situ_glu_init();
    }

    /**
     * @brief output = situ_glu(gate, up), over shape.
     *
     * The kernel is a hand-scheduled loop over Dest vectors. It addresses its tiles from Dest tile 0.
     *
     * @tparam format: Format Dest holds: Float32, or Float16_b (the result is rounded to nearest)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @tparam Config: The softcap constants
     * @param gate: Dest tile holding the gate
     * @param up: Dest tile holding the up projection
     * @param output: Dest tile the result is written to
     */
    template <
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes,
        class Config = ckernel::sfpu::SituGluConfigKimi>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t gate, const std::uint32_t up, const std::uint32_t output) {
        static_assert(
            format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b,
            "SituGlu: Dest format must be Float32 or Float16_b");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        assert_dest_index_valid<sync>(gate);
        assert_dest_index_valid<sync>(up);
        assert_dest_index_valid<sync>(output);
        SAN_HOOK(unsupported());

        walk_rows<shape>(0, [&](auto vectors) __attribute__((always_inline)) {
            ckernel::sfpu::calculate_situ_glu<format == ::DataFormat::Float32, decltype(vectors)::value, Config>(
                gate, up, output);
        });
    }

    static void uninit() {}
};

}  // namespace llk::sfpu
