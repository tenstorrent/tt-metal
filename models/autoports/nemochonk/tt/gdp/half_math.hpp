// SPDX-License-Identifier: Apache-2.0
#pragma once
#if NEMO_GDP_HALF == 3
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "round_source.hpp"

// Round W1 before the binary16 packer, which otherwise rounds an
// exact midpoint up even when its lower neighbor has an even mantissa.
ALWI void nearest_history([[maybe_unused]] uint32_t count) {
    binop_with_scalar_tile_init();
    for (uint32_t tile = 0; tile < count; ++tile) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(nearest_face<8>, tile, VectorMode::RC)));
    }
}
#endif

// W1 uses raw16 pages, like the 16-bit probe in encoding/. The next
// unconditional format reconfiguration restores the normal W2 packer.
ALWI void half_pack([[maybe_unused]] uint32_t cb) {
#if NEMO_GDP_HALF == 2 && defined(TRISC_PACK)
    _llk_pack_reconfig_data_format_<true>(
        static_cast<uint32_t>(DataFormat::Float16_b),
        pack_dst_format[cb],
        get_local_cb_interface(cb).fifo_page_size,
        get_output_tile_c_dim(cb),
        get_output_num_faces(cb),
        get_output_partial_face(cb));
#endif
}
