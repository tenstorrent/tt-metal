// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "tensix_types.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// sfpi layout that loads and stores Dest in the given mode
constexpr sfpi::DataLayout copy_dest_layout(const InstrModLoadStore mode) {
    switch (mode) {
        case InstrModLoadStore::DEFAULT: return sfpi::DataLayout::FSrcB;
        case InstrModLoadStore::FP16A: return sfpi::DataLayout::F16a;
        case InstrModLoadStore::FP16B: return sfpi::DataLayout::F16b;
        case InstrModLoadStore::FP32: return sfpi::DataLayout::F32;
        case InstrModLoadStore::INT32: return sfpi::DataLayout::I32;
        case InstrModLoadStore::INT8: return sfpi::DataLayout::SM8;
        case InstrModLoadStore::UINT16: return sfpi::DataLayout::U16;
        default: return sfpi::DataLayout::None;
    }
}

// Generalized copy_dest_value that works with any DataFormat
template <DataFormat DATA_FORMAT, bool APPROXIMATION_MODE, int ITERATIONS = 8>
void copy_dest_value(const uint dst_index_in, const uint dst_index_out, const uint /* unused */) {
    constexpr sfpi::DataLayout layout = copy_dest_layout(GetSfpLoadStoreInstrMod<DATA_FORMAT>());
    static_assert(layout != sfpi::DataLayout::None, "copy_dest_value has no sfpi DataLayout for this format");
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        const auto in = sfpi::dst_reg[dst_index_in * dst_tile_size_sfpi].mode<layout>();
        const auto out = sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>();
        if constexpr (layout == sfpi::DataLayout::I32) {
            out = sfpi::vInt(in);
        } else if constexpr (layout == sfpi::DataLayout::SM8) {
            out = sfpi::vSMag(in);
        } else if constexpr (layout == sfpi::DataLayout::U16) {
            out = sfpi::vUInt(in);
        } else {
            out = sfpi::vFloat(in);
        }
        dst_reg++;
    }
}

// Deprecated: Use the DataFormat template parameter version instead
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
[[deprecated("Use copy_dest_value<DataFormat, APPROXIMATION_MODE, ITERATIONS> instead")]]
void copy_dest_value(const uint dst_index_in, const uint dst_index_out, const uint /* unused */) {
    for (int d = 0; d < ITERATIONS; d++) {
        // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
        constexpr uint dst_tile_size_sfpi = 32;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = sfpi::vFloat(sfpi::dst_reg[dst_index_in * dst_tile_size_sfpi]);
        dst_reg++;
    }
}

void copy_dest_value_init() {
    // No initialization required
}

}  // namespace sfpu
}  // namespace ckernel
