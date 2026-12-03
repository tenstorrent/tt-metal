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

// Generalized copy_dest_value that works with any DataFormat
template <DataFormat DATA_FORMAT, bool APPROXIMATION_MODE, int ITERATIONS = 8>
void copy_dest_value(const uint dst_index_in, const uint dst_index_out, const uint /* unused */) {
    constexpr InstrModLoadStore instr_mod_index = GetSfpLoadStoreInstrMod<DATA_FORMAT>();
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        const auto in = sfpi::dst_reg[dst_index_in * dst_tile_size_sfpi];
        const auto out = sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi];
        if constexpr (instr_mod_index == InstrModLoadStore::DEFAULT) {
            out.mode<sfpi::DataLayout::FSrcB>(ADDR_MOD_7) = sfpi::vFloat(in.mode<sfpi::DataLayout::FSrcB>(ADDR_MOD_7));
        } else if constexpr (instr_mod_index == InstrModLoadStore::FP16A) {
            out.mode<sfpi::DataLayout::F16a>(ADDR_MOD_7) = sfpi::vFloat(in.mode<sfpi::DataLayout::F16a>(ADDR_MOD_7));
        } else if constexpr (instr_mod_index == InstrModLoadStore::FP16B) {
            out.mode<sfpi::DataLayout::F16b>(ADDR_MOD_7) = sfpi::vFloat(in.mode<sfpi::DataLayout::F16b>(ADDR_MOD_7));
        } else if constexpr (instr_mod_index == InstrModLoadStore::FP32) {
            out.mode<sfpi::DataLayout::F32>(ADDR_MOD_7) = sfpi::vFloat(in.mode<sfpi::DataLayout::F32>(ADDR_MOD_7));
        } else if constexpr (instr_mod_index == InstrModLoadStore::INT32) {
            out.mode<sfpi::DataLayout::U32>(ADDR_MOD_7) = sfpi::vUInt(in.mode<sfpi::DataLayout::U32>(ADDR_MOD_7));
        } else if constexpr (instr_mod_index == InstrModLoadStore::INT8) {
            out.mode<sfpi::DataLayout::SM8>(ADDR_MOD_7) = sfpi::vSMag(in.mode<sfpi::DataLayout::SM8>(ADDR_MOD_7));
        } else {
            static_assert(
                instr_mod_index == InstrModLoadStore::UINT16, "copy_dest_value has no sfpi DataLayout for this format");
            out.mode<sfpi::DataLayout::U16>(ADDR_MOD_7) = sfpi::vUInt(in.mode<sfpi::DataLayout::U16>(ADDR_MOD_7));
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
