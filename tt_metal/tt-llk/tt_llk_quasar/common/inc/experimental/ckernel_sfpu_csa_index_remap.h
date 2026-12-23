// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "sfpi.h"

namespace ckernel::sfpu
{

constexpr int CSA_LOCAL_ROW_LOW_MASK   = 0x1F;
constexpr int CSA_BANK_DEVICE_SHIFT    = 9;
constexpr int CSA_BANK_DEVICE_MASK     = 0x7E0;
constexpr int CSA_LOCAL_ROW_HIGH_MASK  = 0x3FE0;
constexpr int CSA_LOCAL_ROW_HIGH_SHIFT = 6;
constexpr int CSA_OUTPUT_BANK_MASK     = 0x7;
constexpr int CSA_OUTPUT_BANK_SHIFT    = 14;
constexpr int CSA_OUTPUT_ROW_SHIFT     = 3;

// The two masks above that are applied to an already-shifted value, pre-shifted to match it.
constexpr int CSA_LOCAL_ROW_HIGH_MASK_SHIFTED = CSA_LOCAL_ROW_HIGH_MASK << CSA_LOCAL_ROW_HIGH_SHIFT;
constexpr int CSA_OUTPUT_BANK_MASK_SHIFTED    = CSA_OUTPUT_BANK_MASK << CSA_OUTPUT_BANK_SHIFT;

/**
 * @brief Remap CSA distributed Int32 indices in place to window-relative [bank | row-in-bank] indices.
 *
 * The Blackhole SFPI kernel, with the sfpi names qualified. Inputs and results are non-negative and below 2**31, so
 * whether `>>` is arithmetic or logical does not matter.
 *
 * @tparam ITERATIONS: Number of SFPU iterations; 32 walks one whole tile in a single RC_custom call.
 * @tparam ROW_OFFSET: Window offset added to the compressed position.
 * @note Needs a 32-bit Dest holding Int32, named as I32 on the load and store like the other Quasar Int32 kernels.
 *       Run the common SFPU init (csa_index_remap_init) first; there is no op-specific init.
 */
template <int ITERATIONS, std::uint32_t ROW_OFFSET>
inline void _csa_index_remap_()
{
    // The four masks are bound here and held in LREGs across the loop. Inside it each one is an
    // SFPLOADI on every iteration, which on a 32-iteration pass over a tile is four of the body's
    // instructions spent re-materializing constants.
    const sfpi::vInt local_row_low_mask  = CSA_LOCAL_ROW_LOW_MASK;
    const sfpi::vInt bank_device_mask    = CSA_BANK_DEVICE_MASK;
    const sfpi::vInt local_row_high_mask = CSA_LOCAL_ROW_HIGH_MASK_SHIFTED;
    const sfpi::vInt output_bank_mask    = CSA_OUTPUT_BANK_MASK_SHIFTED;

    for (int d = 0; d < ITERATIONS; ++d)
    {
        // Input: [device:3 | bank:3 | bank-local row:14].
        // Convert the distributed 256-row chunks into a global compressed
        // position, add the window offset, then encode [bank | row-in-bank].
        sfpi::vInt packed = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        // Shifted first and masked after, rather than the other way round: SFPAND overwrites its
        // destination and SFPSHFT does not, so taking the two shifted fields first leaves `packed`
        // live for the low field, whose AND can then consume it. Masking after the shift drops the
        // same bits, since the mask is the pre-shifted one.
        sfpi::vInt local_row_high = (packed << CSA_LOCAL_ROW_HIGH_SHIFT) & local_row_high_mask;
        sfpi::vInt bank_device    = (packed >> CSA_BANK_DEVICE_SHIFT) & bank_device_mask;
        sfpi::vInt cpos           = (packed & local_row_low_mask) | bank_device | local_row_high;
        sfpi::vInt row            = cpos + static_cast<int>(ROW_OFFSET);
        // Same reordering on the output encode, so that `row` survives into the shift below it.
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = ((row << CSA_OUTPUT_BANK_SHIFT) & output_bank_mask) | (row >> CSA_OUTPUT_ROW_SHIFT);
        sfpi::dst_reg++;
    }
}

} // namespace ckernel::sfpu
