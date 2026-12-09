// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: copy of one Dest tile to another (ext.vec_binary_family, vec_copy). Moved from
// tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_copy_dest_values.h (the SFPI overload
// copy_dest_value<false, 8>, which 1.0's copy_dest_values(in, out) runs): one SFPLOAD and one SFPSTORE per
// iteration in the implied (Dest) format. No init.

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// copy's init: nothing.
inline void vec_copy_dest_init()
{
}

/// out = in on Iterations iterations from the Dest row counter on; SFPI row addresses (Dest rows / 2).
template <int Iterations>
inline void vec_copy_dest_iterations(const std::uint32_t in, const std::uint32_t out)
{
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::dst_reg[out] = sfpi::vFloat(sfpi::dst_reg[in]);
        sfpi::dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
