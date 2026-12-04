// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"

// Batched-row permutes that move the token axis of 2 (batch2) or 4 (batch4) tokens between a tile index and
// alternating 16-element rows, over Faces faces; Pack picks the direction. Each reads from the start of DEST and stores
// the permuted copy at a fixed DEST offset (128 for batch2, 256 for batch4). The SFPU runs them on MATH through
// _llk_math_eltwise_unary_sfpu_params_ with VectorMode::RC_custom.

namespace ckernel::sfpu
{
template <bool Pack, std::uint32_t Faces, std::uint32_t Face = 0, std::uint32_t Parity = 0>
inline void batch2_permute()
{
    // SFPTRANSP swaps the register-within-quartet and lane/8 axes.
    // Two transposes plus a register-bit rotation move the token axis
    // between a tile index and alternating 16-element rows. No arithmetic.
    constexpr std::uint32_t row_base    = Face * 16 + Parity * 2;
    constexpr std::uint32_t packed_base = Face * 32 + Parity * 2;
    TTI_SFPLOAD(0, 0, ADDR_MOD_7, Pack ? row_base + 0 : packed_base + 0);
    TTI_SFPLOAD(1, 0, ADDR_MOD_7, Pack ? row_base + 4 : packed_base + 8);
    TTI_SFPLOAD(2, 0, ADDR_MOD_7, Pack ? row_base + 8 : packed_base + 16);
    TTI_SFPLOAD(3, 0, ADDR_MOD_7, Pack ? row_base + 12 : packed_base + 24);
    TTI_SFPLOAD(4, 0, ADDR_MOD_7, Pack ? row_base + 64 : packed_base + 4);
    TTI_SFPLOAD(5, 0, ADDR_MOD_7, Pack ? row_base + 68 : packed_base + 12);
    TTI_SFPLOAD(6, 0, ADDR_MOD_7, Pack ? row_base + 72 : packed_base + 20);
    TTI_SFPLOAD(7, 0, ADDR_MOD_7, Pack ? row_base + 76 : packed_base + 28);
    TTI_SFPTRANSP(0, 0, 0, 0);
    if constexpr (Pack)
    {
        TTI_SFPSWAP(0, 1, 4, 0);
        TTI_SFPSWAP(0, 2, 4, 0);
        TTI_SFPSWAP(0, 3, 5, 0);
        TTI_SFPSWAP(0, 5, 6, 0);
    }
    else
    {
        TTI_SFPSWAP(0, 5, 6, 0);
        TTI_SFPSWAP(0, 3, 5, 0);
        TTI_SFPSWAP(0, 2, 4, 0);
        TTI_SFPSWAP(0, 1, 4, 0);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(0, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 0 : row_base + 0));
    TTI_SFPSTORE(1, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 8 : row_base + 4));
    TTI_SFPSTORE(2, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 16 : row_base + 8));
    TTI_SFPSTORE(3, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 24 : row_base + 12));
    TTI_SFPSTORE(4, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 4 : row_base + 64));
    TTI_SFPSTORE(5, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 12 : row_base + 68));
    TTI_SFPSTORE(6, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 20 : row_base + 72));
    TTI_SFPSTORE(7, 0, ADDR_MOD_7, 128 + (Pack ? packed_base + 28 : row_base + 76));
    if constexpr (Parity == 0)
    {
        batch2_permute<Pack, Faces, Face, 1>();
    }
    else if constexpr (Face + 1 < Faces)
    {
        batch2_permute<Pack, Faces, Face + 1, 0>();
    }
}

template <bool Pack, std::uint32_t Faces, std::uint32_t Face = 0, std::uint32_t Parity = 0, std::uint32_t Group = 0>
inline void batch4_permute()
{
    constexpr std::uint32_t row_base    = Face * 16 + Parity * 2 + Group * 8;
    constexpr std::uint32_t packed_base = Face * 64 + Parity * 2 + Group * 32;
    TTI_SFPLOAD(0, 0, ADDR_MOD_7, Pack ? row_base : packed_base);
    TTI_SFPLOAD(1, 0, ADDR_MOD_7, Pack ? row_base + 4 : packed_base + 4);
    TTI_SFPLOAD(2, 0, ADDR_MOD_7, Pack ? row_base + 64 : packed_base + 8);
    TTI_SFPLOAD(3, 0, ADDR_MOD_7, Pack ? row_base + 68 : packed_base + 12);
    TTI_SFPLOAD(4, 0, ADDR_MOD_7, Pack ? row_base + 128 : packed_base + 16);
    TTI_SFPLOAD(5, 0, ADDR_MOD_7, Pack ? row_base + 132 : packed_base + 20);
    TTI_SFPLOAD(6, 0, ADDR_MOD_7, Pack ? row_base + 192 : packed_base + 24);
    TTI_SFPLOAD(7, 0, ADDR_MOD_7, Pack ? row_base + 196 : packed_base + 28);
    if constexpr (Pack)
    {
        TTI_SFPSWAP(0, 5, 6, 0);
        TTI_SFPSWAP(0, 3, 5, 0);
        TTI_SFPSWAP(0, 2, 4, 0);
        TTI_SFPSWAP(0, 1, 4, 0);
        TTI_SFPTRANSP(0, 0, 0, 0);
    }
    else
    {
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPSWAP(0, 1, 4, 0);
        TTI_SFPSWAP(0, 2, 4, 0);
        TTI_SFPSWAP(0, 3, 5, 0);
        TTI_SFPSWAP(0, 5, 6, 0);
    }
    TTI_SFPSTORE(0, 0, ADDR_MOD_7, 256 + (Pack ? packed_base : row_base));
    TTI_SFPSTORE(1, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 4 : row_base + 4));
    TTI_SFPSTORE(2, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 8 : row_base + 64));
    TTI_SFPSTORE(3, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 12 : row_base + 68));
    TTI_SFPSTORE(4, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 16 : row_base + 128));
    TTI_SFPSTORE(5, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 20 : row_base + 132));
    TTI_SFPSTORE(6, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 24 : row_base + 192));
    TTI_SFPSTORE(7, 0, ADDR_MOD_7, 256 + (Pack ? packed_base + 28 : row_base + 196));
    if constexpr (Group == 0)
    {
        batch4_permute<Pack, Faces, Face, Parity, 1>();
    }
    else if constexpr (Parity == 0)
    {
        batch4_permute<Pack, Faces, Face, 1, 0>();
    }
    else if constexpr (Face + 1 < Faces)
    {
        batch4_permute<Pack, Faces, Face + 1, 0, 0>();
    }
}
} // namespace ckernel::sfpu
