// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

using namespace ckernel;
using namespace ckernel::packer;

// Pack num_tiles consecutive DEST tiles into contiguous L1, Wormhole B0 port.
//
// DEST tile t, face f sits at W = t, Z = f under the packer's W / Z strides: the SDPA chunk keeps [8, 32] tiles
// compact (faces 8 rows apart, tiles 16: sdpa_custom_mm_block_init_pack_short), the SDPA tail in the standard layout
// (faces 16 rows apart, tiles 64: sdpa_custom_mm_block_uninit). Each face is one face_r_dim * 16 datum PACR on packer 0
// (Blackhole issues a PACR per 4 rows over all interfaces instead); consecutive PACRs append in L1 and only the last
// closes the block.

namespace pack_block_wh
{
inline std::uint32_t& tile_datums()
{
    static std::uint32_t datums = 2 * 8 * FACE_C_DIM;
    return datums;
}

inline std::uint32_t& face_datums()
{
    static std::uint32_t datums = 8 * FACE_C_DIM;
    return datums;
}
} // namespace pack_block_wh

/**
 * @brief Configure pack_block_contiguous for the output's tile geometry.
 *
 * @tparam zero_output: Unsupported on Wormhole (must be false).
 * @param face_r_dim: Output face rows.
 * @param num_faces: Output faces per tile (1 or 2: the tile is one DEST stream).
 * @note Pair with @ref _llk_pack_block_contiguous_.
 */
template <bool zero_output = false>
inline void _llk_pack_block_contiguous_mop_config_(const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4)
{
    static_assert(!zero_output, "pack_block_contiguous: zero_output is not supported on Wormhole");
    LLK_ASSERT(num_faces == 1 || num_faces == 2, "pack_block_contiguous (WH): 1- or 2-face tiles only");
    LLK_ASSERT(num_faces * face_r_dim <= 16, "pack_block_contiguous (WH): a tile must fit 16 DEST rows");
    pack_block_wh::tile_datums() = num_faces * face_r_dim * FACE_C_DIM;
    pack_block_wh::face_datums() = face_r_dim * FACE_C_DIM;
}

/**
 * @brief Pack DEST tiles [tile_index, tile_index + num_tiles) to L1 at address.
 *
 * @note Call @ref _llk_pack_block_contiguous_mop_config_ first.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_block_contiguous_(const std::uint32_t tile_index, const std::uint32_t address, const std::uint32_t num_tiles)
{
    const std::uint32_t num_faces = pack_block_wh::tile_datums() / pack_block_wh::face_datums();
    program_packer_destination(address);
    TT_SETADCXX(p_setadc::PAC, pack_block_wh::face_datums() - 1, 0x0);
    for (std::uint32_t t = 0; t < num_tiles; t++)
    {
        set_dst_write_addr(tile_index + t);
        for (std::uint32_t f = 0; f < num_faces; f++)
        {
            TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Z, f);
            const bool last = t + 1 == num_tiles && f + 1 == num_faces;
            TT_PACR(ADDR_MOD_2, 0 /*ZeroWrite*/, PACK_SEL(1), 0 /*OvrdThreadId*/, 0 /*Concat*/, 0 /*Flush*/, last ? 1 : 0 /*Last*/);
        }
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101); // reset Z/W
}
