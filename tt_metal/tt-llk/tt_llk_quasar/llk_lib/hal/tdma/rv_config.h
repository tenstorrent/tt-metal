// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "buffer_descriptor.h"
#include "tensix_types.h"

namespace hal::tdma
{

/**
 * @brief Fixed configuration of an RV_PACR or RV_UNPACR transfer. The operation selects the transform and addressing mode.
 *
 * `inc_src` and `inc_dst` independently advance the respective tile counters after the transfer;
 * neither selects counter-indexed addressing (`_inc`).
 */
struct RvConfig
{
    DataFormat src_format = DataFormat::Float16_b;
    DataFormat dst_format = DataFormat::Float16_b;
    TileSize tile_size    = TileSize::Tile32x32;
    bool inc_src          = false;
    bool inc_dst          = false;
};

} // namespace hal::tdma
