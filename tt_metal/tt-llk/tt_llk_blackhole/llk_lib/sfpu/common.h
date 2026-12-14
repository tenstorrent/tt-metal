// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "cmath_common.h"
#include "hal/sync.h"
#include "hal_lib/math_common.h"
#include "sfpi.h"
#include "tensor_shape.h"

namespace llk::sfpu
{

/**
 * @brief Whether a call may compute on Dest lanes outside the region it is given.
 */
enum class PaddingAgnostic
{
    Yes,
    No,
};

constexpr std::uint32_t DEST_VECTOR_ROWS     = 4;
constexpr std::uint32_t DEST_VECTOR_ROW_STEP = 1;

constexpr std::uint32_t DEST_VECTOR_COLS     = 8;
constexpr std::uint32_t DEST_VECTOR_COL_STEP = 2;

constexpr std::uint32_t MAX_FACE_VECTORS = (MAX_FACE_R_DIM * MAX_FACE_C_DIM) / (DEST_VECTOR_ROWS * DEST_VECTOR_COLS);

constexpr std::uint32_t DEST_VECTOR_STRIDE     = 2;
constexpr std::uint32_t DEST_TILE_SIZE_VECTORS = MAX_NUM_FACES * MAX_FACE_VECTORS;
constexpr std::uint32_t DEST_SIZE_VECTORS      = DEST_NUM_TILES_FP16 * DEST_TILE_SIZE_VECTORS;

template <DstSync Dst>
inline void assert_dest_index_valid(std::uint32_t dst_index, [[maybe_unused]] const char* message)
{
    LLK_ASSERT((dst_index < get_dest_max_tiles_rt<Dst, DstTileShape::Tile32x32>()), message);
}

/// Start an SFPU calculation on Dest tile @p dst_index: point Dest at it and wait for the math pipe to drain.
template <typename = void>
inline void calculation_start(const std::uint32_t dst_index)
{
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    hal::sync::wait::stall<hal::sync::StallTarget::Sfpu, hal::sync::StallCondition::MathIdle>();
}

/// End an SFPU calculation: reset the Dest address.
template <typename = void>
inline void calculation_end()
{
    hal_lib::clear_dst_reg_addr();
}

/// RAII pair of @ref calculation_start and @ref calculation_end.
class CalculationScope
{
public:
    CalculationScope(const std::uint32_t dst_index)
    {
        calculation_start(dst_index);
    }

    ~CalculationScope()
    {
        calculation_end();
    }
};

} // namespace llk::sfpu
