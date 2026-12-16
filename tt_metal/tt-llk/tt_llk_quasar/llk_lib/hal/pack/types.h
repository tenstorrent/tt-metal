// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace hal::pack
{

/** @brief Select one of the two Quasar packer engines (`Packer0` = Dest -> L1, `Packer1` = SrcS -> L1). */
enum class Engine : std::uint8_t
{
    Packer0 = 0, ///< Dest -> L1 (supports tile, face, row, stride, untilize, and live-register `RV_PACR`).
    Packer1 = 1, ///< SrcS -> L1 (supports tile, face, row, stride, and whole-tile `RV_PACR`; does not support untilize).
};

/** @brief Select whether a pack operation releases the source register bank by clearing data-valid. */
enum class DataValid : std::uint32_t
{
    Keep  = 0u, ///< Keep reading from the current source bank without clearing data-valid.
    Clear = 1u, ///< Clear data-valid and release the source register bank on completion.
};

/**
 * @brief Select how `PACR_STRIDE` interprets `src_row_mul4` (`Src_Row_Idx_Inc` bit).
 *
 * @note In @ref Increment mode, `src_row_mul4 == 0` resets the source row (Y) counter to 0;
 *       values `1..63` post-increment it by `4 * src_row_mul4` rows (`4..252`). Issuing
 *       `PACR_STRIDE` with @ref DataValid::Clear also resets the source row counter.
 */
enum class StrideSrcRowMode : std::uint32_t
{
    Offset    = 0u, ///< Add `4 * src_row_mul4` as a non-persistent offset onto the source row counter.
    Increment = 1u, ///< Read at the current source row counter, then post-increment by `4 * src_row_mul4` (`0` resets to 0).
};

namespace detail
{

constexpr bool is_valid(const Engine engine)
{
    return engine == Engine::Packer0 || engine == Engine::Packer1;
}

constexpr bool is_valid(const DataValid dvalid)
{
    return dvalid == DataValid::Keep || dvalid == DataValid::Clear;
}

constexpr bool is_valid(const StrideSrcRowMode mode)
{
    return mode == StrideSrcRowMode::Offset || mode == StrideSrcRowMode::Increment;
}

} // namespace detail

} // namespace hal::pack
