// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace hal::unpack
{

/** @brief Select one of the three Quasar unpackers (SrcA/Dest/metadata, SrcB, or SrcS). */
enum class Engine : std::uint8_t
{
    Unpacker0 = 0, ///< SrcA (also handles Dest and metadata unpack).
    Unpacker1 = 1, ///< SrcB.
    Unpacker2 = 2  ///< SrcS.
};

namespace detail
{
constexpr bool is_valid(const Engine engine)
{
    return engine == Engine::Unpacker0 || engine == Engine::Unpacker1 || engine == Engine::Unpacker2;
}

/** @brief UNPACR_NOP Nop_type modes on Quasar. */
enum class NopMode : std::uint32_t
{
    ClearSrc     = 0,
    Delay        = 1,
    SetDataValid = 2
};
} // namespace detail

} // namespace hal::unpack
