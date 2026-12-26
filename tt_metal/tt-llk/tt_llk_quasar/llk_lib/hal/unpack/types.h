// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"

namespace hal::unpack
{

/** @brief Select one of the three Quasar unpacker engines (SrcA/Dest/metadata, SrcB, or SrcS). */
enum class Engine : std::uint8_t
{
    Unpacker0 = 0, ///< SrcA (also handles Dest and SrcB metadata unpack via `.to_dest()` / `.to_metadata()`).
    Unpacker1 = 1, ///< SrcB.
    Unpacker2 = 2, ///< SrcS.
};

/** @brief Select whether an unpack operation hands off the target register bank by setting data-valid. */
enum class DataValid : std::uint32_t
{
    Keep = 0u, ///< Keep writing into the current bank without setting data-valid.
    Set  = 1u, ///< Set data-valid and switch to the next register bank on completion.
};

/** @brief Fill value written to every datum by an UNPACR_NOP source clear. */
enum class ClearValue : std::uint32_t
{
    Zero             = 0u, ///< Clear bank datums to 0.
    NegativeInfinity = 1u, ///< Clear bank datums to negative infinity in the configured output format.
};

/** @brief Select whether an UNPACR_NOP source clear clears only the current write bank or both banks. */
enum class BankScope : std::uint32_t
{
    Current = 0u, ///< Clear only the unpacker's current write bank.
    All     = 1u, ///< Clear both banks of the source register.
};

/** @brief Select which bank-ready handshake an UNPACR_NOP clear or set_dvalid waits on. */
enum class BankWait : std::uint32_t
{
    FpuBank      = 0u, ///< Wait on the FPU read-bank data-ready signal.
    UnpackerBank = 1u, ///< Wait on the unpacker write-bank ready signal.
};

namespace detail
{

/** @brief UNPACR_NOP Nop_type modes on Quasar. */
enum class NopMode : std::uint32_t
{
    ClearSrc     = 0u,
    Delay        = 1u,
    SetDataValid = 2u,
};

constexpr bool is_valid(const Engine engine)
{
    return engine == Engine::Unpacker0 || engine == Engine::Unpacker1 || engine == Engine::Unpacker2;
}

constexpr bool is_valid(const DataValid dvalid)
{
    return dvalid == DataValid::Keep || dvalid == DataValid::Set;
}

constexpr bool is_valid(const ClearValue value)
{
    return value == ClearValue::Zero || value == ClearValue::NegativeInfinity;
}

constexpr bool is_valid(const BankScope scope)
{
    return scope == BankScope::Current || scope == BankScope::All;
}

constexpr bool is_valid(const BankWait wait)
{
    return wait == BankWait::FpuBank || wait == BankWait::UnpackerBank;
}

} // namespace detail

} // namespace hal::unpack
