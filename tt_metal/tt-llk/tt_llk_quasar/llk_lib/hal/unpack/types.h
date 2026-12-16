// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/validate.h"

namespace hal::unpack
{

/** @brief Select one of the three Quasar unpacker engines (SrcA/Dest/metadata, SrcB, or SrcS). */
enum class Engine : std::uint8_t
{
    Unpacker0 = 0, ///< SrcA (also handles Dest and metadata unpack).
    Unpacker1 = 1, ///< SrcB.
    Unpacker2 = 2, ///< SrcS.
};

/**
 * @brief Select a Quasar unpack register destination route.
 *
 * Numeric values match the 2-bit hardware route selector on UNPACR_TILIZE and RV_UNPACR.
 * Note that @ref Destination::Dest routes through @ref Engine::Unpacker0 (counter selector 0),
 * never counter selector 3 (Packer0); use @ref engine_of to project a destination to its engine.
 */
enum class Destination : std::uint32_t
{
    SrcA = 0u, ///< Unpacker 0 -> SrcA.
    SrcB = 1u, ///< Unpacker 1 -> SrcB.
    SrcS = 2u, ///< Unpacker 2 -> SrcS.
    Dest = 3u, ///< Unpacker 0 -> Dest.
};

/** @brief Select whether an unpack operation hands off the target register bank by setting data-valid. */
enum class DataValid : std::uint32_t
{
    Keep = 0u, ///< Keep writing into the current bank without setting data-valid.
    Set  = 1u, ///< Set data-valid and switch to the next register bank on completion.
};

/** @brief Power-of-2 L1 source tile-offset increment for FACE / FACE_INC / ROW / ROW_INC. */
enum class SrcTileStep : std::uint32_t
{
    Step0  = 0u, ///< Advance source tile offset by 0.
    Step1  = 1u, ///< Advance source tile offset by 1.
    Step2  = 2u, ///< Advance source tile offset by 2.
    Step4  = 3u, ///< Advance source tile offset by 4.
    Step8  = 4u, ///< Advance source tile offset by 8.
    Step16 = 5u, ///< Advance source tile offset by 16.
    Step32 = 6u, ///< Advance source tile offset by 32.
    Step64 = 7u, ///< Advance source tile offset by 64.
};

/** @brief Power-of-2 destination tile-offset increment for FACE / FACE_INC / ROW / ROW_INC. */
enum class DstTileStep : std::uint32_t
{
    Step0 = 0u, ///< Advance destination tile offset by 0.
    Step1 = 1u, ///< Advance destination tile offset by 1.
    Step2 = 2u, ///< Advance destination tile offset by 2.
    Step4 = 3u, ///< Advance destination tile offset by 4.
};

/** @brief Power-of-2 L1 tile-index increment for STRIDE in increment mode (`Step1` encodes `0b000`). */
enum class StrideTileStep : std::uint32_t
{
    Step1   = 0u, ///< Advance L1 tile index by 1.
    Step2   = 1u, ///< Advance L1 tile index by 2.
    Step4   = 2u, ///< Advance L1 tile index by 4.
    Step8   = 3u, ///< Advance L1 tile index by 8.
    Step16  = 4u, ///< Advance L1 tile index by 16.
    Step32  = 5u, ///< Advance L1 tile index by 32.
    Step64  = 6u, ///< Advance L1 tile index by 64.
    Step128 = 7u, ///< Advance L1 tile index by 128.
};

/** @brief Z-counter reset mask for UNPACR_TILIZE (`{DstZ, SrcZ}`). */
enum class TilizeReset : std::uint32_t
{
    None = 0b00u, ///< Do not reset either Z counter.
    SrcZ = 0b01u, ///< Reset source Z counter after the transfer.
    DstZ = 0b10u, ///< Reset destination Z counter after the transfer.
    Both = 0b11u, ///< Reset both source and destination Z counters after the transfer.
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

constexpr bool is_valid(const Destination dest)
{
    return hal::to_underlying(dest) <= hal::to_underlying(Destination::Dest);
}

constexpr bool is_valid(const DataValid dvalid)
{
    return dvalid == DataValid::Keep || dvalid == DataValid::Set;
}

constexpr bool is_valid(const SrcTileStep step)
{
    return hal::to_underlying(step) <= hal::to_underlying(SrcTileStep::Step64);
}

constexpr bool is_valid(const DstTileStep step)
{
    return hal::to_underlying(step) <= hal::to_underlying(DstTileStep::Step4);
}

constexpr bool is_valid(const StrideTileStep step)
{
    return hal::to_underlying(step) <= hal::to_underlying(StrideTileStep::Step128);
}

constexpr bool is_valid(const TilizeReset reset)
{
    return hal::to_underlying(reset) <= hal::to_underlying(TilizeReset::Both);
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

/** @brief Map an unpack @ref Destination route to its physical @ref Engine (Dest maps to Unpacker0). */
constexpr Engine engine_of(const Destination dest)
{
    hal::detail::require(detail::is_valid(dest), "Unpack Destination must be SrcA, SrcB, SrcS, or Dest");
    switch (dest)
    {
        case Destination::SrcA:
        case Destination::Dest:
            return Engine::Unpacker0;
        case Destination::SrcB:
            return Engine::Unpacker1;
        default:
            return Engine::Unpacker2;
    }
}

} // namespace hal::unpack
