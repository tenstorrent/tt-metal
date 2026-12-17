// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "rwc/types.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/register_geometry.h"
#include "utils/validate.h"

/**
 * @brief Quasar Tensix register-file control for SrcA, SrcB, SrcBMetadata, SrcS, and Dest
 *        (SETDVALID, CLEARDVALID, ZEROSRC, ZEROACC).
 *
 * Register files are exposed as zero-size composable handles (@ref SrcA, @ref SrcB,
 * @ref SrcBMetadata, @ref SrcS::Unpacker, @ref SrcS::Packer, and @ref Dest). Combine source handles
 * with `|` to issue a single instruction across multiple targets, and use `.operation()` on any
 * handle to obtain a `constexpr hal::Operation` for MOP or replay composition:
 *
 * @code
 * using namespace hal::tensix_registers;
 *
 * SrcA.zero<SrcBank::Read>();
 * (SrcA | SrcB).zero<SrcBank::All>();
 * (SrcB | SrcBMetadata).set_dvalid();
 * (SrcA | SrcB).clear_dvalid<BankSwitch::Keep>();
 * SrcS::Unpacker.clear_dvalid();
 * Dest.zero_row<DestMode::Bit16, hal::rwc::AddrModId {0u}, 12u>();
 * constexpr auto face = Dest.operation().zero_face<DestMode::Bit32, hal::rwc::AddrModId {1u}, 3u>();
 * Dest.zero_all();
 * Dest.pulse_dvalid<DestClient::Math>();
 *
 * constexpr hal::Operation op = (SrcA | SrcB).operation().clear_dvalid();
 * @endcode
 *
 * @note SETDVALID (`0x57`) is a TDMA instruction that marks the current write bank valid and advances
 *       the selected write bank ID without writing data or updating implied source formats. Setting
 *       @ref SrcB without @ref SrcBMetadata advances the SrcB data write-bank pointer independently
 *       of the sparse-matmul metadata write-bank pointer; only @ref reset_src_dvalid realigns them.
 * @note Execution resource and stalling: CLEARDVALID (`0x36`), ZEROSRC (`0x11`), and ZEROACC (`0x10`)
 *       execute on instruction issue, which hardware classifies under `hal::sync::StallTarget::Fpu`
 *       (not `StallTarget::Tdma`). Wait for prior Unpack, Pack, or SFPU work with
 *       `hal::sync::wait::stall<hal::sync::StallTarget::Fpu, ...>()` before issuing ZEROSRC,
 *       ZEROACC, `Dest.pulse_dvalid()`, or `Dest.reset_dvalid()`.
 * @note Per-client Dest dvalid wait mask, polarity, toggle mask, and auto bank-ID toggle are
 *       programmed directly through `hal::cfg::UnpackToDestDvalidCtrl`,
 *       `hal::cfg::MathDestDvalidCtrl`, `hal::cfg::SfpuDestDvalidCtrl`, and
 *       `hal::cfg::PackDestDvalidCtrl` (leaving them zero preserves manual semaphore-managed Dest
 *       sync via `hal::sync::semaphore`).
 * @note ZEROACC zero-flag semantics and hazards:
 *       - ZEROACC updates Dest zero-flags rather than overwriting physical Dest SRAM. Flag-honoring
 *         FPU and Packer consumers read flagged rows as 0 (except FPU max-pool ops GMPOOL,
 *         MPOOL3S1, and MPOOL3S2, which read flagged rows as `-inf`).
 *       - Reading a zero-flagged Dest row via SFPLOAD/SFPLOADMACRO or performing a partial-column
 *         SFPSTORE / UNPACR_TO_DEST write to a zero-flagged row produces undefined behavior.
 *       - ZEROACC does not wait for Dest data-valid (it is not a Dest dvalid client); ensure no
 *         peer client still owns the target Dest bank before issuing ZEROACC.
 *       - Concurrent ZEROACC and UNPACR_TO_DEST / SFPU / RISC-MMIO Dest writes drop the regular
 *         zero-flag clear (even on disjoint rows for UNPACR_TO_DEST / SFPU); drain Dest writers
 *         before issuing ZEROACC.
 * @note ZEROACC mode and addressing rules:
 *       - Both issue and `.operation()` forms take row offsets and face indices as compile-time
 *         template arguments. `Dest.zero_half` accepts a runtime @ref DestHalf.
 *       - `Dest.zero_row` and `Dest.zero_face` apply `AddrMod` (`0..7`) to advance RWC counters;
 *         `Dest.zero_half` and `Dest.zero_all` ignore `AddrMod` and `DestMode` (clearing both 16-bit
 *         and 32-bit views of the half / entire Dest).
 *       - In `Dest.zero_face`, when `hal::cfg::DestAccessCfg::ZeroaccAbsoluteTileMode` is 0, the
 *         face index is relative to the Dest half holding the issuing thread's current Dest address
 *         (adding +32 faces in @ref DestMode::Bit16 or +16 faces in @ref DestMode::Bit32 when the
 *         issuing thread addresses the upper half).
 *       - All `Dest.zero_*` encoders keep instruction bits `[23:22]` clear so ZEROACC never
 *         accidentally clears SrcA/SrcB data-valid bits.
 */
namespace hal::tensix_registers
{

/** @brief Total Dest rows in 16-bit mode (`0..1023`). */
inline constexpr std::uint32_t ZEROACC_ROWS_16B = hal::register_geometry::DEST_ROWS_16B;

/** @brief Total Dest rows in 32-bit mode (`0..511`). */
inline constexpr std::uint32_t ZEROACC_ROWS_32B = hal::register_geometry::DEST_ROWS_32B;

/** @brief Total 16-row Dest faces in 16-bit mode (`0..63`; `0..31` per half). */
inline constexpr std::uint32_t ZEROACC_FACES_16B = hal::register_geometry::DEST_FACES_16B;

/** @brief Total 16-row Dest faces in 32-bit mode (`0..31`; `0..15` per half). */
inline constexpr std::uint32_t ZEROACC_FACES_32B = hal::register_geometry::DEST_FACES_32B;

/** @brief Control whether clearing SrcA/SrcB dvalid switches to the opposite bank. */
enum class BankSwitch : std::uint8_t
{
    Advance = 0u, ///< Normal clear: clear dvalid and advance the read bank ID.
    Keep    = 1u, ///< Clear dvalid without switching bank (`CLEARDVALID.reset[1]`).
};

/** @brief 4-bit Dest client mask for `Dest.pulse_dvalid` and `Dest.reset_dvalid` (`{Pack, Sfpu, Math, UnpackToDest}`). */
enum class DestClient : std::uint8_t
{
    None         = 0u,
    UnpackToDest = 1u << 0,
    Math         = 1u << 1,
    Sfpu         = 1u << 2,
    Pack         = 1u << 3,
    All          = UnpackToDest | Math | Sfpu | Pack,
};

inline constexpr DestClient operator|(const DestClient lhs, const DestClient rhs)
{
    return static_cast<DestClient>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr DestClient operator&(const DestClient lhs, const DestClient rhs)
{
    return static_cast<DestClient>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

/** @brief Control whether pulsing Dest client dvalid also resets that client's bank ID to 0. */
enum class DestBankAction : std::uint8_t
{
    Advance      = 0u, ///< Pulse `last` only (double-buffered / half-sync bank toggle).
    ResetToBank0 = 1u, ///< Pulse `last` and reset the pulsed client(s)' bank ID to 0 (full-sync).
};

/** @brief Select which SrcA/SrcB bank(s) ZEROSRC targets. */
enum class SrcBank : std::uint8_t
{
    Write = 0u, ///< Current unpacker write bank.
    Read  = 1u, ///< Current math read bank.
    All   = 2u, ///< Both banks.
};

/**
 * @brief Format encoding for ZEROSRC `-inf` initialization (`{packed_fmt, int_fmt, exp_bias}`).
 *
 * Bits: bit 0 = 8-bit exponent (`0` = 5-bit FP16A, `1` = 8-bit BF16/FP32), bit 1 = integer format,
 * bit 2 = packed format (packed 2x formats).
 */
enum class NegInfFormat : std::uint8_t
{
    Fp5Exp       = 0b000u, ///< Unpacked floating point, 5-bit exponent (FP16A).
    Fp8Exp       = 0b001u, ///< Unpacked floating point, 8-bit exponent (BF16/FP32).
    Int          = 0b010u, ///< Unpacked integer.
    PackedFp5Exp = 0b100u, ///< Packed floating point, 5-bit exponent.
    PackedFp8Exp = 0b101u, ///< Packed floating point, 8-bit exponent.
    PackedInt    = 0b110u, ///< Packed integer.
};

/** @brief Select 16-bit vs 32-bit Dest addressing for row/face ZEROACC. */
enum class DestMode : std::uint8_t
{
    Bit16 = 0u,
    Bit32 = 1u,
};

/** @brief Select lower or upper half of Dest for `Dest.zero_half` (32-bit underlying type avoids `zext.b` on runtime calls). */
enum class DestHalf : std::uint32_t
{
    Lower = 0u,
    Upper = 1u,
};

/** @brief Select whether ZEROACC sets zero-flags (emulate zero) or clears them (mark initialized). */
enum class ZeroFlagAction : std::uint8_t
{
    SetZero   = 0u, ///< Set zero-flags (normal accumulator clear).
    ClearZero = 1u, ///< Clear zero-flags (treat targeted Dest rows as initialized).
};

namespace detail
{
inline constexpr std::uint8_t SRC_A_BIT            = 1u << 0;
inline constexpr std::uint8_t SRC_B_BIT            = 1u << 1;
inline constexpr std::uint8_t SRC_S_UNPACKER_BIT   = 1u << 2;
inline constexpr std::uint8_t SRC_B_METADATA_BIT   = 1u << 3;
inline constexpr std::uint8_t SRC_S_PACKER_BIT     = 1u << 4;
inline constexpr std::uint8_t SRC_ALL_MASK         = 0x1fu;
inline constexpr std::uint8_t DEST_DVALID_BITS_MAX = 0xfu;

enum class ZeroAccMode : std::uint32_t
{
    Row  = 0u,
    Face = 1u,
    Half = 2u,
    All  = 3u,
};

constexpr bool is_valid(const BankSwitch bank_switch)
{
    return bank_switch == BankSwitch::Advance || bank_switch == BankSwitch::Keep;
}

constexpr bool is_valid(const DestClient clients)
{
    return hal::to_underlying(clients) <= hal::to_underlying(DestClient::All);
}

constexpr bool is_valid_nonempty(const DestClient clients)
{
    const std::uint32_t raw = hal::to_underlying(clients);
    return raw != 0u && raw <= hal::to_underlying(DestClient::All);
}

constexpr bool is_valid(const DestBankAction action)
{
    return action == DestBankAction::Advance || action == DestBankAction::ResetToBank0;
}

constexpr bool is_valid(const SrcBank bank)
{
    return bank == SrcBank::Write || bank == SrcBank::Read || bank == SrcBank::All;
}

constexpr bool is_valid(const NegInfFormat format)
{
    switch (format)
    {
        case NegInfFormat::Fp5Exp:
        case NegInfFormat::Fp8Exp:
        case NegInfFormat::Int:
        case NegInfFormat::PackedFp5Exp:
        case NegInfFormat::PackedFp8Exp:
        case NegInfFormat::PackedInt:
            return true;
        default:
            return false;
    }
}

constexpr bool is_valid(const DestMode mode)
{
    return mode == DestMode::Bit16 || mode == DestMode::Bit32;
}

constexpr bool is_valid(const DestHalf half)
{
    return half == DestHalf::Lower || half == DestHalf::Upper;
}

constexpr bool is_valid(const ZeroFlagAction action)
{
    return action == ZeroFlagAction::SetZero || action == ZeroFlagAction::ClearZero;
}

constexpr std::uint32_t max_zeroacc_rows(const DestMode mode)
{
    return mode == DestMode::Bit32 ? ZEROACC_ROWS_32B : ZEROACC_ROWS_16B;
}

constexpr std::uint32_t max_zeroacc_faces(const DestMode mode)
{
    return mode == DestMode::Bit32 ? ZEROACC_FACES_32B : ZEROACC_FACES_16B;
}

template <ZeroAccMode ClearMode, DestMode Mode, hal::rwc::AddrModId AddrMod, ZeroFlagAction Action>
constexpr __attribute__((always_inline)) hal::Operation encode_zeroacc(const std::uint32_t where)
{
    static_assert(is_valid(Mode), "ZEROACC DestMode must be Bit16 or Bit32");
    static_assert(hal::rwc::detail::is_valid(AddrMod), "ZEROACC AddrMod must be in [0, 7]");
    static_assert(is_valid(Action), "ZEROACC ZeroFlagAction must be SetZero or ClearZero");
    return hal::detail::make_operation(TT_OP_ZEROACC(
        hal::to_underlying(ClearMode), hal::to_underlying(Mode), hal::to_underlying(Action), static_cast<std::uint32_t>(hal::to_underlying(AddrMod)), where));
}
} // namespace detail

// ---------------- Composable source register handles ----------------

/**
 * @brief Zero-size handle to one or more source register / metadata targets.
 *
 * Use @ref SrcA, @ref SrcB, @ref SrcBMetadata, @ref SrcS::Unpacker, @ref SrcS::Packer, or combine
 * them with `|` to target multiple registers in a single instruction.
 *
 * @tparam SetMask: Non-empty 5-bit SETDVALID target mask.
 */
template <std::uint8_t SetMask>
class SourceRegister
{
    static_assert(SetMask != 0u && SetMask <= detail::SRC_ALL_MASK, "SourceRegister mask must be non-zero and fit in five bits");

    static constexpr std::uint32_t src_ab_mask = static_cast<std::uint32_t>(SetMask & (detail::SRC_A_BIT | detail::SRC_B_BIT));
    static constexpr std::uint32_t srcs_clear_mask =
        (((SetMask & detail::SRC_S_UNPACKER_BIT) != 0u) ? 0x1u : 0u) | (((SetMask & detail::SRC_S_PACKER_BIT) != 0u) ? 0x2u : 0u);
    static constexpr bool has_metadata = (SetMask & detail::SRC_B_METADATA_BIT) != 0u;
    static constexpr bool only_src_ab  = (SetMask & ~(detail::SRC_A_BIT | detail::SRC_B_BIT)) == 0u;

public:
    /** @brief Encode source-register instructions without issuing them, for MOP or replay use. */
    class Operations
    {
    public:
        /** @brief Encode SETDVALID for the selected target(s). */
        constexpr hal::Operation set_dvalid() const
        {
            static_assert(
                !has_metadata || ((SetMask & detail::SRC_B_BIT) != 0u),
                "SETDVALID with SrcBMetadata must also include SrcB to keep metadata and SrcB bank pointers aligned");
            return hal::detail::make_operation(TT_OP_SETDVALID(static_cast<std::uint32_t>(SetMask)));
        }

        /**
         * @brief Encode CLEARDVALID for the selected SrcA/SrcB and/or SrcS target(s).
         *
         * @tparam Switch: Whether SrcA/SrcB clears advance the read bank ID (defaults to @ref BankSwitch::Advance).
         */
        template <BankSwitch Switch = BankSwitch::Advance>
        constexpr hal::Operation clear_dvalid() const
        {
            static_assert(!has_metadata, "CLEARDVALID cannot clear SrcBMetadata; use reset_src_dvalid() to realign metadata");
            static_assert(detail::is_valid(Switch), "CLEARDVALID BankSwitch must be Advance or Keep");
            static_assert(Switch != BankSwitch::Keep || src_ab_mask != 0u, "BankSwitch::Keep only applies when clearing SrcA and/or SrcB");
            constexpr std::uint32_t reset_bits = (Switch == BankSwitch::Keep) ? 0x2u : 0x0u;
            return hal::detail::make_operation(TT_OP_CLEARDVALID(src_ab_mask, srcs_clear_mask, 0u, 0u, 0u, reset_bits));
        }

        /**
         * @brief Encode one fused CLEARDVALID that clears the selected SrcA/SrcB/SrcS target(s)
         *        and pulses `dest_pulse_last` for @p Clients (e.g. for tight MOP `end_op` slots).
         *
         * @tparam Clients: Non-empty mask of Dest clients to pulse.
         * @tparam BankAction: Whether pulsing @p Clients also resets their Dest bank IDs to 0.
         * @tparam Switch: Whether SrcA/SrcB clears advance the read bank ID.
         */
        template <DestClient Clients, DestBankAction BankAction = DestBankAction::Advance, BankSwitch Switch = BankSwitch::Advance>
        constexpr hal::Operation clear_dvalid_and_pulse_dest() const
        {
            static_assert(!has_metadata, "CLEARDVALID cannot clear SrcBMetadata; use reset_src_dvalid() to realign metadata");
            static_assert(detail::is_valid_nonempty(Clients), "pulse_dvalid DestClient mask must be non-zero and fit in four bits");
            static_assert(detail::is_valid(BankAction), "DestBankAction must be Advance or ResetToBank0");
            static_assert(detail::is_valid(Switch), "CLEARDVALID BankSwitch must be Advance or Keep");
            static_assert(Switch != BankSwitch::Keep || src_ab_mask != 0u, "BankSwitch::Keep only applies when clearing SrcA and/or SrcB");
            constexpr std::uint32_t client_bits     = hal::to_underlying(Clients);
            constexpr std::uint32_t bank_reset_bits = (BankAction == DestBankAction::ResetToBank0) ? client_bits : 0u;
            constexpr std::uint32_t reset_bits      = (Switch == BankSwitch::Keep) ? 0x2u : 0x0u;
            return hal::detail::make_operation(TT_OP_CLEARDVALID(src_ab_mask, srcs_clear_mask, 0u, bank_reset_bits, client_bits, reset_bits));
        }

        /** @brief Encode ZEROSRC clearing @p Bank of the selected SrcA/SrcB target(s) to 0. */
        template <SrcBank Bank>
        constexpr hal::Operation zero() const
        {
            static_assert(only_src_ab, "ZEROSRC only supports SrcA, SrcB, or SrcA | SrcB");
            static_assert(detail::is_valid(Bank), "ZEROSRC SrcBank must be Write, Read, or All");
            constexpr std::uint32_t bank_mask  = (Bank == SrcBank::All) ? 1u : 0u;
            constexpr std::uint32_t write_mode = (Bank == SrcBank::Read) ? 1u : 0u;
            return hal::detail::make_operation(TT_OP_ZEROSRC(0u, 0u, 0u, 0u, write_mode, bank_mask, src_ab_mask));
        }

        /** @brief Encode ZEROSRC filling @p Bank of the selected SrcA/SrcB target(s) with `-inf` in @p Format. */
        template <SrcBank Bank, NegInfFormat Format>
        constexpr hal::Operation fill_neginf() const
        {
            static_assert(only_src_ab, "ZEROSRC only supports SrcA, SrcB, or SrcA | SrcB");
            static_assert(detail::is_valid(Bank), "ZEROSRC SrcBank must be Write, Read, or All");
            static_assert(detail::is_valid(Format), "ZEROSRC NegInfFormat must be a valid format encoding");
            constexpr std::uint32_t fmt        = hal::to_underlying(Format);
            constexpr std::uint32_t exp_bias   = (fmt >> 0u) & 1u;
            constexpr std::uint32_t int_fmt    = (fmt >> 1u) & 1u;
            constexpr std::uint32_t packed_fmt = (fmt >> 2u) & 1u;
            constexpr std::uint32_t bank_mask  = (Bank == SrcBank::All) ? 1u : 0u;
            constexpr std::uint32_t write_mode = (Bank == SrcBank::Read) ? 1u : 0u;
            return hal::detail::make_operation(TT_OP_ZEROSRC(packed_fmt, int_fmt, exp_bias, 1u /*neginf*/, write_mode, bank_mask, src_ab_mask));
        }
    };

    /** @brief Return an encoding view for the selected target(s). */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue immediate SETDVALID for the selected target(s). */
    inline __attribute__((always_inline)) void set_dvalid() const
    {
        hal::detail::run_immediate<Operations {}.set_dvalid()>();
    }

    /** @brief Issue immediate CLEARDVALID for the selected SrcA/SrcB and/or SrcS target(s). */
    template <BankSwitch Switch = BankSwitch::Advance>
    inline __attribute__((always_inline)) void clear_dvalid() const
    {
        hal::detail::run_immediate<Operations {}.template clear_dvalid<Switch>()>();
    }

    /** @brief Issue one fused immediate CLEARDVALID clearing the selected Src target(s) and pulsing Dest @p Clients. */
    template <DestClient Clients, DestBankAction BankAction = DestBankAction::Advance, BankSwitch Switch = BankSwitch::Advance>
    inline __attribute__((always_inline)) void clear_dvalid_and_pulse_dest() const
    {
        hal::detail::run_immediate<Operations {}.template clear_dvalid_and_pulse_dest<Clients, BankAction, Switch>()>();
    }

    /** @brief Issue immediate ZEROSRC clearing @p Bank of the selected SrcA/SrcB target(s) to 0. */
    template <SrcBank Bank>
    inline __attribute__((always_inline)) void zero() const
    {
        hal::detail::run_immediate<Operations {}.template zero<Bank>()>();
    }

    /** @brief Issue immediate ZEROSRC filling @p Bank of the selected SrcA/SrcB target(s) with `-inf` in @p Format. */
    template <SrcBank Bank, NegInfFormat Format>
    inline __attribute__((always_inline)) void fill_neginf() const
    {
        hal::detail::run_immediate<Operations {}.template fill_neginf<Bank, Format>()>();
    }
};

/** @brief Combine two source register handles into one multi-target handle. */
template <std::uint8_t Lhs, std::uint8_t Rhs>
constexpr SourceRegister<static_cast<std::uint8_t>(Lhs | Rhs)> operator|(SourceRegister<Lhs>, SourceRegister<Rhs>)
{
    return {};
}

/** @brief Source register A handle. */
inline constexpr SourceRegister<detail::SRC_A_BIT> SrcA {};

/** @brief Source register B handle. */
inline constexpr SourceRegister<detail::SRC_B_BIT> SrcB {};

/** @brief Sparse-matmul SrcB metadata handle (combine with @ref SrcB via `SrcB | SrcBMetadata` for SETDVALID). */
inline constexpr SourceRegister<detail::SRC_B_METADATA_BIT> SrcBMetadata {};

/** @brief SrcS unpacker and packer data-valid handles. */
namespace SrcS
{
inline constexpr SourceRegister<detail::SRC_S_UNPACKER_BIT> Unpacker {};
inline constexpr SourceRegister<detail::SRC_S_PACKER_BIT> Packer {};
} // namespace SrcS

namespace operation
{
/** @brief Encode CLEARDVALID full Src reset (clears all Src dvalid bits and resets read/write bank IDs to 0). */
constexpr __attribute__((always_inline)) hal::Operation reset_src_dvalid()
{
    return hal::detail::make_operation(TT_OP_CLEARDVALID(0u, 0u, 0u, 0u, 0u, 0x1u));
}

/**
 * @brief Encode one fused CLEARDVALID resetting all Src dvalid state and selected Dest dvalid bits / client bank IDs.
 *
 * @tparam DvalidBitsMask: 4-bit mask over the four hardware Dest dvalid bits (defaults to `0xf`).
 * @tparam BankResetClients: Dest clients whose bank IDs are reset to 0 (defaults to @ref DestClient::All).
 */
template <std::uint8_t DvalidBitsMask = detail::DEST_DVALID_BITS_MAX, DestClient BankResetClients = DestClient::All>
constexpr __attribute__((always_inline)) hal::Operation reset_all_dvalid()
{
    static_assert(DvalidBitsMask <= detail::DEST_DVALID_BITS_MAX, "dest_dvalid_reset mask must fit in four bits (<= 0xf)");
    static_assert(detail::is_valid(BankResetClients), "DestClient mask must fit in four bits");
    return hal::detail::make_operation(TT_OP_CLEARDVALID(0u, 0u, DvalidBitsMask, hal::to_underlying(BankResetClients), 0u, 0x1u));
}
} // namespace operation

/** @brief Issue immediate CLEARDVALID full Src reset (clears all Src dvalid bits and resets read/write bank IDs to 0). */
inline __attribute__((always_inline)) void reset_src_dvalid()
{
    hal::detail::run_immediate<operation::reset_src_dvalid()>();
}

/** @brief Issue one fused immediate CLEARDVALID resetting all Src dvalid state and Dest dvalid bits / client bank IDs. */
template <std::uint8_t DvalidBitsMask = detail::DEST_DVALID_BITS_MAX, DestClient BankResetClients = DestClient::All>
inline __attribute__((always_inline)) void reset_all_dvalid()
{
    hal::detail::run_immediate<operation::reset_all_dvalid<DvalidBitsMask, BankResetClients>()>();
}

// ---------------- Destination register handle ----------------

/**
 * @brief Zero-size handle to the Quasar destination register (@ref Dest): ZEROACC and Dest CLEARDVALID.
 */
class DestRegister
{
public:
    /** @brief Encode Dest instructions without issuing them, for MOP or replay use. */
    class Operations
    {
    public:
        /**
         * @brief Encode ZEROACC for one Dest row applying @p AddrMod.
         *
         * @tparam RowOffset: Row offset added to the issuing thread's Dest base + RWC counter
         *                    (`0..1023` for @ref DestMode::Bit16, `0..511` for @ref DestMode::Bit32).
         */
        template <DestMode Mode, hal::rwc::AddrModId AddrMod, std::uint32_t RowOffset, ZeroFlagAction Action = ZeroFlagAction::SetZero>
        constexpr __attribute__((always_inline)) hal::Operation zero_row() const
        {
            static_assert(RowOffset < detail::max_zeroacc_rows(Mode), "ZEROACC row offset must be < 1024 (Bit16) or < 512 (Bit32)");
            return detail::encode_zeroacc<detail::ZeroAccMode::Row, Mode, AddrMod, Action>(RowOffset);
        }

        /**
         * @brief Encode ZEROACC for one 16-row Dest face (`16 * FaceIndex`) applying @p AddrMod.
         *
         * @tparam FaceIndex: Face index within Dest (`0..63` for @ref DestMode::Bit16, `0..31` for @ref DestMode::Bit32).
         */
        template <DestMode Mode, hal::rwc::AddrModId AddrMod, std::uint32_t FaceIndex, ZeroFlagAction Action = ZeroFlagAction::SetZero>
        constexpr __attribute__((always_inline)) hal::Operation zero_face() const
        {
            static_assert(FaceIndex < detail::max_zeroacc_faces(Mode), "ZEROACC face index must be < 64 (Bit16) or < 32 (Bit32)");
            return detail::encode_zeroacc<detail::ZeroAccMode::Face, Mode, AddrMod, Action>(FaceIndex);
        }

        /** @brief Encode ZEROACC for the lower or upper half of Dest (ignores AddrMod and DestMode). */
        template <ZeroFlagAction Action = ZeroFlagAction::SetZero>
        constexpr __attribute__((always_inline)) hal::Operation zero_half(const DestHalf half) const
        {
            hal::detail::require(detail::is_valid(half), "ZEROACC DestHalf must be Lower (0) or Upper (1)");
            return detail::encode_zeroacc<detail::ZeroAccMode::Half, DestMode::Bit16, hal::rwc::AddrModId {0u}, Action>(hal::to_underlying(half));
        }

        /** @brief Encode ZEROACC for all of Dest (ignores AddrMod and DestMode). */
        template <ZeroFlagAction Action = ZeroFlagAction::SetZero>
        constexpr __attribute__((always_inline)) hal::Operation zero_all() const
        {
            return detail::encode_zeroacc<detail::ZeroAccMode::All, DestMode::Bit16, hal::rwc::AddrModId {0u}, Action>(0u);
        }

        /**
         * @brief Encode CLEARDVALID pulsing `dest_pulse_last` for @p Clients (and optionally resetting their bank IDs to 0).
         */
        template <DestClient Clients, DestBankAction BankAction = DestBankAction::Advance>
        constexpr hal::Operation pulse_dvalid() const
        {
            static_assert(detail::is_valid_nonempty(Clients), "pulse_dvalid DestClient mask must be non-zero and fit in four bits");
            static_assert(detail::is_valid(BankAction), "DestBankAction must be Advance or ResetToBank0");
            constexpr std::uint32_t client_bits     = hal::to_underlying(Clients);
            constexpr std::uint32_t bank_reset_bits = (BankAction == DestBankAction::ResetToBank0) ? client_bits : 0u;
            return hal::detail::make_operation(TT_OP_CLEARDVALID(0u, 0u, 0u, bank_reset_bits, client_bits, 0u));
        }

        /**
         * @brief Encode CLEARDVALID resetting hardware Dest dvalid bits and/or Dest client bank IDs to 0.
         *
         * @tparam DvalidBitsMask: 4-bit mask over the four hardware Dest dvalid bits (defaults to `0xf`).
         * @tparam BankResetClients: Dest clients whose bank IDs are reset to 0 (defaults to @ref DestClient::All).
         */
        template <std::uint8_t DvalidBitsMask = detail::DEST_DVALID_BITS_MAX, DestClient BankResetClients = DestClient::All>
        constexpr hal::Operation reset_dvalid() const
        {
            static_assert(DvalidBitsMask <= detail::DEST_DVALID_BITS_MAX, "dest_dvalid_reset mask must fit in four bits (<= 0xf)");
            static_assert(detail::is_valid(BankResetClients), "DestClient mask must fit in four bits");
            static_assert(DvalidBitsMask != 0u || BankResetClients != DestClient::None, "reset_dvalid must reset at least one dvalid bit or client bank ID");
            return hal::detail::make_operation(TT_OP_CLEARDVALID(0u, 0u, DvalidBitsMask, hal::to_underlying(BankResetClients), 0u, 0u));
        }
    };

    /** @brief Return an encoding view for Dest. */
    constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue immediate ZEROACC for one Dest row (`current_dest_rwc + RowOffset`) applying @p AddrMod. */
    template <DestMode Mode, hal::rwc::AddrModId AddrMod, std::uint32_t RowOffset, ZeroFlagAction Action = ZeroFlagAction::SetZero>
    inline __attribute__((always_inline)) void zero_row() const
    {
        hal::detail::run_immediate<Operations {}.template zero_row<Mode, AddrMod, RowOffset, Action>()>();
    }

    /** @brief Issue immediate ZEROACC for one 16-row Dest face (`16 * FaceIndex`) applying @p AddrMod. */
    template <DestMode Mode, hal::rwc::AddrModId AddrMod, std::uint32_t FaceIndex, ZeroFlagAction Action = ZeroFlagAction::SetZero>
    inline __attribute__((always_inline)) void zero_face() const
    {
        hal::detail::run_immediate<Operations {}.template zero_face<Mode, AddrMod, FaceIndex, Action>()>();
    }

    /** @brief Issue ZEROACC for the lower or upper half of Dest. */
    template <ZeroFlagAction Action = ZeroFlagAction::SetZero>
    inline __attribute__((always_inline)) void zero_half(const DestHalf half) const
    {
        hal::run(Operations {}.template zero_half<Action>(half));
    }

    /** @brief Issue immediate ZEROACC for all of Dest. */
    template <ZeroFlagAction Action = ZeroFlagAction::SetZero>
    inline __attribute__((always_inline)) void zero_all() const
    {
        hal::detail::run_immediate<Operations {}.template zero_all<Action>()>();
    }

    /** @brief Issue immediate CLEARDVALID pulsing `dest_pulse_last` for @p Clients. */
    template <DestClient Clients, DestBankAction BankAction = DestBankAction::Advance>
    inline __attribute__((always_inline)) void pulse_dvalid() const
    {
        hal::detail::run_immediate<Operations {}.template pulse_dvalid<Clients, BankAction>()>();
    }

    /** @brief Issue immediate CLEARDVALID resetting Dest dvalid bits and/or Dest client bank IDs to 0. */
    template <std::uint8_t DvalidBitsMask = detail::DEST_DVALID_BITS_MAX, DestClient BankResetClients = DestClient::All>
    inline __attribute__((always_inline)) void reset_dvalid() const
    {
        hal::detail::run_immediate<Operations {}.template reset_dvalid<DvalidBitsMask, BankResetClients>()>();
    }
};

/** @brief The destination register handle. */
inline constexpr DestRegister Dest {};

} // namespace hal::tensix_registers
