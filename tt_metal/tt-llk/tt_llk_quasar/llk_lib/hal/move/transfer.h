// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "types.h"

/**
 * @brief Single-instruction Matrix-Unit row moves (`MOVA2D`, `MOVB2D`, `MOVD2A`, `MOVD2B`, `MOVB2A`)
 *        and debug moves (`hal::move::debug`: `MOVDBGA2D`, `MOVDBGB2D`).
 *
 * @note Synchronization (no waits are emitted by this HAL):
 *       - `MOVA2D` waits for `SrcA` valid; `MOVB2D` waits for `SrcB` valid.
 *       - Quasar A0 `SrcB` erratum: after unpacking into `SrcB` (notably small tiles or random-index
 *         unpack), the first FPU read can see stale unpacker data; issue an explicit
 *         `hal::sync::wait::stall` (e.g. `FpuIdle` + `SrcBValid`) before affected first reads.
 *       - `MOVD2A`/`MOVD2B` (`src_mask = 0`) require target-bank ownership (`FpuIdle` + `SrcAValid`/`SrcBValid`);
 *         `MOVB2A` (`src_mask = 0`) requires both `SrcA` write ownership and `SrcB` read readiness.
 *       - `hal::move::debug` bypasses source-ready waits.
 * @note Effective addressing (immediates only are validated against full-register bounds):
 *       - Active RWC counters and Dest base offsets must be aligned to `rows` (`4` or `8`).
 *       - Effective addresses must stay within register capacity: `(row + RWC) + rows <= 64` for
 *         non-stationary `SrcA`/`SrcB` (`(row + RWC) < 64` for stationary `MOVB2D` row/scalar
 *         broadcast), and `(row + RWC + Dest_Base) + rows <= 1024` (`512` in 32-bit mode) for `Dest`.
 *       - In `SyncHalf` mode, each owned Dest bank holds `512` rows (16-bit) or `256` rows (32-bit);
 *         callers must stay within the active bank to avoid corrupting the peer bank.
 * @note Quasar A0 format & ALU restrictions (this HAL does not write ALU CFG):
 *       - `Normal32`/`Low32` require 32-bit Dest mode (`Low32` in 16-bit mode is UB). Quasar A0 has
 *         no dedicated raw `dest_32b_hi`, so `Normal32` + `Low32` is not a general lossless bitwise
 *         32-bit copy or transpose.
 *       - Unsupported/broken on A0: native `Int16`/`Int32` `MOVx2D`, multi-bank `Int8 -> Int32`
 *         `MOVx2D`, and `ALU_ACC_CTRL_INT8_math_enabled` during 32-bit `MOV*`. 16-bit Dest transpose
 *         requires explicit source formats; FP16/BF16-to-FP32 datacopy generally requires `ELWADD`.
 *       - Route rules: `MOVA2D`/`MOVB2D` need `Tf32` source format for 32-bit Dest bank addressing
 *         (`ALU_ACC_CTRL_Fp32_enabled` alone is insufficient for `MOVB2D`); `MOVD2A`/`MOVD2B` depend
 *         on Dest/source formats (explicit Dest interpretation can be `SrcA`-derived even for
 *         `MOVD2B`; see `MOV_OPS_EXPLICIT_FORMAT` in `llk_math_common.h` for the LLK recipe);
 *         `MOVB2A` bypasses Dest conversion.
 *       - `MOVD2A`, `MOVD2B`, and `MOVB2A` do not refresh the implied per-bank source-format
 *         tracker; `DISABLE_IMPLIED_SRCA_FMT` / `DISABLE_IMPLIED_SRCB_FMT` (`llk_math_common.h`)
 *         control whether explicit ALU format overrides take effect.
 */
namespace hal::move
{

/** @brief Route-specific instruction options (empty for `MOVA2D`, `MOVD2A`, and `MOVB2A`). */
template <typename Source, typename Destination>
struct RouteOptions
{
};

/** @brief Route-specific options for `MOVB2D` / `MOVDBGB2D` (`SrcB -> Dest`). */
template <>
struct RouteOptions<SrcB, Dest>
{
    Broadcast broadcast = Broadcast::None;
};

/**
 * @brief Route-specific options for `MOVD2B` (`Dest -> SrcB`).
 *
 * When `transpose = true`, the low 4 bits of the effective SrcB address (`(to.row + SrcB_RWC)[3:0]`)
 * act as `start_col` within the 16-column transpose box.
 */
template <>
struct RouteOptions<Dest, SrcB>
{
    bool transpose = false;
};

namespace detail
{

template <typename Source, typename Destination>
inline constexpr bool is_valid_route_v = false;

template <>
inline constexpr bool is_valid_route_v<SrcA, Dest> = true;

template <>
inline constexpr bool is_valid_route_v<SrcB, Dest> = true;

template <>
inline constexpr bool is_valid_route_v<Dest, SrcA> = true;

template <>
inline constexpr bool is_valid_route_v<Dest, SrcB> = true;

template <>
inline constexpr bool is_valid_route_v<SrcB, SrcA> = true;

} // namespace detail

/**
 * @brief Describe one Matrix-Unit row move (`MOVA2D`, `MOVB2D`, `MOVD2A`, `MOVD2B`, or `MOVB2A`).
 *
 * Provide `.rows` and `.address_modifier` explicitly. Pass the complete descriptor, including
 * immediate row offsets, to `operation<Descriptor>()` or `transfer<Descriptor>()`.
 */
template <typename Source, typename Destination>
struct Transfer
{
    static_assert(detail::is_valid_route_v<Source, Destination>, "Unsupported hal::move endpoint pair");

    Source from {};
    Destination to {};
    RowCount rows {0u};
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    RouteOptions<Source, Destination> options {};
};

namespace detail
{

constexpr bool is_valid_single_rows(const RowCount rows)
{
    return rows.value == 1u || rows.value == 4u || (MAX_TRANSFER_ROWS >= 8u && rows.value == 8u);
}

constexpr bool is_valid_movb2d_rows(const RowCount rows, const Broadcast broadcast)
{
    return broadcasts_rows(broadcast) ? (rows.value == 4u || (MAX_TRANSFER_ROWS >= 8u && rows.value == 8u)) : is_valid_single_rows(rows);
}

constexpr bool is_aligned_for_rows(const std::uint32_t row, const RowCount rows)
{
    return (row & (static_cast<std::uint32_t>(rows.value) - 1u)) == 0u;
}

constexpr std::uint32_t transfer_size_bits(const RowCount rows)
{
    return (rows.value == 8u) ? 2u : ((rows.value == 4u) ? 1u : 0u);
}

constexpr bool has_valid_access(const SrcA)
{
    return true;
}

constexpr bool has_valid_access(const SrcB)
{
    return true;
}

constexpr bool has_valid_access(const Dest d)
{
    return is_valid(d.access);
}

constexpr bool is_valid_options(const RouteOptions<SrcB, Dest> options)
{
    return is_valid(options.broadcast);
}

template <typename Source, typename Destination>
constexpr bool is_valid_options(const RouteOptions<Source, Destination>)
{
    return true;
}

template <typename Source, typename Destination>
constexpr bool has_valid_modes(const Transfer<Source, Destination>& t)
{
    return has_valid_access(t.from) && has_valid_access(t.to) && is_valid_options(t.options);
}

constexpr bool is_valid_row_range(const SrcA e)
{
    return e.row.value <= SRC_ROW_MAX;
}

constexpr bool is_valid_row_range(const SrcB e)
{
    return e.row.value <= SRC_ROW_MAX;
}

constexpr bool is_valid_row_range(const Dest e)
{
    return e.row.is_relative ? (e.row.value <= DEST_RELATIVE_ROW_MASK) : (e.row.value <= dest_row_max(e.access));
}

constexpr bool is_valid_rows(const Transfer<SrcB, Dest>& t)
{
    return is_valid_movb2d_rows(t.rows, t.options.broadcast);
}

template <typename Source, typename Destination>
constexpr bool is_valid_rows(const Transfer<Source, Destination>& t)
{
    return is_valid_single_rows(t.rows);
}

constexpr bool has_valid_from_alignment(const Transfer<SrcB, Dest>& t)
{
    return broadcasts_rows(t.options.broadcast) || is_aligned_for_rows(t.from.row.value, t.rows);
}

template <typename Source, typename Destination>
constexpr bool has_valid_from_alignment(const Transfer<Source, Destination>& t)
{
    return is_aligned_for_rows(t.from.row.value, t.rows);
}

enum class TransferError : std::uint8_t
{
    None = 0u,
    InvalidAddrMod,
    InvalidOptions,
    InvalidRows,
    FromRowOutOfRange,
    ToRowOutOfRange,
    FromRowUnaligned,
    ToRowUnaligned,
};

// The span planner can retry a narrower candidate; a single transfer reports the first error.
template <typename Source, typename Destination>
constexpr TransferError validate(const Transfer<Source, Destination>& t)
{
    if (!hal::rwc::detail::is_valid(t.address_modifier))
    {
        return TransferError::InvalidAddrMod;
    }
    if (!has_valid_modes(t))
    {
        return TransferError::InvalidOptions;
    }
    if (!is_valid_rows(t))
    {
        return TransferError::InvalidRows;
    }
    if (!is_valid_row_range(t.from))
    {
        return TransferError::FromRowOutOfRange;
    }
    if (!is_valid_row_range(t.to))
    {
        return TransferError::ToRowOutOfRange;
    }
    if (!has_valid_from_alignment(t))
    {
        return TransferError::FromRowUnaligned;
    }
    if (!is_aligned_for_rows(t.to.row.value, t.rows))
    {
        return TransferError::ToRowUnaligned;
    }
    return TransferError::None;
}

template <auto Descriptor>
constexpr bool check_transfer()
{
    constexpr TransferError err = validate(Descriptor);
    static_assert(err != TransferError::InvalidAddrMod, "move address_modifier must be a valid hal::rwc::AddrModId in [0, 7]");
    static_assert(err != TransferError::InvalidOptions, "move DestAccess or route options contain an invalid enum value");
    static_assert(err != TransferError::InvalidRows, "move transfer rows must be 1, 4, or 8 (<= MATH_ROWS; 4 or 8 for MOVB2D Row/Scalar broadcast)");
    static_assert(err != TransferError::FromRowOutOfRange, "move from.row exceeds register capacity (0..63 Src, 0..1023 Normal16, 0..511 Normal32/Low32)");
    static_assert(err != TransferError::ToRowOutOfRange, "move to.row exceeds register capacity (0..63 Src, 0..1023 Normal16, 0..511 Normal32/Low32)");
    static_assert(err != TransferError::FromRowUnaligned, "move from.row must be aligned to rows (except MOVB2D Row/Scalar broadcast)");
    static_assert(err != TransferError::ToRowUnaligned, "move to.row must be aligned to rows");
    return err == TransferError::None;
}

template <bool Debug = false>
constexpr std::uint32_t encode(const Transfer<SrcA, Dest> t)
{
    const std::uint32_t lo   = static_cast<std::uint32_t>(is_32b_low(t.to.access));
    const std::uint32_t src  = t.from.row.value;
    const std::uint32_t mod  = static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier));
    const std::uint32_t size = transfer_size_bits(t.rows);
    const std::uint32_t dst  = t.to.row.value;
    if constexpr (Debug)
    {
        return TT_OP_MOVDBGA2D(lo, src, mod, size, dst);
    }
    else
    {
        return TT_OP_MOVA2D(lo, src, mod, size, dst);
    }
}

template <bool Debug = false>
constexpr std::uint32_t encode(const Transfer<SrcB, Dest> t)
{
    const std::uint32_t lo        = static_cast<std::uint32_t>(is_32b_low(t.to.access));
    const std::uint32_t src       = t.from.row.value;
    const std::uint32_t mod       = static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier));
    const std::uint32_t size      = transfer_size_bits(t.rows);
    const std::uint32_t bcast_col = broadcasts_columns(t.options.broadcast) ? 1u : 0u;
    const std::uint32_t dst       = t.to.row.value | (broadcasts_rows(t.options.broadcast) ? 1u : 0u);
    if constexpr (Debug)
    {
        return TT_OP_MOVDBGB2D(lo, src, mod, size, bcast_col, dst);
    }
    else
    {
        return TT_OP_MOVB2D(lo, src, mod, size, bcast_col, dst);
    }
}

constexpr std::uint32_t encode(const Transfer<Dest, SrcA> t)
{
    return TT_OP_MOVD2A(
        static_cast<std::uint32_t>(is_32b_low(t.from.access)),
        t.to.row.value,
        static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier)),
        transfer_size_bits(t.rows),
        t.from.row.value);
}

constexpr std::uint32_t encode(const Transfer<Dest, SrcB> t)
{
    return TT_OP_MOVD2B(
        static_cast<std::uint32_t>(is_32b_low(t.from.access)),
        t.to.row.value,
        static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier)),
        transfer_size_bits(t.rows),
        static_cast<std::uint32_t>(t.options.transpose),
        t.from.row.value);
}

constexpr std::uint32_t encode(const Transfer<SrcB, SrcA> t)
{
    return TT_OP_MOVB2A(t.to.row.value, static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier)), transfer_size_bits(t.rows), t.from.row.value);
}

} // namespace detail

namespace detail
{

/** @brief Encode a validated transfer; a rejected one yields a placeholder so its diagnostic does not cascade. */
template <auto Descriptor, bool Debug = false>
constexpr hal::Operation checked_operation()
{
    if constexpr (check_transfer<Descriptor>())
    {
        if constexpr (Debug)
        {
            return hal::detail::make_operation(encode<true>(Descriptor));
        }
        else
        {
            return hal::detail::make_operation(encode(Descriptor));
        }
    }
    return hal::detail::make_operation(TT_OP_NOP);
}

} // namespace detail

/** @brief Encoders that return the instruction without issuing it, one per route. */
namespace operation
{

/** @brief Encode one `MOVA2D` (`SrcA` to `Dest`) without issuing it. */
template <Transfer<SrcA, Dest> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor>();
}

/** @brief Encode one `MOVB2D` (`SrcB` to `Dest`) without issuing it. */
template <Transfer<SrcB, Dest> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor>();
}

/** @brief Encode one `MOVD2A` (`Dest` to `SrcA`) without issuing it. */
template <Transfer<Dest, SrcA> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor>();
}

/** @brief Encode one `MOVD2B` (`Dest` to `SrcB`) without issuing it. */
template <Transfer<Dest, SrcB> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor>();
}

/** @brief Encode one `MOVB2A` (`SrcB` to `SrcA`) without issuing it. */
template <Transfer<SrcB, SrcA> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor>();
}

} // namespace operation

/** @brief Issue one `MOVA2D` (`SrcA` to `Dest`) as an immediate instruction. */
template <Transfer<SrcA, Dest> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

/** @brief Issue one `MOVB2D` (`SrcB` to `Dest`) as an immediate instruction. */
template <Transfer<SrcB, Dest> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

/** @brief Issue one `MOVD2A` (`Dest` to `SrcA`) as an immediate instruction. */
template <Transfer<Dest, SrcA> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

/** @brief Issue one `MOVD2B` (`Dest` to `SrcB`) as an immediate instruction. */
template <Transfer<Dest, SrcB> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

/** @brief Issue one `MOVB2A` (`SrcB` to `SrcA`) as an immediate instruction. */
template <Transfer<SrcB, SrcA> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

/** @brief Debug moves (`MOVDBGA2D`, `MOVDBGB2D`) bypassing source-bank ready waits (`src_mask = 0`). */
namespace debug
{

/** @brief Encoders that return the debug instruction without issuing it. */
namespace operation
{

/** @brief Encode one `MOVDBGA2D` (`SrcA` to `Dest`) without issuing it. */
template <Transfer<SrcA, Dest> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor, true /*Debug*/>();
}

/** @brief Encode one `MOVDBGB2D` (`SrcB` to `Dest`) without issuing it. */
template <Transfer<SrcB, Dest> Descriptor>
[[nodiscard]] constexpr hal::Operation transfer()
{
    return detail::checked_operation<Descriptor, true /*Debug*/>();
}

} // namespace operation

/** @brief Issue one `MOVDBGA2D` (`SrcA` to `Dest`) as an immediate instruction. */
template <Transfer<SrcA, Dest> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

/** @brief Issue one `MOVDBGB2D` (`SrcB` to `Dest`) as an immediate instruction. */
template <Transfer<SrcB, Dest> Descriptor>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<operation::transfer<Descriptor>().word>();
}

} // namespace debug

} // namespace hal::move
