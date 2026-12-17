// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "../utils/validate.h"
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
 * Both `.rows` and `.address_modifier` must be provided explicitly.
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

    /** @brief Encode this move instruction without issuing it (validates via `hal::detail::require`). */
    [[nodiscard]] constexpr __attribute__((always_inline)) hal::Operation operation() const;
};

namespace detail
{

template <typename T>
inline constexpr bool is_transfer_v = false;

template <typename Source, typename Destination>
inline constexpr bool is_transfer_v<Transfer<Source, Destination>> = true;

template <typename T>
inline constexpr bool is_debug_transfer_v = false;

template <>
inline constexpr bool is_debug_transfer_v<Transfer<SrcA, Dest>> = true;

template <>
inline constexpr bool is_debug_transfer_v<Transfer<SrcB, Dest>> = true;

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

template <typename Source, typename Destination>
constexpr bool has_valid_to_alignment(const Transfer<Source, Destination>& t)
{
    return is_aligned_for_rows(t.to.row.value, t.rows);
}

// Shared Layer 1 rules driving validate(), independent require_valid() checks, and check_transfer().
#define HAL_MOVE_FOR_EACH_TRANSFER_CHECK(CHECK, t)                                                                                                          \
    CHECK(InvalidAddrMod, hal::rwc::detail::is_valid((t).address_modifier), "move address_modifier must be a valid hal::rwc::AddrModId in [0, 7]")          \
    CHECK(InvalidOptions, has_valid_modes(t), "move DestAccess or route options contain an invalid enum value")                                             \
    CHECK(InvalidRows, is_valid_rows(t), "move transfer rows must be 1, 4, or 8 (<= MATH_ROWS; 4 or 8 for MOVB2D Row/Scalar broadcast)")                    \
    CHECK(FromRowOutOfRange, is_valid_row_range((t).from), "move from.row exceeds register capacity (0..63 Src, 0..1023 Normal16, 0..511 Normal32/Low32)")  \
    CHECK(ToRowOutOfRange, is_valid_row_range((t).to), "move to.row exceeds register capacity (0..63 Src, 0..1023 Normal16, 0..511 Normal32/Low32)")        \
    CHECK(FromRowUnaligned, !is_valid_rows(t) || has_valid_from_alignment(t), "move from.row must be aligned to rows (except MOVB2D Row/Scalar broadcast)") \
    CHECK(ToRowUnaligned, !is_valid_rows(t) || has_valid_to_alignment(t), "move to.row must be aligned to rows")

enum class TransferError : std::uint8_t
{
    None = 0u,
#define HAL_MOVE_ENUM_ENTRY(name, pred, msg) name,
    HAL_MOVE_FOR_EACH_TRANSFER_CHECK(HAL_MOVE_ENUM_ENTRY, _)
#undef HAL_MOVE_ENUM_ENTRY
};

template <typename Source, typename Destination>
constexpr TransferError validate(const Transfer<Source, Destination>& t)
{
#define HAL_MOVE_VALIDATE_STEP(name, pred, msg) \
    if (!(pred))                                \
    {                                           \
        return TransferError::name;             \
    }
    HAL_MOVE_FOR_EACH_TRANSFER_CHECK(HAL_MOVE_VALIDATE_STEP, t)
#undef HAL_MOVE_VALIDATE_STEP
    return TransferError::None;
}

template <typename Source, typename Destination>
constexpr bool is_valid(const Transfer<Source, Destination>& t)
{
    return validate(t) == TransferError::None;
}

template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) void require_valid(const Transfer<Source, Destination>& t)
{
#define HAL_MOVE_REQUIRE_STEP(name, pred, msg) hal::detail::require(pred, msg);
    HAL_MOVE_FOR_EACH_TRANSFER_CHECK(HAL_MOVE_REQUIRE_STEP, t)
#undef HAL_MOVE_REQUIRE_STEP
}

template <auto Descriptor>
constexpr bool check_transfer()
{
    constexpr TransferError err = validate(Descriptor);
#define HAL_MOVE_STATIC_CHECK(name, pred, msg) static_assert(err != TransferError::name, msg);
    HAL_MOVE_FOR_EACH_TRANSFER_CHECK(HAL_MOVE_STATIC_CHECK, Descriptor)
#undef HAL_MOVE_STATIC_CHECK
    return err == TransferError::None;
}

#undef HAL_MOVE_FOR_EACH_TRANSFER_CHECK

template <bool Debug>
inline constexpr __attribute__((always_inline)) std::uint32_t encode_a2d(const Transfer<SrcA, Dest> t)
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

template <bool Debug>
inline constexpr __attribute__((always_inline)) std::uint32_t encode_b2d(const Transfer<SrcB, Dest> t)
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

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<SrcA, Dest> t)
{
    return encode_a2d<false>(t);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<SrcB, Dest> t)
{
    return encode_b2d<false>(t);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<Dest, SrcA> t)
{
    return TT_OP_MOVD2A(
        static_cast<std::uint32_t>(is_32b_low(t.from.access)),
        t.to.row.value,
        static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier)),
        transfer_size_bits(t.rows),
        t.from.row.value);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<Dest, SrcB> t)
{
    return TT_OP_MOVD2B(
        static_cast<std::uint32_t>(is_32b_low(t.from.access)),
        t.to.row.value,
        static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier)),
        transfer_size_bits(t.rows),
        static_cast<std::uint32_t>(t.options.transpose),
        t.from.row.value);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<SrcB, SrcA> t)
{
    return TT_OP_MOVB2A(t.to.row.value, static_cast<std::uint32_t>(hal::to_underlying(t.address_modifier)), transfer_size_bits(t.rows), t.from.row.value);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode_debug(const Transfer<SrcA, Dest> t)
{
    return encode_a2d<true>(t);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode_debug(const Transfer<SrcB, Dest> t)
{
    return encode_b2d<true>(t);
}

} // namespace detail

template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) hal::Operation Transfer<Source, Destination>::operation() const
{
    detail::require_valid(*this);
    return hal::detail::make_operation(detail::encode(*this));
}

/**
 * @brief Issue one runtime-capable @ref Transfer instruction.
 *
 * @note Uses `hal::detail::require` (best-effort compile-time folding at `-O1+`; runtime trap only
 *       with `ENABLE_LLK_ASSERT`). Prefer `transfer<Descriptor>()` for guaranteed compile-time checks.
 */
template <typename Source, typename Destination>
inline __attribute__((always_inline)) void transfer(const Transfer<Source, Destination> desc)
{
    hal::run(desc.operation());
}

/** @brief Return the instruction count (`1`) of a compile-time-validated @ref Transfer. */
template <auto Descriptor>
[[nodiscard]] constexpr std::enable_if_t<detail::is_transfer_v<std::remove_cv_t<decltype(Descriptor)>>, std::uint32_t> instruction_count()
{
    if constexpr (detail::check_transfer<Descriptor>())
    {
        return 1u;
    }
    return 0u;
}

/** @brief Issue one compile-time-validated @ref Transfer as an immediate instruction (`-ftt-nttp`). */
template <auto Descriptor>
inline __attribute__((always_inline)) std::enable_if_t<detail::is_transfer_v<std::remove_cv_t<decltype(Descriptor)>>> transfer()
{
    if constexpr (detail::check_transfer<Descriptor>())
    {
        hal::detail::run_immediate<static_cast<std::uint32_t>(Descriptor.operation())>();
    }
}

/** @brief Debug moves (`MOVDBGA2D`, `MOVDBGB2D`) bypassing source-bank ready waits (`src_mask = 0`). */
namespace debug
{

/** @brief Encode `MOVDBGA2D` without issuing it. */
[[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation operation(const Transfer<SrcA, Dest> desc)
{
    detail::require_valid(desc);
    return hal::detail::make_operation(detail::encode_debug(desc));
}

/** @brief Encode `MOVDBGB2D` without issuing it. */
[[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation operation(const Transfer<SrcB, Dest> desc)
{
    detail::require_valid(desc);
    return hal::detail::make_operation(detail::encode_debug(desc));
}

/** @brief Issue one runtime-capable debug move (`MOVDBGA2D` or `MOVDBGB2D`). */
template <typename Source, typename Destination>
inline __attribute__((always_inline)) std::enable_if_t<detail::is_debug_transfer_v<Transfer<Source, Destination>>> transfer(
    const Transfer<Source, Destination> desc)
{
    hal::run(debug::operation(desc));
}

/** @brief Issue one compile-time-validated debug move (`MOVDBGA2D` or `MOVDBGB2D`). */
template <auto Descriptor>
inline __attribute__((always_inline)) std::enable_if_t<detail::is_debug_transfer_v<std::remove_cv_t<decltype(Descriptor)>>> transfer()
{
    if constexpr (detail::check_transfer<Descriptor>())
    {
        hal::detail::run_immediate<static_cast<std::uint32_t>(debug::operation(Descriptor))>();
    }
}

} // namespace debug

} // namespace hal::move
