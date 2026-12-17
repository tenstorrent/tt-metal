// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "cfg/detail/mmio_read.h"
#include "ckernel.h"
#include "move.h"
#include "utils/address_modifier.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/validate.h"

namespace hal::fpu
{

/**
 * @brief Select the arithmetic an @ref Eltwise operation performs on each SrcA/SrcB datum pair.
 *
 * Subtract computes SrcA - SrcB. Multiply always accumulates onto Dest regardless of the
 * selected @ref DestWriteMode; zero the target rows first for overwrite semantics.
 */
enum class EltwiseOperation : std::uint8_t
{
    Add,
    Subtract,
    Multiply
};

/**
 * @brief Select the reduction a @ref Pool operation performs.
 *
 * Sum (GAPOOL) is a four-row matmul: Dest(4x16) += SrcB(4x16) x SrcA(16x16), with
 * SrcB read from the top half of the eight-row-aligned SrcB block and all four rows of the
 * Dest block accumulated. A row of scaled column sums is a software convention: fill one
 * SrcB row with the scaler (1/N for an average) and read the matching Dest row.
 * Maximum (GMPOOL) scales the sixteen-row SrcA block by one SrcB scaler row, reduces every
 * column to its maximum, and combines the 1x16 result with the existing Dest row.
 */
enum class PoolFunction : std::uint8_t
{
    Sum,
    Maximum
};

/**
 * @brief Select how SrcB datums are replicated before an eltwise operation consumes them.
 *
 * Column replicates each consumed row's column-0 datum across all sixteen columns. Row
 * replicates the counter-selected SrcB row — free of the usual eight-row alignment, so the
 * SrcB counter picks an exact row — onto all eight consumed rows, and Scalar replicates that
 * selected row's column-0 datum onto the whole block.
 */
enum class SrcBBroadcast : std::uint8_t
{
    None   = 0x0,
    Column = 0x1,
    Row    = 0x2,
    Scalar = 0x3
};

/**
 * @brief Select MVMUL SrcB row replication.
 *
 * Row replicates the counter-selected SrcB row — free of the usual eight-row alignment, so
 * the SrcB counter picks an exact row — and accumulates the product into Dest rows +0, +2, +4
 * and +6 from the target row; the odd rows are unchanged.
 *
 * @note With Row, a Dst row with bit 1 or 2 set is UnsupportedFunctionality: the Dst valid bits are
 *       then updated for the wrong rows. The encoder rejects such a dest_row_offset; keep the Dst
 *       counter and base offsets aligned as well.
 */
enum class SrcBRowBroadcast : std::uint8_t
{
    None = 0x0,
    Row  = 0x1
};

/**
 * @brief Select whether results overwrite Dest or accumulate onto the existing Dest values.
 *
 * Honored by Add and Subtract only. Multiply always accumulates and encodes the field as 0, the only
 * form the ISA defines for ELWMUL.
 */
enum class DestWriteMode : std::uint8_t
{
    Overwrite  = 0x0,
    Accumulate = 0x1
};

/**
 * @brief Select which source banks the operation releases back to the unpackers when it retires.
 *
 * Releasing a bank flips the math thread to the paired bank and clears the released bank's
 * data-valid flag so the producing unpacker can refill it. The per-thread CLR_DVALID disable
 * configuration downgrades a release to a bank flip that keeps data-valid set. There is no
 * implicit default; select a release at every call site.
 */
enum class SourceRelease : std::uint8_t
{
    Unset = 0xFF,
    None  = 0x0,
    SrcA  = 0x1,
    SrcB  = 0x2,
    Both  = 0x3
};

/**
 * @brief Describe one eltwise operation (ELWADD/ELWSUB/ELWMUL) over an 8x16 datum block.
 *
 * Each issue consumes eight SrcA rows and eight SrcB rows (fewer under broadcast) and writes
 * eight Dest rows. Data formats, fidelity phases, and post-issue counter stepping remain in
 * ALU configuration and the selected ADDR_MOD register. Dest rows resolve as dest_row_offset
 * plus the Dest counter and the configured Dest base offsets, aligned down to eight rows.
 */
class Eltwise
{
public:
    EltwiseOperation operation;
    SrcBBroadcast broadcast          = SrcBBroadcast::None;
    DestWriteMode dest_write         = DestWriteMode::Overwrite;
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    std::uint16_t dest_row_offset    = 0;
    SourceRelease release            = SourceRelease::Unset;
};

/**
 * @brief Describe one MVMUL matmul: Dest(8x16) += SrcB(8x16) x SrcA(16x16).
 *
 * Always accumulates onto Dest; zero the target rows first for overwrite semantics.
 * Fidelity phases and post-issue counter stepping remain in the selected ADDR_MOD register.
 */
class Matmul
{
public:
    SrcBRowBroadcast broadcast       = SrcBRowBroadcast::None;
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    std::uint16_t dest_row_offset    = 0;
    SourceRelease release            = SourceRelease::Unset;
};

/**
 * @brief Describe one pooling reduction (GAPOOL/GMPOOL) over the sixteen-row SrcA block.
 *
 * The Dest target is the four-row-aligned block selected by dest_row_offset, the Dest
 * counter, and the configured Dest base offsets: Sum accumulates all four of its rows,
 * Maximum combines its first row and zeroes the other three. Per-function
 * SrcB consumption and result layout are described on @ref PoolFunction. The ISA defines no
 * pool-shape field; the bit the instruction metadata calls a single-row selector is encoded
 * at its only characterized value, and the raw macros remain the low-level compatibility path.
 *
 * @note Maximum combines with the existing Dest row, so a row of written zeros clamps every all-negative
 *       column to 0. Start from a row the Matrix Unit reads as negative infinity: mark it invalid
 *       (tensix_registers::Dst.mark_invalid) or write negative infinity into it. Prefer the written seed
 *       when neighbouring Dest rows are live: a one-row ZEROACC was measured clearing past its target row.
 * @note GMPOOL's ArgMax (index tracking) is not exposed: Blackhole ignores it and returns only the maximum.
 */
class Pool
{
public:
    PoolFunction function;
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    std::uint16_t dest_row_offset    = 0;
    SourceRelease release            = SourceRelease::Unset;
};

namespace detail
{
constexpr bool is_valid(const EltwiseOperation operation)
{
    return operation == EltwiseOperation::Add || operation == EltwiseOperation::Subtract || operation == EltwiseOperation::Multiply;
}

constexpr bool is_valid(const PoolFunction function)
{
    return function == PoolFunction::Sum || function == PoolFunction::Maximum;
}

constexpr bool is_valid(const SrcBBroadcast broadcast)
{
    return broadcast == SrcBBroadcast::None || broadcast == SrcBBroadcast::Column || broadcast == SrcBBroadcast::Row || broadcast == SrcBBroadcast::Scalar;
}

constexpr bool is_valid(const SrcBRowBroadcast broadcast)
{
    return broadcast == SrcBRowBroadcast::None || broadcast == SrcBRowBroadcast::Row;
}

constexpr bool is_valid(const DestWriteMode mode)
{
    return mode == DestWriteMode::Overwrite || mode == DestWriteMode::Accumulate;
}

constexpr bool is_valid(const SourceRelease release)
{
    return release == SourceRelease::None || release == SourceRelease::SrcA || release == SourceRelease::SrcB || release == SourceRelease::Both;
}

// Field width of the FPU instructions' Dest row offset.
inline constexpr std::uint8_t DEST_ROW_OFFSET_WIDTH = 10;

constexpr bool has_valid_address_modifier(const AddressModifier address_modifier)
{
    return hal::detail::is_valid(address_modifier);
}

constexpr bool has_valid_dest_row_offset(const std::uint16_t dest_row_offset)
{
    return hal::detail::is_valid(dest_row_offset, DEST_ROW_OFFSET_WIDTH);
}

constexpr bool is_valid(const Eltwise operation)
{
    return is_valid(operation.operation) && is_valid(operation.broadcast) && is_valid(operation.dest_write) &&
           has_valid_address_modifier(operation.address_modifier) && has_valid_dest_row_offset(operation.dest_row_offset) && is_valid(operation.release);
}

// Row broadcast with Dst row bit 1 or 2 set updates the wrong Dst valid bits.
constexpr bool has_valid_broadcast_row(const Matmul operation)
{
    return operation.broadcast != SrcBRowBroadcast::Row || (operation.dest_row_offset & 0b110u) == 0;
}

constexpr bool is_valid(const Matmul operation)
{
    return is_valid(operation.broadcast) && has_valid_address_modifier(operation.address_modifier) && has_valid_dest_row_offset(operation.dest_row_offset) &&
           is_valid(operation.release) && has_valid_broadcast_row(operation);
}

constexpr bool is_valid(const Pool operation)
{
    return is_valid(operation.function) && has_valid_address_modifier(operation.address_modifier) && has_valid_dest_row_offset(operation.dest_row_offset) &&
           is_valid(operation.release);
}

inline constexpr __attribute__((always_inline)) void validate(const Eltwise operation)
{
    hal::detail::require(is_valid(operation.operation), "FPU eltwise operation must be Add, Subtract, or Multiply");
    hal::detail::require(is_valid(operation.broadcast), "FPU eltwise broadcast must be None, Column, Row, or Scalar");
    hal::detail::require(is_valid(operation.dest_write), "FPU eltwise Dest write mode must be Overwrite or Accumulate");
    hal::detail::require(has_valid_address_modifier(operation.address_modifier), "FPU eltwise address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(has_valid_dest_row_offset(operation.dest_row_offset), "FPU eltwise Dest row offset must fit in ten bits");
    hal::detail::require(is_valid(operation.release), "FPU eltwise source release must be None, SrcA, SrcB, or Both");
}

inline constexpr __attribute__((always_inline)) void validate(const Matmul operation)
{
    hal::detail::require(is_valid(operation.broadcast), "FPU matmul broadcast must be None or Row");
    hal::detail::require(has_valid_address_modifier(operation.address_modifier), "FPU matmul address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(has_valid_dest_row_offset(operation.dest_row_offset), "FPU matmul Dest row offset must fit in ten bits");
    hal::detail::require(is_valid(operation.release), "FPU matmul source release must be None, SrcA, SrcB, or Both");
    hal::detail::require(has_valid_broadcast_row(operation), "FPU matmul row broadcast needs a Dest row offset with bits 1 and 2 clear");
}

inline constexpr __attribute__((always_inline)) void validate(const Pool operation)
{
    hal::detail::require(is_valid(operation.function), "FPU pool function must be Sum or Maximum");
    hal::detail::require(has_valid_address_modifier(operation.address_modifier), "FPU pool address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(has_valid_dest_row_offset(operation.dest_row_offset), "FPU pool Dest row offset must fit in ten bits");
    hal::detail::require(is_valid(operation.release), "FPU pool source release must be None, SrcA, SrcB, or Both");
}

constexpr std::uint32_t value(const SrcBBroadcast broadcast)
{
    return hal::to_underlying(broadcast);
}

constexpr std::uint32_t value(const SrcBRowBroadcast broadcast)
{
    return hal::to_underlying(broadcast);
}

constexpr std::uint32_t value(const DestWriteMode mode)
{
    return hal::to_underlying(mode);
}

constexpr std::uint32_t value(const SourceRelease release)
{
    return hal::to_underlying(release);
}

constexpr std::uint32_t eltwise_operation(const Eltwise operation)
{
    switch (operation.operation)
    {
        case EltwiseOperation::Add:
            return TT_OP_ELWADD(
                value(operation.release) /*clear_dvalid*/,
                value(operation.dest_write) /*dest_accum_en*/,
                value(operation.broadcast) /*instr_mod19*/,
                hal::detail::value(operation.address_modifier) /*addr_mode*/,
                operation.dest_row_offset /*dst*/);
        case EltwiseOperation::Subtract:
            return TT_OP_ELWSUB(
                value(operation.release) /*clear_dvalid*/,
                value(operation.dest_write) /*dest_accum_en*/,
                value(operation.broadcast) /*instr_mod19*/,
                hal::detail::value(operation.address_modifier) /*addr_mode*/,
                operation.dest_row_offset /*dst*/);
        default:
            return TT_OP_ELWMUL(
                value(operation.release) /*clear_dvalid*/,
                0 /*dest_accum_en: ELWMUL always accumulates*/,
                value(operation.broadcast) /*instr_mod19*/,
                hal::detail::value(operation.address_modifier) /*addr_mode*/,
                operation.dest_row_offset /*dst*/);
    }
}

constexpr std::uint32_t matmul_operation(const Matmul operation)
{
    return TT_OP_MVMUL(
        value(operation.release) /*clear_dvalid*/,
        value(operation.broadcast) /*instr_mod19*/,
        hal::detail::value(operation.address_modifier) /*addr_mode*/,
        operation.dest_row_offset /*dst*/);
}

constexpr std::uint32_t pool_operation(const Pool operation)
{
    // Bit 19 has no ISA field; 1 is the value every characterized pool call site encodes.
    return operation.function == PoolFunction::Sum ? TT_OP_GAPOOL(
                                                         value(operation.release) /*clear_dvalid*/,
                                                         1 /*instr_mod19*/,
                                                         hal::detail::value(operation.address_modifier) /*pool_addr_mode*/,
                                                         0 /*max_pool_index_en*/,
                                                         operation.dest_row_offset /*dst*/)
                                                   : TT_OP_GMPOOL(
                                                         value(operation.release) /*clear_dvalid*/,
                                                         1 /*instr_mod19*/,
                                                         hal::detail::value(operation.address_modifier) /*pool_addr_mode*/,
                                                         0 /*max_pool_index_en*/,
                                                         operation.dest_row_offset /*dst*/);
}

template <auto Options>
inline constexpr bool is_transfer = move::detail::is_transfer<std::remove_cv_t<decltype(Options)>>;

template <auto Options>
inline constexpr bool is_span = move::detail::is_span<std::remove_cv_t<decltype(Options)>>;

template <auto Options, std::size_t... Index>
inline __attribute__((always_inline)) void run_span(std::index_sequence<Index...>)
{
    (hal::detail::run_immediate<move::detail::encode(Options, Index)>(), ...);
}

// One guarded slot per possible instruction; the guards fold away when rows is a constant.
template <typename Source, typename Destination, std::size_t... Slot>
inline __attribute__((always_inline)) void run_span(const move::Span<Source, Destination> options, std::index_sequence<Slot...>)
{
    const std::uint32_t count = move::detail::instruction_count(options);
    ((Slot < count ? hal::run(hal::detail::make_operation(move::detail::encode(options, Slot))) : void()), ...);
}
} // namespace detail

/** @brief Return whether eltwise options can be encoded without truncation. */
constexpr bool is_valid(const Eltwise operation)
{
    return detail::is_valid(operation);
}

/** @brief Return whether matmul options can be encoded and are supported. */
constexpr bool is_valid(const Matmul operation)
{
    return detail::is_valid(operation);
}

/** @brief Return whether pool options can be encoded without truncation. */
constexpr bool is_valid(const Pool operation)
{
    return detail::is_valid(operation);
}

/**
 * @brief Issue or encode the operations of the Matrix Unit (FPU).
 *
 * Template forms check their options at compile time and issue one immediate instruction; runtime
 * forms check them with LLK_ASSERT.
 *
 * @code
 * MatrixUnit.eltwise<Eltwise {.operation = EltwiseOperation::Add, .release = SourceRelease::Both}>();
 * MatrixUnit.matmul({.address_modifier = address_modifier, .release = SourceRelease::None});
 *
 * constexpr std::uint32_t mvmul = MatrixUnit.operation().matmul<Matmul {.release = SourceRelease::SrcA}>();
 *
 * namespace mv = hal::move;
 * MatrixUnit.transfer<mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 0, .to_row = 16, .number_of_rows = mv::rows::Four}>();
 * // A face as four MOVD2B: Dst rows 0..15 to SrcB rows 16..31, where AddrMod0 advances no row counter.
 * MatrixUnit.transfer<mv::Span<mv::Dst, mv::SrcB> {.to_row = 16, .rows = mv::rows::Face}>();
 * @endcode
 */
class Fpu
{
public:
    /** @brief Encode Matrix Unit operations without issuing them, for MOP or replay use. */
    class Operations
    {
    public:
        /**
         * @brief Encode an eltwise operation (ELWADD, ELWSUB or ELWMUL).
         *
         * @tparam Options: Eltwise options.
         */
        template <Eltwise Options>
        [[nodiscard]] constexpr hal::Operation eltwise() const
        {
            static_assert(is_valid(Options), "invalid eltwise options");
            return hal::detail::make_operation(detail::eltwise_operation(Options));
        }

        /**
         * @brief Encode a runtime-selected eltwise operation (ELWADD, ELWSUB or ELWMUL).
         *
         * @param options: Eltwise options.
         * @note Invalid options fail constant evaluation; at runtime, enable LLK assertions to diagnose them.
         */
        [[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation eltwise(const Eltwise options) const
        {
            detail::validate(options);
            return hal::detail::make_operation(detail::eltwise_operation(options));
        }

        /**
         * @brief Encode a matmul (MVMUL).
         *
         * @tparam Options: Matrix-multiply options.
         */
        template <Matmul Options>
        [[nodiscard]] constexpr hal::Operation matmul() const
        {
            static_assert(is_valid(Options), "invalid matmul options");
            return hal::detail::make_operation(detail::matmul_operation(Options));
        }

        /**
         * @brief Encode a runtime-selected matmul (MVMUL).
         *
         * @param options: Matrix-multiply options.
         * @note Invalid options fail constant evaluation; at runtime, enable LLK assertions to diagnose them.
         */
        [[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation matmul(const Matmul options) const
        {
            detail::validate(options);
            return hal::detail::make_operation(detail::matmul_operation(options));
        }

        /**
         * @brief Encode a pooling reduction (GAPOOL or GMPOOL).
         *
         * @tparam Options: Pool options.
         */
        template <Pool Options>
        [[nodiscard]] constexpr hal::Operation pool() const
        {
            static_assert(is_valid(Options), "invalid pool options");
            return hal::detail::make_operation(detail::pool_operation(Options));
        }

        /**
         * @brief Encode a runtime-selected pooling reduction (GAPOOL or GMPOOL).
         *
         * @param options: Pool options.
         * @note Invalid options fail constant evaluation; at runtime, enable LLK assertions to diagnose them.
         */
        [[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation pool(const Pool options) const
        {
            detail::validate(options);
            return hal::detail::make_operation(detail::pool_operation(options));
        }

        /**
         * @brief Encode one row move (MOVA2D, MOVB2D, MOVD2A, MOVD2B or MOVB2A).
         *
         * @tparam Options: A hal::move::Transfer.
         */
        template <auto Options>
        [[nodiscard]] constexpr hal::Operation transfer() const
        {
            static_assert(detail::is_transfer<Options>, "operation().transfer() encodes one hal::move::Transfer; issue a Span with MatrixUnit.transfer()");
            if constexpr (detail::is_transfer<Options>)
            {
                static_assert(
                    !move::detail::selects_four_row_mova2d(Options),
                    "one-row MOVA2D with an odd address modifier is experimental: use hal::fpu::experimental::transfer");
                static_assert(move::detail::selects_four_row_mova2d(Options) || move::is_valid(Options), "invalid move transfer");
                return hal::detail::make_operation(move::detail::encode(Options));
            }
            else
            {
                // Only keeps the return type well-formed once the static_assert above has failed.
                return hal::detail::make_operation(0u /*word*/);
            }
        }

        /**
         * @brief Encode one runtime-selected row move (MOVA2D, MOVB2D, MOVD2A, MOVD2B or MOVB2A).
         *
         * @param options: Move transfer.
         * @note Invalid options fail constant evaluation; at runtime, enable LLK assertions to diagnose them.
         */
        template <typename Source, typename Destination>
        [[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation transfer(const move::Transfer<Source, Destination> options) const
        {
            move::detail::validate(options);
            return hal::detail::make_operation(move::detail::encode(options));
        }
    };

    /** @brief Return an encoding view of the Matrix Unit. */
    [[nodiscard]] constexpr Operations operation() const
    {
        return {};
    }

    /** @brief Issue an eltwise operation (ELWADD, ELWSUB or ELWMUL). */
    template <Eltwise Options>
    inline __attribute__((always_inline)) void eltwise() const
    {
        hal::detail::run_immediate<Operations {}.eltwise<Options>()>();
    }

    /**
     * @brief Issue a runtime-selected eltwise operation (ELWADD, ELWSUB or ELWMUL).
     *
     * @note Enable LLK assertions to diagnose invalid options; disabled assertions add no runtime check.
     */
    inline __attribute__((always_inline)) void eltwise(const Eltwise options) const
    {
        hal::run(operation().eltwise(options));
    }

    /** @brief Issue a matmul (MVMUL). */
    template <Matmul Options>
    inline __attribute__((always_inline)) void matmul() const
    {
        hal::detail::run_immediate<Operations {}.matmul<Options>()>();
    }

    /**
     * @brief Issue a runtime-selected matmul (MVMUL).
     *
     * @note Enable LLK assertions to diagnose invalid options; disabled assertions add no runtime check.
     */
    inline __attribute__((always_inline)) void matmul(const Matmul options) const
    {
        hal::run(operation().matmul(options));
    }

    /** @brief Issue a pooling reduction (GAPOOL or GMPOOL). */
    template <Pool Options>
    inline __attribute__((always_inline)) void pool() const
    {
        hal::detail::run_immediate<Operations {}.pool<Options>()>();
    }

    /**
     * @brief Issue a runtime-selected pooling reduction (GAPOOL or GMPOOL).
     *
     * @note Enable LLK assertions to diagnose invalid options; disabled assertions add no runtime check.
     */
    inline __attribute__((always_inline)) void pool(const Pool options) const
    {
        hal::run(operation().pool(options));
    }

    /**
     * @brief Issue a row move: one instruction for a hal::move::Transfer, one per block for a hal::move::Span.
     *
     * @tparam Options: A hal::move::Transfer or hal::move::Span.
     */
    template <auto Options>
    inline __attribute__((always_inline)) void transfer() const
    {
        static_assert(detail::is_transfer<Options> || detail::is_span<Options>, "transfer() takes a hal::move::Transfer or hal::move::Span");
        if constexpr (detail::is_span<Options>)
        {
            static_assert(move::is_valid(Options), "invalid move span");
            if constexpr (move::is_valid(Options))
            {
                detail::run_span<Options>(std::make_index_sequence<move::detail::instruction_count(Options)> {});
            }
        }
        else
        {
            hal::detail::run_immediate<Operations {}.transfer<Options>()>();
        }
    }

    /**
     * @brief Issue one runtime-selected row move (MOVA2D, MOVB2D, MOVD2A, MOVD2B or MOVB2A).
     *
     * @note Enable LLK assertions to diagnose invalid options; disabled assertions add no runtime check.
     */
    template <typename Source, typename Destination>
    inline __attribute__((always_inline)) void transfer(const move::Transfer<Source, Destination> options) const
    {
        hal::run(operation().transfer(options));
    }

    /**
     * @brief Issue a runtime-selected span of rows as consecutive move instructions.
     *
     * Keep rows a compile-time constant: a runtime row count unrolls all @ref hal::move::MaxSpanInstructions
     * instructions at the call site, each behind a check of the count.
     *
     * @note Enable LLK assertions to diagnose invalid options; disabled assertions add no runtime check.
     */
    template <typename Source, typename Destination>
    inline __attribute__((always_inline)) void transfer(const move::Span<Source, Destination> options) const
    {
        move::detail::validate(options);
        detail::run_span(options, std::make_index_sequence<move::MaxSpanInstructions> {});
    }

    /**
     * @brief Read the sticky special-value flags raised since the last clear.
     *
     * One RISC load of RISCV_DEBUG_REG_FPU_STICKY_BITS, which the Matrix Unit and the Vector Unit share:
     * bits [6:4] are the Matrix Unit's flags and bits [3:0] the Vector Unit's (NaN, infinity, denormal,
     * overflow). The raw register is returned; mask the field you need. The load is not ordered with
     * Tensix instructions still in flight.
     */
    [[nodiscard]] inline __attribute__((always_inline)) std::uint32_t special_value_flags() const
    {
        return hal::cfg::detail::reg_read(RISCV_DEBUG_REG_FPU_STICKY_BITS);
    }

    /**
     * @brief Clear the sticky special-value flags with one RISC store.
     *
     * Clears the whole shared register, so the Vector Unit's flags too. The store is not ordered with
     * Tensix instructions still in flight, which can set flags again after it.
     */
    inline __attribute__((always_inline)) void clear_special_value_flags() const
    {
        hal::cfg::detail::reg_write(RISCV_DEBUG_REG_FPU_STICKY_BITS, 0 /*data*/);
    }
};

/** @brief The Matrix Unit (FPU). */
inline constexpr Fpu MatrixUnit {};

/**
 * @brief Operations the Blackhole ISA marks UnsupportedFunctionality but that experimental kernels rely on.
 *
 * Name the namespace at each call site; these operations have documented hardware behavior but no
 * contractual guarantee.
 */
namespace experimental
{
/**
 * @brief Encode a SrcA-to-Dst transfer, including a one-row MOVA2D with an odd address modifier, without issuing it.
 *
 * On Blackhole the low bit of the address modifier also selects a four-row mode on a one-row MOVA2D: the move copies
 * the aligned group of four SrcA rows holding from_row to the aligned group of four Dst rows holding to_row,
 * and marks those four Dst rows valid. The address modifier still advances the counters.
 *
 * @tparam Options: SrcA and Dst rows, one or eight rows, address modifier and 32-bit low half.
 */
template <move::Transfer<move::SrcA, move::Dst> Options>
[[nodiscard]] constexpr hal::Operation transfer_operation()
{
    static_assert(move::detail::is_encodable(Options), "invalid MOVA2D transfer");
    return hal::detail::make_operation(move::detail::encode(Options));
}

/**
 * @brief Encode a runtime-selected SrcA-to-Dst transfer, including a one-row MOVA2D with an odd address modifier,
 *        without issuing it.
 *
 * @param options: SrcA and Dst rows, one or eight rows, address modifier and 32-bit low half.
 * @note Invalid options fail constant evaluation; at runtime, enable LLK assertions to diagnose them.
 */
[[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation transfer_operation(const move::Transfer<move::SrcA, move::Dst> options)
{
    move::detail::validate_encodable(options);
    return hal::detail::make_operation(move::detail::encode(options));
}

/**
 * @brief Issue a SrcA-to-Dst transfer, including a one-row MOVA2D with an odd address modifier.
 *
 * @tparam Options: SrcA and Dst rows, one or eight rows, address modifier and 32-bit low half.
 */
template <move::Transfer<move::SrcA, move::Dst> Options>
inline __attribute__((always_inline)) void transfer()
{
    hal::detail::run_immediate<transfer_operation<Options>()>();
}

/**
 * @brief Issue a runtime-selected SrcA-to-Dst transfer, including a one-row MOVA2D with an odd address modifier.
 *
 * @param options: SrcA and Dst rows, one or eight rows, address modifier and 32-bit low half.
 * @note Enable LLK assertions to diagnose invalid options; disabled assertions add no runtime check.
 */
inline __attribute__((always_inline)) void transfer(const move::Transfer<move::SrcA, move::Dst> options)
{
    hal::run(transfer_operation(options));
}
} // namespace experimental

} // namespace hal::fpu
