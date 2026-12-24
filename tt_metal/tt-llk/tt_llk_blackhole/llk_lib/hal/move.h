// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "utils/address_modifier.h"
#include "utils/helpers.h"
#include "utils/validate.h"

/**
 * @brief Matrix Unit (FPU) row moves between SrcA, SrcB and Dst.
 *
 * A @ref Transfer describes exactly one instruction (MOVA2D, MOVB2D, MOVD2A, MOVD2B or MOVB2A). A @ref Span
 * describes a run of rows (from, to, how many) and is issued as as many of those instructions as it needs.
 * Issue both through hal::fpu::MatrixUnit.transfer() (fpu.h); operation().transfer() encodes one Transfer.
 *
 * Row fields are added to the thread's row counters (and, for Dst, the configured Dst base offsets), and
 * the selected address modifier advances the counters after the move.
 *
 * @note MOVD2A and MOVB2A write the Matrix Unit's current SrcA bank, and MOVD2B its current SrcB bank,
 *       without waiting for the bank to be given to the Matrix Unit, so an unpacker write to that bank races
 *       with the move. Make sure the Matrix Unit has that bank first: for SrcA, an earlier instruction that
 *       waits for SrcA (MOVA2D, ELWADD, MVMUL) or a STALLWAIT on hal::sync::StallCondition::SrcAValid; for
 *       SrcB, one that waits for SrcB (MOVB2D, MOVB2A, ELWADD, MVMUL) or a STALLWAIT on SrcBValid. MOVB2A
 *       waits for SrcB before reading it.
 * @note Moving the low half of 32-bit Dst datums (the 32bit_low fields) depends on the ALU accumulation
 *       configuration: on Blackhole a MOVA2D/MOVB2D low-half write with FP32 accumulation enabled corrupts
 *       data, and a 32bit_low read of a 16-bit Dst is UndefinedBehavior.
 * @note Four- and eight-row moves into Dst mark Dst rows valid per aligned block of eight: an eight-row
 *       MOVA2D or MOVB2D whose Dst row (after the counter and base offsets) has bit 2 set leaves the first
 *       four rows it writes marked as before, so keep that row a multiple of eight; a four-row MOVB2D with
 *       bit 2 clear also marks the next four rows valid, so don't read them before writing them.
 */
namespace hal::move
{

/** @brief SrcA register file endpoint. */
struct SrcA
{
};

/** @brief SrcB register file endpoint. */
struct SrcB
{
};

/** @brief Dst register file endpoint. */
struct Dst
{
};

namespace detail
{

inline constexpr std::uint32_t ROWS_PER_FACE = 16u;
inline constexpr std::uint32_t DST_FACES     = 64u; // Full Dst, in 16-bit rows.

} // namespace detail

/**
 * @brief Number of rows one Transfer writes, or the total rows a Span covers.
 *
 * A row is 16 datums, one row of a 16x16 face, in every register.
 */
struct RowCount
{
    std::uint16_t value;
};

namespace rows
{

inline constexpr RowCount One {1};
inline constexpr RowCount Four {4};
inline constexpr RowCount Eight {8};
inline constexpr RowCount Face {16};

/**
 * @brief Return the rows of a number of whole faces, 16 rows each.
 *
 * @param count: Faces, values = <1..64>.
 */
inline constexpr __attribute__((always_inline)) RowCount faces(const std::uint32_t count)
{
    hal::detail::require(count >= 1u && count <= detail::DST_FACES, "face count must be in [1, 64]");
    return RowCount {static_cast<std::uint16_t>(count * detail::ROWS_PER_FACE)};
}

} // namespace rows

/**
 * @brief A face of a register, used as a row: its first row, or one of its 16 rows with row().
 *
 * Registers hold faces of 16 rows back to back: SrcA and SrcB hold faces 0 to 3, Dst faces 0 to 63.
 * The Transfer or Span checks that the row fits the register it addresses.
 */
class FaceIndex
{
public:
    explicit constexpr FaceIndex(const std::uint32_t face) : face_(face)
    {
    }

    /** @brief Return the first row of the face. */
    constexpr operator std::uint32_t() const
    {
        return face_ * detail::ROWS_PER_FACE;
    }

    /**
     * @brief Return one row of the face.
     *
     * @param row: Row within the face, values = <0..15>.
     */
    [[nodiscard]] inline constexpr __attribute__((always_inline)) std::uint32_t row(const std::uint32_t row) const
    {
        hal::detail::require(row < detail::ROWS_PER_FACE, "row within a face must be in [0, 15]");
        return face_ * detail::ROWS_PER_FACE + row;
    }

private:
    std::uint32_t face_;
};

/**
 * @brief Select a face of a register; face(1) is row 16 and face(1).row(4) is row 20.
 *
 * @param face: Face in the register, values = <0..63>.
 */
inline constexpr __attribute__((always_inline)) FaceIndex face(const std::uint32_t face)
{
    hal::detail::require(face < detail::DST_FACES, "face must be in [0, 63]");
    return FaceIndex {face};
}

/**
 * @brief Select MOVB2D SrcB replication.
 *
 * Column0 replicates column 0 of each moved row across all sixteen columns. Row broadcasts one SrcB row
 * onto eight Dst rows, and Scalar broadcasts column 0 of that row onto all of them.
 */
enum class Broadcast : std::uint8_t
{
    None,
    Column0,
    Row,
    Scalar
};

// Only the source/destination pairs the Matrix Unit can move have a definition.
template <typename Source, typename Destination>
class Transfer;

/**
 * @brief Describe one MOVA2D: one row, or an aligned block of eight rows, from SrcA to Dst.
 *
 * An eight-row move aligns both rows down to a multiple of eight, after the counters are added.
 *
 * A one-row move needs an even address modifier: on Blackhole an odd one also selects a four-row move,
 * which only hal::fpu::experimental::transfer issues.
 *
 * A one-row move must read SrcA rows 0-15 or 32-47: on Wormhole and Blackhole the one-row form moves
 * rows 16-31 and 48-63 as zeros (erratum); the eight-row form is unaffected. The check assumes the SrcA
 * counter is a multiple of 32.
 */
template <>
class Transfer<SrcA, Dst>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount number_of_rows {0};
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    bool destination_32bit_low       = false;
};

/**
 * @brief Describe one MOVB2D: one or four rows from SrcB to Dst, or one SrcB row broadcast to eight Dst rows.
 *
 * One and four rows take Broadcast::None or Column0; eight rows take Broadcast::Row or Scalar.
 */
template <>
class Transfer<SrcB, Dst>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount number_of_rows {0};
    Broadcast broadcast              = Broadcast::None;
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    bool destination_32bit_low       = false;
};

/** @brief Describe one MOVD2A: one row, or an aligned block of four rows, from Dst to SrcA. */
template <>
class Transfer<Dst, SrcA>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount number_of_rows {0};
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    bool source_32bit_low            = false;
};

/** @brief Describe one MOVD2B: one row, or an aligned block of four rows, from Dst to SrcB. */
template <>
class Transfer<Dst, SrcB>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount number_of_rows {0};
    AddressModifier address_modifier = AddressModifier::AddrMod0;
    bool source_32bit_low            = false;
};

/**
 * @brief Describe one MOVB2A: one row, or an aligned block of four rows, from SrcB to SrcA.
 *
 * @note On Blackhole the move can also zero SrcA rows +4 to +7 after the first row written, within its
 *       aligned group of sixteen rows (erratum); a four-row move always does.
 */
template <>
class Transfer<SrcB, SrcA>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount number_of_rows {0};
    AddressModifier address_modifier = AddressModifier::AddrMod0;
};

/** @brief Most instructions one Span issues: a tile of four-row moves. */
inline constexpr std::uint32_t MaxSpanInstructions = 16u;

/**
 * @brief Describe a run of rows moved by consecutive instructions of one kind.
 *
 * Fields match the @ref Transfer of the same pair, except rows, the total, and final_address_modifier.
 * Each instruction moves the largest block the instruction supports that divides rows, and the next one
 * starts that many rows further on both sides. Every instruction uses address_modifier except the last,
 * which uses final_address_modifier. final_address_modifier defaults to address_modifier as initialized,
 * so set both when you change address_modifier after initialization. A span is at most
 * @ref MaxSpanInstructions instructions.
 *
 * The span already steps its rows, so address_modifier must not advance the counters its rows use, or each
 * advance adds to the step and rows are skipped; advance them after the span with final_address_modifier.
 */
template <typename Source, typename Destination>
class Span;

/**
 * @brief A run of MOVA2D: blocks of eight rows when rows is a multiple of eight, otherwise single rows.
 *
 * Single rows must stay within SrcA rows 0-15 or 32-47 (see the erratum on Transfer<SrcA, Dst>).
 */
template <>
class Span<SrcA, Dst>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount rows {0};
    AddressModifier address_modifier       = AddressModifier::AddrMod0;
    AddressModifier final_address_modifier = address_modifier;
    bool destination_32bit_low             = false;
};

/**
 * @brief A run of MOVB2D: blocks of four rows (or single rows) without row broadcast.
 *
 * With Broadcast::Row or Scalar every instruction broadcasts the same SrcB row onto the next eight Dst rows,
 * so rows must be a multiple of eight.
 */
template <>
class Span<SrcB, Dst>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount rows {0};
    Broadcast broadcast                    = Broadcast::None;
    AddressModifier address_modifier       = AddressModifier::AddrMod0;
    AddressModifier final_address_modifier = address_modifier;
    bool destination_32bit_low             = false;
};

/** @brief A run of MOVD2A: blocks of four rows when rows is a multiple of four, otherwise single rows. */
template <>
class Span<Dst, SrcA>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount rows {0};
    AddressModifier address_modifier       = AddressModifier::AddrMod0;
    AddressModifier final_address_modifier = address_modifier;
    bool source_32bit_low                  = false;
};

/** @brief A run of MOVD2B: blocks of four rows when rows is a multiple of four, otherwise single rows. */
template <>
class Span<Dst, SrcB>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount rows {0};
    AddressModifier address_modifier       = AddressModifier::AddrMod0;
    AddressModifier final_address_modifier = address_modifier;
    bool source_32bit_low                  = false;
};

/** @brief A run of MOVB2A: blocks of four rows when rows is a multiple of four, otherwise single rows. */
template <>
class Span<SrcB, SrcA>
{
public:
    std::uint32_t from_row = 0;
    std::uint32_t to_row   = 0;
    RowCount rows {0};
    AddressModifier address_modifier       = AddressModifier::AddrMod0;
    AddressModifier final_address_modifier = address_modifier;
};

namespace detail
{

template <typename T>
inline constexpr bool is_transfer = false;

template <typename Source, typename Destination>
inline constexpr bool is_transfer<Transfer<Source, Destination>> = true;

template <typename T>
inline constexpr bool is_span = false;

template <typename Source, typename Destination>
inline constexpr bool is_span<Span<Source, Destination>> = true;

// Field widths of the move instructions.
inline constexpr std::uint8_t SRC_ROW_WIDTH = 6;
inline constexpr std::uint8_t DST_ROW_WIDTH = 10;
inline constexpr std::uint32_t DST_ROW_MASK = (1u << DST_ROW_WIDTH) - 1u;
// Bound of a counter-relative Dst row offset, which the Dst row field holds as a signed value.
inline constexpr std::int32_t DST_ROW_OFFSET_LIMIT = 1 << (DST_ROW_WIDTH - 1u);

constexpr bool has_valid_src_row(const std::uint32_t row)
{
    return hal::detail::is_valid(row, SRC_ROW_WIDTH);
}

constexpr bool has_valid_dst_row(const std::uint32_t row)
{
    return hal::detail::is_valid(row, DST_ROW_WIDTH);
}

constexpr bool has_valid_address_modifier(const AddressModifier address_modifier)
{
    return hal::detail::is_valid(address_modifier);
}

constexpr bool is_valid(const Broadcast broadcast)
{
    return broadcast == Broadcast::None || broadcast == Broadcast::Column0 || broadcast == Broadcast::Row || broadcast == Broadcast::Scalar;
}

constexpr bool broadcasts_rows(const Broadcast broadcast)
{
    return broadcast == Broadcast::Row || broadcast == Broadcast::Scalar;
}

constexpr bool broadcasts_columns(const Broadcast broadcast)
{
    return broadcast == Broadcast::Column0 || broadcast == Broadcast::Scalar;
}

constexpr bool is_one_or_four(const RowCount rows)
{
    return rows.value == 1u || rows.value == 4u;
}

// A four-row move into SrcA or SrcB from an unaligned row writes from that row on instead of
// aligning down (UnsupportedFunctionality).
constexpr bool has_aligned_four_row_target(const RowCount rows, const std::uint32_t src_row)
{
    return rows.value != 4u || src_row % 4u == 0u;
}

constexpr bool is_one_or_eight(const RowCount rows)
{
    return rows.value == 1u || rows.value == 8u;
}

// On Blackhole an odd address modifier on a one-row MOVA2D also selects a four-row move
// (UnsupportedFunctionality); only fpu::experimental::transfer issues it.
constexpr bool selects_four_row_mova2d(const Transfer<SrcA, Dst> transfer)
{
    return transfer.number_of_rows.value == 1u && hal::detail::value(transfer.address_modifier) % 2u == 1u;
}

template <typename Source, typename Destination>
constexpr bool selects_four_row_mova2d(const Transfer<Source, Destination>)
{
    return false;
}

// A one-row MOVA2D moves SrcA rows 16-31 and 48-63 as zeros (erratum), assuming the SrcA counter is a
// multiple of 32.
constexpr bool reads_zeroed_srca_row(const Transfer<SrcA, Dst> transfer)
{
    return transfer.number_of_rows.value == 1u && (transfer.from_row & 0x10u) != 0u;
}

// Every field fits the MOVA2D encoding, including the experimental four-row mode.
constexpr bool is_encodable(const Transfer<SrcA, Dst> transfer)
{
    return has_valid_src_row(transfer.from_row) && has_valid_dst_row(transfer.to_row) && has_valid_address_modifier(transfer.address_modifier) &&
           is_one_or_eight(transfer.number_of_rows);
}

// Row and Scalar are the eight-row broadcast form, None and Column0 the one- and four-row forms.
constexpr bool has_valid_movb2d_rows(const Transfer<SrcB, Dst> transfer)
{
    return broadcasts_rows(transfer.broadcast) ? transfer.number_of_rows.value == 8u : is_one_or_four(transfer.number_of_rows);
}

constexpr bool is_valid(const Transfer<SrcA, Dst> transfer)
{
    return is_encodable(transfer) && !selects_four_row_mova2d(transfer) && !reads_zeroed_srca_row(transfer);
}

constexpr bool is_valid(const Transfer<SrcB, Dst> transfer)
{
    return has_valid_src_row(transfer.from_row) && has_valid_dst_row(transfer.to_row) && has_valid_address_modifier(transfer.address_modifier) &&
           is_valid(transfer.broadcast) && has_valid_movb2d_rows(transfer);
}

constexpr bool is_valid(const Transfer<Dst, SrcA> transfer)
{
    return has_valid_dst_row(transfer.from_row) && has_valid_src_row(transfer.to_row) && has_valid_address_modifier(transfer.address_modifier) &&
           is_one_or_four(transfer.number_of_rows) && has_aligned_four_row_target(transfer.number_of_rows, transfer.to_row);
}

constexpr bool is_valid(const Transfer<Dst, SrcB> transfer)
{
    return has_valid_dst_row(transfer.from_row) && has_valid_src_row(transfer.to_row) && has_valid_address_modifier(transfer.address_modifier) &&
           is_one_or_four(transfer.number_of_rows) && has_aligned_four_row_target(transfer.number_of_rows, transfer.to_row);
}

constexpr bool is_valid(const Transfer<SrcB, SrcA> transfer)
{
    return has_valid_src_row(transfer.from_row) && has_valid_src_row(transfer.to_row) && has_valid_address_modifier(transfer.address_modifier) &&
           is_one_or_four(transfer.number_of_rows) && has_aligned_four_row_target(transfer.number_of_rows, transfer.to_row);
}

inline constexpr __attribute__((always_inline)) void validate_encodable(const Transfer<SrcA, Dst> transfer)
{
    hal::detail::require(has_valid_src_row(transfer.from_row), "MOVA2D SrcA row must be in [0, 63]");
    hal::detail::require(has_valid_dst_row(transfer.to_row), "MOVA2D Dst row must fit ten bits");
    hal::detail::require(has_valid_address_modifier(transfer.address_modifier), "MOVA2D address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(is_one_or_eight(transfer.number_of_rows), "MOVA2D moves one or eight rows");
}

inline constexpr __attribute__((always_inline)) void validate(const Transfer<SrcA, Dst> transfer)
{
    validate_encodable(transfer);
    hal::detail::require(
        !selects_four_row_mova2d(transfer), "one-row MOVA2D with an odd address modifier is experimental: use hal::fpu::experimental::transfer");
    hal::detail::require(!reads_zeroed_srca_row(transfer), "one-row MOVA2D moves SrcA rows 16-31 and 48-63 as zeros: use SrcA rows 0-15 or 32-47");
}

inline constexpr __attribute__((always_inline)) void validate(const Transfer<SrcB, Dst> transfer)
{
    hal::detail::require(has_valid_src_row(transfer.from_row), "MOVB2D SrcB row must be in [0, 63]");
    hal::detail::require(has_valid_dst_row(transfer.to_row), "MOVB2D Dst row must fit ten bits");
    hal::detail::require(has_valid_address_modifier(transfer.address_modifier), "MOVB2D address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(is_valid(transfer.broadcast), "MOVB2D broadcast must be None, Column0, Row, or Scalar");
    hal::detail::require(has_valid_movb2d_rows(transfer), "MOVB2D moves one or four rows without row broadcast, or broadcasts one row to eight");
}

inline constexpr __attribute__((always_inline)) void validate(const Transfer<Dst, SrcA> transfer)
{
    hal::detail::require(has_valid_dst_row(transfer.from_row), "MOVD2A Dst row must fit ten bits");
    hal::detail::require(has_valid_src_row(transfer.to_row), "MOVD2A SrcA row must be in [0, 63]");
    hal::detail::require(has_valid_address_modifier(transfer.address_modifier), "MOVD2A address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(is_one_or_four(transfer.number_of_rows), "MOVD2A moves one or four rows");
    hal::detail::require(has_aligned_four_row_target(transfer.number_of_rows, transfer.to_row), "four-row MOVD2A needs a four-aligned SrcA row");
}

inline constexpr __attribute__((always_inline)) void validate(const Transfer<Dst, SrcB> transfer)
{
    hal::detail::require(has_valid_dst_row(transfer.from_row), "MOVD2B Dst row must fit ten bits");
    hal::detail::require(has_valid_src_row(transfer.to_row), "MOVD2B SrcB row must be in [0, 63]");
    hal::detail::require(has_valid_address_modifier(transfer.address_modifier), "MOVD2B address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(is_one_or_four(transfer.number_of_rows), "MOVD2B moves one or four rows");
    hal::detail::require(has_aligned_four_row_target(transfer.number_of_rows, transfer.to_row), "four-row MOVD2B needs a four-aligned SrcB row");
}

inline constexpr __attribute__((always_inline)) void validate(const Transfer<SrcB, SrcA> transfer)
{
    hal::detail::require(has_valid_src_row(transfer.from_row), "MOVB2A SrcB row must be in [0, 63]");
    hal::detail::require(has_valid_src_row(transfer.to_row), "MOVB2A SrcA row must be in [0, 63]");
    hal::detail::require(has_valid_address_modifier(transfer.address_modifier), "MOVB2A address modifier must be AddrMod0 to AddrMod7");
    hal::detail::require(is_one_or_four(transfer.number_of_rows), "MOVB2A moves one or four rows");
    hal::detail::require(has_aligned_four_row_target(transfer.number_of_rows, transfer.to_row), "four-row MOVB2A needs a four-aligned SrcA row");
}

// The encoders follow production's TT_OP_* expressions so runtime fields fold the same way.

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<SrcA, Dst> transfer, const AddressModifier address_modifier)
{
    return TT_OP_MOVA2D(
        static_cast<std::uint32_t>(transfer.destination_32bit_low) /*dest_32b_lo*/,
        transfer.from_row /*src*/,
        hal::detail::value(address_modifier) /*addr_mode*/,
        (transfer.number_of_rows.value == 8u ? 2u : 0u) /*instr_mod*/,
        transfer.to_row /*dst*/);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<SrcB, Dst> transfer, const AddressModifier address_modifier)
{
    const std::uint32_t modifier =
        (transfer.number_of_rows.value == 4u ? 4u : 0u) | (broadcasts_rows(transfer.broadcast) ? 2u : 0u) | (broadcasts_columns(transfer.broadcast) ? 1u : 0u);
    return TT_OP_MOVB2D(
        static_cast<std::uint32_t>(transfer.destination_32bit_low) /*dest_32b_lo*/,
        transfer.from_row /*src*/,
        hal::detail::value(address_modifier) /*addr_mode*/,
        modifier /*movb2d_instr_mod*/,
        transfer.to_row /*dst*/);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<Dst, SrcA> transfer, const AddressModifier address_modifier)
{
    return TT_OP_MOVD2A(
        static_cast<std::uint32_t>(transfer.source_32bit_low) /*dest_32b_lo*/,
        transfer.to_row /*src*/,
        hal::detail::value(address_modifier) /*addr_mode*/,
        (transfer.number_of_rows.value == 4u ? 2u : 0u) /*instr_mod*/,
        transfer.from_row /*dst*/);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<Dst, SrcB> transfer, const AddressModifier address_modifier)
{
    return TT_OP_MOVD2B(
        static_cast<std::uint32_t>(transfer.source_32bit_low) /*dest_32b_lo*/,
        transfer.to_row /*src*/,
        hal::detail::value(address_modifier) /*addr_mode*/,
        (transfer.number_of_rows.value == 4u ? 2u : 0u) /*instr_mod*/,
        transfer.from_row /*dst*/);
}

inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<SrcB, SrcA> transfer, const AddressModifier address_modifier)
{
    return TT_OP_MOVB2A(
        transfer.to_row /*srca*/,
        hal::detail::value(address_modifier) /*addr_mode*/,
        (transfer.number_of_rows.value == 4u ? 2u : 0u) /*instr_mod*/,
        transfer.from_row /*srcb*/);
}

template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Transfer<Source, Destination> transfer)
{
    return encode(transfer, transfer.address_modifier);
}

// Rows each instruction of a span moves: the largest native block that divides the total.
constexpr std::uint32_t block_rows(const Span<SrcA, Dst> span)
{
    return span.rows.value % 8u == 0u ? 8u : 1u;
}

constexpr std::uint32_t block_rows(const Span<SrcB, Dst> span)
{
    return broadcasts_rows(span.broadcast) ? 8u : (span.rows.value % 4u == 0u ? 4u : 1u);
}

template <typename Source, typename Destination>
constexpr std::uint32_t block_rows(const Span<Source, Destination> span)
{
    return span.rows.value % 4u == 0u ? 4u : 1u;
}

// A row broadcast reads the same SrcB row for every block.
template <typename Source, typename Destination>
constexpr std::uint32_t source_step(const Span<Source, Destination> span)
{
    return block_rows(span);
}

constexpr std::uint32_t source_step(const Span<SrcB, Dst> span)
{
    return broadcasts_rows(span.broadcast) ? 0u : block_rows(span);
}

template <typename Source, typename Destination>
constexpr std::uint32_t instruction_count(const Span<Source, Destination> span)
{
    return span.rows.value / block_rows(span);
}

constexpr RowCount row_count(const std::uint32_t rows)
{
    return RowCount {static_cast<std::uint16_t>(rows)};
}

// The last instruction of a span takes the final address modifier.
template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) AddressModifier address_modifier(const Span<Source, Destination> span, const std::uint32_t index)
{
    return index + 1u == instruction_count(span) ? span.final_address_modifier : span.address_modifier;
}

// Instruction Index of a span, as the one-instruction Transfer it issues.
inline constexpr __attribute__((always_inline)) Transfer<SrcA, Dst> instruction(const Span<SrcA, Dst> span, const std::uint32_t index)
{
    return {
        .from_row              = span.from_row + index * source_step(span),
        .to_row                = span.to_row + index * block_rows(span),
        .number_of_rows        = row_count(block_rows(span)),
        .address_modifier      = address_modifier(span, index),
        .destination_32bit_low = span.destination_32bit_low};
}

inline constexpr __attribute__((always_inline)) Transfer<SrcB, Dst> instruction(const Span<SrcB, Dst> span, const std::uint32_t index)
{
    return {
        .from_row              = span.from_row + index * source_step(span),
        .to_row                = span.to_row + index * block_rows(span),
        .number_of_rows        = row_count(block_rows(span)),
        .broadcast             = span.broadcast,
        .address_modifier      = address_modifier(span, index),
        .destination_32bit_low = span.destination_32bit_low};
}

inline constexpr __attribute__((always_inline)) Transfer<Dst, SrcA> instruction(const Span<Dst, SrcA> span, const std::uint32_t index)
{
    return {
        .from_row         = span.from_row + index * source_step(span),
        .to_row           = span.to_row + index * block_rows(span),
        .number_of_rows   = row_count(block_rows(span)),
        .address_modifier = address_modifier(span, index),
        .source_32bit_low = span.source_32bit_low};
}

inline constexpr __attribute__((always_inline)) Transfer<Dst, SrcB> instruction(const Span<Dst, SrcB> span, const std::uint32_t index)
{
    return {
        .from_row         = span.from_row + index * source_step(span),
        .to_row           = span.to_row + index * block_rows(span),
        .number_of_rows   = row_count(block_rows(span)),
        .address_modifier = address_modifier(span, index),
        .source_32bit_low = span.source_32bit_low};
}

inline constexpr __attribute__((always_inline)) Transfer<SrcB, SrcA> instruction(const Span<SrcB, SrcA> span, const std::uint32_t index)
{
    return {
        .from_row         = span.from_row + index * source_step(span),
        .to_row           = span.to_row + index * block_rows(span),
        .number_of_rows   = row_count(block_rows(span)),
        .address_modifier = address_modifier(span, index)};
}

template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) std::uint32_t encode(const Span<Source, Destination> span, const std::uint32_t index)
{
    return encode(instruction(span, index));
}

template <typename Source, typename Destination>
constexpr bool divides_rows(const Span<Source, Destination> span)
{
    return span.rows.value != 0u && span.rows.value % block_rows(span) == 0u && instruction_count(span) <= MaxSpanInstructions;
}

constexpr std::uint32_t wrap_row(Dst, const std::uint32_t row)
{
    return row & DST_ROW_MASK;
}

template <typename Register>
constexpr std::uint32_t wrap_row(Register, const std::uint32_t row)
{
    return row;
}

// The last instruction as the hardware sees it. A stepped Dst row can carry into bit 10, which no move
// field uses, so the hardware wraps it to ten bits and a span may cross a counter-relative row 0.
template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) Transfer<Source, Destination> last_instruction(const Span<Source, Destination> span)
{
    Transfer<Source, Destination> transfer = instruction(span, instruction_count(span) - 1u);
    transfer.from_row                      = wrap_row(Source {}, transfer.from_row);
    transfer.to_row                        = wrap_row(Destination {}, transfer.to_row);
    return transfer;
}

// The first and last instructions bound every row field in between, and the last one carries the final address modifier.
template <typename Source, typename Destination>
constexpr bool is_valid(const Span<Source, Destination> span)
{
    return divides_rows(span) && is_valid(instruction(span, 0u)) && is_valid(last_instruction(span));
}

template <typename Source, typename Destination>
inline constexpr __attribute__((always_inline)) void validate(const Span<Source, Destination> span)
{
    hal::detail::require(divides_rows(span), "move span rows must be a positive multiple of its instruction rows, at most 16 instructions");
    validate(instruction(span, 0u));
    validate(last_instruction(span));
}

} // namespace detail

/** @brief Return whether a transfer describes one supported move instruction. */
template <typename Source, typename Destination>
constexpr bool is_valid(const Transfer<Source, Destination> transfer)
{
    return detail::is_valid(transfer);
}

/** @brief Return whether a span can be issued as supported move instructions. */
template <typename Source, typename Destination>
constexpr bool is_valid(const Span<Source, Destination> span)
{
    return detail::is_valid(span);
}

/**
 * @brief Encode a compile-time signed row offset for a Dst row field that the Dst counter completes.
 *
 * @tparam Offset: Signed offset added to the Dst counter, values = <-512..511>.
 */
template <std::int32_t Offset>
constexpr std::uint32_t relative_row()
{
    static_assert(Offset >= -detail::DST_ROW_OFFSET_LIMIT && Offset < detail::DST_ROW_OFFSET_LIMIT, "counter-relative row offset must fit ten signed bits");
    return static_cast<std::uint32_t>(Offset) & detail::DST_ROW_MASK;
}

/**
 * @brief Encode a runtime signed row offset for a Dst row field that the Dst counter completes.
 *
 * @param offset: Signed offset added to the Dst counter, values = <-512..511>.
 */
inline constexpr __attribute__((always_inline)) std::uint32_t relative_row(const std::int32_t offset)
{
    hal::detail::require(
        offset >= -detail::DST_ROW_OFFSET_LIMIT && offset < detail::DST_ROW_OFFSET_LIMIT, "counter-relative row offset must fit ten signed bits");
    return static_cast<std::uint32_t>(offset) & detail::DST_ROW_MASK;
}

} // namespace hal::move
