// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The row-major y writer (flat_options::y_row_major). y is [rows, H] bf16 row major, one page (H * 2 bytes) per flat
// row - or, quantized (flat_options::y_quant), [rows, quantized_row::row_bytes] bytes: the H values (a byte each),
// then a 16-byte cell per down core (its exponent bytes, from the compute's cells CB c_17), each down core writing its
// values and its cell (common/kernels/quantized_row.hpp). The down compute pack-untilizes each row tile of its [row
// tiles x columns] block and pushes it as `columns` pages (32 rows x columns * 32 bf16, row after row); the writer
// sends each token row's columns * 64 bytes to y[row, first column * 32 ..], skipping rows at or past the entry's token
// count. Up to y_row_major_rows row tiles (the out CB's capacity) are in flight, each on its own write transaction id;
// they retire in order once their id is flushed. A sub-block is complete after its row tiles that hold tokens (the
// count the compute uses). The caller resets the write transaction id to 0 before the kernel exits.
//
// Running with the combine (flat_options::hands_y_to_combine), y is not written to DRAM: each token row goes straight
// into a landing slot of its destination combine core (CombineHandoff below).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "expert_schedule.hpp"
#include "flat_accessors.hpp"
#include "flat_options.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/quantized_row.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/routed_experts_combine/device/kernels/dataflow/combine_formats.hpp"

// The y writer's L1 hand-off to the combine (routed_experts_combine with the flat expert's program). Each token row's
// segment goes straight into a slot of the row's destination core (a combine port's injection ring, or an
// accumulator's local ring), from a per-chip table (per 32-row tile one 256-byte page: (destination, header word) per
// row). A destination numbers its rows in the order the writers produce them (all writers walk the same schedule, so
// they agree), grants slots (cumulative grants in this core's words, less the grants of earlier calls), and takes a row
// once every writer's landed counter there covers it (+1 per row, sent when a row tile's writes are acknowledged).
// Each row's trailer (combine_formats.hpp) goes with one writer's segment, the writers taking turns (row r: writer
// r % W of W): a row is taken only once every writer has landed it, so one writer writing every trailer would be the
// hand-off's slowest.
//
// A row is one small write, so the per-row instructions are the hand-off's cost: the issue loop has no division and
// no NoC address build per row (a destination's next slot is a wrapping offset, its NoC base built once in init, the
// trailer owner a counter).
//
// A row tile goes out in one or more units: as many leading rows as the destinations have granted slots for, the rest
// once they grant more, so a ring smaller than one tile's rows for it (e.g. an accumulator's local ring of a few slots)
// never blocks the writer for good. Each unit has its own transaction id and landed counts; the tile's out CB pages go
// when its last unit retires.
namespace combine_handoff {

// The hand-off args in this core's per-core block, from flat_options::combine_handoff_arg (host: kFlatYL1Args, filled
// by the combine: combine_program.hpp):
constexpr uint32_t kArgDestinations = 0;      // destinations (0: nothing to hand off, the flat expert without y)
constexpr uint32_t kArgSlotStride = 1;        // bytes between a destination's slots
constexpr uint32_t kArgTable = 2;             // the row table's address (DRAM, flat_acc::y_table)
constexpr uint32_t kArgWords = 3;             // this core's words (layout below)
constexpr uint32_t kArgTrailerWriters = 4;    // W: the writers taking turns on the trailers (host: the y writer count)
constexpr uint32_t kArgZeroGateXY = 5;        // the combine's zero gate core: noc x | noc y << 16
constexpr uint32_t kArgZeroGateWords = 6;     // its words' address (combine_zero_gate.hpp)
constexpr uint32_t kArgZeroBytes = 7;         // bytes of this core's words to zero each call (0: none)
constexpr uint32_t kArgFirstDestination = 8;  // then per destination:
constexpr uint32_t kDestinationArgs = 5;      // noc x, noc y, first slot address, slots, landed counter array address

// This core's words: grants received (cumulative), grants of earlier calls, the row table page, the trailers in flight.
constexpr uint32_t kMaxDestinations = 32;
constexpr uint32_t kWordsGrantsBefore = kMaxDestinations;  // (uint32 index)
constexpr uint32_t kWordsTablePageBytes = 256;             // (byte offset of the cached table page)
constexpr uint32_t kTablePageBytes = 256;                  // a 32-row tile's table page: 2 words a row
constexpr uint32_t kWordsTrailerStageBytes = 512;  // (byte offset of the staged trailers: a unit's 32 rows each)

// A table row: word 0 the destination (bits 0-7) and the row's gate weight (bf16 bits, bits 16-31); word 1 the
// row's header word (combine_formats.hpp)
constexpr uint32_t table_destination(uint32_t word) { return word & 0xFFu; }
constexpr uint32_t table_weight_bits(uint32_t word) { return word >> 16; }

template <bool enabled, uint32_t in_flight>
struct State {};  // (not running with the combine: nothing)

template <uint32_t in_flight>
struct State<true, in_flight> {
    uint32_t destinations = 0, slot_stride = 0, words = 0, writer_index = 0, table_address = 0, trailer_writers = 0;
    uint32_t cached_table_page = 0xFFFFFFFF;
    uint32_t dest_x[kMaxDestinations], dest_y[kMaxDestinations], dest_first_slot[kMaxDestinations];
    uint32_t dest_slots[kMaxDestinations], dest_landed[kMaxDestinations];
    uint64_t dest_noc[kMaxDestinations];             // the destination's NoC address of L1 address 0
    uint32_t slot_offset[kMaxDestinations];          // its next slot's offset from its first (wraps at slot_end)
    uint32_t slot_end[kMaxDestinations];             // its slots x slot_stride
    uint32_t rows_issued[kMaxDestinations];          // rows issued per destination this call
    uint8_t unit_rows[in_flight][kMaxDestinations];  // rows per destination of each unit in flight
    uint8_t unit_ends_tile[in_flight];               // 1: the unit completes its row tile
    uint32_t tile_rows_issued = 0;                   // rows of the current row tile already issued
    uint32_t units_issued = 0, units_retired = 0;
    volatile tt_l1_ptr uint32_t* grants;         // grants received (cumulative)
    volatile tt_l1_ptr uint32_t* grants_before;  // grants consumed by earlier calls

    void init() {
        constexpr uint32_t args = flat_options::combine_handoff_arg;
        destinations = moe_block_args::arg(args + kArgDestinations);
        slot_stride = moe_block_args::arg(args + kArgSlotStride);
        table_address = moe_block_args::arg(args + kArgTable);
        words = moe_block_args::arg(args + kArgWords);
        trailer_writers = moe_block_args::arg(args + kArgTrailerWriters);
        writer_index = moe_block_args::arg(flat_options::combine_writer_index_arg);
        for (uint32_t d = 0; d < destinations; ++d) {
            const uint32_t at = args + kArgFirstDestination + kDestinationArgs * d;
            dest_x[d] = moe_block_args::arg(at);
            dest_y[d] = moe_block_args::arg(at + 1);
            dest_first_slot[d] = moe_block_args::arg(at + 2);
            dest_slots[d] = moe_block_args::arg(at + 3);
            dest_landed[d] = moe_block_args::arg(at + 4);
            dest_noc[d] = get_noc_addr(dest_x[d], dest_y[d], 0, noc_index);  // (the y writes' NoC: this RISC's)
            slot_offset[d] = 0;
            slot_end[d] = dest_slots[d] * slot_stride;
            rows_issued[d] = 0;
        }
        grants = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words);
        grants_before = grants + kWordsGrantsBefore;
        // The words are in the call's arena: zero them, then count in on the combine's zero gate, before any grant can
        // arrive (the gate releases the ports / accumulators that grant only after every writer)
        if (const uint32_t zero_bytes = moe_block_args::arg(args + kArgZeroBytes); zero_bytes != 0) {
            const uint32_t gate_xy = moe_block_args::arg(args + kArgZeroGateXY);
            const uint32_t gate_words = moe_block_args::arg(args + kArgZeroGateWords);
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t done = 0; done < zero_bytes; done += MEM_ZEROS_SIZE) {
                const uint32_t bytes = zero_bytes - done < MEM_ZEROS_SIZE ? zero_bytes - done : MEM_ZEROS_SIZE;
                noc_async_read(zeros, words + done, bytes);
            }
            noc_async_read_barrier();
            // (the gate's word 2 counts the writers in: combine_zero_gate.hpp)
            noc_semaphore_inc(get_noc_addr(gate_xy & 0xFFFF, gate_xy >> 16, gate_words + 8), 1);
            noc_async_atomic_barrier();
        }
    }
    // after the last row: the grants this call consumed
    void finish() {
        for (uint32_t d = 0; d < destinations; ++d) {
            grants_before[d] = grants_before[d] + rows_issued[d];
        }
    }
};

}  // namespace combine_handoff

// out_cb: the row-major out CB; columns: y tile columns this core writes; hidden_tiles: y tile columns in all (H / 32);
// in_flight: row tiles in flight, the out CB's capacity in row tiles; hands_off: running with the combine (y rows into
// its L1, not DRAM)
template <
    uint32_t out_cb,
    uint32_t columns,
    uint32_t hidden_tiles,
    uint32_t in_flight = flat_options::y_row_major_rows,
    bool hands_off = flat_options::hands_y_to_combine>
struct RowMajorYWriter {
    static constexpr auto format = static_cast<quantized_row::Format>(flat_options::y_quant);
    static constexpr bool quantized = quantized_row::is_quantized(format);
    static constexpr uint32_t value_bytes = quantized_row::value_bytes(format);
    static constexpr uint32_t segment_bytes = columns * 32 * value_bytes;  // one token row of this core's columns
    // the out CB: a row tile's pages (quantized: the row stride, padded) and the rows' stride
    static constexpr uint32_t row_tile_pages = quantized ? flat_options::y_row_stride_tiles : columns;
    static constexpr uint32_t row_stride_bytes = row_tile_pages * 32 * value_bytes;
    static constexpr uint32_t row_tile_bytes = row_tile_pages * 1024 * value_bytes;  // one row tile in the out CB
    // a y row: the values (H), then (quantized) the down cores' cells; the trailer (L1 hand-off) after them
    static constexpr uint32_t values_bytes = hidden_tiles * 32 * value_bytes;
    static constexpr uint32_t row_bytes =
        quantized ? quantized_row::row_bytes(format, hidden_tiles * 32, flat_options::y_quant_producers) : values_bytes;
    static constexpr uint32_t cells_cb = tt::CBIndex::c_17;
    static constexpr uint32_t cells_page_bytes = 32 * quantized_row::kCellBytes;
    static_assert(!quantized || flat_options::y_row_stride_tiles >= columns);
    static constexpr uint32_t first_trid = 8;
    // The y writes' unicast VC: not the default write VC (1), which the weight forwarding, the h chain and the read
    // requests share; a y write queued behind them there stalls this core's NIU, and through its L1 reads the down
    // matmul's unpacker.
    static constexpr uint8_t y_vc = 2;
    static constexpr uint8_t y_noc = noc_index;  // the y writes' NoC: this RISC's
    static_assert(in_flight >= 1 && first_trid + in_flight <= 16);

    decltype(TensorAccessor(flat_acc::y, 0u, 0u)) y;
    uint32_t column_offset;
    uint32_t cell_offset;     // (quantized) this core's cell in a row: after the values, a cell per down core
    uint32_t base = 0;        // the out CB's start (its read pointer before anything is consumed)
    uint32_t cells_base = 0;  // (quantized) the cells CB's start
    // the issue cursor (entry, sub-block, row tile) and the in-order retire cursor
    uint32_t issue_entry = 0, issue_sub_block = 0, issue_row_tile = 0, issued = 0;
    uint32_t retire_entry = 0, retire_sub_block = 0, retire_row_tile = 0, retired = 0;
    uint32_t done_entry = 0;  // the entry of the sub-block the last retire() completed
    combine_handoff::State<hands_off, in_flight> handoff;

    RowMajorYWriter(uint32_t y_address, uint32_t first_column) :
        y(TensorAccessor(flat_acc::y, y_address, row_bytes)),
        column_offset(first_column * 32 * value_bytes),
        cell_offset(values_bytes + (first_column / columns) * quantized_row::kCellBytes),
        base(get_read_ptr(out_cb)) {
        if constexpr (quantized) {
            cells_base = get_read_ptr(cells_cb);
        }
        if constexpr (hands_off) {
            handoff.init();
        }
    }
    // after the last row
    void finish() {
        if constexpr (hands_off) {
            handoff.finish();
        }
    }

    static uint32_t row_tiles(const ExpertSchedule& schedule, uint32_t entry, uint32_t sub_block) {
        const uint32_t left = schedule.tokens[entry] - sub_block * flat_options::rows_per_sub_block;
        return left >= flat_options::rows_per_sub_block ? kSubBlockRowTiles : (left + kTileRows - 1) / kTileRows;
    }

    // Issue the next row tile's writes if the compute has pushed it and a transaction id is free; true if issued.
    bool issue(const ExpertSchedule& schedule) {
        auto tile_ready = [&]() {
            return issued - retired < in_flight &&
                   cb_pages_available_at_front(out_cb, (issued - retired + 1) * row_tile_pages) &&
                   (!quantized || cb_pages_available_at_front(cells_cb, issued - retired + 1));
        };
        if constexpr (hands_off) {  // (a tile partly handed off is ready)
            if (handoff.units_issued - handoff.units_retired == in_flight ||
                (handoff.tile_rows_issued == 0 && !tile_ready())) {
                return false;
            }
        } else if (!tile_ready()) {
            return false;
        }
        const uint32_t source = base + (issued % in_flight) * row_tile_bytes;
        const uint32_t cells = cells_base + (issued % in_flight) * cells_page_bytes;
        const uint32_t entry_row = (issue_sub_block * kSubBlockRowTiles + issue_row_tile) * 32;
        const uint32_t tokens_left = schedule.tokens[issue_entry] - entry_row;
        const uint32_t rows = tokens_left < 32 ? tokens_left : 32;
        const uint32_t first_row = schedule.first_row[issue_entry] + entry_row;
        if constexpr (hands_off) {
            const UnitIssued unit = issue_handoff_unit(source, cells, first_row, rows);
            if (unit == UnitIssued::None) {
                return false;
            }
            if (unit == UnitIssued::PartOfTile) {  // the tile's other rows in a later unit: the cursor stays on it
                return true;
            }
        } else {
            const uint32_t trid = first_trid + issued % in_flight;
            for (uint32_t row = 0; row < rows; ++row) {
                noc_async_write_one_packet_with_trid(
                    source + row * row_stride_bytes,
                    y.get_noc_addr(first_row + row, column_offset, y_noc),
                    segment_bytes,
                    trid,
                    write_cmd_buf,
                    y_noc,
                    y_vc);
                if constexpr (quantized) {  // the row's cell
                    noc_async_write_one_packet_with_trid(
                        cells + row * quantized_row::kCellBytes,
                        y.get_noc_addr(first_row + row, cell_offset, y_noc),
                        quantized_row::kCellBytes,
                        trid,
                        write_cmd_buf,
                        y_noc,
                        y_vc);
                }
            }
        }
        ++issued;
        if (++issue_row_tile == row_tiles(schedule, issue_entry, issue_sub_block)) {
            issue_row_tile = 0;
            if (++issue_sub_block == schedule.sub_blocks[issue_entry]) {
                issue_sub_block = 0;
                ++issue_entry;
            }
        }
        return true;
    }

    // Retire the oldest issued row tile once its writes are flushed (frees its pages); returns the number of
    // sub-blocks completed by it (0 or 1).
    uint32_t retire(const ExpertSchedule& schedule) {
        // (the write command buffer drained first: a transaction id's outstanding count only covers requests the NIU
        // has taken - the last row's writes can still sit in the command buffer and the id read "done" before they
        // land, publishing a landed count (or freeing pages) for a row the combine would then read partly written)
        while (!noc_cmd_buf_ready(y_noc, write_cmd_buf)) {
        }
        if constexpr (hands_off) {
            const uint32_t unit = handoff.units_retired % in_flight;
            if (handoff.units_retired == handoff.units_issued ||
                !ncrisc_noc_nonposted_write_with_transaction_id_flushed(y_noc, first_trid + unit)) {
                return 0;
            }
            for (uint32_t d = 0; d < handoff.destinations; ++d) {
                if (handoff.unit_rows[unit][d]) {
                    const uint64_t landed = get_noc_addr(
                        handoff.dest_x[d], handoff.dest_y[d], handoff.dest_landed[d] + 4 * handoff.writer_index, y_noc);
                    noc_semaphore_inc(landed, handoff.unit_rows[unit][d], y_noc);
                }
            }
            const bool tile_done = handoff.unit_ends_tile[unit] != 0;
            ++handoff.units_retired;
            if (!tile_done) {
                return 0;
            }
        } else {
            if (retired == issued ||
                !ncrisc_noc_nonposted_write_with_transaction_id_flushed(y_noc, first_trid + retired % in_flight)) {
                return 0;
            }
        }
        cb_pop_front(out_cb, row_tile_pages);
        if constexpr (quantized) {
            cb_pop_front(cells_cb, 1);
        }
        ++retired;
        if (++retire_row_tile == row_tiles(schedule, retire_entry, retire_sub_block)) {
            retire_row_tile = 0;
            done_entry = retire_entry;
            if (++retire_sub_block == schedule.sub_blocks[retire_entry]) {
                retire_sub_block = 0;
                ++retire_entry;
            }
            return 1;
        }
        return 0;
    }

private:
    enum class UnitIssued { None, PartOfTile, WholeTile };

    // The L1 hand-off of the current row tile's next unit: its next rows while their destinations have granted slots.
    UnitIssued issue_handoff_unit(uint32_t source, [[maybe_unused]] uint32_t cells, uint32_t first_row, uint32_t rows) {
        namespace fmt = combine_formats;
        using namespace combine_handoff;
        auto& state = handoff;
        const uint32_t unit = state.units_issued % in_flight;
        const uint32_t trid = first_trid + unit;
        uint8_t* unit_rows = state.unit_rows[unit];
        if (state.destinations == 0) {  // nothing to hand off to: the flat expert alone without y
            for (uint32_t d = 0; d < kMaxDestinations; ++d) {
                unit_rows[d] = 0;
            }
            state.unit_ends_tile[unit] = 1;
            ++state.units_issued;
            return UnitIssued::WholeTile;
        }
        // this tile's table page: (destination, header word) per row
        const uint32_t page = first_row / 32, table_l1 = state.words + kWordsTablePageBytes;
        if (page != state.cached_table_page) {
            const auto table = TensorAccessor(flat_acc::y_table, state.table_address, kTablePageBytes);
            noc_async_read(table.get_noc_addr(page), table_l1, kTablePageBytes);
            noc_async_read_barrier();
            state.cached_table_page = page;
        }
        const volatile tt_l1_ptr uint32_t* table_rows = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table_l1);
        for (uint32_t d = 0; d < state.destinations; ++d) {
            unit_rows[d] = 0;
        }
        invalidate_l1_cache();
        // the unit: the tile's next rows while their destinations have granted slots for them
        uint32_t unit_end = state.tile_rows_issued;
        for (; unit_end < rows; ++unit_end) {
            const uint32_t d = table_destination(table_rows[2 * unit_end]);
            if (state.grants[d] - state.grants_before[d] < state.rows_issued[d] + unit_rows[d] + 1) {
                break;
            }
            ++unit_rows[d];
        }
        if (unit_end == state.tile_rows_issued) {
            return UnitIssued::None;
        }
        // the trailers in flight, this writer's turns: 32 rows of a unit each. Row r's trailer is writer
        // (first_row + r) % W's: one division a unit, then a counter.
        const uint32_t first = state.tile_rows_issued;
        ASSERT(state.trailer_writers != 0);  // (set_flat_combine_report fills it: every y writer)
        const uint32_t first_owner = (first_row + first) % state.trailer_writers;
        auto next_owner = [&](uint32_t owner) { return owner + 1 == state.trailer_writers ? 0 : owner + 1; };
        const uint32_t stage = state.words + kWordsTrailerStageBytes + unit * 32 * fmt::kTrailerBytes;
        {
            // Jump to this writer's first trailer, including partially granted tiles.
            constexpr bool stride = get_named_compile_time_arg_val("stride_owned_trailers") != 0;
            const uint32_t delta = state.writer_index >= first_owner
                                       ? state.writer_index - first_owner
                                       : state.writer_index + state.trailer_writers - first_owner;
            uint32_t owner = first_owner;
            for (uint32_t row = first + (stride ? delta : 0); row < unit_end;
                 row += stride ? state.trailer_writers : 1, owner = next_owner(owner)) {
                if (!stride && owner != state.writer_index) {
                    continue;
                }
                volatile tt_l1_ptr uint32_t* trailer =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + row * fmt::kTrailerBytes);
                for (uint32_t word = 0; word < fmt::kTrailerBytes / 4; ++word) {
                    trailer[word] = 0;
                }
                trailer[fmt::kTrailerHeader] = table_rows[2 * row + 1];
                trailer[fmt::kTrailerWeight] = table_weight_bits(table_rows[2 * row]);
                trailer[fmt::kTrailerFlagLow] = 1;
                trailer[fmt::kTrailerFlagHigh] = 1;
            }
            // (the NoC reads the stage straight from L1: these stores must land first, or a trailer write can carry
            // the stage's previous words - e.g. a zeroed flag (the stage is zeroed every call), and the row is never
            // taken at its home: the combine hangs)
            asm volatile("fence" ::: "memory");
        }
        uint32_t owner = first_owner;
        for (uint32_t row = first; row < unit_end; ++row, owner = next_owner(owner)) {
            const uint32_t d = table_destination(table_rows[2 * row]);
            const uint32_t slot = state.dest_first_slot[d] + state.slot_offset[d];
            const uint32_t next_offset = state.slot_offset[d] + state.slot_stride;
            state.slot_offset[d] = next_offset == state.slot_end[d] ? 0 : next_offset;
            ++state.rows_issued[d];
            noc_async_write_one_packet_with_trid(
                source + row * row_stride_bytes,
                state.dest_noc[d] | (slot + column_offset),
                segment_bytes,
                trid,
                write_cmd_buf,
                y_noc,
                y_vc);
            if constexpr (quantized) {  // the row's cell
                noc_async_write_one_packet_with_trid(
                    cells + row * quantized_row::kCellBytes,
                    state.dest_noc[d] | (slot + cell_offset),
                    quantized_row::kCellBytes,
                    trid,
                    write_cmd_buf,
                    y_noc,
                    y_vc);
            }
            if (owner == state.writer_index) {  // its trailer, staged above, after the row's values and cells
                noc_async_write_one_packet_with_trid(
                    stage + row * fmt::kTrailerBytes,
                    state.dest_noc[d] | (slot + row_bytes),
                    fmt::kTrailerBytes,
                    trid,
                    write_cmd_buf,
                    y_noc,
                    y_vc);
            }
        }
        state.unit_ends_tile[unit] = unit_end == rows ? 1 : 0;
        ++state.units_issued;
        if (unit_end < rows) {
            state.tile_rows_issued = unit_end;
            return UnitIssued::PartOfTile;
        }
        state.tile_rows_issued = 0;
        return UnitIssued::WholeTile;
    }
};

// The y writer of a down weight reader that does not write y (the BRISC writes bfp8 tiles): does nothing.
struct NoYWriter {
    uint32_t done_entry = 0;
    NoYWriter(uint32_t, uint32_t) {}
    void finish() {}
    bool issue(const ExpertSchedule&) { return false; }
    uint32_t retire(const ExpertSchedule&) { return 0; }
};
