// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy_cols (regime cols_dest_rmw) — writer (BRISC, NoC1).
//
// x[b, h, clamp(index[k])] = src[b, h, k]: single columns land inside x tiles, and a DRAM write is 16 B at least, so
// x is read-modified-written by its one owner (index_copy_cols_args.hpp: units of rows x column groups). Per block of
// `block_src_cols` src tile columns (block outer, step inner — the reader's order):
//   load_index_block — the block's entries (index tile j: face 0 row 0 = entries 0..15, face 1 row 0 = 16..31) into
//                      cb_index_entries; every core reads all of them. One barrier.
//   plan_columns     — per column group (once per block for every step of the group), one scan of the entries, each
//                      clamped in a register (signed, to [0, W - 1]) before any address: the touched x tile columns of
//                      the group, a slot each in cb_x_pieces and the column halves they touch; and the runs —
//                      maximal entry sequences k..k+L-1 at consecutive positions that stay inside one src face half and
//                      one x face half — as (src offset, x offset, L) in cb_cols_plan.
//   read_x_pieces    — per step (decode_step): the step's rows of every touched x tile, both column halves (dest_rmw),
//                      issued by plan_columns the moment it first sees a column (the read hides behind the scan).
//   place_columns    — RISC-V copies, run by run (entry order: a later duplicate wins), each run a rows x columns
//                      block copy (dest_rmw::place_run: 32-bit words where both sides allow) from the step's src pieces
//                      (cb_src_pieces) into the x pieces. Bits only: never the unpacker / packer. Shared with the
//                      reader: cb_x_ready (this kernel -> reader) says the plan and x pieces are in L1, the reader
//                      places rows [writer_rows(v), v) while this kernel places [0, writer_rows(v)), and cb_placed
//                      (reader -> this kernel) says its rows are done.
//
// The scalar loops (plan, placement) use plain L1 pointers between compiler barriers (dest_rmw::compiler_barrier): with
// volatile accesses every load waited out its latency before the next one issued (measured on kt_cache_cols: plan
// 71 cycles per entry, placement 19 cycles per word).
//   write_x_pieces   — the touched column halves of what read_x_pieces read. One writes_flushed + one pop per (block,
//   step); one write
//                      barrier per block (the next block may re-read the same x bytes) and per kernel.
//
// Only src rows < v and entries k < n are used (partial_tiles, R5: the last index / src tile column holds n % 32 real
// entries; its padding columns are never an entry nor a source), and x's bytes outside the placed elements — x's
// padding columns of a row width ending mid-tile included — go back with the bits they were read with.
//
// value_src (R2, CT src_is_value): a Python-number src. This kernel fills the first piece slot of cb_src_pieces with
// the value's bits once (kernel_lib fill_l1_range, in the shadow of the first index read), before the first
// cb_x_ready; the plan's src offsets drop the per-src-tile term (every entry's source is that one slot) and there is no
// cb_src_pieces wait / pop (the reader reads nothing).
//
// Helper note: no kernel_lib helper applies to the moves — element-granular byte placement inside DRAM tiles; any
// unpack/pack path would rewrite NaN payloads / subnormals / -0.0 (op_design.md, "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dest_rmw.hpp"
#include "index_copy_cols_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

#include "aten_scatter_args.hpp"

using namespace index_copy_cols;
namespace wct = aten_scatter::cols_writer_ct;

void kernel_main() {
    constexpr uint32_t cb_src_pieces = get_compile_time_arg_val(wct::CB_SRC_PIECES);
    constexpr uint32_t cb_index_entries = get_compile_time_arg_val(wct::CB_INDEX_ENTRIES);
    constexpr uint32_t cb_x_pieces = get_compile_time_arg_val(wct::CB_X_PIECES);
    constexpr uint32_t cb_cols_plan = get_compile_time_arg_val(wct::CB_COLS_PLAN);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(wct::FACE_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(wct::FACE_ROW_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(wct::TILE_BYTES);
    constexpr uint32_t index_tile_bytes = get_compile_time_arg_val(wct::INDEX_TILE_BYTES);
    constexpr uint32_t index_face_bytes = get_compile_time_arg_val(wct::INDEX_FACE_BYTES);
    constexpr uint32_t index_face_row_bytes = get_compile_time_arg_val(wct::INDEX_FACE_ROW_BYTES);
    constexpr uint32_t cb_x_ready = get_compile_time_arg_val(wct::CB_X_READY);
    constexpr uint32_t cb_placed = get_compile_time_arg_val(wct::CB_PLACED);
    constexpr bool src_is_value = get_compile_time_arg_val(wct::SRC_IS_VALUE) != 0;
    constexpr auto index_args = TensorAccessorArgs<wct::COUNT>();
    constexpr auto x_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    constexpr uint32_t face_rows = face_bytes / face_row_bytes;         // 16
    constexpr uint32_t tile_cols = 2 * face_rows;                       // 32
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;         // 2 (bf16)
    constexpr uint32_t slot_bytes = 2 * face_bytes;                     // one piece slot (dest_rmw.hpp)
    constexpr uint32_t src_col_stride = src_is_value ? 0 : slot_bytes;  // src piece bytes per src tile column
    constexpr uint32_t index_slot_bytes = 2 * index_face_row_bytes;
    static_assert(
        index_slot_bytes / sizeof(int32_t) == tile_cols, "one index slot holds one src tile column's entries");
    constexpr uint16_t no_slot = 0xFFFF;
    constexpr uint32_t no_group = 0xFFFFFFFFu;

    const uint32_t core_units = get_arg_val<uint32_t>(core_arg::core_units);
    if (core_units == 0) {
        return;  // a launch-rectangle core with no work: no CB operations at all
    }
    const uint32_t u_begin = get_arg_val<uint32_t>(core_arg::u_begin);

    const uint32_t index_addr = get_common_arg_val<uint32_t>(common_arg::index_addr);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common_arg::x_addr);
    const uint32_t W = get_common_arg_val<uint32_t>(common_arg::W);
    const uint32_t H = get_common_arg_val<uint32_t>(common_arg::H);
    const uint32_t Ht = get_common_arg_val<uint32_t>(common_arg::Ht);
    const uint32_t Wt_x = get_common_arg_val<uint32_t>(common_arg::Wt_x);
    const uint32_t Nt = get_common_arg_val<uint32_t>(common_arg::Nt);
    const uint32_t unit_rows = get_common_arg_val<uint32_t>(common_arg::unit_rows);
    const uint32_t units_per_matrix = get_common_arg_val<uint32_t>(common_arg::units_per_matrix);
    const uint32_t row_units = get_common_arg_val<uint32_t>(common_arg::row_units);
    const uint32_t group_cols = get_common_arg_val<uint32_t>(common_arg::group_cols);
    const uint32_t block_src_cols = get_common_arg_val<uint32_t>(common_arg::block_src_cols);
    const uint32_t x_slots = get_common_arg_val<uint32_t>(common_arg::x_slots);
    const uint32_t value_bits = get_common_arg_val<uint32_t>(common_arg::value_bits);
    const uint32_t n = get_common_arg_val<uint32_t>(common_arg::n);

    const auto index = TensorAccessor(index_args, index_addr, index_tile_bytes);
    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);

    // Writer-private scratch (this kernel owns both ends: no push / pop).
    const uint32_t entries_l1 = get_write_ptr(cb_index_entries);
    const tt_l1_ptr int32_t* entries = reinterpret_cast<const tt_l1_ptr int32_t*>(entries_l1);
    const uint32_t x_l1 = get_write_ptr(cb_x_pieces);
    // cb_cols_plan (index_copy_cols_args.hpp::plan_layout): the reader reads the run count and the runs too.
    const PlanLayout plan = plan_layout(get_write_ptr(cb_cols_plan), group_cols, x_slots);
    tt_l1_ptr uint32_t* plan_header = reinterpret_cast<tt_l1_ptr uint32_t*>(plan.header);
    tt_l1_ptr uint16_t* col_slot = reinterpret_cast<tt_l1_ptr uint16_t*>(plan.col_slot);
    tt_l1_ptr uint32_t* touched = reinterpret_cast<tt_l1_ptr uint32_t*>(plan.touched);
    tt_l1_ptr uint32_t* runs = reinterpret_cast<tt_l1_ptr uint32_t*>(plan.runs);
    for (uint32_t c = 0; c < group_cols; ++c) {
        col_slot[c] = no_slot;
    }

    const int32_t w_last = static_cast<int32_t>(W) - 1;
    uint32_t num_touched = 0;
    uint32_t num_runs = 0;
    uint32_t plan_c_lo = 0;

    // read_x_pieces for one touched column: both column halves (write_x_pieces writes back the touched ones only, a
    // subset of what was read), so the read can be issued the moment the plan first sees the column.
    auto read_x_piece = [&](const Step& step, uint32_t column, uint32_t slot) {
        dest_rmw::read_piece<face_bytes, face_row_bytes>(
            x,
            (step.b * Ht + step.ht) * Wt_x + column,
            x_l1 + slot * slot_bytes,
            step.rh,
            step.r0,
            step.v,
            dest_rmw::BOTH_HALVES,
            step.tail_free);
    };

    // plan_columns for column group `group` over the block's first `entry_count` entries (raw: clamped here); the
    // x pieces of `step` (the first step the plan serves) are read as their columns are discovered, in the shadow of
    // the scan.
    auto plan_columns = [&](uint32_t group, uint32_t entry_count, const Step& step) {
        dest_rmw::compiler_barrier();  // the entries were written by the NoC (read barrier + fence before this)
        for (uint32_t t = 0; t < num_touched; ++t) {  // forget the previous plan's slots
            col_slot[touched[2 * t] - plan_c_lo] = no_slot;
        }
        const uint32_t c_lo = group * group_cols;
        const uint32_t c_end = c_lo + group_cols;
        const uint32_t width = (c_end < Wt_x ? c_end : Wt_x) - c_lo;  // columns of this group
        uint32_t nt = 0;
        uint32_t nr = 0;
        // The open run, kept in registers: entries k0 .. k0 + run_len - 1 at consecutive positions ending at prev_p.
        uint32_t run_src = 0, run_dst = 0, run_len = 0, prev_p = 0;
        for (uint32_t k = 0; k < entry_count; ++k) {
            const int32_t e = entries[k];
            const uint32_t p = static_cast<uint32_t>(e < 0 ? 0 : (e > w_last ? w_last : e));
            const uint32_t q = p % tile_cols;  // column inside the x tile
            if (run_len != 0 && p == prev_p + 1 && k % face_rows != 0 && q % face_rows != 0) {
                ++run_len;  // same src face half, same x face half (hence the same x tile): one more column
                prev_p = p;
                continue;
            }
            if (run_len != 0) {
                runs[3 * nr] = run_src;
                runs[3 * nr + 1] = run_dst;
                runs[3 * nr + 2] = run_len;
                ++nr;
                run_len = 0;
            }
            const uint32_t gc = p / tile_cols - c_lo;  // column inside the group (wraps when left of it)
            if (gc >= width) {
                continue;  // another group's column (and the open run is closed: src columns would skip this k)
            }
            uint32_t slot = col_slot[gc];
            if (slot == no_slot) {
                slot = nt++;
                col_slot[gc] = slot;
                touched[2 * slot] = c_lo + gc;
                touched[2 * slot + 1] = 0;
                read_x_piece(step, c_lo + gc, slot);
            }
            const uint32_t half = q / face_rows;
            touched[2 * slot + 1] |= 1u << half;
            const uint32_t kq = k % tile_cols;  // column inside the src tile
            run_src = (k / tile_cols) * src_col_stride + (kq / face_rows) * face_bytes + (kq % face_rows) * elem_bytes;
            run_dst = slot * slot_bytes + half * face_bytes + (q % face_rows) * elem_bytes;
            run_len = 1;
            prev_p = p;
        }
        if (run_len != 0) {
            runs[3 * nr] = run_src;
            runs[3 * nr + 1] = run_dst;
            runs[3 * nr + 2] = run_len;
            ++nr;
        }
        num_touched = nt;
        num_runs = nr;
        plan_header[0] = nr;
        plan_c_lo = c_lo;
        dest_rmw::compiler_barrier();
    };

    const uint32_t blocks = num_blocks(Nt, block_src_cols);
    const uint32_t u_end = u_begin + core_units;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t cols = block_cols(Nt, block_src_cols, block);
        const uint32_t j0 = block * block_src_cols;

        // load_index_block
        for (uint32_t j = 0; j < cols; ++j) {
            const uint32_t slot_l1 = entries_l1 + j * index_slot_bytes;
            noc_async_read(index.get_noc_addr(j0 + j), slot_l1, index_face_row_bytes);
            noc_async_read(
                index.get_noc_addr(j0 + j, index_face_bytes), slot_l1 + index_face_row_bytes, index_face_row_bytes);
        }
        if (src_is_value && block == 0) {
            // value_src: the one source slot, filled while the first index read is in flight
            dataflow_kernel_lib::fill_l1_range<elem_bytes>(get_write_ptr(cb_src_pieces), slot_bytes, value_bits);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();  // the NoC rewrote slots this RISC may hold from the previous block
        const uint32_t entry_count = block_entries(n, block_src_cols, block, cols);

        uint32_t plan_group = no_group;
        for (uint32_t u = u_begin; u < u_end;) {
            const Step step = decode_step(u, u_end, row_units, units_per_matrix, unit_rows, H);
            u += step.units;
            const uint32_t x_page_row = (step.b * Ht + step.ht) * Wt_x;
            if (step.group != plan_group) {
                plan_columns(step.group, entry_count, step);  // issues this step's x reads as it goes
                plan_group = step.group;
            } else {
                for (uint32_t t = 0; t < num_touched; ++t) {  // read_x_pieces of a later step of the same plan
                    read_x_piece(step, touched[2 * t], t);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();  // fence: the plan's stores reach L1 before the reader is told to read it
            cb_reserve_back(cb_x_ready, 1);
            cb_push_back(cb_x_ready, 1);  // the reader places its rows of this step now
            if constexpr (!src_is_value) {
                cb_wait_front(cb_src_pieces, block_src_cols);
            }
            invalidate_l1_cache();  // src and x slots were rewritten by the NoC

            // place_columns: rows [0, writer_rows(v)) here, the rest on the reader
            dest_rmw::compiler_barrier();
            const uint32_t src_l1 = get_read_ptr(cb_src_pieces) + step.r0 * face_row_bytes;
            const uint32_t dst_l1 = x_l1 + step.r0 * face_row_bytes;
            const uint32_t rows = writer_rows(step.v);
            if (rows != 0) {
                for (uint32_t r = 0; r < num_runs; ++r) {
                    dest_rmw::place_run<elem_bytes, face_row_bytes>(
                        src_l1 + runs[3 * r], dst_l1 + runs[3 * r + 1], runs[3 * r + 2], rows);
                }
            }
            dest_rmw::compiler_barrier();
            cb_wait_front(cb_placed, 1);  // the reader's rows are placed (it fenced before signalling)
            cb_pop_front(cb_placed, 1);
            invalidate_l1_cache();  // fence: the placed elements reach L1 before the NoC reads the slots

            // write_x_pieces
            for (uint32_t t = 0; t < num_touched; ++t) {
                dest_rmw::write_piece<face_bytes, face_row_bytes>(
                    x,
                    x_page_row + touched[2 * t],
                    x_l1 + t * slot_bytes,
                    step.rh,
                    step.r0,
                    step.v,
                    touched[2 * t + 1],
                    step.tail_free);
            }
            noc_async_writes_flushed();  // the x slots are refilled next step, the src pages by the reader
            if constexpr (!src_is_value) {
                cb_pop_front(cb_src_pieces, block_src_cols);
            }
        }
        noc_async_write_barrier();  // the next block may read back the x bytes written here
    }
}
