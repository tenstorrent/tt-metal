// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy_cols (regime cols_dest_rmw) — reader (NCRISC, NoC0).
//
// Block operation `load_src_pieces`: for each block of `block_src_cols` src tile columns and each step of this core
// (decode_step) (block outer, step inner — the writer's order), the step's rows of every src tile of the block: src
// tile (b, ht, j) = page (b * Ht + ht) * Nt + j, rows [r0, r0 + v) of its face pair `rh`, both column halves (every src
// column is an entry: n % 32 == 0). One piece slot (2 * face_bytes) per tile at its natural in-pair offsets.
// Independent of the index (src never depends on where its columns land), so it runs fully in the shadow of the
// writer's index load. One reserve / one read barrier / one push per (block, step), each with the nominal
// `block_src_cols` (a ragged last block narrows only the reads).
//
// Block operation `place_columns` (its second half): then, per (block, step), the reader waits for cb_x_ready (the
// writer's plan and the step's x pieces are in L1), places rows [writer_rows(v), v) of every run from the src pieces it
// just pushed into the x pieces, fences and pushes cb_placed. The RISC-V copies are load-latency bound (Blackhole's
// RISC L1 data cache is off), so two RISCs halve them; the rows are disjoint, so no element is written twice.
//
// src's padding rows are never placed (rows < v only), and only valid rows are read except inside a span past the
// matrix's last row.
//
// value_src (R2, CT src_is_value): a Python-number src. No src pieces are read (no cb_src_pieces reserve / push); the
// writer fills the first piece slot of cb_src_pieces with the value once, before its first cb_x_ready, and every run
// places from that slot (index_copy_cols_writer.cpp: the plan's src offsets drop the per-tile term).
//
// Helper note: no kernel_lib helper applies — raw byte moves of partial-tile face rows, never unpacked
// (op_design.md, "Helpers considered and rejected").

#include "api/dataflow/dataflow_api.h"
#include "dest_rmw.hpp"
#include "index_copy_cols_args.hpp"

#include "aten_scatter_args.hpp"

using namespace index_copy_cols;
namespace rct = aten_scatter::cols_reader_ct;

void kernel_main() {
    constexpr uint32_t cb_src_pieces = get_compile_time_arg_val(rct::CB_SRC_PIECES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(rct::FACE_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(rct::FACE_ROW_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(rct::TILE_BYTES);
    constexpr uint32_t cb_x_pieces = get_compile_time_arg_val(rct::CB_X_PIECES);
    constexpr uint32_t cb_cols_plan = get_compile_time_arg_val(rct::CB_COLS_PLAN);
    constexpr uint32_t cb_x_ready = get_compile_time_arg_val(rct::CB_X_READY);
    constexpr uint32_t cb_placed = get_compile_time_arg_val(rct::CB_PLACED);
    constexpr bool src_is_value = get_compile_time_arg_val(rct::SRC_IS_VALUE) != 0;
    constexpr auto src_args = TensorAccessorArgs<rct::COUNT>();  // x's args when src is a number (unused)

    constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;  // 2 (bf16)
    constexpr uint32_t slot_bytes = 2 * face_bytes;

    const uint32_t core_units = get_arg_val<uint32_t>(core_arg::core_units);
    if (core_units == 0) {
        return;  // a launch-rectangle core with no work: no CB operations at all
    }
    const uint32_t u_begin = get_arg_val<uint32_t>(core_arg::u_begin);

    const uint32_t src_addr = get_common_arg_val<uint32_t>(common_arg::src_addr);
    const uint32_t H = get_common_arg_val<uint32_t>(common_arg::H);
    const uint32_t Ht = get_common_arg_val<uint32_t>(common_arg::Ht);
    const uint32_t Nt = get_common_arg_val<uint32_t>(common_arg::Nt);
    const uint32_t unit_rows = get_common_arg_val<uint32_t>(common_arg::unit_rows);
    const uint32_t units_per_matrix = get_common_arg_val<uint32_t>(common_arg::units_per_matrix);
    const uint32_t row_units = get_common_arg_val<uint32_t>(common_arg::row_units);
    const uint32_t block_src_cols = get_common_arg_val<uint32_t>(common_arg::block_src_cols);
    const uint32_t group_cols = get_common_arg_val<uint32_t>(common_arg::group_cols);
    const uint32_t x_slots = get_common_arg_val<uint32_t>(common_arg::x_slots);

    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);
    const uint32_t x_l1 = get_write_ptr(cb_x_pieces);  // the writer's scratch: same base on both RISCs
    const PlanLayout plan = plan_layout(get_write_ptr(cb_cols_plan), group_cols, x_slots);
    const tt_l1_ptr uint32_t* plan_header = reinterpret_cast<const tt_l1_ptr uint32_t*>(plan.header);
    const tt_l1_ptr uint32_t* runs = reinterpret_cast<const tt_l1_ptr uint32_t*>(plan.runs);
    const uint32_t blocks = num_blocks(Nt, block_src_cols);
    const uint32_t u_end = u_begin + core_units;

    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t cols = block_cols(Nt, block_src_cols, block);
        const uint32_t j0 = block * block_src_cols;
        for (uint32_t u = u_begin; u < u_end;) {
            const Step step = decode_step(u, u_end, row_units, units_per_matrix, unit_rows, H);
            u += step.units;
            const uint32_t page0 = (step.b * Ht + step.ht) * Nt + j0;

            // load_src_pieces (value_src: the writer's filled slot, nothing to read)
            const uint32_t l1 = get_write_ptr(cb_src_pieces);
            if constexpr (!src_is_value) {
                cb_reserve_back(cb_src_pieces, block_src_cols);
                for (uint32_t j = 0; j < cols; ++j) {
                    dest_rmw::read_piece<face_bytes, face_row_bytes>(
                        src,
                        page0 + j,
                        l1 + j * slot_bytes,
                        step.rh,
                        step.r0,
                        step.v,
                        dest_rmw::BOTH_HALVES,
                        step.tail_free);
                }
                noc_async_read_barrier();
                cb_push_back(cb_src_pieces, block_src_cols);
            }

            // place_columns, rows [writer_rows(v), v)
            cb_wait_front(cb_x_ready, 1);
            invalidate_l1_cache();  // fence: read the plan / x pieces the writer and the NoC just wrote
            dest_rmw::compiler_barrier();
            const uint32_t row0 = step.r0 + writer_rows(step.v);
            const uint32_t rows = step.v - writer_rows(step.v);
            const uint32_t num_runs = plan_header[0];
            for (uint32_t r = 0; r < num_runs; ++r) {
                dest_rmw::place_run<elem_bytes, face_row_bytes>(
                    l1 + row0 * face_row_bytes + runs[3 * r],
                    x_l1 + row0 * face_row_bytes + runs[3 * r + 1],
                    runs[3 * r + 2],
                    rows);
            }
            dest_rmw::compiler_barrier();
            invalidate_l1_cache();  // fence: the placed elements reach L1 before the writer drains them
            cb_pop_front(cb_x_ready, 1);
            cb_reserve_back(cb_placed, 1);
            cb_push_back(cb_placed, 1);
        }
    }
}
