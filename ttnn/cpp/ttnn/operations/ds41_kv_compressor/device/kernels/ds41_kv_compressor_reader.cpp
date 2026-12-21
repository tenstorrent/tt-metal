// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// ds41_kv_compressor reader (NCRISC, NoC 0): gather_unit.
//
// A unit is UNIT_TOKENS (8) consecutive tokens of p = one 512-B half face of every p tile in the unit's
// row band (op_design.md "DEST lane layouts"). The p chunks are split between this RISC (col tiles
// [0, p_wt - brisc_cols), NoC 0) and the writer (BRISC, the rest, NoC 1), which signals each finished part
// on a local semaphore (ds41_gather.hpp). The unit is pushed in two parts so compute pools part 0 while part 1
// is in flight; cos / sin rows of the unit's output rows (latent columns 448..511) come with the last part.
// One barrier per part.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ds41_gather.hpp"
#include "ds41_records.hpp"
#include "ds41_kv_compressor_args.hpp"
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

void kernel_main() {
    using namespace ds41_kv_compressor;
    constexpr uint32_t ratio = get_compile_time_arg_val(reader_ct::RATIO);
    constexpr uint32_t cb_p_chunks = get_compile_time_arg_val(reader_ct::CB_P_CHUNKS);
    constexpr uint32_t cb_rope_tables = get_compile_time_arg_val(reader_ct::CB_ROPE_TABLES);
    constexpr uint32_t tiles_in = get_compile_time_arg_val(reader_ct::TILES_IN);
    // p width in tiles: 32 (ratio 2) / 16 (ratio 1)
    constexpr uint32_t p_wt = get_compile_time_arg_val(reader_ct::P_WT);
    constexpr uint32_t unit_tokens = get_compile_time_arg_val(reader_ct::UNIT_TOKENS);
    constexpr uint32_t nsplit = get_compile_time_arg_val(reader_ct::NSPLIT);
    constexpr uint32_t brisc_cols = get_compile_time_arg_val(reader_ct::BRISC_COLS);
    constexpr uint32_t sem_id = get_compile_time_arg_val(reader_ct::SEM_GATHER);
    // tail_overlap: after its gather this RISC consumes cb_record_words and assembles record rows [0, nc_rows)
    // (the writer the rest, after its latent writes); semaphore handoff as in the writer.
    constexpr uint32_t cb_record_words = get_compile_time_arg_val(reader_ct::CB_RECORD_WORDS);
    constexpr uint32_t cb_writer_scratch = get_compile_time_arg_val(reader_ct::CB_WRITER_SCRATCH);
    constexpr uint32_t r_tiles = get_compile_time_arg_val(reader_ct::R_TILES);
    constexpr uint32_t rows_per_unit = get_compile_time_arg_val(reader_ct::ROWS_PER_UNIT);
    constexpr uint32_t record_bytes = get_compile_time_arg_val(reader_ct::RECORD_BYTES);
    constexpr uint32_t nc_rows = get_compile_time_arg_val(reader_ct::NC_ROWS);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(reader_ct::SEM_REC_READY);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(reader_ct::SEM_REC_DONE);
    static_assert(nc_rows > 0 && nc_rows <= rows_per_unit, "this RISC owns cb_record_words");
    constexpr auto p_args = TensorAccessorArgs<reader_ct::COUNT>();
    constexpr auto cos_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto rec_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    static_assert(unit_tokens == 8, "the gather moves 512-B half faces (8 fp32 rows x 16 cols)");
    static_assert(nsplit == 2, "two parts per unit (ds41_gather.hpp part_of)");
    constexpr uint32_t part_tiles = tiles_in / nsplit;
    constexpr uint32_t own_cols = p_wt - brisc_cols;

    const uint32_t p_addr = get_common_arg_val<uint32_t>(reader_common::P_ADDR);
    const uint32_t cos_addr = get_common_arg_val<uint32_t>(reader_common::COS_ADDR);
    const uint32_t sin_addr = get_common_arg_val<uint32_t>(reader_common::SIN_ADDR);
    const uint32_t first = get_arg_val<uint32_t>(reader_rt::FIRST);
    const uint32_t count = get_arg_val<uint32_t>(reader_rt::COUNT_UNITS);
    const uint32_t rec_addr = get_common_arg_val<uint32_t>(reader_common::REC_ADDR);
    const uint32_t valid = get_common_arg_val<uint32_t>(reader_common::VALID);

    constexpr uint32_t TAB_TILE = 2048;  // bf16 tile
    constexpr uint32_t TAB_FACE = 512;
    constexpr uint32_t TAB_ROW = 32;  // 16 bf16

    const auto p_acc = TensorAccessor(p_args, p_addr, ds41_gather::P_TILE);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, TAB_TILE);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, TAB_TILE);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));

    for (uint32_t u = first; u < first + count; ++u) {
        {
            MaybeDeviceZoneScope("R-reserve");
            cb_reserve_back(cb_p_chunks, tiles_in);
            cb_reserve_back(cb_rope_tables, 2);
        }
        const uint32_t pbase = get_write_ptr(cb_p_chunks);
        const uint32_t tbase = get_write_ptr(cb_rope_tables);
        for (uint32_t k = 0; k < nsplit; ++k) {
            {
                MaybeDeviceZoneScope("R-issue");
                ds41_gather::issue_part<ratio, p_wt>(p_acc, u, k, 0, own_cols, pbase);
                if (k == nsplit - 1) {
                    if constexpr (ratio == 2) {
                        // Output rows 4u .. 4u + 3 (j0..j3). Table tile face 3 in the latent write layout:
                        // rows (8 fh + 2 ct + 4 jp, +1) = table col tile ct, half fh, rows j = 2 jp, 2 jp + 1.
                        const uint32_t r0 = 4 * u;
                        const uint32_t tband = r0 / 32;
                        const uint32_t fvo = (r0 % 32) / 16;
                        const uint32_t row0 = r0 % 16;
                        for (uint32_t fh = 0; fh < 2; ++fh) {
                            for (uint32_t ct = 0; ct < 2; ++ct) {
                                for (uint32_t jp = 0; jp < 2; ++jp) {
                                    const uint32_t off = (2 * fvo + fh) * TAB_FACE + (row0 + 2 * jp) * TAB_ROW;
                                    const uint32_t dst = 3 * TAB_FACE + (8 * fh + 2 * ct + 4 * jp) * TAB_ROW;
                                    noc_async_read(cos_acc.get_noc_addr(tband * 2 + ct, off), tbase + dst, 2 * TAB_ROW);
                                    noc_async_read(
                                        sin_acc.get_noc_addr(tband * 2 + ct, off), tbase + TAB_TILE + dst, 2 * TAB_ROW);
                                }
                            }
                        }
                    } else {
                        // Output rows 8u .. 8u + 7 (= the unit's tokens). Table faces 2 (ct 0) and 3 (ct 1).
                        const uint32_t band = u / 4;
                        const uint32_t fv = (u % 4) / 2;
                        const uint32_t rh = u % 2;
                        for (uint32_t ct = 0; ct < 2; ++ct) {
                            for (uint32_t fh = 0; fh < 2; ++fh) {
                                const uint32_t off = (2 * fv + fh) * TAB_FACE + rh * 8 * TAB_ROW;
                                const uint32_t dst = (2 + ct) * TAB_FACE + fh * 8 * TAB_ROW;
                                noc_async_read(cos_acc.get_noc_addr(band * 2 + ct, off), tbase + dst, 8 * TAB_ROW);
                                noc_async_read(
                                    sin_acc.get_noc_addr(band * 2 + ct, off), tbase + TAB_TILE + dst, 8 * TAB_ROW);
                            }
                        }
                    }
                }
            }  // R-issue
            {
                MaybeDeviceZoneScope("R-barrier");
                noc_async_read_barrier();
                noc_semaphore_wait_min(sem, (u - first) * nsplit + k + 1);  // the writer's share of this part
            }
            cb_push_back(cb_p_chunks, part_tiles);
        }
        cb_push_back(cb_rope_tables, 2);
    }
    *sem = 0;  // leave the semaphore at its initial value for the next launch

    // ---- records: rows [0, nc_rows) of every unit ----
    // Scratch layout = the writer's: [w raw 1 KB][rows_per_unit records][zero record]; this RISC uses rows
    // [0, nc_rows), the writer the rest; the zero record is cleared by the writer before it pushes the weight
    // tiles, i.e. before any record word exists.
    const auto rec_acc = TensorAccessor(rec_args, rec_addr, record_bytes);
    const uint32_t rec_buf = get_write_ptr(cb_writer_scratch) + 1024;
    const uint32_t zero_rec = rec_buf + rows_per_unit * record_bytes;
    volatile tt_l1_ptr uint32_t* sem_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
    constexpr bool split = nc_rows < rows_per_unit;
    for (uint32_t u = first; u < first + count; ++u) {
        {
            MaybeDeviceZoneScope("R-wait-records");
            cb_wait_front(cb_record_words, r_tiles);
        }
        if constexpr (split) {
            *sem_ready = u - first + 1;
        }
        asm volatile("" ::: "memory");
        {
            MaybeDeviceZoneScope("R-records");
            const uint32_t* wbase_r = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_record_words));
            ds41_records::write_rows<ratio, rows_per_unit, record_bytes>(
                rec_acc, wbase_r, u, 0, nc_rows, valid, rec_buf, zero_rec);
        }
        if constexpr (split) {
            MaybeDeviceZoneScope("R-wait-done");
            noc_semaphore_wait_min(sem_done, u - first + 1);
        }
        cb_pop_front(cb_record_words, r_tiles);
        {
            MaybeDeviceZoneScope("R-rec-barrier");
            noc_async_write_barrier();
        }
    }
    if constexpr (split) {
        *sem_ready = 0;  // the writer has passed its last wait (it set done = count after it)
        *sem_done = 0;
    }
}
