// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Row helper (packer_tilize, BFP8DM_HELPERS): runs on an otherwise idle core, on NCRISC and on BRISC
// with a part each. It reads its part (live rows [f_begin, f_end) of a tilizing core's one block) from
// the input into its own copy of cb_row_stage at the offsets those rows have in the tilizing core's
// stage, conditions them for the bfp8 packer (g6_to_layout_bfp8_condition.hpp), waits for the tilizing
// core's ready count (its kernel runs, so its stage is this program's), writes the rows into that stage
// (same L1 address: the CB is declared identically on both cores) and increments the tilizing core's
// part count after the write is acknowledged.
//
// Why: the conditioning is RISC-bound (~6 cycles per 32-bit word on one RISC, measured), so a tilizing
// core that reads and conditions its 32 rows alone spends ~3,000 cycles on it; spread over idle cores
// each RISC conditions a few rows while its reads are the only ones it issues.
//
// Runtime args: tile_begin, num_tiles (the tilizing core's tile range: its one block), f_begin, f_end,
// the tilizing core's NoC x and y, the part's flag slot (BFP8DM_PART_FLAGS).

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bfp8_condition.hpp"

using namespace g6_to_layout;

void kernel_main() {
    constexpr uint32_t cb_row_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr auto input_args = TensorAccessorArgs<Geometry::next_ct_arg + 1>();
    constexpr bool zero_group_tails = Geometry::width % FACE_HW != 0;
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t f_begin = get_arg_val<uint32_t>(2);
    const uint32_t f_end = get_arg_val<uint32_t>(3);
    const uint32_t dst_x = get_arg_val<uint32_t>(4);
    const uint32_t dst_y = get_arg_val<uint32_t>(5);
    const auto input = TensorAccessor(input_args, input_addr);

    if (f_begin >= f_end) {
        return;
    }
    G6_ZONE("g6_row_helper");
    BlockWalk walk{tile_begin, tile_begin + num_tiles};
    Block block;
    walk.next(block);
    const uint32_t stage = get_write_ptr(cb_row_stage);
    const uint32_t segment_bytes = row_segment_bytes(block);
    // Bytes of a row the tilizing core needs: the live segment and the zeroed group tail.
    const uint32_t row_bytes = (segment_bytes + bfp8::GROUP_BYTES - 1) / bfp8::GROUP_BYTES * bfp8::GROUP_BYTES;
    row_issue::ReadPacer<0, TILE_HW> pacer;
    {
        G6_ZONE("helper_read");
        uint32_t f = 0;
        for (uint32_t i = 0; i < block.rows && f < f_end; ++i) {
            const uint32_t g = block.tile_row + i;
            const uint32_t live = live_rows_of(g);
            const uint32_t a = f_begin > f ? f_begin - f : 0;
            const uint32_t b = f_end < f + live ? f_end - f : live;
            if (a < b) {
                row_issue::read_rows(
                    input,
                    first_row_page_of(g) + a,
                    b - a,
                    block.col * TILE_ROW_BYTES,
                    segment_bytes,
                    stage + i * Geometry::stage_tile_row_bytes + a * Geometry::stage_row_bytes,
                    Geometry::stage_row_bytes,
                    pacer);
            }
            f += live;
        }
        noc_async_read_barrier();
    }
    invalidate_l1_cache();
    {
        G6_ZONE("helper_condition");
        bfp8::condition_rows<zero_group_tails>(block, stage, f_begin, f_end);
    }
    bfp8::fence();
    {
        G6_ZONE("helper_wait_ready");
        while (*bfp8::sem_ptr(bfp8::SEM_READY) == 0) {
        }
    }
    {
        G6_ZONE("helper_write");
        uint32_t f = 0;
        for (uint32_t i = 0; i < block.rows && f < f_end; ++i) {
            const uint32_t live = live_rows_of(block.tile_row + i);
            const uint32_t a = f_begin > f ? f_begin - f : 0;
            const uint32_t b = f_end < f + live ? f_end - f : live;
            if (a < b) {
                uint32_t row = stage + i * Geometry::stage_tile_row_bytes + a * Geometry::stage_row_bytes;
                if (row_bytes == Geometry::stage_row_bytes) {
                    noc_async_write(row, get_noc_addr(dst_x, dst_y, row), (b - a) * Geometry::stage_row_bytes);
                } else {
                    for (uint32_t r = a; r < b; ++r) {
                        noc_async_write(row, get_noc_addr(dst_x, dst_y, row), row_bytes);
                        row += Geometry::stage_row_bytes;
                    }
                }
            }
            f += live;
        }
#if defined(BFP8DM_PART_FLAGS)
        const uint32_t flag = get_write_ptr(bfp8::CB_PART_FLAGS) + get_arg_val<uint32_t>(6) * bfp8::FLAG_SLOT_BYTES;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag) = 1;
        bfp8::fence();
        noc_async_write(flag, get_noc_addr(dst_x, dst_y, flag), sizeof(uint32_t));
    }
    noc_async_write_barrier();
#else
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(dst_x, dst_y, get_semaphore(bfp8::SEM_PARTS)), 1);
        noc_async_atomic_barrier();
    }
#endif
}
