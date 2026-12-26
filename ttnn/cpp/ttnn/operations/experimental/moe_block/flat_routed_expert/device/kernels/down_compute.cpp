// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Down compute (TRISC): the down projection on a down core. For each sub-block of the schedule (a run of one expert's
// token rows):
//   y[sub-block rows, this core's y columns] = h[sub-block rows, :] @ W_down[:, this core's y columns]
// accumulated in DST over all K tiles of h (one row tile at a time, or two when 2 * pass_columns fits in DST). h
// arrives K-tile-major ([K tiles][row tiles]: a gate/up core's slice of it is one contiguous run). An expert's down
// weights stay in the in1 ring (filled by down_weight_reader.cpp) for all its sub-blocks and are freed after the last.
//
// y leaves as tiles (row tile after row tile of the sub-block) or, with flat_options::y_row_major, pack-untilized row
// tile by row tile (y_row_major.hpp writes the rows).
//
// Named compile-time args (flat_options.hpp): row_tiles_per_sub_block, intermediate_tiles (the K tiles),
// down_k_block_tiles (K tiles per weight block), down_columns (y tile columns of this core), down_block_tiles (tiles
// per weight block), down_weight_ring_blocks (the in1 ring's blocks)
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "flat_options.hpp"
#include "schedule_meta.hpp"
#include "lab_prof.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

namespace {
uint32_t lab_ww = 0, lab_wh = 0, lab_wo = 0, lab_wr = 0, lab_tred = 0, lab_tall = 0;  // (LAB: cycles waiting for weights / h / out space)

constexpr uint32_t weight_cb = tt::CBIndex::c_1;
constexpr uint32_t h_cb = tt::CBIndex::c_2;
constexpr uint32_t schedule_cb = tt::CBIndex::c_6;
constexpr uint32_t out_cb = tt::CBIndex::c_16;
// LAB K-split: the matmul packs the team columns' partials to CB 17; the reduce adds the other members' (CB 18) into out_cb
constexpr uint32_t ksplit = flat_options::down_ksplit;
constexpr uint32_t part_cb = tt::CBIndex::c_17, red_cb = tt::CBIndex::c_18;
constexpr uint32_t mm_out_cb = ksplit > 1 ? part_cb : out_cb;

constexpr uint32_t row_tiles = flat_options::row_tiles_per_sub_block;
constexpr uint32_t k_tiles = flat_options::intermediate_tiles;
constexpr uint32_t k_tiles_per_block = flat_options::down_k_block_tiles;
constexpr uint32_t columns = flat_options::down_columns;
constexpr uint32_t block_tiles = flat_options::down_block_tiles;
constexpr uint32_t ring_blocks = flat_options::down_weight_ring_blocks;
constexpr uint32_t blocks_per_expert = k_tiles / k_tiles_per_block;
constexpr uint32_t h_tiles = k_tiles * row_tiles;
// matmul_block's in0 block width (kt_dim): the widest of 8 / 4 / 2 / 1 tiles that divides K (8 for an I that is a
// multiple of 256; I 640's 20 K tiles: 4)
constexpr uint32_t in0_block_k_tiles = k_tiles % 8 == 0 ? 8 : k_tiles % 4 == 0 ? 4 : k_tiles % 2 == 0 ? 2 : 1;
constexpr uint32_t dest_tiles = compute_kernel_lib::DEST_AUTO_LIMIT;
constexpr bool reads_per_load = flat_options::down_weights_per_load;
static_assert(columns <= 16 && k_tiles % k_tiles_per_block == 0 && k_tiles % in0_block_k_tiles == 0);
static_assert(ring_blocks >= blocks_per_expert);
static_assert(
    !reads_per_load || (ring_blocks % blocks_per_expert == 0 &&
                        ring_blocks >= flat_options::gate_up_ring_regions * blocks_per_expert));

constexpr uint32_t largest_divisor(uint32_t value, uint32_t cap) {
    for (uint32_t divisor = cap < value ? cap : value; divisor > 1; --divisor) {
        if (value % divisor == 0) {
            return divisor;
        }
    }
    return 1;
}

uint32_t blocks_freed = 0;
uint32_t blocks_landed = 0;

FORCE_INLINE void wait_weight_block(uint32_t block) {
    if (block + 1 > blocks_landed) {
        LAB_WAIT(lab_ww, cb_wait_front(weight_cb, (block + 1 - blocks_freed) * block_tiles));
        blocks_landed = block + 1;
    }
}

FORCE_INLINE uint32_t slot_tile_offset(uint32_t slot) {
    return static_cast<uint32_t>(static_cast<int32_t>(slot) - static_cast<int32_t>(blocks_freed % ring_blocks)) *
           block_tiles;
}

// LAB K-split: the owned columns of one sub-block = this core's own partials (CB 17: row_tiles x all the team's columns,
// the owned ones from down_out_offset) + those of the k - 1 other members (CB 18: a slot of row_tiles x owned columns
// each), packed to out_cb.
FORCE_INLINE void reduce_sub_block(uint32_t token_rows) {
    constexpr bool row_major = flat_options::y_row_major;
    constexpr uint32_t ow = flat_options::down_out_columns;
    constexpr uint32_t others = ksplit > 1 ? ksplit - 1 : 1, slot_tiles = row_tiles * ow;
    // DST holds dest_tiles sums: whole row tiles when the owned columns fit, else one row tile in passes (row-major:
    // of equal width, as pack_untilize places them)
    constexpr uint32_t pass = row_major ? largest_divisor(ow, dest_tiles) : (ow < dest_tiles ? ow : dest_tiles);
    constexpr uint32_t rows_per_pass = pass == ow ? dest_tiles / ow : 1;
    LAB_WAIT(lab_wr, cb_wait_front(red_cb, others * slot_tiles));
    if constexpr (!row_major) {
        LAB_WAIT(lab_wo, cb_reserve_back(out_cb, slot_tiles));
    }
    reconfig_data_format(red_cb, part_cb);
    pack_reconfig_data_format(out_cb);
    if constexpr (row_major) {
        pack_untilize_dest_init<pass, ow>(out_cb);
    }
    const uint32_t rows = row_major ? token_rows : row_tiles;  // (row-major y: the row tiles holding tokens only)
    for (uint32_t row = 0; row < rows; row += rows_per_pass) {
        const uint32_t batch = rows - row < rows_per_pass ? rows - row : rows_per_pass;
        if constexpr (row_major && pass != ow) {
            cb_reserve_back(out_cb, ow);
        }
        for (uint32_t first = 0; first < ow; first += pass) {
            const uint32_t width = ow - first < pass ? ow - first : pass;
            tile_regs_acquire();
            add_init(red_cb, part_cb);
            for (uint32_t r = 0; r < batch; ++r) {
                for (uint32_t c = 0; c < width; ++c) {
                    add_tiles(
                        red_cb,
                        part_cb,
                        (row + r) * ow + first + c,
                        (row + r) * columns + flat_options::down_out_offset + first + c,
                        r * width + c);
                }
            }
            if constexpr (others > 1) {
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(red_cb);
                for (uint32_t slot = 1; slot < others; ++slot) {
                    for (uint32_t r = 0; r < batch; ++r) {
                        for (uint32_t c = 0; c < width; ++c) {
                            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                                red_cb, slot * slot_tiles + (row + r) * ow + first + c, r * width + c);
                        }
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (row_major && pass == ow) {
                for (uint32_t r = 0; r < batch; ++r) {
                    cb_reserve_back(out_cb, ow);
                    pack_untilize_dest<pass, ow>(out_cb, 1, 0, r * ow);
                    cb_push_back(out_cb, ow);
                }
            } else if constexpr (row_major) {
                pack_untilize_dest<pass, ow>(out_cb, 1, first / pass);
            } else {
                for (uint32_t r = 0; r < batch; ++r) {
                    for (uint32_t c = 0; c < width; ++c) {
                        pack_tile<true>(r * width + c, out_cb, (row + r) * ow + first + c);
                    }
                }
            }
            tile_regs_release();
        }
        if constexpr (row_major && pass != ow) {
            cb_push_back(out_cb, ow);
        }
    }
    cb_pop_front(part_cb, row_tiles * columns);
    cb_pop_front(red_cb, others * slot_tiles);
    if constexpr (row_major) {
        pack_untilize_uninit(out_cb);
    } else {
        cb_push_back(out_cb, slot_tiles);
    }
}

template <bool row_major_y>
void compute_schedule() {
    // (LAB K-split: the matmul packs partial tiles even with row-major y; the reduce untilizes)
    uint32_t pending_rows[4] = {0, 0, 0, 0};  // (the token row tiles of the sub-blocks not yet reduced)
    constexpr bool mm_rm = row_major_y && ksplit == 1;
    // y columns per pass (DST holds dest_tiles outputs; the K loop runs once per pass over the same h and weights).
    // Row-major y: pack_untilize places pass c's columns at c x the pass width, so every pass has the same width.
    constexpr uint32_t pass_columns =
        mm_rm ? largest_divisor(columns, dest_tiles) : (columns < dest_tiles ? columns : dest_tiles);
    static_assert(!mm_rm || columns % pass_columns == 0);

    constexpr bool batch_two_rows =
        (row_tiles >= 2) && (2 * pass_columns <= dest_tiles) && (!mm_rm || pass_columns == columns);
#ifdef ARCH_BLACKHOLE
    // On Blackhole: matmul_block_k<true> (row MOP) with coalesced K runs for single-row passes.
    constexpr bool use_row_mop = !batch_two_rows;
#else
    constexpr bool use_row_mop = false;
#endif
    uint32_t configured_row_batch = batch_two_rows ? 2u : 1u;
    compute_kernel_hw_startup<SrcOrder::Reverse>(h_cb, weight_cb, out_cb);
    matmul_block_init<use_row_mop>(
        h_cb, weight_cb, false, pass_columns, configured_row_batch, batch_two_rows ? 1u : in0_block_k_tiles);
    if constexpr (mm_rm) {
        pack_untilize_dest_init<pass_columns, columns>(out_cb);
    }
    if constexpr (ksplit > 1) {
        pack_reconfig_data_format(part_cb);
    }
    auto restore_matmul = [&]() {
        reconfig_data_format<SrcOrder::Reverse>(h_cb, weight_cb);
        pack_reconfig_data_format(part_cb);
        matmul_block_init<use_row_mop>(
            h_cb,
            weight_cb,
            false,
            pass_columns,
            configured_row_batch,
            configured_row_batch > 1 ? 1u : in0_block_k_tiles);
    };
    cb_wait_front(schedule_cb, 1);
    auto page_word = [](uint32_t word) { return read_tile_value(schedule_cb, 0, word); };
    const uint32_t entries = page_word(schedule_page::kEntries);
    const uint32_t total_sub_blocks = page_word(schedule_page::kTotalSubBlocks);
    uint32_t entry = 0, sub_block = 0;
    uint32_t entry_sub_blocks = 0, entry_load_word = 0, entry_last_row_tiles = row_tiles;
    auto read_entry = [&]() {
        entry_sub_blocks = entry < entries ? page_word(schedule_page::kSubBlocks + entry) : 0;
        entry_load_word = entry < entries ? page_word(schedule_page::kLoadWord + entry) : 0;
        entry_last_row_tiles = entry < entries ? page_word(schedule_page::kLastRowTiles + entry) : row_tiles;
    };
    read_entry();
    for (uint32_t done = 0; done < total_sub_blocks; ++done) {
        const bool last_sub_block = sub_block + 1 == entry_sub_blocks;
        const uint32_t rows = last_sub_block ? entry_last_row_tiles : row_tiles;
        const bool frees_weights =
            last_sub_block && (!reads_per_load || schedule_page::load_word_last_use(entry_load_word));
        const uint32_t load = schedule_page::load_word_load(entry_load_word);
        const uint32_t region_first_slot = schedule_page::load_word_ring_region(entry_load_word) * blocks_per_expert;
        const uint32_t base_block = (reads_per_load ? load : entry) * blocks_per_expert;
        const uint32_t first_slot = reads_per_load ? region_first_slot : (base_block % ring_blocks);
        constexpr bool stream_h = get_named_compile_time_arg_val("stream_h_halves");
        if constexpr (!stream_h) {
            LAB_WAIT(lab_wh, cb_wait_front(h_cb, h_tiles));
        }
        if constexpr (!mm_rm) {
            LAB_WAIT(lab_wo, cb_reserve_back(mm_out_cb, row_tiles * columns));
        }
        for (uint32_t row = 0; row < rows;) {
            const uint32_t row_batch = (batch_two_rows && row + 2 <= rows) ? 2u : 1u;
            const bool last_row_batch = (row + row_batch == rows);
            if constexpr (mm_rm && !batch_two_rows) {
                LAB_WAIT(lab_wo, cb_reserve_back(out_cb, columns));
            }
            for (uint32_t first_column = 0; first_column < columns; first_column += pass_columns) {
                const uint32_t width = columns - first_column < pass_columns ? columns - first_column : pass_columns;
                const bool last_pass = first_column + width == columns;
                if constexpr (columns > pass_columns) {
                    matmul_block_init<use_row_mop>(
                        h_cb, weight_cb, false, width, row_batch, row_batch > 1 ? 1u : in0_block_k_tiles);
                } else if constexpr (batch_two_rows) {
                    if (row_batch != configured_row_batch) {
                        matmul_block_init<use_row_mop>(
                            h_cb, weight_cb, false, width, row_batch, row_batch > 1 ? 1u : in0_block_k_tiles);
                        configured_row_batch = row_batch;
                    }
                }
                auto run_matmul_k = [&](uint32_t block_idx, uint32_t slot, uint32_t run_blocks) {
                    const uint32_t in0_idx = row + block_idx * k_tiles_per_block * row_tiles;
                    const uint32_t in1_idx = slot_tile_offset(slot) + first_column;
                    const uint32_t k_steps = (flat_options::lab_flags & (1u << 25)) ? 1u : run_blocks * k_tiles_per_block;  // LABFREE
                    matmul_block_k<use_row_mop>(
                        h_cb,
                        weight_cb,
                        in0_idx,
                        in1_idx,
                        0,
                        false,
                        width,
                        row_batch,
                        row_batch > 1 ? 1u : in0_block_k_tiles,
                        k_steps,
                        columns,
                        row_tiles);
                };
                tile_regs_acquire();
                const bool all_landed = (blocks_landed >= base_block + blocks_per_expert);
                const bool freeing = frees_weights && last_pass && last_row_batch;
                if (all_landed && !freeing && (!stream_h || row != 0)) {
                    // All weight blocks for this load have landed: coalesce into 1 (or 2 across ring wrap) K-run calls.
                    const uint32_t first_span_blocks =
                        first_slot + blocks_per_expert <= ring_blocks ? blocks_per_expert : (ring_blocks - first_slot);
                    run_matmul_k(0, first_slot, first_span_blocks);
                    if (first_span_blocks < blocks_per_expert) {
                        run_matmul_k(first_span_blocks, 0, blocks_per_expert - first_span_blocks);
                    }
                } else {
                    constexpr uint32_t kFreeingRunBlocks = blocks_per_expert >= 4 ? 4u : 1u;
                    for (uint32_t block = 0; block < blocks_per_expert;) {
                        const uint32_t slot =
                            reads_per_load ? (region_first_slot + block) : ((base_block + block) % ring_blocks);
                        uint32_t run = all_landed ? kFreeingRunBlocks : 1u;
                        if (block + run > blocks_per_expert) {
                            run = blocks_per_expert - block;
                        }
                        if (slot + run > ring_blocks) {
                            run = ring_blocks - slot;
                        }
                        // First traversal may start on half of h. Stop K runs at the midpoint
                        // until the second half is present. All later passes reuse the same h.
                        if constexpr (stream_h) {
                            static_assert(!stream_h || blocks_per_expert % 2 == 0);
                            constexpr uint32_t half = stream_h ? blocks_per_expert / 2 : 1;
                            if (row == 0 && first_column == 0) {
                                if (block % half == 0) {
                                    LAB_WAIT(
                                        lab_wh, cb_wait_front(h_cb, (block + half) * k_tiles_per_block * row_tiles));
                                }
                                const uint32_t left = half - block % half;
                                run = run > left ? left : run;
                            }
                        }
                        wait_weight_block(base_block + block + run - 1u);
                        run_matmul_k(block, slot, run);
                        if (freeing) {
                            cb_pop_front(weight_cb, run * block_tiles);
                            blocks_freed += run;
                        }
                        block += run;
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (mm_rm) {
                    if constexpr (batch_two_rows) {
                        for (uint32_t r = 0; r < row_batch; ++r) {
                            LAB_WAIT(lab_wo, cb_reserve_back(out_cb, columns));
                            pack_untilize_dest<pass_columns, columns>(out_cb, 1, 0, r * pass_columns);
                            cb_push_back(out_cb, columns);
                        }
                    } else {
                        pack_untilize_dest<pass_columns, columns>(out_cb, 1, first_column / pass_columns);
                    }
                } else {
                    for (uint32_t r = 0; r < row_batch; ++r) {
                        for (uint32_t column = 0; column < width; ++column) {
                            pack_tile<true>(r * width + column, mm_out_cb, (row + r) * columns + first_column + column);
                        }
                    }
                }
                tile_regs_release();
            }
            if constexpr (mm_rm && !batch_two_rows) {
                cb_push_back(out_cb, columns);
            }
            row += row_batch;
        }
        cb_pop_front(h_cb, h_tiles);
        if constexpr (!mm_rm) {
            cb_push_back(mm_out_cb, row_tiles * columns);
        }
        if constexpr (ksplit > 1 && flat_options::down_rs_owner) {  // (the previous sub-block's reduce: its partials had a sub-block to travel)
            pending_rows[done % 4] = rows;
            if (done + 1 >= flat_options::reduce_depth) {  // (reduce lags the matmul by depth - 1 sub-blocks)
                LAB_WAIT(lab_tred, (reduce_sub_block(pending_rows[(done + 1 - flat_options::reduce_depth) % 4]), restore_matmul()));
            }
        }
        if (++sub_block == entry_sub_blocks) {
            sub_block = 0;
            ++entry;
            read_entry();
        }
    }
    if constexpr (ksplit > 1 && flat_options::down_rs_owner) {
        constexpr uint32_t lag = flat_options::reduce_depth - 1;
        const uint32_t left = total_sub_blocks < lag ? total_sub_blocks : lag;
        for (uint32_t i = 0; i < left; ++i) {
            reduce_sub_block(pending_rows[(total_sub_blocks - left + i) % 4]);
        }
    }
    cb_pop_front(schedule_cb, 1);
}

}  // namespace

void kernel_main() {
    LAB_WAIT(lab_tall, compute_schedule<flat_options::y_row_major>());
    LAB_REPORT("DN_WAIT_W", lab_ww);
    LAB_REPORT("DN_WAIT_H", lab_wh);
    LAB_REPORT("DN_WAIT_O", lab_wo);
    LAB_REPORT("DN_WAIT_R", lab_wr);
    LAB_REPORT("DN_T_RED", lab_tred);
    LAB_REPORT("DN_T_ALL", lab_tall);
}
