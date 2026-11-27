// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Down compute (TRISC): the down projection on a down core. For each sub-block of the schedule (a run of one expert's
// token rows):
//   y[sub-block rows, this core's y columns] = h[sub-block rows, :] @ W_down[:, this core's y columns]
// one row tile at a time, accumulated in DST over all K tiles of h. h arrives K-tile-major ([K tiles][row tiles]: a
// gate/up core's slice of it is one contiguous run). An expert's down weights stay in the in1 ring (filled by
// down_weight_reader.cpp) for all its sub-blocks and are freed after the last one.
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
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "flat_options.hpp"
#include "zz_probes.hpp"
#include "schedule_meta.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

namespace {

constexpr uint32_t weight_cb = tt::CBIndex::c_1;
constexpr uint32_t h_cb = tt::CBIndex::c_2;
constexpr uint32_t schedule_cb = tt::CBIndex::c_6;
constexpr uint32_t out_cb = tt::CBIndex::c_16;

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
// custom_mm with a full [32, 32] in0 tile (named arg down_custom_mm, host FLAT_DN_CMM=0 off): one call a weight block,
// kt = the block's K tiles, ct = all the core's columns (one DEST pass), h read k-tile-major (in0 k step row_tiles)
constexpr bool down_custom_mm = get_named_compile_time_arg_val("down_custom_mm") != 0;
// Where custom_mm is not taken (row-major y - the fused op's -, or not LoFi): the Blackhole matmul row MOP - one reuse
// row, a weight block's K steps in one matmul_block_k<row_mop> call, h stepped by its row tiles a K step (pseudo
// combine, GLM-5.3 4x4 M 480: 1449.3 -> 1386.7 us, 64 experts a chip M 480 5414.4 -> 5244.3; host FLAT_DN_ROWMOP=0:
// off)
constexpr bool down_row_mop = zz::dn_row_mop != 0;
static_assert(columns <= 16 && k_tiles % k_tiles_per_block == 0 && k_tiles % in0_block_k_tiles == 0);
static_assert(ring_blocks >= blocks_per_expert);
static_assert(!reads_per_load || ring_blocks == flat_options::gate_up_ring_regions * blocks_per_expert);

constexpr uint32_t largest_divisor(uint32_t value, uint32_t cap) {
    for (uint32_t divisor = cap < value ? cap : value; divisor > 1; --divisor) {
        if (value % divisor == 0) {
            return divisor;
        }
    }
    return 1;
}

uint32_t blocks_freed = 0;
ZZ_COUNTER(zz_h_wait);
ZZ_COUNTER(zz_w_wait);
ZZ_COUNTER(zz_out_wait);

// The weight CB tile offset of stream block `block`, once it has landed. The blocks sit in the ring in stream order
// (block b in ring slot b % ring_blocks) and are freed in that order.
FORCE_INLINE uint32_t weight_block(uint32_t block) {
    ZZ_WAIT(zz_w_wait, cb_wait_front(weight_cb, (block - blocks_freed + 1) * block_tiles));
    return static_cast<uint32_t>(
               static_cast<int32_t>(block % ring_blocks) - static_cast<int32_t>(blocks_freed % ring_blocks)) *
           block_tiles;
}

// With down_weights_per_load: the weight CB tile offset of stream block `block` in ring slot `ring_slot`, once it has
// landed. A load's blocks sit in its ring region and are freed by count after the load's last use (as
// gate_up_compute.cpp's gate/up weight ring).
FORCE_INLINE uint32_t weight_block_in_region(uint32_t block, uint32_t ring_slot) {
    if (block + 1 > blocks_freed) {
        ZZ_WAIT(zz_w_wait, cb_wait_front(weight_cb, (block + 1 - blocks_freed) * block_tiles));
    }
    return static_cast<uint32_t>(static_cast<int32_t>(ring_slot) - static_cast<int32_t>(blocks_freed % ring_blocks)) *
           block_tiles;
}

template <bool row_major_y>
void compute_schedule() {
    // y columns per pass (DST holds dest_tiles outputs; the K loop runs once per pass over the same h and weights).
    // Row-major y: pack_untilize places pass c's columns at c x the pass width, so every pass has the same width.
    constexpr uint32_t pass_columns =
        row_major_y ? largest_divisor(columns, dest_tiles) : (columns < dest_tiles ? columns : dest_tiles);
    static_assert(!row_major_y || columns % pass_columns == 0);

    // (not with row-major y: custom_mm's DEST output with pack_untilize_dest hangs - GLM-5.3 4x4 2560, fp32 DEST)
    // (also hangs with the untilize init ahead of custom_mm's)
    constexpr bool cmm = down_custom_mm && !row_major_y && pass_columns == columns;
    compute_kernel_hw_startup<SrcOrder::Reverse>(h_cb, weight_cb, out_cb);
    if constexpr (cmm) {
        custom_mm_block_init(h_cb, weight_cb, out_cb, columns);
    } else if constexpr (down_row_mop) {
        matmul_block_init<true>(h_cb, weight_cb, false, pass_columns, 1, in0_block_k_tiles);
    } else {
        matmul_block_init(h_cb, weight_cb, false, pass_columns, 1, in0_block_k_tiles);
    }
    if constexpr (row_major_y) {
        pack_untilize_dest_init<pass_columns, columns>(out_cb);
    }
    // The schedule page (schedule_meta.hpp, from down_core_writer.cpp)
    cb_wait_front(schedule_cb, 1);
    [[maybe_unused]] const uint32_t zz_start = ZZ_NOW();
    [[maybe_unused]] uint32_t zz_last_h = 0;
    auto page_word = [](uint32_t word) { return read_tile_value(schedule_cb, 0, word); };
    const uint32_t entries = page_word(schedule_page::kEntries);
    const uint32_t total_sub_blocks = page_word(schedule_page::kTotalSubBlocks);
    // the current entry and its sub-block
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
        // row tiles holding tokens (the rest are never written out)
        const uint32_t rows = last_sub_block ? entry_last_row_tiles : row_tiles;
        // after this sub-block the weights go: the entry's last sub-block (per load: the load's last use)
        const bool frees_weights =
            last_sub_block && (!reads_per_load || schedule_page::load_word_last_use(entry_load_word));
        const uint32_t load = schedule_page::load_word_load(entry_load_word);
        const uint32_t region_first_slot = schedule_page::load_word_ring_region(entry_load_word) * blocks_per_expert;
        ZZ_WAIT(zz_h_wait, cb_wait_front(h_cb, h_tiles));
        if constexpr (zz::on) {
            if (done + 1 == total_sub_blocks) {
                zz_last_h = ZZ_NOW() - zz_start;  // (the last h here)
            }
        }
        if constexpr (!row_major_y) {
            ZZ_WAIT(zz_out_wait, cb_reserve_back(out_cb, row_tiles * columns));
        }
        for (uint32_t row = 0; row < rows; ++row) {
            if constexpr (row_major_y) {
                ZZ_WAIT(zz_out_wait, cb_reserve_back(out_cb, columns));
            }
            for (uint32_t first_column = 0; first_column < columns; first_column += pass_columns) {
                const uint32_t width = columns - first_column < pass_columns ? columns - first_column : pass_columns;
                const bool last_pass = first_column + width == columns;
                if constexpr (columns > pass_columns) {
                    if constexpr (down_row_mop && !cmm) {
                        matmul_block_init<true>(h_cb, weight_cb, false, width, 1, in0_block_k_tiles);
                    } else {
                        matmul_block_init(h_cb, weight_cb, false, width, 1, in0_block_k_tiles);
                    }
                }
                tile_regs_acquire();
                if constexpr (cmm) {
                    for (uint32_t block = 0; block < blocks_per_expert; ++block) {
                        const uint32_t block_offset =
                            reads_per_load
                                ? weight_block_in_region(load * blocks_per_expert + block, region_first_slot + block)
                                : weight_block(entry * blocks_per_expert + block);
                        if constexpr ((zz::no_math & 2) == 0) {
                            custom_mm_block(
                                h_cb,
                                weight_cb,
                                row + block * k_tiles_per_block * row_tiles,
                                block_offset,
                                0,
                                k_tiles_per_block,
                                columns,
                                1,
                                row_tiles);
                        }
                        if (frees_weights && row == rows - 1) {
                            cb_pop_front(weight_cb, block_tiles);
                            ++blocks_freed;
                        }
                    }
                }
                if constexpr (down_row_mop && !cmm) {
                    for (uint32_t block = 0; block < blocks_per_expert; ++block) {
                        const uint32_t block_offset =
                            reads_per_load
                                ? weight_block_in_region(load * blocks_per_expert + block, region_first_slot + block)
                                : weight_block(entry * blocks_per_expert + block);
                        if constexpr ((zz::no_math & 2) == 0) {
                            matmul_block_k<true>(
                                h_cb,
                                weight_cb,
                                row + block * k_tiles_per_block * row_tiles,
                                block_offset + first_column,
                                0,
                                false,
                                width,
                                1,
                                in0_block_k_tiles,
                                k_tiles_per_block,
                                columns,
                                row_tiles);
                        }
                        if (frees_weights && last_pass && row == rows - 1) {
                            cb_pop_front(weight_cb, block_tiles);
                            ++blocks_freed;
                        }
                    }
                }
                uint32_t block_offset = 0;
                for (uint32_t k = 0; !cmm && !down_row_mop && k < k_tiles; ++k) {
                    const uint32_t block = k / k_tiles_per_block;
                    if (k % k_tiles_per_block == 0) {
                        block_offset = reads_per_load ? weight_block_in_region(
                                                            load * blocks_per_expert + block, region_first_slot + block)
                                                      : weight_block(entry * blocks_per_expert + block);
                    }
                    if constexpr ((zz::no_math & 2) == 0) {
                        matmul_block(
                            h_cb,
                            weight_cb,
                            row + k * row_tiles,
                            block_offset + (k % k_tiles_per_block) * columns + first_column,
                            0,
                            false,
                            width,
                            1,
                            in0_block_k_tiles);
                    }
                    // the weights' last row (final column pass): each block goes as soon as it is used, so the next
                    // expert's blocks stream into the ring while this row still runs
                    if (frees_weights && last_pass && row == rows - 1 &&
                        k % k_tiles_per_block == k_tiles_per_block - 1) {
                        cb_pop_front(weight_cb, block_tiles);
                        ++blocks_freed;
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (row_major_y) {
                    pack_untilize_dest<pass_columns, columns>(out_cb, 1, first_column / pass_columns);
                } else {
                    for (uint32_t column = 0; column < width; ++column) {
                        // [row tiles x columns], row tile major
                        pack_tile<true>(column, out_cb, row * columns + first_column + column);
                    }
                }
                tile_regs_release();
            }
            if constexpr (row_major_y) {
                cb_push_back(out_cb, columns);
            }
        }
        cb_pop_front(h_cb, h_tiles);
        if constexpr (!row_major_y) {
            cb_push_back(out_cb, row_tiles * columns);
        }
        if (++sub_block == entry_sub_blocks) {
            sub_block = 0;
            ++entry;
            read_entry();
        }
    }
    cb_pop_front(schedule_cb, 1);
    UNPACK((ZZ_EMIT("ZZ-DN-HWAIT", zz_h_wait)));
    UNPACK((ZZ_EMIT("ZZ-DN-WWAIT", zz_w_wait)));
    UNPACK((ZZ_EMIT("ZZ-DN-SPAN", ZZ_NOW() - zz_start)));
    UNPACK((ZZ_EMIT("ZZ-DN-LASTH", zz_last_h)));
    PACK((ZZ_EMIT("ZZ-DN-OUTWAIT", zz_out_wait)));
}

}  // namespace

void kernel_main() { compute_schedule<flat_options::y_row_major>(); }
