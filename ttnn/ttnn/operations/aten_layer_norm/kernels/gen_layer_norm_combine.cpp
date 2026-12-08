// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm combine kernel (BRISC / NoC1), regime `width_split_combine`.
//
// A group of cores shares the same tile-rows, each holding a width slice (its shard). Mean and variance span
// the width, so every block needs two rendezvous through the group's root (member 0), one per statistic:
//
//   gather     every member (the root included) hands the tiles of its share, as compute left them in
//              cb_partial, to the root's cb_gather: tile (row r, operand t) of member m lands in slot
//              r * (operands * group_size) + t * group_size + m, so the root's compute sums one contiguous row of
//              tiles per tile-row. Remote members write over the NoC and raise the root's progress semaphore;
//              the root copies its own share with a loopback read.
//              compact_gather (Plan.compact_gather, the default): a share is one value per element row --
//              column 0 of its tile, 32 values of a 1024-value tile -- and the root's sum is element-wise, so
//              only those values travel: this RISC moves column 0 into the first 32 lanes of the tile (in
//              place in cb_partial) and one NoC write of 32 values lands them in the same lanes of the root's
//              slot (the root stores its own share there directly). The root's compute adds the same operand
//              values in the same order, lane by lane; the other lanes of cb_gather are never written and
//              never read. Behind the combine this RISC moves the 32 results back to column 0 of the tile in
//              cb_combined, in place, before the broadcast. (The inbound link of the root bounded the gather:
//              31 members x 2 tiles x 4096 B took 3.6 us; changelog.md, Refinement 9.)
//              packed (gather mode 2, a block of 2 .. 32 tile-rows): tile-row r of a share goes to lanes
//              [32 r, 32 r + 32) of ONE tile per member and operand -- one NoC write per operand, the root's
//              compute sums one row of tiles for the whole block, and this RISC unfolds the result into the
//              block's column-0 tiles (unfold_statistics) before the broadcast.
//              gather_streamed: each tile of a share is compacted when compute has pushed it.
//   combine    the root's compute adds the shares (and finishes the statistic) -> cb_combined.
//   broadcast  the root multicasts this_block_height tiles into the statistic's CB on every member, itself
//              included (McastArgs sender / receiver; the receivers signal ready first).
//
// Statistic 0 is the mean (operands = stat_tiles: one tile per tile-row, or hi + lo under fp32 DEST) and lands
// in cb_row_mean (fp32 DEST) / cb_row_stat; statistic 1 is rstd (one operand) and lands in cb_rstd_in.
//
// Addresses: every CB of the program is allocated identically on every core, so a member's own cb_gather /
// destination write pointer IS the address on the root / on the receivers. cb_gather never moves on a member;
// on the root every round pushes and pops the whole CB, so it is back at the base for the next round.
//
// store_block, once per block behind its second rendezvous (normalize_block follows it on compute):
//   sharded input   the output shard backs cb_output_tiles; compute packs straight into it. This kernel only
//                   retires the pages (no NoC access for a core's own shard).
//   interleaved input (store_to_tensor: the group is a logical width split) this RISC is also the op's writer:
//                   it streams this core's width slice of the block out of cb_output_tiles, write_batch_tiles
//                   tiles per flush as gen_layer_norm_writer.cpp does. The batches run on across blocks (a
//                   block's tail shorter than a batch leaves with the next block), so only the core's last
//                   batch is short and a batch never wraps the ring.
//                   ROW_MAJOR output: this core's width slice of the block's sticks, out of cb_output_sticks
//                   (the kernel-lib stick writer, as gen_layer_norm_writer.cpp).
//
// A separate file from gen_layer_norm_writer.cpp: only this kernel carries the gather / multicast protocol, and
// that one the affine broadcast; they share the batch loop's shape, not a statement.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"

#include "gen_layer_norm_affine.hpp"
#include "gen_layer_norm_padding.hpp"
#include "gen_layer_norm_sticks.hpp"

// Per-stage device-profiler zones around the rendezvous steps (MaybeDeviceZoneScope: PERMANENT, free when the
// profiler is off; see perf_instrumentation.hpp). Zones per tile-row stay bounded by the core's tile-rows.
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {

constexpr uint32_t cb_input_tiles = 0;
constexpr uint32_t cb_input_stream = 19;     // residual pre-add on resident shards: the input shard
constexpr uint32_t cb_residual_stream = 20;  // ... and the residual shard
constexpr uint32_t cb_row_stat = 4;
constexpr uint32_t cb_row_mean = 7;
constexpr uint32_t cb_rstd_in = 11;
constexpr uint32_t cb_partial = 12;
constexpr uint32_t cb_gather = 14;
constexpr uint32_t cb_combined = 15;
constexpr uint32_t cb_output_tiles = 16;
constexpr uint32_t cb_row_mean_fpu = 23;  // stat_views: cb_row_mean's memory as an FPU operand

constexpr uint32_t block_height = get_compile_time_arg_val(0);
constexpr uint32_t group_size = get_compile_time_arg_val(1);
constexpr uint32_t stat_tiles = get_compile_time_arg_val(2);  // operands of the mean share per tile-row
constexpr uint32_t output_row_stride = get_compile_time_arg_val(3);
constexpr uint32_t progress_sem_id = get_compile_time_arg_val(4);
constexpr bool store_to_tensor = get_compile_time_arg_val(5) != 0;    // interleaved output, written here
constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(6);  // page pitch of a tile-row in the tensor
constexpr uint32_t write_batch_tiles = get_compile_time_arg_val(7);   // output tiles per flush
// Operands this kernel receives from the affine broadcast (mixed split under affine_broadcast; 0 otherwise:
// the reader loads this core's slice).
constexpr bool receives_weight = get_compile_time_arg_val(8) != 0;
constexpr bool receives_bias = get_compile_time_arg_val(9) != 0;
// How a share travels (the host's gather_mode): 0 = whole tiles, 1 = only column 0 of each tile (32 values),
// 2 = column 0 of every tile-row of the block packed into one tile (tile-row r in lanes [32 r, 32 r + 32)).
constexpr uint32_t gather_mode = get_compile_time_arg_val(10);
constexpr bool compact_gather = gather_mode != 0;  // only column 0 of a share travels
constexpr bool packed_gather = gather_mode == 2;   // ... and a block's tile-rows share one tile
// The mean lands in cb_row_mean and is handed to compute through a second CB index on the same memory as well
// (the compute kernel's stat_views): its pages are pushed to both.
constexpr bool stat_views = get_compile_time_arg_val(12) != 0;
// packed_gather: the combined statistic travels as the root's compute packed it (32 values per tile-row, one
// write of block_height x 32 values) and every receiver unfolds it into the block's column-0 tiles where it
// landed, instead of the root unfolding it first and multicasting whole tiles (Plan knob UNFOLD_AT_RECEIVER).
constexpr bool unfold_at_receiver = get_compile_time_arg_val(13) != 0;
// Resident shards of a partial width (Plan knob SANITIZE_PADDING; 0 = off): valid columns of the tensor's last
// width tile. The group's last member holds it; this kernel zeroes its padding columns in the shard and hands
// the shard to compute in the reader's place (gen_layer_norm_padding.hpp) -- this RISC is idle at kernel start,
// the reader's prepares the mask. With a residual the shards are x and r.
constexpr uint32_t sanitize_columns = get_compile_time_arg_val(14);
constexpr bool has_residual = get_compile_time_arg_val(15) != 0;
// ROW_MAJOR output of a logical width split: store_block writes this core's width slice of the output sticks
// out of cb_output_sticks (compute untilizes into it), one call of the kernel-lib stick writer per run of
// tile-rows inside an image.
constexpr bool row_major = get_compile_time_arg_val(16) != 0;
constexpr uint32_t image_height = get_compile_time_arg_val(17);  // H: rows per image
[[maybe_unused]] constexpr auto output_args = TensorAccessorArgs<18>();

// affine_broadcast channel (absent unless the host attached it).
constexpr auto affine_mcast = dataflow_kernel_lib::McastArgs<
    get_named_compile_time_arg_val("affine_mcast_ct_offset"),
    get_named_compile_time_arg_val("affine_mcast_rt_offset")>();

constexpr uint32_t cb_mean_in = stat_tiles > 1 ? cb_row_mean : cb_row_stat;
static_assert(!stat_views || stat_tiles > 1, "the views are of the exact statistics of fp32 DEST");
// The statistic's pages have landed: hand them to compute (and, for the mean under stat_views, to its view).
FORCE_INLINE void push_statistic(uint32_t cb_statistic, uint32_t pages) {
    cb_push_back(cb_statistic, pages);
    if constexpr (stat_views) {
        if (cb_statistic == cb_row_mean) {
            cb_reserve_back(cb_row_mean_fpu, pages);
            cb_push_back(cb_row_mean_fpu, pages);
        }
    }
}
constexpr uint32_t gather_pages = stat_tiles * group_size * block_height;  // the whole cb_gather

// ---- compact_gather: a statistic tile <-> its 32 values in the tile's first lanes ----
// A tile of the intermediate format is 4 faces of 16 x 16 values, row-major inside a face; column 0 of the tile
// is the first value of every row of faces 0 (element rows 0..15) and 2 (element rows 16..31).
constexpr uint32_t face_dim = 16;
constexpr uint32_t face_values = face_dim * face_dim;
constexpr uint32_t tile_values = 4 * face_values;
constexpr uint32_t statistic_values = 2 * face_dim;  // one per element row
constexpr uint32_t statistic_tile_bytes = get_tile_size(cb_partial);
static_assert(
    statistic_tile_bytes == tile_values * sizeof(uint32_t) || statistic_tile_bytes == tile_values * sizeof(uint16_t));
using StatisticValue = std::conditional_t<statistic_tile_bytes == tile_values * sizeof(uint32_t), uint32_t, uint16_t>;
constexpr uint32_t compact_bytes = statistic_values * sizeof(StatisticValue);
static_assert(!packed_gather || block_height * statistic_values <= tile_values, "a tile holds 32 tile-rows");

// Column 0 of the tile at `column_tile` -> lanes [0, 32) of the tile at `compact_tile`. In place when both are
// the same tile: every source of the first loop lies behind its destination, and the second loop reads face 2.
// The loops are unrolled (a load and a store per value): on a block of several tile-rows this RISC's copies,
// not the NoC, are what the gather waits for.
FORCE_INLINE void compact_statistic(uint32_t column_tile, uint32_t compact_tile) {
    const tt_l1_ptr StatisticValue* src = reinterpret_cast<const tt_l1_ptr StatisticValue*>(column_tile);
    tt_l1_ptr StatisticValue* dst = reinterpret_cast<tt_l1_ptr StatisticValue*>(compact_tile);
#pragma GCC unroll 16
    for (uint32_t row = 0; row < face_dim; ++row) {
        dst[row] = src[row * face_dim];
    }
#pragma GCC unroll 16
    for (uint32_t row = 0; row < face_dim; ++row) {
        dst[face_dim + row] = src[2 * face_values + row * face_dim];
    }
}

// Lanes [0, 32) of the tile -> its column 0, in place (face 2 first: its sources are lanes 16..31, which the
// face-0 loop overwrites from lane 16 on).
FORCE_INLINE void expand_statistic(uint32_t tile) {
    tt_l1_ptr StatisticValue* values = reinterpret_cast<tt_l1_ptr StatisticValue*>(tile);
#pragma GCC unroll 16
    for (uint32_t row = 0; row < face_dim; ++row) {
        values[2 * face_values + row * face_dim] = values[face_dim + row];
    }
#pragma GCC unroll 16
    for (uint32_t row = face_dim - 1; row != 0; --row) {
        values[row * face_dim] = values[row];
    }
}

// packed_gather: lanes [32 r, 32 r + 32) of the tile at `packed_tile` -> column 0 of tile r of the run of tiles
// at `tiles` (the same tile as tile 0 of the run, in place): the other tile-rows first, their lanes lie in
// tile 0 where its own column 0 goes last.
FORCE_INLINE void unfold_statistics(uint32_t packed_tile, uint32_t tiles, uint32_t tile_rows, uint32_t tile_bytes) {
    const tt_l1_ptr StatisticValue* packed = reinterpret_cast<const tt_l1_ptr StatisticValue*>(packed_tile);
    for (uint32_t r = tile_rows - 1; r != 0; --r) {
        const tt_l1_ptr StatisticValue* src = packed + r * statistic_values;
        tt_l1_ptr StatisticValue* dst = reinterpret_cast<tt_l1_ptr StatisticValue*>(tiles + r * tile_bytes);
#pragma GCC unroll 16
        for (uint32_t row = 0; row < face_dim; ++row) {
            dst[row * face_dim] = src[row];
        }
#pragma GCC unroll 16
        for (uint32_t row = 0; row < face_dim; ++row) {
            dst[2 * face_values + row * face_dim] = src[face_dim + row];
        }
    }
    expand_statistic(tiles);
}

// Tile `index` of the share in cb_partial is there (Plan.gather_streamed): compute pushes a share tile by tile,
// and this RISC's compaction of a tile -- 32 loads and stores, what the gather of a block of several tile-rows
// waits for -- runs while compute produces the next one instead of behind the whole share. Nothing is popped
// before the share has left, so the wait is cumulative. Off: the round waited for the whole share up front.
constexpr bool gather_streamed = get_compile_time_arg_val(11) != 0;
FORCE_INLINE void wait_share_tile([[maybe_unused]] uint32_t index) {
    if constexpr (gather_streamed) {
        cb_wait_front(cb_partial, index + 1);
    }
}

// The NoC transfers of one member's share: tile (r, t) of cb_partial -> slot of the root's cb_gather.
template <typename Transfer>
FORCE_INLINE void for_each_share_tile(
    uint32_t this_block_height, uint32_t operands, uint32_t member, uint32_t tile_bytes, Transfer&& transfer) {
    const uint32_t src = get_read_ptr(cb_partial);
    const uint32_t row_tiles = operands * group_size;
    for (uint32_t t = 0; t < operands; ++t) {
        for (uint32_t r = 0; r < this_block_height; ++r) {
            wait_share_tile(t * this_block_height + r);
            transfer(
                src + (t * this_block_height + r) * tile_bytes, (r * row_tiles + t * group_size + member) * tile_bytes);
        }
    }
}

// packed_gather: tile (r, t) of cb_partial and the byte offset of operand t's ONE slot (this member's) in the
// root's cb_gather; tile-row r of the share goes to lanes [32 r, 32 r + 32) of that slot. Tile-rows ascending
// per operand.
template <typename Transfer>
FORCE_INLINE void for_each_packed_share(
    uint32_t this_block_height, uint32_t operands, uint32_t member, uint32_t tile_bytes, Transfer&& transfer) {
    const uint32_t src = get_read_ptr(cb_partial);
    for (uint32_t t = 0; t < operands; ++t) {
        for (uint32_t r = 0; r < this_block_height; ++r) {
            wait_share_tile(t * this_block_height + r);
            transfer(src + (t * this_block_height + r) * tile_bytes, r, (t * group_size + member) * tile_bytes);
        }
    }
}

// The shard backing `cb` (tile_rows rows of output_row_stride pages, this core's slice `width_tiles` wide): the
// whole padding faces of every row's last width tile go to the NoC's zero source first, the short runs of the
// faces the valid columns end in are stored while those are on the wire. The caller issues the barrier and the
// push.
// Without a residual the reader stores the runs of the tiles' lower halves and this kernel those of the upper
// ones, at the same time (measured: the stores, not the NoC, are what compute waits for; changelog.md,
// Refinement 16). Compute reads the tile behind both: the reduce that reads it first waits for the shard
// (pushed here) and for the mask tile (pushed by the reader behind its half). With a residual the pre-add
// reads x and r without a mask, so this kernel stores every run.
constexpr uint32_t row_halves = has_residual ? gen_layer_norm::padding_both_halves : gen_layer_norm::padding_upper_half;
template <uint32_t cb>
FORCE_INLINE void zero_shard_padding(const Noc& noc, uint32_t tile_rows, uint32_t width_tiles) {
    cb_reserve_back(cb, tile_rows * output_row_stride);
    constexpr uint32_t tile_bytes = get_tile_size(cb);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t r = 0; r < tile_rows; ++r) {
        gen_layer_norm::zero_padding_faces_noc<cb>(
            noc, (r * output_row_stride + width_tiles - 1) * tile_bytes, sanitize_columns);
    }
    for (uint32_t r = 0; r < tile_rows; ++r) {
        gen_layer_norm::zero_padding_rows<cb>(
            base + (r * output_row_stride + width_tiles - 1) * tile_bytes, sanitize_columns, row_halves);
    }
}

}  // namespace

void kernel_main() {
    using namespace dataflow_kernel_lib;

    const uint32_t core_tile_rows = get_arg_val<uint32_t>(0);
    const uint32_t member = get_arg_val<uint32_t>(1);
    const uint32_t root_x = get_arg_val<uint32_t>(2);
    const uint32_t root_y = get_arg_val<uint32_t>(3);
    [[maybe_unused]] const uint32_t core_first_tile_row = get_arg_val<uint32_t>(4);
    [[maybe_unused]] const uint32_t core_first_width_tile = get_arg_val<uint32_t>(5);
    [[maybe_unused]] const uint32_t core_width_tiles = get_arg_val<uint32_t>(6);  // of this core's slice
    [[maybe_unused]] const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    constexpr auto mcast = McastArgs<
        get_named_compile_time_arg_val("mcast_ct_offset"),
        get_named_compile_time_arg_val("mcast_rt_offset")>();

    Noc noc;
    // ---- load_affine (receiver of the affine broadcast): once per kernel, in block 0 -- each operand right
    // before compute first needs it, so a late delivery never holds a rendezvous of the group back: the weight
    // behind the mean's rendezvous (compute scales by it while the variance is combined), the bias behind the
    // variance's (normalize_block adds it).
    using AffineMcast = decltype(affine_mcast);
    const auto receive_weight = [&](uint32_t block_idx) {
        if constexpr (AffineMcast::active && receives_weight) {
            if (block_idx == 0) {
                gen_layer_norm::receive_affine<receives_weight, receives_bias, AffineMcast, true, false>(
                    affine_mcast, noc, tensor_width_tiles);
            }
        }
    };
    const auto receive_bias = [&](uint32_t block_idx) {
        if constexpr (AffineMcast::active && receives_bias) {
            if (block_idx == 0) {
                gen_layer_norm::receive_affine<receives_weight, receives_bias, AffineMcast, false, true>(
                    affine_mcast, noc, tensor_width_tiles);
            }
        }
    };
    // ---- load_block of a resident shard whose last width tile is partial: zero its padding, then hand the
    // shard's tile-rows to compute (the reader makes the pushes of every other core) ----
    if constexpr (sanitize_columns != 0 && !store_to_tensor) {
        if (member + 1 == group_size) {
            const uint32_t shard_pages = core_tile_rows * output_row_stride;
            if constexpr (has_residual) {
                zero_shard_padding<cb_input_stream>(noc, core_tile_rows, core_width_tiles);
                zero_shard_padding<cb_residual_stream>(noc, core_tile_rows, core_width_tiles);
                noc.write_zeros_l1_barrier();
                cb_push_back(cb_input_stream, shard_pages);
                cb_push_back(cb_residual_stream, shard_pages);
            } else {
                zero_shard_padding<cb_input_tiles>(noc, core_tile_rows, core_width_tiles);
                noc.write_zeros_l1_barrier();
                cb_push_back(cb_input_tiles, shard_pages);
            }
        }
    }
    Semaphore<> progress(progress_sem_id);
    const uint32_t tile_bytes = get_tile_size(cb_partial);
    const uint32_t gather_base = get_write_ptr(cb_gather);
    const uint32_t num_blocks = (core_tile_rows + block_height - 1) / block_height;

    // ---- store_block ----
    constexpr uint32_t output_tile_bytes = get_tile_size(cb_output_tiles);
    // A page of the output: a tile, or (ROW_MAJOR) a whole stick of the tensor.
    constexpr uint32_t stick_bytes_per_tile =
        get_tile_size(gen_layer_norm::cb_output_sticks) / gen_layer_norm::sticks_per_tile_row;
    constexpr uint32_t output_page_bytes = row_major ? tensor_width_tiles * stick_bytes_per_tile : output_tile_bytes;
    [[maybe_unused]] const auto output_accessor = TensorAccessor(output_args, output_addr, output_page_bytes);
    [[maybe_unused]] uint32_t store_tile_row = core_first_tile_row;  // ROW_MAJOR: next tile-row to write
    [[maybe_unused]] uint32_t output_page = core_first_tile_row * tensor_width_tiles + core_first_width_tile;
    [[maybe_unused]] uint32_t output_column = 0;  // within this core's slice of the row
    [[maybe_unused]] uint32_t tiles_ready = 0;    // produced by compute (or about to be), not yet written
    const auto store_block = [&](uint32_t this_block_height, [[maybe_unused]] bool last_block) {
        if constexpr (!store_to_tensor) {
            cb_wait_front(cb_output_tiles, this_block_height * output_row_stride);
            cb_pop_front(cb_output_tiles, this_block_height * output_row_stride);
        } else if constexpr (row_major) {
            gen_layer_norm::for_each_stick_run(
                image_height, store_tile_row, this_block_height, [&](uint32_t first_stick, uint32_t num_sticks) {
                    dataflow_kernel_lib::write_sticks_after_untilize<gen_layer_norm::cb_output_sticks>(
                        output_accessor,
                        num_sticks,
                        core_width_tiles * stick_bytes_per_tile,
                        first_stick,
                        core_first_width_tile * stick_bytes_per_tile);
                });
            store_tile_row += this_block_height;
        } else {
            tiles_ready += this_block_height * core_width_tiles;
            while (tiles_ready >= write_batch_tiles || (last_block && tiles_ready != 0)) {
                const uint32_t batch = tiles_ready < write_batch_tiles ? tiles_ready : write_batch_tiles;
                cb_wait_front(cb_output_tiles, batch);
                uint32_t l1_addr = get_read_ptr(cb_output_tiles);
                for (uint32_t k = 0; k < batch; ++k) {
                    noc_async_write(l1_addr, output_accessor.get_noc_addr(output_page), output_tile_bytes);
                    l1_addr += output_tile_bytes;
                    ++output_page;
                    if (++output_column == core_width_tiles) {  // next tile-row of the slice
                        output_column = 0;
                        output_page += tensor_width_tiles - core_width_tiles;
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_output_tiles, batch);
                tiles_ready -= batch;
            }
        }
    };

    const auto run_member = [&](const auto& channel) -> void {
        auto receiver = channel.receiver(noc);
        // The absolute broadcast round of this member (two per block). receive() needs it under the counter
        // signal of the handshake-free channel (it waits for the round-th delivery; without it every receive
        // after the first returns at once, on the previous round's count). Unused under the flag signal.
        uint32_t broadcast_round = 0;
        const auto round = [&](uint32_t this_block_height, uint32_t operands, uint32_t cb_statistic) {
            const uint32_t share_tiles = operands * this_block_height;
            if constexpr (!gather_streamed) {
                MaybeDeviceZoneScope("B-wait-share");
                cb_wait_front(cb_partial, share_tiles);
            }
            {
                MaybeDeviceZoneScope("B-gather");
                if constexpr (packed_gather) {
                    // Every tile-row of an operand into the operand's first tile (tile-row 0 first: in place),
                    // then one write per operand.
                    for_each_packed_share(
                        this_block_height, operands, member, tile_bytes, [&](uint32_t src, uint32_t r, uint32_t slot) {
                            const uint32_t packed = src - r * tile_bytes;  // the operand's tile of tile-row 0
                            compact_statistic(src, packed + r * compact_bytes);
                            if (r + 1 == this_block_height) {
                                noc_async_write(
                                    packed,
                                    get_noc_addr(root_x, root_y, gather_base + slot),
                                    this_block_height * compact_bytes);
                            }
                        });
                } else {
                    for_each_share_tile(
                        this_block_height, operands, member, tile_bytes, [&](uint32_t src, uint32_t offset) {
                            if constexpr (compact_gather) {
                                compact_statistic(src, src);
                            }
                            noc_async_write(
                                src,
                                get_noc_addr(root_x, root_y, gather_base + offset),
                                compact_gather ? compact_bytes : tile_bytes);
                        });
                }
                // No barrier in front of the count: the share and the increment travel from this core to the root
                // on the same NoC and the same virtual channel (NOC_UNICAST_WRITE_VC), so the increment cannot
                // overtake the data it announces. The writes only have to have left before cb_partial is popped.
                if constexpr (compact_gather) {
                    noc_async_writes_flushed();
                } else {
                    noc_async_write_barrier();
                }
                progress.up(noc, root_x, root_y, 1);
                cb_pop_front(cb_partial, share_tiles);
            }
            MaybeDeviceZoneScope("B-mcast");
            cb_reserve_back(cb_statistic, this_block_height);  // where the root's multicast lands
            receiver.receive(broadcast_round++);
            if constexpr (packed_gather && unfold_at_receiver) {
                const uint32_t landing = get_write_ptr(cb_statistic);
                unfold_statistics(landing, landing, this_block_height, tile_bytes);
            }
            push_statistic(cb_statistic, this_block_height);
        };
        uint32_t rows_left = core_tile_rows;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t this_block_height = rows_left < block_height ? rows_left : block_height;
            rows_left -= this_block_height;
            round(this_block_height, stat_tiles, cb_mean_in);
            receive_weight(block_idx);
            round(this_block_height, 1, cb_rstd_in);
            receive_bias(block_idx);
            store_block(this_block_height, block_idx + 1 == num_blocks);
        }
    };

    if (member == 0) {
        // ---- root ----
        auto sender = mcast.sender(noc);
        uint32_t shares_expected = 0;
        const auto round = [&](uint32_t this_block_height, uint32_t operands, uint32_t cb_statistic) {
            const uint32_t share_tiles = operands * this_block_height;
            if constexpr (!gather_streamed) {
                MaybeDeviceZoneScope("B-wait-share");
                cb_wait_front(cb_partial, share_tiles);
            }
            {
                MaybeDeviceZoneScope("B-gather");
                cb_reserve_back(cb_gather, gather_pages);  // the previous round has been consumed
                if constexpr (packed_gather) {
                    for_each_packed_share(
                        this_block_height, operands, member, tile_bytes, [&](uint32_t src, uint32_t r, uint32_t slot) {
                            compact_statistic(src, gather_base + slot + r * compact_bytes);
                        });
                } else {
                    for_each_share_tile(
                        this_block_height, operands, member, tile_bytes, [&](uint32_t src, uint32_t offset) {
                            if constexpr (compact_gather) {
                                compact_statistic(src, gather_base + offset);
                            } else {
                                noc_async_read(
                                    get_noc_addr(my_x[noc_index], my_y[noc_index], src),
                                    gather_base + offset,
                                    tile_bytes);
                            }
                        });
                }
                if constexpr (!compact_gather) {
                    noc_async_read_barrier();
                }
                shares_expected += group_size - 1;
                progress.wait_min(shares_expected);
                cb_push_back(cb_gather, gather_pages);
                cb_pop_front(cb_partial, share_tiles);
            }
            {
                MaybeDeviceZoneScope("B-wait-combined");
                cb_wait_front(cb_combined, this_block_height);
            }
            MaybeDeviceZoneScope("B-mcast");
            if constexpr (packed_gather && unfold_at_receiver) {
                cb_reserve_back(cb_statistic, this_block_height);
                const uint32_t landing = get_write_ptr(cb_statistic);
                sender.send(get_read_ptr(cb_combined), landing, this_block_height * compact_bytes);
                unfold_statistics(landing, landing, this_block_height, tile_bytes);  // the root's own copy
                push_statistic(cb_statistic, this_block_height);
                cb_pop_front(cb_combined, this_block_height);
                return;
            }
            {
                MaybeDeviceZoneScope("B-unfold");
                if constexpr (packed_gather) {
                    unfold_statistics(
                        get_read_ptr(cb_combined), get_read_ptr(cb_combined), this_block_height, tile_bytes);
                } else if constexpr (compact_gather) {
                    for (uint32_t r = 0; r < this_block_height; ++r) {
                        expand_statistic(get_read_ptr(cb_combined) + r * tile_bytes);
                    }
                }
            }
            cb_reserve_back(cb_statistic, this_block_height);
            sender.send(get_read_ptr(cb_combined), get_write_ptr(cb_statistic), this_block_height * tile_bytes);
            push_statistic(cb_statistic, this_block_height);
            cb_pop_front(cb_combined, this_block_height);
        };
        uint32_t rows_left = core_tile_rows;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t this_block_height = rows_left < block_height ? rows_left : block_height;
            rows_left -= this_block_height;
            round(this_block_height, stat_tiles, cb_mean_in);
            receive_weight(block_idx);
            round(this_block_height, 1, cb_rstd_in);
            receive_bias(block_idx);
            store_block(this_block_height, block_idx + 1 == num_blocks);
        }
    } else if constexpr (group_size > 1) {
        // ---- member ---- (a group of one core -- a BLOCK_SHARDED tensor of one shard column -- has none: its
        // channel has no receiver side, so the branch is a template that is never instantiated then)
        run_member(mcast);
    }

    // Every NoC transaction, semaphore increments included, has completed when the kernel returns (BB-03).
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
