// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm writer (the adopted gen_group_norm engine's) (BRISC; root and worker variants of one source,
// compile-time `is_root`).
//
// It owns every cross-core step of the block schedule, and the output (and, on a root, the SUM scaler):
//   pivot           root: cb_handoff_out -> multicast -> every group core's cb_bcast_in (the root included)
//   combine, scatter every core: row 0 of its 2 * block_width moment tiles -> row `index_in_group` of the root's
//                   cb_gather tiles (two 16-element face rows each), write barrier, one semaphore increment.
//                   The moment tiles arrive chunk by chunk of the block's slots (`moment_chunk_cols` columns:
//                   [sum(d) x columns][sum(d*d) x columns] per chunk; slot s = tensor column
//                   (stagger_col + s) % block_width) and a chunk's rows are sent as it arrives, so only the last
//                   chunk's rows are on the wire when the late cores of the group all finish at once (the
//                   root's ingress serves one small write at a time). The gather is in tensor column order
//   combine, gather  root: zero the gather rows no core writes, wait for cores_per_sample arrivals, push cb_gather
//   scale / shift   root: cb_handoff_out -> multicast -> cb_bcast_in
//   spread exchange root, compile-time `spread_peers` > 0 (a group period cut into channel chunks, one root
//                   each): ahead of the pivot and of the scale / shift hand-over the compute kernel hands over its
//                   partial group sums, one row tile per run (cb_spread_out). Row 0 of each goes to row
//                   `spread_peer_index` of that run's tile in cb_spread_in on every root of the period (this one
//                   included), one semaphore increment each; once the rows of all the period's roots are here,
//                   cb_spread_in is handed to the compute kernel, which sums them. The two rounds of a block land
//                   on different tiles (pivot: 1 run, statistics: 2) and the arrivals are counted cumulatively,
//                   so a root that is ahead never writes into a round another root is still reading
//   store_block     cb_output_tiles (column-major from the core's stagger column) -> destination. Writes are
//                   issued per `store_batch_tiles` tiles as they arrive and stay in flight; one barrier and one
//                   pop per full output window (`output_window_tiles`, the CB capacity) and at the block end.
//                   Regime shard_resident: cb_output_tiles IS this core's output shard (zero-copy), the result
//                   is already in place and store_block only takes the credit: no accessor, no NoC write.
//                   A ROW_MAJOR output (`output_row_major`) is untilized by the compute kernel straight into
//                   the shard (cb_output_sticks is an id on it): credit only as well. Shard width not a
//                   multiple of 32 (`sticks_padded`): the untilized rows are whole tiles wide in the staging
//                   block under cb_output_sticks, and each stick is copied inside this core's L1 into the
//                   output shard (self-aimed NoC reads).
//
// Banked split (compile-time `row_slots`): the block is one tile column and its slots are row ranges of it, each
// the range of one gather row. Slot s of the core then goes to gather row `index_in_group + s` of the block's one
// column (the row split: every slot to row `index_in_group`, of the slot's column), and store_block's page of
// (slot, row) is tile row first_tile_row + slot * block_rows + row of that column: one DRAM bank per core.
//
// Streamed two pass (compile-time `two_pass`, with `row_slots`): the slots are the block's sub-blocks, which the
// compute kernel works through one at a time, twice. A sub-block's moment rows are a hand-over of their own
// (`handoff_tiles` is one sub-block's): scattered to its gather row, landed, and popped, so cb_handoff_out is a
// sub-block's rows long however many sub-blocks the core has. cb_bcast_in holds two payloads: the pivot stays
// in it for pass 2 and the scale / shift payload lands behind it (the same address on every core). store_block
// is the same walk; the last slot of a core may be short (`last_slot_rows`).
//
// Compact statistics (compile-time `compact_stats`): a rendezvous payload is the rows packed
// `solve_rows_per_tile` columns to a tile. The root copies row 0 of each row tile of cb_handoff_out onto its row
// of the packed tiles in cb_packed_in (L1 copies over the NoC: exact in any format), multicasts those to
// cb_packed_landing of every core, and every core copies the rows back out onto row 0 of the row tiles of
// cb_bcast_in (pivot; scale) and cb_shift_rows (shift). The scale / shift payload is packed one statistic at a
// time (cb_handoff_out holds one), handed to the compute kernel for the solve, and comes back in cb_packed_out,
// an id on the same pages. The moment hand-over is `group_cols` group-space tiles per statistic, and the gather
// has one tile per group period instead of one per channel column.
//
// Exact pivot (compile-time `exact_pivot`, float32 input): the pivot payload is whole tiles that carry the pivot
// on every row (the centring reads them straight into DEST through cb_pivot_full, an id on the pages of
// cb_bcast_in: no broadcast through the FPU's operand registers). The root's compute kernel packs them that way
// and the multicast sends whole tiles anyway, so nothing changes here; only compact statistics, whose payload
// is packed rows, copy row 0 of each unpacked row tile onto the tile's other rows (doubling copies inside L1).
// `pivot_regime_dynamic`: the page behind the pivot tiles starts with the block's regime word (written by the
// root's reader); the pivot multicast is that much longer, so every core of the group reads the same word.
//
// Rendezvous CBs (cb_handoff_out, cb_bcast_in, cb_gather) are pushed and popped by their whole capacity only,
// so their addresses are the same on every core of the program at every hand-over.
//
// Multicast: kernel_lib McastArgs (sender / receiver pipes). The gather is many-to-one with a distinct
// destination row per source, which no kernel_lib helper expresses: raw unicast writes + a semaphore.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "adopt_compat_dataflow.hpp"  // adopt-eval shim
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"

namespace {

constexpr uint32_t cb_output_tiles = get_named_compile_time_arg_val("cb_output_tiles");
constexpr uint32_t cb_handoff_out = get_named_compile_time_arg_val("cb_handoff_out");
constexpr uint32_t cb_bcast_in = get_named_compile_time_arg_val("cb_bcast_in");
constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
constexpr uint32_t cb_output_sticks = get_named_compile_time_arg_val("cb_output_sticks");
constexpr uint32_t cb_output_shard = get_named_compile_time_arg_val("cb_output_shard");

constexpr uint32_t block_width_tiles = get_named_compile_time_arg_val("block_width_tiles");
constexpr uint32_t tensor_cols_tiles = get_named_compile_time_arg_val("tensor_cols_tiles");
constexpr uint32_t store_batch_tiles = get_named_compile_time_arg_val("store_batch_tiles");
// Capacity of cb_output_tiles: the most tiles that are issued and not yet popped.
constexpr uint32_t output_window_tiles = get_named_compile_time_arg_val("output_window_tiles");
constexpr uint32_t mcast_send_tiles = get_named_compile_time_arg_val("mcast_send_tiles");
constexpr uint32_t cores_per_sample = get_named_compile_time_arg_val("cores_per_sample");
// Rows of the gather that a core writes: one per core of the group, or (banked split) one per slot of each.
constexpr uint32_t gather_rows = get_named_compile_time_arg_val("gather_rows");
constexpr bool row_slots = get_named_compile_time_arg_val("row_slots") != 0;
static_assert(!row_slots || block_width_tiles == 1);
// Streamed two pass (see the file header).
constexpr bool two_pass = get_named_compile_time_arg_val("two_pass") != 0;
static_assert(!two_pass || row_slots);
constexpr uint32_t gather_tiles_per_col = get_named_compile_time_arg_val("gather_tiles_per_col");
constexpr bool is_root = get_named_compile_time_arg_val("is_root") != 0;
// The SUM scaler is built here on a root and by the reader on a worker (see the reader).
constexpr bool writer_builds_scaler = is_root;
// A combine group of one core: the compute kernel hands the pivot, the moments and the scale / shift rows to
// itself (see its file header), so this kernel only stores the block.
constexpr bool solo_group = get_named_compile_time_arg_val("solo_group") != 0;
static_assert(!solo_group || cores_per_sample == 1);
constexpr bool shard_resident = get_named_compile_time_arg_val("shard_resident") != 0;
// The output shard is ROW_MAJOR: the compute kernel untilizes into cb_output_sticks.
constexpr bool output_row_major = get_named_compile_time_arg_val("output_row_major") != 0;
constexpr bool sticks_padded = get_named_compile_time_arg_val("sticks_padded") != 0;
constexpr uint32_t shard_stick_bytes = get_named_compile_time_arg_val("shard_stick_bytes");
// Tile rows of the staging block per hand-over (host knob; the block's rows: the whole block at once).
constexpr uint32_t stage_rows_tiles = get_named_compile_time_arg_val("stage_rows_tiles");
constexpr uint32_t in_elem_bytes = get_named_compile_time_arg_val("in_elem_bytes");
constexpr uint32_t stat_elem_bytes = get_named_compile_time_arg_val("stat_elem_bytes");
constexpr uint32_t sem_gather = get_named_compile_time_arg_val("sem_gather");
// Spread exchange (root): roots of this root's group period, and the tiles their rows fill per run.
constexpr uint32_t cb_spread_out = get_named_compile_time_arg_val("cb_spread_out");
constexpr uint32_t cb_spread_in = get_named_compile_time_arg_val("cb_spread_in");
constexpr uint32_t spread_peers = get_named_compile_time_arg_val("spread_peers");
constexpr uint32_t spread_in_tiles_per_run = get_named_compile_time_arg_val("spread_in_tiles_per_run");
constexpr uint32_t sem_spread = get_named_compile_time_arg_val("sem_spread");
constexpr bool spread_exchange = is_root && spread_peers > 0;
// Runtime arguments of the exchange, behind the ones every core has: this root's row, then (x, y) per peer.
constexpr uint32_t SPREAD_ARGS_BASE = ::aten_group_norm::engine::writer_rt::SPREAD_BASE;
// Compact statistics (see the file header).
constexpr bool compact_stats = get_named_compile_time_arg_val("compact_stats") != 0;
constexpr uint32_t cb_packed_in = get_named_compile_time_arg_val("cb_packed_in");
constexpr uint32_t cb_packed_out = get_named_compile_time_arg_val("cb_packed_out");
constexpr uint32_t cb_packed_landing = get_named_compile_time_arg_val("cb_packed_landing");
constexpr uint32_t cb_shift_rows = get_named_compile_time_arg_val("cb_shift_rows");
constexpr uint32_t group_cols = get_named_compile_time_arg_val("group_cols");
// Packed tiles per statistic and the columns on the rows of each (host: solve_packing).
constexpr uint32_t solve_tiles = get_named_compile_time_arg_val("solve_tiles");
constexpr uint32_t solve_rows_per_tile = get_named_compile_time_arg_val("solve_rows_per_tile");
// Tiles per gather tile row and statistic: the block's channel columns, or its group periods.
constexpr uint32_t gather_cols = get_named_compile_time_arg_val("gather_cols");
static_assert(!compact_stats || (!row_slots && !solo_group && spread_peers == 0));

// One rendezvous payload: [stat 0 x block_width_tiles][stat 1 x block_width_tiles] (nominal count).
// Derived on the host (cb_inventory: the CB capacities) and only read here.
constexpr uint32_t num_stats = get_named_compile_time_arg_val("num_stats");
constexpr uint32_t handoff_tiles = get_named_compile_time_arg_val("handoff_tiles");
constexpr uint32_t gather_tiles = get_named_compile_time_arg_val("gather_tiles");

// Tile layout: four 16 x 16 faces, row-major inside a face; face f starts at element FACE_ELEMS * f.
// Row r of a tile: 16 elements of face 0 and of face 1 (r < 16), of faces 2 and 3 (r - 16) otherwise.
constexpr uint32_t TILE_ROWS = 32;
constexpr uint32_t FACE_ROW_ELEMS = 16;
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t TILE_ELEMS = 1024;
constexpr uint32_t face_row_bytes = FACE_ROW_ELEMS * stat_elem_bytes;
constexpr uint32_t stat_tile_bytes = TILE_ELEMS * stat_elem_bytes;

// Byte offset of the left half of tile row `row` (the right half is one face further).
constexpr uint32_t row_left_offset(uint32_t row) {
    return (row < FACE_ROW_ELEMS ? row * FACE_ROW_ELEMS : 2 * FACE_ELEMS + (row - FACE_ROW_ELEMS) * FACE_ROW_ELEMS) *
           stat_elem_bytes;
}

// Zeroes rows [first_row, 32) of the tile at byte offset `tile` behind the write pointer of `cb`: the rows of
// the left faces and of the right faces are two contiguous runs. The caller lands them (write_zeros_l1_barrier).
template <uint32_t first_row>
FORCE_INLINE void zero_tile_rows_from(const Noc& noc, CircularBuffer& cb, uint32_t tile) {
    constexpr uint32_t left = row_left_offset(first_row);
    constexpr uint32_t left_end = (first_row < FACE_ROW_ELEMS ? FACE_ELEMS : 3 * FACE_ELEMS) * stat_elem_bytes;
    constexpr uint32_t right = left + FACE_ELEMS * stat_elem_bytes;
    noc.async_write_zeros(cb, left_end - left, {.offset_bytes = tile + left});
    noc.async_write_zeros(cb, stat_tile_bytes - right, {.offset_bytes = tile + right});
}

// Copy inside this core's L1 over the NoC (no RISC word loop).
FORCE_INLINE void l1_copy(uint32_t src_addr, uint32_t dst_addr, uint32_t bytes) {
    noc_async_read(get_noc_addr(my_x[noc_index], my_y[noc_index], src_addr), dst_addr, bytes);
}

// Row 0 of the block_width row tiles at `rows` <-> the rows of the packed tiles at `packed` (column j on row
// j % solve_rows_per_tile of tile j / solve_rows_per_tile), two face rows each. The caller lands the copies.
template <bool to_packed>
FORCE_INLINE void copy_stat_rows(uint32_t rows, uint32_t packed) {
    for (uint32_t col = 0; col < block_width_tiles; ++col) {
        const uint32_t row_tile = rows + col * stat_tile_bytes;
        const uint32_t packed_row =
            packed + (col / solve_rows_per_tile) * stat_tile_bytes + row_left_offset(col % solve_rows_per_tile);
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t face = half * FACE_ELEMS * stat_elem_bytes;
            if constexpr (to_packed) {
                l1_copy(row_tile + face, packed_row + face, face_row_bytes);
            } else {
                l1_copy(packed_row + face, row_tile + face, face_row_bytes);
            }
        }
    }
}

// Exact pivot (see the file header).
constexpr bool exact_pivot = get_named_compile_time_arg_val("exact_pivot") != 0;
static_assert(!exact_pivot || (stat_elem_bytes == 4 && !solo_group));
// Bytes behind the pivot tiles that the pivot multicast carries along (the regime word; 0: none).
constexpr uint32_t pivot_flag_bytes = get_named_compile_time_arg_val("pivot_regime_dynamic") != 0
                                          ? get_named_compile_time_arg_val("pivot_flag_bytes")
                                          : 0;
// Whether this kernel has pivot rows to copy onto whole tiles (see the file header).
constexpr bool replicates_pivot = exact_pivot && compact_stats;

// Row 0 of each of `tiles` float32 tiles at `base` -> the other 31 rows of the same tile: doubling copies in
// the upper faces (0 and 1: the left and right halves of rows 0..15), then both onto the lower faces.
[[maybe_unused]] inline void replicate_row0(uint32_t base, uint32_t tiles) {
    constexpr uint32_t face_bytes = FACE_ELEMS * stat_elem_bytes;
    for (uint32_t have = 1; have < FACE_ROW_ELEMS; have *= 2) {
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t rows0 = base + tile * stat_tile_bytes + face * face_bytes;
                l1_copy(rows0, rows0 + have * face_row_bytes, have * face_row_bytes);
            }
        }
        noc_async_read_barrier();
    }
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint32_t upper = base + tile * stat_tile_bytes;
        l1_copy(upper, upper + 2 * face_bytes, 2 * face_bytes);
    }
    noc_async_read_barrier();
}

// Number of multicast runs a payload of `tiles` tiles travels in.
constexpr uint32_t mcast_runs(uint32_t tiles) { return (tiles + mcast_send_tiles - 1) / mcast_send_tiles; }

}  // namespace

void kernel_main() {
    using namespace dataflow_kernel_lib;

    constexpr auto output_args = TensorAccessorArgs<0>();
    constexpr auto mcast = McastArgs<
        get_named_compile_time_arg_val("mcast_ct_offset"),
        get_named_compile_time_arg_val("mcast_rt_offset")>();

    namespace rt = ::aten_group_norm::engine::writer_rt;
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(rt::NUM_BLOCKS);
    [[maybe_unused]] const uint32_t first_tile_row = get_arg_val<uint32_t>(rt::FIRST_TILE_ROW);
    const uint32_t block_rows_tiles = get_arg_val<uint32_t>(rt::BLOCK_ROWS_TILES);  // this core's actual rows per block
    [[maybe_unused]] const uint32_t block_col_start = get_arg_val<uint32_t>(rt::BLOCK_COL_START);
    [[maybe_unused]] const uint32_t index_in_group = get_arg_val<uint32_t>(rt::INDEX_IN_GROUP);
    [[maybe_unused]] const uint32_t root_x = get_arg_val<uint32_t>(rt::ROOT_X);
    [[maybe_unused]] const uint32_t root_y = get_arg_val<uint32_t>(rt::ROOT_Y);
    // Tensor column of the block's slot 0 on this core, where normalize_block starts (0 for a resident shard).
    [[maybe_unused]] const uint32_t stagger_col = get_arg_val<uint32_t>(rt::STAGGER_COL);
    // Columns of the block per moment hand-over of the compute kernel on this core (host knob, per core).
    [[maybe_unused]] const uint32_t moment_chunk_cols = get_arg_val<uint32_t>(rt::MOMENT_CHUNK_COLS);
    // Slots of this core's block: its tile columns, or (banked split) the row ranges it owns.
    const uint32_t num_slots = row_slots ? get_arg_val<uint32_t>(rt::NUM_SLOTS) : block_width_tiles;
    // Tile rows of the block's last slot (streamed two pass: what the core's rows leave for it).
    const uint32_t last_slot_rows = two_pass ? get_arg_val<uint32_t>(rt::LAST_SLOT_ROWS) : block_rows_tiles;
    [[maybe_unused]] const uint32_t output_addr =
        get_common_arg_val<uint32_t>(::aten_group_norm::engine::writer_common::OUTPUT_ADDR);

    Noc noc;
    [[maybe_unused]] Semaphore<> gathered(sem_gather);
    // The CB the result arrives on: tiles, or the rows of a ROW_MAJOR output.
    CircularBuffer output_tiles(output_row_major ? cb_output_sticks : cb_output_tiles);
    CircularBuffer handoff_out(cb_handoff_out);
    CircularBuffer bcast_in(cb_bcast_in);
    CircularBuffer gather(cb_gather);
    [[maybe_unused]] const uint32_t tile_bytes = output_tiles.get_tile_size();
    // Interleaved destination only; never used (and bound to no tensor) when the output is a resident shard.
    [[maybe_unused]] const auto output_accessor = TensorAccessor(output_args, output_addr);
    const uint32_t block_tiles = block_rows_tiles * (num_slots - 1) + last_slot_rows;
    // The root's scale / shift payload: [scale x block width][shift x block width] at the front of the nominal count.
    [[maybe_unused]] constexpr uint32_t payload_tiles = num_stats * block_width_tiles;

    // Rendezvous: one payload from the group root into cb_bcast_in. `payload_tiles` are valid; the push and
    // the pop are the nominal count.
    [[maybe_unused]] auto rendezvous = [&](uint32_t payload_tiles, uint32_t trailing_bytes) {
        if constexpr (is_root) {
            handoff_out.wait_front(handoff_tiles);
            bcast_in.reserve_back(handoff_tiles);
            const uint32_t src = handoff_out.get_read_ptr();
            const uint32_t dst = bcast_in.get_write_ptr();
            auto sender = mcast.sender(noc);
            for (uint32_t sent = 0; sent < payload_tiles; sent += mcast_send_tiles) {
                const uint32_t run =
                    (payload_tiles - sent < mcast_send_tiles) ? (payload_tiles - sent) : mcast_send_tiles;
                // `trailing_bytes` of the page behind the payload ride with its last run.
                const uint32_t trailing = (sent + run == payload_tiles) ? trailing_bytes : 0;
                sender.send(
                    src + sent * stat_tile_bytes, dst + sent * stat_tile_bytes, run * stat_tile_bytes + trailing);
            }
            bcast_in.push_back(handoff_tiles);
            handoff_out.pop_front(handoff_tiles);
        } else {
            bcast_in.reserve_back(handoff_tiles);  // the landing region is free before readiness is signalled
            auto receiver = mcast.receiver(noc);
            for (uint32_t run = 0; run < mcast_runs(payload_tiles); ++run) {
                receiver.receive();
            }
            bcast_in.push_back(handoff_tiles);
        }
    };

    // Compact statistics: one rendezvous of `operands` statistics (1: the pivot; num_stats: scale and shift, by way
    // of the compute kernel's solve). See the file header.
    [[maybe_unused]] auto rendezvous_packed = [&](uint32_t operands) {
        constexpr uint32_t packed_tiles = num_stats * solve_tiles;
        const uint32_t send_tiles = operands * solve_tiles;
        CircularBuffer landing(cb_packed_landing);
        const uint32_t landed = landing.get_write_ptr();  // never pushed: the same address on every core
        if constexpr (is_root) {
            CircularBuffer packed_in(cb_packed_in);
            CircularBuffer packed_out(cb_packed_out);
            packed_in.reserve_back(packed_tiles);
            uint32_t src = packed_in.get_write_ptr();
            for (uint32_t operand = 0; operand < operands; ++operand) {
                handoff_out.wait_front(handoff_tiles);
                copy_stat_rows<true>(handoff_out.get_read_ptr(), src + operand * solve_tiles * stat_tile_bytes);
                noc_async_read_barrier();
                handoff_out.pop_front(handoff_tiles);
            }
            const bool solved = operands == num_stats;
            if (solved) {
                packed_in.push_back(packed_tiles);
                packed_out.wait_front(packed_tiles);
                src = packed_out.get_read_ptr();
            }
            auto sender = mcast.sender(noc);
            for (uint32_t sent = 0; sent < send_tiles; sent += mcast_send_tiles) {
                const uint32_t run = (send_tiles - sent < mcast_send_tiles) ? (send_tiles - sent) : mcast_send_tiles;
                sender.send(src + sent * stat_tile_bytes, landed + sent * stat_tile_bytes, run * stat_tile_bytes);
            }
            if (solved) {
                packed_out.pop_front(packed_tiles);
            }
        } else {
            auto receiver = mcast.receiver(noc);
            for (uint32_t run = 0; run < mcast_runs(send_tiles); ++run) {
                receiver.receive();
            }
        }
        CircularBuffer shift_rows(cb_shift_rows);
        bcast_in.reserve_back(handoff_tiles);
        copy_stat_rows<false>(bcast_in.get_write_ptr(), landed);
        if (operands == num_stats) {
            shift_rows.reserve_back(handoff_tiles);
            copy_stat_rows<false>(shift_rows.get_write_ptr(), landed + solve_tiles * stat_tile_bytes);
        }
        noc_async_read_barrier();
        if constexpr (replicates_pivot) {
            if (operands == 1) {  // the pivot round
                replicate_row0(bcast_in.get_write_ptr(), block_width_tiles);
            }
        }
        bcast_in.push_back(handoff_tiles);
        if (operands == num_stats) {
            shift_rows.push_back(handoff_tiles);
        }
    };

    // Once per kernel (root): the SUM scaler of the column reductions. Built here because this kernel has
    // nothing to do until the compute kernel hands something over, while the reader is busy with the pivot
    // rows and the spread constants (the root's pivot reduce, which gates the group, needs all three).
    if constexpr (writer_builds_scaler) {
        DataflowBuffer scaler(cb_scaler);
        dataflow_kernel_lib::
            calculate_and_prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_COL>(
                scaler);
    }

    // Spread exchange, one round of `runs` runs: this root's partial rows to every root of its period, then the
    // rows of all of them to the compute kernel (see the file header).
    [[maybe_unused]] uint32_t spread_arrivals = 0;  // rows counted so far at this root (never reset)
    [[maybe_unused]] auto exchange_round = [&](uint32_t runs) {
        constexpr uint32_t SPREAD_RUNS_PER_BLOCK = 1 + num_stats;
        CircularBuffer spread_out(cb_spread_out);
        CircularBuffer spread_in(cb_spread_in);
        Semaphore<> spread_sem(sem_spread);
        const uint32_t peer_index = get_arg_val<uint32_t>(SPREAD_ARGS_BASE);
        spread_in.reserve_back(runs * spread_in_tiles_per_run);
        if (spread_arrivals == 0) {
            // Once: the rows of the last tile of every run that no peer writes (the ring is at its base).
            constexpr uint32_t used_rows = spread_peers - TILE_ROWS * (spread_in_tiles_per_run - 1);
            if constexpr (used_rows < TILE_ROWS) {
                for (uint32_t run = 0; run < SPREAD_RUNS_PER_BLOCK; ++run) {
                    zero_tile_rows_from<used_rows>(
                        noc, spread_in, ((run + 1) * spread_in_tiles_per_run - 1) * stat_tile_bytes);
                }
                noc.write_zeros_l1_barrier();
            }
        }
        const uint32_t landing = spread_in.get_write_ptr();  // the same address on every root of the period
        spread_out.wait_front(runs);
        const uint32_t src = spread_out.get_read_ptr();
        for (uint32_t run = 0; run < runs; ++run) {
            const uint32_t src_tile = src + run * stat_tile_bytes;
            const uint32_t dst_row = landing +
                                     (run * spread_in_tiles_per_run + peer_index / TILE_ROWS) * stat_tile_bytes +
                                     row_left_offset(peer_index % TILE_ROWS);
            for (uint32_t peer = 0; peer < spread_peers; ++peer) {
                const uint32_t peer_x = get_arg_val<uint32_t>(SPREAD_ARGS_BASE + 1 + 2 * peer);
                const uint32_t peer_y = get_arg_val<uint32_t>(SPREAD_ARGS_BASE + 2 + 2 * peer);
                noc_async_write(src_tile, get_noc_addr(peer_x, peer_y, dst_row), face_row_bytes);
                noc_async_write(
                    src_tile + FACE_ELEMS * stat_elem_bytes,
                    get_noc_addr(peer_x, peer_y, dst_row + FACE_ELEMS * stat_elem_bytes),
                    face_row_bytes);
            }
        }
        noc_async_write_barrier();  // the rows have landed before the arrivals are counted
        for (uint32_t peer = 0; peer < spread_peers; ++peer) {
            spread_sem.up(
                noc,
                get_arg_val<uint32_t>(SPREAD_ARGS_BASE + 1 + 2 * peer),
                get_arg_val<uint32_t>(SPREAD_ARGS_BASE + 2 + 2 * peer),
                1);
        }
        noc_async_atomic_barrier();
        spread_out.pop_front(runs);
        spread_arrivals += spread_peers;
        spread_sem.wait_min(spread_arrivals);
        spread_in.push_back(runs * spread_in_tiles_per_run);
    };

    // Destination of slot `slot` (holding tensor column `col` of the block) in the root's gather tiles: byte
    // offset of the left half of its row in the tile of statistic `stat`.
    [[maybe_unused]] auto gather_offset = [&](uint32_t stat, uint32_t slot, uint32_t col) {
        const uint32_t row = row_slots ? index_in_group + slot : index_in_group;
        const uint32_t gather_col = row_slots ? 0 : col;
        return ((stat * gather_tiles_per_col + row / TILE_ROWS) * gather_cols + gather_col) * stat_tile_bytes +
               row_left_offset(row % TILE_ROWS);
    };

    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        // ---------------- pivot ----------------
        if constexpr (spread_exchange) {
            exchange_round(1);
        }
        if constexpr (compact_stats) {
            rendezvous_packed(1);
        } else if constexpr (!solo_group) {
            rendezvous(block_width_tiles, pivot_flag_bytes);
        }

        // ---------------- combine: gather rows no core writes (root; fills the wait for the moments) -------
        if constexpr (is_root && !solo_group) {
            gather.reserve_back(gather_tiles);
            constexpr uint32_t used_rows = gather_rows - TILE_ROWS * (gather_tiles_per_col - 1);
            if constexpr (used_rows < TILE_ROWS) {
                for (uint32_t stat = 0; stat < num_stats; ++stat) {
                    for (uint32_t col = 0; col < gather_cols; ++col) {
                        const uint32_t tile =
                            ((stat * gather_tiles_per_col + gather_tiles_per_col - 1) * gather_cols + col) *
                            stat_tile_bytes;
                        zero_tile_rows_from<used_rows>(noc, gather, tile);
                    }
                }
                noc.write_zeros_l1_barrier();
            }
        }

        // ---------------- combine: scatter this core's moment rows to the root ----------------
        if constexpr (!solo_group) {
            const uint32_t gather_base = gather.get_write_ptr();  // the same address on the root
            uint32_t arrived = 0;                                 // hand-off tiles of the chunks walked so far
            // Compact statistics: one chunk, and a "column" of it is a group period (a group-space tile).
            const uint32_t moment_slots = compact_stats ? group_cols : num_slots;
            const uint32_t moment_step = compact_stats ? group_cols : moment_chunk_cols;
            for (uint32_t slot = 0; slot < moment_slots; slot += moment_step) {
                const uint32_t chunk_cols = (moment_slots - slot < moment_step) ? (moment_slots - slot) : moment_step;
                // Streamed two pass: every chunk (sub-block) is a hand-over of its own, of the nominal count.
                handoff_out.wait_front(two_pass ? handoff_tiles : arrived + num_stats * chunk_cols);
                const uint32_t src = handoff_out.get_read_ptr() + arrived * stat_tile_bytes;
                for (uint32_t stat = 0; stat < num_stats; ++stat) {
                    uint32_t col = (stagger_col + slot) % gather_cols;  // tensor column of the chunk's slot 0
                    for (uint32_t i = 0; i < chunk_cols; ++i) {
                        const uint32_t src_tile = src + (stat * chunk_cols + i) * stat_tile_bytes;
                        const uint32_t dst_row = gather_base + gather_offset(stat, slot + i, col);
                        noc_async_write(src_tile, get_noc_addr(root_x, root_y, dst_row), face_row_bytes);
                        noc_async_write(
                            src_tile + FACE_ELEMS * stat_elem_bytes,
                            get_noc_addr(root_x, root_y, dst_row + FACE_ELEMS * stat_elem_bytes),
                            face_row_bytes);
                        if (++col == gather_cols) {
                            col = 0;
                        }
                    }
                }
                if constexpr (two_pass) {
                    noc_async_write_barrier();  // the rows are on their way out of the pages the next sub-block takes
                    handoff_out.pop_front(handoff_tiles);
                } else {
                    arrived += num_stats * chunk_cols;
                }
            }
            noc_async_write_barrier();  // the rows have landed before the arrival is counted (BB-06)
            gathered.up(noc, root_x, root_y, 1);
            noc_async_atomic_barrier();
            if constexpr (!two_pass) {
                if constexpr (row_slots || compact_stats) {
                    // Fewer slots than the nominal count: the compute kernel pads the hand-over to it.
                    handoff_out.wait_front(handoff_tiles);
                }
                handoff_out.pop_front(handoff_tiles);
            }
        }

        // ---------------- combine: count arrivals, hand the gather to the solve (root) ----------------
        if constexpr (is_root && !solo_group) {
            gathered.wait(cores_per_sample);
            gathered.set(0);
            gather.push_back(gather_tiles);
        }

        // ---------------- scale / shift ----------------
        if constexpr (spread_exchange) {
            exchange_round(num_stats);
        }
        if constexpr (compact_stats) {
            rendezvous_packed(num_stats);
        } else if constexpr (!solo_group) {
            rendezvous(payload_tiles, 0);
        }

        // ---------------- store_block ----------------
        if constexpr (sticks_padded) {
            // Rows of whole tiles in the staging block -> the sticks of the output shard, inside L1.
            constexpr uint32_t padded_row_bytes = block_width_tiles * TILE_ROWS * in_elem_bytes;
            uint32_t shard = CircularBuffer(cb_output_shard).get_write_ptr() +
                             block_idx * block_rows_tiles * TILE_ROWS * shard_stick_bytes;
            // `stage_rows_tiles` tile rows per hand-over (the staging block holds that many).
            for (uint32_t row = 0; row < block_rows_tiles; row += stage_rows_tiles) {
                const uint32_t rows =
                    (block_rows_tiles - row < stage_rows_tiles) ? (block_rows_tiles - row) : stage_rows_tiles;
                const uint32_t stage_tiles = rows * block_width_tiles;
                output_tiles.wait_front(stage_tiles);
                const uint32_t staged = output_tiles.get_read_ptr();
                const uint32_t sticks = rows * TILE_ROWS;
                uint32_t in_flight = 0;
                for (uint32_t stick = 0; stick < sticks; ++stick) {
                    noc_async_read(
                        get_noc_addr(my_x[noc_index], my_y[noc_index], staged + stick * padded_row_bytes),
                        shard + stick * shard_stick_bytes,
                        shard_stick_bytes);
                    if (++in_flight == store_batch_tiles * TILE_ROWS) {
                        noc_async_read_barrier();
                        in_flight = 0;
                    }
                }
                noc_async_read_barrier();
                output_tiles.pop_front(stage_tiles);
                shard += sticks * shard_stick_bytes;
            }
        } else if constexpr (shard_resident) {
            output_tiles.wait_front(block_tiles);
            output_tiles.pop_front(block_tiles);
        } else {
            // Writes are issued one store batch at a time as the tiles arrive and stay in flight: the pages
            // are popped (handed back to the compute kernel) only when the output window is full, or at the
            // end of the block, behind one barrier.
            // The tiles arrive column by column from this core's stagger column on (normalize_block's order),
            // so that the cores of the grid write to different DRAM banks at any moment.
            uint32_t row = 0;
            uint32_t col = stagger_col;
            uint32_t in_flight = 0;  // tiles issued and not yet popped
            const uint32_t first_row = first_tile_row + block_idx * block_rows_tiles;
            const uint32_t ring_limit = get_local_cb_interface(cb_output_tiles).fifo_limit;
            const uint32_t ring_bytes = get_local_cb_interface(cb_output_tiles).fifo_size;
            // The in-flight run may straddle the end of the output ring (a window that does not divide the
            // block leaves the ring off its base for the next block of the core). The linear read below wraps
            // by hand, and the pop is split at the ring end: a CB pop wraps its pointer only when it lands
            // exactly on the end.
            auto retire_in_flight = [&]() {
                noc_async_write_barrier();
                const uint32_t to_ring_end = (ring_limit - output_tiles.get_read_ptr()) / tile_bytes;
                if (in_flight > to_ring_end) {
                    output_tiles.pop_front(to_ring_end);
                    in_flight -= to_ring_end;
                }
                output_tiles.pop_front(in_flight);
                in_flight = 0;
            };
            for (uint32_t done = 0; done < block_tiles; done += store_batch_tiles) {
                const uint32_t batch =
                    (block_tiles - done < store_batch_tiles) ? (block_tiles - done) : store_batch_tiles;
                if (in_flight + batch > output_window_tiles) {
                    retire_in_flight();
                }
                output_tiles.wait_front(in_flight + batch);
                uint32_t src = output_tiles.get_read_ptr() + in_flight * tile_bytes;
                for (uint32_t i = 0; i < batch; ++i) {
                    if (src >= ring_limit) {
                        src -= ring_bytes;
                    }
                    // `col` is the slot's tensor column, or (banked split) the slot itself: a row range.
                    const uint32_t page =
                        row_slots ? (first_row + col * block_rows_tiles + row) * tensor_cols_tiles + block_col_start
                                  : (first_row + row) * tensor_cols_tiles + block_col_start + col;
                    noc_async_write(src, output_accessor.get_noc_addr(page), tile_bytes);
                    src += tile_bytes;
                    if (++row == block_rows_tiles) {
                        row = 0;
                        if (++col == num_slots) {
                            col = 0;
                        }
                    }
                }
                in_flight += batch;
            }
            retire_in_flight();
        }
    }
    // Nothing this kernel issued is left in flight: reads, writes and atomics (BB-03).
    noc.async_full_barrier();
}
