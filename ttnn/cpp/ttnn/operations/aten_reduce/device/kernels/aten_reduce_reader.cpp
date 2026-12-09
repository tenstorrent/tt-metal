// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce reader (NCRISC, NoC0). Shared by both compile-time variants (last-dim keepdim, general dims).
//
// The stream (op_design.md, "general_dims_strided_stream"): an op's work is a list of OUTPUT TILES (OT, the
// output's tile pages in order), each made of one or more UNITS (an independent reduction producing one collapsed
// tile), each unit a REDUCTION STREAM of S tiles of x. A core owns a contiguous range of that concatenated stream:
// it starts at OT ot_start, unit u0 inside it, stream offset s0 inside that unit, and reads L tiles. The host
// describes the geometry (RT, identical on every core):
//   OT axes (outer -> inner, mixed radix over the output's tile grid; the last two are the output's tile rows and
//   tile cols): (extent, x tile-id stride). An OT's base tile id = sum(digit * stride).
//   Units of an OT: rows r < nr, cols c < nc (row-major), base + r * rs + c * cs. nr = rs ? min(32, OH - 32 * oht)
//   : 1, nc = cs ? min(32, OW - 32 * owt) : 1: a keepdim=False reduction moves one kept outer dim into the output
//   tile's rows (and, over both H and W, a second into its columns), one unit per output row / element.
//   Reduction axes (inner -> outer): (extent, x tile-id stride). The W axis (when W is reduced) is axis 0 and the
//   H axis (when H is reduced) is axis h_axis, never merged with another axis, so their digits find padded tiles.
// The last-dim keepdim variant is the special case: OT = tile row, one unit per OT, one reduction axis (Wt, 1).
//
// Block operations owned here (op_design.md, "Block schedule"):
//   stream_slice_block     this core's L stream tiles -> cb_input_tiles, in blocks of read_batch_tiles pages.
//                          Block k is tagged with transaction id (k mod depth) + 1, so `depth` blocks stay in
//                          flight; the oldest is retired with a per-id barrier and pushed (trid_double_issue
//                          catalog entry), so compute starts on the first block while the rest are still on the
//                          wire. Every push is the nominal block (the CB ring closes on an exact fifo_limit hit);
//                          the last block's unread slots are drained by compute.
//   mask_partial_block     (masked_partial_tiles, non-aligned x along a REDUCED dim only, CT-gated) after the block
//                          holding a padded tile has landed (its trid barrier) and before its push, overwrite the
//                          padding with the op's identity by SELECTION (aten_reduce_tile_mask.hpp; never a
//                          multiply, so the NaN the padding may hold cannot leak): columns [W mod 32, 32) of a tile
//                          at the last W tile (W reduced), rows [H mod 32, 32) of a tile at the last H tile (H
//                          reduced). The NoC zero reads are tagged with the block's own trid. Padding along a KEPT
//                          dim is never read into another element; the writer zeroes it in the output.
//   face_sparse_read       (Refinement 6, last-dim variant, CT face_sparse: x's H mod 32 in [1, 16]) on each
//                          image's last tile row, read only faces 0 / 1 of every tile (the first half page): rows
//                          16-31 are tile padding. RowCursor<true>::read_bytes(); the slot's faces 2 / 3 keep stale
//                          bytes, which reach only result rows the writer zeroes (zero_h_pad_block).
//   row_packed_read        (Refinement 8, general-dims selections, CT row_packed: x's H is 1, the stream is x's W
//                          alone, 4-byte elements) every stream tile holds ONE valid row (row 0: 64 B in face 0 + 64 B
//                          in face 1), so read only those two 64-B face rows (1/32 of the page) and PACK them: the
//                          rows of up to 32 consecutive stream tiles of one unit go to rows 0..31 of ONE cb_input_tiles
//                          page (stream tile r of the block -> row r), one transaction id and one push per packed
//                          page. A block ends at 32 rows, at the end of a unit or of the core's range; compute counts
//                          the same blocks (ceil(len / 32) per unit) and masks a short block's missing rows.
//                          CT landing_slots > 0: one 1088-B DRAM read per tile into a landing sub-block, then two
//                          local NoC copies per row into the packed page (see the loop).
//   (fill_scaler_once runs on the writer: see aten_reduce_writer.cpp.)
//   gather_partials_block  root only (G >= 2): reserve the gather pages (R4 index ops: cb_gathered_indices too, one
//                          index tile per member beside its key tile), wait until every member's partial has
//                          landed (GATHER_SIGNAL_COUNTER: semaphore >= gather_count, then publish them all;
//                          GATHER_SIGNAL_FLAGS: publish each slot as its contributor's own flag semaphore is set, in
//                          member order). Members move the data; the root's reader owns the credit.
//
// Raw dataflow (no helper): there is no DRAM tile-stream reader helper in kernel_lib and no many-to-one gather pipe
// (op_design.md, "Helpers considered and rejected"); TensorAccessor is the standard mechanism. The transaction-id tag
// and per-id barrier come from dataflow_kernel_lib (set_read_trid / async_read_barrier_with_trid).

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_tile_mask.hpp"

namespace {

constexpr uint32_t MAX_AXES = aten_reduce::MAX_STREAM_AXES;
constexpr uint32_t GATHER_SIGNAL_FLAGS = aten_reduce::gather_signal::FLAGS;
constexpr uint8_t MASK_COLS = 1;
constexpr uint8_t MASK_ROWS = 2;

// General-stream face_sparse_read (Perf 1, CT fs_kind / fs_axis; aten_reduce_program_descriptor FACE_SPARSE_*): where
// x's H tile digit of the current stream tile lives. On x's last H tile (digit == extent - 1; the host enables it only
// when H mod 32 is in [1, 16]) rows 16-31 (faces 2 / 3, the page's second half) are tile padding: read the first half
// page only. Faces 2 / 3 of the slot keep stale bytes: H kept, they feed only result rows / lanes >= 16 >= the valid
// ones, which the writer never copies (assembled placements) or zeroes (DIRECT: zero_output_padding, on a root's
// combined tile too); H reduced, rows [H mod 32, 32) are overwritten with the identity (sums: mask_tile_rows, all of
// faces 2 / 3; selections and folds: compute's select mask), exactly as the NaN-poisoned DRAM padding is.
// The read size is set where the H digit moves (once per OT when H is kept, in advance() when reduced), not compared
// per tile: measured, a per-tile compare lengthened the issue loop enough to delay compute's first tile.
constexpr uint32_t FACE_SPARSE_OFF = aten_reduce::face_sparse::OFF;
constexpr uint32_t FACE_SPARSE_OT = aten_reduce::face_sparse::OT;    // H kept: OT axis n_ot - fs_axis
constexpr uint32_t FACE_SPARSE_RED = aten_reduce::face_sparse::RED;  // H reduced: reduction axis fs_axis

// Mixed-radix cursor over a core's range of the stream (see the file head). Reads its geometry from RT args.
template <uint32_t fs_kind, uint32_t fs_axis>
struct StreamCursor {
    uint32_t n_ot;
    uint32_t ot_ext[MAX_AXES];
    uint32_t ot_stride[MAX_AXES];
    uint32_t ot_digit[MAX_AXES];
    uint32_t out_h, out_w, rs, cs;
    uint32_t nr, nc, r, c;
    uint32_t unit_base;  // x tile id of the current unit's stream origin
    uint32_t n_red;
    uint32_t red_ext[MAX_AXES];
    uint32_t red_stride[MAX_AXES];
    uint32_t red_digit[MAX_AXES];
    uint32_t red_off;                      // x tile-id offset of the current stream tile from unit_base
    uint32_t ot_base;                      // x tile id of the current OT's origin
    [[maybe_unused]] uint32_t full_bytes;  // face_sparse_read: x's page size
    [[maybe_unused]] uint32_t read_size;   // face_sparse_read: the current tile's read size

    // The current OT's origin and unit counts, from its digits (the last two OT axes are its tile row / col).
    void ot_changed() {
        ot_base = 0;
        for (uint32_t i = 0; i < n_ot; ++i) {
            ot_base += ot_digit[i] * ot_stride[i];
        }
        const uint32_t oht = ot_digit[n_ot - 2];
        const uint32_t owt = ot_digit[n_ot - 1];
        nr = rs ? (out_h - 32 * oht < 32 ? out_h - 32 * oht : 32) : 1;
        nc = cs ? (out_w - 32 * owt < 32 ? out_w - 32 * owt : 32) : 1;
        if constexpr (fs_kind == FACE_SPARSE_OT) {
            read_size = ot_digit[n_ot - fs_axis] == ot_ext[n_ot - fs_axis] - 1 ? full_bytes / 2 : full_bytes;
        }
    }
    void unit_changed() { unit_base = ot_base + r * rs + c * cs; }

    void init(
        uint32_t arg,
        uint32_t ot_start,
        uint32_t u0,
        uint32_t s0,
        uint32_t /*stream_tiles*/,
        uint32_t /*rot*/,
        uint32_t page_bytes) {
        full_bytes = page_bytes;
        n_ot = get_common_arg_val<uint32_t>(arg++);
        for (uint32_t i = 0; i < n_ot; ++i) {
            ot_ext[i] = get_common_arg_val<uint32_t>(arg++);
            ot_stride[i] = get_common_arg_val<uint32_t>(arg++);
        }
        out_h = get_common_arg_val<uint32_t>(arg++);
        out_w = get_common_arg_val<uint32_t>(arg++);
        rs = get_common_arg_val<uint32_t>(arg++);
        cs = get_common_arg_val<uint32_t>(arg++);
        n_red = get_common_arg_val<uint32_t>(arg++);
        for (uint32_t i = 0; i < n_red; ++i) {
            red_ext[i] = get_common_arg_val<uint32_t>(arg++);
            red_stride[i] = get_common_arg_val<uint32_t>(arg++);
        }
        for (uint32_t i = n_ot; i-- > 0;) {
            ot_digit[i] = ot_start % ot_ext[i];
            ot_start /= ot_ext[i];
        }
        ot_changed();
        r = u0 / nc;
        c = u0 % nc;
        unit_changed();
        red_off = 0;
        for (uint32_t i = 0; i < n_red; ++i) {
            red_digit[i] = s0 % red_ext[i];
            s0 /= red_ext[i];
            red_off += red_digit[i] * red_stride[i];
        }
        if constexpr (fs_kind == FACE_SPARSE_RED) {
            read_size = red_digit[fs_axis] == red_ext[fs_axis] - 1 ? full_bytes / 2 : full_bytes;
        }
    }

    uint32_t page() const { return unit_base + red_off; }
    template <uint32_t page_bytes>
    uint32_t read_bytes() const {
        if constexpr (fs_kind != FACE_SPARSE_OFF) {
            return read_size;
        }
        return page_bytes;
    }
    // After advance(): the cursor sits on a unit's first stream tile (every reduction digit back at 0).
    bool unit_start() const { return red_off == 0; }

    // Which padding the current tile carries along a reduced dim (CT-gated by the caller).
    template <uint32_t mask_w_cols, uint32_t mask_h_rows, uint32_t h_axis>
    uint8_t mask_flags() const {
        uint8_t f = 0;
        if constexpr (mask_w_cols != 0) {
            f |= (red_digit[0] == red_ext[0] - 1) ? MASK_COLS : 0;
        }
        if constexpr (mask_h_rows != 0) {
            f |= (red_digit[h_axis] == red_ext[h_axis] - 1) ? MASK_ROWS : 0;
        }
        return f;
    }

    void advance() {
        for (uint32_t i = 0; i < n_red; ++i) {
            if (++red_digit[i] < red_ext[i]) {
                red_off += red_stride[i];
                if constexpr (fs_kind == FACE_SPARSE_RED) {
                    if (i == fs_axis) {
                        read_size = red_digit[i] == red_ext[i] - 1 ? full_bytes / 2 : full_bytes;
                    }
                }
                return;
            }
            red_digit[i] = 0;
            red_off -= (red_ext[i] - 1) * red_stride[i];
            if constexpr (fs_kind == FACE_SPARSE_RED) {
                if (i == fs_axis) {
                    read_size = red_ext[i] == 1 ? full_bytes / 2 : full_bytes;  // digit 0 is the last iff Ht == 1
                }
            }
        }
        // Unit done (red_off is back to 0): next unit, next OT.
        if (++c == nc) {
            c = 0;
            if (++r == nr) {
                r = 0;
                for (uint32_t i = n_ot; i-- > 0;) {
                    if (++ot_digit[i] < ot_ext[i]) {
                        break;
                    }
                    ot_digit[i] = 0;
                }
                ot_changed();
            }
        }
        unit_changed();
    }
};

// The last-dim keepdim variant's cursor (CT-selected): an output tile is a tile row (page row * Wt) with one unit,
// its one reduction axis (Wt, 1). The core's slice is a rectangle: rows from ot_start, W tiles [s0, s0 + core_w).
// Same interface and the same tile order as StreamCursor on that geometry, with the Phase 0 / R1 per-tile
// arithmetic (one compare, one add): measured, the general cursor's per-tile carry and init divisions cost the
// row-split perf shapes 4-16% of device time.
// bank_stagger (Refinement 3, RT `rot`): each row's slice is walked from W tile `rot` and wraps, so cores whose
// slices start on the same DRAM bank (e.g. 16-tile slices on 8 banks) do not all hit it first; rot = 0 is the
// plain walk. The fold order inside the slice rotates with it (a float32 sum in a different order).
// face_sparse_read (Refinement 6, CT `face_sparse`): see read_bytes(); false compiles the Phase 0 / R3 cursor.
template <bool face_sparse>
struct RowCursor {
    uint32_t row_page;  // page of the current row's first W tile of this slice
    uint32_t w;         // W tile inside the slice
    uint32_t walked;    // tiles of the current row walked so far
    uint32_t core_w;    // the slice's W tiles per row
    uint32_t w_tiles;   // Wt: page stride between tile rows
    uint32_t w_last;    // the slice index of tile Wt - 1 (masked), or core_w when the slice does not hold it
    // face_sparse_read: Ht (x's tile rows per image) and the current row's tile row inside its image
    [[maybe_unused]] uint32_t h_tiles;
    [[maybe_unused]] uint32_t row_in_image;

    void init(
        uint32_t arg,
        uint32_t ot_start,
        uint32_t /*u0*/,
        uint32_t s0,
        uint32_t stream_tiles,
        uint32_t rot,
        uint32_t /*page_bytes*/) {
        const uint32_t n_ot = get_common_arg_val<uint32_t>(arg);
        w_tiles = get_common_arg_val<uint32_t>(arg + 1 + 2 * n_ot + 4 + 1);  // red axis 0's extent
        core_w = stream_tiles < w_tiles - s0 ? stream_tiles : w_tiles - s0;
        row_page = ot_start * w_tiles + s0;
        w = rot;  // < core_w (host)
        walked = 0;
        w_last = w_tiles - 1 - s0 < core_w ? w_tiles - 1 - s0 : core_w;
        if constexpr (face_sparse) {
            h_tiles =
                get_common_arg_val<uint32_t>(arg + 1 + 2 * (n_ot - 2));  // OT axis n_ot - 2: the output's (x's) Ht
            row_in_image = ot_start % h_tiles;
        }
    }
    uint32_t page() const { return row_page + w; }
    // The bytes to read of the current tile. face_sparse_read: x's H mod 32 is in [1, 16], so on each image's last
    // tile row rows [16, 32) of the tile (faces 2 / 3, the page's second half) are tile padding: read faces 0 / 1
    // only. Faces 2 / 3 of the CB slot keep stale bytes; they feed only rows 16-31 of the row results (a row sum
    // never crosses rows), which the writer zeroes (zero_h_pad_block, rows [H mod 32, 32)) and finish_row_sums /
    // the pack mask clear in columns 1-31.
    template <uint32_t page_bytes>
    uint32_t read_bytes() const {
        if constexpr (face_sparse) {
            return row_in_image == h_tiles - 1 ? page_bytes / 2 : page_bytes;
        }
        return page_bytes;
    }
    // After advance(): the cursor sits on a row's first slice tile (a new unit).
    bool unit_start() const { return walked == 0; }
    template <uint32_t mask_w_cols, uint32_t mask_h_rows, uint32_t h_axis>
    uint8_t mask_flags() const {
        static_assert(mask_h_rows == 0, "the last-dim variant reduces W only");
        return (mask_w_cols != 0 && w == w_last) ? MASK_COLS : 0;
    }
    void advance() {
        if (++w == core_w) {
            w = 0;
        }
        if (++walked == core_w) {  // the row is done; w is back at rot
            walked = 0;
            row_page += w_tiles;
            if constexpr (face_sparse) {
                if (++row_in_image == h_tiles) {
                    row_in_image = 0;
                }
            }
        }
    }
};

}  // namespace

void kernel_main() {
    using namespace aten_reduce;
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(reader_ct::CB_INPUT_TILES);
    constexpr uint32_t cb_gathered_partials = get_compile_time_arg_val(reader_ct::CB_GATHERED_PARTIALS);
    constexpr uint32_t read_batch_tiles = get_compile_time_arg_val(reader_ct::READ_BATCH_TILES);
    constexpr uint32_t input_buffer_depth = get_compile_time_arg_val(reader_ct::INPUT_BUFFER_DEPTH);
    constexpr uint32_t cores_per_row = get_compile_time_arg_val(reader_ct::CORES_PER_ROW);  // G
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(reader_ct::SEM_GATHER_ID);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(reader_ct::X_PAGE_BYTES);
    constexpr uint32_t mask_w_cols = get_compile_time_arg_val(reader_ct::MASK_W_COLS);  // W mod 32 if reduced, else 0
    constexpr uint32_t mask_h_rows = get_compile_time_arg_val(reader_ct::MASK_H_ROWS);  // H mod 32 if reduced, else 0
    constexpr uint32_t h_axis = get_compile_time_arg_val(reader_ct::H_AXIS);
    constexpr uint32_t identity_bits = get_compile_time_arg_val(reader_ct::IDENTITY_BITS);
    constexpr uint32_t row_cursor = get_compile_time_arg_val(reader_ct::ROW_CURSOR);  // 1: the RowCursor
    constexpr uint32_t gather_signal = get_compile_time_arg_val(reader_ct::GATHER_SIGNAL);
    constexpr uint32_t sem_flag_base = get_compile_time_arg_val(reader_ct::SEM_FLAG_BASE);
    constexpr uint32_t cb_gathered_indices = get_compile_time_arg_val(reader_ct::CB_GATHERED_INDICES);
    constexpr uint32_t with_indices = get_compile_time_arg_val(reader_ct::WITH_INDICES);
    constexpr bool face_sparse = get_compile_time_arg_val(reader_ct::FACE_SPARSE) != 0;
    constexpr bool row_packed = get_compile_time_arg_val(reader_ct::ROW_PACKED) != 0;
    constexpr uint32_t cb_row_landing = get_compile_time_arg_val(reader_ct::CB_ROW_LANDING);
    constexpr uint32_t landing_slots = get_compile_time_arg_val(reader_ct::LANDING_SLOTS);
    constexpr uint32_t landing_rows = get_compile_time_arg_val(reader_ct::LANDING_ROWS);
    constexpr uint32_t fs_kind = get_compile_time_arg_val(reader_ct::FS_KIND);
    constexpr uint32_t fs_axis = get_compile_time_arg_val(reader_ct::FS_AXIS);
    constexpr uint32_t sum_per_page = get_compile_time_arg_val(reader_ct::SUM_PER_PAGE);
    constexpr auto x_args = TensorAccessorArgs<reader_ct::COUNT>();
    using Cursor = std::conditional_t<row_cursor != 0, RowCursor<face_sparse>, StreamCursor<fs_kind, fs_axis>>;
    static_assert(!face_sparse || row_cursor != 0, "CT face_sparse is the RowCursor's (StreamCursor: fs_kind)");
    static_assert(input_buffer_depth >= 1 && input_buffer_depth <= NOC_MAX_TRANSACTION_ID, "one trid per block");
    constexpr bool masking = mask_w_cols != 0 || mask_h_rows != 0;
    static_assert(!row_packed || (!masking && read_batch_tiles == 1), "row_packed_read: one packed page per block");

    const uint32_t x_addr = get_common_arg_val<uint32_t>(reader_common::X_ADDR);
    const uint32_t ot_start = get_arg_val<uint32_t>(reader_rt::OT_START);
    const uint32_t u0 = get_arg_val<uint32_t>(reader_rt::U0);
    const uint32_t s0 = get_arg_val<uint32_t>(reader_rt::S0);
    const uint32_t stream_tiles = get_arg_val<uint32_t>(reader_rt::STREAM_TILES);  // L
    const uint32_t is_root = get_arg_val<uint32_t>(reader_rt::IS_ROOT);
    const uint32_t gather_pages = get_arg_val<uint32_t>(reader_rt::GATHER_PAGES);    // pages the root publishes
    const uint32_t gather_count = get_arg_val<uint32_t>(reader_rt::GATHER_COUNT);    // increments the root waits for
    const uint32_t read_rotation = get_arg_val<uint32_t>(reader_rt::READ_ROTATION);  // RowCursor bank_stagger start
    constexpr uint32_t geometry_arg = reader_common::GEOMETRY;                       // common args

    // ---- stream_slice_block ----
    // Zones (perf_instrumentation.hpp, permanent): reader_stream = the whole x stream (issue, barriers, masking,
    // pushes, and the cb_reserve_back back-pressure from compute: occupancy); reader_gather_wait = the root waiting
    // for its group's partials (flag / counter semaphores).
    {
        MaybeDeviceZoneScope("reader_stream");
        constexpr uint32_t block_bytes = read_batch_tiles * x_page_bytes;
        const auto x = TensorAccessor(x_args, x_addr, x_page_bytes);
        Noc noc;
        Cursor cursor;
        cursor.init(geometry_arg, ot_start, u0, s0, stream_tiles, read_rotation, x_page_bytes);
        uint32_t num_blocks = (stream_tiles + read_batch_tiles - 1) / read_batch_tiles;  // row_packed: counted
        // The CB starts at its base every launch and every push is one nominal block, so block k lands in ring
        // slot k mod depth (capacity == depth * read_batch_tiles pages).
        const uint32_t ring_base = get_write_ptr(cb_input_tiles);
        // mask_partial_block: the padding each in-flight page carries, recorded at issue, applied at retire. Since Perf
        // 1 only the parked SFPU row-split fold (SLICE_FOLD "sfpu") gets mask CT args here: every other path masks a
        // sum's padding in compute (aten_reduce_sum::mask_padding_body), as the selections and folds always have.
        [[maybe_unused]] uint8_t pending_mask[masking ? input_buffer_depth * read_batch_tiles : 1];

        // Retire block b (oldest in flight, slot b mod depth): wait for its pages, mask padded tiles
        // (mask_partial_block), publish. Every push is the nominal block (pad slots unread).
        auto retire = [&](uint32_t b) {
            const uint32_t slot = b % input_buffer_depth;
            const uint32_t trid = slot + 1;
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
            if constexpr (masking) {
                bool masked = false;
                for (uint32_t j = 0; j < read_batch_tiles; ++j) {
                    const uint8_t f = pending_mask[slot * read_batch_tiles + j];
                    if (f == 0) {
                        continue;
                    }
                    if (!masked) {
                        dataflow_kernel_lib::set_read_trid(noc, trid);  // the NoC zero reads join this block's id
                        masked = true;
                    }
                    const uint32_t tile_addr = ring_base + slot * block_bytes + j * x_page_bytes;
                    if constexpr (mask_w_cols != 0) {
                        if (f & MASK_COLS) {
                            aten_reduce_tile::mask_tile_columns<x_page_bytes, mask_w_cols, identity_bits>(tile_addr);
                        }
                    }
                    if constexpr (mask_h_rows != 0) {
                        if (f & MASK_ROWS) {
                            aten_reduce_tile::mask_tile_rows<x_page_bytes, mask_h_rows, identity_bits>(tile_addr);
                        }
                    }
                }
                if (masked) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                }
            }
            cb_push_back(cb_input_tiles, read_batch_tiles);
        };

        uint32_t remaining = stream_tiles;
        if constexpr (row_packed) {
            // row_packed_read: block k is ONE packed page holding row 0 of up to 32 stream tiles of one unit.
            constexpr uint32_t face_bytes = x_page_bytes / 4;
            constexpr uint32_t row_bytes = face_bytes / aten_reduce_tile::FACE_DIM;  // one face row
            constexpr uint32_t rows_per_page = aten_reduce_tile::TILE_DIM;
            // direct path: the packed row's L1 offset must match the source's 64-B DRAM alignment (source offsets
            // 0 / face_bytes), so 4-byte elements only. Landing path (Perf 1): the DRAM read lands at a 64-B-aligned
            // slot (land_stride) and only local L1 -> L1 copies (16-B alignment) touch the packed rows, so a 2-byte
            // (bf16, 32-B row) x is legal there.
            static_assert(
                !row_packed || landing_slots > 0 || row_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0,
                "row_packed_read direct: 4-byte elements");
            static_assert(
                !row_packed ||
                    (row_bytes % NOC_L1_WRITE_ALIGNMENT_BYTES == 0 && face_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0),
                "row_packed_read landing: 16-B rows, 64-B faces");
            // row r of the packed page: face (r / 16) * 2 (+1 for columns 16-31), face row r % 16
            auto packed_row = [&](uint32_t l1_page, uint32_t r) {
                return l1_page + (r / aten_reduce_tile::FACE_DIM) * 2 * face_bytes +
                       (r % aten_reduce_tile::FACE_DIM) * row_bytes;
            };
            // Claim block k's page slot (retire the block that held it) and tag its reads with the slot's id.
            auto open_page = [&](uint32_t k) {
                const uint32_t slot = k % input_buffer_depth;
                if (k >= input_buffer_depth) {
                    retire(k - input_buffer_depth);  // same id, same slot as block k
                }
                const uint32_t in_flight = (k < input_buffer_depth - 1) ? k : input_buffer_depth - 1;
                cb_reserve_back(cb_input_tiles, in_flight + 1);  // this block's slot is free
                dataflow_kernel_lib::set_read_trid(noc, slot + 1);
                return ring_base + slot * x_page_bytes;
            };
            uint32_t k = 0;
            if constexpr (landing_slots == 0) {
                // direct: two 64-B DRAM reads per stream tile, straight into the packed page
                while (remaining > 0) {
                    const uint32_t l1_page = open_page(k);
                    uint32_t r = 0;
                    do {
                        const uint64_t src = x.get_noc_addr(cursor.page());
                        const uint32_t dst = packed_row(l1_page, r);
                        noc_async_read<row_bytes>(src, dst, row_bytes);                            // columns 0-15
                        noc_async_read<row_bytes>(src + face_bytes, dst + face_bytes, row_bytes);  // columns 16-31
                        cursor.advance();
                        --remaining;
                    } while (++r < rows_per_page && remaining > 0 && !cursor.unit_start());
                    ++k;
                }
            } else {
                // landing (ROW_PACKED_LANDING_ROWS / _SLOTS): ONE DRAM read per stream tile, bytes [0, face + row) of
                // its page (row 0's two face rows and the 15 face-0 rows between them: one request instead of two;
                // the DRAM controllers' small-request rate binds this read), into a landing sub-block of up to
                // landing_rows slots (its own transaction id; landing_slots sub-blocks in flight). As each sub-block
                // lands (in issue order), two local 64-B NoC WRITES per row move row 0 into its packed page rows (the
                // write command buffer: not queued behind the read buffer's backpressured DRAM requests), and its
                // landing slot is refilled once the writes have left it. A page is published (write barrier, push)
                // after its last sub-block's copies; one page is filled at a time.
                constexpr uint32_t land_bytes = face_bytes + row_bytes;  // the read: [0, face + row) of the page
                // slot stride: the span rounded up to the DRAM read alignment (f32 1088 -> 1088, bf16 544 -> 576), so
                // every landing slot starts 64-B aligned like its source page
                constexpr uint32_t land_stride = (land_bytes + NOC_DRAM_READ_ALIGNMENT_BYTES - 1) /
                                                 NOC_DRAM_READ_ALIGNMENT_BYTES * NOC_DRAM_READ_ALIGNMENT_BYTES;
                constexpr uint32_t sub_bytes = landing_rows * land_stride;
                constexpr uint32_t slots = landing_slots > 0 ? landing_slots : 1;  // (compiled when 0 too)
                static_assert(slots <= NOC_MAX_TRANSACTION_ID, "one transaction id per landing sub-block");
                const uint32_t land_base = get_write_ptr(cb_row_landing);  // reader-private, never pushed
                uint8_t sub_rows[slots];                                   // rows of the sub-block in each landing slot
                uint8_t sub_row0[slots];                                   // its first row in its packed page
                bool sub_ends[slots];                                      // it completes its packed page
                uint32_t page_rows = 0;  // issue side: rows of the current packed page so far
                auto issue_sub = [&](uint32_t sb) {
                    const uint32_t slot = sb % slots;
                    dataflow_kernel_lib::set_read_trid(noc, slot + 1);
                    const uint32_t land = land_base + slot * sub_bytes;
                    sub_row0[slot] = page_rows;
                    uint32_t n = 0;
                    bool ends;
                    do {
                        noc_async_read<land_bytes>(x.get_noc_addr(cursor.page()), land + n * land_stride, land_bytes);
                        cursor.advance();
                        --remaining;
                        ++n;
                        ends = ++page_rows == rows_per_page || remaining == 0 || cursor.unit_start();
                    } while (n < landing_rows && !ends);
                    sub_rows[slot] = n;
                    sub_ends[slot] = ends;
                    if (ends) {
                        page_rows = 0;
                    }
                };
                uint32_t issued = 0;
                while (issued < slots && remaining > 0) {
                    issue_sub(issued++);
                }
                const uint64_t local_noc = get_noc_addr(land_base) - land_base;  // this core's L1 over the NoC
                for (uint32_t sb = 0; sb < issued; ++sb) {
                    const uint32_t slot = sb % slots;
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, slot + 1);  // sub-block sb landed
                    if (sub_row0[slot] == 0) {
                        cb_reserve_back(cb_input_tiles, 1);  // a new packed page
                    }
                    const uint32_t l1_page = ring_base + (k % input_buffer_depth) * x_page_bytes;
                    const uint32_t land = land_base + slot * sub_bytes;
                    noc_async_write_one_packet_set_state(local_noc + l1_page, row_bytes);
                    for (uint32_t r = 0; r < sub_rows[slot]; ++r) {
                        const uint32_t dst = packed_row(l1_page, sub_row0[slot] + r);
                        noc_async_write_one_packet_with_state(land + r * land_stride, dst);
                        noc_async_write_one_packet_with_state(land + r * land_stride + face_bytes, dst + face_bytes);
                    }
                    if (sub_ends[slot]) {
                        noc_async_write_barrier();  // the page's rows have landed
                        cb_push_back(cb_input_tiles, 1);
                        ++k;
                    }
                    if (remaining > 0) {
                        noc_async_writes_flushed();  // the copies have left this landing slot
                        issue_sub(issued++);
                    }
                }
            }
            num_blocks = k;
        }
        // Early retire (Perf 1): `retired` = blocks published so far, always the oldest first (the CB ring order is the
        // issue order). Block k's slot is free once block k - depth is retired (forced, blocking); between issues every
        // oldest block whose transaction id reports no outstanding read is retired right away (a non-blocking NIU
        // status read), so compute starts on the first landed block while the rest are still being issued, instead of
        // after the whole issue loop (~1450 cycles of address generation for ~12 general-stream tiles). Measured (BH
        // p150b, perf_experiments/reader_early_retire): (4,33,1000) mean keepdim=False 6583 -> 6287 ns, flat elsewhere.
        uint32_t retired = 0;
        for (uint32_t k = 0; k < (row_packed ? 0 : num_blocks); ++k) {
            const uint32_t slot = k % input_buffer_depth;
            const uint32_t trid = slot + 1;
            if (k - retired >= input_buffer_depth) {
                retire(retired++);  // == k - depth: same id, same slot as block k
            }
            const uint32_t in_flight = k - retired;                               // issued, not yet published (< depth)
            cb_reserve_back(cb_input_tiles, (in_flight + 1) * read_batch_tiles);  // this block's slot is free
            dataflow_kernel_lib::set_read_trid(noc, trid);
            const uint32_t l1_block = ring_base + slot * block_bytes;
            const uint32_t n = remaining < read_batch_tiles ? remaining : read_batch_tiles;
            for (uint32_t j = 0; j < n; ++j) {
                if constexpr (masking) {
                    pending_mask[slot * read_batch_tiles + j] =
                        cursor.template mask_flags<mask_w_cols, mask_h_rows, h_axis>();
                }
                noc_async_read(
                    x.get_noc_addr(cursor.page()),
                    l1_block + j * x_page_bytes,
                    cursor.template read_bytes<x_page_bytes>());
                cursor.advance();
            }
            if constexpr (masking) {
                for (uint32_t j = n; j < read_batch_tiles; ++j) {
                    pending_mask[slot * read_batch_tiles + j] = 0;  // unread pad slot
                }
            }
            remaining -= n;
            // only blocks older than the one just issued: its read command was accepted before this point, so a zero
            // outstanding count for an older id means that block has landed
            while (retired < k && noc.is_read_trid_flushed(retired % input_buffer_depth + 1)) {
                retire(retired++);
            }
        }
        // Drain, in issue order: every block not yet published (row_packed direct path: its last min(num_blocks,
        // depth) blocks; row_packed landing: already published).
        if (row_packed) {
            retired = (landing_slots > 0) ? num_blocks
                                          : (num_blocks > input_buffer_depth ? num_blocks - input_buffer_depth : 0);
        }
        while (retired < num_blocks) {
            retire(retired++);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
    }

    // ---- gather_partials_block (root of a group, G >= 2) ----
    if constexpr (cores_per_row > 1) {
        if (is_root) {
            MaybeDeviceZoneScope("reader_gather_wait");
            if constexpr (sum_per_page > 1) {
                // Perf 1, compacted sum / mean partials: gather page t holds members [tP, tP + P) (the writer's
                // send_partial); publish it once all its members have landed (flags), or every page after the count.
                constexpr uint32_t P = sum_per_page;
                const uint32_t pages = (gather_count + P - 1) / P;
                cb_reserve_back(cb_gathered_partials, pages);
                if constexpr (gather_signal == GATHER_SIGNAL_FLAGS) {
                    for (uint32_t t = 0; t < pages; ++t) {
                        const uint32_t end = (t + 1) * P < gather_count ? (t + 1) * P : gather_count;
                        for (uint32_t k = t * P; k < end; ++k) {
                            Semaphore<>(sem_flag_base + k).wait_min(1);
                        }
                        cb_push_back(cb_gathered_partials, 1);
                    }
                } else {
                    Semaphore<> gathered(sem_gather_id);
                    gathered.wait_min(gather_count);
                    cb_push_back(cb_gathered_partials, pages);
                }
                return;
            }
            cb_reserve_back(cb_gathered_partials, gather_pages);
            if constexpr (gather_signal == GATHER_SIGNAL_FLAGS) {
                // One flag per contributor, written after its payload on the same NoC / VC. Publish each slot as
                // its flag lands (member order), so compute folds the early members while later ones are in flight.
                for (uint32_t k = 0; k < gather_count; ++k) {
                    Semaphore<>(sem_flag_base + k).wait_min(1);
                    cb_push_back(cb_gathered_partials, 1);
                }
            } else {
                if constexpr (with_indices != 0) {
                    cb_reserve_back(cb_gathered_indices, gather_pages);  // a member's index tile, beside its keys
                }
                Semaphore<> gathered(sem_gather_id);
                gathered.wait_min(gather_count);  // one increment per member, after its data landed
                cb_push_back(cb_gathered_partials, gather_pages);
                if constexpr (with_indices != 0) {
                    cb_push_back(cb_gathered_indices, gather_pages);
                }
            }
        }
    }
}
