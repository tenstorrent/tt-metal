// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce writer (BRISC, NoC1). Two compile-time variants (CT arg general_dims): last-dim keepdim (the block
// operations below) and general dims (GENERAL DIMS further down).
//
// Block operations owned here (op_design.md, "Block schedule"):
//   fill_scaler_once    1 bf16 scaler tile -> cb_reduce_scaler (the reduce helper waits on it), first thing.
//                       DEVIATION: the design puts it on the reader. On Blackhole the helper's zero fill ends in
//                       write_zeros_l1_barrier() == noc_async_read_barrier() on the calling RISC's NoC, which drains
//                       the reader's in-flight x reads: measured 1705 cycles there (vs 414 alone), holding compute's
//                       start until the whole slice had landed. The writer is idle at kernel start and has no reads
//                       outstanding on NoC1, so the fill costs nothing on the critical path here.
//   send_partial_block  contributor (G >= 2, member k >= 1): Perf 2, face 0 of this core's COLLAPSED partial (its 32
//                       row sums, cb_collapsed_partial, 1 KiB, one NoC write) -> block (k - 1) % 4 of gather page
//                       (k - 1) / 4 of the root's cb_gathered_partials, then the signal. GATHER_SIGNAL_FLAGS (G - 1 <=
//                       MAX_GATHER_FLAGS): flush, then a 4-byte write of this member's flag semaphore on the root (same
//                       NoC / VC: it lands after the payload, so no write-barrier round trip precedes it).
//                       GATHER_SIGNAL_COUNTER: write barrier (data before signal), then +1 on the root's counter. The
//                       slot address is this core's own never-reserved cb_gathered_partials write pointer: every CB is
//                       one descriptor over all cores, so the layout (hence the address) is identical on the root.
//   store_block         row-split core or root: its output tiles -> DRAM, one write per tile (flushed before the
//                       slot is released), one barrier per core.
//   zero_h_pad_block    (masked_partial_tiles, non-aligned H only: h_valid_rows = H mod 32 != 0, CT) inside
//                       store_block, on the output tile of each image's last tile row: rows [h_valid_rows, 32) of x
//                       there are tile padding, so their results are garbage (NaN in the golden suite). Overwrite
//                       column 0 of those rows with 0 by selection (<= 31 RISC stores in cb_output_tiles, before the
//                       DRAM write); columns 1..31 are already zero (pack reduce mask + finish_row_sums). The
//                       tile-aligned path (h_valid_rows == 0) compiles it out.
//
// Per-stage zones (perf_instrumentation.hpp, PERMANENT; free when the profiler is off): writer_scaler_fill;
// writer_units (general: every unit result's wait + assembly / direct store; occupancy, it encloses the waits on
// compute); writer_send_partial (a member's NoC write + flush / barrier + signal); writer_store_wait / writer_store
// (a root's or a row-split core's output tiles: wait on compute, then padding zeroing + DRAM write);
// writer_final_barrier.
//
// Raw dataflow (no helper): kernel_lib has no many-to-one gather pipe (ttnn.Mcast is one-to-many) and no DRAM
// tile-stream writer helper (op_design.md, "Helpers considered and rejected").

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_tile_mask.hpp"

// =====================================================================================================================
// GENERAL DIMS (R2): output-tile assembly.
//
// Compute hands over one result tile per unit (cb_unit_results); only its result lanes are meaningful (column 0
// after a ROW collapse, row 0 after a COL collapse, (0, 0) after both, all of it with no collapse). The output
// tile (OT) a unit lands in and where (the reader's file head: row r < nr, col c < nc of the OT) are a pure function
// of the OT's tile-row / tile-col digits and the output's logical last two dims (OH, OW):
//   assemble_unit_block (PLACE_*: any collapse): copy exactly the unit's VALID result lanes into a staging tile that
//       was zero-filled first (NoC zeros), so every padding element of the output is 0 by construction:
//       PLACE_COL_TO_COL  keepdim ROW collapse: column 0 -> column 0, rows [0, min(32, OH - 32 oht)).
//       PLACE_COL_TO_ROW  keepdim=False ROW collapse: column 0 -> row r, cols [0, min(32, OW - 32 owt)). The
//                         output's last dim is x's H, so a unit's column of 32 row results becomes part of a row.
//       PLACE_ROW_TO_ROW  COL collapse: row 0 -> row r (r = 0 with keepdim), cols [0, min(32, OW - 32 owt)).
//       PLACE_POINT       ROW + COL collapse: (0, 0) -> (r, c) (both 0 with keepdim).
//     RISC word copies (<= 32 per unit), not NoC: a column is 32 strided words and a row is 2 x 64 B face rows, too
//     small for the NoC to win; an assembled tile is then written out whole.
//   PLACE_DIRECT (no collapse): the unit IS the output tile; rows [OH mod 32, 32) / cols [OW mod 32, 32) of the
//     output's last tile row / col hold the fold of x's padding, zeroed in place (aten_reduce_tile_mask.hpp) before
//     the write.
// Row split (G == 1): each completed OT -> DRAM (page = OT index). Groups (G >= 2, one OT per group): every member,
// the root included, sends its partial OT (assembled staging, or the DIRECT unit tile) to slot `member` of the
// root's cb_gathered_partials (NoC write, write barrier: data before signal), then +1 on the root's gather
// semaphore; the root then stores compute's combined OT (cb_output_tiles).
// point_gather (Refinement 8, selections, CT): an OT with ONE element (one unit, its result at lane (0, 0) of the unit
// tiles) sends only the 16-B chunk holding that lane, straight from cb_unit_results, to chunk `member` of the root's
// single gather tile per stream (no assembly). Perf 2: the chunk carries (key, index) (the index word copied into word
// 1, lane (0, 1), of the key page first), and the signal is flush + atomic (no write-barrier round trip); the root's
// compute walks the chunk heads in member order and zeroes the combined tile's padding.
// =====================================================================================================================

constexpr uint32_t GATHER_SIGNAL_FLAGS = aten_reduce::gather_signal::FLAGS;
constexpr uint32_t PLACE_DIRECT = aten_reduce::place::DIRECT;
constexpr uint32_t PLACE_COL_TO_COL = aten_reduce::place::COL_TO_COL;
constexpr uint32_t PLACE_COL_TO_ROW = aten_reduce::place::COL_TO_ROW;
constexpr uint32_t PLACE_ROW_TO_ROW = aten_reduce::place::ROW_TO_ROW;
constexpr uint32_t PLACE_POINT = aten_reduce::place::POINT;

// The output-tile cursor: page index and the digits that fix its valid region and unit grid.
struct OutputTileCursor {
    uint32_t ot, oht, owt;
    uint32_t out_h_tiles, out_w_tiles, out_h, out_w;
    uint32_t has_unit_rows, has_unit_cols;
    uint32_t vr, vc, nr, nc;  // valid rows / cols of this OT; unit rows / cols

    void changed() {
        vr = out_h - 32 * oht < 32 ? out_h - 32 * oht : 32;
        vc = out_w - 32 * owt < 32 ? out_w - 32 * owt : 32;
        nr = has_unit_rows ? vr : 1;
        nc = has_unit_cols ? vc : 1;
    }
    void init(uint32_t ot_start, uint32_t arg) {  // arg: the geometry's first common arg
        out_h_tiles = get_common_arg_val<uint32_t>(arg++);
        out_w_tiles = get_common_arg_val<uint32_t>(arg++);
        out_h = get_common_arg_val<uint32_t>(arg++);
        out_w = get_common_arg_val<uint32_t>(arg++);
        has_unit_rows = get_common_arg_val<uint32_t>(arg++);
        has_unit_cols = get_common_arg_val<uint32_t>(arg++);
        ot = ot_start;
        owt = ot_start % out_w_tiles;
        oht = (ot_start / out_w_tiles) % out_h_tiles;
        changed();
    }
    void next() {
        ++ot;
        if (++owt == out_w_tiles) {
            owt = 0;
            if (++oht == out_h_tiles) {
                oht = 0;
            }
        }
        changed();
    }
};

// assemble_unit_block: the valid result lanes of the unit tile at src -> the staging tile at dst (see above).
// Perf 1: the lanes are copied in batches of 8 (eight volatile L1 loads issued back to back, then the eight stores): a
// per-lane load -> dependent store pays the full L1 load-to-use latency every lane (~22 cycles; batched ~3). Measured
// (BH p150b, perf_experiments/general_unit_placement): (4,33,1000) mean keepdim=False 6085 -> 5631 ns, CLIP pool
// 3522 -> 3092, row split (64,1024,32) mean keepdim=False 31441 -> 27128. Lane i of a column sits at element
// (i / 16) * 512 + (i % 16) * 16, of a row at (i / 16) * 256 + i % 16 (relative to the column / row base).
namespace lane_copy {
template <bool COL>
constexpr uint32_t lane_off(uint32_t i) {
    return COL ? (i / 16) * 512 + (i % 16) * 16 : (i / 16) * 256 + i % 16;
}
// lanes [8 B, 8 B + 8) of src -> the same lanes of dst
template <bool SCOL, bool DCOL, uint32_t B, typename T>
FORCE_INLINE void copy_block8(volatile tt_l1_ptr T* s, volatile tt_l1_ptr T* d) {
    const T v0 = s[lane_off<SCOL>(8 * B + 0)];
    const T v1 = s[lane_off<SCOL>(8 * B + 1)];
    const T v2 = s[lane_off<SCOL>(8 * B + 2)];
    const T v3 = s[lane_off<SCOL>(8 * B + 3)];
    const T v4 = s[lane_off<SCOL>(8 * B + 4)];
    const T v5 = s[lane_off<SCOL>(8 * B + 5)];
    const T v6 = s[lane_off<SCOL>(8 * B + 6)];
    const T v7 = s[lane_off<SCOL>(8 * B + 7)];
    d[lane_off<DCOL>(8 * B + 0)] = v0;
    d[lane_off<DCOL>(8 * B + 1)] = v1;
    d[lane_off<DCOL>(8 * B + 2)] = v2;
    d[lane_off<DCOL>(8 * B + 3)] = v3;
    d[lane_off<DCOL>(8 * B + 4)] = v4;
    d[lane_off<DCOL>(8 * B + 5)] = v5;
    d[lane_off<DCOL>(8 * B + 6)] = v6;
    d[lane_off<DCOL>(8 * B + 7)] = v7;
}
// lanes [0, n) of src (a column if SCOL, else a row) -> lanes [0, n) of dst (a column if DCOL, else a row)
template <bool SCOL, bool DCOL, typename T>
FORCE_INLINE void copy_lanes(volatile tt_l1_ptr T* s, volatile tt_l1_ptr T* d, uint32_t n) {
    if (n == 32) {
        copy_block8<SCOL, DCOL, 0>(s, d);
        copy_block8<SCOL, DCOL, 1>(s, d);
        copy_block8<SCOL, DCOL, 2>(s, d);
        copy_block8<SCOL, DCOL, 3>(s, d);
        return;
    }
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        copy_block8<SCOL, DCOL, 0>(s + lane_off<SCOL>(i), d + lane_off<DCOL>(i));  // a block never crosses a face
    }
    for (; i < n; ++i) {
        d[lane_off<DCOL>(i)] = s[lane_off<SCOL>(i)];
    }
}
}  // namespace lane_copy

template <uint32_t placement, uint32_t page_bytes>
FORCE_INLINE void assemble_unit(uint32_t src, uint32_t dst, uint32_t r, uint32_t c, const OutputTileCursor& o) {
    using T = aten_reduce_tile::elem_t<page_bytes>;
    using aten_reduce_tile::elem_offset;
    volatile tt_l1_ptr T* s = reinterpret_cast<volatile tt_l1_ptr T*>(src);
    volatile tt_l1_ptr T* d = reinterpret_cast<volatile tt_l1_ptr T*>(dst);
    if constexpr (placement == PLACE_COL_TO_COL) {
        lane_copy::copy_lanes<true, true>(s, d, o.vr);
    } else if constexpr (placement == PLACE_COL_TO_ROW) {
        lane_copy::copy_lanes<true, false>(s, d + elem_offset(r, 0), o.vc);
    } else if constexpr (placement == PLACE_ROW_TO_ROW) {
        lane_copy::copy_lanes<false, false>(s, d + elem_offset(r, 0), o.vc);
    } else {
        static_assert(placement == PLACE_POINT, "PLACE_DIRECT is not assembled");
        d[elem_offset(r, c)] = s[elem_offset(0, 0)];
    }
}

// PLACE_DIRECT: zero the output padding of the tile at addr (rows / cols past OH / OW on the last tile row / col).
template <uint32_t page_bytes, uint32_t out_h_valid, uint32_t out_w_valid>
FORCE_INLINE void zero_output_padding(uint32_t addr, const OutputTileCursor& o) {
    if constexpr (out_h_valid != 0 || out_w_valid != 0) {
        bool issued = false;
        if constexpr (out_h_valid != 0) {
            if (o.oht == o.out_h_tiles - 1) {
                aten_reduce_tile::mask_tile_rows<page_bytes, out_h_valid, 0>(addr);
                issued = true;
            }
        }
        if constexpr (out_w_valid != 0) {
            if (o.owt == o.out_w_tiles - 1) {
                aten_reduce_tile::mask_tile_columns<page_bytes, out_w_valid, 0>(addr);
                issued = true;
            }
        }
        if (issued) {
            noc_async_read_barrier();
        }
    }
}

// R5 (bf16_in_fp32_dest): three page sizes. out_page_bytes is the values output's (bf16: 2 KiB); unit_page_bytes is
// cb_unit_results' / cb_assembly_scratch's / the gather slots' (a row split's units are final values in the output's
// dtype; a group's are float32 sums or Int32 keys, 4 KiB, whatever the output's dtype); idx_page_bytes is every index
// tile's (Int32). The root's combined tile (cb_output_tiles) is the output's dtype.
// R4 (index_carrying_select): two output streams, each CT-gated (sum / mean: values only, the code above unchanged).
//   values  compute's value tiles (cb_unit_results): float32 results in a row split; a group member's ORDER KEYS
//           (Int32) for the root's merge. Consumed when the op outputs values or runs in groups (argmax's members
//           still ship keys); stored when the op outputs values.
//   indices compute's int32 index tiles (cb_unit_indices), assembled / stored / sent exactly like the values, to
//           the indices output, the root's cb_gathered_indices (slot `member`) and its cb_output_indices.
// A member's uncovered lanes stay zero in its staging tiles: key 0 is the select identity (aten_reduce_select.hpp),
// index 0 (R7, int keys: compute ships ~index, so 0 decodes to the marker -1). R7's elementwise fold ships its
// partials as (value XOR identity), so zero is its identity too (aten_reduce_fold.hpp).
template <
    uint32_t cb_unit_results,
    uint32_t cb_output_tiles,
    uint32_t cb_gathered_partials,
    uint32_t cb_assembly_scratch,
    uint32_t cores_per_row,
    uint32_t sem_gather_id,
    uint32_t out_page_bytes,
    uint32_t placement,
    uint32_t out_h_valid,
    uint32_t out_w_valid,
    bool emit_values,
    bool with_indices,
    uint32_t cb_unit_indices,
    uint32_t cb_index_scratch,
    uint32_t cb_gathered_indices,
    uint32_t cb_output_indices,
    uint32_t unit_page_bytes,
    uint32_t idx_page_bytes,
    bool zero_root_padding,
    bool point_gather,
    uint32_t gather_signal,
    uint32_t sem_flag_source,
    uint32_t sem_flag_base,
    uint32_t sum_rows,
    uint32_t sum_per_page,
    bool value_direct,
    typename OutArgs,
    typename IdxArgs>
FORCE_INLINE void general_dims_writer(const OutArgs& out_args, const IdxArgs& idx_args) {
    using namespace aten_reduce;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    const uint32_t ot_start = get_arg_val<uint32_t>(writer_general_rt::OT_START);
    const uint32_t u0 = get_arg_val<uint32_t>(writer_general_rt::U0);            // first unit (row-major inside its OT)
    const uint32_t n_units = get_arg_val<uint32_t>(writer_general_rt::N_UNITS);  // unit results compute hands over
    const uint32_t is_root = get_arg_val<uint32_t>(writer_general_rt::IS_ROOT);
    const uint32_t member = get_arg_val<uint32_t>(writer_general_rt::MEMBER);
    const uint32_t root_x = get_arg_val<uint32_t>(writer_general_rt::ROOT_X);
    const uint32_t root_y = get_arg_val<uint32_t>(writer_general_rt::ROOT_Y);
    OutputTileCursor o;
    o.init(ot_start, writer_general_common::OUT_TILE_ROWS);
    uint32_t idx_addr = 0;  // the indices output (its common slot exists only with indices)
    if constexpr (with_indices) {
        idx_addr = get_common_arg_val<uint32_t>(writer_general_common::IDX_ADDR);
    }
    constexpr bool grouped = cores_per_row > 1;
    // Perf 1, the value-only selection's writer twin (value_direct, PLACE_COL_TO_COL only): compute zeroed every lane
    // of the unit tile but column 0, which already sits at its output place, so the page is stored / sent as it is (no
    // staging, no word copies); only x's H padding rows (column 0, rows >= OH mod 32 of the last tile row) are zeroed
    // in place. Cannot apply to COL_TO_ROW (several units share one output tile).
    static_assert(!value_direct || placement == PLACE_COL_TO_COL, "the writer twin is COL_TO_COL only");
    constexpr bool assemble = placement != PLACE_DIRECT && !value_direct;
    constexpr uint32_t direct_w_valid = value_direct ? 0 : out_w_valid;  // columns 1..31: compute zeroed them
    constexpr bool values_in = emit_values || grouped;                   // compute hands over value / key tiles
    // R5: a row split's unit tiles are final values in the output's dtype (stored as they are); a group's are float32
    // sums / Int32 keys (unit_page_bytes), whatever the output's dtype (the root's combined tile is the output's).
    static_assert(grouped || !emit_values || unit_page_bytes == out_page_bytes, "row split: unit tile = output page");
    const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
    [[maybe_unused]] const auto idx = TensorAccessor(idx_args, idx_addr, idx_page_bytes);

    // Groups: deliver a member's partial OT(s) to slot `member` of the root's gather buffer(s), then signal.
    auto send_partial = [&](uint32_t src_values, uint32_t src_indices) {
        MaybeDeviceZoneScope("writer_send_partial");
        if constexpr (sum_rows > 0) {
            // Perf 1 (sum / mean groups): ship rows [0, R) of the partial OT only (the rows the root's row-scoped
            // combine reads). sum_per_page > 1 (R <= 16): compacted, member m's rows -> block m % P of gather page m /
            // P (R-row blocks, 16 / R per face pair: two writes of R face rows, faces 0 / 1). Else one page per member;
            // the root's own page is shipped whole (it seeds the combined OT, padding rows included).
            static_assert(values_in && !with_indices, "sum / mean partials: values only");
            static_assert(unit_page_bytes == 4096, "sum / mean partials: float32 / int32 tiles");
            constexpr uint32_t face_bytes = 1024;
            constexpr uint32_t face_row_bytes = 64;  // 16 x 4 B
            if constexpr (sum_per_page > 1) {
                constexpr uint32_t SPF = 16 / sum_rows;
                const uint32_t j = member % sum_per_page;
                const uint32_t off = (member / sum_per_page) * unit_page_bytes + (j / SPF) * 2 * face_bytes +
                                     (j % SPF) * sum_rows * face_row_bytes;
                const uint64_t base = get_noc_addr(root_x, root_y, get_write_ptr(cb_gathered_partials) + off);
                noc_async_write(src_values, base, sum_rows * face_row_bytes);
                noc_async_write(src_values + face_bytes, base + face_bytes, sum_rows * face_row_bytes);
            } else {
                const uint64_t dst =
                    get_noc_addr(root_x, root_y, get_write_ptr(cb_gathered_partials) + member * unit_page_bytes);
                if (member != 0 && sum_rows < 32) {
                    noc_async_write(src_values, dst, 2 * face_bytes);  // R > 16: faces 0 / 1 whole
                    noc_async_write(
                        src_values + 2 * face_bytes, dst + 2 * face_bytes, (sum_rows - 16) * face_row_bytes);
                    noc_async_write(
                        src_values + 3 * face_bytes, dst + 3 * face_bytes, (sum_rows - 16) * face_row_bytes);
                } else {
                    noc_async_write(src_values, dst, unit_page_bytes);
                }
            }
            Noc noc;
            if constexpr (gather_signal == GATHER_SIGNAL_FLAGS) {
                // this member's flag on the root: a 4-byte write on the same NoC / VC as the payload, after it has
                // left (flush), so it lands after the payload (no write-barrier round trip before the signal)
                noc_async_writes_flushed();
                Semaphore<> flag_value(sem_flag_source);
                flag_value.set(1);
                flag_value.relay_unicast(noc, Semaphore<>(sem_flag_base + member), root_x, root_y);
                noc_async_write_barrier();  // drain (payload source, flag) before the slot is released
            } else {
                noc_async_write_barrier();  // the partial lands before the root can see the increment
                Semaphore<> gathered(sem_gather_id);
                gathered.up(noc, root_x, root_y, 1);
                noc_async_atomic_barrier();
            }
            return;
        }
        if constexpr (values_in) {
            const uint32_t slot = get_write_ptr(cb_gathered_partials) + member * unit_page_bytes;
            noc_async_write(src_values, get_noc_addr(root_x, root_y, slot), unit_page_bytes);
        }
        if constexpr (with_indices) {
            const uint32_t slot = get_write_ptr(cb_gathered_indices) + member * idx_page_bytes;
            noc_async_write(src_indices, get_noc_addr(root_x, root_y, slot), idx_page_bytes);
        }
        noc_async_write_barrier();  // the partial lands before the root can see the increment
        Noc noc;
        Semaphore<> gathered(sem_gather_id);
        gathered.up(noc, root_x, root_y, 1);
        noc_async_atomic_barrier();
    };

    if constexpr (point_gather) {
        // ---- send_partial_block, R8 point gather: lane (0, 0)'s 16-B chunk -> chunk `member` of the root's tile ----
        static_assert(grouped && values_in, "a point gather is a group combine; a member always ships its keys");
        constexpr uint32_t chunk_bytes = NOC_L1_WRITE_ALIGNMENT_BYTES;  // source and slot both 16-B aligned
        MaybeDeviceZoneScope("writer_units");
        for (uint32_t i = 0; i < n_units; ++i) {  // one unit (host: the OT holds one element)
            // Perf 2 (perf_experiments/point_gather_signal): ONE 16-B chunk (key in word 0, index in word 1) and an
            // ordered signal without a write-barrier round trip: bf16 max (1,32000) 5645 -> 5235 ns, f32 max (1,32000)
            // 6405 -> 6067 (on top of the root / member walks). Once the chunk's write request has left this core
            // (flush), the increment (same NoC, same VC NOC_UNICAST_WRITE_VC, same route) cannot overtake it, so the
            // root sees the count only after the chunk landed (the premise of the flag signal above and of the
            // fabric's fused write + atomic-inc). The atomic's ack is drained at the end (writer_final_barrier).
            cb_wait_front(cb_unit_results, 1);
            const uint32_t src = get_read_ptr(cb_unit_results);
            if constexpr (with_indices) {
                cb_wait_front(cb_unit_indices, 1);
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src)[1] =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_unit_indices))[0];
            }
            const uint32_t slot = get_write_ptr(cb_gathered_partials) + member * chunk_bytes;
            noc_async_write(src, get_noc_addr(root_x, root_y, slot), chunk_bytes);
            noc_async_writes_flushed();
            Noc noc;
            Semaphore<> gathered(sem_gather_id);
            gathered.up(noc, root_x, root_y, 1);
            cb_pop_front(cb_unit_results, 1);
            if constexpr (with_indices) {
                cb_pop_front(cb_unit_indices, 1);
            }
        }
    } else if constexpr (assemble) {
        // ---- assemble_unit_block, store_block / send_partial_block ----
        // writer-private scratch (never pushed)
        [[maybe_unused]] uint32_t staging = 0;
        [[maybe_unused]] uint32_t staging_idx = 0;
        auto zero_staging = [&]() {
            if constexpr (values_in) {
                aten_reduce_tile::zero_l1_span<unit_page_bytes>(staging);
            }
            if constexpr (with_indices) {
                aten_reduce_tile::zero_l1_span<idx_page_bytes>(staging_idx);
            }
            noc_async_read_barrier();
        };
        if constexpr (values_in) {
            staging = get_write_ptr(cb_assembly_scratch);
        }
        if constexpr (with_indices) {
            staging_idx = get_write_ptr(cb_index_scratch);
        }
        zero_staging();
        uint32_t u = u0;
        {
            MaybeDeviceZoneScope("writer_units");
            for (uint32_t i = 0; i < n_units; ++i) {
                if constexpr (values_in) {
                    cb_wait_front(cb_unit_results, 1);
                    assemble_unit<placement, unit_page_bytes>(
                        get_read_ptr(cb_unit_results), staging, u / o.nc, u % o.nc, o);
                    cb_pop_front(cb_unit_results, 1);
                }
                if constexpr (with_indices) {
                    cb_wait_front(cb_unit_indices, 1);
                    assemble_unit<placement, idx_page_bytes>(
                        get_read_ptr(cb_unit_indices), staging_idx, u / o.nc, u % o.nc, o);
                    cb_pop_front(cb_unit_indices, 1);
                }
                ++u;
                if constexpr (!grouped) {
                    if (u == o.nr * o.nc) {  // the OT is complete: store it, start the next one
                        if constexpr (emit_values) {
                            noc_async_write(staging, out.get_noc_addr(o.ot), out_page_bytes);
                        }
                        if constexpr (with_indices) {
                            noc_async_write(staging_idx, idx.get_noc_addr(o.ot), idx_page_bytes);
                        }
                        o.next();
                        u = 0;
                        if (i + 1 < n_units) {
                            noc_async_writes_flushed();  // the staging bytes have left L1 before they are re-zeroed
                            zero_staging();
                        }
                    }
                }
            }
        }
        if constexpr (grouped) {
            send_partial(staging, staging_idx);
        }
    } else {
        // ---- PLACE_DIRECT: store_block / send_partial_block ----
        MaybeDeviceZoneScope("writer_units");
        for (uint32_t i = 0; i < n_units; ++i) {
            [[maybe_unused]] uint32_t tile = 0;
            [[maybe_unused]] uint32_t tile_idx = 0;
            if constexpr (values_in) {
                cb_wait_front(cb_unit_results, 1);
                tile = get_read_ptr(cb_unit_results);
            }
            if constexpr (with_indices) {
                cb_wait_front(cb_unit_indices, 1);
                tile_idx = get_read_ptr(cb_unit_indices);
            }
            if constexpr (grouped) {
                send_partial(tile, tile_idx);  // the root zeroes the combined tile's padding
            } else {
                if constexpr (emit_values) {
                    zero_output_padding<out_page_bytes, out_h_valid, direct_w_valid>(tile, o);
                    noc_async_write(tile, out.get_noc_addr(o.ot), out_page_bytes);
                }
                if constexpr (with_indices) {
                    zero_output_padding<idx_page_bytes, out_h_valid, out_w_valid>(tile_idx, o);
                    noc_async_write(tile_idx, idx.get_noc_addr(o.ot), idx_page_bytes);
                }
                noc_async_writes_flushed();  // the slot's bytes have left L1 before compute may repack it
                o.next();
            }
            if constexpr (values_in) {
                cb_pop_front(cb_unit_results, 1);
            }
            if constexpr (with_indices) {
                cb_pop_front(cb_unit_indices, 1);
            }
        }
    }

    // ---- store_block (root of a group): compute's combined OT(s) ----
    if constexpr (grouped) {
        if (is_root) {
            {
                MaybeDeviceZoneScope("writer_store_wait");
                if constexpr (emit_values) {
                    cb_wait_front(cb_output_tiles, 1);
                }
                if constexpr (with_indices) {
                    cb_wait_front(cb_output_indices, 1);
                }
            }
            MaybeDeviceZoneScope("writer_store");
            if constexpr (emit_values) {
                const uint32_t tile = get_read_ptr(cb_output_tiles);
                if constexpr ((!assemble || zero_root_padding) && !point_gather) {  // R8: compute zeroed it
                    // the twin: a float root's uncovered lanes are already 0 (identity -> +0); an int root's are not
                    zero_output_padding<out_page_bytes, out_h_valid, zero_root_padding ? out_w_valid : direct_w_valid>(
                        tile, o);
                }
                noc_async_write(tile, out.get_noc_addr(ot_start), out_page_bytes);
            }
            if constexpr (with_indices) {
                const uint32_t tile = get_read_ptr(cb_output_indices);
                if constexpr ((!assemble || zero_root_padding) && !point_gather) {  // R8: compute zeroed it
                    zero_output_padding<idx_page_bytes, out_h_valid, out_w_valid>(tile, o);
                }
                noc_async_write(tile, idx.get_noc_addr(ot_start), idx_page_bytes);
            }
            noc_async_writes_flushed();
            if constexpr (emit_values) {
                cb_pop_front(cb_output_tiles, 1);
            }
            if constexpr (with_indices) {
                cb_pop_front(cb_output_indices, 1);
            }
        }
    }
    MaybeDeviceZoneScope("writer_final_barrier");
    noc_async_write_barrier();
    if constexpr (point_gather) {
        noc_async_atomic_barrier();  // Perf 2: a point member's increment, drained off the root's critical path
    }
}

void kernel_main() {
    using namespace aten_reduce;
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(writer_ct::CB_OUTPUT_TILES);
    constexpr uint32_t cb_collapsed_partial = get_compile_time_arg_val(writer_ct::CB_COLLAPSED_PARTIAL);
    constexpr uint32_t cb_gathered_partials = get_compile_time_arg_val(writer_ct::CB_GATHERED_PARTIALS);
    constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(writer_ct::CB_REDUCE_SCALER);
    constexpr uint32_t cores_per_row = get_compile_time_arg_val(writer_ct::CORES_PER_ROW);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(writer_ct::SEM_GATHER_ID);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(writer_ct::OUT_PAGE_BYTES);
    constexpr uint32_t partial_page_bytes = get_compile_time_arg_val(writer_ct::PARTIAL_PAGE_BYTES);
    constexpr uint32_t h_valid_rows = get_compile_time_arg_val(writer_ct::H_VALID_ROWS);  // H mod 32; 0: aligned
    constexpr uint32_t general_dims = get_compile_time_arg_val(writer_ct::GENERAL_DIMS);
    constexpr uint32_t cb_unit_results = get_compile_time_arg_val(writer_ct::CB_UNIT_RESULTS);
    constexpr uint32_t cb_assembly_scratch = get_compile_time_arg_val(writer_ct::CB_ASSEMBLY_SCRATCH);
    constexpr uint32_t placement = get_compile_time_arg_val(writer_ct::PLACEMENT);
    constexpr uint32_t out_h_valid = get_compile_time_arg_val(writer_ct::OUT_H_VALID);
    constexpr uint32_t out_w_valid = get_compile_time_arg_val(writer_ct::OUT_W_VALID);
    constexpr uint32_t gather_signal = get_compile_time_arg_val(writer_ct::GATHER_SIGNAL);
    constexpr uint32_t sem_flag_source = get_compile_time_arg_val(writer_ct::SEM_FLAG_SOURCE);
    constexpr uint32_t sem_flag_base = get_compile_time_arg_val(writer_ct::SEM_FLAG_BASE);
    constexpr bool emit_values = get_compile_time_arg_val(writer_ct::EMIT_VALUES) != 0;
    constexpr bool with_indices = get_compile_time_arg_val(writer_ct::WITH_INDICES) != 0;
    constexpr uint32_t cb_unit_indices = get_compile_time_arg_val(writer_ct::CB_UNIT_INDICES);
    constexpr uint32_t cb_index_scratch = get_compile_time_arg_val(writer_ct::CB_INDEX_SCRATCH);
    constexpr uint32_t cb_gathered_indices = get_compile_time_arg_val(writer_ct::CB_GATHERED_INDICES);
    constexpr uint32_t cb_output_indices = get_compile_time_arg_val(writer_ct::CB_OUTPUT_INDICES);
    constexpr uint32_t unit_page_bytes = get_compile_time_arg_val(writer_ct::UNIT_PAGE_BYTES);
    constexpr uint32_t idx_page_bytes = get_compile_time_arg_val(writer_ct::IDX_PAGE_BYTES);
    // R7: a group root zeroes its combined OT's padding even when assembled (all's post turns uncovered lanes into
    // true; an int32 selection's identity is a real key, and its uncovered indices carry the marker -1)
    constexpr bool zero_root_padding = get_compile_time_arg_val(writer_ct::ZERO_ROOT_PADDING) != 0;
    constexpr bool point_gather = get_compile_time_arg_val(writer_ct::POINT_GATHER) != 0;
    constexpr auto out_args = TensorAccessorArgs<writer_ct::COUNT>();
    // the indices output's accessor (sum / mean: the output's, unused)
    constexpr auto idx_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    // ---- fill_scaler_once ----
    {
        MaybeDeviceZoneScope("writer_scaler_fill");
        dataflow_kernel_lib::
            prepare_reduce_scaler<cb_reduce_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    }

    if constexpr (general_dims) {
        general_dims_writer<
            cb_unit_results,
            cb_output_tiles,
            cb_gathered_partials,
            cb_assembly_scratch,
            cores_per_row,
            sem_gather_id,
            out_page_bytes,
            placement,
            out_h_valid,
            out_w_valid,
            emit_values,
            with_indices,
            cb_unit_indices,
            cb_index_scratch,
            cb_gathered_indices,
            cb_output_indices,
            unit_page_bytes,
            idx_page_bytes,
            zero_root_padding,
            point_gather,
            gather_signal,
            sem_flag_source,
            sem_flag_base,
            get_compile_time_arg_val(writer_ct::SUM_ROWS),      // rows [0, R) a sum / mean member ships
            get_compile_time_arg_val(writer_ct::SUM_PER_PAGE),  // members per gather page (compacted if > 1)
            get_compile_time_arg_val(writer_ct::VALUE_DIRECT) != 0>(out_args, idx_args);  // COL_TO_COL direct store
        return;
    }
    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    const uint32_t out_tile_start = get_arg_val<uint32_t>(writer_last_dim_rt::OT_START);
    const uint32_t num_out_tiles = get_arg_val<uint32_t>(writer_last_dim_rt::NUM_OUT_TILES);
    const uint32_t is_root = get_arg_val<uint32_t>(writer_last_dim_rt::IS_ROOT);
    const uint32_t member = get_arg_val<uint32_t>(writer_last_dim_rt::MEMBER);
    const uint32_t root_x = get_arg_val<uint32_t>(writer_last_dim_rt::ROOT_X);
    const uint32_t root_y = get_arg_val<uint32_t>(writer_last_dim_rt::ROOT_Y);
    const uint32_t h_tiles = get_common_arg_val<uint32_t>(writer_last_dim_common::H_TILES);  // Ht: rows per image
    uint32_t row_in_image = get_arg_val<uint32_t>(writer_last_dim_rt::ROW_IN_IMAGE);  // out_tile_start mod Ht

    // ---- send_partial_block (contributor of a W-split group) ----
    if constexpr (cores_per_row > 1) {
        if (!is_root) {
            {
                MaybeDeviceZoneScope("writer_store_wait");
                cb_wait_front(cb_collapsed_partial, 1);
            }
            MaybeDeviceZoneScope("writer_send_partial");
            // Perf 2: face 0 of the member's collapsed partial (its 32 row sums, 1 KiB) -> block (member - 1) % P of
            // gather page (member - 1) / P (P = LAST_DIM_PARTIALS_PER_PAGE = 4: one face per member)
            constexpr uint32_t per_page = 4;
            constexpr uint32_t send_bytes = partial_page_bytes / per_page;
            const uint32_t gather_slot = get_write_ptr(cb_gathered_partials) +
                                         ((member - 1) / per_page) * partial_page_bytes +
                                         ((member - 1) % per_page) * send_bytes;
            noc_async_write(get_read_ptr(cb_collapsed_partial), get_noc_addr(root_x, root_y, gather_slot), send_bytes);
            Noc noc;
            if constexpr (gather_signal == GATHER_SIGNAL_FLAGS) {
                // The flag is a 4-byte write on the same NoC / VC as the payload: once the payload has left this
                // core (flush), the flag cannot overtake it, so no write-barrier round trip precedes the signal.
                noc_async_writes_flushed();
                Semaphore<> flag_value(sem_flag_source);
                flag_value.set(1);
                flag_value.relay_unicast(noc, Semaphore<>(sem_flag_base + member - 1), root_x, root_y);
                noc_async_write_barrier();  // drain (payload source, flag) before the slot is released
            } else {
                noc_async_write_barrier();  // the partial lands before the root can see the increment
                Semaphore<> gathered(sem_gather_id);
                gathered.up(noc, root_x, root_y, 1);
                noc_async_atomic_barrier();
            }
            cb_pop_front(cb_collapsed_partial, 1);
            return;
        }
    }

    // ---- store_block ----
    const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
    {
        MaybeDeviceZoneScope("writer_store_wait");
        cb_wait_front(cb_output_tiles, 1);  // the first output tile (time to the first result)
    }
    MaybeDeviceZoneScope("writer_store");
    for (uint32_t t = 0; t < num_out_tiles; ++t) {
        cb_wait_front(cb_output_tiles, 1);
        if constexpr (h_valid_rows != 0) {
            // ---- zero_h_pad_block: column 0 of rows [h_valid_rows, 32) of an image's last tile row ----
            if (row_in_image == h_tiles - 1) {
                using T = std::conditional_t<out_page_bytes / 1024 == 4, uint32_t, uint16_t>;
                static_assert(out_page_bytes == 1024 * sizeof(T), "an unpadded 32x32 tile page");
                constexpr uint32_t face_dim = 16;
                constexpr uint32_t face_elems = face_dim * face_dim;
                volatile tt_l1_ptr T* tile = reinterpret_cast<volatile tt_l1_ptr T*>(get_read_ptr(cb_output_tiles));
#pragma GCC unroll 32
                for (uint32_t r = h_valid_rows; r < 2 * face_dim; ++r) {
                    // row r, column 0: face 0 (rows 0-15) or face 2 (rows 16-31)
                    tile[(r < face_dim ? 0 : 2 * face_elems) + (r % face_dim) * face_dim] = 0;
                }
            }
            if (++row_in_image == h_tiles) {
                row_in_image = 0;
            }
        }
        noc_async_write(get_read_ptr(cb_output_tiles), out.get_noc_addr(out_tile_start + t), out_page_bytes);
        noc_async_writes_flushed();  // the slot's bytes have left L1 before compute may repack it
        cb_pop_front(cb_output_tiles, 1);
    }
    noc_async_write_barrier();
}
