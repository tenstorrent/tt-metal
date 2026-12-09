// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_pool reader (NCRISC / NoC0): block operation `load_footprint_block`.
//
// For each block this core owns, read the block's input footprint into cb_in_tiles in read batches of
// in_rows_per_batch input tile rows of one plane (a divisor of block_in_h_tiles), row-major: tile (r, c) of a batch at
// page r * block_in_w_tiles + c. Every batch with a valid row pushes the nominal batch_pages; P1 consumes one batch per
// push (Refinement 3: when a batch is less than the plane's footprint, P1 and P2 run on it as it lands).
//
// - Read order: row-major page order, so consecutive reads hit consecutive DRAM banks (op_design.md lamp L6).
// - Batches in flight: batch k lands in ring slot k mod D (D = in_batches_in_flight, the cb_in_tiles depth) under
//   transaction id (k mod T) + 1, T = read_batches_on_wire <= D. Before batch k is issued, batch k - T is retired with
//   a per-id barrier and pushed, so up to T batches stay on the wire while the compute already works on the landed ones
//   (lamp L1; examples/trid_double_issue). T = 1 (Refinement 3) issues batch k + 1 as batch k lands: every core's
//   requests share the DRAM banks, so a batch issued together with its successors lands near the end of the read,
//   one issued alone lands about half-way, and a streaming step starts that much earlier. The batches form one stream
//   across planes and blocks, so the next block's footprint is prefetched while compute finishes this one. Every batch
//   is the same nominal size, so the ring closes every D batches.
// - Trimmed reads (lamp L7, trim_last_row / trim_last_col): in x's last tile row / column only the faces holding valid
//   rows / columns are read (faces 0-1 / 0 and 2). The skipped faces keep stale L1 bytes, which P1 / P2b replace by the
//   identity (they are past W / H).
//
// A ragged footprint reads only its valid tiles (rows < h.in_tiles, columns < w.in_tiles) but pushes nominal batches.
// Depth fold (3-D): a block's sections are the depth taps of its output plane that lie inside x, dD input planes apart;
// the absent ones are neither read nor pushed (P1 skips them as it skips a ragged plane group's).
//
// Perf 1, output drain (aten_pool_out_drain.hpp): with indices the reader also consumes P3's values CB and writes the
// values output on NoC0 (the writer keeps the indices on NoC1), interleaved with its reads at the deadlock-free points.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // permanent per-stage zones (free without the profiler)
#include "aten_pool_common.hpp"
#include "aten_pool_out_drain.hpp"  // Perf 1: with indices, the reader drains P3's values on NoC0

using namespace aten_pool;

namespace {

// Regime global_window (Refinement 8), block operation `load_plane_slots`: for each block (packed tile) of this core,
// one read per plane of its H valid face rows (H * 16 elements from the tile's start: a plane of at most 16 x 16 lies
// in face 0) into the plane's slot. The rows of a slot past H are never written: the ring is zeroed once up front, so
// they stay 0 and the compute sums them as nothing. Blocks are issued in a ring of gw_in_tiles_in_flight packed tiles,
// gw_read_tiles_on_wire of them on the wire under their own transaction id (the separable reader's scheme).
// gw_zero_first with gw_reader_body_stride: the reader also writes the zero bodies of its planes i % stride == 0 (all
// of each output tile but its head), on NoC0, from a zero tile of its own, after each block's reads are issued; they
// need no value, and the writer's NoC1 carries the rest.
template <typename Accessor, typename OutAccessor>
void load_plane_slots(
    const Accessor& x_acc,
    [[maybe_unused]] const OutAccessor& out_acc,
    uint32_t unit_start,
    uint32_t num_planes,
    uint32_t unit_stride) {
    static_assert(
        gw_read_tiles_on_wire >= 1 && gw_read_tiles_on_wire <= gw_in_tiles_in_flight &&
            gw_read_tiles_on_wire <= NOC_MAX_TRANSACTION_ID && gw_planes_per_tile <= NOC_MAX_TRANSACTION_ID_COUNT,
        "1 <= blocks on the wire <= the ring depth");
    static_assert(tensor_in_h_tiles * tensor_in_w_tiles == 1, "global_window: one tile per plane");
    constexpr uint32_t read_bytes = H * gw_face_row_bytes;
    const Noc noc;
    {
        CircularBuffer slots(cb_gw_plane_slots);  // before any push: the ring's base
        noc.async_write_zeros(slots, gw_in_tiles_in_flight * in_page_bytes);
        if constexpr (gw_reader_body_stride > 0) {
            CircularBuffer zero_body(cb_gw_zero_body);
            noc.async_write_zeros(zero_body, out_page_bytes);
        }
        noc.write_zeros_l1_barrier();
    }
    const uint32_t cb_base = get_write_ptr(cb_gw_plane_slots);
    [[maybe_unused]] const uint32_t zero_body = get_write_ptr(cb_gw_zero_body);
    const uint32_t num_tiles = div_up(num_planes, gw_planes_per_tile);
    uint32_t issued = 0;
    uint32_t retired = 0;
    auto retire = [&]() {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, retired % gw_read_tiles_on_wire + 1);
        cb_push_back(cb_gw_plane_slots, 1);
        ++retired;
    };
    uint32_t plane = unit_start;
    uint32_t left = num_planes;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        if (issued - retired == gw_read_tiles_on_wire) {
            retire();  // frees its transaction id
        }
        cb_reserve_back(cb_gw_plane_slots, issued - retired + 1);
        const uint32_t tile = cb_base + (issued % gw_in_tiles_in_flight) * in_page_bytes;
        dataflow_kernel_lib::set_read_trid(noc, issued % gw_read_tiles_on_wire + 1);
        const uint32_t n = left < gw_planes_per_tile ? left : gw_planes_per_tile;
        [[maybe_unused]] const uint32_t first_plane = plane;
#ifndef ATEN_POOL_SKIP_READ
        for (uint32_t s = 0; s < n; ++s, plane += unit_stride) {
            noc_async_read(x_acc.get_noc_addr(plane), tile + gw_slot_offset(s), read_bytes);
        }
#else
        plane += n * unit_stride;
#endif
        if constexpr (gw_reader_body_stride > 0) {
#ifndef ATEN_POOL_SKIP_WRITE
            const uint32_t i0 = num_planes - left;  // the block's first plane, in this core's order
            for (uint32_t s = 0; s < n; ++s) {
                if (gw_reader_writes_body(i0 + s)) {
                    noc_async_write(
                        zero_body + gw_head_bytes,
                        out_acc.get_noc_addr(first_plane + s * unit_stride) + gw_head_bytes,
                        out_page_bytes - gw_head_bytes);
                }
            }
#endif
        }
        left -= n;
        ++issued;
    }
    while (retired < issued) {
        retire();
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
    if constexpr (gw_reader_body_stride > 0) {
        noc_async_write_barrier();
    }
}

}  // namespace

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<num_shared_ct_args>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    if constexpr (global_window) {
        const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(reader_common::X_ADDR), in_page_bytes);
        const auto out_acc =
            TensorAccessor(out_args, get_common_arg_val<uint32_t>(reader_common::OUT_ADDR), out_page_bytes);
        MaybeDeviceZoneScope("GW_reader");
        load_plane_slots(
            x_acc,
            out_acc,
            get_arg_val<uint32_t>(core_rt::UNIT_START),
            get_arg_val<uint32_t>(core_rt::NUM_UNITS),
            get_common_arg_val<uint32_t>(reader_common::UNIT_STRIDE));
        return;
    }
    constexpr uint32_t in_batches_in_flight = in_rows_in_flight / in_rows_per_batch;  // the ring depth
    static_assert(in_rows_in_flight % in_rows_per_batch == 0, "cb_in_tiles must hold whole read batches");
    static_assert(
        read_batches_on_wire >= 1 && read_batches_on_wire <= in_batches_in_flight &&
            read_batches_on_wire <= NOC_MAX_TRANSACTION_ID,
        "1 <= batches on the wire <= the ring depth");
    // A trimmed last column takes two reads per row (faces 0 and 2).
    static_assert(
        in_rows_per_batch * (block_in_w_tiles + (trim_last_col ? 1 : 0)) <= NOC_MAX_TRANSACTION_ID_COUNT,
        "a batch exceeds the per-id counter");

    const uint32_t x_addr = get_common_arg_val<uint32_t>(reader_common::X_ADDR);
    const uint32_t unit_start = get_arg_val<uint32_t>(core_rt::UNIT_START);
    const uint32_t num_blocks = get_arg_val<uint32_t>(core_rt::NUM_UNITS);
    const uint32_t unit_stride = get_common_arg_val<uint32_t>(reader_common::UNIT_STRIDE);  // units between blocks

    const auto x_acc = TensorAccessor(x_args, x_addr, in_page_bytes);
    // Perf 1 (aten_pool_out_drain.hpp): with indices, the values output's writes, on NoC0.
    [[maybe_unused]] const auto out_acc =
        TensorAccessor(out_args, get_common_arg_val<uint32_t>(reader_common::OUT_ADDR), out_page_bytes);
    const Noc noc;
    constexpr uint32_t plane_pages = tensor_in_h_tiles * tensor_in_w_tiles;
    constexpr uint32_t row_bytes = block_in_w_tiles * in_page_bytes;
    [[maybe_unused]] constexpr uint32_t face_bytes = in_page_bytes / 4;
    const uint32_t cb_base = get_write_ptr(cb_in_tiles);  // before any push: the start of the ring

    uint32_t issued = 0;   // batches issued
    uint32_t retired = 0;  // batches retired (landed and pushed)

    auto retire = [&]() {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, retired % read_batches_on_wire + 1);
        cb_push_back(cb_in_tiles, batch_pages);
        ++retired;
    };

    // Perf 1 (reader_writes_values): blocks whose values the reader has written (drained), and drain_end = e(drained),
    // the batches issued through block `drained` (aten_pool_out_drain.hpp: before reserving batch j, drain every block
    // b with j >= e(b) + D).
    [[maybe_unused]] uint32_t drained = 0;
    [[maybe_unused]] uint32_t drain_end = 0;
    [[maybe_unused]] auto batches_of = [&](uint32_t blk) {
        const Block bb = decode_block(unit_start + blk * unit_stride);
        uint32_t n = 0;
        for (uint32_t h0 = 0; h0 < block_in_h_tiles; h0 += in_rows_per_batch) {
            n += batch_valid_rows(h0, bb.h.in_tiles) > 0 ? 1 : 0;
        }
        return n * bb.n_planes;
    };
    [[maybe_unused]] auto drain_block = [&]() {
        MaybeDeviceZoneScope("reader_out");  // permanent zone: one block's NoC0 values writes (P3 waits included)
        reader_write_block_values(decode_block(unit_start + drained * unit_stride), out_acc);
        ++drained;
        if (drained < num_blocks) {
            drain_end += batches_of(drained);
        }
    };
    if constexpr (reader_writes_values) {
        if (num_blocks > 0) {
            drain_end = batches_of(0);
        }
    }

    MaybeDeviceZoneScope("reader");  // permanent zone: issue + in-loop retires (CB space waits included)
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const Block b = decode_block(unit_start + blk * unit_stride);
        [[maybe_unused]] const bool trims_col = trim_last_col && b.w.in_first + b.w.in_tiles == tensor_in_w_tiles;
        for (uint32_t p = 0; p < b.n_planes; ++p) {
            // Section p's input plane (3-D: depth tap p of the block's output plane, dD input planes apart).
            const uint32_t plane_page0 =
                (b.plane0 + p * plane_step) * plane_pages + b.h.in_first * tensor_in_w_tiles + b.w.in_first;
            for (uint32_t h0 = 0; h0 < block_in_h_tiles; h0 += in_rows_per_batch) {
                const uint32_t n_rows = batch_valid_rows(h0, b.h.in_tiles);
                if (n_rows == 0) {
                    continue;  // P1 skips the batch too
                }
                if (issued - retired == read_batches_on_wire) {
                    retire();  // frees its transaction id
                }
                if constexpr (reader_writes_values) {
                    // Batch `issued` needs batch issued - D popped by P1; past block `drained`, that is after its P3.
                    while (drained < num_blocks && issued >= drain_end + in_batches_in_flight) {
                        drain_block();
                    }
                }
                // The batches issued but not yet pushed, plus this one (the CB counts the pushed ones).
                cb_reserve_back(cb_in_tiles, (issued - retired + 1) * batch_pages);
                const uint32_t slot = issued % in_batches_in_flight;
                dataflow_kernel_lib::set_read_trid(noc, issued % read_batches_on_wire + 1);
#ifndef ATEN_POOL_SKIP_READ
                uint32_t dst_row = cb_base + slot * batch_pages * in_page_bytes;
                uint32_t row_page = plane_page0 + h0 * tensor_in_w_tiles;
                for (uint32_t r = 0; r < n_rows; ++r) {
                    [[maybe_unused]] const bool last_row =
                        trim_last_row && b.h.in_first + h0 + r == tensor_in_h_tiles - 1;
                    uint32_t dst = dst_row;
                    for (uint32_t c = 0; c < b.w.in_tiles; ++c) {
                        const uint64_t src = x_acc.get_noc_addr(row_page + c);
                        if constexpr (trim_last_row || trim_last_col) {
                            const bool last_col = trims_col && c + 1 == b.w.in_tiles;
                            if (last_row && last_col) {
                                noc_async_read(src, dst, face_bytes);  // face 0
                            } else if (last_row) {
                                noc_async_read(src, dst, 2 * face_bytes);  // faces 0-1: the top 16 rows
                            } else if (last_col) {
                                noc_async_read(src, dst, face_bytes);                                    // face 0
                                noc_async_read(src + 2 * face_bytes, dst + 2 * face_bytes, face_bytes);  // face 2
                            } else {
                                noc_async_read(src, dst, in_page_bytes);
                            }
                        } else {
                            noc_async_read(src, dst, in_page_bytes);
                        }
                        dst += in_page_bytes;
                    }
                    dst_row += row_bytes;
                    row_page += tensor_in_w_tiles;
                }
#endif
                ++issued;
            }
        }
    }
    {
        MaybeDeviceZoneScope("reader_drain");  // the last batches on the wire landing (the read barrier tail)
        while (retired < issued) {
            retire();
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
    if constexpr (reader_writes_values) {
        while (drained < num_blocks) {
            drain_block();
        }
        noc_async_write_barrier();
    }
}
