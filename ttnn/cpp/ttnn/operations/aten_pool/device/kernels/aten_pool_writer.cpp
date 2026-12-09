// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_pool writer (BRISC / NoC1): block operation `store_block`.
//
// For each block this core owns, write its valid output tiles in P3's order (plane, it, jt): one write per tile,
// the CB slot released as soon as the write has left L1 (writes_flushed), one barrier at the end. cb_out_tiles is
// out_tiles_in_flight deep, so P3 packs tile t+1 while tile t drains.
// With indices (Refinement 2), P3 pushes each output tile's int32 indices to cb_out_idx_tiles right after its values;
// the index tile goes to the same page of the index output. Perf 1: with indices the writer drains only the index tiles
// (NoC1) and the reader drains the values (NoC0; aten_pool_out_drain.hpp).
//
// Ragged adaptive axes (Refinement 7, regime ragged_restride; compiled in only for them): before draining a block's
// outputs, the writer re-strides the RM buffer of each ragged axis for its gather pass, a DM <-> compute handshake per
// buffer per block: W (cb_cols_rm, P1 -> cb_cols_rs, P2) and H (cb_wpool_rm and cb_wpool_idx_rm, P2b -> cb_wpool_rs and
// cb_wpool_idx_rs, P3). The writer is idle until P3's first output tile, and the order (W copy, H copy, drain) follows
// the compute's (P1, P2, P2b, P3), so no wait cycles. Raw L1 -> L1 NoC reads of whole RM rows (one per tap row): the
// rows of one tap of an output tile's outputs sit `m` rows apart in the copy and their sources are not evenly spaced,
// so no block-copy helper applies (local_copy_helpers' stateful read pins one source address).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // permanent per-stage zones (free without the profiler)
#include "aten_pool_common.hpp"
#include "aten_pool_out_drain.hpp"  // Perf 1: with indices, the reader drains the values (reader_writes_values)

using namespace aten_pool;

namespace {

// Re-stride one section of a ragged axis (input size n, output size o, largest bin k; rows of row_bytes bytes). In the
// source section (L1 address src) input row r of the axis is row src_row0 + r - TILE * a.in_first, and row
// identity_row holds the identity (the first post tile-row, packed by P1 / P2b). In the copy (dst), output tile t of
// the block, holding m outputs, owns rows 32 k t .. 32 k (t + 1) - 1, and tap b of its output q is row 32 k t + b m +
// q: input row adaptive_start(i) + b of output i = 32 (a.out_tile0 + t) + q, or the identity past the bin's end
// (`identity`; the index copy leaves those rows unwritten: an identity value is never selected). Rows of outputs past
// o are never gathered into a valid output and stay unwritten.
template <uint32_t n, uint32_t o, uint32_t k, uint32_t row_bytes, uint32_t src_row0, uint32_t identity_row>
void restride_section(const AxisBlock& a, uint32_t src, uint32_t dst, bool identity) {
    for (uint32_t t = 0; t < a.out_tiles; ++t) {
        const uint32_t i0 = TILE * (a.out_tile0 + t);
        const uint32_t m = tile_outputs(a.out_tile0 + t, o);
        const uint32_t tap_bytes = m * row_bytes;  // between taps of one output in the copy
        for (uint32_t q = 0; q < m; ++q) {
            const uint32_t lo = adaptive_start(i0 + q, n, o);
            const uint32_t size = adaptive_end(i0 + q, n, o) - lo;
            uint32_t src_row = src + (src_row0 + lo - TILE * a.in_first) * row_bytes;
            uint32_t dst_row = dst + (TILE * k * t + q) * row_bytes;
            for (uint32_t b = 0; b < k; ++b, dst_row += tap_bytes) {
                if (b < size) {
                    noc_async_read_with_state(src_row, dst_row, row_bytes);
                    src_row += row_bytes;
                } else if (identity) {
                    noc_async_read_with_state(src + identity_row * row_bytes, dst_row, row_bytes);
                }
            }
        }
    }
}

// The block's re-stride of one ragged axis: wait for the whole source block (its fifo: every pointer is at the CB
// base), copy its valid sections (n_sections), then hand the copy to the gather pass and release the source.
// `with_twin`: the index buffer twin (same rows) is copied alongside.
template <
    uint32_t n,
    uint32_t o,
    uint32_t k,
    uint32_t row_bytes,
    uint32_t src_section_rows,
    uint32_t dst_section_rows,
    uint32_t src_row0,
    uint32_t identity_row,
    bool with_twin>
void restride_block(
    const AxisBlock& a,
    uint32_t n_sections,
    uint32_t src_cb,
    uint32_t src_pages,
    uint32_t dst_cb,
    uint32_t dst_pages,
    uint32_t src_twin = 0,
    uint32_t twin_src_pages = 0,
    uint32_t dst_twin = 0) {
    cb_wait_front(src_cb, src_pages);
    cb_reserve_back(dst_cb, dst_pages);
    const uint32_t src = get_read_ptr(src_cb);
    const uint32_t dst = get_write_ptr(dst_cb);
    uint32_t twin_src = 0;
    uint32_t twin_dst = 0;
    if constexpr (with_twin) {
        cb_wait_front(src_twin, twin_src_pages);
        cb_reserve_back(dst_twin, dst_pages);
        twin_src = get_read_ptr(src_twin);
        twin_dst = get_write_ptr(dst_twin);
    }
#ifndef ATEN_POOL_SKIP_WRITE
    noc_async_read_set_state(get_noc_addr(src));  // this core: every copy is a self-aimed read
    for (uint32_t p = 0; p < n_sections; ++p) {
        restride_section<n, o, k, row_bytes, src_row0, identity_row>(
            a, src + p * src_section_rows * row_bytes, dst + p * dst_section_rows * row_bytes, true);
        if constexpr (with_twin) {
            restride_section<n, o, k, row_bytes, src_row0, identity_row>(
                a, twin_src + p * src_section_rows * row_bytes, twin_dst + p * dst_section_rows * row_bytes, false);
        }
    }
    noc_async_read_barrier();
#endif
    cb_push_back(dst_cb, dst_pages);
    cb_pop_front(src_cb, src_pages);
    if constexpr (with_twin) {
        cb_push_back(dst_twin, dst_pages);
        cb_pop_front(src_twin, twin_src_pages);
    }
}

// RM row bytes: cb_cols_rm's rows are block_in_h_tiles tiles of x's elements; cb_wpool_rm's block_out_w_tiles tiles of
// 32-bit (32-bit DEST variants) or bfloat16 elements.
constexpr uint32_t cols_row_bytes = block_in_h_tiles * TILE * (in_page_bytes / (TILE * TILE));
constexpr uint32_t wpool_row_bytes = block_out_w_tiles * TILE * (dest_32bit ? 4 : 2);

// Regime global_window (Refinement 8), block operation `store_plane_outputs`: each plane's output is one tile holding
// its average at (0, 0) and zeros elsewhere (the output's tile padding). The writer zeroes gw_out_slots staging tiles
// once, then per plane copies the value (face 0 row s, column 0 of its block's values tile) to (0, 0) of the next
// staging tile and writes that whole tile: one write per plane, the slots a ring flushed per lap (only once a core owns
// more planes than slots). GW_ZERO_FIRST: the zero body of every output tile (all but its head, the first 64 B) is
// written up front from one zeroed staging tile, since it needs no value (GW_READER_BODY_STRIDE: some by the reader, on
// NoC0), and each value's head follows as the values arrive; the two writes touch disjoint bytes. The value moves by a
// 32-bit RISC store: bfloat16 keeps column 1's half 0 (the output's padding).
template <typename Accessor>
void store_plane_outputs(const Accessor& out_acc, uint32_t unit_start, uint32_t num_planes, uint32_t unit_stride) {
    constexpr bool bf16 = out_page_bytes == TILE * TILE * 2;
    // Zero-first: staging tile 0 is the body source and the ring's slots are heads (64 B) after it; else whole tiles.
    constexpr uint32_t ring_base = gw_zero_first ? out_page_bytes : 0;
    constexpr uint32_t slot_bytes = gw_zero_first ? gw_head_bytes : out_page_bytes;
    const Noc noc;
    CircularBuffer staging_cb(cb_gw_out_staging);
    const uint32_t staging = get_write_ptr(cb_gw_out_staging);
    if constexpr (gw_zero_first) {  // the body tile first, so the body writes start before the ring is zeroed
        noc.async_write_zeros(staging_cb, out_page_bytes);
        noc.write_zeros_l1_barrier();
#ifndef ATEN_POOL_SKIP_WRITE
        uint32_t plane = unit_start;
        for (uint32_t i = 0; i < num_planes; ++i, plane += unit_stride) {
            if (!gw_reader_writes_body(i)) {
                noc_async_write(
                    staging + gw_head_bytes,
                    out_acc.get_noc_addr(plane) + gw_head_bytes,
                    out_page_bytes - gw_head_bytes);
            }
        }
#endif
    }
    noc.async_write_zeros(staging_cb, gw_out_slots * slot_bytes, {.offset_bytes = ring_base});
    noc.write_zeros_l1_barrier();
    uint32_t values = 0;
    uint32_t plane = unit_start;
    for (uint32_t i = 0; i < num_planes; ++i, plane += unit_stride) {
        const uint32_t s = i % gw_planes_per_tile;
        if (s == 0) {
            cb_wait_front(cb_gw_values, 1);
            invalidate_l1_cache();  // the packer wrote the values
            values = get_read_ptr(cb_gw_values);
        }
        const uint32_t slot = i % gw_out_slots;
        if (slot == 0 && i > 0) {
            noc_async_writes_flushed();  // the ring's previous lap has left L1
        }
        const uint32_t dst = staging + ring_base + slot * slot_bytes;
        uint32_t v = *reinterpret_cast<volatile uint32_t*>(values + s * gw_face_row_bytes);
        if constexpr (bf16) {
            v &= 0xFFFF;  // column 0's bfloat16; column 1 is padding (0)
        }
        *reinterpret_cast<volatile uint32_t*>(dst) = v;
        asm volatile("fence" ::: "memory");  // the store reaches L1 before the NoC reads the tile
#ifndef ATEN_POOL_SKIP_WRITE
        noc_async_write(dst, out_acc.get_noc_addr(plane), slot_bytes);
#endif
        if (s + 1 == gw_planes_per_tile || i + 1 == num_planes) {
            cb_pop_front(cb_gw_values, 1);
        }
    }
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<num_shared_ct_args>();
    [[maybe_unused]] constexpr auto idx_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    if constexpr (global_window) {
        const auto out_acc =
            TensorAccessor(out_args, get_common_arg_val<uint32_t>(writer_common::OUT_ADDR), out_page_bytes);
        MaybeDeviceZoneScope("GW_writer");
        store_plane_outputs(
            out_acc,
            get_arg_val<uint32_t>(core_rt::UNIT_START),
            get_arg_val<uint32_t>(core_rt::NUM_UNITS),
            get_common_arg_val<uint32_t>(writer_common::UNIT_STRIDE));
        return;
    }

    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    const uint32_t unit_start = get_arg_val<uint32_t>(core_rt::UNIT_START);
    const uint32_t num_blocks = get_arg_val<uint32_t>(core_rt::NUM_UNITS);
    [[maybe_unused]] const uint32_t idx_addr = get_common_arg_val<uint32_t>(writer_common::IDX_ADDR);
    const uint32_t unit_stride = get_common_arg_val<uint32_t>(writer_common::UNIT_STRIDE);  // units between blocks

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    [[maybe_unused]] const auto idx_acc = TensorAccessor(idx_args, idx_addr, idx_page_bytes);
    constexpr uint32_t plane_pages = tensor_out_h_tiles * tensor_out_w_tiles;

    MaybeDeviceZoneScope("writer");  // permanent zone: the whole drain, its waits on P3 included
    {
        // Permanent zone: idle until P3's first output tile (the read + P1..P3 latency of the first block). Ragged
        // re-strides run before it, so it is taken only without them.
        MaybeDeviceZoneScope("writer_wait_first");
        if (!ragged_w && !ragged_h && num_blocks > 0) {
            if constexpr (reader_writes_values) {
                cb_wait_front(cb_out_idx_tiles, 1);
            } else {
                cb_wait_front(cb_out_tiles, 1);
            }
        }
    }
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const Block b = decode_block(unit_start + blk * unit_stride);
        if constexpr (ragged_w) {  // P1 -> P2: cb_cols_rm's rows are input columns
            restride_block<
                W,
                OW,
                kW,
                cols_row_bytes,
                TILE * block_cols_rm_tile_rows,
                TILE * rs_tile_rows_w,
                TILE * pre_tile_rows_w,
                TILE*(pre_tile_rows_w + block_in_w_tiles),
                false>(b.w, b.n_planes, cb_cols_rm, alias_pages, cb_cols_rs, cols_rs_pages);
        }
        if constexpr (ragged_h) {  // P2b -> P3: cb_wpool_rm's rows are input rows (and their indices)
            restride_block<
                H,
                OH,
                kH,
                wpool_row_bytes,
                TILE * block_wpool_rm_tile_rows,
                TILE * rs_tile_rows_h,
                TILE * pre_tile_rows_h,
                TILE*(pre_tile_rows_h + block_in_h_tiles),
                with_indices>(
                b.h,
                b.n_planes,
                cb_wpool_rm,
                alias_pages_wpool,
                cb_wpool_rs,
                wpool_rs_pages,
                cb_wpool_idx_rm,
                wpool_rm_pages,
                cb_wpool_idx_rs);
        }
        for (uint32_t q = 0; q < b.n_out_planes; ++q) {  // 3-D: the one output plane its sections fold into
            const uint32_t plane_page0 = (b.out_plane0 + q) * plane_pages;
            // P3's order (Refinement 9): the block's tiles row-major, from tile out_rotation(...) on, cyclically.
            const uint32_t n_tiles = b.h.out_tiles * b.w.out_tiles;
            const uint32_t rot = out_rotation(b.out_plane0 + q, n_tiles);
            uint32_t it = rot / b.w.out_tiles;
            uint32_t jt = rot % b.w.out_tiles;
            for (uint32_t k = 0; k < n_tiles; ++k) {
                {
                    [[maybe_unused]] const uint32_t row_page0 =
                        plane_page0 + (b.h.out_tile0 + it) * tensor_out_w_tiles + b.w.out_tile0;
                    if constexpr (!reader_writes_values) {  // with indices the reader writes the values (Perf 1)
                        cb_wait_front(cb_out_tiles, 1);
#ifndef ATEN_POOL_SKIP_WRITE
                        noc_async_write(
                            get_read_ptr(cb_out_tiles), out_acc.get_noc_addr(row_page0 + jt), out_page_bytes);
                        noc_async_writes_flushed();
#endif
                        cb_pop_front(cb_out_tiles, 1);
                    }
                    if constexpr (with_indices) {
                        cb_wait_front(cb_out_idx_tiles, 1);
#ifndef ATEN_POOL_SKIP_WRITE
                        noc_async_write(
                            get_read_ptr(cb_out_idx_tiles), idx_acc.get_noc_addr(row_page0 + jt), idx_page_bytes);
                        noc_async_writes_flushed();
#endif
                        cb_pop_front(cb_out_idx_tiles, 1);
                    }
                }
                if (++jt == b.w.out_tiles) {
                    jt = 0;
                    if (++it == b.h.out_tiles) {
                        it = 0;
                    }
                }
            }
        }
    }
    {
        MaybeDeviceZoneScope("writer_barrier");  // the last writes leaving
        noc_async_write_barrier();
    }
}
