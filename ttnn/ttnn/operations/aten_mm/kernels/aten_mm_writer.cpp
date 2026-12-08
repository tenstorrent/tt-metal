// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm writer (BRISC, NoC1) — block operations `deliver_a_panel` (A multicast only) and `store_block`.
//
// deliver_a_panel (regime bf16_out2d_mcast, Refinement 3; only when the host attaches the `a_mcast` channels, i.e.
// every core owns exactly one block, a block-row spans > 1 block and the A K-panel fits L1). A does not vary with n,
// so the cores of a block-row — a run of num_blocks_n consecutive cores — need the same A. cb_a_chunk then holds
// the core's whole A K-panel (num_k_chunks windows at the reader's nominal slot layout, every slot written once),
// and this kernel, not the reader, produces it, in a_mcast_slices (S) slices of whole K windows (slice s = windows
// [s * num_k_chunks / S, (s + 1) * num_k_chunks / S)), each on its own Flag channel s (bf16_a_multi_injector):
//   injector (the group's first core): issues every slice's DRAM reads up front (slice s tagged with transaction id
//     s + 1, so the DRAM latency is paid once), then per slice: waits for its reads, applies the A K-pad zero-fill
//     (K % 32 != 0), and multicasts it into the same CB address of every other core of the group;
//   receiver: waits for each slice's data-ready flag in turn.
// Every core pushes a slice's windows to compute as soon as it has the slice (compute starts on window 0, not after
// the whole panel). The slots are single-use, so there is no readiness handshake, no core ever waits on another core's
// progress, and a send need not wait for its source to be read out (SourceL1Guard::CallerManaged: the kernel's last
// write barrier retires the multicasts). All of it runs on NoC1, which the B stream mostly avoids (the reader's NoC1
// share opens only after this core's panel has landed), and this RISC is otherwise idle until the output exists.
// Measured: A on the reader's NoC0 paid 2-10 us of multicast time and a 3.9 us panel read in the B-response traffic.
//
// transpose_a_slice (bfloat16 with transpose_a; injector only): the panel carries STORED tiles; before a slice's send,
// this kernel hands it to its own compute through cb_a_stored (alias of cb_a_chunk: pushed up to the slice's end),
// which transposes it in place and answers with one cb_a_token page; the slice then travels as LOGICAL tiles, so no
// core transposes A in its matmul loop (measured prefill^T 25.8 -> 20.4 us). The token wait of slice s overlaps the
// reads of slice s + 1.
//
// send_partial (regime bf16_splitk_combine, Refinement 5, and the float32 engine's fp32_split_k; split-K peers only):
// instead of storing, the core hands its block's fp32 partial to its parent — one NoC write of bm*bn fp32 tiles from
// the partial CB (bfloat16: cb_partial_acc; float32: cb_out_block, which the engine packs its fp32 sum into) into the
// parent's cb_partial_gather slot, a write barrier, then one increment of the parent's semaphore. bfloat16: the parent
// is the block's root and the slot the peer's K slice; float32: the parent and slot come from the block's combine
// tree. The parent's reader counts its children's increments before its compute reads the slots. Stream-K
// (fp32_stream_k): a core whose run starts inside a block sends its FIRST segment (that block's K tail) this way and
// stores its later segments' blocks.
//
// store_block, row slab (fp32_row_split): the core packed ONE 1 x bn tile row holding its padded block rows
// [row_begin, row_end) (at most 32); each output tile row of the block gets the rows of it that fall in the slab, at
// the same row offsets, as face-row runs (write_tile_rows: rows 0-15 are faces 0 / 1, rows 16-31 faces 2 / 3; at most
// three NoC writes per tile). Other cores write the other rows of the same pages (disjoint byte ranges). Raw NoC API
// by necessity: no helper writes a byte range of a page (TensorAccessor::get_noc_addr(page, offset) + noc_async_write).
//
// store_block: for each output block this core owns, drain cb_out_block one block-row (bn tiles, TileRowMajor) at
// a time: one wait_front(bn), the row's valid tiles written back to back, one flush, one pop_front(bn). Ragged block
// edges: rows / columns past the tensor are never written, but every wait / pop stays at the nominal bn so the CB
// ring closes exactly once per block.
//
// B NoC balance: the reader (NCRISC) issues part of its B stream on this RISC's NoC1, which advances NoC1's
// read-response counter behind this RISC's back; both exits re-sync this RISC's NoC1 read count from the NIU so the
// firmware's end-of-kernel idle check holds. Safe without a handshake: every reader read landed before the reader
// pushed its last window, which precedes this core's output (store) or partial (send_partial), and this RISC has no
// read of its own in flight at either exit.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "api/dataflow/noc_semaphore.h"
#include "aten_mm_dataflow_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

using namespace aten_mm;

namespace {

// The panel slices' channels: slice s travels on the s-th of N Flag channels the host attached back to back from the
// `a_mcast` offsets (each a fixed-sender ttnn.Mcast of the same groups). N = 0: no multicast (nothing instantiated).
// Helper bypass (ergonomics, not capability): McastArgs decodes ONE channel; N channels are N decoders chained by
// their next-offset methods, indexed at runtime here.
template <uint32_t CT, uint32_t RT, uint32_t N>
struct APanelSliceChannels {
    using Head = dataflow_kernel_lib::McastArgs<CT, RT>;
    using Next = APanelSliceChannels<Head::next_compile_time_args_offset(), Head::next_runtime_args_offset(), N - 1>;
    // Multicast [l1, l1 + bytes) into the same address of the group's cores on channel `slice`. The panel's slots are
    // single-use and never rewritten after their send, and the channel's flag has one writer: no source guard.
    static void send(uint32_t slice, const Noc& noc, uint32_t l1, uint32_t bytes) {
        if (slice == 0) {
            constexpr Head channel{};
            channel.sender(noc).template send<dataflow_kernel_lib::SourceL1Guard::CallerManaged>(l1, l1, bytes);
        } else {
            Next::send(slice - 1, noc, l1, bytes);
        }
    }
    static void receive(uint32_t slice, const Noc& noc) {
        if (slice == 0) {
            constexpr Head channel{};
            channel.receiver(noc).receive();
        } else {
            Next::receive(slice - 1, noc);
        }
    }
};
template <uint32_t CT, uint32_t RT>
struct APanelSliceChannels<CT, RT, 0> {
    static void send(uint32_t, const Noc&, uint32_t, uint32_t) {}
    static void receive(uint32_t, const Noc&) {}
};

// Row slab (fp32_row_split): padded rows [lo, hi) of the packed tile at l1_tile into output page `page`, at the same
// offsets. TILE layout: rows 0-15 are faces 0 / 1, rows 16-31 faces 2 / 3; a face row is face_bytes / 16 contiguous
// bytes, so a row range is one contiguous run per face, and the runs of faces 1 and 2 (and of all four on a whole
// half) join: at most three NoC writes per tile, one on a whole tile.
template <typename Accessor>
FORCE_INLINE void write_tile_rows(
    const Accessor& acc, uint32_t page, uint32_t l1_tile, uint32_t tile_bytes, uint32_t lo, uint32_t hi) {
    constexpr uint32_t FACE_ROWS = 16;
    const uint32_t face_bytes = tile_bytes / 4;
    const uint32_t row_bytes = face_bytes / FACE_ROWS;
    uint32_t run_lo = 0, run_hi = 0;  // pending contiguous byte run of the tile
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t face_row0 = (f / 2) * FACE_ROWS;
        const uint32_t flo = lo > face_row0 ? lo - face_row0 : 0;
        const uint32_t fhi = hi > face_row0 ? (hi - face_row0 < FACE_ROWS ? hi - face_row0 : FACE_ROWS) : 0;
        if (flo >= fhi) {
            continue;
        }
        const uint32_t b0 = f * face_bytes + flo * row_bytes;
        const uint32_t b1 = f * face_bytes + fhi * row_bytes;
        if (run_hi > run_lo && b0 == run_hi) {
            run_hi = b1;
            continue;
        }
        if (run_hi > run_lo) {
            noc_async_write(l1_tile + run_lo, acc.get_noc_addr(page, run_lo), run_hi - run_lo);
        }
        run_lo = b0;
        run_hi = b1;
    }
    if (run_hi > run_lo) {
        noc_async_write(l1_tile + run_lo, acc.get_noc_addr(page, run_lo), run_hi - run_lo);
    }
}

// B NoC balance: see the header comment.
FORCE_INLINE void resync_noc_reads_after_reader() {
    noc_reads_num_issued[noc_index] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
}

}  // namespace

void kernel_main() {
    // Block grid (shared with the reader).
    constexpr uint32_t bm = get_compile_time_arg_val(0);
    constexpr uint32_t bn = get_compile_time_arg_val(1);
    constexpr uint32_t num_blocks_m = get_compile_time_arg_val(2);
    constexpr uint32_t num_blocks_n = get_compile_time_arg_val(3);
    constexpr uint32_t group_m_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tensor_n_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t c_batch_stride_tiles = get_compile_time_arg_val(6);
    // CB ids: single source of truth is the host (aten_mm_program_descriptor.py, CB_*).
    constexpr uint32_t cb_out_block = get_compile_time_arg_val(7);
    // A K-panel (used only with the A multicast channel): the reader's K streaming and A layout.
    constexpr uint32_t tensor_k_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t k_chunk_tiles = get_compile_time_arg_val(9);
    constexpr uint32_t a_batch_stride_tiles = get_compile_time_arg_val(10);
    // The CB the panel lands in (cb_a_chunk): STORED tiles with transpose_a on the float32 engine (it reads them
    // transposed); LOGICAL tiles on bfloat16 (the injector's compute transposed each slice before its send).
    constexpr uint32_t cb_a_chunk = get_compile_time_arg_val(11);
    constexpr uint32_t k_pad_valid = get_compile_time_arg_val(12);
    constexpr bool transpose_a = get_compile_time_arg_val(13) != 0;  // A stored (..., K, M) (Refinement 4)
    constexpr uint32_t m_tiles_per_image = get_compile_time_arg_val(14);
    // Split-K (Refinement 5): a peer's fp32 partial CB (cb_partial_acc; the float32 engine's cb_out_block), K slices
    // per block (1: no split), the gather CB (same L1 address on every core) and the gather semaphore.
    constexpr uint32_t cb_partial_acc = get_compile_time_arg_val(15);
    constexpr uint32_t num_k_slices = get_compile_time_arg_val(16);
    constexpr uint32_t cb_partial_gather = get_compile_time_arg_val(17);
    constexpr uint32_t sem_partial_gather = get_compile_time_arg_val(18);
    // Panel slices (one channel each; 0: no A multicast) and, bfloat16 transpose_a, the injector's per-slice transpose
    // hand-off: the stored slice to its compute through the alias cb_a_stored, the "transposed" token back on
    // cb_a_token.
    constexpr uint32_t a_mcast_slices = get_compile_time_arg_val(19);
    constexpr bool transpose_a_slice = get_compile_time_arg_val(20) != 0;
    constexpr uint32_t cb_a_stored = get_compile_time_arg_val(21);
    constexpr uint32_t cb_a_token = get_compile_time_arg_val(22);
    constexpr auto out_args = TensorAccessorArgs<23>();
    constexpr auto a_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    // A multicast channels along block-rows: the first one (slice 0) attached by the host (ttnn.Mcast), the others
    // right after it, or absent (ABSENT tag -> !active, a_mcast_slices = 0).
    constexpr uint32_t a_mcast_ct_offset = get_named_compile_time_arg_val("a_mcast_ct_offset");
    constexpr uint32_t a_mcast_rt_offset = get_named_compile_time_arg_val("a_mcast_rt_offset");
    constexpr auto a_mcast = dataflow_kernel_lib::McastArgs<a_mcast_ct_offset, a_mcast_rt_offset>();
    static_assert(a_mcast.active == (a_mcast_slices > 0), "aten_mm: one panel slice per attached A channel");
    using ASlices [[maybe_unused]] = APanelSliceChannels<a_mcast_ct_offset, a_mcast_rt_offset, a_mcast_slices>;

    constexpr uint32_t blocks_per_group = num_blocks_m * num_blocks_n;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_start = get_arg_val<uint32_t>(1);
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const uint32_t a_addr = get_arg_val<uint32_t>(3);
    [[maybe_unused]] const uint32_t k_tile_begin = get_arg_val<uint32_t>(4);
    [[maybe_unused]] const uint32_t k_tile_end = get_arg_val<uint32_t>(5);
    [[maybe_unused]] const uint32_t num_k_chunks = get_arg_val<uint32_t>(6);
    [[maybe_unused]] const uint32_t last_k_chunk_tiles = get_arg_val<uint32_t>(7);
    [[maybe_unused]] const uint32_t k_slice_role = get_arg_val<uint32_t>(8);  // K_SLICE_* (aten_mm_split_k.hpp)
    // Row slab (fp32_row_split): this core's padded block rows [row_begin, row_end) (at most 32), packed as ONE 1 x bn
    // tile row (row r of every output tile row of the block at row r); 0 / bm * 32 and unfolded otherwise.
    const uint32_t row_begin = get_arg_val<uint32_t>(12);
    const uint32_t row_end = get_arg_val<uint32_t>(13);
    const bool row_slabs = get_arg_val<uint32_t>(14) != 0;

    // ---- deliver_a_panel (A multicast channels only) ----
    if constexpr (a_mcast_slices > 0) {
        ASSERT(num_blocks_this_core == 1);  // the host attaches the channels only to one-block-per-core splits

        constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
        // The core's K slice in windows (== cb_a_chunk capacity, or fewer on a shorter last split-K slice; the group
        // shares it, so the injector and its receivers cut the same slices, and skip the same empty ones).
        const uint32_t a_panel_tiles = num_k_chunks * a_window_tiles;
        const uint32_t a_tile_bytes = get_tile_size(cb_a_chunk);
        const uint32_t a_window_bytes = a_window_tiles * a_tile_bytes;
        auto slice_window = [&](uint32_t slice) { return a_slice_first_window<a_mcast_slices>(slice, num_k_chunks); };

        const Noc noc;
        const CircularBuffer a_cb(cb_a_chunk);
        cb_reserve_back(cb_a_chunk, a_panel_tiles);
        const uint32_t a_panel_l1 = get_write_ptr(cb_a_chunk);

        if (a_mcast.can_send()) {  // the group's injector (fixed sender of every slice channel)
            const uint32_t m_block = (block_start / num_blocks_n) % num_blocks_m;
            const uint32_t batch_group = block_start / blocks_per_group;
            const uint32_t m0 = m_block * bm;
            const uint32_t valid_rows = (group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm;
            const uint32_t a_group_base_page = batch_group * a_batch_stride_tiles;
            const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
            const bool core_holds_k_pad = (k_pad_valid != 0) && (k_tile_end == tensor_k_tiles);
            KPadTilePlan a_k_pad_plan{};
            if constexpr (k_pad_valid != 0) {
                a_k_pad_plan = make_a_k_pad_plan(a_tile_bytes, k_pad_valid, transpose_a);
            }
            {
                // Every slice's reads on the wire up front (slice s tagged s + 1; the K-pad tile's NoC zeros of the
                // last window are not counted per id: that slice is retired by a full barrier).
                MaybeDeviceZoneScope("writer_a_slice_reads");  // issue only
                for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                    dataflow_kernel_lib::set_read_trid(noc, slice + 1);
                    for (uint32_t chunk = slice_window(slice); chunk < slice_window(slice + 1); ++chunk) {
#ifndef ATEN_MM_ABLATE_A_READ  // perf-only ablation (host PERF_ABLATION_DEFINES): A payload skipped, sync kept
                        const bool last_chunk = chunk == num_k_chunks - 1;
                        load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                            a_acc,
                            a_panel_l1 + chunk * a_window_bytes,
                            a_tile_bytes,
                            a_group_base_page,
                            m0,
                            valid_rows,
                            k_tile_begin + chunk * k_chunk_tiles,
                            last_chunk ? last_k_chunk_tiles : k_chunk_tiles,
                            core_holds_k_pad && last_chunk,
                            a_k_pad_plan,
                            noc,
                            a_cb);
#endif
                    }
                }
                dataflow_kernel_lib::set_read_trid(noc, 0);  // untagged again (NCRISC's NoC1 B reads share this buffer)
            }
            // Multicast slice `slice` (logical or float32-stored tiles by now) and push its windows here.
            auto send_slice = [&](uint32_t slice) {
                const uint32_t w0 = slice_window(slice), w1 = slice_window(slice + 1);
#ifndef ATEN_MM_ABLATE_A_MCAST  // perf-only ablation: no A multicast (receivers push their slots unfilled)
                ASlices::send(slice, noc, a_panel_l1 + w0 * a_window_bytes, (w1 - w0) * a_window_bytes);
#endif
                cb_push_back(cb_a_chunk, (w1 - w0) * a_window_tiles);
            };
            MaybeDeviceZoneScope("writer_a_slice_sends");  // per slice: its reads landing, (transpose), its send
            uint32_t pending = a_mcast_slices;             // transpose_a_slice: the slice its compute is transposing
            for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                const uint32_t w0 = slice_window(slice), w1 = slice_window(slice + 1);
                if (w0 == w1) {
                    continue;  // a shorter split-K slice: fewer windows than slices
                }
                if (core_holds_k_pad && w1 == num_k_chunks) {
                    noc_async_read_barrier();
                    if constexpr (k_pad_valid != 0) {
                        zero_a_k_pad_partial_cols<k_chunk_tiles>(
                            a_panel_l1 + (num_k_chunks - 1) * a_window_bytes,
                            a_tile_bytes,
                            valid_rows,
                            last_k_chunk_tiles - 1,
                            a_k_pad_plan);
                    }
                } else {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, slice + 1);
                }
                if constexpr (transpose_a_slice) {
                    // Hand the stored slice to compute (the alias's front stays at the panel base: push up to the
                    // slice's end); send the previous slice once compute has transposed it.
                    cb_reserve_back(cb_a_stored, (w1 - w0) * a_window_tiles);
                    cb_push_back(cb_a_stored, (w1 - w0) * a_window_tiles);
                    if (pending < a_mcast_slices) {
                        cb_wait_front(cb_a_token, 1);
                        cb_pop_front(cb_a_token, 1);
                        send_slice(pending);
                    }
                    pending = slice;
                } else {
                    send_slice(slice);
                }
            }
            if constexpr (transpose_a_slice) {
                cb_wait_front(cb_a_token, 1);
                cb_pop_front(cb_a_token, 1);
                send_slice(pending);
            }
        } else {
            MaybeDeviceZoneScope("writer_a_mcast_recv");  // waiting for the injector's slices (reads + sends)
            for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                const uint32_t w0 = slice_window(slice), w1 = slice_window(slice + 1);
                if (w0 == w1) {
                    continue;
                }
#ifndef ATEN_MM_ABLATE_A_MCAST
                ASlices::receive(slice, noc);
#endif
                cb_push_back(cb_a_chunk, (w1 - w0) * a_window_tiles);
            }
        }
    }

    // ---- send_partial (split-K peer / stream-K: the core's FIRST segment, a block's K tail): the block's fp32 partial
    // into its parent's gather slot, then the parent's semaphore; the core's later segments (stream-K) are stored ----
    uint32_t first_stored = 0;
    if constexpr (num_k_slices > 1) {
        if (k_slice_role == K_SLICE_PEER) {
            MaybeDeviceZoneScope("writer_send_partial");  // includes waiting for this core's partial (compute)
            const uint32_t root_x = get_arg_val<uint32_t>(9);
            const uint32_t root_y = get_arg_val<uint32_t>(10);
            const uint32_t gather_slot = get_arg_val<uint32_t>(11);  // this peer's slot in its parent's gather CB
            first_stored = 1;
            constexpr uint32_t block_tiles = bm * bn;
            const uint32_t partial_bytes = block_tiles * get_tile_size(cb_partial_acc);
            // cb_partial_gather is allocated identically on every core and this RISC never advances its own view of
            // it (a tree node's reader / compute do, for its children): its base here is the parent's gather base.
            const uint32_t root_slot_l1 = get_write_ptr(cb_partial_gather) + gather_slot * partial_bytes;
            const Noc noc;
            Semaphore<> gathered(sem_partial_gather);
            cb_wait_front(cb_partial_acc, block_tiles);
            noc_async_write(get_read_ptr(cb_partial_acc), get_noc_addr(root_x, root_y, root_slot_l1), partial_bytes);
            noc_async_write_barrier();  // the partial has landed before the root can count it
            gathered.up(noc, root_x, root_y, 1);
            noc_async_atomic_barrier();  // the increment must not be in flight when the kernel ends
            cb_pop_front(cb_partial_acc, block_tiles);
        }
    }

    // ---- store_block ----
    const uint32_t tile_bytes = get_tile_size(cb_out_block);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    for (uint32_t i = first_stored; i < num_blocks_this_core; ++i) {
        const uint32_t block_id = block_start + i;
        const uint32_t n_block = block_id % num_blocks_n;
        const uint32_t m_block = (block_id / num_blocks_n) % num_blocks_m;
        const uint32_t batch_group = block_id / blocks_per_group;

        const uint32_t m0 = m_block * bm;
        const uint32_t n0 = n_block * bn;
        const uint32_t valid_rows = (group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm;
        const uint32_t valid_cols = (tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn;
        const uint32_t c_group_base_page = batch_group * c_batch_stride_tiles;

        // store_block: bm block-rows of bn tiles. Zone: occupancy (includes waiting on compute's output rows).
        MaybeDeviceZoneScope("writer_store_block");
        if (row_slabs) {
            // One packed tile row: its rows [row_begin, row_end) land in the output tile rows of the block they belong
            // to (padded rows too: every padded row of a block belongs to exactly one slab).
            cb_wait_front(cb_out_block, bn);
            const uint32_t l1_row = get_read_ptr(cb_out_block);
            for (uint32_t r = 0; r < valid_rows; ++r) {
                const uint32_t t0 = r * 32;
                const uint32_t lo = row_begin > t0 ? row_begin - t0 : 0;
                const uint32_t hi = row_end > t0 ? (row_end - t0 < 32 ? row_end - t0 : 32) : 0;
                if (lo >= hi) {
                    continue;
                }
                const uint32_t row_page = c_group_base_page + (m0 + r) * tensor_n_tiles + n0;
#ifndef ATEN_MM_ABLATE_STORE
                for (uint32_t c = 0; c < valid_cols; ++c) {
                    write_tile_rows(out_acc, row_page + c, l1_row + c * tile_bytes, tile_bytes, lo, hi);
                }
#else
                (void)row_page;
#endif
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_block, bn);
            continue;
        }
        for (uint32_t r = 0; r < bm; ++r) {
            cb_wait_front(cb_out_block, bn);
            if (r < valid_rows) {
                const uint32_t l1_row = get_read_ptr(cb_out_block);
                const uint32_t row_page = c_group_base_page + (m0 + r) * tensor_n_tiles + n0;
#ifndef ATEN_MM_ABLATE_STORE  // perf-only ablation (host PERF_ABLATION_DEFINES): output payload skipped
                for (uint32_t c = 0; c < valid_cols; ++c) {
                    noc_async_write_page(row_page + c, out_acc, l1_row + c * tile_bytes);
                }
#else
                (void)row_page;
                (void)l1_row;
#endif
                noc_async_writes_flushed();  // the row's L1 source may be reused once flushed
            }
            cb_pop_front(cb_out_block, bn);
        }
    }
    {
        MaybeDeviceZoneScope("writer_final_barrier");
        noc_async_write_barrier();
    }
    resync_noc_reads_after_reader();
}
