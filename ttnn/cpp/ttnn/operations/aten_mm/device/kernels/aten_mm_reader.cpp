// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm reader (NCRISC, NoC0) — block operation `load_block_operands`.
//
// For each output block (batch_group, m_block, n_block) this core owns, stream the block's whole
// K range [k_tile_begin, k_tile_end) as `num_k_chunks` windows. One window =
//   A: bm x k_chunk_tiles tiles  (slot r * k_chunk_tiles + k)   -> cb_a_in (cb_a_chunk, or its alias cb_a_stored)
//   B: k_chunk_tiles x bn tiles  (slot k * bn + c)              -> cb_b_chunk
// Both operands' reads are issued back to back behind ONE read barrier per window and NoC. The slot strides stay
// at the nominal k_chunk_tiles / bn on the ragged last K window and on ragged block edges (mechanism cap
// C4), and every push is the nominal window: only valid tiles are read, padding slots stay stale and only
// ever feed output tiles the writer skips (or K steps the compute does not run).
//
// Each operand's window fetch is its own function (load_a_window / load_b_window) into a CB at the same
// L1 address on every core.
//
// A multicast along block-rows (regime bf16_out2d_mcast, Refinement 3): when the host attaches the A channel
// (`a_from_writer`), A is delivered by the WRITER kernel (BRISC, NoC1) — the group's injector reads the A K-panel
// once and multicasts it — and this reader streams B only, never waiting on A. Otherwise this reader also reads
// its own A, window by window, exactly as before.
//
// B multicast along block-columns (deliver_b_panel, regime bf16_out2d_mcast2d, Refinement 7b): when the host maps block
// (m, n) to core (n, m) (or (m, n)) of a sub-grid and attaches the `b_mcast` channels, the cores of a block-column —
// one row or column of the sub-grid, one multicast rectangle — need the same B, so cb_b_chunk holds the core's whole B
// K-panel (num_k_chunks windows at the nominal slot layout, every slot written once) and the column's injector (its
// m_block 0 core) reads it from DRAM once and multicasts it on this RISC's NoC0, in b_mcast_slices slices of whole K
// windows, one Flag channel each: every slice's reads issued up front (slice s tagged with transaction id s + 1), then
// per slice: its reads landed, the B K-pad fix-up (K % 32 != 0, the last slice), its send, its windows pushed.
// Receivers push a slice's windows as soon as its flag arrives. Single-use slots: no readiness handshake, nobody waits
// on another core's progress. The block's bias row tiles are this core's own reads (transaction id S + 1, issued
// first). The A channel runs along block-rows on the writer as before, so A and B each cross DRAM once.
//
// read_a_panel (2D map, A injector, a_read_slices > 0): the A panel's DRAM reads leave from this RISC on NoC0, the
// DRAM-read NoC (on NoC1 the read routes wrap against the bank geometry: measured ~200 GB/s aggregate for the
// block-rows' injectors whatever their count), straight into cb_a_chunk's slots (the writer owns the CB's FIFO and
// reserved the same bytes); per A slice (transaction id S_b + 2 + s) this RISC hands one cb_a_landed token to the
// writer once the slice landed (and its K padding is zeroed), and the writer multicasts it on NoC1 as before. The
// slices are row slices of the whole-K panel (APanel), a_read_ahead of them in flight ahead of the one awaited
// (up-front issue blocks on the NoC's outstanding-read credits); with K padding they are read one at a time (a full
// barrier retires the K-pad NoC zeros). a_read_after_b (compute-bound blocks): the first A reads leave only once this
// core's B panel is complete, so the B multicast has NoC0 to itself and compute starts earlier. a_read_split = 2
// (parked): the even slices here, the odd ones by the writer on NoC1.
//
// stream_a_rows (2D map with streamed rows, Refinement 7c, a_stream_depth > 0 with b_mcast_slices > 0): the whole-K A
// panel does not fit, so after deliver_b_panel (B resident) the block-row's A travels in row slices of whole K
// (a_stream_slice_rows rows, the last one shorter) through a ring of a_stream_depth slots of cb_a_chunk: slice i in
// slot i % depth, on ring channel i % depth (a_stream: Flag data-ready + a readiness handshake). The injector reserves
// the slot (its compute freed it), reads the slice on NoC0 and sends it once every receiver acked a free slot
// (SourceL1Guard: the send returns once the source was read out, since the slot is rewritten depth slices later); a
// receiver reserves its slot, acks and waits for the data. Every core pushes the slice as soon as it has it. Optional
// read-ahead (a_stream_ahead: slices read into free slots ahead of the one sent; measured slower, default 0).
//
// stream_k_windows (K-streamed 2D map, Refinement 7c, b_stream_depth > 0): not even B's whole-K panel fits, so both
// operands travel in K windows: per window, A's bm x kw window along the block-row (ring a_stream_depth) and B's kw x
// bn window along the block-column (ring b_stream_depth, the b_mcast channels as ring slots), A before B on every core;
// the compute accumulates the windows in its fp32 partial (the 1D path). A core may run S consecutive blocks of its
// block-row (wide N): its windows run on across them, A re-read and re-sent for every block. With transpose_a the
// windows carry STORED tiles (cb_a_stored) and every core's compute transposes its own (transpose_a_window).
//
// K-pad zero-fill (alignment = non_aligned, op_design.md → Dataflow Strategy (R3)). When K % 32 != 0, K tile
// Kt-1 of each operand carries padding positions k >= K % 32 whose contents are undefined (any finite value
// or NaN), and garbage x garbage would leak into every valid output, so both operands' K padding is zeroed in
// L1 before the window is pushed: A tile columns k >= K % 32; B tile rows k >= K % 32 (columns of the stored
// tile with transpose_b). Only the window holding K tile Kt-1 does this (once per block), and only for the
// block's valid A rows / B columns (stale slots feed only output tiles the writer skips). M / N padding is
// never masked: it only feeds output padding. Compile-time gated on K % 32 != 0: aligned K costs nothing.
//
// transpose_a (Refinement 4): A is stored (..., K, M); the stored tile (k, m) is read into the logical slot (m, k)
// (page img * Mt * Kt + k * Mt + m) and its K padding is the stored tile's ROWS k >= K % 32 (NoC zeros only). The
// window carries stored tiles; the compute kernel transposes them in its own L1 (bfloat16: cb_a_in is cb_a_stored,
// the alias of cb_a_chunk) or reads them transposed (float32 SFPU engine).
//
// The fill's face-granular mechanics (KPadTilePlan) live in aten_mm_dataflow_common.hpp.
//
// Row slab (fp32_row_split): the core sweeps padded block rows [row_begin, row_end) only, so it loads only the A tile
// rows of the block those touch (at their nominal window slots; the others stay stale and are never read).
//
// Window schedule: issue a window's reads, one read barrier per NoC used, the K-pad fix-ups, push.
//   b_issue_rotation (RT, perf lamp L4) — bank stagger: each core starts its B window's issue order at a different K
//     tile, so the grid's first requests of a window spread over the DRAM banks (stored (N, K) rows start at page
//     n * Kt: with Kt % num_banks == 0 every core would start on the same bank). 0 = in order.
//
// B NoC balance (bf16_wide_n_noc_balance): NoC0 alone carries the whole grid's B read responses, so 1 / b_noc1_period
// of this core's B tiles leave on NoC1 instead — tile (k, c) of a window iff (k + c + b_noc1_phase) % b_noc1_period ==
// 0 (k the global K tile, phase = the core's rank: a share that walks every DRAM bank), interleaved with the NoC0 reads
// in issue order (both NoCs compile-time in every branch), the window retired by one barrier per NoC. The K-padded
// tile stays on NoC0 (its plan's NoC zeros go through this RISC's Noc object). NoC1 is the writer's (BRISC) NoC, and
// the two RISCs share its read command buffer and response counter, so this RISC opens its NoC1 share only while BRISC
// has no NoC1 read of its own in flight, re-syncing its NoC1 read count from the NIU when it opens it (the writer
// re-syncs BRISC's at its exits):
//   * no A multicast: BRISC never reads; the share opens at kernel start.
//   * A multicast (a_from_writer): it opens once this core's whole A panel has landed (cb_a_in's received count): the
//     injector's NoC1 A reads have all retired then and its slice sends are done, so B never slows them (measured:
//     B on NoC1 during the panel delivery slowed prefill 10-17%). Until then each window issues its NoC0 share, then
//     its NoC1-assigned tiles on NoC1 if the panel lands meanwhile, or on NoC0 once the NoC0 share has drained.
//   Carve-out (host, measured regression): a B stream under B_NOC1_MIN_TILES tiles stays on NoC0 (b_noc1_share = 0).
// Raw NoC API by necessity: no helper issues one read stream over both NoCs.
//
// Split-K (regime bf16_splitk_combine, Refinement 5; the float32 engine's fp32_split_k): the core's K range
// [k_tile_begin, k_tile_end) is one K slice of its block, and its window count is a runtime arg (the last slice may be
// shorter). After the K stream, a core with children (bfloat16: the root, Gk - 1 peers; float32: a combine-tree node)
// runs `gather_partials`: it waits on its semaphore until its children have written their fp32 partials into its
// cb_partial_gather (NoC writes by the children's writers), then pushes them to compute in one go.
// Stream-K (fp32_stream_k): block i of the core is one segment of its run, K tiles [i == 0 ? k_tile_begin : 0,
// i == last ? k_tile_end : Kt); the first segment's window split is the runtime one, the others' derive here; a root
// (its last segment is a block's K head) gathers after its whole run.
//
// Row bias (Refinement 7, load_block_bias): a block this core finishes — every segment except a split-K / stream-K
// peer's first one (a K tail, handed to its parent) — needs its N range's bias tiles (page n0 + c of the (N,) / (1, N)
// bias: row 0 of each stored tile holds the values, rows 1..31 are padding compute never reads, so only row 0 — face 0
// and face 1 row 0, two short reads — is fetched; the rest of the slot stays stale). They are issued with the block's
// first K window and retired by that window's read barrier (no barrier of their own), then pushed as one bn-tile row
// (ragged N edge: only the valid columns are read, the slot stays nominal); compute keeps them for every M tile of the
// block.

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/assert.h"
#include "api/dataflow/noc_semaphore.h"
#include "aten_mm_dataflow_common.hpp"
#include "aten_mm_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

namespace {

using namespace aten_mm;

// Which of a B window's tiles one load_b_window pass issues, and on which NoC (B NoC balance).
enum class BPass : uint32_t {
    AllNoc0,          // every tile on NoC0 (no NoC1 share on this core)
    Balanced,         // every tile on its assigned NoC, in issue order
    Noc0Share,        // the NoC0-assigned tiles only (NoC1 share not open yet)
    Noc1ShareOnNoc1,  // the NoC1-assigned tiles only, on NoC1 (the share opened meanwhile)
    Noc1ShareOnNoc0,  // the NoC1-assigned tiles only, on NoC0 (the NoC0 share drained first)
};

// B window: K tiles [k0, k0 + k_width), columns [n0, n0 + valid_cols) of the block. With transpose_b the
// stored tile (n, k) is placed at logical slot (k, n); the compute unpacker transposes it in-tile. With
// has_k_pad the window's last K tile row is K tile Kt-1 and is loaded through the K-pad plan (NoC0-assigned).
template <
    uint32_t tensor_k_tiles,
    uint32_t tensor_n_tiles,
    uint32_t bn,
    bool transpose_b,
    bool column_major_issue,
    uint32_t b_noc1_period,
    BPass pass,
    typename Accessor>
FORCE_INLINE void load_b_window(
    const Accessor& b_acc,
    uint32_t l1_base,
    uint32_t tile_bytes,
    uint32_t b_group_base_page,
    uint32_t n0,
    uint32_t valid_cols,
    uint32_t k0,
    uint32_t k_width,
    bool has_k_pad,
    const KPadTilePlan& k_pad_plan,
    const Noc& noc,
    const CircularBuffer& cb,
    uint32_t k_rotation,
    uint32_t noc1_phase) {
    // Issue order within the window starts at K tile k_rotation (< k_width) and wraps (bank stagger, lamp L4):
    // the slots and the accumulation order are unchanged, only the order the reads leave this core.
    // column_major_issue (B stored (N, K)): column by column, so consecutive reads are consecutive pages (round-robin
    // DRAM banks); otherwise K row by K row (consecutive pages when B is stored (K, N)).
    auto read_tile = [&](uint32_t k, uint32_t c) {
        const uint32_t page = transpose_b ? b_group_base_page + (n0 + c) * tensor_k_tiles + (k0 + k)
                                          : b_group_base_page + (k0 + k) * tensor_n_tiles + (n0 + c);
        const uint32_t tile_l1 = l1_base + (k * bn + c) * tile_bytes;
#ifndef ATEN_MM_ABLATE_B_READ  // perf-only ablation (host PERF_ABLATION_DEFINES): B payload skipped, sync kept
        constexpr bool noc1_share_only = pass == BPass::Noc1ShareOnNoc1 || pass == BPass::Noc1ShareOnNoc0;
        if (has_k_pad && (k == k_width - 1)) {
            if constexpr (!noc1_share_only) {
                read_k_padded_tile(b_acc, page, tile_l1, k_pad_plan, noc, cb);
            }
            return;
        }
        if constexpr (pass == BPass::AllNoc0) {
            noc_async_read_page(page, b_acc, tile_l1, 0, 0);
        } else {
            const bool on_noc1 = (k0 + k + c + noc1_phase) % b_noc1_period == 0;
            if constexpr (pass == BPass::Balanced) {
                if (on_noc1) {
                    noc_async_read_page(page, b_acc, tile_l1, 0, 1);
                } else {
                    noc_async_read_page(page, b_acc, tile_l1, 0, 0);
                }
            } else if constexpr (pass == BPass::Noc0Share) {
                if (!on_noc1) {
                    noc_async_read_page(page, b_acc, tile_l1, 0, 0);
                }
            } else if (on_noc1) {
                noc_async_read_page(page, b_acc, tile_l1, 0, pass == BPass::Noc1ShareOnNoc1 ? 1 : 0);
            }
        }
#else
        (void)page;
        (void)tile_l1;
        (void)noc1_phase;
#endif
    };
    auto rotated = [&](uint32_t kk) {
        return (kk + k_rotation < k_width) ? kk + k_rotation : kk + k_rotation - k_width;
    };
    if constexpr (column_major_issue) {
        for (uint32_t c = 0; c < valid_cols; ++c) {
            for (uint32_t kk = 0; kk < k_width; ++kk) {
                read_tile(rotated(kk), c);
            }
        }
    } else {
        for (uint32_t kk = 0; kk < k_width; ++kk) {
            const uint32_t k = rotated(kk);
            for (uint32_t c = 0; c < valid_cols; ++c) {
                read_tile(k, c);
            }
        }
    }
}

// Bank-strided B window (Plan::b_stride_banks): the block's columns are n_first + stride * c (c < valid_cols), whose
// tiles of one K row are consecutive pages of one DRAM bank (the interleaved pages round-robin over `stride` banks), so
// a K row is ONE read of valid_cols tiles into slots (k, 0 .. valid_cols - 1). B NoC balance by K row: row k on NoC1
// iff (k0 + k + noc1_phase) % b_noc1_period == 0 (with the share).
template <uint32_t tensor_n_tiles, uint32_t bn, uint32_t b_noc1_period, typename Accessor>
FORCE_INLINE void load_b_window_strided(
    const Accessor& b_acc,
    uint32_t l1_base,
    uint32_t tile_bytes,
    uint32_t b_group_base_page,
    uint32_t n_first,
    uint32_t valid_cols,
    uint32_t k0,
    uint32_t k_width,
    bool noc1_share,
    uint32_t noc1_phase) {
#ifndef ATEN_MM_ABLATE_B_READ  // perf-only ablation (host PERF_ABLATION_DEFINES): B payload skipped, sync kept
    for (uint32_t k = 0; k < k_width; ++k) {
        const uint32_t page = b_group_base_page + (k0 + k) * tensor_n_tiles + n_first;
        const uint8_t noc = noc1_share && (k0 + k + noc1_phase) % b_noc1_period == 0 ? 1 : 0;
        noc_async_read(b_acc.get_noc_addr(page, 0, noc), l1_base + k * bn * tile_bytes, valid_cols * tile_bytes, noc);
    }
#else
    (void)b_acc;
    (void)l1_base;
#endif
}

// load_block_bias: row 0 of the block's valid bias tiles (face 0 / face 1 row 0, two short reads per tile). Compute
// never reads another row, and many cores read the same few bias pages at once, so the bytes per request decide how
// long that DRAM hot spot lasts.
template <typename Accessor>
FORCE_INLINE void load_bias_row0(
    const Accessor& bias_acc,
    uint32_t bias_l1,
    uint32_t bias_tile_bytes,
    uint32_t n0,
    uint32_t valid_cols,
    uint32_t col_step = 1) {
    const uint32_t face_bytes = bias_tile_bytes / 4;
    const uint32_t row_bytes = face_bytes / 16;
    for (uint32_t c = 0; c < valid_cols; ++c) {
        const uint32_t l1 = bias_l1 + c * bias_tile_bytes;
        const uint32_t page = n0 + c * col_step;
        noc_async_read(bias_acc.get_noc_addr(page, 0), l1, row_bytes);
        noc_async_read(bias_acc.get_noc_addr(page, face_bytes), l1 + face_bytes, row_bytes);
    }
}

}  // namespace

void kernel_main() {
    // Block grid (shared with the writer).
    constexpr uint32_t bm = get_compile_time_arg_val(0);
    constexpr uint32_t bn = get_compile_time_arg_val(1);
    constexpr uint32_t num_blocks_m = get_compile_time_arg_val(2);
    constexpr uint32_t num_blocks_n = get_compile_time_arg_val(3);
    constexpr uint32_t group_m_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tensor_n_tiles = get_compile_time_arg_val(5);
    // K streaming (the window size; each core's window count is a runtime arg: split-K slices can differ).
    constexpr uint32_t tensor_k_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t k_chunk_tiles = get_compile_time_arg_val(7);
    // Per-operand batch strides (batch folded into M while B is shared: b stride 0).
    constexpr uint32_t a_batch_stride_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t b_batch_stride_tiles = get_compile_time_arg_val(9);
    constexpr bool transpose_b = get_compile_time_arg_val(10) != 0;
    // CB ids: single source of truth is the host (aten_mm_program_descriptor.py, CB_*). A lands in cb_a_in: cb_a_chunk,
    // or (bfloat16 with transpose_a, this reader's own A windows) its alias cb_a_stored, from which compute transposes
    // each window in place. With the A multicast it is cb_a_chunk, where the writer pushes the panel's windows.
    constexpr uint32_t cb_a_in = get_compile_time_arg_val(11);
    constexpr uint32_t cb_b_chunk = get_compile_time_arg_val(12);
    // K % 32 (0 when K is tile-aligned): number of valid K positions in K tile Kt-1.
    constexpr uint32_t k_pad_valid = get_compile_time_arg_val(13);
    // 1: the writer delivers A (A multicast channel attached); this reader streams B only.
    constexpr bool a_from_writer = get_compile_time_arg_val(14) != 0;
    // A stored (..., K, M) (Refinement 4): page formula k * Mt + m per image, K padding along the stored tile's rows.
    constexpr bool transpose_a = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t m_tiles_per_image = get_compile_time_arg_val(16);
    // Split-K (Refinement 5): K slices per block (1: no split), the root's gather CB and its semaphore.
    constexpr uint32_t num_k_slices = get_compile_time_arg_val(17);
    constexpr uint32_t cb_partial_gather = get_compile_time_arg_val(18);
    constexpr uint32_t sem_partial_gather = get_compile_time_arg_val(19);
    // B window issue order (lamp L4): column by column (B stored (N, K): consecutive pages) or K row by K row.
    constexpr bool b_column_major_issue = get_compile_time_arg_val(20) != 0;
    // B NoC balance: tile (k, c) of a window on NoC1 iff (k + c + phase) % b_noc1_period == 0 (cores with the share).
    constexpr uint32_t b_noc1_period = get_compile_time_arg_val(21);
    constexpr auto a_args = TensorAccessorArgs<22>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    // Row bias (Refinement 7): flag, CB, accessor (B's args stand in when there is no bias).
    constexpr uint32_t bias_ct = b_args.next_compile_time_args_offset();
    constexpr bool has_bias = get_compile_time_arg_val(bias_ct) != 0;
    constexpr uint32_t cb_bias = get_compile_time_arg_val(bias_ct + 1);
    [[maybe_unused]] constexpr auto bias_args = TensorAccessorArgs<bias_ct + 2>();
    // B multicast along block-columns (Refinement 7b): panel slices (one Flag channel each; 0: this reader streams its
    // own B windows) and the channels, attached by the host from the `b_mcast` offsets (or absent).
    constexpr uint32_t b_mcast_slices = get_compile_time_arg_val(bias_args.next_compile_time_args_offset());
    constexpr uint32_t b_mcast_ct_offset = get_named_compile_time_arg_val("b_mcast_ct_offset");
    constexpr uint32_t b_mcast_rt_offset = get_named_compile_time_arg_val("b_mcast_rt_offset");
    constexpr auto b_mcast = dataflow_kernel_lib::McastArgs<b_mcast_ct_offset, b_mcast_rt_offset>();
    // stream_k_windows (K-streamed 2D map, Refinement 7c): B ring slots (0: none). The `b_mcast` channels are then the
    // ring's (one per slot, with a readiness handshake) instead of a resident panel's slices.
    constexpr uint32_t b_stream_depth = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 10);
    // Trimmed A (decode, every image's M <= 32: each A tile holds rows [0, a_trim_rows) only; 0: off): this reader's
    // own A reads (no A multicast) fetch only those rows of each tile (read_tile_top_rows), 1 / 32 of the bytes at M =
    // 1; cb_a_in (a_trim_zero_tiles pages) is zeroed once first, so the tiles' other rows stay zero and the output's
    // padding rows come out zero.
    // (The device profiler keys zones by a 16-bit hash of name, file and line: moving zones can make two collide.)
    constexpr uint32_t a_trim_rows = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 11);
    constexpr uint32_t a_trim_zero_tiles = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 12);
    static_assert(
        a_trim_rows == 0 || (!a_from_writer && !transpose_a && b_mcast_slices == 0 && b_stream_depth == 0),
        "aten_mm: trimmed A rows only on this reader's own 1D A reads");
    // Pipelined 1D window stream (stream_windows_pipelined; 0: the one-window-at-a-time loop): up to pipe_depth
    // windows on the wire ahead of the one compute waits for, in rings of pipe_depth + 1 window slots.
    constexpr uint32_t pipe_depth = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 13);
    // Bank-strided B columns (load_b_window_strided; 0: contiguous n-blocks): the DRAM bank count S. n-block j's
    // columns: r + S * (q0 + c), r = j % S, q0 = (j / S) * bn, the residue's tensor_n_tiles / S columns.
    constexpr uint32_t b_stride_banks = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 14);
    // K-streamed map's block rectangle (0: consecutive block ids): this core's blocks are block-rows of block_run blocks
    // from block_start, its block-rows num_blocks_n ids apart; blocks past the matrix (a ragged edge) are empty.
    constexpr uint32_t block_run = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 15);
    // K-streamed map with its B ring on the writer (NoC1): this reader streams the A ring (and the bias) only.
    constexpr bool kstream_b_on_writer = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 16) != 0;
    constexpr bool kstream = b_stream_depth > 0 || kstream_b_on_writer;
    static_assert(block_run == 0 || kstream, "aten_mm: block rectangles on the K-streamed map only");
    static_assert(b_stride_banks == 0 || (pipe_depth > 0 && !transpose_b && tensor_n_tiles % b_stride_banks == 0),
                  "aten_mm: bank-strided B columns on the pipelined stream, B not transposed");
    static_assert(
        pipe_depth == 0 || (!a_from_writer && k_pad_valid == 0 && !transpose_a && b_mcast_slices == 0 &&
                            b_stream_depth == 0 && num_blocks_m * num_blocks_n > 0),
        "aten_mm: the pipelined window stream runs this reader's own 1D A and B reads, K tile-aligned");
    static_assert(
        b_mcast.active == (b_mcast_slices > 0 || b_stream_depth > 0), "aten_mm: one B channel per panel slice / slot");
    static_assert(b_mcast_slices == 0 || b_stream_depth == 0, "aten_mm: a resident B panel or a B ring, not both");
    using BSlices [[maybe_unused]] = PanelSliceChannels<b_mcast_ct_offset, b_mcast_rt_offset, b_mcast_slices>;
    using BStream [[maybe_unused]] = PanelSliceChannels<b_mcast_ct_offset, b_mcast_rt_offset, b_stream_depth>;
    // read_a_panel (2D map): the A panel's slices (0: no A channel on this map), which of them this reader reads for
    // its writer's A multicast (a_reader_reads_slice), and the reader -> writer "slice landed" token CB.
    constexpr uint32_t a_read_slices = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t cb_a_landed = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 2);
    // A panel slice unit (2D map): 0 = whole K windows, > 0 = rows of the whole-K window (APanel).
    constexpr uint32_t a_slice_unit_rows = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 3);
    // read_a_panel read-ahead: slices in flight ahead of the one awaited (0: all up front; the writer's knob).
    constexpr uint32_t a_read_ahead = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 4);
    constexpr uint32_t a_read_split = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 5);
    // read_a_panel after B (compute-bound blocks): the A reads leave only once this core's B panel is complete, so the
    // B multicast (NoC0) does not share the links with them and compute starts earlier; A still keeps ahead of compute.
    constexpr bool a_read_after_b = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 6) != 0;
    // stream_a_rows (2D map with streamed rows, Refinement 7c): ring slots (0: no streamed rows), rows per A slice, and
    // the slices whose DRAM reads the injector keeps in flight ahead of the one it sends; the ring's channels (one per
    // slot, with a readiness handshake) are attached from the `a_stream` offsets (or absent).
    constexpr uint32_t a_stream_depth = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 7);
    constexpr uint32_t a_stream_slice_rows = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 8);
    constexpr uint32_t a_stream_ahead = get_compile_time_arg_val(bias_args.next_compile_time_args_offset() + 9);
    constexpr uint32_t a_stream_ct_offset = get_named_compile_time_arg_val("a_stream_ct_offset");
    constexpr uint32_t a_stream_rt_offset = get_named_compile_time_arg_val("a_stream_rt_offset");
    static_assert(
        dataflow_kernel_lib::McastArgs<a_stream_ct_offset, a_stream_rt_offset>().active == (a_stream_depth > 0),
        "aten_mm: one A ring channel per slot");
    using AStream [[maybe_unused]] = PanelSliceChannels<a_stream_ct_offset, a_stream_rt_offset, a_stream_depth>;
    // 1D A ring (stream_a_ring_1d): the block-row's A travels in K windows through a ring of a_stream_depth slots from
    // its injector (one read of A per block-row instead of one per core), B is this core's own pipelined stream.
    constexpr bool a_ring_1d = a_stream_depth > 0 && !kstream && b_mcast_slices == 0;
    static_assert(
        !a_ring_1d || (pipe_depth > 0 && a_stream_slice_rows == 0 && pipe_depth + a_stream_depth + 1 <= 15),
        "aten_mm: the 1D A ring runs on the pipelined window stream (transaction ids 1..15, the last the bias's)");

    constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
    constexpr uint32_t b_window_tiles = k_chunk_tiles * bn;
#ifdef ATEN_MM_ABLATE_A_READ  // perf-only ablation (host PERF_ABLATION_DEFINES): A payload skipped, sync kept
    constexpr bool ablate_a_read = true;
#else
    constexpr bool ablate_a_read = false;
#endif
    constexpr uint32_t blocks_per_group = num_blocks_m * num_blocks_n;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(aten_mm_args::reader_common::A_ADDR);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(aten_mm_args::reader_common::B_ADDR);
    const uint32_t block_start = get_arg_val<uint32_t>(aten_mm_args::reader_rt::BLOCK_START);
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(aten_mm_args::reader_rt::NUM_BLOCKS);
    const uint32_t k_tile_begin = get_arg_val<uint32_t>(aten_mm_args::reader_rt::K_TILE_BEGIN);
    const uint32_t k_tile_end = get_arg_val<uint32_t>(aten_mm_args::reader_rt::K_TILE_END);
    const uint32_t num_k_chunks = get_arg_val<uint32_t>(aten_mm_args::reader_rt::NUM_K_CHUNKS);
    const uint32_t last_k_chunk_tiles = get_arg_val<uint32_t>(aten_mm_args::reader_rt::LAST_K_CHUNK_TILES);
    [[maybe_unused]] const uint32_t k_slice_role =
        get_arg_val<uint32_t>(aten_mm_args::reader_rt::K_SLICE_ROLE);  // K_SLICE_* (aten_mm_dataflow_common.hpp)
    const uint32_t b_issue_rotation = get_arg_val<uint32_t>(
        aten_mm_args::reader_rt::B_ISSUE_ROTATION);  // bank stagger: first K tile issued (0: in order)
    const bool b_noc1_share = get_arg_val<uint32_t>(aten_mm_args::reader_rt::B_NOC1_SHARE) !=
                              0;  // B NoC balance on this core (host carve-out: 0)
    const uint32_t b_noc1_phase =
        get_arg_val<uint32_t>(aten_mm_args::reader_rt::B_NOC1_PHASE);  // this core's rank % b_noc1_period
    // K rotation (Perf 2, fp32_tb1_bank_spread): the first K window this core streams (windows wrap; a stream-K
    // segment starts at window k_rotation % its own window count). The fp32 compute consumes the windows in the same
    // rotated order; 0 on the bf16 engine (it consumes in K order).
    const uint32_t k_rotation = get_arg_val<uint32_t>(aten_mm_args::reader_rt::K_ROTATION);
    // Row slab (fp32_row_split): this core's padded block rows [row_begin, row_end); only the A tiles they touch are
    // loaded (0 / bm * 32 otherwise: every tile).
    const uint32_t a_tile_begin = get_arg_val<uint32_t>(aten_mm_args::reader_rt::ROW_BEGIN) / 32;
    const uint32_t a_tile_end = (get_arg_val<uint32_t>(aten_mm_args::reader_rt::ROW_END) + 31) / 32;
    [[maybe_unused]] const uint32_t bias_addr = get_common_arg_val<uint32_t>(aten_mm_args::reader_common::BIAS_ADDR);
    // read_a_panel: this core is its block-row's A injector.
    [[maybe_unused]] const bool a_injector =
        a_read_slices > 0 && get_arg_val<uint32_t>(aten_mm_args::reader_rt::A_INJECTOR) != 0;
    // Segments (fp32_stream_k): block i of this core covers K tiles [i == 0 ? k_tile_begin : 0,
    // i == last ? k_tile_end : Kt); the host derives the first segment's window split (the others' derive here).
    ASSERT(
        num_blocks_this_core > 1 ||
        k_tile_begin + (num_k_chunks - 1) * k_chunk_tiles + last_k_chunk_tiles == k_tile_end);

    const uint32_t a_tile_bytes = get_tile_size(cb_a_in);
    const uint32_t b_tile_bytes = get_tile_size(cb_b_chunk);
    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const auto b_acc = TensorAccessor(b_args, b_addr, b_tile_bytes);
    [[maybe_unused]] const uint32_t bias_tile_bytes = has_bias ? get_tile_size(cb_bias) : 0;
    [[maybe_unused]] const auto bias_acc = TensorAccessor(bias_args, bias_addr, bias_tile_bytes);

    // K-padded tile plans (A: K along columns unless stored transposed; B: K along rows unless stored transposed).
    const Noc noc;
    const CircularBuffer a_cb(cb_a_in), b_cb(cb_b_chunk);
    KPadTilePlan a_k_pad_plan{}, b_k_pad_plan{};
    if constexpr (k_pad_valid != 0) {
        a_k_pad_plan = make_a_k_pad_plan(a_tile_bytes, k_pad_valid, transpose_a);
        b_k_pad_plan = make_k_pad_plan(b_tile_bytes, k_pad_valid, /*k_along_rows=*/!transpose_b);
    }

    // B NoC balance: this RISC's NoC1 share opens once BRISC has no NoC1 read in flight (see the header). Opening
    // re-syncs this RISC's NoC1 read count from the NIU's response counter, so its NoC1 barrier counts its own reads.
    // With the A multicast that is once the core's whole A panel (num_k_chunks windows) has been pushed to cb_a_in.
    bool noc1_open = false;
    auto open_noc1 = [&]() {
        noc_reads_num_issued[1] = NOC_STATUS_READ_REG(1, NIU_MST_RD_RESP_RECEIVED);
        noc1_open = true;
    };
    // Snapshot at start: the injector's first slice cannot land before this RISC starts (a DRAM read + multicast
    // later); a late snapshot could only keep the NoC1-assigned tiles on NoC0 (the NoC choice, never the data).
    const uint32_t a_received_at_start = a_from_writer ? get_cb_tiles_received_ptr(cb_a_in)[0] : 0;
    const uint32_t a_panel_tiles = num_k_chunks * a_window_tiles;
    auto a_panel_landed = [&]() {
        return static_cast<uint16_t>(get_cb_tiles_received_ptr(cb_a_in)[0] - a_received_at_start) >= a_panel_tiles;
    };
    if (b_noc1_share && !a_from_writer) {
        open_noc1();
    }
    if constexpr (a_trim_rows != 0) {
        // Trimmed A: zero cb_a_in once (nothing reserved yet: its write pointer is its base); the window loads then
        // write only rows [0, a_trim_rows) of each tile, so the other rows stay zero.
        noc.async_write_zeros(a_cb, a_trim_zero_tiles * a_tile_bytes, {.offset_bytes = 0});
        noc_async_read_barrier();
    }

    // ---- deliver_b_panel (B multicast along block-columns, Refinement 7b): one block per core ----
    if constexpr (b_mcast_slices > 0) {
        ASSERT(num_blocks_this_core == 1);  // the host attaches the B channels only to the 2D one-block-per-core map
        const uint32_t n_block = block_start % num_blocks_n;
        const uint32_t m_block = (block_start / num_blocks_n) % num_blocks_m;
        const uint32_t batch_group = block_start / blocks_per_group;
        const uint32_t n0 = n_block * bn;
        const uint32_t valid_cols = (tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn;
        const uint32_t b_group_base_page = batch_group * b_batch_stride_tiles;
        const uint32_t b_window_bytes = b_window_tiles * b_tile_bytes;
        const bool core_holds_k_pad = (k_pad_valid != 0) && (k_tile_end == tensor_k_tiles);
        // The column shares the K range and its window cut: injector and receivers cut the same slices. A single-window
        // panel (num_k_chunks == 1) is cut into slices of K rows instead (slot (k, c) at k * bn + c: a K-row range is a
        // contiguous byte range), so its slices have their own injectors (the channels' fixed senders differ) and the
        // panel lands in a fraction of one injector's time.
        auto slice_window = [&](uint32_t slice) { return a_slice_first_window<b_mcast_slices>(slice, num_k_chunks); };
        const bool b_row_slices = num_k_chunks == 1;
        // Slice s: its first K row and row count (row slices) or its first window and window count, as K rows of the
        // panel (window w's rows start at w * k_chunk_tiles).
        auto slice_rows = [&](uint32_t slice, uint32_t& k_lo, uint32_t& k_hi) {
            if (b_row_slices) {
                k_lo = a_slice_first_window<b_mcast_slices>(slice, last_k_chunk_tiles);
                k_hi = a_slice_first_window<b_mcast_slices>(slice + 1, last_k_chunk_tiles);
            } else {
                k_lo = slice_window(slice) * k_chunk_tiles;
                k_hi = slice_window(slice + 1) * k_chunk_tiles;
            }
        };
        // Transaction ids: B slice s -> s + 1, the bias -> S_b + 1, A slice s -> S_b + 2 + s.
        constexpr uint32_t bias_trid = b_mcast_slices + 1;
        constexpr uint32_t a_trid0 = bias_trid + 1;
        // read_a_panel: the block-row's A panel (cb_a_chunk's bytes, reserved by the writer, which owns the FIFO).
        const APanel<
            tensor_k_tiles,
            k_chunk_tiles,
            bm,
            transpose_a,
            m_tiles_per_image,
            a_read_slices,
            a_slice_unit_rows,
            decltype(a_acc)>
            a_panel{
                a_acc,
                get_write_ptr(cb_a_in),
                a_tile_bytes,
                batch_group * a_batch_stride_tiles,
                m_block * bm,
                (group_m_tiles - m_block * bm) < bm ? (group_m_tiles - m_block * bm) : bm,
                k_tile_begin,
                num_k_chunks,
                last_k_chunk_tiles,
                core_holds_k_pad,
                a_k_pad_plan,
                0};

        cb_reserve_back(cb_b_chunk, num_k_chunks * b_window_tiles);
        const uint32_t b_panel_l1 = get_write_ptr(cb_b_chunk);
        // load_block_bias: this core's own row-0 reads, issued first under their own transaction id.
        if constexpr (has_bias) {
            cb_reserve_back(cb_bias, bn);
            dataflow_kernel_lib::set_read_trid(noc, bias_trid);
#ifndef ATEN_MM_ABLATE_BIAS_READ
            load_bias_row0(bias_acc, get_write_ptr(cb_bias), bias_tile_bytes, n0, valid_cols);
#endif
        }
        {
            MaybeDeviceZoneScope("reader_b_slice_reads");  // issue only
            for (uint32_t slice = 0; slice < b_mcast_slices; ++slice) {
                if (!BSlices::can_send(slice)) {
                    continue;
                }
                dataflow_kernel_lib::set_read_trid(noc, slice + 1);
                if (b_row_slices) {
                    uint32_t k_lo, k_hi;
                    slice_rows(slice, k_lo, k_hi);
                    if (k_lo < k_hi) {
                        load_b_window<
                            tensor_k_tiles,
                            tensor_n_tiles,
                            bn,
                            transpose_b,
                            b_column_major_issue,
                            b_noc1_period,
                            BPass::AllNoc0>(
                            b_acc,
                            b_panel_l1 + k_lo * bn * b_tile_bytes,
                            b_tile_bytes,
                            b_group_base_page,
                            n0,
                            valid_cols,
                            k_tile_begin + k_lo,
                            k_hi - k_lo,
                            core_holds_k_pad && k_hi == last_k_chunk_tiles,
                            b_k_pad_plan,
                            noc,
                            b_cb,
                            0,
                            0);
                    }
                    continue;
                }
                for (uint32_t chunk = slice_window(slice); chunk < slice_window(slice + 1); ++chunk) {
                    const bool last_chunk = chunk == num_k_chunks - 1;
                    load_b_window<
                        tensor_k_tiles,
                        tensor_n_tiles,
                        bn,
                        transpose_b,
                        b_column_major_issue,
                        b_noc1_period,
                        BPass::AllNoc0>(
                        b_acc,
                        b_panel_l1 + chunk * b_window_bytes,
                        b_tile_bytes,
                        b_group_base_page,
                        n0,
                        valid_cols,
                        k_tile_begin + chunk * k_chunk_tiles,
                        last_chunk ? last_k_chunk_tiles : k_chunk_tiles,
                        core_holds_k_pad && last_chunk,
                        b_k_pad_plan,
                        noc,
                        b_cb,
                        0,
                        0);
                }
            }
        }
        // ---- stream_a_rows (streamed rows, Refinement 7c): the block-row's A in row slices of whole K through a ring
        // of a_stream_depth slots (slice i in slot i % depth, on ring channel i % depth); guarded divisors keep the
        // constant-evaluated arithmetic of the other builds well-defined ----
        constexpr uint32_t s_rows = a_stream_slice_rows != 0 ? a_stream_slice_rows : 1;
        constexpr uint32_t s_depth = a_stream_depth != 0 ? a_stream_depth : 1;
        constexpr uint32_t s_slice_tiles = s_rows * k_chunk_tiles;
        constexpr uint32_t s_num_slices = (bm + s_rows - 1) / s_rows;
        const uint32_t s_ring_base = get_write_ptr(cb_a_in);  // nothing pushed yet: the ring's first slot
        const uint32_t s_slice_bytes = s_slice_tiles * a_tile_bytes;
        const uint32_t s_valid_rows = (group_m_tiles - m_block * bm) < bm ? (group_m_tiles - m_block * bm) : bm;
        [[maybe_unused]] const bool s_injector = a_stream_depth > 0 && AStream::can_send(0);
        uint32_t s_issued = 0;  // injector: slices whose DRAM reads are issued
        uint32_t s_pushed = 0;  // slices pushed to compute
        // Tiles of slice i (the last one may hold fewer rows) and its slot.
        auto s_tiles = [&](uint32_t i) {
            const uint32_t r0 = i * s_rows;
            return ((bm - r0) < s_rows ? (bm - r0) : s_rows) * k_chunk_tiles;
        };
        auto s_slot = [&](uint32_t i) { return s_ring_base + (i % s_depth) * s_slice_bytes; };
        // Valid (in-tensor) rows of slice i: rows past the tensor are never read (their slots only feed skipped rows).
        auto s_rows_valid = [&](uint32_t i) {
            const uint32_t r0 = i * s_rows;
            return r0 >= s_valid_rows ? 0 : ((s_valid_rows - r0) < s_rows ? (s_valid_rows - r0) : s_rows);
        };
        // Issue slice i's DRAM reads into its slot, tagged with the slot's transaction id.
        [[maybe_unused]] auto s_read = [&](uint32_t i) {
            dataflow_kernel_lib::set_read_trid(noc, a_trid0 + i % s_depth);
#ifndef ATEN_MM_ABLATE_A_READ
            load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                a_acc,
                s_slot(i),
                a_tile_bytes,
                batch_group * a_batch_stride_tiles,
                m_block * bm + i * s_rows,
                s_rows_valid(i),
                k_tile_begin,
                last_k_chunk_tiles,
                core_holds_k_pad,
                a_k_pad_plan,
                noc,
                a_cb);
#endif
        };
        // Injector, K tile-aligned: issue the slices [s_issued, end) whose slots are free: blocking for the next one to
        // send, non-blocking for the read-ahead (a slot compute still reads is left for a later pass). With K padding
        // each slice is read when it is sent (a full barrier retires the K-pad NoC zeros).
        auto s_issue_upto = [&](uint32_t end) {
            if constexpr (a_stream_depth > 0 && k_pad_valid == 0) {
                for (; s_issued < end && s_issued < s_num_slices; ++s_issued) {
                    const uint32_t need = (s_issued - s_pushed + 1) * s_slice_tiles;
                    if (s_issued > s_pushed && !cb_pages_reservable_at_back(cb_a_in, need)) {
                        break;
                    }
                    cb_reserve_back(cb_a_in, need);
                    s_read(s_issued);
                }
                dataflow_kernel_lib::set_read_trid(noc, 0);
            }
        };
        if constexpr (a_stream_depth > 0) {
            if (s_injector && !a_read_after_b) {
                MaybeDeviceZoneScope("reader_a_stream_first_reads");  // issue only
                s_issue_upto(1 + a_stream_ahead);
            }
        }

        // read_a_panel, K tile-aligned: every A slice's reads on the wire up front, behind B's (with K padding they are
        // issued slice by slice below: a full barrier retires the K-pad NoC zeros, and would wait for every slice).
        constexpr uint32_t a_ahead = a_read_ahead == 0 ? a_read_slices : a_read_ahead;
        uint32_t a_issued = 0;
        auto a_issue_upto = [&](uint32_t end) {
            if constexpr (a_read_slices > 0 && k_pad_valid == 0) {
                for (; a_issued < end && a_issued < a_read_slices; ++a_issued) {
                    if (!a_reader_reads_slice<a_read_split>(a_issued)) {
                        continue;
                    }
                    dataflow_kernel_lib::set_read_trid(noc, a_trid0 + a_issued);
#ifndef ATEN_MM_ABLATE_A_READ
                    a_panel.read(a_issued, noc, a_cb);
#endif
                }
                dataflow_kernel_lib::set_read_trid(noc, 0);
            }
        };
        if (a_injector && !a_read_after_b) {
            MaybeDeviceZoneScope("reader_a_slice_reads");  // issue only
            a_issue_upto(a_ahead);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);  // untagged again
        if constexpr (has_bias) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, bias_trid);
            cb_push_back(cb_bias, bn);
        }
        {
            MaybeDeviceZoneScope(
                "reader_b_panel");  // injector: reads landing + sends; receiver: waiting for the slices
            for (uint32_t slice = 0; slice < b_mcast_slices; ++slice) {
                uint32_t k_lo, k_hi;
                slice_rows(slice, k_lo, k_hi);
                if (k_lo == k_hi) {
                    continue;  // fewer windows (K rows) than slices
                }
                // Slice bytes: its K rows' slots (whole windows: their nominal rows).
                const uint32_t lo_bytes = k_lo * bn * b_tile_bytes;
                const uint32_t slice_bytes = (k_hi - k_lo) * bn * b_tile_bytes;
                const bool holds_k_pad =
                    core_holds_k_pad && (b_row_slices ? k_hi == last_k_chunk_tiles
                                                      : slice_window(slice + 1) == num_k_chunks);
                if (BSlices::can_send(slice)) {
                    if (holds_k_pad) {
                        noc_async_read_barrier();  // the K-pad tile's NoC zeros are not counted per transaction id
                        if constexpr (k_pad_valid != 0) {
                            if (b_k_pad_plan.cpu_col_byte != 0) {  // partial K columns (B stored transposed)
                                const uint32_t last_row_l1 = b_panel_l1 + (num_k_chunks - 1) * b_window_bytes +
                                                             (last_k_chunk_tiles - 1) * bn * b_tile_bytes;
                                for (uint32_t c = 0; c < valid_cols; ++c) {
                                    zero_k_pad_partial_cols(last_row_l1 + c * b_tile_bytes, b_k_pad_plan);
                                }
                            }
                        }
                    } else {
                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, slice + 1);
                    }
#ifndef ATEN_MM_ABLATE_B_MCAST  // perf-only ablation: no B multicast (receivers push their slots unfilled)
                    BSlices::send(slice, noc, b_panel_l1 + lo_bytes, slice_bytes);
#endif
                } else {
#ifndef ATEN_MM_ABLATE_B_MCAST
                    BSlices::receive(slice, noc);
#endif
                }
                cb_push_back(cb_b_chunk, (k_hi - k_lo) * bn);
            }
        }
        // read_a_panel: one cb_a_landed token per landed A slice (K padding zeroed).
        if constexpr (a_read_slices > 0 && a_read_split != 0) {
            if (a_injector) {
                MaybeDeviceZoneScope("reader_a_slices_landed");
                a_issue_upto(a_ahead);  // a_read_after_b: the first reads leave now
                for (uint32_t slice = 0; slice < a_read_slices; ++slice) {
                    if (a_panel.tiles(slice) == 0 || !a_reader_reads_slice<a_read_split>(slice)) {
                        continue;
                    }
                    if constexpr (k_pad_valid != 0) {
                        // Slice by slice: issue, full barrier (DRAM reads + K-pad NoC zeros), the RISC's K-pad share.
#ifndef ATEN_MM_ABLATE_A_READ
                        a_panel.read(slice, noc, a_cb);
#endif
                        noc_async_read_barrier();
                        if (a_panel.holds_k_pad(slice)) {
                            a_panel.fix_k_pad(slice);
                        }
                    } else {
                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, a_trid0 + slice);
                        a_issue_upto(slice + 1 + a_ahead);
                    }
                    cb_reserve_back(cb_a_landed, 1);
                    cb_push_back(cb_a_landed, 1);
                }
            }
        }

        // stream_a_rows: per slice, the injector's reads landed (K padding zeroed) and its send on the slot's channel
        // once every receiver has acked a free slot (the send returns once its source was read out: the slot is
        // rewritten depth slices later); a receiver reserves its slot (compute freed it), acks and waits for the data.
        // Every core pushes the slice to compute as soon as it has it.
        if constexpr (a_stream_depth > 0) {
            MaybeDeviceZoneScope("reader_a_stream");  // injector: reads landing + acks + sends; receiver: slot + data
            for (uint32_t i = 0; i < s_num_slices; ++i) {
                const uint32_t tiles = s_tiles(i);
                if (s_injector) {
                    if constexpr (k_pad_valid == 0) {
                        s_issue_upto(i + 1 + a_stream_ahead);
                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, a_trid0 + i % s_depth);
                    } else {
                        cb_reserve_back(cb_a_in, tiles);
                        s_read(i);
                        dataflow_kernel_lib::set_read_trid(noc, 0);
                        noc_async_read_barrier();  // the K-pad tiles' NoC zeros are not counted per transaction id
                        zero_a_k_pad_partial_cols<k_chunk_tiles>(
                            s_slot(i), a_tile_bytes, s_rows_valid(i), last_k_chunk_tiles - 1, a_k_pad_plan);
                    }
#ifndef ATEN_MM_ABLATE_A_MCAST
                    AStream::template send<dataflow_kernel_lib::SourceL1Guard::Guard>(
                        i % s_depth, noc, s_slot(i), tiles * a_tile_bytes);
#endif
                } else {
                    cb_reserve_back(cb_a_in, tiles);
#ifndef ATEN_MM_ABLATE_A_MCAST
                    AStream::receive(i % s_depth, noc);
#endif
                }
                cb_push_back(cb_a_in, tiles);
                ++s_pushed;
            }
            noc_async_atomic_barrier();  // a receiver's readiness acks are NoC atomics
        }
    }

    // ---- stream_k_windows (K-streamed 2D map, Refinement 7c): the core's blocks (one, or S consecutive ones of its
    // block-row on wide N), each in K windows; window g (the core's g-th: block g / num_k_chunks, window g %
    // num_k_chunks) carries A's bm x kw window along the block-row (ring slot / channel g % a_depth) and B's kw x bn
    // window along the block-column (slot / channel g % b_depth). An injector (its row's / column's diagonal core)
    // reads the window on NoC0 into its slot — up to a_stream_ahead windows ahead, into slots compute has freed — and
    // multicasts it once every receiver acked a free slot (the send returns once its source has been read out: the slot
    // is rewritten depth windows later); a receiver reserves its slot (compute freed it), acks and waits for the data.
    // A before B in every window on every core (a fixed order: no core waits on a step another core reaches later).
    // With S blocks per core A is re-read and re-sent for every block (the block-row's cores step through the same S
    // blocks). Window slots keep the nominal layout (A tile (r, k) at r * k_chunk_tiles + k, B tile (k, c) at k * bn +
    // c), only valid tiles are read; K padding is zeroed in a block's last window, which is read when it is sent (a
    // full barrier retires the K-pad NoC zeros). A block's bias row tiles are this core's own reads, issued with its
    // first window. Guarded divisors keep the other builds well-defined. ----
    if constexpr (kstream) {
        static_assert(
            !kstream || (a_stream_depth > 0 && a_stream_slice_rows == 0),
            "aten_mm: K-streamed panels ring both operands");  // (evaluated in every build: kernel_main is no template)
        constexpr uint32_t a_depth = a_stream_depth != 0 ? a_stream_depth : 1;
        constexpr uint32_t b_depth = b_stream_depth != 0 ? b_stream_depth : 1;
        const uint32_t num_windows = num_blocks_this_core * num_k_chunks;  // the core's windows over its blocks
        const bool core_holds_k_pad = (k_pad_valid != 0) && (k_tile_end == tensor_k_tiles);
        // Window g's injector: its ring slot's sender (the host spreads the slots' senders over the block-row /
        // block-column, so a_depth / b_depth cores share each ring's DRAM reads and multicasts).
        auto a_inj = [&](uint32_t g) { return AStream::can_send(g % a_depth); };
        auto b_inj = [&](uint32_t g) { return BStream::can_send(g % b_depth); };
        const uint32_t a_window_bytes = a_window_tiles * a_tile_bytes;
        const uint32_t b_window_bytes = b_window_tiles * b_tile_bytes;
        const uint32_t a_ring = get_write_ptr(cb_a_in);  // nothing pushed yet: the rings' first slots
        const uint32_t b_ring = get_write_ptr(cb_b_chunk);
        // Transaction ids: the bias 1, A slot s 2 + s, B slot s 2 + a_depth + s.
        constexpr uint32_t bias_trid = 1;
        constexpr uint32_t a_trid0 = 2;
        constexpr uint32_t b_trid0 = 2 + a_depth;
        // Block i of this core: its tile origin and valid extents (decoded as the writer does).
        struct KBlock {
            uint32_t batch_group, m0, n0, valid_rows, valid_cols;
        };
        // The block rectangle's blocks past the matrix (a ragged edge) have no valid rows / columns: nothing is read
        // for them, the rings still step through their windows (the block-row / block-column stays in lockstep).
        auto k_block = [&](uint32_t i) {
            uint32_t batch_group, mb, nb;
            if constexpr (block_run != 0) {
                batch_group = 0;
                mb = block_start / num_blocks_n + i / block_run;
                nb = block_start % num_blocks_n + i % block_run;
            } else {
                const uint32_t id = block_start + i;
                batch_group = id / blocks_per_group;
                mb = (id / num_blocks_n) % num_blocks_m;
                nb = id % num_blocks_n;
            }
            const uint32_t m0 = mb * bm;
            const uint32_t n0 = nb * bn;
            return KBlock{
                batch_group,
                m0,
                n0,
                m0 >= group_m_tiles ? 0u : ((group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm),
                n0 >= tensor_n_tiles ? 0u : ((tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn)};
        };
        auto window_of = [&](uint32_t g) { return g % num_k_chunks; };
        auto k_width = [&](uint32_t g) {
            return window_of(g) == num_k_chunks - 1 ? last_k_chunk_tiles : k_chunk_tiles;
        };
        auto has_k_pad = [&](uint32_t g) { return core_holds_k_pad && window_of(g) == num_k_chunks - 1; };
        auto read_a = [&](uint32_t g) {
            const KBlock blk = k_block(g / num_k_chunks);
            dataflow_kernel_lib::set_read_trid(noc, a_trid0 + g % a_depth);
#ifndef ATEN_MM_ABLATE_A_READ
            load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                a_acc,
                a_ring + (g % a_depth) * a_window_bytes,
                a_tile_bytes,
                blk.batch_group * a_batch_stride_tiles,
                blk.m0,
                blk.valid_rows,
                k_tile_begin + window_of(g) * k_chunk_tiles,
                k_width(g),
                has_k_pad(g),
                a_k_pad_plan,
                noc,
                a_cb);
#else
            (void)blk;
#endif
        };
        auto read_b = [&](uint32_t g) {
            const KBlock blk = k_block(g / num_k_chunks);
            dataflow_kernel_lib::set_read_trid(noc, b_trid0 + g % b_depth);
#ifndef ATEN_MM_ABLATE_B_READ
            load_b_window<
                tensor_k_tiles,
                tensor_n_tiles,
                bn,
                transpose_b,
                b_column_major_issue,
                b_noc1_period,
                BPass::AllNoc0>(
                b_acc,
                b_ring + (g % b_depth) * b_window_bytes,
                b_tile_bytes,
                blk.batch_group * b_batch_stride_tiles,
                blk.n0,
                blk.valid_cols,
                k_tile_begin + window_of(g) * k_chunk_tiles,
                k_width(g),
                has_k_pad(g),
                b_k_pad_plan,
                noc,
                b_cb,
                0,
                0);
#else
            (void)blk;
#endif
        };
        // Injector read-ahead: windows [issued, end) whose slots are free (blocking for the window to send next,
        // non-blocking beyond it); a K-padded window is read only when it is the next to send.
        uint32_t a_issued = 0, b_issued = 0, pushed = 0;
        // The windows [issued, end) this core injects (another member's are received in turn), into slots its compute
        // has freed: blocking for the window to send next, non-blocking beyond it (its next window, a ring ahead).
        auto issue = [&](uint32_t& issued, uint32_t end, uint32_t cb, uint32_t window_tiles, auto read, auto inj) {
            for (; issued < end && issued < num_windows; ++issued) {
                if (!inj(issued)) {
                    continue;
                }
                if (issued > pushed &&
                    (has_k_pad(issued) || !cb_pages_reservable_at_back(cb, (issued - pushed + 1) * window_tiles))) {
                    break;
                }
                cb_reserve_back(cb, (issued - pushed + 1) * window_tiles);
                read(issued);
            }
            dataflow_kernel_lib::set_read_trid(noc, 0);
        };
        // Window g's reads landed: per transaction id, or a full barrier + the RISC's K-pad share for a K-padded one.
        auto landed = [&](uint32_t g, uint32_t trid, uint32_t l1, bool is_a) {
            if (!has_k_pad(g)) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                return;
            }
            noc_async_read_barrier();  // the K-pad tiles' NoC zeros are not counted per transaction id
            if constexpr (k_pad_valid != 0) {
                const KBlock blk = k_block(g / num_k_chunks);
                if (is_a) {
                    zero_a_k_pad_partial_cols<k_chunk_tiles>(
                        l1, a_tile_bytes, blk.valid_rows, k_width(g) - 1, a_k_pad_plan);
                } else if (b_k_pad_plan.cpu_col_byte != 0) {
                    for (uint32_t c = 0; c < blk.valid_cols; ++c) {
                        zero_k_pad_partial_cols(l1 + ((k_width(g) - 1) * bn + c) * b_tile_bytes, b_k_pad_plan);
                    }
                }
            }
        };
        MaybeDeviceZoneScope("reader_k_stream");  // injectors: reads landing + acks + sends; receivers: slots + data
        for (uint32_t g = 0; g < num_windows; ++g) {
            const uint32_t a_l1 = a_ring + (g % a_depth) * a_window_bytes;
            const uint32_t b_l1 = b_ring + (g % b_depth) * b_window_bytes;
            const bool first_window = window_of(g) == 0;
            if constexpr (has_bias) {
                if (first_window) {  // this core's own bias reads, retired with the block's first window
                    const KBlock blk = k_block(g / num_k_chunks);
                    cb_reserve_back(cb_bias, bn);
                    dataflow_kernel_lib::set_read_trid(noc, bias_trid);
#ifndef ATEN_MM_ABLATE_BIAS_READ
                    load_bias_row0(bias_acc, get_write_ptr(cb_bias), bias_tile_bytes, blk.n0, blk.valid_cols);
#else
                    (void)blk;
#endif
                    dataflow_kernel_lib::set_read_trid(noc, 0);
                }
            }
            if (a_inj(g)) {
                issue(a_issued, g + a_depth + a_stream_ahead, cb_a_in, a_window_tiles, read_a, a_inj);
                landed(g, a_trid0 + g % a_depth, a_l1, true);
#ifndef ATEN_MM_ABLATE_A_MCAST
                AStream::template send<dataflow_kernel_lib::SourceL1Guard::Guard>(
                    g % a_depth, noc, a_l1, a_window_bytes);
#endif
            } else {
                cb_reserve_back(cb_a_in, a_window_tiles);
#ifndef ATEN_MM_ABLATE_A_MCAST
                AStream::receive(g % a_depth, noc);
#endif
            }
            if constexpr (!kstream_b_on_writer) {
                if (b_inj(g)) {
                    issue(b_issued, g + b_depth + a_stream_ahead, cb_b_chunk, b_window_tiles, read_b, b_inj);
                    landed(g, b_trid0 + g % b_depth, b_l1, false);
#ifndef ATEN_MM_ABLATE_B_MCAST
                    BStream::template send<dataflow_kernel_lib::SourceL1Guard::Guard>(
                        g % b_depth, noc, b_l1, b_window_bytes);
#endif
                } else {
                    cb_reserve_back(cb_b_chunk, b_window_tiles);
#ifndef ATEN_MM_ABLATE_B_MCAST
                    BStream::receive(g % b_depth, noc);
#endif
                }
            }
            if constexpr (has_bias) {
                if (first_window) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, bias_trid);
                    cb_push_back(cb_bias, bn);
                }
            }
            cb_push_back(cb_a_in, a_window_tiles);
            if constexpr (!kstream_b_on_writer) {
                cb_push_back(cb_b_chunk, b_window_tiles);
            }
            ++pushed;
        }
        noc_async_atomic_barrier();  // a receiver's readiness acks are NoC atomics
    }

    // ---- stream_windows_pipelined (pipe_depth > 0: the bfloat16 engine's 1D map, this reader's own A, K tile-aligned;
    // a row bias read per block): the core's windows over its blocks in order (block g / W, window g % W; every block of a core covers
    // the same K range on this engine). Window g goes into ring slot g % (pipe_depth + 1) of cb_a_in and cb_b_chunk
    // (each ring exactly pipe_depth + 1 windows, so the write pointer steps through the slots in order), its reads
    // tagged with transaction id 1 + g % pipe_depth on NoC0 (and on NoC1 for this core's B NoC1 share, open from the
    // start: BRISC never reads here). Up to pipe_depth windows are on the wire ahead of the one compute waits for,
    // each into slots compute has freed (cumulative reserves, blocking only for the next window), so a window's DRAM
    // latency hides behind the others' transfers instead of following the previous window's barrier. ----
    if constexpr (pipe_depth > 0) {
        constexpr uint32_t pd =
            pipe_depth != 0 ? pipe_depth : 1;  // guarded divisor: the branch compiles in every build
        constexpr uint32_t slots = pd + 1;
        const uint32_t a_ring = get_write_ptr(cb_a_in);  // nothing reserved yet: the rings' first slots
        const uint32_t b_ring = get_write_ptr(cb_b_chunk);
        const uint32_t a_window_bytes = a_window_tiles * a_tile_bytes;
        const uint32_t b_window_bytes = b_window_tiles * b_tile_bytes;
        const uint32_t windows_per_block = num_k_chunks;
        const uint32_t num_windows = num_blocks_this_core * windows_per_block;
        // Row bias: block i's bias row tiles are read (transaction id bias_trid) ahead of it (block 0's before the first
        // window, block i + 1's once block i's last window is pushed) and pushed with its first window (compute's
        // DEST-resident block preloads them before its first K window); the bias CB holds two blocks' rows.
        constexpr uint32_t bias_trid = pd + (a_ring_1d ? a_stream_depth : 0) + 1;
        auto bias_issue = [&](uint32_t i) {
            if constexpr (has_bias) {
                const uint32_t block_id = block_start + i;
                const uint32_t j = block_id % num_blocks_n;
                uint32_t n_first = j * bn, valid_cols, col_step = 1;
                if constexpr (b_stride_banks != 0) {
                    constexpr uint32_t sb = b_stride_banks != 0 ? b_stride_banks : 1;
                    constexpr uint32_t residue_cols = tensor_n_tiles / sb;
                    const uint32_t q0 = (j / sb) * bn;
                    n_first = j % sb + sb * q0;
                    valid_cols = (residue_cols - q0) < bn ? (residue_cols - q0) : bn;
                    col_step = sb;
                } else {
                    valid_cols = (tensor_n_tiles - n_first) < bn ? (tensor_n_tiles - n_first) : bn;
                }
                cb_reserve_back(cb_bias, bn);
                noc_async_read_set_trid(bias_trid, 0);
#ifndef ATEN_MM_ABLATE_BIAS_READ
                load_bias_row0(bias_acc, get_write_ptr(cb_bias), bias_tile_bytes, n_first, valid_cols, col_step);
#else
                (void)n_first;
                (void)valid_cols;
                (void)col_step;
#endif
                noc_async_read_set_trid(0, 0);
            }
        };
        // At window g, before its push: the block's bias rows (its first window).
        auto bias_first = [&](uint32_t g) {
            if constexpr (has_bias) {
                if (g % windows_per_block == 0) {
                    noc_async_read_barrier_with_trid(bias_trid, 0);
                    cb_push_back(cb_bias, bn);
                }
            }
        };
        // After window g's push: the next block's bias reads (its last window).
        auto bias_last = [&](uint32_t g) {
            if constexpr (has_bias) {
                if (g % windows_per_block == windows_per_block - 1 && g / windows_per_block + 1 < num_blocks_this_core) {
                    bias_issue(g / windows_per_block + 1);
                }
            }
        };
        if constexpr (has_bias) {
            if (num_windows > 0) {
                bias_issue(0);
            }
        }
        auto issue = [&](uint32_t g) {
            const uint32_t i = g / windows_per_block;
            const uint32_t c = g - i * windows_per_block;
            const uint32_t block_id = block_start + i;
            const uint32_t m0 = ((block_id / num_blocks_n) % num_blocks_m) * bm;
            const uint32_t n0 = (block_id % num_blocks_n) * bn;
            const uint32_t batch_group = block_id / blocks_per_group;
            const uint32_t valid_rows = (group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm;
            const uint32_t valid_cols = (tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn;
            const uint32_t k0 = k_tile_begin + c * k_chunk_tiles;
            const uint32_t k_width = c == windows_per_block - 1 ? last_k_chunk_tiles : k_chunk_tiles;
            const uint32_t trid = 1 + g % pd;
            noc_async_read_set_trid(trid, 0);
            if (b_noc1_share) {
                noc_async_read_set_trid(trid, 1);
            }
            if constexpr (!ablate_a_read) {
                load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                    a_acc,
                    a_ring + (g % slots) * a_window_bytes,
                    a_tile_bytes,
                    batch_group * a_batch_stride_tiles,
                    m0,
                    valid_rows,
                    k0,
                    k_width,
                    false,
                    a_k_pad_plan,
                    noc,
                    a_cb,
                    0,
                    a_trim_rows);
            }
            auto issue_b = [&](auto pass) {
                load_b_window<
                    tensor_k_tiles,
                    tensor_n_tiles,
                    bn,
                    transpose_b,
                    b_column_major_issue,
                    b_noc1_period,
                    decltype(pass)::value>(
                    b_acc,
                    b_ring + (g % slots) * b_window_bytes,
                    b_tile_bytes,
                    batch_group * b_batch_stride_tiles,
                    n0,
                    valid_cols,
                    k0,
                    k_width,
                    false,
                    b_k_pad_plan,
                    noc,
                    b_cb,
                    0,
                    b_noc1_phase);
            };
            if (b_noc1_share) {
                issue_b(std::integral_constant<BPass, BPass::Balanced>{});
            } else {
                issue_b(std::integral_constant<BPass, BPass::AllNoc0>{});
            }
        };
        if constexpr (!a_ring_1d) {
            MaybeDeviceZoneScope("reader_pipelined");  // occupancy: reserves, issue and per-window waits together
            uint32_t issued = 0;
            for (uint32_t g = 0; g < num_windows; ++g) {
                for (; issued < num_windows && issued < g + pd; ++issued) {
                    const uint32_t ahead = issued - g;  // windows reserved past the pushed ones
                    if (ahead > 0 && !(cb_pages_reservable_at_back(cb_a_in, (ahead + 1) * a_window_tiles) &&
                                       cb_pages_reservable_at_back(cb_b_chunk, (ahead + 1) * b_window_tiles))) {
                        break;  // compute still holds the slot: issue it on a later window
                    }
                    cb_reserve_back(cb_a_in, (ahead + 1) * a_window_tiles);
                    cb_reserve_back(cb_b_chunk, (ahead + 1) * b_window_tiles);
                    issue(issued);
                }
                bias_first(g);
                const uint32_t trid = 1 + g % pd;
                noc_async_read_barrier_with_trid(trid, 0);
                if (b_noc1_share) {
                    noc_async_read_barrier_with_trid(trid, 1);
                }
                cb_push_back(cb_a_in, a_window_tiles);
                cb_push_back(cb_b_chunk, b_window_tiles);
                bias_last(g);
            }
        } else {
            // ---- stream_a_ring_1d: A window g in ring slot g % a_depth of cb_a_in (the ring exactly a_depth windows)
            // on ring channel g % a_depth (Flag data-ready + readiness handshake): the block-row's injector reads it
            // (transaction id pd + 1 + g % a_depth, up to a_depth windows ahead into slots its own compute has freed)
            // and multicasts it once every receiver acked a free slot (the send returns once its source was read out:
            // the slot is rewritten a_depth windows later); a receiver reserves its slot (its compute freed it), acks
            // and waits for the data. B window g: this core's own reads, pd windows ahead (as above). Every core
            // takes A before waiting for B, in window order (no core waits on a step another core reaches later). ----
            constexpr uint32_t a_depth = a_stream_depth != 0 ? a_stream_depth : 1;
            using ARing = RingChannels<a_stream_ct_offset, a_stream_rt_offset, a_stream_depth>;
            // The sender of window g: slot g % a_depth's injector (one member of the block-row per slot, so the A
            // reads and multicasts are shared by a_depth cores).
            auto sends = [&](uint32_t g) { return ARing::should_send(g % a_depth, g / a_depth); };
            uint32_t a_issued = 0, b_issued = 0;
            auto issue_a = [&](uint32_t g) {
                const uint32_t i = g / windows_per_block;
                const uint32_t c = g - i * windows_per_block;
                const uint32_t block_id = block_start + i;
                const uint32_t m0 = ((block_id / num_blocks_n) % num_blocks_m) * bm;
                const uint32_t batch_group = block_id / blocks_per_group;
                noc_async_read_set_trid(pd + 1 + g % a_depth, 0);
#ifndef ATEN_MM_ABLATE_A_READ
                load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                    a_acc,
                    a_ring + (g % a_depth) * a_window_bytes,
                    a_tile_bytes,
                    batch_group * a_batch_stride_tiles,
                    m0,
                    (group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm,
                    k_tile_begin + c * k_chunk_tiles,
                    c == windows_per_block - 1 ? last_k_chunk_tiles : k_chunk_tiles,
                    false,
                    a_k_pad_plan,
                    noc,
                    a_cb,
                    0,
                    a_trim_rows);
#else
                (void)m0;
                (void)batch_group;
#endif
            };
            auto issue_b = [&](uint32_t g) {
                const uint32_t i = g / windows_per_block;
                const uint32_t c = g - i * windows_per_block;
                const uint32_t block_id = block_start + i;
                const uint32_t n0 = (block_id % num_blocks_n) * bn;
                const uint32_t batch_group = block_id / blocks_per_group;
                const uint32_t valid_cols = (tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn;
                const uint32_t k0 = k_tile_begin + c * k_chunk_tiles;
                const uint32_t k_width = c == windows_per_block - 1 ? last_k_chunk_tiles : k_chunk_tiles;
                const uint32_t trid = 1 + g % pd;
                noc_async_read_set_trid(trid, 0);
                if (b_noc1_share) {
                    noc_async_read_set_trid(trid, 1);
                }
                if constexpr (b_stride_banks != 0) {
                    constexpr uint32_t sb = b_stride_banks != 0 ? b_stride_banks : 1;
                    constexpr uint32_t residue_cols = tensor_n_tiles / sb;
                    const uint32_t j = block_id % num_blocks_n;
                    const uint32_t q0 = (j / sb) * bn;
                    load_b_window_strided<tensor_n_tiles, bn, b_noc1_period>(
                        b_acc,
                        b_ring + (g % slots) * b_window_bytes,
                        b_tile_bytes,
                        batch_group * b_batch_stride_tiles,
                        j % sb + sb * q0,
                        (residue_cols - q0) < bn ? (residue_cols - q0) : bn,
                        k0,
                        k_width,
                        b_noc1_share,
                        b_noc1_phase);
                    return;
                }
                auto pass_b = [&](auto pass) {
                    load_b_window<
                        tensor_k_tiles,
                        tensor_n_tiles,
                        bn,
                        transpose_b,
                        b_column_major_issue,
                        b_noc1_period,
                        decltype(pass)::value>(
                        b_acc,
                        b_ring + (g % slots) * b_window_bytes,
                        b_tile_bytes,
                        batch_group * b_batch_stride_tiles,
                        n0,
                        valid_cols,
                        k0,
                        k_width,
                        false,
                        b_k_pad_plan,
                        noc,
                        b_cb,
                        0,
                        b_noc1_phase);
                };
                if (b_noc1_share) {
                    pass_b(std::integral_constant<BPass, BPass::Balanced>{});
                } else {
                    pass_b(std::integral_constant<BPass, BPass::AllNoc0>{});
                }
            };
            MaybeDeviceZoneScope("reader_a_ring_1d");  // injector: A reads + acks + sends; all: B issue + waits
            for (uint32_t g = 0; g < num_windows; ++g) {
                // B read-ahead: windows [b_issued, g + pd) whose slots compute has freed (blocking for window g only).
                for (; b_issued < num_windows && b_issued < g + pd; ++b_issued) {
                    const uint32_t ahead = b_issued - g;
                    if (ahead > 0 && !cb_pages_reservable_at_back(cb_b_chunk, (ahead + 1) * b_window_tiles)) {
                        break;
                    }
                    cb_reserve_back(cb_b_chunk, (ahead + 1) * b_window_tiles);
                    issue_b(b_issued);
                }
                if (sends(g)) {
                    // A read-ahead: the windows this core sends, into its own free slots (blocking for window g only).
                    if (a_issued < g) {
                        a_issued = g;
                    }
                    for (; a_issued < num_windows && a_issued < g + a_depth; ++a_issued) {
                        if (!sends(a_issued)) {
                            continue;  // another member's window: received in turn
                        }
                        const uint32_t ahead = a_issued - g;
                        if (ahead > 0 && !cb_pages_reservable_at_back(cb_a_in, (ahead + 1) * a_window_tiles)) {
                            break;
                        }
                        cb_reserve_back(cb_a_in, (ahead + 1) * a_window_tiles);
                        issue_a(a_issued);
                    }
                    noc_async_read_barrier_with_trid(pd + 1 + g % a_depth, 0);
#ifndef ATEN_MM_ABLATE_A_MCAST
                    ARing::send(g % a_depth, noc, a_ring + (g % a_depth) * a_window_bytes, a_window_bytes);
#endif
                } else {
                    cb_reserve_back(cb_a_in, a_window_tiles);
#ifndef ATEN_MM_ABLATE_A_MCAST
                    ARing::receive(g % a_depth, g / a_depth, noc);
#endif
                }
                bias_first(g);
                const uint32_t trid = 1 + g % pd;
                noc_async_read_barrier_with_trid(trid, 0);
                if (b_noc1_share) {
                    noc_async_read_barrier_with_trid(trid, 1);
                }
                cb_push_back(cb_a_in, a_window_tiles);
                cb_push_back(cb_b_chunk, b_window_tiles);
                bias_last(g);
            }
            noc_async_atomic_barrier();  // a receiver's readiness acks are NoC atomics
        }
        noc_async_read_set_trid(0, 0);
        if (b_noc1_share) {
            noc_async_read_set_trid(0, 1);
        }
    }

    for (uint32_t i = 0; i < (b_mcast_slices > 0 || kstream || pipe_depth > 0 ? 0 : num_blocks_this_core); ++i) {
        const uint32_t block_id = block_start + i;
        const uint32_t n_block = block_id % num_blocks_n;
        const uint32_t m_block = (block_id / num_blocks_n) % num_blocks_m;
        const uint32_t batch_group = block_id / blocks_per_group;

        const uint32_t m0 = m_block * bm;
        const uint32_t n0 = n_block * bn;
        const uint32_t valid_rows = (group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm;
        const uint32_t valid_cols = (tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn;
        // The A tile rows this core loads: [a_tile_begin, a_rows_end) of the block's valid tile rows.
        const uint32_t a_rows_end = a_tile_end < valid_rows ? a_tile_end : valid_rows;
        const uint32_t a_rows = a_rows_end > a_tile_begin ? a_rows_end - a_tile_begin : 0;
        const uint32_t a_group_base_page = batch_group * a_batch_stride_tiles;
        const uint32_t b_group_base_page = batch_group * b_batch_stride_tiles;

        // This segment's K range and windows.
        const uint32_t seg_k_begin = i == 0 ? k_tile_begin : 0;
        const uint32_t seg_k_end = i == num_blocks_this_core - 1 ? k_tile_end : tensor_k_tiles;
        const uint32_t seg_k_chunks =
            i == 0 ? num_k_chunks : (seg_k_end - seg_k_begin + k_chunk_tiles - 1) / k_chunk_tiles;
        const uint32_t seg_last_k_chunk_tiles =
            i == 0 ? last_k_chunk_tiles : seg_k_end - seg_k_begin - (seg_k_chunks - 1) * k_chunk_tiles;
        // The segment's last window holds K tile Kt-1 (the padded one) iff its K range reaches the end of K.
        const bool seg_holds_k_pad = (k_pad_valid != 0) && (seg_k_end == tensor_k_tiles);
        // load_block_bias: this core finishes the block (not a peer's K tail).
        [[maybe_unused]] const bool seg_bias = has_bias && !(i == 0 && k_slice_role == K_SLICE_PEER);

        // load_block_operands: seg_k_chunks windows covering [seg_k_begin, seg_k_end).
        // Stage zone (permanent, per block): occupancy of the block's K stream — ring reserves (back-pressure from
        // compute), read issue and barriers together; split them by ablation (PERF_ABLATION_DEFINES).
        MaybeDeviceZoneScope("reader_block");
        // Rotated window order: window seg_rotation first, wrapping; CB slots and the K padding follow the window
        // index, not the order.
        const uint32_t seg_rotation = k_rotation < seg_k_chunks ? k_rotation : k_rotation % seg_k_chunks;
        for (uint32_t step = 0; step < seg_k_chunks; ++step) {
            const uint32_t chunk =
                (step + seg_rotation < seg_k_chunks) ? step + seg_rotation : step + seg_rotation - seg_k_chunks;
            const uint32_t k0 = seg_k_begin + chunk * k_chunk_tiles;
            const bool last_chunk = chunk == seg_k_chunks - 1;
            const uint32_t k_width = last_chunk ? seg_last_k_chunk_tiles : k_chunk_tiles;
            // The window holding K tile Kt-1 (once per block); constant-folded away when K is tile-aligned.
            const bool has_k_pad = (k_pad_valid != 0) && seg_holds_k_pad && last_chunk;

            if constexpr (has_bias) {
                if (seg_bias && step == 0) {  // issued with the block's first window, retired by its barrier
                    cb_reserve_back(cb_bias, bn);
                    const uint32_t bias_l1 = get_write_ptr(cb_bias);
#ifndef ATEN_MM_ABLATE_BIAS_READ  // perf-only ablation (host PERF_ABLATION_DEFINES): bias payload skipped, sync kept
                    load_bias_row0(bias_acc, bias_l1, bias_tile_bytes, n0, valid_cols);
#else
                    (void)bias_l1;
#endif
                }
            }
            if constexpr (!a_from_writer) {
                cb_reserve_back(cb_a_in, a_window_tiles);
            }
            cb_reserve_back(cb_b_chunk, b_window_tiles);
            const uint32_t a_l1 =
                a_from_writer ? 0 : get_write_ptr(cb_a_in) + a_tile_begin * k_chunk_tiles * a_tile_bytes;
            const uint32_t b_l1 = get_write_ptr(cb_b_chunk);
            if constexpr (!a_from_writer && !ablate_a_read) {
                load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                    a_acc,
                    a_l1,
                    a_tile_bytes,
                    a_group_base_page,
                    m0 + a_tile_begin,
                    a_rows,
                    k0,
                    k_width,
                    has_k_pad,
                    a_k_pad_plan,
                    noc,
                    a_cb,
                    0,
                    a_trim_rows);
            }
            // One B issue pass (BPass) over the window.
            auto issue_b = [&](auto pass) {
                load_b_window<
                    tensor_k_tiles,
                    tensor_n_tiles,
                    bn,
                    transpose_b,
                    b_column_major_issue,
                    b_noc1_period,
                    decltype(pass)::value>(
                    b_acc,
                    b_l1,
                    b_tile_bytes,
                    b_group_base_page,
                    n0,
                    valid_cols,
                    k0,
                    k_width,
                    has_k_pad,
                    b_k_pad_plan,
                    noc,
                    b_cb,
                    b_issue_rotation % k_width,
                    b_noc1_phase);
            };
            if (!b_noc1_share) {
                issue_b(std::integral_constant<BPass, BPass::AllNoc0>{});
            } else if (noc1_open) {
                issue_b(std::integral_constant<BPass, BPass::Balanced>{});
            } else {
                // A panel still on its way (A multicast on NoC1): the NoC0 share first, then the NoC1-assigned tiles
                // on NoC1 as soon as the panel lands, or on NoC0 once the NoC0 share has drained.
                issue_b(std::integral_constant<BPass, BPass::Noc0Share>{});
                while (true) {
                    if (a_panel_landed()) {
                        open_noc1();
                        issue_b(std::integral_constant<BPass, BPass::Noc1ShareOnNoc1>{});
                        break;
                    }
                    if (ncrisc_noc_reads_flushed(noc_index)) {
                        issue_b(std::integral_constant<BPass, BPass::Noc1ShareOnNoc0>{});
                        break;
                    }
                }
            }
            noc_async_read_barrier();  // DRAM reads and K-pad NoC zeros of the window (NoC0)
            if (noc1_open) {
                noc_async_read_barrier(1);  // the window's NoC1 share
            }
            if constexpr (has_bias) {
                if (seg_bias && step == 0) {
                    cb_push_back(cb_bias, bn);
                }
            }

            if constexpr (k_pad_valid != 0) {
                if (has_k_pad) {  // partial K columns left to the RISC (A / B only when K runs along the columns)
                    if constexpr (!a_from_writer) {
                        zero_a_k_pad_partial_cols<k_chunk_tiles>(a_l1, a_tile_bytes, a_rows, k_width - 1, a_k_pad_plan);
                    }
                    if (b_k_pad_plan.cpu_col_byte != 0) {
                        for (uint32_t c = 0; c < valid_cols; ++c) {
                            zero_k_pad_partial_cols(b_l1 + ((k_width - 1) * bn + c) * b_tile_bytes, b_k_pad_plan);
                        }
                    }
                }
            }
            if constexpr (!a_from_writer) {
                cb_push_back(cb_a_in, a_window_tiles);
            }
            cb_push_back(cb_b_chunk, b_window_tiles);
        }
    }

    // gather_partials (split-K node with children, Refinement 5): after this core's own K stream, wait until all its
    // children's fp32 partials have landed in cb_partial_gather (each child's writer increments this semaphore after
    // its write completed), then hand them to compute in one push. The child count is a runtime arg: Gk - 1 on the
    // bfloat16 root (flat combine), the node's children in the float32 combine tree, 0 on a leaf / unsplit core.
    if constexpr (num_k_slices > 1) {
        const uint32_t num_children = get_arg_val<uint32_t>(aten_mm_args::reader_rt::NUM_CHILDREN);
        if (num_children > 0) {
            MaybeDeviceZoneScope("reader_gather_wait");  // the slowest child's partial landing
            const uint32_t gather_tiles = num_children * bm * bn;
            Semaphore<> gathered(sem_partial_gather);
            cb_reserve_back(cb_partial_gather, gather_tiles);
            gathered.wait(num_children);
            gathered.set(0);
            cb_push_back(cb_partial_gather, gather_tiles);
        }
    }
    // Every write (the injectors' multicasts, NoC zero fills) acked and every atomic (the ring receivers' readiness
    // acks) retired before the kernel ends: the next kernel's barriers on this core count from these counters.
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
