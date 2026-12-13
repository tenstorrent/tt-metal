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
// 2D map (regime bf16_out2d_mcast2d, Refinement 7b): the group is one row or column of the sub-grid (one rectangle),
// its injector the core on the sub-grid's diagonal; the panel is ONE whole-K window cut into row slices (APanel
// unit_rows = the compute subblock height: compute multiplies each slice's rows as soon as it has them); the injector's
// READER reads the slices on NoC0 and hands each over with a cb_a_landed token (a_read_split), this RISC only
// multicasts them; with the writer reading, a_read_ahead slices are in flight ahead of the one sent (up-front issue
// blocked on the NoC's outstanding-read credits until most of the panel was on the wire, holding the first send).
//
// Streamed 2D maps (Refinement 7c): the reader delivers A (and B) through its rings; this kernel only stores — the
// streamed rows' output ring row by row as compute packs it, or each block of the K-streamed map (S of them per core on
// wide N) after its downcast.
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
// a time (store_row): one wait_front(bn), the row's valid tiles written back to back, one flush, one pop_front(bn).
// Ragged block edges: rows / columns past the tensor are never written, but every wait / pop stays at the nominal bn so
// the CB ring closes exactly once per block. 2D map, parked knob EARLY_STORE_DRAIN: an A receiver stores the rows
// compute has finished between A slices (non-blocking, cb_pages_available_at_front); measured slower (the stores
// compete with the A delivery), so by default the block is stored after the panel.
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
#include "aten_mm_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

using namespace aten_mm;

namespace {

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

// The K-streamed map's B window on this RISC's NoC (the writer's NoC1): K tiles [k0, k0 + k_width) of the block's
// columns [n0, n0 + valid_cols) into slot (k, c) at k * bn + c, the K-padded last tile through its plan; column by
// column with B stored transposed (consecutive pages), else K row by K row.
template <uint32_t tensor_k_tiles, uint32_t tensor_n_tiles, uint32_t bn, bool transpose_b, typename Accessor>
FORCE_INLINE void writer_load_b_window(
    const Accessor& b_acc,
    uint32_t l1_base,
    uint32_t tile_bytes,
    uint32_t n0,
    uint32_t valid_cols,
    uint32_t k0,
    uint32_t k_width,
    bool has_k_pad,
    const KPadTilePlan& k_pad_plan,
    const Noc& noc,
    const CircularBuffer& cb) {
    auto read_tile = [&](uint32_t k, uint32_t c) {
        const uint32_t page = transpose_b ? (n0 + c) * tensor_k_tiles + (k0 + k) : (k0 + k) * tensor_n_tiles + (n0 + c);
        const uint32_t l1 = l1_base + (k * bn + c) * tile_bytes;
        if (has_k_pad && k == k_width - 1) {
            read_k_padded_tile(b_acc, page, l1, k_pad_plan, noc, cb);
            return;
        }
        noc_async_read_page(page, b_acc, l1);
    };
    if constexpr (transpose_b) {
        for (uint32_t c = 0; c < valid_cols; ++c) {
            for (uint32_t k = 0; k < k_width; ++k) {
                read_tile(k, c);
            }
        }
    } else {
        for (uint32_t k = 0; k < k_width; ++k) {
            for (uint32_t c = 0; c < valid_cols; ++c) {
                read_tile(k, c);
            }
        }
    }
}

// The K-streamed B ring's transaction ids on NoC1 (one per ring slot, this RISC's alone there on the 2D maps).
constexpr uint32_t B_RING_TRID0 = 1;
// The residual ring's transaction ids (one per slot), the top ones: above the A panel slices' (1..8) and the B ring's.
constexpr uint32_t RESIDUAL_TRID0 = NOC_MAX_TRANSACTION_ID + 1 - aten_mm_args::cb::RESIDUAL_SLOTS;
static_assert(RESIDUAL_TRID0 > 8, "aten_mm: the residual ring's transaction ids overlap the A slices'");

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
    // One injector per panel slice (A_MCAST_MULTI_INJECTOR): slice s's channel has the group's core s as its fixed
    // sender, so the panel's DRAM reads and multicasts spread over the group instead of queueing on its first core.
    constexpr bool a_multi_injector = get_compile_time_arg_val(a_args.next_compile_time_args_offset()) != 0;
    // A bank stagger (Refinement 7b): the injector of block-row m starts each row's K reads at tile m (wrapping), so
    // the block-rows' injectors, whose rows all start on the same DRAM bank, spread over the banks. 0: in order.
    constexpr bool a_issue_stagger = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 1) != 0;
    // read_a_panel (2D map, Refinement 7b): which A slices the injector's READER reads on NoC0 and hands over with one
    // cb_a_landed token each (aten_mm::a_reader_reads_slice: 0 none, 1 every slice, 2 the even ones); this kernel reads
    // the others on NoC1 and multicasts every slice.
    constexpr uint32_t a_read_split = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t cb_a_landed = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 3);
    // A panel slice unit (2D map, Refinement 7b): 0 = whole K windows; > 0 = this many rows of the whole-K window (the
    // row-sliced panel compute consumes chunk of rows by chunk of rows).
    constexpr uint32_t a_slice_unit_rows = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 4);
    // Injector read-ahead (Refinement 7b): slices whose DRAM reads are in flight before the first send (and, after each
    // send, the next one issued); 0 = every slice's reads up front. Issuing blocks once the NoC's outstanding-read
    // credits run out, so up-front issue holds the first send until most of the panel is on the wire.
    constexpr uint32_t a_read_ahead = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 5);
    // Early drain of finished output rows between A slices (2D map, receivers; host knob EARLY_STORE_DRAIN).
    constexpr bool early_drain = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 6) != 0;
    // Bank-strided B columns (the reader's load_b_window_strided; 0: contiguous): block column c of n-block j is
    // output column r + S * (q0 + c), r = j % S, q0 = (j / S) * bn, S this; the residue holds tensor_n_tiles / S.
    constexpr uint32_t out_stride_banks = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 7);
    // K-streamed map's block rectangle (the reader's block_run): blocks past the matrix are empty (nothing stored).
    constexpr uint32_t block_run = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 8);
    // K-streamed map's B ring (Refinement 10; 0: none here): this kernel reserves and pushes cb_b_chunk's windows,
    // the slot's injector reading its window on NoC1 and multicasting it down the block-column, the others acking and
    // receiving it, so the B ring runs on its own RISC and NoC next to the reader's A ring.
    constexpr uint32_t b_stream_depth = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 9);
    constexpr uint32_t cb_b_chunk = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 10);
    constexpr bool transpose_b = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 11) != 0;
    // The epilogue's residual (an output-shaped tensor): read here in compute's epilogue chunks (see the residual
    // pump).
    constexpr uint32_t tail_ct = a_args.next_compile_time_args_offset();
    constexpr bool has_residual = get_compile_time_arg_val(tail_ct + aten_mm_args::writer_tail_ct::HAS_RESIDUAL) != 0;
    constexpr uint32_t cb_residual = get_compile_time_arg_val(tail_ct + aten_mm_args::writer_tail_ct::CB_RESIDUAL);
    constexpr uint32_t res_rg_rows = get_compile_time_arg_val(tail_ct + aten_mm_args::writer_tail_ct::RES_RG_ROWS);
    constexpr uint32_t epi_chunk_tiles =
        get_compile_time_arg_val(tail_ct + aten_mm_args::writer_tail_ct::EPI_CHUNK_TILES);
    // The compute packs a K-major block's output (and consumes its residual) during its last K window.
    constexpr bool last_window_epilogue =
        get_compile_time_arg_val(tail_ct + aten_mm_args::writer_tail_ct::LAST_WINDOW_EPILOGUE) != 0;
    constexpr auto b_args = TensorAccessorArgs<tail_ct + aten_mm_args::writer_tail_ct::COUNT>();
    constexpr auto res_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr uint32_t b_mcast_ct_offset = get_named_compile_time_arg_val("b_mcast_ct_offset");
    constexpr uint32_t b_mcast_rt_offset = get_named_compile_time_arg_val("b_mcast_rt_offset");
    static_assert(
        dataflow_kernel_lib::McastArgs<b_mcast_ct_offset, b_mcast_rt_offset>().active == (b_stream_depth > 0),
        "aten_mm: one B ring channel per slot on the writer");
    using BStream [[maybe_unused]] = PanelSliceChannels<b_mcast_ct_offset, b_mcast_rt_offset, b_stream_depth>;
    // A multicast channels along block-rows: the first one (slice 0) attached by the host (ttnn.Mcast), the others
    // right after it, or absent (ABSENT tag -> !active, a_mcast_slices = 0).
    constexpr uint32_t a_mcast_ct_offset = get_named_compile_time_arg_val("a_mcast_ct_offset");
    constexpr uint32_t a_mcast_rt_offset = get_named_compile_time_arg_val("a_mcast_rt_offset");
    constexpr auto a_mcast = dataflow_kernel_lib::McastArgs<a_mcast_ct_offset, a_mcast_rt_offset>();
    static_assert(a_mcast.active == (a_mcast_slices > 0), "aten_mm: one panel slice per attached A channel");
    using ASlices [[maybe_unused]] = PanelSliceChannels<a_mcast_ct_offset, a_mcast_rt_offset, a_mcast_slices>;

    constexpr uint32_t blocks_per_group = num_blocks_m * num_blocks_n;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(aten_mm_args::writer_common::OUT_ADDR);
    const uint32_t block_start = get_arg_val<uint32_t>(aten_mm_args::writer_rt::BLOCK_START);
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(aten_mm_args::writer_rt::NUM_BLOCKS);
    [[maybe_unused]] const uint32_t a_addr = get_common_arg_val<uint32_t>(aten_mm_args::writer_common::A_ADDR);
    [[maybe_unused]] const uint32_t k_tile_begin = get_arg_val<uint32_t>(aten_mm_args::writer_rt::K_TILE_BEGIN);
    [[maybe_unused]] const uint32_t k_tile_end = get_arg_val<uint32_t>(aten_mm_args::writer_rt::K_TILE_END);
    [[maybe_unused]] const uint32_t num_k_chunks = get_arg_val<uint32_t>(aten_mm_args::writer_rt::NUM_K_CHUNKS);
    [[maybe_unused]] const uint32_t last_k_chunk_tiles =
        get_arg_val<uint32_t>(aten_mm_args::writer_rt::LAST_K_CHUNK_TILES);
    [[maybe_unused]] const uint32_t k_slice_role =
        get_arg_val<uint32_t>(aten_mm_args::writer_rt::K_SLICE_ROLE);  // K_SLICE_* (aten_mm_split_k.hpp)
    // Row slab (fp32_row_split): this core's padded block rows [row_begin, row_end) (at most 32), packed as ONE 1 x bn
    // tile row (row r of every output tile row of the block at row r); 0 / bm * 32 and unfolded otherwise.
    const uint32_t row_begin = get_arg_val<uint32_t>(aten_mm_args::writer_rt::ROW_BEGIN);
    const uint32_t row_end = get_arg_val<uint32_t>(aten_mm_args::writer_rt::ROW_END);
    const bool row_slabs = get_arg_val<uint32_t>(aten_mm_args::writer_rt::ROW_SLABS) != 0;

    // ---- store_row: output tile row r of block `block_id` (bn tiles at cb_out_block's front, TileRowMajor) ----
    const uint32_t tile_bytes = get_tile_size(cb_out_block);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    // Rows past the tensor are never written, but every wait / pop stays at the nominal bn so the ring closes exactly
    // once per block. The block's geometry is decoded once per block (OutBlock), not per row.
    struct OutBlock {
        uint32_t first_page;  // page of the block's tile (0, 0)
        uint32_t valid_rows;
        uint32_t valid_cols;
        uint32_t res_chunk0;  // the block's first residual chunk (the core's block ordinal x chunks per block)
    };
    // Page step between the block's columns: 1, or the bank count S with bank-strided columns.
    constexpr uint32_t col_step = out_stride_banks != 0 ? out_stride_banks : 1;
    // Block i of this core: (batch group, m-block, n-block) of the K-streamed map's rectangle, or of consecutive ids.
    struct BlockCoord {
        uint32_t batch_group, mb, nb;
    };
    auto block_coord = [&](uint32_t i) {
        if constexpr (block_run != 0) {
            return BlockCoord{
                0, block_start / num_blocks_n + i / block_run, block_start % num_blocks_n + i % block_run};
        } else {
            const uint32_t id = block_start + i;
            return BlockCoord{id / blocks_per_group, (id / num_blocks_n) % num_blocks_m, id % num_blocks_n};
        }
    };
    // The residual's epilogue chunks per block: tile row groups of res_rg_rows rows, each in res_groups balanced column
    // groups of at most epi_chunk_tiles / res_rg_rows columns (compute's residual_downcast_block /
    // panel_rows_epi_chunk).
    constexpr uint32_t res_h = has_residual ? res_rg_rows : 1u;
    constexpr uint32_t res_w_max = has_residual ? epi_chunk_tiles / res_h : bn;
    constexpr uint32_t res_groups = (bn + res_w_max - 1) / res_w_max;
    constexpr uint32_t res_chunks_per_block = (bm / res_h) * res_groups;
    auto out_block = [&](const BlockCoord& bc, uint32_t ordinal) {
        const uint32_t m0 = bc.mb * bm;
        uint32_t n_first, valid_cols;
        if constexpr (out_stride_banks != 0) {
            constexpr uint32_t residue_cols = tensor_n_tiles / col_step;
            const uint32_t j = bc.nb;
            const uint32_t q0 = (j / col_step) * bn;
            n_first = j % col_step + col_step * q0;
            valid_cols = (residue_cols - q0) < bn ? (residue_cols - q0) : bn;
        } else {
            n_first = bc.nb * bn;
            valid_cols =
                n_first >= tensor_n_tiles ? 0u : ((tensor_n_tiles - n_first) < bn ? (tensor_n_tiles - n_first) : bn);
        }
        return OutBlock{
            bc.batch_group * c_batch_stride_tiles + m0 * tensor_n_tiles + n_first,
            m0 >= group_m_tiles ? 0u : ((group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm),
            valid_cols,
            ordinal * res_chunks_per_block};
    };

    // ---- residual pump (has_residual): chunk j (block j / res_chunks_per_block, then row group, then column group) is
    // read on this RISC's NoC (the reader's NoC1 share is off: one RISC per read command buffer) into ring slot
    // j % RESIDUAL_SLOTS of cb_residual, tagged with the slot's transaction id, and pushed once landed, in order. Tiles
    // past the tensor are not read (their output tiles are never stored). service() is non-blocking (push what landed,
    // issue into free slots); ensure(n) blocks until chunks [0, n) are pushed: it is called before waiting for an
    // output row, with every earlier row of the core stored, so compute can always consume the chunks it waits for.
    // ----
    constexpr uint32_t res_slots = aten_mm_args::cb::RESIDUAL_SLOTS;
    const Noc res_noc;
    const bool res_core_stores = !(num_k_slices > 1 && k_slice_role == K_SLICE_PEER);  // a split-K peer stores nothing
    const uint32_t res_total = has_residual && res_core_stores ? num_blocks_this_core * res_chunks_per_block : 0u;
    uint32_t res_issued = 0, res_pushed = 0;
    [[maybe_unused]] uint32_t res_ring = 0;
    uint32_t res_tile_bytes = tile_bytes;  // (no residual: the output's accessor, never read)
    if constexpr (has_residual) {
        res_ring = get_write_ptr(cb_residual);  // nothing reserved yet: the ring's first slot
        res_tile_bytes = get_tile_size(cb_residual);
    }
    const auto res_acc = TensorAccessor(
        res_args, get_common_arg_val<uint32_t>(aten_mm_args::writer_common::RESIDUAL_ADDR), res_tile_bytes);
    auto res_issue = [&](uint32_t j) {
        const uint32_t q = j % res_chunks_per_block;
        const uint32_t rg = q / res_groups;
        const uint32_t g = q % res_groups;
        const uint32_t c0 = g * bn / res_groups;
        const uint32_t w = ((g + 1) * bn / res_groups) - c0;
        const OutBlock blk = out_block(block_coord(j / res_chunks_per_block), 0);
        const uint32_t slot = j % res_slots;
        const uint32_t l1 = res_ring + slot * epi_chunk_tiles * res_tile_bytes;
        dataflow_kernel_lib::set_read_trid(res_noc, RESIDUAL_TRID0 + slot);
        for (uint32_t r = 0; r < res_h && rg * res_h + r < blk.valid_rows; ++r) {
            const uint32_t row_page = blk.first_page + (rg * res_h + r) * tensor_n_tiles;
            for (uint32_t c = 0; c < w && c0 + c < blk.valid_cols; ++c) {
                noc_async_read_page(row_page + (c0 + c) * col_step, res_acc, l1 + (r * w + c) * res_tile_bytes);
            }
        }
        dataflow_kernel_lib::set_read_trid(res_noc, 0);
    };
    auto res_service = [&]() {
        if constexpr (has_residual) {
            while (res_pushed < res_issued && res_noc.is_read_trid_flushed(RESIDUAL_TRID0 + res_pushed % res_slots)) {
                cb_push_back(cb_residual, epi_chunk_tiles);
                ++res_pushed;
            }
            while (res_issued < res_total && res_issued - res_pushed < res_slots &&
                   cb_pages_reservable_at_back(cb_residual, (res_issued - res_pushed + 1) * epi_chunk_tiles)) {
                cb_reserve_back(cb_residual, (res_issued - res_pushed + 1) * epi_chunk_tiles);
                res_issue(res_issued++);
            }
        }
    };
    auto res_ensure = [&](uint32_t target) {
        if constexpr (has_residual) {
            target = target < res_total ? target : res_total;
            while (res_pushed < target) {
                if (res_issued == res_pushed) {
                    cb_reserve_back(cb_residual, epi_chunk_tiles);  // compute frees the slot
                    res_issue(res_issued++);
                }
                dataflow_kernel_lib::async_read_barrier_with_trid(res_noc, RESIDUAL_TRID0 + res_pushed % res_slots);
                cb_push_back(cb_residual, epi_chunk_tiles);
                ++res_pushed;
                res_service();
            }
        }
    };
    res_service();  // the first chunks' reads go out now

    auto store_row = [&](const OutBlock& blk, uint32_t r) {
        res_ensure(blk.res_chunk0 + (r / res_h + 1) * res_groups);  // compute needs the row group's residual first
        if constexpr (has_residual) {
            while (!cb_pages_available_at_front(cb_out_block, bn)) {
                res_service();  // the next rows' chunks while this one computes
            }
        }
        cb_wait_front(cb_out_block, bn);
        if (r < blk.valid_rows) {
            const uint32_t l1_row = get_read_ptr(cb_out_block);
            const uint32_t row_page = blk.first_page + r * tensor_n_tiles;
#ifndef ATEN_MM_ABLATE_STORE  // perf-only ablation (host PERF_ABLATION_DEFINES): output payload skipped
            for (uint32_t c = 0; c < blk.valid_cols; ++c) {
                noc_async_write_page(row_page + c * col_step, out_acc, l1_row + c * tile_bytes);
            }
#else
            (void)row_page;
            (void)l1_row;
#endif
            noc_async_writes_flushed();  // the row's L1 source may be reused once flushed
        }
        cb_pop_front(cb_out_block, bn);
        res_service();
    };
    // Early drain (2D map's row-sliced panels, Refinement 7b): compute finishes the block chunk of rows by chunk of
    // rows while the A panel is still arriving, so between A slices this RISC stores whatever output rows are ready
    // (non-blocking) instead of leaving the whole block for after the panel: the 5 MB output store then overlaps the
    // A delivery and the rest of compute instead of following them as one burst.
    // Receivers only: on the injector a store's flush would also wait for its outstanding slice multicasts.
    uint32_t drained_rows = 0;
    auto drain_ready_rows = [&]() {
        if constexpr (a_slice_unit_rows != 0 && early_drain) {
            const OutBlock blk = out_block(block_coord(0), 0);
            while (drained_rows < bm && cb_pages_available_at_front(cb_out_block, bn)) {
                store_row(blk, drained_rows++);
            }
        }
    };

    // ---- deliver_a_panel (A multicast channels only) ----
    if constexpr (a_mcast_slices > 0) {
        ASSERT(num_blocks_this_core == 1);  // the host attaches the channels only to one-block-per-core splits

        constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
        // The core's K slice in windows (== cb_a_chunk capacity, or fewer on a shorter last split-K slice; the group
        // shares it, so the injector and its receivers cut the same slices, and skip the same empty ones).
        const uint32_t a_panel_tiles = num_k_chunks * a_window_tiles;
        const uint32_t a_tile_bytes = get_tile_size(cb_a_chunk);

        const Noc noc;
        const CircularBuffer a_cb(cb_a_chunk);
        cb_reserve_back(cb_a_chunk, a_panel_tiles);

        // The group's A rows and K padding (every injector of the group reads from the same panel geometry).
        const uint32_t m_block = (block_start / num_blocks_n) % num_blocks_m;
        const uint32_t batch_group = block_start / blocks_per_group;
        const uint32_t m0 = m_block * bm;
        const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
        KPadTilePlan a_k_pad_plan{};
        if constexpr (k_pad_valid != 0) {
            a_k_pad_plan = make_a_k_pad_plan(a_tile_bytes, k_pad_valid, transpose_a);
        }
        const APanel<
            tensor_k_tiles,
            k_chunk_tiles,
            bm,
            transpose_a,
            m_tiles_per_image,
            a_mcast_slices,
            a_slice_unit_rows,
            decltype(a_acc)>
            panel{
                a_acc,
                get_write_ptr(cb_a_chunk),
                a_tile_bytes,
                batch_group * a_batch_stride_tiles,
                m0,
                (group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm,
                k_tile_begin,
                num_k_chunks,
                last_k_chunk_tiles,
                (k_pad_valid != 0) && (k_tile_end == tensor_k_tiles),
                a_k_pad_plan,
                a_issue_stagger ? m_block : 0};
        // Slice `slice`'s DRAM reads, tagged with transaction id slice + 1 (none: the reader reads it).
        auto read_slice = [&](uint32_t slice) {
            if (a_reader_reads_slice<a_read_split>(slice)) {
                return;
            }
            dataflow_kernel_lib::set_read_trid(noc, slice + 1);
#ifndef ATEN_MM_ABLATE_A_READ  // perf-only ablation (host PERF_ABLATION_DEFINES): A payload skipped, sync kept
            panel.read(slice, noc, a_cb);
#endif
        };
        // Slice `slice`'s reads have landed (and its K padding is zeroed when it holds K tile Kt-1).
        auto slice_landed = [&](uint32_t slice) {
            if (a_reader_reads_slice<a_read_split>(slice)) {
                cb_wait_front(cb_a_landed, 1);  // the reader's slice landed (K padding zeroed)
                cb_pop_front(cb_a_landed, 1);
                return;
            }
            if (panel.holds_k_pad(slice)) {
                noc_async_read_barrier();  // the K-pad tiles' NoC zeros are not counted per transaction id
                panel.fix_k_pad(slice);
            } else {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, slice + 1);
            }
        };

        if constexpr (a_multi_injector) {
            // One injector per slice (host: never with transpose_a_slice): read the slices this core injects, send
            // each as soon as it landed, then push the whole panel in slice order (receiving the others' slices).
            {
                MaybeDeviceZoneScope("writer_a_slice_reads");  // issue only
                for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                    if (ASlices::can_send(slice) && panel.tiles(slice) != 0) {
                        read_slice(slice);
                    }
                }
                dataflow_kernel_lib::set_read_trid(noc, 0);  // untagged again (NCRISC's NoC1 B reads share it)
            }
            {
                MaybeDeviceZoneScope("writer_a_slice_sends");  // own slices: reads landing, sends
                for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                    if (panel.tiles(slice) == 0 || !ASlices::can_send(slice)) {
                        continue;
                    }
                    slice_landed(slice);
#ifndef ATEN_MM_ABLATE_A_MCAST
                    ASlices::send(slice, noc, panel.slice_l1(slice), panel.tiles(slice) * a_tile_bytes);
#endif
                }
            }
            MaybeDeviceZoneScope("writer_a_mcast_recv");  // the other injectors' slices, pushed in slice order
            for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                if (panel.tiles(slice) == 0) {
                    continue;
                }
#ifndef ATEN_MM_ABLATE_A_MCAST
                if (!ASlices::can_send(slice)) {
                    ASlices::receive(slice, noc);
                }
#endif
                cb_push_back(cb_a_chunk, panel.tiles(slice));
                drain_ready_rows();
                res_service();
            }
        } else if (a_mcast.can_send()) {  // the group's injector (fixed sender of every slice channel)
            // Slices [0, issued) have their reads on the wire (slice s tagged s + 1; the K-pad tiles' NoC zeros are not
            // counted per id: a slice holding them is retired by a full barrier).
            constexpr uint32_t ahead = a_read_ahead == 0 ? a_mcast_slices : a_read_ahead;
            uint32_t issued = 0;
            auto issue_upto = [&](uint32_t end) {
                for (; issued < end && issued < a_mcast_slices; ++issued) {
                    read_slice(issued);
                }
                dataflow_kernel_lib::set_read_trid(noc, 0);  // untagged again (NCRISC's NoC1 B reads share it)
            };
            {
                MaybeDeviceZoneScope("writer_a_slice_reads");  // issue only
                issue_upto(ahead);
            }
            // Multicast slice `slice` (logical or float32-stored tiles by now) and push it here.
            auto send_slice = [&](uint32_t slice) {
#ifndef ATEN_MM_ABLATE_A_MCAST  // perf-only ablation: no A multicast (receivers push their slots unfilled)
                ASlices::send(slice, noc, panel.slice_l1(slice), panel.tiles(slice) * a_tile_bytes);
#endif
                cb_push_back(cb_a_chunk, panel.tiles(slice));
                res_service();
            };
            MaybeDeviceZoneScope("writer_a_slice_sends");  // per slice: its reads landing, (transpose), its send
            uint32_t pending = a_mcast_slices;             // transpose_a_slice: the slice its compute is transposing
            for (uint32_t slice = 0; slice < a_mcast_slices; ++slice) {
                if (panel.tiles(slice) == 0) {
                    continue;  // a shorter split-K slice: fewer windows than slices
                }
                slice_landed(slice);
                issue_upto(slice + 1 + ahead);
                if constexpr (transpose_a_slice) {
                    // Hand the stored slice to compute (the alias's front stays at the panel base: push up to the
                    // slice's end); send the previous slice once compute has transposed it.
                    cb_reserve_back(cb_a_stored, panel.tiles(slice));
                    cb_push_back(cb_a_stored, panel.tiles(slice));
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
                if (panel.tiles(slice) == 0) {
                    continue;
                }
#ifndef ATEN_MM_ABLATE_A_MCAST
                ASlices::receive(slice, noc);
#endif
                cb_push_back(cb_a_chunk, panel.tiles(slice));
                drain_ready_rows();
                res_service();
            }
        }
    }

    // ---- send_partial (split-K peer / stream-K: the core's FIRST segment, a block's K tail): the block's fp32 partial
    // into its parent's gather slot, then the parent's semaphore; the core's later segments (stream-K) are stored ----
    uint32_t first_stored = 0;
    if constexpr (num_k_slices > 1) {
        if (k_slice_role == K_SLICE_PEER) {
            MaybeDeviceZoneScope("writer_send_partial");  // includes waiting for this core's partial (compute)
            const uint32_t root_x = get_arg_val<uint32_t>(aten_mm_args::writer_rt::ROOT_X);
            const uint32_t root_y = get_arg_val<uint32_t>(aten_mm_args::writer_rt::ROOT_Y);
            const uint32_t gather_slot = get_arg_val<uint32_t>(
                aten_mm_args::writer_rt::GATHER_SLOT);  // this peer's slot in its parent's gather CB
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

    // ---- K-streamed B ring (b_stream_depth > 0): window g of the core's blocks (block g / W, window g % W) in ring
    // slot g % depth of cb_b_chunk; the slot's injector reads it on NoC1 (a full read barrier: NoC1 reads are this
    // RISC's alone on the 2D maps), fixes its K padding and multicasts it once every receiver acked a free slot (the
    // send returns once its source was read out: the slot is rewritten depth windows later); a receiver reserves its
    // slot (compute freed it), acks and waits for the data. Finished output rows are stored between windows
    // (non-blocking), the rest after the last window. ----
    if constexpr (b_stream_depth > 0) {
        constexpr uint32_t bd = b_stream_depth != 0 ? b_stream_depth : 1;  // guarded divisor
        constexpr uint32_t b_window_tiles = k_chunk_tiles * bn;
        const uint32_t b_tile_bytes = get_tile_size(cb_b_chunk);
        const uint32_t b_window_bytes = b_window_tiles * b_tile_bytes;
        const uint32_t b_ring = get_write_ptr(cb_b_chunk);  // nothing reserved yet: the ring's first slot
        const auto b_acc =
            TensorAccessor(b_args, get_common_arg_val<uint32_t>(aten_mm_args::writer_common::B_ADDR), b_tile_bytes);
        const Noc noc;
        const CircularBuffer b_cb(cb_b_chunk);
        const bool core_holds_k_pad = (k_pad_valid != 0) && (k_tile_end == tensor_k_tiles);
        KPadTilePlan b_k_pad_plan{};
        if constexpr (k_pad_valid != 0) {
            b_k_pad_plan = make_k_pad_plan(b_tile_bytes, k_pad_valid, /*k_along_rows=*/!transpose_b);
        }
        const uint32_t num_windows = num_blocks_this_core * num_k_chunks;
        uint32_t store_i = 0, store_r = 0;
        OutBlock store_blk = out_block(block_coord(0), 0);
        auto drain = [&](bool blocking) {
            while (store_i < num_blocks_this_core) {
                if (!blocking && !cb_pages_available_at_front(cb_out_block, bn)) {
                    return;
                }
                store_row(store_blk, store_r);
                if (++store_r == bm) {
                    store_r = 0;
                    if (++store_i < num_blocks_this_core) {
                        store_blk = out_block(block_coord(store_i), store_i);
                    }
                }
            }
        };
        // Injector read-ahead: a window this core injects is read into its slot as soon as the slot is free (its
        // compute has consumed the window depth windows back), tagged with the slot's transaction id, so its DRAM
        // reads overlap the windows received in between instead of starting when the window is next to send. The
        // window to send next is read blocking; a K-padded window only then (its NoC zeros are not counted per id).
        auto window_k_pad = [&](uint32_t gi) { return core_holds_k_pad && (gi % num_k_chunks) == num_k_chunks - 1; };
        auto read_window = [&](uint32_t gi) {
            const BlockCoord bc = block_coord(gi / num_k_chunks);
            const uint32_t n0 = bc.nb * bn;
            const uint32_t valid_cols =
                n0 >= tensor_n_tiles ? 0u : ((tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn);
            const uint32_t wi = gi % num_k_chunks;
            const uint32_t k_width = wi == num_k_chunks - 1 ? last_k_chunk_tiles : k_chunk_tiles;
            dataflow_kernel_lib::set_read_trid(noc, B_RING_TRID0 + gi % bd);
#ifndef ATEN_MM_ABLATE_B_READ
            writer_load_b_window<tensor_k_tiles, tensor_n_tiles, bn, transpose_b>(
                b_acc,
                b_ring + (gi % bd) * b_window_bytes,
                b_tile_bytes,
                n0,
                valid_cols,
                k_tile_begin + wi * k_chunk_tiles,
                k_width,
                window_k_pad(gi),
                b_k_pad_plan,
                noc,
                b_cb);
#else
            (void)valid_cols;
            (void)k_width;
#endif
        };
        uint32_t issued = 0;
        auto issue = [&](uint32_t pushed, uint32_t end) {
            for (; issued < end && issued < num_windows; ++issued) {
                if (!BStream::can_send(issued % bd)) {
                    continue;
                }
                if (issued > pushed &&
                    (window_k_pad(issued) ||
                     !cb_pages_reservable_at_back(cb_b_chunk, (issued - pushed + 1) * b_window_tiles))) {
                    break;
                }
                cb_reserve_back(cb_b_chunk, (issued - pushed + 1) * b_window_tiles);
                read_window(issued);
            }
            dataflow_kernel_lib::set_read_trid(noc, 0);
        };
        MaybeDeviceZoneScope("writer_b_ring");  // injector: reads + acks + sends; receivers: slots + data; stores
        for (uint32_t g = 0; g < num_windows; ++g) {
            const uint32_t slot_l1 = b_ring + (g % bd) * b_window_bytes;
            if constexpr (has_residual) {
                // Window g's slot frees once every core's compute consumed window g - bd, i.e. finished the blocks
                // before it, residual included: push those blocks' chunks first (storing ready rows meanwhile, so
                // compute keeps its output room), or this core's compute could wait on a chunk this RISC never sends.
                if (g >= bd) {
                    // (The last-window epilogue consumes a block's residual during its last window, not after it.)
                    const uint32_t need =
                        ((g - bd + (last_window_epilogue ? 1u : 0u)) / num_k_chunks) * res_chunks_per_block;
                    while (res_pushed < (need < res_total ? need : res_total)) {
                        res_service();
                        drain(false);
                    }
                }
            }
            cb_reserve_back(cb_b_chunk, b_window_tiles);
            // This core's windows up to its next one a ring ahead (g + bd) whose slots are free.
            issue(g, g + bd + 1);
            if (BStream::can_send(g % bd)) {
                if (!window_k_pad(g)) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, B_RING_TRID0 + g % bd);
                } else {
                    noc_async_read_barrier();
                    if constexpr (k_pad_valid != 0) {
                        if (b_k_pad_plan.cpu_col_byte != 0) {  // partial K columns (B stored transposed)
                            const BlockCoord bc = block_coord(g / num_k_chunks);
                            const uint32_t n0 = bc.nb * bn;
                            const uint32_t valid_cols =
                                n0 >= tensor_n_tiles ? 0u : ((tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn);
                            for (uint32_t c = 0; c < valid_cols; ++c) {
                                zero_k_pad_partial_cols(
                                    slot_l1 + ((last_k_chunk_tiles - 1) * bn + c) * b_tile_bytes, b_k_pad_plan);
                            }
                        }
                    }
                }
#ifndef ATEN_MM_ABLATE_B_MCAST
                BStream::template send<dataflow_kernel_lib::SourceL1Guard::Guard>(g % bd, noc, slot_l1, b_window_bytes);
#endif
            } else {
#ifndef ATEN_MM_ABLATE_B_MCAST
                BStream::receive(g % bd, noc);
#endif
            }
            cb_push_back(cb_b_chunk, b_window_tiles);
            drain(false);
        }
        drain(true);
    }

    // ---- store_block ----
    for (uint32_t i = first_stored; i < (b_stream_depth > 0 ? 0u : num_blocks_this_core); ++i) {
        const BlockCoord bc = block_coord(i);
        const uint32_t m0 = bc.mb * bm;
        const uint32_t n0 = bc.nb * bn;
        const uint32_t valid_rows = m0 >= group_m_tiles ? 0u : ((group_m_tiles - m0) < bm ? (group_m_tiles - m0) : bm);
        const uint32_t valid_cols =
            n0 >= tensor_n_tiles ? 0u : ((tensor_n_tiles - n0) < bn ? (tensor_n_tiles - n0) : bn);
        const uint32_t c_group_base_page = bc.batch_group * c_batch_stride_tiles;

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
        // Rows the 2D map's early drain stored already (first block only).
        const OutBlock blk = out_block(bc, i);
        for (uint32_t r = (i == 0 ? drained_rows : 0); r < bm; ++r) {
            store_row(blk, r);
        }
    }
    ASSERT(res_pushed == res_total);  // compute consumed every residual chunk
    {
        MaybeDeviceZoneScope("writer_final_barrier");
        noc_async_write_barrier();
        noc_async_atomic_barrier();  // no atomic in flight at the end either (the next kernel counts from here)
    }
    resync_noc_reads_after_reader();
}
