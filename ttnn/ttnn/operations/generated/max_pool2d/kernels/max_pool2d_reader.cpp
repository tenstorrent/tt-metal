// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d reader: the stage-in of a cluster's band and the gather of each window element (block operations
// `stage_band` and `gather_window_element`).
//
// No kernel-library helper gathers row-major sticks (or face-row pieces of tiles) from scattered input pages
// into a ring entry at per-stick offsets: raw Device-2.0 NoC + DFB + Scratchpad API, as in the Quasar example
// reader and the embedding / upsample readers (explicit sync).
//
// Reader thread t of R (R == C) serves NEO t only: on the STRIDED ring its k-th push lands with NEO t.
// NEO t owns this cluster's blocks [t*rounds, (t+1)*rounds); a block is Pb consecutive positions x Cb
// channels, bt ring entries of g sticks each, entry_stick_bytes apart. Per chunk of band_blocks blocks:
//   stage_band              the non-resident input pages of the chunk's footprint box -> this thread's band
//                           slot (whole pages, one barrier); resident pages (the core's own shard) are never
//                           copied
//   gather_window_element   per block, channel block and window element k: bt entries, each assembled from one
//                           local read per stick (RM) or ceil(Cb/16) face-row reads (TILE), read from the band slot
//                           or in place from the resident shard
// Synchronization is per gather batch, not per entry: the NEO's stream of window elements
// (blocks x channel blocks x K, bt entries each) is cut into batches of gather_elems elements, each one reserve,
// all its reads, one barrier and one push. The STRIDED ring's cursor wraps only at the end of an op, so a batch
// must never straddle the wrap: the host makes the ring (window_depth * bt entries per NEO) a whole number of
// batches, and batches run across block boundaries so only the stream's last batch can be short. Entry i of a
// batch lies i ring strides (C slots) past the reserved write pointer.
// Every gather source (band slot or resident shard) is this core's own L1 and every gather piece of a channel
// block has one size, so the gather issues stateful reads: the source node and the piece size are latched once
// per (block, channel block) and each read writes only its two addresses (the TILE gather issues
// 2*Cb/32 pieces per stick, and the stateless issue's register writes and per-read transaction-id check bound
// the reader). The resident shard's pages are addressed from one precomposed base, not through the accessor
// per piece.
// A window element in the padding is replaced by the nearest window element inside the image (clamp in window
// space): it is a real element of the same window, so the maximum is unchanged (max is idempotent) and no pad
// value exists anywhere. Pad blocks (round padding) and positions past the NEO's range are pushed
// without being read: the NEO folds whatever the slots hold and the writer never stores them.
//
// Shared band (SHARED_BAND defined, regime `core_shared_band`): the cluster has one band slot, the
// footprint box of all its positions, staged once by its R reader threads together (thread t stages every R-th
// page of the box) instead of one box per NEO, which staged the halo the NEOs have in common R times over. Each
// thread waits for its own reads, raises the cluster-local semaphore `band_ready` by one and gathers once it
// reads R: every page of the box has then landed in this core's L1. The band is written by NoC reads and read by
// NoC (loopback) reads only, so no RISC cache sits on the data path; the semaphore is the cached DM-local kind,
// seeded to 0 by the firmware for every program. One chunk per NEO (the host sets band_blocks = rounds).
//
// Every NoC transfer carries a user transaction id (explicit sync on the ring): the stateless ones by the TXN_ID
// option, the stateful gather by the sticky tag set_async_read_state<TXN_ID> latches. The gather uses id 0.
//
// Halo overlap (halo_overlap; a band per NEO, the path of a sharded input): the stage-in is issued on
// its own id (1) and not waited for at once. Each block gathers first the window rows a whose input rows all lie in
// the core's own shard (max is commutative: the order of a block's window elements is free), then waits for the
// stage-in's id and gathers the rest; the halo pages stay on the wire meanwhile. Off: the stage-in waits at once.
// Stage runs (stage_run_rows > 0, a sharded input): page-rows of one source shard are adjacent in its core's L1 at
// the band's page stride, as they are in the band slot, so a run of non-resident page-rows inside one shard is one
// read (RM sticks of one box row, or of whole box rows; TILE whole tile-rows of the core's tile columns).
//
// The input's form is a page function, one per kernel and not a path per form. A position
// f = (n*H + r)*W + col of the flattened, "nhwc" and "hwc" forms has its stick on physical row
// (f / W)*row_pitch + f % W of the input: row-major the three hold the same pages (row_pitch = W), tiled an "nhwc" /
// "hwc" tensor tiles each image row (W, C) on its own, padded to whole tiles (row_pitch = W rounded up to 32). An
// "hw" input [H, W] (hw_form, one channel) has position (r, col) as element (r, col) of its page grid of page_h x
// page_w elements (a tile; a row-major page of the tensor's row or width shard): a stick is one element at an
// offset below the NoC alignment. The band stages whole pages as for every form, and the element is copied from
// the band into the ring entry by this hart through the uncached L1 alias (no NoC transfer below the alignment);
// a fence orders those stores before the push.
//
// Separable fold (SEPARABLE defined, regime `separable_fold`; a shared band over column tiles, one
// entry per block, one channel block): max over the kh x kw window = max over kh of the max over kw. After the
// stage-in every reader thread first feeds its NEO the horizontal pass: rows t, t + R, ... of the cluster's box, each
// kw elements of the tile's columns (an element: input row r, columns j*sw - left + b*dw clamped in window space, one
// stick per output column j of the tile). The NEO packs each pooled row to cb_hmax_sticks; the thread copies them into
// hband (the band scratchpad after the band slot, one tile per box row: slot q holds output column j0 + q, as an
// output entry does), raises band_ready once more and gathers once it reads 2R: every pooled row has then landed.
// The output blocks then take kh elements, each a whole row of hband (the window row clamped in window space) read
// into the entry in one piece. Pad rows (past the box) are pushed without reads and never copied.
//
// Untilize band (UNTILIZE defined; a TILE input, a band per NEO, one chunk per NEO): instead of staging the
// box's non-resident pages, the thread copies every tile-row of its NEO's box (untilize_rows of them; a smaller box
// repeats its last tile-row, an empty NEO reads tile-row 0) into cb_input_tiles, ct whole-tile reads per tile-row:
// the core's own tiles from its shard's L1 (the NEO's unpacker reads only rings, so they are copied once), the
// others through the accessor. The NEO untilizes them into cb_rm_rows (BLOCKED: this thread's blocks are C*ct
// tiles apart, a block holds 32 row-major sticks of ct*32 channels), and every stick of the gather is then one read
// from there instead of 2*ct face-row pieces. The rows are popped after the chunk's last gather.
//
// Vertical-first (VFIRST defined; a TILE input, a band per NEO, one channel
// block): NEO t's range is whole output rows. Before output block b the thread pushes, for every output row of the NEO
// block b reaches that it has not pushed yet (a V row), the kh window rows' slots (row clamped in window space) into
// cb_input_tiles: slot q of image row r is its columns [32q, 32q + 32), which, with the row pitch a multiple of 16, is
// one whole input tile (one read) or the bottom half of one tile and the top half of the next (two 1-KB reads: faces
// 2-3, then faces 0-1); the half that lies wholly past the row is not read (its lanes are folded and never gathered).
// Tiles of the core's own shard are read from its L1, the others (the halo) through the accessor. One reserve, one
// barrier and one push per V row. The NEO folds and packs the V row row-major into cb_rm_rows (BLOCKED, a block of ct
// tiles per slot); the thread waits for it there and then gathers block b's kw horizontal elements, a stick per
// position from its V row (column clamped in window space), elements b = kw - 1 down to 0. With v_shift_reads
// (dw == 1) element b's sticks are element b + sw's of the same entry one position later: per output-row segment of an
// entry, its first stick is read from the V row and the rest in one read from that entry.
// Strided horizontal pass (VIP defined, regime strided_h): the thread pushes the
// V rows' operands and nothing else; the NEO's horizontal pass reads its own frames (max_pool2d_compute.cpp).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#ifdef VINPLACE
#include "vip_inplace.h"
#endif
#ifdef SHARED_BAND
#include "api/semaphore.h"
constexpr bool shared_band = true;
#else
constexpr bool shared_band = false;
#endif
#ifdef UNTILIZE
constexpr bool untilize_band = true;
#else
constexpr bool untilize_band = false;
#endif
#ifdef VFIRST
constexpr bool vfirst = true;
#else
constexpr bool vfirst = false;
#endif

namespace {
struct Box {
    uint32_t r_lo, r_hi, c_lo, c_hi;  // global image rows (n*H + r) and columns of the footprint
    uint32_t page_lo;                 // first page-row of the band: RM unused, TILE first tile-row, hw first page row
    uint32_t pc_lo, pcols;            // hw: the first page column of the band and its page columns
};
}  // namespace

#ifdef VINPLACE
// strided_h's in-place feed (VINPLACE) binds no ring to this kernel (no cb_window_sticks, no
// cb_input_tiles: the halo goes to the host's halo buffer): the window and tile code stays compiled, never run there,
// on a handle that moves nothing.
struct NoRing {
    uint32_t get_stride_size() const { return 0; }
    void reserve_back(uint32_t) {}
    uint32_t get_write_ptr() const { return 0; }
    void push_back(uint32_t) {}
};
#endif

void kernel_main() {
    // --- thread plan ---
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    static_assert(R == C, "each reader thread stages and feeds exactly one NEO");
    // --- block knobs ---
    constexpr uint32_t bt = get_arg(args::block_tiles);
    constexpr uint32_t gather_elems = get_arg(args::gather_elems);  // window elements per reserve / barrier / push
    constexpr uint32_t window_depth = get_arg(args::window_depth);
    static_assert(gather_elems >= 1 && window_depth % gather_elems == 0, "a gather batch never straddles the ring's wrap");
    constexpr uint32_t Pb = get_arg(args::block_positions);
    constexpr uint32_t g = get_arg(args::positions_per_tile);
    constexpr uint32_t entry_stick = get_arg(args::entry_stick_bytes);
    constexpr uint32_t ncb = get_arg(args::num_channel_blocks);
    constexpr uint32_t Cb = get_arg(args::block_channels);
    constexpr uint32_t Cb_last = get_arg(args::last_block_channels);
    constexpr uint32_t elem = get_arg(args::elem_bytes);
    // --- input layout ---
    constexpr bool tiled = get_arg(args::tiled) != 0;
    constexpr uint32_t core_channels = get_arg(args::core_channels);
    constexpr uint32_t in_page_cols = get_arg(args::in_page_cols);
    constexpr uint32_t in_page_bytes = get_arg(args::in_page_bytes);
    constexpr uint32_t band_page_bytes = get_arg(args::band_page_bytes);
    constexpr uint32_t band_slot_pages = get_arg(args::band_slot_pages);
    // --- geometry ---
    constexpr int32_t H = get_arg(args::img_h);
    constexpr int32_t W = get_arg(args::img_w);
    constexpr uint32_t H_out = get_arg(args::out_h);
    constexpr uint32_t W_out = get_arg(args::out_w);
    constexpr int32_t kh = get_arg(args::kernel_h);
    constexpr int32_t kw = get_arg(args::kernel_w);
    constexpr int32_t sh = get_arg(args::stride_h);
    constexpr int32_t sw = get_arg(args::stride_w);
    constexpr int32_t dh = get_arg(args::dilation_h);
    constexpr int32_t dw = get_arg(args::dilation_w);
    constexpr int32_t top = get_arg(args::pad_top);
    constexpr int32_t left = get_arg(args::pad_left);
    // --- the input's form (page function) ---
    constexpr uint32_t row_pitch = get_arg(args::row_pitch);
    constexpr bool hw_form = get_arg(args::hw_form) != 0;
    constexpr uint32_t page_h = get_arg(args::page_h);
    constexpr uint32_t page_w = get_arg(args::page_w);
    static_assert(!hw_form || (ncb == 1 && Cb == 1), "an [H, W] input has one channel");
    constexpr bool separable = get_arg(args::separable) != 0;
    constexpr uint32_t band_slot_bytes = get_arg(args::band_slot_bytes);  // hband follows the (shared) band slot
    // The halo overlap (a band per NEO; a window of at most 32 rows, one mask bit each) and the
    // stage-in's runs (page-rows per source shard; 0: one read per page).
    constexpr bool overlap =
        get_arg(args::halo_overlap) != 0 && !shared_band && !untilize_band && !vfirst && get_arg(args::kernel_h) <= 32;
    constexpr uint32_t stage_run_rows = get_arg(args::stage_run_rows);
    static_assert(stage_run_rows == 0 || !hw_form, "an [H, W] input is staged page by page");
    static_assert(!separable || (shared_band && bt == 1 && ncb == 1 && !hw_form), "separable_fold's plan");
    // Window elements of an output block: kh rows of hband (separable_fold), else the whole window.
    // Vertical-first: kw horizontal elements per output block.
    constexpr uint32_t K = separable ? static_cast<uint32_t>(kh)
                           : vfirst  ? static_cast<uint32_t>(kw)
                                     : static_cast<uint32_t>(kh * kw);
    constexpr uint32_t per_image = H_out * W_out;
    // --- tile faces (TILE input): 16 x 16 faces, row-major inside, faces 0..3 row-major ---
    constexpr uint32_t tile_dim = 32;
    constexpr uint32_t face_dim = 16;
    constexpr uint32_t face_row_bytes = face_dim * elem;
    constexpr uint32_t face_bytes = face_dim * face_dim * elem;
    // Tile columns of this core's channels; the last one is partial when C (or the core's channels) is not a
    // multiple of 32: its lanes past the channels are tile padding, gathered and folded but never written out.
    constexpr uint32_t ct_core = (core_channels + tile_dim - 1) / tile_dim;
    static_assert(!tiled || ncb == 1 || Cb % tile_dim == 0, "TILE channel blocks start on a tile column");
    static_assert(entry_stick <= NOC_MAX_BURST_SIZE, "a gather piece (at most one entry stick) is one stateful read");
    constexpr NocOptVals user_txn = {.trid = 0};
    constexpr NocOptVals stage_txn = {.trid = overlap ? 1u : 0u};  // the stage-in's reads
    constexpr uint32_t kh_mask = kh >= 32 ? ~0u : (1u << kh) - 1;  // every window row of an output row
#ifdef GATHER_RUNS
    constexpr bool gather_runs = true;
    static_assert(sw == 1 && !hw_form && !separable && (!tiled || untilize_band), "gather runs: stride 1 along W, sticks");
#else
    constexpr bool gather_runs = false;
#endif

    // --- per-core work ---
    const uint32_t p_start = get_arg(args::p_start);
    const uint32_t num_positions = get_arg(args::num_positions);
    const uint32_t rounds = get_arg(args::rounds);
    // NEO t's positions: [t*neo_stride, t*neo_stride + neo_positions) of the core's, clipped to num_positions.
    // Contiguous NEO ranges: both rounds*Pb. A column tile: stride W_out, the same output columns of
    // consecutive output rows.
    const uint32_t neo_stride = get_arg(args::neo_stride);
    const uint32_t neo_positions = get_arg(args::neo_positions);
    const uint32_t band_blocks = get_arg(args::band_blocks);
    const uint32_t res_lo = get_arg(args::res_lo);  // resident page-rows: RM flat sticks, TILE tile-rows
    const uint32_t res_hi = get_arg(args::res_hi);
    const uint32_t in_col_off = get_arg(args::in_col_off);
    // RM: the bytes of each input page this core stages, from in_byte_off on (its channel group of an interleaved
    // input's full-C page; the whole page otherwise). Both are multiples of the buffer's alignment.
    const uint32_t in_byte_off = get_arg(args::in_byte_off);
    const uint32_t in_read_bytes = get_arg(args::in_read_bytes);
#ifdef SEPARABLE
    const uint32_t h_blocks = get_arg(args::h_blocks);  // horizontal blocks of this NEO
#else
    constexpr uint32_t h_blocks = 0;
#endif
#ifdef UNTILIZE
    const uint32_t untilize_rows = get_arg(args::untilize_rows);  // tile-rows per NEO, padded to the largest box
    static_assert(tiled && !hw_form && !shared_band && ncb == 1, "the untilize band's plan");
#endif

    const uint32_t t = get_my_thread_id();
#ifdef VINPLACE
    NoRing win;
#else
    DataflowBuffer win(dfb::cb_window_sticks);
#endif
    Scratchpad<uint32_t> band(scratch::band);
    Noc noc;
    const auto acc_in = TensorAccessor(tensor::input);

    const uint32_t neo_first = t * neo_stride;
    const uint32_t neo_end_raw = neo_first + neo_positions;
    const uint32_t neo_end = neo_end_raw < num_positions ? neo_end_raw : num_positions;
    const uint32_t slot_base = shared_band ? 0 : t * band_slot_pages * band_page_bytes;

    // The resident shard (pages [res_lo, res_hi) of this core's rows, its own channel columns) as one local
    // base and a page stride: local page k of the shard is the k-th page of its rows x columns, row-major.
    constexpr uint32_t res_cols = tiled ? ct_core : 1;
    auto res_page_id = [&](uint32_t k) -> uint32_t {
        return (res_lo + k / res_cols) * in_page_cols + in_col_off + k % res_cols;
    };
    const uint32_t res_pages = (res_hi - res_lo) * res_cols;
    const uint64_t res_noc = res_pages > 0 ? acc_in.get_noc_addr(res_page_id(0)) : 0;
    const uint32_t res_l1 = static_cast<uint32_t>(res_noc);  // the shard is this node's own L1
    const uint32_t res_stride =
        res_pages > 1 ? static_cast<uint32_t>(acc_in.get_noc_addr(res_page_id(1)) - res_noc) : 0;
    // This thread's band slot, as a local L1 address.
    const uint32_t band_l1 =
        static_cast<uint32_t>((band.local_mem() - CoreLocalMem<uint32_t>(uintptr_t{0})) * sizeof(uint32_t)) + slot_base;
    // Gather endpoints: a source is a local L1 address read over this node's loopback, a destination a byte
    // offset from the current ring entry (`entry`, set as each entry of the reserved batch opens).
    const CoreLocalMem<uint8_t> local_l1(uintptr_t{0});
    CoreLocalMem<uint8_t> entry(uintptr_t{0});
    uint32_t entry_addr = 0;  // the current entry's address as the hart sees it (get_write_ptr: the uncached alias)
    // hw: the band slot through the uncached L1 alias, for the hart's element copies (the band is written by NoC).
#if defined(ARCH_QUASAR)
    const uint32_t band_unc = band_l1 + MEM_L1_UNCACHED_BASE;
#else
    const uint32_t band_unc = band_l1;
#endif
    const uint32_t ring_stride = win.get_stride_size();  // bytes from one of this thread's entries to the next
    auto read_piece = [&](uint32_t src_l1, uint32_t size, uint32_t dst_off) __attribute__((always_inline)) {
        noc.async_read_with_state<NocOptions::DEFAULT, entry_stick>(
            local_l1, entry, size, {.offset_bytes = src_l1}, {.offset_bytes = dst_off});
    };
    // separable_fold: a pooled row (up to one tile) as one stateful local read.
    constexpr uint32_t tile_bytes = tile_dim * tile_dim * elem;
    const uint32_t hband_l1 = band_l1 + band_slot_bytes;
    auto read_row = [&](uint32_t src_l1, const CoreLocalMem<uint8_t>& dst, uint32_t size) __attribute__((always_inline)) {
        noc.async_read_with_state<NocOptions::DEFAULT, tile_bytes>(
            local_l1, dst, size, {.offset_bytes = src_l1}, {.offset_bytes = 0});
    };

    // Gather runs (GATHER_RUNS): a piece of any length, its length written with every read. In a program with
    // runs every gather read of gather_entry goes through it (the latched length of read_piece would be stale after
    // a run).
    auto read_sized = [&](uint32_t src_l1, uint32_t size, uint32_t dst_off) __attribute__((always_inline)) {
        noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE + 1>(
            local_l1, entry, size, {.offset_bytes = src_l1}, {.offset_bytes = dst_off});
    };

    // Gather batches over the NEO's whole stream of window elements (pad blocks included: the NEO folds them
    // too). Bookkeeping is per window element, outside the per-entry and per-stick loops; with one element per
    // batch it is compile-time.
    const uint32_t total_elems = h_blocks * static_cast<uint32_t>(kw) + rounds * ncb * K;
    uint32_t elems_done = 0;  // window elements pushed
    uint32_t in_batch = 0;    // window elements of the open batch gathered so far (0: no batch open)
    uint32_t batch_n = 1;     // window elements of the open batch
    uint32_t entry_ptr = 0;   // L1 address of the next entry of the open batch
    auto open_element = [&]() __attribute__((always_inline)) {
        if (gather_elems == 1 || in_batch == 0) {
            if constexpr (gather_elems != 1) {
                const uint32_t left = total_elems - elems_done;
                batch_n = left < gather_elems ? left : gather_elems;
            }
            win.reserve_back(batch_n * bt);
            entry_ptr = win.get_write_ptr();
        }
    };
    auto close_element = [&]() __attribute__((always_inline)) {
        if (gather_elems == 1 || ++in_batch == batch_n) {
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            if constexpr (hw_form) {
                asm volatile("fence" ::: "memory");  // the hart's element stores land before the NEO is told
            }
            win.push_back(batch_n * bt);
            if constexpr (gather_elems != 1) {
                elems_done += batch_n;
                in_batch = 0;
            }
        }
    };

    auto decompose = [](uint32_t p, uint32_t& n, uint32_t& i, uint32_t& j) __attribute__((always_inline)) {
        n = p / per_image;
        const uint32_t rem = p - n * per_image;
        i = rem / W_out;
        j = rem - i * W_out;
    };

    // The input's physical row of flat position f (every form but hw): f itself unless a tiled nhwc / hwc input pads
    // each image row to whole tiles.
    auto matrix_row = [](uint32_t f) __attribute__((always_inline)) -> uint32_t {
        if constexpr (row_pitch == static_cast<uint32_t>(W)) {
            return f;
        } else {
            return (f / W) * row_pitch + f % W;
        }
    };

    // Input row of window row a of an output row whose first window row is r0, clamped in window space: a window row
    // in the padding becomes the nearest window row inside the image (the maximum is unchanged). The halo overlap's
    // predicate; gather_entry and the separable fold keep their own copy inline (routing them through
    // this lambda measured slower for interleaved inputs: code layout).
    auto window_row = [](int32_t r0, int32_t a) __attribute__((always_inline)) -> uint32_t {
        int32_t rr = r0 + a * dh;
        if (rr < 0) {
            rr = r0 + ((-r0 + dh - 1) / dh) * dh;
        } else if (rr > H - 1) {
            rr = r0 + ((H - 1 - r0) / dh) * dh;
        }
        return static_cast<uint32_t>(rr);
    };

    // The footprint box of positions [p_first, p_last]; with tile_cols > 0 a column tile: output columns
    // [j(p_first), j(p_first) + tile_cols) of every output row from p_first's to p_last's.
    auto box_of = [&](uint32_t p_first, uint32_t p_last, uint32_t tile_cols = 0) -> Box {
        uint32_t n0, i0, j0, n1, i1, j1;
        decompose(p_first, n0, i0, j0);
        decompose(p_last, n1, i1, j1);
        if (tile_cols != 0) {
            j1 = j0 + tile_cols - 1;
        }
        const int32_t r0 = static_cast<int32_t>(i0) * sh - top;
        const int32_t r1 = static_cast<int32_t>(i1) * sh - top + dh * (kh - 1);
        Box b;
        b.r_lo = n0 * H + static_cast<uint32_t>(r0 < 0 ? 0 : r0);
        b.r_hi = n1 * H + static_cast<uint32_t>(r1 > H - 1 ? H - 1 : r1);
        if (tile_cols != 0 || (n0 == n1 && i0 == i1)) {
            const int32_t c0 = static_cast<int32_t>(j0) * sw - left;
            const int32_t c1 = static_cast<int32_t>(j1) * sw - left + dw * (kw - 1);
            b.c_lo = static_cast<uint32_t>(c0 < 0 ? 0 : c0);
            b.c_hi = static_cast<uint32_t>(c1 > W - 1 ? W - 1 : c1);
        } else {
            b.c_lo = 0;
            b.c_hi = W - 1;
        }
        if constexpr (hw_form) {
            b.page_lo = b.r_lo / page_h;
            b.pc_lo = b.c_lo / page_w;
            b.pcols = b.c_hi / page_w - b.pc_lo + 1;
        } else {
            b.page_lo = tiled ? matrix_row(b.r_lo * W + b.c_lo) / tile_dim : 0;
            b.pc_lo = 0;
            b.pcols = 0;
        }
        return b;
    };

    bool stage_pending = false;  // halo overlap: stage-in reads issued and not yet waited for
    // stage_band: whole non-resident pages of the box into this thread's slot; one barrier. Page idx of the box
    // (row-major over its rows x columns: RM sticks, TILE tile-rows x tile columns) lands at slot page idx.
    auto stage_page = [&](uint32_t row, uint32_t col, uint32_t idx) __attribute__((always_inline)) {
        if constexpr (hw_form) {  // page (row, col) of the [H, W] tensor's page grid; never resident
            noc.async_read<NocOptions::TXN_ID>(
                acc_in, band, in_page_bytes, {.page_id = row * in_page_cols + col},
                {.offset_bytes = slot_base + idx * band_page_bytes}, stage_txn);
            stage_pending = overlap;
        } else if constexpr (!tiled) {
            const uint32_t f = row * W + col;
            if (f < res_lo || f >= res_hi) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc_in, band, in_read_bytes,
                    {.page_id = f * in_page_cols + in_col_off, .offset_bytes = in_byte_off},
                    {.offset_bytes = slot_base + idx * band_page_bytes}, stage_txn);
                stage_pending = overlap;
            }
        } else if (row < res_lo || row >= res_hi) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_in, band, in_page_bytes, {.page_id = row * in_page_cols + in_col_off + col},
                {.offset_bytes = slot_base + idx * band_page_bytes}, stage_txn);
            stage_pending = overlap;
        }
    };
    // Stage runs: the non-resident page-rows of [u_lo, u_hi) (RM flat sticks, TILE tile-rows of ct_core pages), page
    // row u landing at band page idx0 + (u - u_lo) * unit_pages; one read per stretch inside one source shard.
    constexpr uint32_t unit_pages = tiled ? ct_core : 1;
    auto stage_run = [&](uint32_t u_lo, uint32_t u_hi, uint32_t idx0, uint32_t lo, uint32_t hi) {
        while (lo < hi) {
            constexpr uint32_t run_rows = stage_run_rows != 0 ? stage_run_rows : 1;
            uint32_t end = (lo / run_rows + 1) * run_rows;  // the end of lo's source shard
            if (end > hi) {
                end = hi;
            }
            noc.async_read<NocOptions::TXN_ID>(
                acc_in, band, (end - lo) * unit_pages * band_page_bytes, {.page_id = lo * in_page_cols + in_col_off},
                {.offset_bytes = slot_base + (idx0 + (lo - u_lo) * unit_pages) * band_page_bytes}, stage_txn);
            stage_pending = overlap;
            lo = end;
        }
    };
    auto stage_runs = [&](uint32_t u_lo, uint32_t u_hi, uint32_t idx0) {
        if (u_lo < res_lo) {  // below the core's own shard
            stage_run(u_lo, u_hi, idx0, u_lo, u_hi < res_lo ? u_hi : res_lo);
        }
        if (res_hi < u_hi) {  // above it
            stage_run(u_lo, u_hi, idx0, u_lo > res_hi ? u_lo : res_hi, u_hi);
        }
    };
    auto stage_band = [&](const Box& b) {
        // The box as rows x columns of pages: RM input rows x columns, TILE tile-rows x the core's tile columns.
        // hw: page rows x page columns of the [H, W] tensor.
        const uint32_t row_lo = tiled || hw_form ? b.page_lo : b.r_lo;
        const uint32_t row_hi = hw_form ? b.r_hi / page_h : tiled ? matrix_row(b.r_hi * W + b.c_hi) / tile_dim : b.r_hi;
        const uint32_t col_lo = hw_form ? b.pc_lo : tiled ? 0 : b.c_lo;
        const uint32_t cols = hw_form ? b.pcols : tiled ? ct_core : b.c_hi - b.c_lo + 1;
        if constexpr (stage_run_rows != 0 && !shared_band) {
            if constexpr (tiled) {  // whole tile-rows: page (row, col) at (row - row_lo) * ct_core + col
                stage_runs(row_lo, row_hi + 1, 0);
            } else if (cols == static_cast<uint32_t>(W)) {  // whole image rows: stick f at f - r_lo * W
                stage_runs(row_lo * W, (row_hi + 1) * W, 0);
            } else {  // a part of each row: a run per row
                for (uint32_t row = row_lo; row <= row_hi; ++row) {
                    stage_runs(row * W + col_lo, row * W + col_lo + cols, (row - row_lo) * cols);
                }
            }
        } else if constexpr (shared_band) {
            // This thread's share: pages t, t + R, ..., walked without visiting the others' pages.
            const uint32_t total = (row_hi - row_lo + 1) * cols;
            uint32_t row = row_lo + t / cols;
            uint32_t col = t % cols;
            for (uint32_t idx = t; idx < total; idx += R) {
                stage_page(row, col_lo + col, idx);
                for (col += R; col >= cols; col -= cols) {
                    ++row;
                }
            }
        } else {
            uint32_t idx = 0;
            for (uint32_t row = row_lo; row <= row_hi; ++row) {
                for (uint32_t col = 0; col < cols; ++col, ++idx) {
                    stage_page(row, col_lo + col, idx);
                }
            }
        }
        if constexpr (!overlap) {
            noc.async_read_barrier<NocOptions::TXN_ID>(stage_txn);
        }
    };
    // Halo overlap: the stage-in of the current chunk is in flight until waited for here, once.
    auto wait_stage = [&]() __attribute__((always_inline)) {
        if (overlap && stage_pending) {
            noc.async_read_barrier<NocOptions::TXN_ID>(stage_txn);
            stage_pending = false;
        }
    };

    // TILE: one stick (physical input row m, matrix_row of its position) of channels [c0, c0 + cw) -> byte offset
    // dst of the current entry: the two face-row halves of each of its tile columns, from the resident shard or the
    // band slot.
    // Untilize band: the NEO's untilized tile-rows (cb_rm_rows), block k of this thread rm_block_stride bytes after
    // block 0 (rm_l1, the NoC address of the front); a stick is ct*32 channels, rm_row_bytes.
    constexpr uint32_t rm_row_bytes = ct_core * tile_dim * elem;
    constexpr uint32_t rm_block_stride = C * ct_core * tile_dim * tile_dim * elem;
    uint32_t rm_l1 = 0;
    auto gather_tile_stick = [&](uint32_t m, uint32_t c0, uint32_t cw, uint32_t dst, const Box& b)
        __attribute__((always_inline)) {
        const uint32_t tr = m / tile_dim;
        const uint32_t q = m % tile_dim;
        if constexpr (untilize_band) {  // one piece: the stick's channels of a row-major row
            read_piece(rm_l1 + (tr - b.page_lo) * rm_block_stride + q * rm_row_bytes + c0 * elem,
                       ((cw + face_dim - 1) / face_dim) * face_row_bytes, dst);
            return;
        }
        const bool resident = tr >= res_lo && tr < res_hi;
        const uint32_t page_stride = resident ? res_stride : band_page_bytes;
        uint32_t src = (resident ? res_l1 + (tr - res_lo) * ct_core * res_stride
                                 : band_l1 + (tr - b.page_lo) * ct_core * band_page_bytes) +
                       (c0 / tile_dim) * page_stride + (q / face_dim) * 2 * face_bytes + (q % face_dim) * face_row_bytes;
        // Each tile column: its left face row, and its right one when it holds a channel (a partial last
        // column of at most 16 channels has none there).
        for (uint32_t c = 0; c < cw; c += tile_dim, src += page_stride, dst += tile_dim * elem) {
            read_piece(src, face_row_bytes, dst);
            if (c + face_dim < cw) {
                read_piece(src + face_bytes, face_row_bytes, dst + face_dim * elem);
            }
        }
    };

    // gather_entry: window element (a, column offset bofs = b*dw) of positions [q_begin, q_end) -> the current
    // entry, one stick per position. The positions are walked in output-row segments: the source row, its
    // resident-shard interval and its two row bases are computed once per segment, and the source column
    // steps by sw from one position to the next (clamped into the image in window space only at a row's
    // edges), so a stick costs a column step, a resident test and its read (the per-stick
    // address arithmetic, not the barriers, bounded the gather).
    // RM row bases: column 0 of input row `row` lies at res_org + row * W * res_stride in the resident shard and
    // at band_org + row * band_row_bytes in the band slot (both modular: only real columns are ever added).
    auto gather_entry = [&](uint32_t q_begin, uint32_t q_end, int32_t a, int32_t bofs, uint32_t c0, uint32_t cw,
                            const Box& b, uint32_t res_org, uint32_t band_org, uint32_t band_row_bytes)
        __attribute__((always_inline)) {
        uint32_t n, i, j;
        decompose(p_start + q_begin, n, i, j);
        uint32_t dst = 0;
        uint32_t remaining = q_end - q_begin;
        while (remaining != 0) {
            uint32_t seg = W_out - j;
            if (seg > remaining) {
                seg = remaining;
            }
            remaining -= seg;
            const int32_t r0 = static_cast<int32_t>(i) * sh - top;
            int32_t rr = r0 + a * dh;
            if (rr < 0) {
                rr = r0 + ((-r0 + dh - 1) / dh) * dh;
            } else if (rr > H - 1) {
                rr = r0 + ((H - 1 - r0) / dh) * dh;
            }
            const uint32_t row = n * H + static_cast<uint32_t>(rr);
            const uint32_t row_f = row * W;  // flat input position of the row's column 0
            int32_t s0 = static_cast<int32_t>(j) * sw - left;
            if constexpr (hw_form) {
                // One element per position: page (row / page_h, ss / page_w) of the band, copied by the hart.
                const uint32_t pr = row / page_h - b.page_lo;
                for (uint32_t t = 0; t < seg; ++t, s0 += sw, dst += entry_stick) {
                    int32_t ss = s0 + bofs;
                    if (ss < 0) {
                        ss = s0 + ((-s0 + dw - 1) / dw) * dw;
                    } else if (ss > W - 1) {
                        ss = s0 + ((W - 1 - s0) / dw) * dw;
                    }
                    const uint32_t col = static_cast<uint32_t>(ss);
                    uint32_t off;
                    if constexpr (tiled) {  // element (row % 32, col % 32) of a tile: face, face row, lane
                        const uint32_t rq = row % tile_dim;
                        const uint32_t cq = col % tile_dim;
                        off = ((rq / face_dim) * 2 + cq / face_dim) * face_bytes + (rq % face_dim) * face_row_bytes +
                              (cq % face_dim) * elem;
                    } else {
                        off = (col % page_w) * elem;
                    }
                    const uint32_t src = band_unc + (pr * b.pcols + col / page_w - b.pc_lo) * band_page_bytes + off;
                    if constexpr (elem == 2) {
                        *reinterpret_cast<volatile uint16_t*>(entry_addr + dst) =
                            *reinterpret_cast<volatile uint16_t*>(src);
                    } else {
                        *reinterpret_cast<volatile uint32_t*>(entry_addr + dst) =
                            *reinterpret_cast<volatile uint32_t*>(src);
                    }
                }
            } else if constexpr (!tiled) {
                // Columns [s_res_lo, s_res_hi) of this row are in the resident shard (RM: one page per position).
                const int32_t s_res_lo = static_cast<int32_t>(res_lo) - static_cast<int32_t>(row_f);
                const int32_t s_res_hi = static_cast<int32_t>(res_hi) - static_cast<int32_t>(row_f);
                const uint32_t res_row = res_org + row_f * res_stride;
                const uint32_t band_row = band_org + row * band_row_bytes;
                if constexpr (gather_runs) {
                    // Stride 1: the sticks of consecutive positions whose window element lies inside the image are
                    // consecutive pages of one source (the resident shard or the band slot), and consecutive sticks
                    // of the entry when the source's page stride is the entry stick: one read per run. A clamped
                    // element (the image's edge) is read alone.
                    for (uint32_t u = 0; u < seg;) {
                        const int32_t s = s0 + bofs;  // the element's column, unclamped
                        uint32_t run = 1;
                        uint32_t src;
                        if (s < 0 || s > W - 1) {
                            const int32_t ss = s < 0 ? s0 + ((-s0 + dw - 1) / dw) * dw : s0 + ((W - 1 - s0) / dw) * dw;
                            src = ss >= s_res_lo && ss < s_res_hi ? res_row + static_cast<uint32_t>(ss) * res_stride
                                                                  : band_row + static_cast<uint32_t>(ss) * band_page_bytes;
                        } else {
                            const bool res = s >= s_res_lo && s < s_res_hi;
                            const int32_t lim = res ? s_res_hi : (s < s_res_lo ? s_res_lo : W);
                            const uint32_t avail = static_cast<uint32_t>((lim < W ? lim : W) - s);
                            if ((res ? res_stride : band_page_bytes) == entry_stick) {
                                run = seg - u < avail ? seg - u : avail;
                            }
                            src = res ? res_row + static_cast<uint32_t>(s) * res_stride
                                      : band_row + static_cast<uint32_t>(s) * band_page_bytes;
                        }
                        read_sized(src, (run - 1) * entry_stick + cw * elem, dst);
                        u += run;
                        s0 += static_cast<int32_t>(run);
                        dst += run * entry_stick;
                    }
                } else {
                    for (uint32_t t = 0; t < seg; ++t, s0 += sw, dst += entry_stick) {
                        int32_t ss = s0 + bofs;
                        if (ss < 0) {
                            ss = s0 + ((-s0 + dw - 1) / dw) * dw;
                        } else if (ss > W - 1) {
                            ss = s0 + ((W - 1 - s0) / dw) * dw;
                        }
                        const uint32_t src = ss >= s_res_lo && ss < s_res_hi
                                                 ? res_row + static_cast<uint32_t>(ss) * res_stride
                                                 : band_row + static_cast<uint32_t>(ss) * band_page_bytes;
                        read_piece(src, cw * elem, dst);
                    }
                }
            } else if constexpr (gather_runs) {
                // Untilize band, stride 1: sticks of consecutive in-image columns of one tile-row are consecutive
                // rows of its untilized block, one read per run when a row is an entry stick wide.
                const uint32_t piece = ((cw + face_dim - 1) / face_dim) * face_row_bytes;
                for (uint32_t u = 0; u < seg;) {
                    const int32_t s = s0 + bofs;
                    uint32_t run = 1;
                    uint32_t m;
                    if (s < 0 || s > W - 1) {
                        const int32_t ss = s < 0 ? s0 + ((-s0 + dw - 1) / dw) * dw : s0 + ((W - 1 - s0) / dw) * dw;
                        m = row * row_pitch + static_cast<uint32_t>(ss);
                    } else {
                        m = row * row_pitch + static_cast<uint32_t>(s);
                        if constexpr (rm_row_bytes == entry_stick) {
                            const uint32_t to_edge = static_cast<uint32_t>(W - s);
                            const uint32_t to_tile = tile_dim - m % tile_dim;
                            run = seg - u;
                            run = run < to_edge ? run : to_edge;
                            run = run < to_tile ? run : to_tile;
                        }
                    }
                    read_sized(rm_l1 + (m / tile_dim - b.page_lo) * rm_block_stride + (m % tile_dim) * rm_row_bytes +
                                   c0 * elem,
                               (run - 1) * entry_stick + piece, dst);
                    u += run;
                    s0 += static_cast<int32_t>(run);
                    dst += run * entry_stick;
                }
            } else {
                for (uint32_t t = 0; t < seg; ++t, s0 += sw, dst += entry_stick) {
                    int32_t ss = s0 + bofs;
                    if (ss < 0) {
                        ss = s0 + ((-s0 + dw - 1) / dw) * dw;
                    } else if (ss > W - 1) {
                        ss = s0 + ((W - 1 - s0) / dw) * dw;
                    }
                    gather_tile_stick(row * row_pitch + static_cast<uint32_t>(ss), c0, cw, dst, b);
                }
            }
            j = 0;
            if (++i == H_out) {
                i = 0;
                ++n;
            }
        }
    };

    // Halo overlap: the window rows a (bit a) whose input rows, for every output row of positions [q_begin, q_end),
    // lie wholly in the core's own shard: those elements read no band page. Conservative (a whole input row).
    auto resident_rows = [&](uint32_t q_begin, uint32_t q_end) -> uint32_t {
        uint32_t mask = res_lo < res_hi && !hw_form ? kh_mask : 0;
        uint32_t n, i, j;
        decompose(p_start + q_begin, n, i, j);
        for (uint32_t remaining = q_end - q_begin; remaining != 0 && mask != 0;) {
            const uint32_t seg = W_out - j < remaining ? W_out - j : remaining;
            remaining -= seg;
            const int32_t r0 = static_cast<int32_t>(i) * sh - top;
            for (int32_t a = 0; a < kh; ++a) {
                const uint32_t row = n * H + window_row(r0, a);
                const uint32_t lo = tiled ? row * row_pitch / tile_dim : row * W;
                const uint32_t hi = tiled ? (row * row_pitch + W - 1) / tile_dim + 1 : row * W + W;
                if (lo < res_lo || hi > res_hi) {
                    mask &= ~(1u << a);
                }
            }
            j = 0;
            if (++i == H_out) {
                i = 0;
                ++n;
            }
        }
        return mask;
    };

    // Fast gather (row-major sticks, stride 1 along W). The block's output-row
    // segments are found once per block, not once per window element (decompose and the segment walk were most of
    // gather_entry's cost), each window row's source row base once per block and window row, and a window element of a
    // segment is then at most three kinds of read whose bounds are closed-form: the positions whose element lies left
    // of the image (each its clamped element alone), the run inside the image (one read: the source's page stride is
    // the entry stick), the positions right of it. Taken where every window row of the block lies wholly in the
    // resident shard or wholly in the band (else the block takes gather_entry). Under the halo overlap the window rows
    // that read only the resident shard go first, and the stage-in is waited for before the first that reads the band.
    constexpr uint32_t seg_cap = bt * ((g + W_out - 1) / W_out + 1);  // output-row segments of a block, at most
    constexpr bool fast_gather = gather_runs && !tiled && seg_cap <= 32;  // (two seg_cap arrays on the hart's stack)
    // FAST_GATHER_ONLY (host): every core's resident range is whole image rows (or empty), so every block takes the
    // fast gather and gather_entry's row-major path is not compiled.
#if defined(FAST_GATHER_ONLY)
    constexpr bool fast_only = fast_gather;
#else
    constexpr bool fast_only = false;
#endif
    struct Seg {
        uint32_t nH;   // n * H: the image's first input row
        int32_t r0;    // i * sh - top: the output row's first window row
        int32_t s0;    // j * sw - left: the segment's first position's first window column
        uint32_t len;  // positions
        uint32_t dst;  // byte offset of its first stick from the element's first entry
    };

    // A shared band: the cluster's box, staged by every thread (pad NEOs included) before any gathers.
    Box cluster_box{0, 0, 0, 0, 0};
#ifdef SHARED_BAND
    if (num_positions != 0) {
        Semaphore band_ready(sem::band_ready);
        cluster_box = box_of(p_start, p_start + num_positions - 1, neo_stride != neo_positions ? neo_positions : 0);
        stage_band(cluster_box);
        band_ready.up(1);
        band_ready.wait_min(R);
    }
#endif

#ifdef SEPARABLE
    // The horizontal pass (separable_fold): rows t, t + R, ... of the cluster's box.
    if (h_blocks != 0) {
        const uint32_t n_rows = cluster_box.r_hi - cluster_box.r_lo + 1;
        uint32_t n0, i0, j0;
        decompose(p_start, n0, i0, j0);  // the tile's first output column j0; its width is neo_positions
        noc.set_async_read_state<NocOptions::TXN_ID, entry_stick>(
            band, tiled ? face_row_bytes : Cb * elem, {.offset_bytes = 0}, user_txn);
#ifdef ROW_RUNS  // knob ROW_RUN_READS (off by default: measured slower)
        constexpr bool h_runs = !tiled && sw == 1 && band_page_bytes == entry_stick;
        bool piece_latched = true;  // the latched read is a piece (else the tile's whole row of sticks)
        const uint32_t run_bytes = neo_positions * entry_stick;
#endif
        const uint32_t band_row_bytes = (cluster_box.c_hi - cluster_box.c_lo + 1) * band_page_bytes;
        const uint32_t band_org = band_l1 - cluster_box.r_lo * band_row_bytes - cluster_box.c_lo * band_page_bytes;
        for (uint32_t m = 0; m < h_blocks; ++m) {
            const uint32_t hr = m * R + t;
            const uint32_t row = cluster_box.r_lo + hr;  // a global image row n*H + r
            for (int32_t b = 0; b < kw; ++b) {
                open_element();
                entry = CoreLocalMem<uint8_t>(uintptr_t{entry_ptr});
                entry_addr = entry_ptr;
                entry_ptr += ring_stride;
                if (hr < n_rows) {
                    const uint32_t band_row = band_org + row * band_row_bytes;
                    int32_t s0 = static_cast<int32_t>(j0) * sw - left;
                    uint32_t dst = 0;
#ifdef ROW_RUNS
                    // Stride 1 along W with band pages as wide as entry sticks: an element whose columns all lie
                    // inside the image is adjacent pages of the band and adjacent sticks of the entry, one read;
                    // one at the image's edge (the window clamp moves columns) is read stick by stick.
                    bool whole = false;
                    if constexpr (h_runs) {
                        const int32_t first = s0 + b * dw;  // the column of q = 0
                        whole = first >= 0 && first + static_cast<int32_t>(neo_positions) <= W;
                        if (whole) {
                            if (piece_latched) {
                                noc.set_async_read_state<NocOptions::TXN_ID, tile_bytes>(
                                    band, run_bytes, {.offset_bytes = 0}, user_txn);
                                piece_latched = false;
                            }
                            read_row(band_row + static_cast<uint32_t>(first) * band_page_bytes, entry, run_bytes);
                        } else if (!piece_latched) {
                            noc.set_async_read_state<NocOptions::TXN_ID, entry_stick>(
                                band, Cb * elem, {.offset_bytes = 0}, user_txn);
                            piece_latched = true;
                        }
                    }
                    for (uint32_t q = 0; !whole && q < neo_positions; ++q, s0 += sw, dst += entry_stick) {
#else
                    for (uint32_t q = 0; q < neo_positions; ++q, s0 += sw, dst += entry_stick) {
#endif
                        int32_t ss = s0 + b * dw;
                        if (ss < 0) {
                            ss = s0 + ((-s0 + dw - 1) / dw) * dw;
                        } else if (ss > W - 1) {
                            ss = s0 + ((W - 1 - s0) / dw) * dw;
                        }
                        if constexpr (tiled) {
                            gather_tile_stick(row * row_pitch + static_cast<uint32_t>(ss), 0, Cb, dst, cluster_box);
                        } else {
                            read_piece(band_row + static_cast<uint32_t>(ss) * band_page_bytes, Cb * elem, dst);
                        }
                    }
                }
                close_element();
            }
        }
        // The NEO's pooled rows -> hband (box row hr at tile hr), then every thread's.
        DataflowBuffer hmax(dfb::cb_hmax_sticks);
        hmax.wait_front(h_blocks);
        const uint32_t row_bytes = neo_positions * entry_stick;
        noc.set_async_read_state<NocOptions::TXN_ID, tile_bytes>(band, row_bytes, {.offset_bytes = 0}, user_txn);
        const uint32_t hmax_ptr = hmax.get_read_ptr() - (band_unc - band_l1);  // a NoC source: the cached address
        const uint32_t hmax_stride = hmax.get_stride_size();
        for (uint32_t m = 0; m < h_blocks; ++m) {
            const uint32_t hr = m * R + t;
            if (hr < n_rows) {
                read_row(hmax_ptr + m * hmax_stride, CoreLocalMem<uint8_t>(uintptr_t{hband_l1 + hr * tile_bytes}),
                         row_bytes);
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        hmax.pop_front(h_blocks);
        Semaphore band_ready(sem::band_ready);
        band_ready.up(1);
        band_ready.wait_min(2 * R);
    }
#endif

#ifdef VFIRST
    {
        static_assert(tiled && !hw_form && !shared_band && !separable && ncb == 1, "vertical-first plan");
        constexpr uint32_t ct = ct_core;
        constexpr uint32_t slots = get_arg(args::v_slots);
        constexpr uint32_t half_bytes = tile_bytes / 2;  // faces 0-1 (rows 0-15) or faces 2-3 (rows 16-31)
        constexpr bool shift_reads = get_arg(args::v_shift_reads) != 0;
        constexpr uint32_t row_entries = static_cast<uint32_t>(kh) * slots * ct;
        constexpr uint32_t piece = ((Cb + face_dim - 1) / face_dim) * face_row_bytes;
        const uint32_t v_rows = get_arg(args::v_rows);
        const uint32_t v_j0 = get_arg(args::v_j0);
#ifdef VINPLACE
        NoRing tiles;
#else
        DataflowBuffer tiles(dfb::cb_input_tiles);
#endif
        const uint32_t tiles_stride = tiles.get_stride_size();
        const uint32_t unc = band_unc - band_l1;  // a ring pointer's uncached alias -> its NoC (cached) address
        uint32_t n0, i0, jj0;
        decompose(p_start + neo_first, n0, i0, jj0);
        const uint32_t row0 = n0 * H_out + i0;  // the NEO's first output row, counted over the batch
        const uint32_t real_rows = neo_first < neo_end ? (jj0 + (neo_end - neo_first) - 1) / W_out + 1 : 0;

        // Bytes [off, off + size) of input tile (tile-row tr, the core's tile column c) -> L1 address dst. A resident
        // tile is read with the state latched on this node (only the addresses and the length are written per read);
        // a halo tile through the accessor, which overwrites the latched state.
        bool latched = false;
        auto read_tile_part = [&](uint32_t tr, uint32_t c, uint32_t off, uint32_t size, uint32_t dst)
            __attribute__((always_inline)) {
            const CoreLocalMem<uint8_t> to(uintptr_t{dst});
            if (tr >= res_lo && tr < res_hi) {
                if (!latched) {
                    noc.set_async_read_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE + 1>(
                        band, tile_bytes, {.offset_bytes = 0}, user_txn);
                    latched = true;
                }
                noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE + 1>(
                    local_l1, to, size, {.offset_bytes = res_l1 + ((tr - res_lo) * ct + c) * res_stride + off},
                    {.offset_bytes = 0});
            } else {
                latched = false;
                noc.async_read<NocOptions::TXN_ID>(
                    acc_in, to, size, {.page_id = tr * in_page_cols + in_col_off + c, .offset_bytes = off},
                    {.offset_bytes = 0}, user_txn);
            }
        };
        // V row k of the NEO: the kh window rows' slots -> one reservation of row_entries; entry (q, a, c) at
        // (q*kh + a)*ct + c. A pad row (past the NEO's real positions) is pushed without reads.
        auto push_vrow = [&](uint32_t k) {
            tiles.reserve_back(row_entries);
            if (k < real_rows) {
                const uint32_t base = tiles.get_write_ptr() - unc;
                const uint32_t rg = row0 + k;
                const uint32_t n = rg / H_out;
                const int32_t r0 = static_cast<int32_t>(rg - n * H_out) * sh - top;
                for (int32_t a = 0; a < kh; ++a) {
                    int32_t rr = r0 + a * dh;
                    if (rr < 0) {
                        rr = r0 + ((-r0 + dh - 1) / dh) * dh;
                    } else if (rr > H - 1) {
                        rr = r0 + ((H - 1 - r0) / dh) * dh;
                    }
                    const uint32_t start = (n * H + static_cast<uint32_t>(rr)) * row_pitch;  // matrix row of column 0
                    const uint32_t tr0 = start / tile_dim;
                    const bool aligned = start % tile_dim == 0;
                    for (uint32_t q = 0; q < slots; ++q) {
                        uint32_t dst = base + ((q * kh + a) * ct) * tiles_stride;
                        for (uint32_t c = 0; c < ct; ++c, dst += tiles_stride) {
                            if (aligned) {
                                read_tile_part(tr0 + q, c, 0, tile_bytes, dst);
                            } else {
                                read_tile_part(tr0 + q, c, half_bytes, half_bytes, dst);
                                if (q * tile_dim + face_dim < static_cast<uint32_t>(W)) {
                                    read_tile_part(tr0 + q + 1, c, 0, half_bytes, dst + half_bytes);
                                }
                            }
                        }
                    }
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            }
            tiles.push_back(row_entries);
        };

#if defined(VIP) && defined(VINPLACE)
        // V operands read in place (regime vrow_in_place): the NEO unpacks its V rows' operands from the resident
        // shard itself. This thread stages only the NEO's halo: the tile-rows [htr_lo, htr_hi] of its window rows that
        // are not wholly resident (vip_row_tiles, the compute kernel's function), whole tiles at (tr - htr_lo)*ct + c
        // of the NEO's region of the host's halo buffer (a ring before), then this call's epoch into the NEO's flag.
        {
            constexpr uint32_t halo_tiles = get_arg(args::vip_halo_tiles);
            if constexpr (halo_tiles != 0) {
                uint32_t htr_lo = 0xffffffffu, htr_hi = 0;
                for (uint32_t k = 0; k < real_rows; ++k) {
                    const uint32_t rg = row0 + k;
                    const uint32_t n = rg / H_out;
                    const uint32_t vi = rg - n * H_out;
                    for (int32_t a = 0; a < kh; ++a) {
                        const VipRowTiles rt = vip_row_tiles<row_pitch, static_cast<uint32_t>(W)>(
                            vip_window_row<H, sh, top, dh>(n, vi, a));
                        if (!(rt.first >= res_lo && rt.last < res_hi)) {
                            htr_lo = rt.first < htr_lo ? rt.first : htr_lo;
                            htr_hi = rt.last > htr_hi ? rt.last : htr_hi;
                        }
                    }
                }
                // The NEO's halo into its region of the host's halo buffer, whole tiles at (tr - htr_lo) * ct + c,
                // then this call's epoch into the NEO's flag word (after the C regions), which the NEO's unpacker polls
                // (and clears); the flag is written through the uncached alias once the reads have landed.
                constexpr uint32_t halo_neo_bytes = get_arg(args::halo_neo_bytes);
                const uint32_t halo_addr = get_arg(args::halo_addr);
                if (htr_lo <= htr_hi) {
                    const uint32_t base = halo_addr + t * halo_neo_bytes;
                    for (uint32_t tr = htr_lo; tr <= htr_hi; ++tr) {
                        uint32_t dst = base + ((tr - htr_lo) * ct) * tile_bytes;
                        for (uint32_t c = 0; c < ct; ++c, dst += tile_bytes) {
                            read_tile_part(tr, c, 0, tile_bytes, dst);
                        }
                    }
                    noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                }
                *reinterpret_cast<volatile uint32_t*>(halo_addr + C * halo_neo_bytes + t * 16 + MEM_L1_UNCACHED_BASE) =
                    get_arg(args::halo_epoch);
                asm volatile("fence" ::: "memory");
            }
            (void)push_vrow;
        }
#elif defined(VIP)
        // Strided horizontal pass (regime strided_h): the NEO folds kw sticks per position from its own frames; the
        // thread only feeds it the V rows' operands, in order (the ring's depth paces it).
        // One push per slot: the NEO starts a V row's fold once its first slot's kh*ct operands have landed, not the
        // whole row's (the reader has the slack: it no longer gathers).
        constexpr uint32_t slot_entries = static_cast<uint32_t>(kh) * ct;
#ifdef VREUSE
        // Shared window rows (knob VROW_REUSE): with dilation 1 V row k's window rows are the image rows
        // [lo(k), hi(k)] (clamped in window space), and the rows it shares with V row k - 1 are already in the ring.
        // Each slot batch (kh*ct entries, as before) holds only the V row's new rows [max(lo(k), hi(k-1) + 1), hi(k)],
        // new row r at r*ct; the NEO folds the shared rows from the batches of the V rows that brought them. A batch
        // with no new row (a clamped bottom row) is pushed without reads, as is every batch of a pad row.
        static_assert(dh == 1, "vrow_reuse: a V row's window rows are one range");
        {
            int32_t prev_hi = -1;
            uint32_t vn = row0 / H_out, vi = row0 - vn * H_out;  // V row k's image and output row
            for (uint32_t k = 0; k < v_rows; ++k) {
                int32_t nlo = 1, hi = 0;
                if (k < real_rows) {
                    const int32_t img = static_cast<int32_t>(vn) * H;
                    const int32_t r0 = static_cast<int32_t>(vi) * sh - top;
                    const int32_t lo = img + (r0 > 0 ? r0 : 0);
                    hi = img + (r0 + kh - 1 < H - 1 ? r0 + kh - 1 : H - 1);
                    nlo = lo > prev_hi + 1 ? lo : prev_hi + 1;
                    prev_hi = hi;
                    if (++vi == H_out) {
                        vi = 0;
                        ++vn;
                    }
                }
                for (uint32_t q = 0; q < slots; ++q) {
                    tiles.reserve_back(slot_entries);
                    if (nlo <= hi) {
                        const uint32_t base = tiles.get_write_ptr() - unc;
                        for (int32_t g = nlo; g <= hi; ++g) {
                            const uint32_t start = static_cast<uint32_t>(g) * row_pitch;  // matrix row of column 0
                            const uint32_t tr0 = start / tile_dim;
                            uint32_t dst = base + (static_cast<uint32_t>(g - nlo) * ct) * tiles_stride;
                            for (uint32_t cc = 0; cc < ct; ++cc, dst += tiles_stride) {
                                if (start % tile_dim == 0) {
                                    read_tile_part(tr0 + q, cc, 0, tile_bytes, dst);
                                } else {
                                    read_tile_part(tr0 + q, cc, half_bytes, half_bytes, dst);
                                    if (q * tile_dim + face_dim < static_cast<uint32_t>(W)) {
                                        read_tile_part(tr0 + q + 1, cc, 0, half_bytes, dst + half_bytes);
                                    }
                                }
                            }
                        }
                        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                    }
                    tiles.push_back(slot_entries);
                }
            }
        }
#else
        for (uint32_t k = 0; k < v_rows; ++k) {
            if (k >= real_rows) {  // a pad row: pushed without reads
                for (uint32_t q = 0; q < slots; ++q) {
                    tiles.reserve_back(slot_entries);
                    tiles.push_back(slot_entries);
                }
                continue;
            }
            const uint32_t rg = row0 + k;
            const uint32_t n = rg / H_out;
            const int32_t r0 = static_cast<int32_t>(rg - n * H_out) * sh - top;
            for (uint32_t q = 0; q < slots; ++q) {
                tiles.reserve_back(slot_entries);
                const uint32_t base = tiles.get_write_ptr() - unc;
                for (int32_t a = 0; a < kh; ++a) {
                    int32_t rr = r0 + a * dh;
                    if (rr < 0) {
                        rr = r0 + ((-r0 + dh - 1) / dh) * dh;
                    } else if (rr > H - 1) {
                        rr = r0 + ((H - 1 - r0) / dh) * dh;
                    }
                    const uint32_t start = (n * H + static_cast<uint32_t>(rr)) * row_pitch;
                    const uint32_t tr0 = start / tile_dim;
                    uint32_t dst = base + (a * ct) * tiles_stride;
                    for (uint32_t cc = 0; cc < ct; ++cc, dst += tiles_stride) {
                        if (start % tile_dim == 0) {
                            read_tile_part(tr0 + q, cc, 0, tile_bytes, dst);
                        } else {
                            read_tile_part(tr0 + q, cc, half_bytes, half_bytes, dst);
                            if (q * tile_dim + face_dim < static_cast<uint32_t>(W)) {
                                read_tile_part(tr0 + q + 1, cc, 0, half_bytes, dst + half_bytes);
                            }
                        }
                    }
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                tiles.push_back(slot_entries);
            }
        }
#endif  // VREUSE
#else
        DataflowBuffer rm(dfb::cb_rm_rows);
        constexpr uint32_t lookahead = get_arg(args::v_lookahead);
        // V rows output blocks [0, x] reach (the compute kernel's schedule is the same function).
        auto rows_upto = [&](uint32_t x) __attribute__((always_inline)) -> uint32_t {
            const uint32_t end = (x + 1) * Pb < neo_positions ? (x + 1) * Pb : neo_positions;
            const uint32_t rows = (v_j0 + end - 1) / W_out + 1;
            return rows < v_rows ? rows : v_rows;
        };
        uint32_t elem_base[kw];  // NoC address of each horizontal element's first entry in the open block
        uint32_t v_pushed = 0, v_ready = 0;
        rm_l1 = rm.get_read_ptr() - unc;  // the front never moves before the last gather
        for (uint32_t blk = 0; blk < rounds; ++blk) {
            // The operands of the V rows the NEO computes before folding this block (lookahead blocks ahead) ...
            for (const uint32_t ahead = rows_upto(blk + lookahead); v_pushed < ahead; ++v_pushed) {
                push_vrow(v_pushed);
            }
            // ... and the V rows this block gathers from.
            const uint32_t need = rows_upto(blk);
            if (v_ready < need) {
                v_ready = need;
                rm.wait_front(v_ready * slots * ct);
            }
            // The V-row reads above overwrote the latched read state: this node, a stick piece.
            noc.set_async_read_state<NocOptions::TXN_ID, entry_stick>(band, piece, {.offset_bytes = 0}, user_txn);
            latched = false;
            const uint32_t blk_first = neo_first + blk * Pb;
            const uint32_t blk_end = blk_first + Pb < neo_end ? blk_first + Pb : neo_end;
            for (int32_t b = kw - 1; b >= 0; --b) {
                open_element();
                elem_base[b] = entry_ptr - unc;
                const int32_t bofs = b * dw;
                const bool from_entry = shift_reads && b + sw < kw;
                for (uint32_t e = 0; e < bt; ++e) {
                    entry = CoreLocalMem<uint8_t>(uintptr_t{entry_ptr});
                    entry_addr = entry_ptr;
                    entry_ptr += ring_stride;
                    const uint32_t q_begin = blk_first + e * g;
                    const uint32_t q_end = q_begin + g < blk_end ? q_begin + g : blk_end;
                    if (q_begin >= q_end) {
                        continue;
                    }
                    uint32_t n, i, j;
                    decompose(p_start + q_begin, n, i, j);
                    uint32_t dst = 0;
                    uint32_t remaining = q_end - q_begin;
                    while (remaining != 0) {
                        uint32_t seg = W_out - j;
                        seg = seg < remaining ? seg : remaining;
                        remaining -= seg;
                        const uint32_t vrow = rm_l1 + ((n * H_out + i) - row0) * slots * rm_block_stride;
                        int32_t s0 = static_cast<int32_t>(j) * sw - left;
                        const uint32_t first_stick = from_entry ? 1 : seg;
                        for (uint32_t u = 0; u < first_stick; ++u, s0 += sw, dst += entry_stick) {
                            int32_t ss = s0 + bofs;
                            if (ss < 0) {
                                ss = s0 + ((-s0 + dw - 1) / dw) * dw;
                            } else if (ss > W - 1) {
                                ss = s0 + ((W - 1 - s0) / dw) * dw;
                            }
                            const uint32_t col = static_cast<uint32_t>(ss);
                            read_sized(vrow + (col / tile_dim) * rm_block_stride + (col % tile_dim) * rm_row_bytes, piece,
                                       dst);
                        }
                        if (from_entry && seg > 1) {  // element b + sw's sticks of positions [u0, u0 + seg - 1)
                            read_sized(elem_base[b + sw] + e * ring_stride + dst - entry_stick, (seg - 1) * entry_stick,
                                       dst);
                            dst += (seg - 1) * entry_stick;
                        }
                        j = 0;
                        if (++i == H_out) {
                            i = 0;
                            ++n;
                        }
                    }
                }
                close_element();
            }
        }
        if (v_rows != 0) {  // every gather has landed (close_element's barrier)
            rm.pop_front(v_rows * slots * ct);
        }
#endif  // VIP
    }
#endif
    const uint32_t num_chunks = vfirst || band_blocks == 0 ? 0 : (rounds + band_blocks - 1) / band_blocks;
    for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
        const uint32_t b0 = chunk * band_blocks;
        const uint32_t b1 = b0 + band_blocks < rounds ? b0 + band_blocks : rounds;
        const uint32_t q_lo = neo_first + b0 * Pb;
        const uint32_t q_hi_raw = neo_first + b1 * Pb;
        const uint32_t q_hi = q_hi_raw < neo_end ? q_hi_raw : neo_end;
        Box box = cluster_box;
#ifdef UNTILIZE
        if (untilize_rows != 0) {
            // The NEO's box tile-rows into cb_input_tiles (whole tiles), then its untilized rows from cb_rm_rows.
            uint32_t tr_lo = 0, tr_hi = 0;  // an empty NEO: tile-row 0, untilized and never read
            if (q_lo < q_hi) {
                box = box_of(p_start + q_lo, p_start + q_hi - 1);
                tr_lo = box.page_lo;
                tr_hi = matrix_row(box.r_hi * W + box.c_hi) / tile_dim;
            }
            DataflowBuffer tiles(dfb::cb_input_tiles);
            const uint32_t tiles_stride = tiles.get_stride_size();
            constexpr uint32_t tile_bytes_in = tile_dim * tile_dim * elem;
            for (uint32_t u = 0; u < untilize_rows; ++u) {
                const uint32_t tr = tr_lo + u <= tr_hi ? tr_lo + u : tr_hi;
                tiles.reserve_back(ct_core);
                uint32_t dst = tiles.get_write_ptr() - (band_unc - band_l1);  // a NoC destination: the cached address
                for (uint32_t c = 0; c < ct_core; ++c, dst += tiles_stride) {
                    const CoreLocalMem<uint8_t> to(uintptr_t{dst});
                    if (tr >= res_lo && tr < res_hi) {
                        noc.async_read<NocOptions::TXN_ID>(
                            local_l1, to, tile_bytes_in, {.offset_bytes = res_l1 + ((tr - res_lo) * ct_core + c) * res_stride},
                            {.offset_bytes = 0}, user_txn);
                    } else {
                        noc.async_read<NocOptions::TXN_ID>(
                            acc_in, to, tile_bytes_in, {.page_id = tr * in_page_cols + in_col_off + c},
                            {.offset_bytes = 0}, user_txn);
                    }
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
                tiles.push_back(ct_core);
            }
            DataflowBuffer rm(dfb::cb_rm_rows);
            rm.wait_front(untilize_rows * ct_core);
            rm_l1 = rm.get_read_ptr() - (band_unc - band_l1);
            box.page_lo = tr_lo;
        } else
#endif
        if (!shared_band && q_lo < q_hi) {
            box = box_of(p_start + q_lo, p_start + q_hi - 1);
            if (in_batch != 0) {
                // The open batch's reads may still be reading the band slot the stage-in overwrites.
                noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            }
            wait_stage();  // the previous chunk's stage-in, if no element of it needed the band
            stage_band(box);
        }
        for (uint32_t blk = b0; blk < b1; ++blk) {
            const uint32_t blk_first = neo_first + blk * Pb;
            const uint32_t blk_end_raw = blk_first + Pb;
            const uint32_t blk_end = blk_end_raw < neo_end ? blk_end_raw : neo_end;
            for (uint32_t cblk = 0; cblk < ncb; ++cblk) {
                const uint32_t c0 = cblk * Cb;
                const uint32_t cw = cblk + 1 == ncb ? Cb_last : Cb;
                // Latch the gather's source node (this core) and piece size; stage_band's stateless reads above
                // overwrote both. separable_fold: a piece is the block's part of a pooled row.
                if constexpr (separable) {
                    if (blk_first < blk_end) {
                        noc.set_async_read_state<NocOptions::TXN_ID, tile_bytes>(
                            band, (blk_end - blk_first) * entry_stick, {.offset_bytes = 0}, user_txn);
                    }
                } else {
                    noc.set_async_read_state<NocOptions::TXN_ID, entry_stick>(
                        band,
                        untilize_band ? ((cw + face_dim - 1) / face_dim) * face_row_bytes
                        : tiled       ? face_row_bytes
                                      : cw * elem,
                        {.offset_bytes = slot_base}, user_txn);
                }
                // RM row bases of this chunk's box and channel block (gather_entry).
                const uint32_t band_row_bytes = (box.c_hi - box.c_lo + 1) * band_page_bytes;
                const uint32_t res_org = res_l1 + c0 * elem - res_lo * res_stride;
                const uint32_t band_org =
                    band_l1 + c0 * elem - box.r_lo * band_row_bytes - box.c_lo * band_page_bytes;
                if constexpr (fast_gather) {
                    // The block's output-row segments, once.
                    Seg segs[seg_cap];
                    uint32_t nseg = 0;
                    for (uint32_t e = 0; e < bt; ++e) {
                        const uint32_t q_begin = blk_first + e * g;
                        const uint32_t q_end = q_begin + g < blk_end ? q_begin + g : blk_end;
                        if (q_begin >= q_end) {
                            break;
                        }
                        uint32_t n, i, j;
                        decompose(p_start + q_begin, n, i, j);
                        uint32_t dst = e * ring_stride;
                        for (uint32_t remaining = q_end - q_begin; remaining != 0;) {
                            const uint32_t seg = W_out - j < remaining ? W_out - j : remaining;
                            segs[nseg++] = {n * static_cast<uint32_t>(H), static_cast<int32_t>(i) * sh - top,
                                            static_cast<int32_t>(j) * sw - left, seg, dst};
                            remaining -= seg;
                            dst += seg * entry_stick;
                            j = 0;
                            if (++i == H_out) {
                                i = 0;
                                ++n;
                            }
                        }
                    }
                    // Taken where both sources' page stride is the entry stick and every window row of every segment
                    // lies wholly in the resident shard or wholly in the band.
                    auto seg_row = [&](const Seg& sg, int32_t a) __attribute__((always_inline)) -> uint32_t {
                        const int32_t r0 = sg.r0;
                        int32_t rr = r0 + a * dh;
                        if (rr < 0) {
                            rr = r0 + ((-r0 + dh - 1) / dh) * dh;
                        } else if (rr > H - 1) {
                            rr = r0 + ((H - 1 - r0) / dh) * dh;
                        }
                        return sg.nH + static_cast<uint32_t>(rr);
                    };
                    bool fast = band_page_bytes == entry_stick && (res_pages == 0 || res_stride == entry_stick);
                    uint32_t early = 0;  // halo overlap: the window rows whose every segment row is resident
                    for (int32_t a = 0; (fast_only || fast) && a < kh; ++a) {
                        bool all_res = true;
                        for (uint32_t sx = 0; sx < nseg; ++sx) {
                            const uint32_t row_f = seg_row(segs[sx], a) * W;
                            const bool res = row_f >= res_lo && row_f + W <= res_hi;
                            const bool out = row_f + W <= res_lo || row_f >= res_hi;
                            if constexpr (!fast_only) {
                                fast = fast && (res || out);
                            }
                            all_res = all_res && res;
                        }
                        if constexpr (overlap) {
                            early |= (all_res && stage_pending ? 1u : 0u) << a;
                        }
                    }
                    if (fast_only || fast) {
                        constexpr uint32_t P = entry_stick;
                        const uint32_t stick = cw * elem;
                        uint32_t rowbase[seg_cap];
                        for (uint32_t pass = overlap ? 0 : 1; pass < 2; ++pass) {
                            if (pass == 1) {
                                wait_stage();  // halo overlap: before the first window row that reads the band
                            }
                            for (int32_t a = 0; a < kh; ++a) {
                                if (overlap && (((early >> a) & 1u) != 0) != (pass == 0)) {
                                    continue;
                                }
                                for (uint32_t sx = 0; sx < nseg; ++sx) {
                                    const uint32_t row = seg_row(segs[sx], a);
                                    const uint32_t row_f = row * W;
                                    rowbase[sx] = row_f >= res_lo && row_f < res_hi ? res_org + row_f * P
                                                                                   : band_org + row * band_row_bytes;
                                }
                                for (int32_t bofs = 0; bofs < kw * dw; bofs += dw) {
                                    open_element();
                                    entry = CoreLocalMem<uint8_t>(uintptr_t{entry_ptr});
                                    entry_ptr += bt * ring_stride;
                                    for (uint32_t sx = 0; sx < nseg; ++sx) {
                                        const Seg& sg = segs[sx];
                                        const uint32_t base = rowbase[sx];
                                        const int32_t sc = sg.s0 + bofs;  // the element's column at the first position
                                        const uint32_t len = sg.len;
                                        uint32_t nl = 0;
                                        if (sc < 0) {
                                            nl = static_cast<uint32_t>(-sc) < len ? static_cast<uint32_t>(-sc) : len;
                                        }
                                        const int32_t over = sc + static_cast<int32_t>(len) - W;
                                        uint32_t nr = 0;
                                        if (over > 0) {
                                            nr = static_cast<uint32_t>(over) < len - nl ? static_cast<uint32_t>(over)
                                                                                        : len - nl;
                                        }
                                        const uint32_t m = len - nl - nr;
                                        uint32_t dst = sg.dst;
                                        for (uint32_t u = 0; u < nl; ++u, dst += P) {  // the window's first column inside
                                            const int32_t w0 = sg.s0 + static_cast<int32_t>(u);
                                            const int32_t ss = dw == 1 ? 0 : w0 + ((-w0 + dw - 1) / dw) * dw;
                                            read_sized(base + static_cast<uint32_t>(ss) * P, stick, dst);
                                        }
                                        if (m != 0) {
                                            read_sized(base + static_cast<uint32_t>(sc + static_cast<int32_t>(nl)) * P,
                                                       (m - 1) * P + stick, dst);
                                            dst += m * P;
                                        }
                                        for (uint32_t u = len - nr; u < len; ++u, dst += P) {  // its last column inside
                                            const int32_t w0 = sg.s0 + static_cast<int32_t>(u);
                                            const int32_t ss = dw == 1 ? W - 1 : w0 + ((W - 1 - w0) / dw) * dw;
                                            read_sized(base + static_cast<uint32_t>(ss) * P, stick, dst);
                                        }
                                    }
                                    close_element();
                                }
                            }
                        }
                        continue;  // the next channel block
                    }
                }
                // Halo overlap, while the stage-in is in flight: the window rows rotated by k0 elements so that the
                // rows that read only the core's own shard come first (a halo above the shard reads the first rows),
                // and the stage-in waited for before the first row that reads the band. Otherwise the window in order.
                uint32_t k0 = 0, wait_at = K;
                if constexpr (overlap) {
                    if (stage_pending) {
                        const uint32_t early = resident_rows(blk_first, blk_end);
                        uint32_t rot = 0;  // leading window rows that read the band
                        while (rot < static_cast<uint32_t>(kh) && !((early >> rot) & 1)) {
                            ++rot;
                        }
                        rot = rot == static_cast<uint32_t>(kh) ? 0 : rot;
                        uint32_t run = 0;  // resident rows from row rot on
                        while (run < static_cast<uint32_t>(kh) && ((early >> ((rot + run) % kh)) & 1)) {
                            ++run;
                        }
                        k0 = rot * kw;
                        wait_at = run * kw;
                    }
                }
                for (uint32_t idx = 0; idx < K; ++idx) {
                    uint32_t k = idx;  // window element k (row k / kw, column k % kw)
                    if constexpr (overlap) {
                        if (idx == wait_at) {
                            wait_stage();
                        }
                        k = idx + k0 < K ? idx + k0 : idx + k0 - K;
                    }
                    const int32_t a = static_cast<int32_t>(separable ? k : k / kw);
                    const int32_t bofs = static_cast<int32_t>(k % kw) * dw;
                    open_element();
                    for (uint32_t e = 0; e < bt; ++e) {
                        entry = CoreLocalMem<uint8_t>(uintptr_t{entry_ptr});
                        entry_addr = entry_ptr;
                        entry_ptr += ring_stride;
                        const uint32_t q_begin = blk_first + e * g;
                        const uint32_t q_end = q_begin + g < blk_end ? q_begin + g : blk_end;
                        if constexpr (separable) {
                            // Window row a of the block's output row, clamped in window space: its pooled row.
                            if (q_begin < q_end) {
                                uint32_t n, i, j;
                                decompose(p_start + q_begin, n, i, j);
                                const int32_t r0 = static_cast<int32_t>(i) * sh - top;
                                int32_t rr = r0 + a * dh;
                                if (rr < 0) {
                                    rr = r0 + ((-r0 + dh - 1) / dh) * dh;
                                } else if (rr > H - 1) {
                                    rr = r0 + ((H - 1 - r0) / dh) * dh;
                                }
                                const uint32_t hr = n * H + static_cast<uint32_t>(rr) - box.r_lo;
                                read_row(hband_l1 + hr * tile_bytes, entry, (q_end - q_begin) * entry_stick);
                            }
                        } else if (q_begin < q_end) {
                            gather_entry(q_begin, q_end, a, bofs, c0, cw, box, res_org, band_org, band_row_bytes);
                        }
                    }
                    close_element();
                }
            }
        }
#ifdef UNTILIZE
        if (untilize_rows != 0) {  // every gather of the chunk has landed (close_element's barrier)
            DataflowBuffer rm(dfb::cb_rm_rows);
            rm.pop_front(untilize_rows * ct_core);
        }
#endif
    }
    wait_stage();
    // Every transfer carried the user id: the hart's tag register is already handed back. Kept explicit so a
    // later edit that adds an implicit-sync transfer cannot leave a ring's id behind.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
