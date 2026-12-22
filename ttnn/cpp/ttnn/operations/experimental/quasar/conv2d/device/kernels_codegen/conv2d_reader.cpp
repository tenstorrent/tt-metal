// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d gather reader: gathers the input windows of the cluster's output tile-rows into the ring cb_window_rows, the
// entries NEO t's units tilize or unpack. (A plan whose window is unpacked in place, the host's Plan::window_in_place,
// gathers nothing: its program has no gather reader.)
//
// Transaction ids. The gather's transfers leave user transaction id 0 to the weight reader: a cluster counts an id's
// outstanding transfers over all of its DM cores, so on one shared id the weight reader's barriers would wait for the
// gather's stream and the gather's for the weight's reads. With two entries in flight every thread takes its own ids
// (1 + t, and 5 + t for its second entry; thread 3's second id is 0); with one, the four threads share id 1 (their
// reads stay in step), except on the lean path below.
//
// Two entries in flight a thread, only with three ring slots a thread or more: entry e+1 is reserved (reserve_back(2):
// room for both) and its reads and zeros issued into the thread's next STRIDED slot (+ C entries, wrapping after
// window_depth_blocks; addressed through the ring's endpoint at its offset from the write pointer) before entry e is
// waited for on its id and pushed. TAPS with spans: while entry e+1 is gathered tap by tap, entry e is pushed as soon
// as its reads have landed (retire_landed).
//
// A height-sharded input is staged into the cluster's band like BAND's (CONV2D_BAND_SHARD: thread t reads a contiguous
// share of the band, one NoC read per shard piece), so the gather's reads of every stick (nine with a 3x3 window) are
// loopback reads in the cluster's own L1 instead of remote reads from shards far from the cluster. A remote gather is
// bound by the NoC's routes, not by latency: more entries in flight do not help it, the band does.
//
// The lean read path (`lean` below; the host's define CONV2D_LEAN builds it into the kernels of the gathers that issue
// small reads, and into those alone). A small gather read costs what the hart does to issue it, not its bytes: the
// cluster's NoC interface lands small loopback reads faster than noc.async_read<TXN_ID> issues them (eight
// command-buffer writes, the id's outstanding count polled, both endpoints resolved, for every read). Three things
// differ in a lean gather:
//   - the stateful read path of the API. What does not change between reads (the source node, the length, the
//     transaction id) is written once by noc.set_async_read_state<TXN_ID, one-packet> (again when one of them changes:
//     prep_read), and a read is noc.async_read_with_state<DEFAULT, one-packet> from a precomposed NoC address to the
//     open entry's own L1 address (PrecomposedUnicastEndpoint -> CoreLocalMem at address 0: neither endpoint is
//     resolved per read): source address, destination address, issue. (The tagged form async_read_with_state<TXN_ID>
//     polls a status register per read, which costs more than the plain read.) The reads carry the user id all the
//     same: the tag register is sticky and the state call wrote the entry's id into it.
//   - the DENSE walk hoisted (issue_rows): inside an output row the windows whose taps all lie in the image are issued
//     window row by window row, the source address advancing by one position's sticks and the destination by one dense
//     row from one read to the next. Positions at the image's edge, a slot's first lap with a K tail and runs that
//     leave a shard go position by position (dense_position).
//   - a thread issues far faster than its reads land, so it keeps at most gather_inflight of them in flight (the
//     host's share of what the engaged clusters may have queued: the simulator stops past 16,384 NoC commands waiting
//     at their endpoints) and, with one entry in flight, reads and waits on its own id (1 + t): its barrier waits for
//     its own reads while the other threads' keep the NoC interface busy, where a barrier on the shared id would wait
//     for theirs too.
// The other gathers do not compile any of it, not even as unused locals: a call of one or two units a NEO is sensitive
// to any change of its reads' timing against the weight wave. Which gathers are lean is the rule at `lean` below.
//
// No kernel-library helper gathers row-major sticks from scattered input pages into a ring entry at per-stick
// offsets: raw Device-2.0 NoC + DFB API, as the Quasar example reader (explicit sync) does.
//
// Reader thread t of R (R == C) feeds NEO t only: on the STRIDED ring cb_window_rows its k-th push lands with
// NEO t. Per unit (NEO t's unit of each round of this cluster: tile-rows (round*C + t)*M_b + i), per tile-row and
// per tap (a, b) of the window, tap-major as the prepared weight's rows are, it fills ONE ring entry: the 32 output
// positions of the tile-row, each the C_in channels of input position
//     (n, oi*sh - pt + a*dh, oj*sw - pl + b*dw)
// at byte offset q * C_in * elem in the entry (q: the position's place in the tile-row). The entry is 32 sticks x
// C_in, row-major: exactly the row-major bytes of the C_in/32 tiles the NEO tilizes it into.
//
// The positions of one output row inside the image are a run of input sticks stride_w apart. A run is cut at a
// shard boundary (in_shard_rows), at the image's edge and at an output row's end; each piece inside one shard
// takes ONE accessor lookup (page = stick index; a shard holds consecutive pages page_pitch apart). A contiguous
// piece (stride 1, pages back to back) is ONE NoC read; any other piece (a window with a stride of 2, for instance) is
// one read per stick from the piece's precomposed NoC address, base + k*stride_w*page_pitch.
// Positions in the padding, and positions past the last output position M (the last tile-row), are zeroed in
// place in the entry (async_write_zeros: an iDMA zero, no NoC transfer, no CPU store loop), adjacent ones in one
// zero.
//
// DENSE (C_in not a multiple of 32; entry_tiles == K_t, one entry a tile-row): the entry is the tile-row's dense
// im2col block, 32 rows of K_t*32 values, row q holding position q's window taps back to back, value
// (a*kW + b)*C_in + c (the prepared weight's row order), then zeros up to K_t*32. Per position and window row a, the
// in-image taps b are a run of input sticks dil_w apart landing contiguously in the row: one read_run each (ONE NoC
// read when dil_w = 1 and the pages are back to back). Taps in the padding are zeroed in place, adjacent zeros in one.
// The K tail of every row (values K..K_t*32) is written by nothing but its zero: this thread's ring slots repeat every
// window_depth_blocks pushes (STRIDED: its k-th entry is slot t + k*C of window_depth_blocks*C) and the tilize only
// reads them (DataflowBuffer.md, STRIDED: thread t owns slots t, t+N, ...), so the tails are zeroed on a slot's first
// lap only.
//
// TAPS (CONV2D_TAPS; C_in a multiple of 16 that is not a multiple of 32; row_entries == 1): ONE entry a tile-row,
// tap-major: tap (a, b)'s block, filled exactly as a tap's entry above (32 sticks back to back at the STICK's pitch,
// C_in values: a run of adjacent positions is still ONE NoC read), at byte (a*kW + b) * 32 * C_in * elem of the entry,
// the blocks back to back. So a tile-row costs one reserve, one barrier and one push for its kH*kW runs (with an entry
// a tap, the reserve, barrier and push of every tap bound a gather of many small taps, such as a stem folded to a 4x4
// window on 16 channels). The fused unit unpacks the entry with the stick as its row pitch, so tile row r of a tap's
// last tile column reads the first ceil32(C_in) - C_in values of what follows stick r in the entry behind stick r's
// own (they meet zero rows of the prepared weight): the next stick, the next tap's first stick, and behind the last
// tap's last stick that many values which nothing writes. Those are zeroed on a ring slot's first lap, as DENSE's K
// tails are, so that they are finite (stored by the hart itself: 16 values).
//
// TAPS with spans (CONV2D_SPANS, with CONV2D_TAPS; conv2d_taps_spans.hpp): a unit whose tile-rows are each 32
// consecutive positions of one output row is not gathered at all: its NEO unpacks the spans of its window rows where
// they lie in the cluster's band. The band is the ring cb_band, laid out by thread (a round of it is one row of each
// thread's input rows, band_row_sticks sticks from one row to the next), which the writer hart reserves and pushes
// (conv2d_writer.cpp) and whose L1 address it leaves in the word band_base: this kernel's threads stage the band
// there, each the rows of its own run, before they gather, and read their rows from there. This kernel gathers the
// other units, in the run's order: a tile-row that crosses to the next output row, or holds the output's last
// positions, as TAPS gathers it; a tile-row in one output row as shared runs: for each window row, one run of sticks
// for the taps of even b and one for those of odd b, back to back up to the end of the taps' blocks, which the fused
// unit unpacks each tap's K tiles from.
//
// A NEO with no unit in the last round recomputes the round's first unit; the writer stores it again (identical
// bytes). Inside a unit, a tile-row past the last one (M_b > 1 only) repeats the last tile-row.
// TAPS with spans deals the cluster's tile-rows in runs instead: thread t gathers the units of its run
// (conv2d_spans::Run: pairs of the run's tile-rows by kind) that are not read as spans, as many as the cluster's
// tile-rows give it.
//
// Rotated rounds: a 1x1 gather straight from the source on a plan of several N groups and several rounds a group
// (Plan::rounds_rotated, CONV2D_ROT) takes the cluster's rounds in a rotated order, round_rot first (the host spreads
// the first rounds over the group's clusters, so that every slot reads all of the group's shards evenly; the writer
// stores by the same order), and there a padded slot gathers nothing (CONV2D_PAD_SKIP: its entries are pushed as the
// slots hold them; its products land in the output's padding and are never stored).
//
// Explicit sync (the host lists cb_window_rows in disable_dfb_implicit_sync_for): one reserve, the entry's reads
// and zeros, one barrier, one push per entry. Every NoC read carries a user transaction id (above), and the tag
// register is handed back holding id 0 at the end.

#include <cstdint>

#ifdef CONV2D_LEAN
#include "api/core_local_mem.h"
#endif
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#ifdef CONV2D_WINDOW_BLOCK
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_cell_runs.hpp"
#endif
#ifdef CONV2D_BAND
#include "api/scratchpad.h"
#include "api/semaphore.h"
#endif
#ifdef CONV2D_UNBAND
#include "api/core_local_mem.h"
#include "api/semaphore.h"
#endif
#ifdef CONV2D_SPANS
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_taps_spans.hpp"
#if !defined(CONV2D_TAPS) || defined(CONV2D_ROT)
#error "CONV2D_SPANS: a TAPS gather that takes its rounds in order"
#endif
#endif

void kernel_main() {
    // --- thread plan ---
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
#ifndef CONV2D_WINDOW_BLOCK
    static_assert(R == C, "reader thread t gathers for NEO t");
#endif
    // --- block knobs ---
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    constexpr uint32_t m_tiles = get_arg(args::m_tiles);
    // --- the window ---
    constexpr uint32_t kernel_w = get_arg(args::kernel_w);
    constexpr uint32_t taps = get_arg(args::taps);
    constexpr uint32_t kernel_h = taps / kernel_w;
    constexpr uint32_t row_entries = get_arg(args::row_entries);  // entries a tile-row: taps, or 1 (DENSE)
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);  // an entry's width in tiles: C_in_t, or K_t
    constexpr uint32_t batch = get_arg(args::batch);
    constexpr int32_t in_h = get_arg(args::in_h);
    constexpr int32_t in_w = get_arg(args::in_w);
    // Sticks from one input image row to the next in the source: W, or for an [N, H, W, C] TILE input ceil32(W).
    constexpr uint32_t in_w_stride = get_arg(args::in_w_stride);
    constexpr uint32_t in_c = get_arg(args::in_c);
    constexpr uint32_t elem_bytes = get_arg(args::elem_bytes);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t out_w = get_arg(args::out_w);
    constexpr int32_t stride_h = get_arg(args::stride_h);
    constexpr int32_t stride_w = get_arg(args::stride_w);
    constexpr int32_t pad_top = get_arg(args::pad_top);
    constexpr int32_t pad_left = get_arg(args::pad_left);
    constexpr int32_t dil_h = get_arg(args::dil_h);
    constexpr int32_t dil_w = get_arg(args::dil_w);
    constexpr uint32_t in_shard_rows = get_arg(args::in_shard_rows);
    constexpr uint32_t stick_bytes = in_c * elem_bytes;
    constexpr uint32_t positions = batch * out_h * out_w;  // M
    constexpr uint32_t TILE_ROWS = 32;
#ifdef CONV2D_TAPS
    // TAPS: one entry a tile-row, the taps' blocks of 32 sticks back to back (the host's Geometry::taps_regime).
    constexpr bool dense = false;
    constexpr uint32_t tap_block_bytes = TILE_ROWS * stick_bytes;
    // The values behind the last tap's last stick that the unpack of the entry's last row reads
    // (Geometry::entry_slack_bytes): up to the next whole tile of channels.
    constexpr uint32_t taps_slack_bytes = ((in_c + TILE_ROWS - 1) / TILE_ROWS * TILE_ROWS - in_c) * elem_bytes;
    static_assert(
        in_c % 16 == 0 && in_c % TILE_ROWS != 0 && row_entries == 1 &&
            entry_tiles * TILE_ROWS * TILE_ROWS * elem_bytes >= taps * tap_block_bytes + taps_slack_bytes,
        "TAPS: C_in a multiple of 16 that is not one of 32, an entry a tile-row's taps and their slack");
    static_assert(
        taps_slack_bytes % sizeof(uint64_t) == 0 && tap_block_bytes % sizeof(uint64_t) == 0,
        "TAPS: the slack is stored in 8-byte words");
    // No window reads a padded position: no padding before the image, and the last window ends inside it.
    constexpr bool taps_pad_free =
        pad_top == 0 && pad_left == 0 &&
        (static_cast<int32_t>(out_h) - 1) * stride_h + (static_cast<int32_t>(kernel_h) - 1) * dil_h < in_h &&
        (static_cast<int32_t>(out_w) - 1) * stride_w + (static_cast<int32_t>(kernel_w) - 1) * dil_w < in_w;
#ifdef CONV2D_SPANS
    // Spans (the host's Geometry::spans_regime).
    static_assert(
        conv2d_spans::window_rows_are_tiles(kernel_w, in_c) && taps_pad_free && stride_w == 1 && dil_w == 1 &&
            get_arg(args::page_pitch) == stick_bytes,
        "spans: a window row of whole K tiles that reads consecutive sticks, back to back in the source, of the image");
    static_assert(
        conv2d_spans::shared_run_sticks(kernel_w, 0) * stick_bytes <= NOC_MAX_BURST_SIZE &&
            conv2d_spans::shared_row_sticks(kernel_w) <= kernel_w * TILE_ROWS,
        "spans: a shared run is one packet, and a window row's runs fit its taps' blocks");
    // The band's rows: band_row_sticks sticks from one input row to the next (the host's Geometry::band_row_sticks).
    constexpr uint32_t band_row_sticks = get_arg(args::band_row_sticks);
    static_assert(band_row_sticks >= static_cast<uint32_t>(in_w), "spans: a band row holds an input row");
#endif
#else
    // DENSE: one entry a tile-row, rows of entry_tiles*32 values (the host's Geometry::dense: C_in % 32 != 0).
    constexpr bool dense = in_c % TILE_ROWS != 0;
    static_assert(
        dense ? row_entries == 1 : (row_entries == taps && entry_tiles * TILE_ROWS == in_c),
        "an entry is a tap block of C_in_t tiles, or with DENSE a tile-row's whole window");
#endif
    constexpr uint32_t dense_row_bytes = entry_tiles * TILE_ROWS * elem_bytes;    // DENSE: one window row, K padded
    constexpr uint32_t window_bytes = taps * stick_bytes;                         // DENSE: its K real values
    constexpr uint32_t window_depth_blocks = get_arg(args::window_depth_blocks);  // this thread's ring slots
    // DENSE, TAPS: entries this thread has pushed (a slot's first lap: pushed < window_depth_blocks)
    uint32_t pushed = 0;
    // Consecutive sticks are back to back in a shard only when the buffer's aligned page is the stick itself
    // (the host compares the input's aligned page size with the stick: no alignment literal here).
    constexpr uint32_t page_pitch = get_arg(args::page_pitch);  // the input's aligned page: sticks' pitch in a shard
    constexpr bool coalesce = page_pitch == stick_bytes;

    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t round_start = get_arg(args::round_start);
    const uint32_t band_first = get_arg(args::band_first);  // BAND: the cluster's first input stick
    const uint32_t band_sticks = get_arg(args::band_sticks);
    const uint32_t t = get_my_thread_id();

    DataflowBuffer win(dfb::cb_window_rows);
    Noc noc;
    const auto acc_in = TensorAccessor(tensor::input);
    constexpr NocOptVals user_txn = {.trid = 0};

    // Entries in flight per thread: two where the thread has three ring slots or more (with two slots, both in flight
    // would leave the NEO none to tilize from while the next is gathered); each thread on its own user ids.
    constexpr uint32_t depth = window_depth_blocks >= 3 ? 2 : 1;
    uint32_t ids[2];
    ids[0] = 1 + t;                   // 1..4
    ids[1] = t + 5 <= 7 ? t + 5 : 0;  // 5..7, then 0 (user ids are 0..7)
    // One entry in flight: the gather threads share ONE compile-time user id, 1: not the weight reader's (id 0), so
    // WMC's barrier on its share reads does not wait for the gather's stream, and one id for the four threads keeps
    // their reads in step (on an id each, a gather of one read a large stick from DRAM is slower).
    constexpr NocOptVals gather_txn = {.trid = 1};
    // The gathers on the stateful read path (`lean`): a DENSE one (kernel_h reads a position), and one whose stick is
    // small, by its source:
    //   - from the cluster's own band, a stick under lean_band_stick, whether the gather issues one read a stick (a
    //     stride on whole channel tiles) or one read a run of adjacent sticks (one stateful read a run of at most 32
    //     sticks: one packet). With larger sticks the NoC interface, not the hart, bounds four threads.
    //   - straight from the input's shards, one read a stick (per_stick: a 1x1 window with a stride, for instance)
    //     with a stick under lean_shard_stick. Larger sticks are slower on the lean path there (those reads meet the
    //     weight wave at other clusters' NoC interfaces), and so are the runs of adjacent sticks of a 1x1 window: both
    //     keep the plain reads.
    // The host builds the lean path into exactly these gathers (CONV2D_LEAN, the host's lean_gather: the
    // same rule, checked below); every other gather compiles without it. The lean path's locals and lambdas are not
    // even present, unused, in the other builds: calls of one or two units a NEO shift with their reads' timing
    // against the weight wave.
    constexpr uint32_t lean_band_stick = 2048, lean_shard_stick = 512;
    [[maybe_unused]] constexpr bool per_stick = !(coalesce && stride_w == 1);
#if defined(CONV2D_BAND) || defined(CONV2D_UNBAND)
    constexpr bool lean = dense || stick_bytes < lean_band_stick;
    static_assert(32 * lean_band_stick <= NOC_MAX_BURST_SIZE, "a lean run (at most 32 sticks) is one packet");
#else
    constexpr bool lean = dense || (per_stick && stick_bytes < lean_shard_stick);
#endif
#ifdef CONV2D_LEAN
    static_assert(lean, "CONV2D_LEAN: the host's rule (lean_gather) is not this kernel's");
    // The reads a lean thread keeps in flight on one id (the host's share; at least one position's).
    constexpr uint32_t inflight_arg = get_arg(args::gather_inflight);
    constexpr uint32_t inflight_reads = inflight_arg > kernel_h ? inflight_arg : kernel_h;
    [[maybe_unused]] uint32_t in_flight = 0;  // reads issued on the open entry's id since its last barrier
    // One entry in flight: a lean thread on its own id (1 + t), the others on the shared id.
    constexpr bool shared_id = depth == 1 && !lean;
    if constexpr (shared_id) {
        ids[0] = ids[1] = gather_txn.trid;
    } else if constexpr (depth == 1) {
        ids[1] = ids[0];
    }
    NocOptVals txn = {.trid = ids[0]};  // the open entry's id (two in flight, or the thread's own)
#define CONV2D_TXN (shared_id ? gather_txn : txn)
#else
    static_assert(!lean, "this gather takes the lean read path: the host's rule (lean_gather) is not this kernel's");
    if constexpr (depth == 1) {
        ids[0] = ids[1] = gather_txn.trid;
    }
    NocOptVals txn = {.trid = ids[0]};  // the open entry's id (two in flight)
#define CONV2D_TXN (depth == 1 ? gather_txn : txn)
#endif
#define CONV2D_OFF (depth == 1 ? 0u : entry_off)
    // This thread's ring slots, as raw L1 addresses: the first, then + C entries each, window_depth_blocks of them.
#if defined(ARCH_QUASAR)
    const uint32_t ring_first = win.get_write_ptr() - MEM_L1_UNCACHED_BASE;
#else
    const uint32_t ring_first = win.get_write_ptr();
#endif
#if defined(CONV2D_WINDOW_BLOCK)
    // A block that every NEO sees whole: a thread's slots are window_depth_blocks entries back to back.
    const uint32_t slot_jump = win.get_entry_size();
#else
    const uint32_t slot_jump = C * win.get_entry_size();
#endif
    const uint32_t slot_end = ring_first + window_depth_blocks * slot_jump;
    uint32_t entry_addr = ring_first;  // L1 address of the open entry
    // Every read and zero lands through the ring's own endpoint, at the open entry's offset from the ring's write
    // pointer (the front entry, in flight or open; 32-bit modular, so a second entry that wrapped is a "negative"
    // offset). A CoreLocalMem endpoint at the raw slot address is not used for the plain reads: it is slower on a
    // gather from DRAM with one entry in flight.
    uint32_t entry_off = 0;
    uint32_t prev_addr = ring_first;  // L1 address of the entry in flight before it (depth 2)
    uint32_t inflight = 0;            // entries issued and not pushed, besides the open one (depth 2: 0 or 1)
    uint32_t parity = 0;

#if defined(CONV2D_BAND) && defined(CONV2D_SPANS)
    // The band is the ring cb_band, laid out by thread (conv2d_spans::band_row): row i of the input rows that this
    // thread's run reads is at byte (i * C + t) * band_row_sticks * stick_bytes from the address that the writer hart
    // leaves in band_base before it raises band_ready. The threads stage the band there, each its own rows on its own
    // id, a step of band_push_rounds rounds at a time: a row is read from the input's shards (cut at a shard's end,
    // where the accessor is asked for the next shard's address, and into reads of at most band_read_bytes); when a
    // step's reads have landed the thread raises band_ready, after the threads before it have for this step, so that
    // the count tells the writer hart the steps every thread has in place: it pushes those, and the NEOs unpack
    // their first units while the later rounds land. A thread without rows in a step raises band_ready for it the
    // same way. The band is written and read by NoC transfers only (loopback reads below), so no RISC cache sits on
    // the data path. A stick of the band is named here by where it lies in it: stick `col` of input row `row` is
    // band_stick(row) + col, and read_run reads it band_first sticks before that from the band's start.
    uint32_t spans_band_base = 0;
    const uint32_t band_cluster_rows = conv2d_spans::cluster_tile_rows(round_start, num_rounds, C, M_b, m_tiles);
    constexpr uint32_t band_reach_rows = dil_h * (kernel_h - 1);
    const conv2d_spans::InputRows band_own = conv2d_spans::run_input_rows(
        round_start * C * M_b + t * get_arg(args::neo_tile_rows),
        conv2d_spans::thread_run_rows(t, get_arg(args::neo_tile_rows), band_cluster_rows),
        positions,
        out_h,
        out_w,
        in_h,
        stride_h,
        band_reach_rows);
    const uint32_t band_own_first = band_own.first;
    const uint32_t band_rounds = conv2d_spans::band_rounds(
        round_start * C * M_b,
        band_cluster_rows,
        C,
        get_arg(args::neo_tile_rows),
        positions,
        out_h,
        out_w,
        in_h,
        stride_h,
        band_reach_rows);
    if (band_rounds != 0) {
        Semaphore band_ready(sem::band_ready);
        band_ready.wait_min(1);
        spans_band_base = Scratchpad<uint32_t>(scratch::band_base)[0];
        constexpr uint32_t band_push_rounds = get_arg(args::band_push_rounds);
        constexpr uint32_t band_read_bytes = get_arg(args::band_read_bytes);
        constexpr uint32_t read_sticks = band_read_bytes > stick_bytes ? band_read_bytes / stick_bytes : 1;
        static_assert(band_push_rounds >= 1, "the band is staged in steps of rounds");
        static_assert(band_row_sticks >= in_w, "a band row holds an input row");
        const CoreLocalMem<uint8_t> band_l1(uintptr_t{0});  // a read lands at spans_band_base + its offset
        const NocOptVals st = {.trid = ids[0]};
        // The shard that holds the next stick: its end, and where its stick shard_stick lies.
        uint32_t shard_end = 0, shard_stick = 0;
        uint64_t shard_src = 0;
        uint32_t step = 0;
        for (uint32_t first = 0; first < band_rounds; first += band_push_rounds, ++step) {
            const uint32_t end = first + band_push_rounds < band_own.count ? first + band_push_rounds : band_own.count;
            for (uint32_t i = first; i < end; ++i) {
                uint32_t stick = (band_own.first + i) * in_w_stride;  // the input row's first stick
                uint32_t to = spans_band_base + conv2d_spans::band_row(i, t, C) * band_row_sticks * stick_bytes;
                uint32_t left = in_w;
                while (left != 0) {  // the row's pieces
                    if (stick >= shard_end) {
                        shard_end = (stick / in_shard_rows + 1) * in_shard_rows;
                        shard_stick = stick;
                        shard_src = acc_in.get_noc_addr(stick);
                    }
                    uint32_t here = left < shard_end - stick ? left : shard_end - stick;
                    if (here > read_sticks) {
                        here = read_sticks;
                    }
                    noc.async_read<NocOptions::TXN_ID>(
                        PrecomposedUnicastEndpoint{},
                        band_l1,
                        here * stick_bytes,
                        {.noc_addr = shard_src + (stick - shard_stick) * stick_bytes},
                        {.offset_bytes = to},
                        st);
                    stick += here;
                    to += here * stick_bytes;
                    left -= here;
                }
            }
            // The step has landed: the thread raises band_ready for it, after the threads before it.
            noc.async_read_barrier<NocOptions::TXN_ID>(st);
            band_ready.wait_min(1 + step * R + t);
            band_ready.up(1);
        }
    }
    auto band_stick = [&](uint32_t row) __attribute__((always_inline)) -> uint32_t {
        return band_first + conv2d_spans::band_row(row - band_own_first, t, C) * band_row_sticks;
    };
#elif defined(CONV2D_BAND)
    // stage_band: the cluster's band of input sticks [band_first, band_first + band_sticks), stick s at byte
    // s * page_pitch, staged once by the R gather threads together (thread t every R-th stick: one page read
    // each, the input being interleaved), then released when all R have raised band_ready. The band is written
    // and read by NoC transfers only (loopback reads below), so no RISC cache sits on the data path.
    // The reads go in batches of band_stage_batch sticks a thread on two user transaction ids in turn: a batch is
    // issued, then the batch before it is waited for, so at most two batches a thread are in flight (every cluster
    // stages at once, and the DRAM endpoints queue what is issued).
    constexpr uint32_t band_stage_batch = get_arg(args::band_stage_batch);
    constexpr NocOptVals stage_txn[2] = {{.trid = 0}, {.trid = 1}};
    Scratchpad<uint32_t> band(scratch::band);
#ifdef CONV2D_BAND_SHARD
#ifdef CONV2D_BAND_CHUNK
    // A band staged from a height-sharded input, in short reads. Thread t reads a contiguous share of the band on its
    // own id, every shard piece (consecutive sticks of a shard are back to back) in reads of at most band_read_bytes
    // (the host's kBandReadBytes). The core that holds a piece has one rate to send at, whatever it is asked for, and
    // serves its reads one at a time in the order they arrive: with one long read a shard piece, the cluster whose
    // reads arrive first holds every core it reads from, each at a fraction of what it could send, while the other
    // clusters' reads of those cores wait. Short reads interleave the readers of a core. The host builds this path
    // into the readers of the plans its rule names (Plan::band_chunked; every other reader stages as below).
    // At most band_stage_batch reads of a thread are in flight.
    if (band_sticks != 0) {
        Semaphore band_ready(sem::band_ready);
        const NocOptVals st = {.trid = ids[0]};
        constexpr uint32_t band_read_bytes = get_arg(args::band_read_bytes);
        constexpr uint32_t read_sticks = band_read_bytes > stick_bytes ? band_read_bytes / stick_bytes : 1;
        static_assert(coalesce, "CONV2D_BAND_CHUNK: the sticks of a shard lie back to back (the host's rule)");
        uint32_t issued = 0;
        const uint32_t share = (band_sticks + R - 1) / R;
        uint32_t s = t * share;
        const uint32_t end = s + share < band_sticks ? s + share : band_sticks;
        while (s < end) {
            const uint32_t page = band_first + s;
            const uint32_t shard_end = (page / in_shard_rows + 1) * in_shard_rows;
            uint32_t n = end - s;
            if (n > shard_end - page) {
                n = shard_end - page;
            }
            const uint64_t src = acc_in.get_noc_addr(page);
            for (uint32_t k = 0; k < n; k += read_sticks) {
                const uint32_t c = n - k < read_sticks ? n - k : read_sticks;
                noc.async_read<NocOptions::TXN_ID>(
                    PrecomposedUnicastEndpoint{},
                    band,
                    c * stick_bytes,
                    {.noc_addr = src + k * page_pitch},
                    {.offset_bytes = (s + k) * page_pitch},
                    st);
                if (++issued == band_stage_batch) {
                    noc.async_read_barrier<NocOptions::TXN_ID>(st);
                    issued = 0;
                }
            }
            s += n;
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(st);
        band_ready.up(1);
        band_ready.wait_min(R);
    }
#else
    // A band staged from a height-sharded input: thread t reads a contiguous share of the band, one NoC read per shard
    // piece (consecutive sticks of a shard are back to back), on its own id.
    if (band_sticks != 0) {
        Semaphore band_ready(sem::band_ready);
        const NocOptVals st = {.trid = ids[0]};
        const uint32_t share = (band_sticks + R - 1) / R;
        uint32_t s = t * share;
        const uint32_t end = s + share < band_sticks ? s + share : band_sticks;
        while (s < end) {
            const uint32_t page = band_first + s;
            const uint32_t shard_end = (page / in_shard_rows + 1) * in_shard_rows;
            uint32_t n = end - s;
            if (n > shard_end - page) {
                n = shard_end - page;
            }
            const uint64_t src = acc_in.get_noc_addr(page);
            if (coalesce) {
                noc.async_read<NocOptions::TXN_ID>(
                    PrecomposedUnicastEndpoint{},
                    band,
                    n * stick_bytes,
                    {.noc_addr = src},
                    {.offset_bytes = s * page_pitch},
                    st);
            } else {
                for (uint32_t k = 0; k < n; ++k) {
                    noc.async_read<NocOptions::TXN_ID>(
                        PrecomposedUnicastEndpoint{},
                        band,
                        stick_bytes,
                        {.noc_addr = src + k * page_pitch},
                        {.offset_bytes = (s + k) * page_pitch},
                        st);
                }
            }
            s += n;
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(st);
        band_ready.up(1);
        band_ready.wait_min(R);
    }
#endif
    (void)band_stage_batch;
    (void)stage_txn;
#else
    if (band_sticks != 0) {
        Semaphore band_ready(sem::band_ready);
        uint32_t batch = 0, in_batch = 0;
        for (uint32_t s = t; s < band_sticks; s += R) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_in,
                band,
                stick_bytes,
                {.page_id = band_first + s, .offset_bytes = 0},
                {.offset_bytes = s * page_pitch},
                stage_txn[batch & 1]);
            if (++in_batch == band_stage_batch) {
                if (batch != 0) {
                    noc.async_read_barrier<NocOptions::TXN_ID>(stage_txn[(batch - 1) & 1]);
                }
                ++batch;
                in_batch = 0;
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(stage_txn[0]);
        noc.async_read_barrier<NocOptions::TXN_ID>(stage_txn[1]);
        band_ready.up(1);
        band_ready.wait_min(R);
    }
#endif
#endif
#ifdef CONV2D_UNBAND
    // stage_band, UNBAND (a TILE input): the cluster's band is band_sticks / 32 whole tile-rows of the input from
    // tile-row band_first / 32. Thread t reads tile-rows t, t + R, ... (band_rows of them; past the band's end it
    // repeats the last one) into cb_band_tiles as whole tiles, in_c_tiles reads, one barrier and one push a tile-row;
    // NEO t untilizes them into cb_band_rows, a BLOCKED ring of one block (in_c_tiles tiles: 32 row-major sticks of
    // in_c_tiles*32 channels) a tile-row, block k from NEO k mod C. The ring's slots in order are then the band's
    // rows in order: stick s of the band at byte (s - band_first) * page_pitch from its first slot. Once a thread has
    // its own blocks it raises band_ready; the gather reads the band after all R have (local reads).
    constexpr uint32_t in_c_tiles = get_arg(args::in_c_tiles);
    const uint32_t band_rows_n = get_arg(args::band_rows);  // tile-rows this thread stages (and NEO t untilizes)
    const CoreLocalMem<uint8_t> local_l1(uintptr_t{0});
    uint32_t band_l1 = 0;  // L1 address of the band's first stick (cb_band_rows' first slot)
    DataflowBuffer band_rows(dfb::cb_band_rows);
    if (band_rows_n != 0) {
        DataflowBuffer band_tiles(dfb::cb_band_tiles);
        const uint32_t tile_stride = band_tiles.get_stride_size();
        const uint32_t tile_bytes = band_tiles.get_entry_size();
        const uint32_t tr_first = band_first / TILE_ROWS;
        const uint32_t tr_count = band_sticks / TILE_ROWS;
        for (uint32_t k = 0; k < band_rows_n; ++k) {
            uint32_t tr = t + k * R;
            if (tr >= tr_count) {
                tr = tr_count - 1;
            }
            band_tiles.reserve_back(in_c_tiles);
            for (uint32_t c = 0; c < in_c_tiles; ++c) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc_in,
                    band_tiles,
                    tile_bytes,
                    {.page_id = (tr_first + tr) * in_c_tiles + c, .offset_bytes = 0},
                    {.offset_bytes = c * tile_stride},
                    user_txn);
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            band_tiles.push_back(in_c_tiles);
        }
        band_rows.wait_front(band_rows_n * in_c_tiles);
#if defined(ARCH_QUASAR)
        band_l1 = band_rows.get_read_ptr() - MEM_L1_UNCACHED_BASE - t * in_c_tiles * tile_bytes;
#else
        band_l1 = band_rows.get_read_ptr() - t * in_c_tiles * tile_bytes;
#endif
        Semaphore band_ready(sem::band_ready);
        band_ready.up(1);
        band_ready.wait_min(R);
    }
#endif

#ifdef CONV2D_LEAN
    // --- the lean gather's issue path ---
#if defined(CONV2D_BAND) || defined(CONV2D_UNBAND)
    // The band as a NoC source: this cluster's own L1 (a loopback read).
#if defined(CONV2D_UNBAND)
    const uint32_t band_base = band_l1;
#elif defined(CONV2D_SPANS)
    const uint32_t band_base = spans_band_base;
#else
    const uint32_t band_base = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(band.local_mem()));
#endif
    const uint64_t band_noc = get_noc_addr(my_x[noc.get_noc_id()], my_y[noc.get_noc_id()], band_base, noc.get_noc_id());
#endif
    // What the read command buffer holds between reads: the source node and the length (and the open entry's id).
    [[maybe_unused]] uint32_t st_node = ~0u, st_len = ~0u;
    [[maybe_unused]] const CoreLocalMem<uint8_t> entry_l1(uintptr_t{0});  // a read lands at entry_addr + its offset
    [[maybe_unused]] constexpr uint32_t one_packet =
        NOC_MAX_BURST_SIZE;  // the stateful path with the length in its state
    // Room for `reads` more reads on the open entry's id: past inflight_reads the thread waits for what it has issued.
    [[maybe_unused]] auto bound_reads = [&](uint32_t reads) __attribute__((always_inline)) {
        if (in_flight + reads > inflight_reads && in_flight != 0) {
            noc.async_read_barrier<NocOptions::TXN_ID>(CONV2D_TXN);
            in_flight = 0;
        }
        in_flight += reads;
    };
    // State for reads of `bytes` from the node of NoC address `src`; written when it changes.
    [[maybe_unused]] auto prep_read = [&](uint64_t src, uint32_t bytes) __attribute__((always_inline)) {
        const uint32_t node = static_cast<uint32_t>(src >> NOC_ADDR_COORD_SHIFT);
        if (node != st_node || bytes != st_len) {
            noc.set_async_read_state<NocOptions::TXN_ID, one_packet>(
                PrecomposedUnicastEndpoint{}, bytes, {.noc_addr = src}, CONV2D_TXN);
            st_node = node;
            st_len = bytes;
        }
    };
    // One read of `bytes` from NoC address `src` to byte `to` of the open entry, under the state prep_read left.
    [[maybe_unused]] auto issue_prepped =
        [&](uint64_t src, uint32_t to, uint32_t bytes) __attribute__((always_inline)) {
            noc.async_read_with_state<NocOptions::DEFAULT, one_packet>(
                PrecomposedUnicastEndpoint{}, entry_l1, bytes, {.noc_addr = src}, {.offset_bytes = entry_addr + to});
        };
    [[maybe_unused]] auto issue = [&](uint64_t src, uint32_t to, uint32_t bytes) __attribute__((always_inline)) {
        prep_read(src, bytes);
        issue_prepped(src, to, bytes);
    };

#endif
    // Pending zero range of the open entry, in bytes: adjacent zero ranges become one zero.
    uint32_t zero_first = 0, zero_bytes = 0;
    bool zeroed = false;
    auto flush_zeros = [&]() __attribute__((always_inline)) {
        if (zero_bytes != 0) {
            noc.async_write_zeros(win, zero_bytes, {.offset_bytes = CONV2D_OFF + zero_first});
            zeroed = true;
            zero_bytes = 0;
        }
    };
    auto zero = [&](uint32_t dst, uint32_t bytes) __attribute__((always_inline)) {
        if (bytes == 0) {
            return;
        }
        if (zero_bytes != 0 && zero_first + zero_bytes == dst) {
            zero_bytes += bytes;
        } else {
            flush_zeros();
            zero_first = dst;
            zero_bytes = bytes;
        }
    };
    // The shard piece a read last resolved, per window row a (a window row's reads advance through the input in
    // order, so its piece is reused until the reads leave it): input sticks [lo, hi) of one shard, consecutive pages
    // page_pitch apart from the NoC address `base` of stick lo. One accessor lookup per piece, not per read (a DENSE
    // gather issues one read per position and window row).
    struct Piece {
        uint32_t lo = 1, hi = 0;  // empty
        uint64_t base = 0;
    };
    Piece pieces[kernel_h];
    auto stick_addr = [&](Piece& piece, uint32_t stick) __attribute__((always_inline)) -> uint64_t {
        if (stick < piece.lo || stick >= piece.hi) {
            piece.lo = stick / in_shard_rows * in_shard_rows;
            piece.hi = piece.lo + in_shard_rows;
            piece.base = acc_in.get_noc_addr(piece.lo);
        }
        return piece.base + static_cast<uint64_t>(stick - piece.lo) * page_pitch;
    };
    // `count` sticks stick, stick + step, stick + 2*step, ... of window row a, landing back to back (stick_bytes
    // apart) from byte dst of the entry. Split at shard boundaries; inside one shard piece a contiguous run (step 1,
    // pages back to back) is ONE read, any other run one read per stick, all from the piece's precomposed address.
    auto read_run = [&](uint32_t dst, uint32_t stick, uint32_t count, uint32_t step, uint32_t a) __attribute__((
                        always_inline)) {
        flush_zeros();
#if defined(CONV2D_BAND) || defined(CONV2D_UNBAND)
        // BAND / UNBAND: the run is in the band, one contiguous source: one loopback read for a contiguous run,
        // else one per stick.
#ifdef CONV2D_LEAN
        if constexpr (lean) {
            const uint64_t from = band_noc + (stick - band_first) * page_pitch;
            if (coalesce && step == 1) {
                issue(from, dst, count * stick_bytes);
            } else {
                bound_reads(count);
                prep_read(from, stick_bytes);
                for (uint32_t k = 0; k < count; ++k) {
                    issue_prepped(from + k * step * page_pitch, dst + k * stick_bytes, stick_bytes);
                }
            }
            return;
        }
#endif
#ifdef CONV2D_SPANS
        static_assert(lean, "spans: the band is read on the lean path");
#else
        const uint32_t src = (stick - band_first) * page_pitch;
        auto band_read = [&](uint32_t from, uint32_t to, uint32_t bytes) __attribute__((always_inline)) {
#ifdef CONV2D_UNBAND
            noc.async_read<NocOptions::TXN_ID>(
                local_l1, win, bytes, {.offset_bytes = band_l1 + from}, {.offset_bytes = CONV2D_OFF + to}, CONV2D_TXN);
#else
            noc.async_read<NocOptions::TXN_ID>(
                band, win, bytes, {.offset_bytes = from}, {.offset_bytes = CONV2D_OFF + to}, CONV2D_TXN);
#endif
        };
        if (coalesce && step == 1) {
            band_read(src, dst, count * stick_bytes);
        } else {
            for (uint32_t k = 0; k < count; ++k) {
                band_read(src + k * step * page_pitch, dst + k * stick_bytes, stick_bytes);
            }
        }
#endif
        return;
#endif
        Piece& piece = pieces[a];
        while (count != 0) {
            const uint64_t addr = stick_addr(piece, stick);
            uint32_t n = (piece.hi - stick + step - 1) / step;  // sticks of the run left in this shard
            if (n > count) {
                n = count;
            }
#ifdef CONV2D_LEAN
            if constexpr (lean) {
                if (coalesce && step == 1) {
                    issue(addr, dst, n * stick_bytes);
                } else {
                    bound_reads(n);
                    prep_read(addr, stick_bytes);
                    for (uint32_t k = 0; k < n; ++k) {
                        issue_prepped(addr + k * step * page_pitch, dst + k * stick_bytes, stick_bytes);
                    }
                }
            } else if (coalesce && step == 1) {
#else
            if (coalesce && step == 1) {
#endif
                noc.async_read<NocOptions::TXN_ID>(
                    PrecomposedUnicastEndpoint{},
                    win,
                    n * stick_bytes,
                    {.noc_addr = addr},
                    {.offset_bytes = CONV2D_OFF + dst},
                    CONV2D_TXN);
            } else {
                for (uint32_t k = 0; k < n; ++k) {
                    noc.async_read<NocOptions::TXN_ID>(
                        PrecomposedUnicastEndpoint{},
                        win,
                        stick_bytes,
                        {.noc_addr = addr + k * step * page_pitch},
                        {.offset_bytes = CONV2D_OFF + dst + k * stick_bytes},
                        CONV2D_TXN);
                }
            }
            dst += n * stick_bytes;
            stick += n * step;
            count -= n;
        }
    };
    // The in-image part [lo, hi) of `len` window steps whose input columns are jj0 + u*step (u < len): the left
    // padding is [0, lo), the right padding [hi, len).
    auto image_span = [](int32_t jj0, int32_t step, uint32_t len, uint32_t& lo_out, uint32_t& hi_out)
                          __attribute__((always_inline)) {
                              int32_t lo = jj0 < 0 ? (-jj0 + step - 1) / step : 0;
                              if (lo > static_cast<int32_t>(len)) {
                                  lo = len;
                              }
                              int32_t hi = in_w - jj0 > 0 ? (in_w - jj0 + step - 1) / step : 0;
                              if (hi > static_cast<int32_t>(len)) {
                                  hi = len;
                              }
                              if (hi < lo) {
                                  hi = lo;
                              }
                              lo_out = lo;
                              hi_out = hi;
                          };
    // Open an entry: room for it (and the one in flight), its slot, its id.
    auto begin_entry = [&]() __attribute__((always_inline)) {
        if constexpr (depth == 1) {  // one entry in flight: `zeroed` is cleared here (see retire)
            win.reserve_back(1);
            zeroed = false;
#ifdef CONV2D_LEAN
            if constexpr (lean) {  // the open entry's L1 address: where its reads land
#if defined(ARCH_QUASAR)
                entry_addr = win.get_write_ptr() - MEM_L1_UNCACHED_BASE;
#else
                entry_addr = win.get_write_ptr();
#endif
                in_flight = 0;  // the last entry's barrier left none
            }
#endif
            return;
        }
        win.reserve_back(inflight + 1);
        if (inflight != 0) {  // the second entry: the slot after the one in flight (the ring's write pointer)
            entry_addr = prev_addr + slot_jump;
            if (entry_addr >= slot_end) {
                entry_addr = ring_first;
            }
            entry_off = entry_addr - prev_addr;
        } else {
#if defined(ARCH_QUASAR)
            entry_addr = win.get_write_ptr() - MEM_L1_UNCACHED_BASE;
#else
            entry_addr = win.get_write_ptr();
#endif
            entry_off = 0;
        }
        txn.trid = ids[parity];
#ifdef CONV2D_LEAN
        if constexpr (lean) {
            st_node = ~0u;  // the read state holds the entry's id: written again with the entry's first read
            in_flight = 0;  // counted per id
        }
#endif
    };
    // Retire the oldest entry in flight: the barrier on its id (and every zero issued so far), the push.
    auto retire = [&](uint32_t id) __attribute__((always_inline)) {
#ifdef CONV2D_LEAN
        if constexpr (shared_id) {
#else
        if constexpr (depth == 1) {
#endif
            noc.async_read_barrier<NocOptions::TXN_ID>(gather_txn);
        } else {
            noc.async_read_barrier<NocOptions::TXN_ID>(NocOptVals{.trid = id});
        }
        if (zeroed) {
            noc.write_zeros_l1_barrier();
        }
        // One in flight: `zeroed` is cleared where an entry opens (begin_entry), not here: clearing it here is slower
        // on a gather from DRAM of one read a stick.
        if constexpr (depth != 1) {
            zeroed = false;
        }
        win.push_back(1);
    };
    // Close an entry: its last zeros; depth 1: retire it; depth 2: retire the entry before it, keep it in flight.
    auto finish_entry = [&]() __attribute__((always_inline)) {
        flush_zeros();
        if constexpr (depth == 1) {
            retire(ids[parity]);
        } else {
            if (inflight != 0) {
                retire(ids[parity ^ 1]);
            }
            inflight = 1;
            prev_addr = entry_addr;
            parity ^= 1;
        }
    };
#ifdef CONV2D_SPANS
    // Retire the entry in flight as soon as its reads have landed, while the open entry's reads are still being issued:
    // an open entry of many reads (a tile-row gathered tap by tap) would otherwise hold the finished entry back from
    // its NEO until its own last read is issued. Polled between the open entry's reads; nothing waits here. The ring's
    // write pointer is the open entry once the entry before it is pushed.
    auto retire_landed = [&]() __attribute__((always_inline)) {
        if constexpr (depth == 2) {
            if (inflight != 0 && noc.is_read_trid_flushed(ids[parity ^ 1])) {
                retire(ids[parity ^ 1]);
                inflight = 0;
                entry_off = 0;
            }
        }
    };
#endif
    // After the last entry: retire the one still in flight.
    auto drain = [&]() __attribute__((always_inline)) {
        if constexpr (depth == 2) {
            if (inflight != 0) {
                retire(ids[parity ^ 1]);
                inflight = 0;
            }
        }
    };

#ifdef CONV2D_LEAN
    // DENSE: row q of the open entry = the whole window of output position (img, oi, oj): per window row a one
    // read_run of its in-image taps, zeros for the taps in the padding, and on a slot's first lap the K tail.
    [[maybe_unused]] auto dense_position =
        [&](uint32_t q, uint32_t img, uint32_t oi, uint32_t oj) __attribute__((always_inline)) {
            const uint32_t row_off = q * dense_row_bytes;
            const int32_t jj0 = static_cast<int32_t>(oj) * stride_w - pad_left;
            uint32_t lo, hi;
            image_span(jj0, dil_w, kernel_w, lo, hi);
            for (uint32_t a = 0; a < kernel_h; ++a) {
                const uint32_t tap_off = row_off + a * kernel_w * stick_bytes;
                const int32_t ii = static_cast<int32_t>(oi) * stride_h - pad_top + static_cast<int32_t>(a) * dil_h;
                if (ii < 0 || ii >= in_h) {
                    zero(tap_off, kernel_w * stick_bytes);
                    continue;
                }
                zero(tap_off, lo * stick_bytes);
                if (hi > lo) {
                    read_run(
                        tap_off + lo * stick_bytes,
                        (img * in_h + ii) * in_w_stride + (jj0 + lo * dil_w),
                        hi - lo,
                        dil_w,
                        a);
                }
                zero(tap_off + hi * stick_bytes, (kernel_w - hi) * stick_bytes);
            }
            if (pushed < window_depth_blocks) {  // the K padding, on the slot's first lap
                zero(row_off + window_bytes, dense_row_bytes - window_bytes);
            }
        };
    // A window row is ONE read where its taps are back to back in the source; the most reads of one position.
    [[maybe_unused]] constexpr bool one_read_rows = coalesce && dil_w == 1;
    [[maybe_unused]] constexpr uint32_t position_reads = kernel_h * (one_read_rows ? 1 : kernel_w);
    // DENSE, the walk hoisted: `n` consecutive positions of one output row from row `q` of the open entry, every
    // window row of each one read of row_bytes (all taps in the image): window row a of the first position is at NoC
    // address src[a]; one position on is pos_step further in the source and one dense row further in the entry.
    // Window row by window row, not position by position: one source node and one length through a whole inner loop,
    // so the read state is written once a window row.
    [[maybe_unused]] constexpr uint32_t row_bytes = kernel_w * stick_bytes;
    [[maybe_unused]] constexpr uint32_t pos_step = stride_w * page_pitch;
    [[maybe_unused]] auto issue_rows = [&](const uint64_t* src, uint32_t q, uint32_t n) __attribute__((always_inline)) {
        flush_zeros();
        for (uint32_t a = 0; a < kernel_h; ++a) {
            prep_read(src[a], row_bytes);
            uint64_t s = src[a];
            uint32_t to = q * dense_row_bytes + a * row_bytes;
            for (uint32_t k = 0; k < n; ++k) {
                issue_prepped(s, to, row_bytes);
                s += pos_step;
                to += dense_row_bytes;
            }
        }
    };

#endif
    // One entry: tap (a, b) of the tile-row whose first position is p0 = (img0, oi0, oj0).
    auto gather_tap = [&](uint32_t a, uint32_t b, uint32_t p0, uint32_t img0, uint32_t oi0, uint32_t oj0)
                          __attribute__((always_inline)) {
                              begin_entry();
                              uint32_t q = 0, p = p0, img = img0, oi = oi0, oj = oj0;
                              while (q < TILE_ROWS) {
                                  if (p >= positions) {  // past the last output position: zero rows of the tile
                                      zero(q * stick_bytes, (TILE_ROWS - q) * stick_bytes);
                                      break;
                                  }
                                  // A segment: the positions of one output row inside this tile-row.
                                  uint32_t len = out_w - oj;
                                  if (len > TILE_ROWS - q) {
                                      len = TILE_ROWS - q;
                                  }
                                  if (len > positions - p) {
                                      len = positions - p;
                                  }
                                  const int32_t ii =
                                      static_cast<int32_t>(oi) * stride_h - pad_top + static_cast<int32_t>(a) * dil_h;
                                  if (ii < 0 || ii >= in_h) {
                                      zero(q * stick_bytes, len * stick_bytes);
                                  } else {
                                      // jj(u) = (oj + u)*sw - pl + b*dw for u in [0, len): the image part is a run of
                                      // sticks stride_w apart.
                                      const int32_t jj0 = static_cast<int32_t>(oj) * stride_w - pad_left +
                                                          static_cast<int32_t>(b) * dil_w;
                                      uint32_t lo, hi;
                                      image_span(jj0, stride_w, len, lo, hi);
                                      zero(q * stick_bytes, lo * stick_bytes);
                                      if (hi > lo) {
                                          read_run(
                                              (q + lo) * stick_bytes,
                                              (img * in_h + ii) * in_w_stride + (jj0 + lo * stride_w),
                                              hi - lo,
                                              stride_w,
                                              a);
                                      }
                                      zero((q + hi) * stick_bytes, (len - hi) * stick_bytes);
                                  }
                                  q += len;
                                  p += len;
                                  oj += len;
                                  if (oj == out_w) {
                                      oj = 0;
                                      if (++oi == out_h) {
                                          oi = 0;
                                          ++img;
                                      }
                                  }
                              }
                              finish_entry();
                          };
#if defined(CONV2D_WINDOW_BLOCK)
    // CONV2D_WINDOW_BLOCK (the host's Plan::window_gathered): the ring is one block of the cluster's tile-rows, an
    // entry each, which every NEO sees (the NEOs take the block's cells by channel tiles: conv2d_cell_runs.hpp). The
    // block lies in groups of tile-rows, one a thread (conv2d_cells::group_rows): this thread's slots hold its group's,
    // of the cluster's window_rows tile-rows from window_first on. A slot without one is pushed as it is (nothing reads
    // it), so that every thread pushes window_depth_blocks entries: a NEO waits for as many from each in turn.
    static_assert(row_entries == 1 && taps == 1 && !dense, "a block's entry is a tile-row's 1x1 window");
    constexpr uint32_t block_rows = get_arg(args::window_block_rows);
    static_assert(
        R == conv2d_cells::block_groups(block_rows) && window_depth_blocks == conv2d_cells::group_depth(block_rows),
        "a thread a group, its slots the largest group of the block's tile-rows");
    const uint32_t window_first = get_arg(args::window_first);
    const uint32_t window_rows = get_arg(args::window_rows);
    for (uint32_t k = 0; k < window_depth_blocks; ++k) {
        const uint32_t block_row = conv2d_cells::group_first(t) + k;
        if (k >= conv2d_cells::group_rows(t, block_rows) || block_row >= window_rows) {
            drain();  // two entries in flight: the one in flight is pushed first (the ring's order)
            win.reserve_back(1);
            win.push_back(1);
            continue;
        }
        const uint32_t p0 = (window_first + block_row) * TILE_ROWS;
        const uint32_t rem0 = p0 % (out_h * out_w);
        gather_tap(0, 0, p0, p0 / (out_h * out_w), rem0 / out_w, rem0 % out_w);
    }
#elif defined(CONV2D_MB2)
    // CONV2D_MB2: the unit's M_b tile-rows tap by tap, tap-major: entries (tap, i) for i < M_b side by side, so the
    // NEO's fused unit finds both tile-rows' blocks of a K tile at the front of its ring (it waits and pops M_b at a
    // time).
    static_assert(!dense, "the fused two-tile-row unit takes one entry a tap");
    for (uint32_t lr = 0; lr < num_rounds; ++lr) {
        const uint32_t round = round_start + lr;
        uint32_t unit = round * C + t;
        if (unit * M_b >= m_tiles) {
            unit = round * C;  // padded slot: recompute the round's first unit
        }
        uint32_t p0s[M_b], img0s[M_b], oi0s[M_b], oj0s[M_b];
        for (uint32_t i = 0; i < M_b; ++i) {
            const uint32_t row_raw = unit * M_b + i;
            const uint32_t row = row_raw < m_tiles ? row_raw : m_tiles - 1;
            p0s[i] = row * TILE_ROWS;
            img0s[i] = p0s[i] / (out_h * out_w);
            const uint32_t rem0 = p0s[i] % (out_h * out_w);
            oi0s[i] = rem0 / out_w;
            oj0s[i] = rem0 % out_w;
        }
        for (uint32_t a = 0; a < kernel_h; ++a) {
            for (uint32_t b = 0; b < kernel_w; ++b) {
                for (uint32_t i = 0; i < M_b; ++i) {
                    gather_tap(a, b, p0s[i], img0s[i], oi0s[i], oj0s[i]);
                }
            }
        }
    }
#else
#ifdef CONV2D_ROT
    const uint32_t round_rot = get_arg(args::round_rot);  // this cluster's first round (Plan::round_rot)
#endif
#ifdef CONV2D_SPANS
    // This thread's run of the cluster's tile-rows (conv2d_spans::Run), the one its NEO computes: its units, by the
    // rule the NEO follows. The NEO reads a unit as spans in the band: nothing is gathered for it.
    static_assert(M_b == 2, "a run's units are pairs of tile-rows");
    constexpr uint32_t thread_rows = get_arg(args::neo_tile_rows);
    const uint32_t own_rows = conv2d_spans::thread_run_rows(
        t, thread_rows, conv2d_spans::cluster_tile_rows(round_start, num_rounds, C, M_b, m_tiles));
    conv2d_spans::Run run = conv2d_spans::run_of(round_start * C * M_b + t * thread_rows, own_rows, out_w);
    for (uint32_t u = 0; u < conv2d_spans::run_units(own_rows); ++u) {
        const conv2d_spans::Unit unit_rows = conv2d_spans::next_unit(run, positions, out_w);
        if (conv2d_spans::unit_as_spans(unit_rows)) {
            continue;
        }
        for (uint32_t i = 0; i < M_b; ++i) {
            const uint32_t row = unit_rows.row[i];
#else
    for (uint32_t lr = 0; lr < num_rounds; ++lr) {
#ifdef CONV2D_ROT
        const uint32_t lr_rot = lr + round_rot < num_rounds ? lr + round_rot : lr + round_rot - num_rounds;
        const uint32_t round = round_start + lr_rot;
#else
        const uint32_t round = round_start + lr;
#endif
        uint32_t unit = round * C + t;
#ifdef CONV2D_PAD_SKIP
        if (unit * M_b >= m_tiles) {  // a padded slot: nothing to gather (its products are never stored)
            drain();                  // two entries in flight: the one in flight is pushed first (the ring's order)
            for (uint32_t e = 0; e < M_b * row_entries; ++e) {
                win.reserve_back(1);
                win.push_back(1);
            }
            continue;
        }
#endif
        if (unit * M_b >= m_tiles) {
            unit = round * C;  // padded slot: recompute the round's first unit
        }
        for (uint32_t i = 0; i < M_b; ++i) {
            const uint32_t row_raw = unit * M_b + i;
            const uint32_t row = row_raw < m_tiles ? row_raw : m_tiles - 1;
#endif
            const uint32_t p0 = row * TILE_ROWS;
            // The tile-row's first position as (image, output row, output column).
            const uint32_t img0 = p0 / (out_h * out_w);
            const uint32_t rem0 = p0 % (out_h * out_w);
            const uint32_t oi0 = rem0 / out_w;
            const uint32_t oj0 = rem0 % out_w;
#ifdef CONV2D_LEAN  // DENSE is always a lean gather
            if constexpr (dense) {
                // --- DENSE: one entry, row q = position p0 + q's whole window ---
                begin_entry();
                uint32_t img = img0, oi = oi0, oj = oj0;
                uint32_t q = 0;
                while (q < TILE_ROWS) {
                    if (p0 + q >= positions) {  // past the last output position: zero rows of the tile
                        zero(q * dense_row_bytes, (TILE_ROWS - q) * dense_row_bytes);
                        break;
                    }
                    // A segment: the positions of output row oi inside this tile-row.
                    uint32_t len = out_w - oj;
                    if (len > TILE_ROWS - q) {
                        len = TILE_ROWS - q;
                    }
                    if (len > positions - (p0 + q)) {
                        len = positions - (p0 + q);
                    }
                    // Its positions [u_lo, u_hi) whose window lies in the image: every window row inside its rows,
                    // and columns jj0(u) = (oj + u)*sw - pl >= 0 with jj0(u) + (kW - 1)*dw <= W - 1. A slot's first lap
                    // with a K tail goes position by position (the tail's zero is per row).
                    const int32_t ii0 = static_cast<int32_t>(oi) * stride_h - pad_top;
                    uint32_t u_lo = len, u_hi = len;
                    if (one_read_rows && ii0 >= 0 && ii0 + static_cast<int32_t>(kernel_h - 1) * dil_h < in_h &&
                        (window_bytes == dense_row_bytes || pushed >= window_depth_blocks)) {
                        const int32_t j0 = static_cast<int32_t>(oj) * stride_w - pad_left;
                        const int32_t last =
                            in_w - 1 - static_cast<int32_t>(kernel_w - 1) * dil_w - j0;  // jj0(u) - j0 <= last
                        int32_t lo = j0 < 0 ? (-j0 + stride_w - 1) / stride_w : 0;
                        int32_t hi = last >= 0 ? last / stride_w + 1 : 0;
                        if (hi > static_cast<int32_t>(len)) {
                            hi = len;
                        }
                        if (lo < hi) {
                            u_lo = lo;
                            u_hi = hi;
                        }
                    }
                    uint32_t u = 0;
                    while (u < len) {
                        uint32_t n = 0;
                        uint64_t src[kernel_h];
                        if (u >= u_lo && u < u_hi) {
                            n = u_hi - u;
                            // window row 0's first stick of position u; row a is a*dh image rows further
                            const uint32_t first = (img * in_h + ii0) * in_w_stride + (oj + u) * stride_w - pad_left;
                            for (uint32_t a = 0; a < kernel_h; ++a) {
                                const uint32_t stick = first + a * dil_h * in_w_stride;
#if defined(CONV2D_BAND) || defined(CONV2D_UNBAND)
                                src[a] = band_noc + (stick - band_first) * page_pitch;
#else
                                src[a] = stick_addr(pieces[a], stick);
                                // the positions whose read [stick + k*sw, stick + k*sw + kW) stays in the shard piece
                                const uint32_t room = pieces[a].hi - stick;
                                const uint32_t fit = room >= kernel_w ? (room - kernel_w) / stride_w + 1 : 0;
                                if (fit < n) {
                                    n = fit;
                                }
#endif
                            }
                        }
                        if (n != 0) {
                            // as many positions as the reads in flight leave room for
                            if (in_flight + kernel_h > inflight_reads) {
                                noc.async_read_barrier<NocOptions::TXN_ID>(CONV2D_TXN);
                                in_flight = 0;
                            }
                            const uint32_t room = (inflight_reads - in_flight) / kernel_h;
                            if (n > room) {
                                n = room;
                            }
                            in_flight += n * kernel_h;
                            issue_rows(src, q + u, n);
                            u += n;
                        } else {
                            bound_reads(position_reads);
                            dense_position(q + u, img, oi, oj + u);
                            ++u;
                        }
                    }
                    q += len;
                    oj += len;
                    if (oj == out_w) {
                        oj = 0;
                        if (++oi == out_h) {
                            oi = 0;
                            ++img;
                        }
                    }
                }
                finish_entry();
                ++pushed;
                continue;
            }
#endif
#ifdef CONV2D_TAPS
            // --- TAPS: one entry, the taps' blocks back to back, each the 32 positions' sticks of its tap ---
            // Segment-major: the positions of one output row inside the tile-row are one segment whatever the tap,
            // so the tile-row is cut into its segments once and each segment issues its kH*kW runs, one a tap (the
            // same positions, the tap's own sticks at the tap's block). A window that reads no padding (taps_pad_free)
            // issues them with no span arithmetic at all. A walk tap by tap (gather_tap's loop over the positions run
            // again for every tap) repeats the segment arithmetic for each of the taps, 16 times with a 4x4 window.
            begin_entry();
#ifdef CONV2D_SPANS
            if (unit_rows.in_output_row[i]) {
                // --- shared runs: the sticks of window row a's taps of one parity, one run ---
                for (uint32_t a = 0; a < kernel_h; ++a) {
                    const uint32_t row_stick = band_stick(img0 * in_h + oi0 * stride_h + a * dil_h) + oj0;
                    for (uint32_t parity = 0; parity < conv2d_spans::shared_runs(kernel_w); ++parity) {
                        read_run(
                            conv2d_spans::shared_run_first_stick(kernel_h, kernel_w, a, parity) * stick_bytes,
                            row_stick + parity,
                            conv2d_spans::shared_run_sticks(kernel_w, parity),
                            1,
                            a);
                    }
                }
            } else
#endif
            {
                uint32_t q = 0, p = p0, img = img0, oi = oi0, oj = oj0;
                while (q < TILE_ROWS) {
                    if (p >= positions) {  // past the last output position: zero rows of every tap's tile
                        for (uint32_t tap = 0; tap < taps; ++tap) {
                            zero(tap * tap_block_bytes + q * stick_bytes, (TILE_ROWS - q) * stick_bytes);
                        }
                        break;
                    }
                    uint32_t len = out_w - oj;
                    if (len > TILE_ROWS - q) {
                        len = TILE_ROWS - q;
                    }
                    if (len > positions - p) {
                        len = positions - p;
                    }
                    const int32_t jj = static_cast<int32_t>(oj) * stride_w - pad_left;
                    for (uint32_t a = 0; a < kernel_h; ++a) {
                        uint32_t dst = a * kernel_w * tap_block_bytes + q * stick_bytes;  // tap (a, 0)'s segment
                        const int32_t ii =
                            static_cast<int32_t>(oi) * stride_h - pad_top + static_cast<int32_t>(a) * dil_h;
                        if constexpr (!taps_pad_free) {
                            if (ii < 0 || ii >= in_h) {
                                for (uint32_t b = 0; b < kernel_w; ++b, dst += tap_block_bytes) {
                                    zero(dst, len * stick_bytes);
                                }
                                continue;
                            }
                        }
#ifdef CONV2D_SPANS
                        const uint32_t row_stick = band_stick(img * in_h + ii);
#else
                        const uint32_t row_stick = (img * in_h + ii) * in_w_stride;
#endif
                        for (uint32_t b = 0; b < kernel_w; ++b, dst += tap_block_bytes) {
                            const int32_t jj0 = jj + static_cast<int32_t>(b) * dil_w;
                            if constexpr (taps_pad_free) {
                                read_run(dst, row_stick + jj0, len, stride_w, a);
                            } else {
                                uint32_t lo, hi;
                                image_span(jj0, stride_w, len, lo, hi);
                                zero(dst, lo * stick_bytes);
                                if (hi > lo) {
                                    read_run(
                                        dst + lo * stick_bytes,
                                        row_stick + (jj0 + lo * stride_w),
                                        hi - lo,
                                        stride_w,
                                        a);
                                }
                                zero(dst + hi * stick_bytes, (len - hi) * stick_bytes);
                            }
                        }
#ifdef CONV2D_SPANS
                        retire_landed();
#endif
                    }
                    q += len;
                    p += len;
                    oj += len;
                    if (oj == out_w) {
                        oj = 0;
                        if (++oi == out_h) {
                            oi = 0;
                            ++img;
                        }
                    }
                }
            }
            if (pushed < window_depth_blocks) {  // the slack behind the last stick, on the slot's first lap
                // A few values (16): the hart stores the zeros itself, through the slot's uncached address (where
                // the transfers land): no iDMA transaction and no barrier for 32 bytes.
#if defined(ARCH_QUASAR)
                const uintptr_t slot = depth == 1 ? win.get_write_ptr() : uintptr_t{entry_addr} + MEM_L1_UNCACHED_BASE;
#else
                const uintptr_t slot = depth == 1 ? win.get_write_ptr() : uintptr_t{entry_addr};
#endif
                volatile uint64_t* slack = reinterpret_cast<volatile uint64_t*>(slot + taps * tap_block_bytes);
                for (uint32_t i = 0; i < taps_slack_bytes / sizeof(uint64_t); ++i) {
                    slack[i] = 0;
                }
            }
            finish_entry();
            ++pushed;
            continue;
#endif
            // --- one entry a tap: the 32 positions' C_in channels of tap (a, b), stick_bytes apart ---
            for (uint32_t a = 0; a < kernel_h; ++a) {
                for (uint32_t b = 0; b < kernel_w; ++b) {
                    gather_tap(a, b, p0, img0, oi0, oj0);
                }
            }
        }
    }
#endif
    drain();
#ifdef CONV2D_UNBAND
    if (band_rows_n != 0) {  // every gather read of the band has landed (the last entry's barrier)
        band_rows.pop_front(band_rows_n * in_c_tiles);
    }
#endif
    // Hand the hart back with id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());
#undef CONV2D_TXN
#undef CONV2D_OFF
}
