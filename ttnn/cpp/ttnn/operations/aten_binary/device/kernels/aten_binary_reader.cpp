// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_binary reader (RISCV_1 / NoC0) — block operation `load_block`.
//
// Walks this core's contiguous range of a's flat tiles [core_start_tile, core_start_tile + core_flat_tiles)
// in blocks of `block_tiles` (the last block may be ragged). Per block: one reserve per input CB and all reads of the
// block issued back-to-back. With `subblock_tiles < block_tiles` (host HANDOFF_TILES_CAP) the block's sub-blocks are
// tagged with read trids 1, 2, ... and each is retired and pushed as soon as it lands, so compute starts on sub-block 0
// while the rest is on the wire (one wait per sub-block, never a drain-all barrier). Otherwise ONE closing read
// barrier and one push per input CB.
//
// Row trim (paged / no-b paths; host ROW_TRIM_READS, CT arg `trim_rows`): when a is a single tile row (a_H < 32,
// e.g. decode (1,16,1,128)), every tile's data sits in rows [0, a_H) — the first a_H rows of each face column — and
// so does every paged non-broadcast b tile (b_H == a_H in stream_none / stream_bcast_index). The reader then moves
// only those rows (2 reads per page at a_H <= 16: 64 B for a bf16 H=1 tile instead of 2 KB) and keeps the padding
// rows of each CB slot at zero, filled once on the slot's first use (nothing else ever writes there; the fill is a
// loopback read of the zero region under the same trid / barrier as the slot's rows). Compute and the writer still see
// whole tiles, so the output's padding rows are op(0, 0) — deterministic whatever the inputs' padding holds. Measured
// on decode (1,16,1,128)x(1,1,1,128) bf16 mul: b's 4 pages are each read by 16 cores (the b-page hotspot), and
// full-page reads cost ~250 ns more than row reads (Refinement 4). A ROW-broadcast b keeps its own row-0 read (below)
// and needs no zero fill: its unpack reads nothing else.
//
// Perf-only ablation (output is wrong by design; CB sync, trids and barriers kept):
//   -DATEN_BINARY_ABLATE_DM  drops every read (a and b) and, in the writer, the page writes
//   -DATEN_BINARY_ABLATE_B   drops b's reads only
//
// b's page id comes from the broadcast walker — incremental counters over (lead groups, tile row, tile col),
// no per-tile division:
//     b_page = sum_k lead_idx_k * lead_stride_k + (b_row_step * r) * b_tile_cols + b_col_step * c
//
// How b reaches compute (CT arg `b_source`, host B_SOURCE; op_design.md "Regimes"):
//   B_SOURCE_PAGED  stream_none / stream_bcast_index / stream_bcast_expanded ROW: one b page per a tile, read straight
//                   into cb_b_tiles together with a's reads under the sub-block trids. stream_none drives the walker
//                   with identity steps (b_page == a_page); ROW's walker yields b's page of the tile column.
//   B_SOURCE_NONE   scalar_arg: b is a Python number that compute fills into DEST; no b CB, no b reads.
//   B_SOURCE_HELD   stream_bcast_expanded COL / SCALAR: b's page is constant over a run of `run_len` consecutive flat
//                   tiles (RT args run_pos0 / run_len, host-computed: COL one a tile row, run_len = tile_cols; SCALAR
//                   an image times the innermost lead dims b broadcasts over — a one-element b: the whole tensor, so
//                   ONE b read per core). The run's first tile brings the run's b page into the next cb_b_tiles slot,
//                   read just before that tile's a read under the same trid, and pushed with the sub-block holding it;
//                   compute holds it across the run and pops it at the run's end.
//                   ROW too under the column walk (Perf 2, CT arg `col_walk`, host ROW_COL_WALK): the core's range
//                   walks a column-major per image, so one ROW b page serves a run of tile_rows tiles (one row-0 read
//                   per tile column instead of per a tile; measured bf16 (1,128,3072)+(3072,) -7.6 %, see the host).
//
// Intra-tile broadcast (CT arg `b_bcast`, host BROADCAST_DIMS = compute's b_bcast): compute's unpacker broadcasts b
// (UnaryBcast<Col / Row / Scalar>), so the reader moves only the bytes of b's page that the broadcast unpack consumes
// (Perf 1; read off the Blackhole LLK unpack programs and proven on device with dirtied L1 slots and garbage-filled b
// padding for every dtype — the rest of each b slot stays stale and is never read):
//   COL     faces 0 and 2 (the unpack reads column 0 of each row, from those two faces only): 2 reads of one face
//   ROW     row 0 of faces 0 and 1: bf16 ONE read spanning face 0's row 0 to face 1's row 0 (544 B); 32-bit TWO row
//           reads (2 x 64 B). Measured: request count dominates at 32 B rows, bytes at the 1088 B span.
//   SCALAR  the first 64 B (one DRAM read granule; the unpack uses element (0,0) only)
// Measured (Blackhole P150b, zones off): bf16 ROW (1,128,3072)+(3072,) 9359 -> 5545 ns, SCALAR (1,128,3072)*(1,)
// 9252 -> 5293 ns, COL (2,8,64,128)*(1,8,64,1) 2778 -> 2687 ns. This replaced Refinement 2's RISC-V expansion into a
// reader-private stage CB (serialized per-b-page fetch -> expand -> per-a-tile local copy; ROW refetched every tile).
//
// Both NoCs (Perf 2, "dedicated cross-issue"): a quarter of the reads leave on the OTHER NoC. With q = (t + t /
// NUM_DRAM_BANKS) & 3 over flat tile t, tile t's a read goes on NoC1 iff q == 0 and its b read iff q == 2 (the writer
// puts the output write on NoC0 iff q == 1), so every DRAM bank is reached through both of its NoC endpoints and the
// NoC0 grid-row gradient flattens. Both kernels stay in DM_DEDICATED_NOC (dynamic mode costs ~70-120 ns per launch and
// per-transaction L1 counters: measured +4-9 % on 1-2 tile/core programs). Each NoC carries ONE kernel's reads and the
// OTHER's writes — this kernel only reads (its row-trim zero fill is a loopback READ), the writer only writes — which
// is tt-metal's condition for two dedicated kernels sharing a NoC (DataMovement1XXConfig::dedicated_noc_sharing =
// SHARED_DISJOINT_TRAFFIC; host define DEDICATED_NOC_SHARED arms the watcher's disjoint-command-buffer check): this
// kernel's NoC1 reads use NoC1's read command buffer, which the writer never programs. RULE: this kernel must never
// issue a NoC write, nor the writer a read. Who splits: every core of a pipelined program (> one handoff sub-block per
// block); in a 1-2 tile/core program only the cores with fewer tiles than the block (the extra-tile cores are the
// critical path and keep the default NoCs); no core when the host turns the split off (CT arg `noc_split`, host
// NOC_SPLIT: off only on deep 32-bit paged-b programs, where it measured slower). Measured (Blackhole P150b, zones
// off): none bf16 mul (1,128,3072) 7294 -> 5955 ns, ROW fp32 384 t -10.7 %, scalar_arg bf16 384 t -9.2 %, COL fp32
// golden -8 %; the bf16 1-2 tile/core chains and the DRAM-bound 1056 / 4096 t shapes flat.
//
// Trid note: a trid's outstanding counter only counts a read once the read command buffer has issued it, so the
// sub-block retire loop drains the command buffer before polling any trid (an early poll returned before the data
// landed under the b-page hotspot in Refinement 2, probes/probe_013.py).
//
// Device zones (MaybeDeviceZoneScope, permanent; free unless the device profiler is on). Per block:
//   reader_reserve   cb_reserve_back on the a (and paged b) ring: back-pressure from compute
//   reader_issue     every read of the block issued (address gen, walker, row-trim zero fill; held b's per-run
//                    b-slot reserve sits inside it too)
//   reader_wait      the sub-block trid retires (or the closing barrier) and the pushes: DRAM latency / bandwidth
// Kernel entry -> the first zone is the setup (runtime args, accessors). Budget: ~125 zone executions per RISC, so
// the per-block zones cover ~40 blocks per core.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_binary/device/kernels/aten_binary_args.hpp"

#if defined(ATEN_BINARY_ABLATE_DM) && !defined(ATEN_BINARY_ABLATE_B)
#define ATEN_BINARY_ABLATE_B
#endif

namespace {

namespace dfl = dataflow_kernel_lib;

// Host B_SOURCE values.
constexpr uint32_t B_SOURCE_PAGED = ::aten_binary::b_source::PAGED;
constexpr uint32_t B_SOURCE_NONE = ::aten_binary::b_source::NONE;
constexpr uint32_t B_SOURCE_HELD = ::aten_binary::b_source::HELD;

// Host BROADCAST_DIMS values (= compute's ckl::BroadcastDim): b's intra-tile broadcast, done by compute's unpacker.
constexpr uint32_t BCAST_NONE = ::aten_binary::bcast::NONE;
constexpr uint32_t BCAST_COL = ::aten_binary::bcast::COL;
constexpr uint32_t BCAST_ROW = ::aten_binary::bcast::ROW;
constexpr uint32_t BCAST_SCALAR = ::aten_binary::bcast::SCALAR;

// A 32x32 tile is four 16x16 faces, row-major inside each face: element (r, c) sits at
// face (r/16)*2 + c/16, offset (r%16)*16 + c%16.
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t TILE_DIM = 2 * FACE_DIM;

// SCALAR's b read: one DRAM read granule (Blackhole's DRAM read alignment), at least one element of any dtype.
constexpr uint32_t SCALAR_READ_BYTES = 64;

// The both-NoCs quarter split (see the header; the writer has the same rule): flat tile t's slot q in {0..3}. a's read
// leaves on the other NoC iff q == Q_A, b's iff q == Q_B (the writer's output write iff q == 1). Interleaved pages go
// round-robin over the DRAM banks, so t / NUM_DRAM_BANKS rotates q per bank round: each bank sees both NoCs.
constexpr uint32_t Q_A = 0;
constexpr uint32_t Q_B = 2;
FORCE_INLINE uint32_t noc_quarter(uint32_t t) { return (t + t / NUM_DRAM_BANKS) & 3; }

// The bytes of a broadcast b page that compute's broadcast unpack consumes (see the header), each read at its own page
// offset so source and destination share their alignment.
template <uint32_t b_bcast, uint32_t elem_bytes>
struct BcastRead {
    static_assert(b_bcast == BCAST_COL || b_bcast == BCAST_ROW || b_bcast == BCAST_SCALAR, "aten_binary: bcast mode");
    static constexpr uint32_t row_bytes = FACE_DIM * elem_bytes;  // one face row
    static constexpr uint32_t face_bytes = FACE_ELEMS * elem_bytes;

    FORCE_INLINE static void read(uint64_t src, uint32_t dst, uint8_t nid) {
        if constexpr (b_bcast == BCAST_COL) {
            noc_async_read(src, dst, face_bytes, nid);                                    // face 0: rows 0..15
            noc_async_read(src + 2 * face_bytes, dst + 2 * face_bytes, face_bytes, nid);  // face 2: rows 16..31
        } else if constexpr (b_bcast == BCAST_ROW) {
            if constexpr (elem_bytes == 2) {
                noc_async_read(src, dst, face_bytes + row_bytes, nid);  // face 0 .. face 1's row 0 in one request
            } else {
                noc_async_read(src, dst, row_bytes, nid);                            // face 0, row 0
                noc_async_read(src + face_bytes, dst + face_bytes, row_bytes, nid);  // face 1, row 0
            }
        } else {
            noc_async_read(src, dst, SCALAR_READ_BYTES, nid);  // element (0,0)
        }
    }
};

// Row trim: the valid rows [0, trim_rows) of a single-tile-row tile are rows [0, min(trim_rows, 16)) of the top two
// faces and rows [16, trim_rows) of the bottom two. read() moves exactly those bytes (each at its own page offset, so
// source and destination share their alignment); zero_padding() zeroes the complement in an L1 slot.
template <uint32_t elem_bytes, uint32_t trim_rows>
struct RowTrim {
    static_assert(trim_rows >= 1 && trim_rows < TILE_DIM, "aten_binary: row trim needs 1 <= a_H < 32");
    static constexpr uint32_t row_bytes = FACE_DIM * elem_bytes;  // one face row
    static constexpr uint32_t face_bytes = FACE_ELEMS * elem_bytes;
    static constexpr uint32_t top = (trim_rows < FACE_DIM ? trim_rows : FACE_DIM) * row_bytes;      // per top face
    static constexpr uint32_t bot = (trim_rows > FACE_DIM ? trim_rows - FACE_DIM : 0) * row_bytes;  // per bottom face

    FORCE_INLINE static void read(uint64_t src, uint32_t dst, uint8_t nid) {
        if constexpr (top == face_bytes) {
            noc_async_read(src, dst, 2 * face_bytes, nid);  // faces 0 and 1 fully valid and contiguous
        } else {
            noc_async_read(src, dst, top, nid);
            noc_async_read(src + face_bytes, dst + face_bytes, top, nid);
        }
        if constexpr (bot > 0) {
            noc_async_read(src + 2 * face_bytes, dst + 2 * face_bytes, bot, nid);
            noc_async_read(src + 3 * face_bytes, dst + 3 * face_bytes, bot, nid);
        }
    }

    FORCE_INLINE static void zero_padding(const Noc& noc, uint32_t dst) {
        if constexpr (bot == 0) {
            if constexpr (top < face_bytes) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(dst + top), face_bytes - top);
            }
            // face 1's padding rows and the whole bottom half are one contiguous range
            noc.async_write_zeros(CoreLocalMem<uint32_t>(dst + face_bytes + top), 3 * face_bytes - top);
        } else {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(dst + 2 * face_bytes + bot), face_bytes - bot);
            noc.async_write_zeros(CoreLocalMem<uint32_t>(dst + 3 * face_bytes + bot), face_bytes - bot);
        }
    }
};

// Broadcast walker over a's (lead groups, r, c) index space, tracking b's page id incrementally.
template <uint32_t MaxLeadGroups>
struct BWalker {
    uint32_t tile_cols, tile_rows;
    uint32_t c, r;
    uint32_t b_page;
    uint32_t col_step;    // b_col_step
    uint32_t row_rewind;  // b page delta undone at the end of a tile row:  b_col_step * tile_cols
    uint32_t row_step;    // b page delta of one tile row:                  b_row_step * b_tile_cols
    uint32_t img_rewind;  // b page delta undone at the end of an image:   row_step * tile_rows
    uint32_t lead_ext[MaxLeadGroups];
    uint32_t lead_stride[MaxLeadGroups];
    uint32_t lead_idx[MaxLeadGroups];
    // The lead-group triples (ext, stride, start idx) stay in runtime-arg memory until the first carry into them:
    // a core whose range never leaves its first image (every decode / 1-tile-per-core call) never reads them. Measured
    // on Blackhole NCRISC: the 12 eager reads cost ~110 ns between kernel entry and the first DRAM read (Refinement 4).
    uint32_t lead_arg_base;  // runtime-arg index of lead group 0's triple
    bool leads_loaded;
    uint32_t a_page;  // column walk only: a's page id of the current tile (= the flat index in the row-major walk)

    FORCE_INLINE void load_leads() {
        for (uint32_t k = 0; k < MaxLeadGroups; ++k) {
            lead_ext[k] = get_arg_val<uint32_t>(lead_arg_base + 3 * k);
            lead_stride[k] = get_arg_val<uint32_t>(lead_arg_base + 3 * k + 1);
            lead_idx[k] = get_arg_val<uint32_t>(lead_arg_base + 3 * k + 2);
        }
        leads_loaded = true;
    }

    FORCE_INLINE void advance() {
        ++c;
        b_page += col_step;
        if (c < tile_cols) {
            return;
        }
        c = 0;
        b_page += row_step - row_rewind;
        if (++r < tile_rows) {
            return;
        }
        r = 0;
        b_page -= img_rewind;
        carry_leads();
    }

    // Column walk (ROW b, host ROW_COL_WALK): (image, c, r) with r fastest, so b's page (constant down a tile column)
    // only moves at a column's end; a's page steps by a tile row.
    FORCE_INLINE void advance_col() {
        a_page += tile_cols;
        b_page += row_step;  // 0 for a ROW b
        if (++r < tile_rows) {
            return;
        }
        r = 0;
        a_page += 1 - tile_rows * tile_cols;  // back to row 0, next column
        b_page += col_step - img_rewind;
        if (++c < tile_cols) {
            return;
        }
        c = 0;
        a_page += tile_rows * tile_cols - tile_cols;  // the next image's first page
        b_page -= row_rewind;
        carry_leads();
    }

    // End of an image: carry through the lead groups, innermost (last) first.
    FORCE_INLINE void carry_leads() {
        if (!leads_loaded) {
            load_leads();  // first carry: lead_idx still holds the core's start indices
        }
        for (int32_t k = static_cast<int32_t>(MaxLeadGroups) - 1; k >= 0; --k) {
            b_page += lead_stride[k];
            if (++lead_idx[k] < lead_ext[k]) {
                return;
            }
            lead_idx[k] = 0;
            b_page -= lead_stride[k] * lead_ext[k];
        }
    }
};

}  // namespace

void kernel_main() {
    // ---- Compile-time args ----
    namespace rct = ::aten_binary::reader_ct;
    namespace rcm = ::aten_binary::reader_common;
    namespace rrt = ::aten_binary::reader_rt;
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(rct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(rct::CB_B);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(rct::BLOCK_TILES);
    constexpr uint32_t max_lead_groups = get_compile_time_arg_val(rct::MAX_LEAD_GROUPS);
    constexpr uint32_t b_source = get_compile_time_arg_val(rct::B_SOURCE);
    constexpr uint32_t b_bcast = get_compile_time_arg_val(rct::B_BCAST);  // compute's intra-tile broadcast of b
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(rct::ELEM_BYTES);
    // Reader->compute handoff quantum inside a block (host HANDOFF_TILES_CAP). == block_tiles: one barrier and one
    // push per block. < block_tiles: per-sub-block trids, each sub-block pushed as it lands.
    constexpr uint32_t subblock_tiles = get_compile_time_arg_val(rct::SUBBLOCK_TILES);
    // Row trim (host ROW_TRIM_READS): a's valid rows per tile when a is a single tile row with a_H < 32, else 0 (whole
    // pages). ring_pages: the a / b CB ring length, so the padding zero-fill runs once per slot.
    constexpr uint32_t trim_rows = get_compile_time_arg_val(rct::TRIM_ROWS);
    constexpr uint32_t ring_pages = get_compile_time_arg_val(rct::RING_PAGES);
    // Column walk (host ROW_COL_WALK; ROW b only): the core's flat range indexes a's tiles column-major per image —
    // (image, tile_col, tile_row) — so a ROW b page is held across a run of tile_rows tiles (B_SOURCE_HELD, one row-0
    // read per run) instead of read per a tile. The writer walks the same order.
    constexpr bool col_walk = get_compile_time_arg_val(rct::COL_WALK) != 0;
    // Both-NoCs split allowed for this program (host NOC_SPLIT; off only on its measured carve-out).
    constexpr bool noc_split = get_compile_time_arg_val(rct::NOC_SPLIT) != 0;
    constexpr auto a_args = TensorAccessorArgs<rct::COUNT>();
    // scalar_arg has no b tensor: the host passes a's accessor args as a layout placeholder (never dereferenced).
    [[maybe_unused]] constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    static_assert(b_source <= B_SOURCE_HELD, "aten_binary: unknown b_source");
    static_assert(b_bcast <= BCAST_SCALAR, "aten_binary: unknown b_bcast");
    static_assert(b_bcast == BCAST_NONE || b_source != B_SOURCE_NONE, "aten_binary: a broadcast b is a tensor");
    static_assert(
        b_source != B_SOURCE_HELD || b_bcast == BCAST_COL || b_bcast == BCAST_SCALAR ||
            (b_bcast == BCAST_ROW && col_walk),
        "aten_binary: held b is a COL / SCALAR page, or a ROW page under the column walk");
    static_assert(!col_walk || (b_bcast == BCAST_ROW && trim_rows == 0), "aten_binary: the column walk is ROW's");
    static_assert(
        subblock_tiles >= 1 && subblock_tiles <= block_tiles, "aten_binary: 1 <= subblock_tiles <= block_tiles");
    static_assert(
        trim_rows == 0 || b_source == B_SOURCE_PAGED || b_source == B_SOURCE_NONE,
        "aten_binary: row trim is a paged / no-b path");
    static_assert(ring_pages % block_tiles == 0, "aten_binary: the CB ring holds whole blocks");
    using Trim [[maybe_unused]] =
        RowTrim<elem_bytes, trim_rows == 0 ? 1 : trim_rows>;  // only instantiated in use when trim_rows
    using BRead [[maybe_unused]] = BcastRead<b_bcast == BCAST_NONE ? BCAST_COL : b_bcast, elem_bytes>;
    // A paged b tile that is not broadcast shares a's row structure, so it takes a's row trim and zero fill.
    constexpr bool b_row_trimmed = b_source == B_SOURCE_PAGED && b_bcast == BCAST_NONE && trim_rows > 0;
    constexpr bool pipelined_push = subblock_tiles < block_tiles;
    static_assert(
        !pipelined_push || (block_tiles + subblock_tiles - 1) / subblock_tiles <= NOC_MAX_TRANSACTION_ID,
        "aten_binary: one read trid per sub-block of a block");

    // ---- Runtime args ----
    // Layout (aten_binary_args.hpp): common args a / b addresses and the walker geometry (tile_cols, tile_rows,
    // b_col_step, b_row_step, b_tile_cols); per-core args core_start_tile, core_flat_tiles, c0, r0, b_page0, the
    // max_lead_groups (ext, stride, idx) triples, held b's run_pos0, run_len, then the column walk's a_page0 (the
    // core's first a page; the walker's c0 / r0 / b_page0 are then column-walk coordinates). Every runtime-arg read
    // sits between kernel entry and the first DRAM read, so only what this b source uses is read (no b: no walker;
    // the lead triples lazily, on the walker's first carry; the run structure only when held).
    static_assert(max_lead_groups == ::aten_binary::MAX_B_LEAD_GROUPS, "aten_binary: lead-group width");
    const uint32_t a_addr = get_common_arg_val<uint32_t>(rcm::A_ADDR);
    const uint32_t core_start_tile = get_arg_val<uint32_t>(rrt::CORE_START_TILE);
    const uint32_t core_flat_tiles = get_arg_val<uint32_t>(rrt::CORE_FLAT_TILES);
    [[maybe_unused]] uint32_t b_addr = 0;

    BWalker<max_lead_groups> walker;
    if constexpr (b_source != B_SOURCE_NONE) {
        b_addr = get_common_arg_val<uint32_t>(rcm::B_ADDR);
        walker.tile_cols = get_common_arg_val<uint32_t>(rcm::TILE_COLS);
        walker.tile_rows = get_common_arg_val<uint32_t>(rcm::TILE_ROWS);
        const uint32_t b_col_step = get_common_arg_val<uint32_t>(rcm::B_COL_STEP);
        const uint32_t b_row_step = get_common_arg_val<uint32_t>(rcm::B_ROW_STEP);
        const uint32_t b_tile_cols = get_common_arg_val<uint32_t>(rcm::B_TILE_COLS);
        walker.c = get_arg_val<uint32_t>(rrt::C0);
        walker.r = get_arg_val<uint32_t>(rrt::R0);
        walker.b_page = get_arg_val<uint32_t>(rrt::B_PAGE0);
        walker.lead_arg_base = rrt::LEADS;
        walker.leads_loaded = false;
        walker.col_step = b_col_step;
        walker.row_rewind = b_col_step * walker.tile_cols;
        walker.row_step = b_row_step * b_tile_cols;
        walker.img_rewind = walker.row_step * walker.tile_rows;
    }
    // Held b's runs: the core's first tile's position inside its run, and the run length (flat tiles sharing one b
    // page).
    [[maybe_unused]] uint32_t run_pos = 0;
    [[maybe_unused]] uint32_t run_len = 0;
    if constexpr (b_source == B_SOURCE_HELD) {
        run_pos = get_arg_val<uint32_t>(rrt::RUN_POS0);
        run_len = get_arg_val<uint32_t>(rrt::RUN_LEN);
    }
    if constexpr (col_walk) {
        walker.a_page = get_arg_val<uint32_t>(rrt::A_PAGE0);
    }

    const uint32_t page_bytes = get_tile_size(cb_a_tiles);
    const auto a_accessor = TensorAccessor(a_args, a_addr, page_bytes);
    [[maybe_unused]] const auto b_accessor = TensorAccessor(b_args, b_addr, page_bytes);

    const Noc noc;  // this RISC-V's default NoC: the one the plain page reads issue on
    // Both NoCs (header): this core sends a quarter of its reads on the other NoC through that NoC's read command
    // buffer. Every core of a pipelined program splits; in a 1-2 tile/core program the extra-tile (critical) cores do
    // not.
    const uint8_t noc_def = noc.get_noc_id();
    const Noc noc_other(static_cast<uint8_t>(1 - noc_def));
    const bool split = noc_split && (pipelined_push || core_flat_tiles < block_tiles);
    auto read_noc = [&](uint32_t t, uint32_t q_slot) -> uint8_t {
        return (split && noc_quarter(t) == q_slot) ? noc_other.get_noc_id() : noc_def;
    };
    if (split && !pipelined_push) {
        // The single-barrier path counts its reads: in dedicated mode the firmware re-syncs only this RISC's own NoC's
        // counters at entry, so start the other NoC's read count from its NIU (the writer issues no reads there).
        noc_reads_num_issued[noc_other.get_noc_id()] =
            NOC_STATUS_READ_REG(noc_other.get_noc_id(), NIU_MST_RD_RESP_RECEIVED);
    }

    // Held b: the b ring's write cursor. Runs start at any a position, so b slots do not line up with a's blocks and
    // a block's b slots may wrap the ring: each slot address wraps by hand and each slot is pushed on its own (a
    // multi-page push must not cross the ring's end). The CB's write pointer is the ring base at kernel entry.
    [[maybe_unused]] const uint32_t b_ring_base = b_source == B_SOURCE_HELD ? get_write_ptr(cb_b_tiles) : 0;
    [[maybe_unused]] const uint32_t b_ring_end = b_ring_base + ring_pages * page_bytes;
    [[maybe_unused]] uint32_t b_slot_l1 = b_ring_base;
    [[maybe_unused]] uint32_t b_slots_unpushed = 0;
    [[maybe_unused]] uint8_t sub_runs[block_tiles];  // held b: runs (b slots) started in each sub-block of the block
    auto push_b_slots = [&](uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            cb_push_back(cb_b_tiles, 1);
        }
        b_slots_unpushed -= n;
    };

    // ---- load_block over this core's range ----
    const uint32_t core_end_tile = core_start_tile + core_flat_tiles;
    for (uint32_t block_start = core_start_tile; block_start < core_end_tile; block_start += block_tiles) {
        const uint32_t block_extent =
            (core_end_tile - block_start < block_tiles) ? (core_end_tile - block_start) : block_tiles;

        {
            MaybeDeviceZoneScope("reader_reserve");
            cb_reserve_back(cb_a_tiles, block_extent);
            if constexpr (b_source == B_SOURCE_PAGED) {
                cb_reserve_back(cb_b_tiles, block_extent);  // one b tile per a tile
            }
        }
        uint32_t a_l1 = get_write_ptr(cb_a_tiles);
        [[maybe_unused]] uint32_t b_l1 = b_source == B_SOURCE_PAGED ? get_write_ptr(cb_b_tiles) : 0;

        // Every read of the block issued back to back, a and b interleaved per tile, the block's sub-blocks of
        // `subblock_tiles` each under their own trid. Sub-block k is retired and pushed as soon as it lands, so compute
        // starts on it while the later sub-blocks are still on the wire.
        // Row trim: a block's CB slots are on their first use iff the block lies in the core's first ring pass
        // (blocks start at multiples of block_tiles and the ring holds whole blocks).
        [[maybe_unused]] const bool fresh_slots = block_start - core_start_tile < ring_pages;
        uint32_t trid = 1;
        {
            MaybeDeviceZoneScope("reader_issue");
            for (uint32_t s0 = 0; s0 < block_extent; s0 += subblock_tiles, ++trid) {
                if constexpr (pipelined_push) {
                    dfl::set_read_trid(noc, trid);
                    if (split) {
                        dfl::set_read_trid(noc_other, trid);  // trid counters are per NIU
                    }
                }
                const uint32_t s_end = (block_extent - s0 < subblock_tiles) ? block_extent : s0 + subblock_tiles;
                [[maybe_unused]] const uint32_t a_l1_sub = a_l1;
                [[maybe_unused]] const uint32_t b_l1_sub = b_l1;
                if constexpr (b_source == B_SOURCE_HELD) {
                    sub_runs[trid - 1] = 0;
                }
                for (uint32_t j = s0; j < s_end; ++j) {
                    if constexpr (b_source == B_SOURCE_HELD) {
                        // The run's first tile brings the run's b page, read straight into the next b slot ahead of
                        // the tile's a read (b is the long pole: measured, issuing it after a is slower); compute
                        // holds it for the whole run and pops it at the run's end (compute kernel: run loop).
                        if (run_pos == 0 || block_start + j == core_start_tile) {
                            cb_reserve_back(cb_b_tiles, ++b_slots_unpushed);
#ifndef ATEN_BINARY_ABLATE_B
                            const uint8_t bn = read_noc(block_start + j, Q_B);
                            BRead::read(b_accessor.get_noc_addr(walker.b_page, 0, bn), b_slot_l1, bn);
#endif
                            b_slot_l1 += page_bytes;
                            if (b_slot_l1 == b_ring_end) {
                                b_slot_l1 = b_ring_base;
                            }
                            ++sub_runs[trid - 1];
                        }
                        if (++run_pos == run_len) {
                            run_pos = 0;
                        }
                    }
#ifndef ATEN_BINARY_ABLATE_DM
                    {
                        // The NoC split keys on the walk position (block_start + j), not the page: in the column walk a
                        // core's column sits in one bank, and the walk position still rotates it over both NoCs.
                        const uint8_t an = read_noc(block_start + j, Q_A);
                        const uint32_t a_page = col_walk ? walker.a_page : block_start + j;
                        if constexpr (trim_rows > 0) {
                            Trim::read(a_accessor.get_noc_addr(a_page, 0, an), a_l1, an);
                        } else {
                            noc_async_read_page(a_page, a_accessor, a_l1, 0, an);
                        }
                    }
#endif
#ifndef ATEN_BINARY_ABLATE_B
                    if constexpr (b_source == B_SOURCE_PAGED) {
                        const uint8_t bn = read_noc(block_start + j, Q_B);
                        if constexpr (b_bcast != BCAST_NONE) {
                            BRead::read(b_accessor.get_noc_addr(walker.b_page, 0, bn), b_l1, bn);
                        } else if constexpr (b_row_trimmed) {
                            Trim::read(b_accessor.get_noc_addr(walker.b_page, 0, bn), b_l1, bn);
                        } else {
                            noc_async_read_page(walker.b_page, b_accessor, b_l1, 0, bn);
                        }
                    }
#endif
                    a_l1 += page_bytes;
                    if constexpr (b_source == B_SOURCE_PAGED) {
                        b_l1 += page_bytes;
                    }
                    if constexpr (col_walk) {
                        walker.advance_col();
                    } else if constexpr (b_source != B_SOURCE_NONE) {
                        walker.advance();
                    }
                }
#ifndef ATEN_BINARY_ABLATE_DM
                if constexpr (trim_rows > 0) {
                    // After the sub-block's DRAM reads are in flight, under the same trid: the fill's local loopback
                    // reads land long before the DRAM rows, and the two write disjoint bytes of each slot.
                    if (fresh_slots) {
                        for (uint32_t j = 0; j < s_end - s0; ++j) {
                            Trim::zero_padding(noc, a_l1_sub + j * page_bytes);
                            if constexpr (b_row_trimmed) {
                                Trim::zero_padding(noc, b_l1_sub + j * page_bytes);
                            }
                        }
                    }
                }
#endif
            }
        }  // reader_issue

        MaybeDeviceZoneScope("reader_wait");
        if constexpr (pipelined_push) {
            dfl::set_read_trid(noc, 0);  // restore untagged, as the firmware expects
            if (split) {
                dfl::set_read_trid(noc_other, 0);
            }
            // A trid's outstanding counter only counts a read once the command buffer has issued it (see the trid note
            // at the top): let the block's last read issue before polling any trid.
            while (!noc_cmd_buf_ready(noc_def, read_cmd_buf)) {
            }
            if (split) {
                while (!noc_cmd_buf_ready(noc_other.get_noc_id(), read_cmd_buf)) {
                }
            }
            trid = 1;
            for (uint32_t s0 = 0; s0 < block_extent; s0 += subblock_tiles, ++trid) {
                const uint32_t n = (block_extent - s0 < subblock_tiles) ? block_extent - s0 : subblock_tiles;
                dfl::async_read_barrier_with_trid(noc, trid);
                if (split) {
                    dfl::async_read_barrier_with_trid(noc_other, trid);
                }
                cb_push_back(cb_a_tiles, n);
                if constexpr (b_source == B_SOURCE_PAGED) {
                    cb_push_back(cb_b_tiles, n);
                } else if constexpr (b_source == B_SOURCE_HELD) {
                    push_b_slots(sub_runs[trid - 1]);
                }
            }
        } else {
            noc_async_read_barrier();  // one barrier per block: a reads (+ b reads)
            if (split) {
                noc_async_read_barrier(noc_other.get_noc_id());
            }
            cb_push_back(cb_a_tiles, block_extent);
            if constexpr (b_source == B_SOURCE_HELD) {
                push_b_slots(b_slots_unpushed);
            } else if constexpr (b_source == B_SOURCE_PAGED) {
                cb_push_back(cb_b_tiles, block_extent);
            }
        }
    }
#if ASSERT_ENABLED
    // Builds with kernel asserts (watcher / lightweight asserts) check at kernel end that this RISC's NoC counters
    // match the NIUs', which also count the writer's NoC0 writes: wait until the writer has every write acknowledged
    // (its done flag, host semaphore ATEN_BINARY_DONE_SEM), then re-sync this RISC's counters (the sharing protocol of
    // DataMovement1XXConfig::dedicated_noc_sharing).
    if (split) {
        volatile tt_l1_ptr uint32_t* done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ATEN_BINARY_DONE_SEM));
        while (*done == 0) {
            invalidate_l1_cache();
        }
        ncrisc_noc_counters_init();
    }
#endif
}
