// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf 2 / I9 (graduated from perf_experiments/few_tile_split, variant h2r) — ROW-BAND work units. The op's unit is one
// output tile; a call with fewer output tiles than cores leaves cores idle while the busy ones are pick-bound
// (smaller_index: 16 tiles on 16 cores, 1024 picks per tile). Here (named CT arg bands > 1) every output tile is split
// into `bands` row bands of band_rows rows (br divides 16: a band lies in one tile half) and the unit is one band: unit
// u -> virtual key key' = u / inner = key * bands + band, i = u % inner (the op's walk, inner unchanged). A band's unit
// stages only the band's rows of its x block (cols: of x's tile row; outer: of the A tiles; rows: the whole tile column
// — the gathered axis is the rows), reads only the band's index rows, picks them (5 pickers split the band's 2 * nb
// face rows) and writes only the band's rows of the output tile (+ the tile's padding rows when it holds the last valid
// row). The stage keeps the op's layout (half buffers / whole tiles), partly filled, so the pick addressing is
// unchanged. bands = 1 compiles to the op's program exactly (the control variant). Host (_gather_program_descriptor /
// _gather_bands, variant h2r): two bands of the valid rows (halves when vr > 16) on a rectangle of >= units cores.
// Measured (Blackhole p150b, device ns): smaller_index 5505 -> 4557 (medians of 3), attn_topk f32 8564 -> 7534,
// gather_rank5 4867 -> 4118; many-tile cells flat or better. Raw NoC (no new helper bypass): a band moves a BYTE RANGE
// of a tile page (its face-row runs at an offset): the index / stage reads are noc_async_read of
// TensorAccessor::get_noc_addr(page, offset) (as the op's stage spans already are) and the writer's band writes /
// padding zeros are noc_async_write / Noc::async_write_zeros of row runs of the cb_out page (as the op's sparse-writes
// pieces already are) — no kernel_lib helper moves a sub-page byte range of a tile.
//
// Perf 2 / I6 (graduated from perf_experiments/group_shared_stage, variant slice_split_late): a GROUP-SHARED stage.
// Cores whose blocks stage the same x block (cols: x tile row; rows: x tile column; outer: the A tiles at one tile
// position) form a group (a contiguous range of the walk, any shape: host _group_plan). Each member reads only its
// slice of the stage's units from DRAM, then unicast-writes that slice into the same bytes of every peer's cb_stage
// slot (NoC writes, one write barrier) and counts it on the peer's slot semaphore; a member's stage is complete when
// its own slice landed and its P - 1 peers' counts arrived. DRAM reads one copy of the stage per group instead of one
// per core (sort_values 17.98 -> 11.65 us). Only blocks whose cb_stage slot is FRESH (block ordinal n < stage_depth:
// never used before in the call) are shared, so a peer's write can never land in a slot still being picked; every push
// happens in the prologue, before any remote wait (deadlock-free: a member waits only on its own DRAM reads and write
// acks before its pushes). Split pushes: this reader (NoC0) pushes to the peers whose route is shorter on NoC0, the
// writer (BRISC, NoC1, idle until the stage lands) to the rest after a local "slice landed" flag. The index prologue is
// issued only once this core's first shared slice landed (the index reads queue at DRAM behind the slices, not ahead).
// A program with no group (gs_share = 0) compiles all of it out. The R5 shared row (one key over the whole rectangle:
// a root gather + one multicast) is the other shared realization; a program uses at most one.
//
// Raw NoC (helper bypass, justification, measured): ttnn.Mcast / McastArgs binds ONE sender per receiver group and
// partitions the receivers into EQUAL consecutive groups; here every member of a group is a sender (an all-gather of
// slices) and the groups are unequal walk ranges (sort_values: 8 x 10, 14, 16 cores), so the slice pushes are
// noc_async_write + noc_semaphore_inc to each peer. The helper-shaped arrangement (one owner per group sends the whole
// stage) measured 16 464 ns vs 11 654 ns for the slice all-gather on sort_values.
//
// Perf 1 (graduated from perf_experiments/pick_loop): the op's gather_reader.cpp + more pickers per output tile.
// Changes vs the op:
//   - the reader picks face rows [0, cum1 * 2vr / 256) of each tile (pick_rows) instead of face column 0;
//   - with num_trisc > 0 it publishes tile k as ready (stage + index landed, cb_out page reserved) on CB cb_ready's
//     tiles_received stream register (reset by firmware every launch) for the TRISC pickers (gather_trisc.cpp).
//
// aten_gather / gather (R2) — READER (NCRISC, NoC0) of the three gather regimes (gather_common.hpp): every output
// element picks one element of x by its own index entry, along cols (gather_cols_staged_row), rows (gather_rows) or an
// outer dim (gather_outer). Work unit: one output tile; a block = this core's units that share one stage.
//
// Per block (the stage is shared by every output tile of the block and never re-read per output tile):
//   stage_row_block   (cols; rows / outer: the tile column / the A tiles at one tile position) the block's x tiles
//                     into one cb_stage page, behind the page's transaction id; cols stages only the face rows of the
//                     output's valid rows (one span per tile half, or two face-row reads per half in a compact stage);
//                     with stage_depth = 2 the next block's stage is on the wire while this block is picked.
//                     Shared realization (R5, gather_cols_shared_row: the host attaches the `stage_mcast` channel
//                     when one x tile row feeds every core of the rectangle): this core reads only its slice of the
//                     row's (tile half, tile) units into its place in the resident row buffer; the slices are
//                     gathered on one root core (unicast writes + a semaphore count) and the root multicasts the
//                     whole row once (share_stage_row). The index prefetch is already on the wire, so it hides
//                     behind the wait.
// Per output tile (streamed):
//   fetch_index_block the index tile at the output's position (its valid face rows) into a cb_idx page, idx_depth
//                     tiles ahead, one transaction id per page; pushed once landed (the writer picks from it too).
//   pick_block        RISC picks of this RISC's range of the tile's 2 * vr face rows (pick_rows, host split points)
//                     from the stage into a cb_out page; the writer and (Perf 1, tiles of >= 2 valid rows) the three
//                     TRISCs pick their ranges into the same page (disjoint bytes) — the reader publishes the tile
//                     ready on cb_ready's stream counter for the TRISCs; the writer waits for every picker, zeroes the
//                     padding rows and writes the tile.
//
// The reader reads cb_stage and cb_idx pages after pushing them: safe because it only re-reserves a slot (program
// order) after its own picks from that slot are done, and the writer pops a slot only after its own picks.
//
// Helpers: dataflow_kernel_lib::set_read_trid / async_read_barrier_with_trid tag and retire the reads (the barrier
// also invalidates this RISC's L1 cache). The picks are RISC loads / stores (bits never pass a float path; a NoC move
// carries only 16-B-aligned pieces, an element is 2 or 4 bytes); no kernel_lib helper copies single elements.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "gather_common.hpp"
#include "gather_group_share.hpp"
#include "aten_gather_args.hpp"

using namespace gather;

// stage_row_block's shared realization, phase A's second half (after this core's slice reads landed). Concurrent
// multicasts into one rectangle reserve the same multicast path and serialize badly (measured: 110 slice multicasts
// 572 us, one at a time 221 us), so the row is assembled on ONE root core and multicast ONCE:
//   non-root: unicast its slice to the same bytes of the root's row buffer, then (write acked) count it on the
//             root's gather semaphore; wait for the root's multicast of the whole row;
//   root:     wait until the P - 1 other slices have landed, then multicast the whole row to the rectangle (the
//             fixed sender of the stage_mcast channel; no handshake: the buffer is fresh and never reused in the call).
// Every non-root finishes its own write before it blocks (deadlock-free). A template so the inactive channel (staged
// realization) is never instantiated.
template <typename StageMcast>
FORCE_INLINE void share_stage_row(
    const StageMcast& mcast,
    const Noc& noc,
    uint32_t row,
    uint32_t row_bytes,
    uint32_t slice,
    uint32_t slice_bytes,
    uint32_t root_x,
    uint32_t root_y,
    uint32_t gather_sem,
    uint32_t gathered) {
    if constexpr (StageMcast::active) {
        if (gathered != 0) {  // the root
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_sem), gathered);
            auto sender = mcast.sender(noc);
            sender.send(row, row, row_bytes);
        } else {
            noc_async_write(slice, get_noc_addr(root_x, root_y, slice, noc.get_noc_id()), slice_bytes);
            noc_async_write_barrier();  // the slice landed before it is counted
            noc_semaphore_inc(get_noc_addr(root_x, root_y, gather_sem, noc.get_noc_id()), 1);
            auto receiver = mcast.receiver(noc);
            receiver.receive();
        }
        invalidate_l1_cache();  // the other slices were written by the NoC
    }
}

void kernel_main() {
    namespace ct = ::aten_gather::gather_staged::reader_ct;
    namespace common = ::aten_gather::gather_staged::reader_common;
    namespace rt = ::aten_gather::gather_staged::reader_rt;
    // ---- compile-time args ----
    constexpr uint32_t regime = get_compile_time_arg_val(ct::REGIME);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(ct::CB_IDX);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::CB_STAGE);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t idx_depth = get_compile_time_arg_val(ct::IDX_DEPTH);      // cb_idx pages (knob)
    constexpr uint32_t stage_depth = get_compile_time_arg_val(ct::STAGE_DEPTH);  // cb_stage pages (knob, 1 or 2)
    constexpr bool writer_picks = get_compile_time_arg_val(ct::WRITER_PICKS) != 0;
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t idx_page_bytes = get_compile_time_arg_val(ct::IDX_PAGE_BYTES);  // one index tile
    constexpr uint32_t stage_page_bytes = get_compile_time_arg_val(ct::STAGE_PAGE_BYTES);
    constexpr uint32_t landing_align = get_compile_time_arg_val(ct::LANDING_ALIGN);
    constexpr bool compact = get_compile_time_arg_val(ct::COMPACT) != 0;
    constexpr uint32_t max_reads_per_trid = get_compile_time_arg_val(ct::MAX_READS_PER_TRID);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(ct::INDEX_PAGE_BYTES);
    constexpr uint32_t pick_batch = get_compile_time_arg_val(ct::PICK_BATCH);  // elements per pick batch (knob)
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);    // valid columns of the last tile col
    constexpr uint32_t gather_sem_id = get_compile_time_arg_val(ct::GATHER_SEM_ID);  // shared stage: root counter
    // index tiles with at most this many valid rows read only their valid face rows (two runs) instead of one span
    constexpr uint32_t idx_face_rows_max = get_compile_time_arg_val(ct::IDX_FACE_ROWS_MAX);
    // sparse writes (Perf 1 I3): open the writer's padding gate once this core's first-stage reads have landed
    constexpr bool pad_gate = get_compile_time_arg_val(ct::PAD_GATE) != 0;
    constexpr uint32_t gate_sem_id = get_compile_time_arg_val(ct::GATE_SEM_ID);
    // Perf 1 / I4 (pick_loop): more pickers
    constexpr uint32_t cum1 = get_compile_time_arg_val(ct::CUM1);            // this RISC: face rows [0, cum1 2vr/256)
    constexpr uint32_t num_trisc = get_compile_time_arg_val(ct::NUM_TRISC);  // TRISC pickers (0: none)
    constexpr uint32_t cb_ready = get_compile_time_arg_val(ct::CB_READY);    // tiles ready for the TRISCs
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto index_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    // stage_row_block's shared realization (R5): present only when the host attached the channel
    constexpr auto stage_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("stage_mcast_ct_offset"),
        get_named_compile_time_arg_val("stage_mcast_rt_offset")>();
    constexpr bool stage_shared = decltype(stage_mcast)::active;
    static_assert(!stage_shared || regime == REGIME_COLS, "the shared row is a cols stage");
    // I6 group-shared stage (named CT args: absent = off)
    namespace named = ::aten_gather::named;
    constexpr bool gs_share = get_named_compile_time_arg_val(named::GS_SHARE) != 0;
    constexpr uint32_t gs_sem0 = get_named_compile_time_arg_val(named::GS_SEM0);        // slot s's counter: gs_sem0 + s
    constexpr uint32_t gs_landed0 = get_named_compile_time_arg_val(named::GS_LANDED0);  // slot s's slice landed
    static_assert(!(gs_share && stage_shared), "one shared realization per program");
    // I9 row bands (named CT args)
    constexpr uint32_t bands = get_named_compile_time_arg_val(named::BANDS);
    constexpr uint32_t br = get_named_compile_time_arg_val(named::BAND_ROWS);
    static_assert(bands >= 1 && (bands == 1 || (br >= 1 && FACE_HEIGHT % br == 0)));
    static_assert(bands == 1 || !(stage_shared || pad_gate), "the R5 shared row / sparse writes keep whole tiles");

    static_assert(regime <= REGIME_OUTER);
    static_assert(elem_bytes == 2 || elem_bytes == 4, "2- or 4-byte elements");
    static_assert(face_row_bytes == FACE_WIDTH * elem_bytes && face_bytes == FACE_HEIGHT * face_row_bytes);
    static_assert(tile_bytes == 4 * face_bytes);
    static_assert(idx_depth >= 1 && (stage_depth == 1 || stage_depth == 2));
    static_assert(idx_depth + stage_depth <= NOC_MAX_TRANSACTION_ID, "one trid per cb_idx page and cb_stage page");
    static_assert(max_reads_per_trid >= 1 && max_reads_per_trid <= NOC_MAX_TRANSACTION_ID_COUNT);
    static_assert(landing_align % NOC_DRAM_READ_ALIGNMENT_BYTES == 0, "stage slots honor the DRAM read rule");
    static_assert(stage_page_bytes % landing_align == 0 && idx_page_bytes % landing_align == 0);
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE && idx_page_bytes <= NOC_MAX_BURST_SIZE, "one packet per read");
    static_assert(ids_face_row_bytes == FACE_WIDTH * sizeof(int32_t));
    static_assert(idx_face_rows_max <= FACE_HEIGHT, "the two face-row runs cover faces 0 / 1 only");

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common::INDEX_ADDR);
    const Geometry g = Geometry::load_split(rt::GEOMETRY, common::GEOMETRY_SHARED);
    // shared stage: this core's slice [slice_first, slice_first + slice_units) of the row's units u = h * X + s
    // (tile half h, x tile s; a unit is 2 * face_stride bytes at u * 2 * face_stride of the row buffer)
    const uint32_t slice_first = get_arg_val<uint32_t>(rt::SLICE_FIRST);
    const uint32_t slice_units = get_arg_val<uint32_t>(rt::SLICE_UNITS);
    const uint32_t root_x = get_common_arg_val<uint32_t>(common::ROOT_X);  // the root core (NoC coordinates)
    const uint32_t root_y = get_common_arg_val<uint32_t>(common::ROOT_Y);
    const uint32_t gathered = get_arg_val<uint32_t>(rt::GATHERED);  // root: P - 1 slices to wait for; else 0
    // I6: per block ordinal j < 2 (its fresh cb_stage slot j): the group's participants [p0, p1) (walk positions; the
    // common RT args hold their NoC coordinates), the first participant's slot for the key (the rest use slot 0), and
    // this core's slice [u0, u0 + nu) of the stage's units. p1 - p0 >= 2: shared.
    uint32_t gs_me = 0;
    GsBlock gsb[::aten_gather::GS_BLOCKS] = {};
    if constexpr (gs_share) {  // a program with no group loads none of these words
        gs_me = get_arg_val<uint32_t>(rt::GS_ME);
        for (uint32_t j = 0; j < ::aten_gather::GS_BLOCKS; ++j) {
            gsb[j] = GsBlock::load(rt::GS_BLOCK0 + GsBlock::WORDS * j);
        }
    }
    auto gs_shared = [&](uint32_t n) -> bool {
        return gs_share && n < ::aten_gather::GS_BLOCKS && gsb[n].p1 - gsb[n].p0 >= 2;
    };
    if (g.core_num == 0) {
        return;  // the host never leaves a core of a shared stage without output tiles
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const Noc noc;  // NoC0
    const uint32_t end = g.core_first + g.core_num;

    // ---- fetch_index_block: sliding window of idx_depth cb_idx pages, trids 1..idx_depth ----
    const uint32_t idx_base = get_write_ptr(cb_idx);
    uint32_t idx_issued = 0;
    uint32_t idx_pushed = 0;
    auto issue_idx = [&]() {
        const uint32_t ahead = idx_issued - idx_pushed;  // pages reserved but not yet pushed
        cb_reserve_back(cb_idx, ahead + 1);
        const uint32_t slot = idx_issued % idx_depth;
        const uint32_t u = g.core_first + idx_issued;
        const uint32_t kp = u / g.inner;  // I9: key' = key * bands + band
        const uint32_t i = u - kp * g.inner;
        const uint32_t key = kp / bands;
        const uint32_t vr = valid_rows(g, tile_row<regime>(g, key, i));
        const uint64_t src = index_acc.get_noc_addr(out_page<regime>(g, key, i));
        const uint32_t dst = idx_base + slot * idx_page_bytes;
        dataflow_kernel_lib::set_read_trid(noc, slot + 1);
        if constexpr (bands > 1) {  // the band's index rows: face 2h rows j0..j0+nb-1, face 2h + 1 rows j0..j0+nb-1
            const Band bd = band_rows<bands, br>(vr, kp - key * bands);
            if (bd.nb != 0) {
                const uint32_t off = (bd.r0 >> 4) * 2 * ids_face_bytes + (bd.r0 & 15) * ids_face_row_bytes;
                // one span: the rows between the two runs ride along (two exact reads measured slower)
                noc_async_read<idx_page_bytes>(src + off, dst + off, ids_face_bytes + bd.nb * ids_face_row_bytes);
            }
        } else if (vr <= idx_face_rows_max) {  // two face-row runs: face 0 rows 0..vr-1 and face 1 rows 0..vr-1
            noc_async_read<idx_page_bytes>(src, dst, vr * ids_face_row_bytes);
            noc_async_read<idx_page_bytes>(src + ids_face_bytes, dst + ids_face_bytes, vr * ids_face_row_bytes);
        } else {  // one span of the valid face rows: face 0 .. face 1 row vr - 1, or face 0 .. face 3 row vr - 17
            const uint32_t bytes = vr <= FACE_HEIGHT ? ids_face_bytes + vr * ids_face_row_bytes
                                                     : 3 * ids_face_bytes + (vr - FACE_HEIGHT) * ids_face_row_bytes;
            noc_async_read<idx_page_bytes>(src, dst, bytes);
        }
        ++idx_issued;
    };

    // ---- stage_row_block (and its rows / outer twins): one cb_stage page per block, trids after the idx ones ----
    const uint32_t stage_base = get_write_ptr(cb_stage);
    uint32_t stage_issued = 0;
    uint32_t stage_pushed = 0;
    auto stage_trid = [](uint32_t n) { return idx_depth + 1 + n % stage_depth; };
    auto stage_slot = [&](uint32_t n) { return stage_base + (n % stage_depth) * stage_page_bytes; };
    auto issue_stage = [&](const Block& b) {
        const bool gs = gs_shared(stage_issued);
        const uint32_t gs_u0 = gs ? gsb[stage_issued].u0 : 0;
        const uint32_t gs_u1 = gs ? gsb[stage_issued].u0 + gsb[stage_issued].nu : 0;
        const uint32_t ahead = stage_issued - stage_pushed;
        {
            MaybeDeviceZoneScope("ga_stage_reserve");  // back-pressure: the writer still holds the slot
            cb_reserve_back(cb_stage, ahead + 1);
        }
        // the issue loop; it includes the per-trid waits every max_reads_per_trid reads (a long stage is paced by them)
        MaybeDeviceZoneScope("ga_stage_issue");
        const uint32_t slot = stage_slot(stage_issued);
        const uint32_t trid = stage_trid(stage_issued);
        dataflow_kernel_lib::set_read_trid(noc, trid);
        uint32_t reads = 0;
        auto read = [&](uint32_t page, uint32_t offset, uint32_t dst, uint32_t bytes) {
            if (reads == max_reads_per_trid) {  // the per-trid outstanding counter must not overflow
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                reads = 0;
            }
            noc_async_read<tile_bytes>(x_acc.get_noc_addr(page, offset), dst, bytes);
            ++reads;
        };
        const uint32_t key = b.key / bands;  // I9: b.key is key' = key * bands + band
        const uint32_t first = stage_first_page<regime>(g, key);
        const uint32_t vr = valid_rows(g, tile_row<regime>(g, key, b.i0));  // cols / outer: one tile row per block
        if constexpr (bands > 1 && regime != REGIME_ROWS) {
            // I9: only the band's rows [r0, r0 + nb) (one tile half h, face rows j0..j0+nb-1) of every stage tile
            const Band bd = band_rows<bands, br>(vr, b.key - key * bands);
            const uint32_t h = bd.r0 >> 4;
            const uint32_t roff = (bd.r0 & 15) * face_row_bytes;
            const uint32_t src = 2 * h * face_bytes + roff;  // face 2h row j0: congruent with its stage place
            const uint32_t nbytes = bd.nb * face_row_bytes;
            if constexpr (regime == REGIME_COLS) {
                const StageView sv =
                    stage_view<regime, elem_bytes, face_row_bytes, face_bytes, tile_bytes, landing_align, compact>(
                        slot, vr, g.x_col_tiles);
                // the units of half h: [h * X, (h + 1) * X); shared: this core's slice [gs_u0, gs_u1) of them
                const uint32_t lo = h * g.stage_count;
                const uint32_t u0 = gs ? gs_u0 : lo;
                const uint32_t u1 = gs ? gs_u1 : lo + g.stage_count;
                const uint32_t s0 = u0 > lo ? u0 - lo : 0;
                const uint32_t s1 = u1 > lo ? (u1 - lo < g.stage_count ? u1 - lo : g.stage_count) : 0;
                for (uint32_t s = (bd.nb != 0 ? s0 : s1); s < s1; ++s) {
                    const uint32_t dst = sv.half[h] + s * 2 * sv.face_stride + roff;
                    if (sv.face_stride == face_bytes) {  // one span: face 2h rows j0.. -> face 2h+1
                        read(first + s, src, dst, face_bytes + nbytes);
                    } else {  // the band's rows of each face (compact)
                        read(first + s, src, dst, nbytes);
                        read(first + s, src + face_bytes, dst + sv.face_stride, nbytes);
                    }
                }
            } else {  // outer: tile s at slot + s * tile_bytes, the band's rows of its faces 2h / 2h + 1
                const uint32_t s0 = gs ? gs_u0 : 0;
                const uint32_t s1 = gs ? gs_u1 : g.stage_count;
                for (uint32_t s = (bd.nb != 0 ? s0 : s1); s < s1; ++s) {
                    const uint32_t dst = slot + s * tile_bytes + src;
                    read(first + s * g.stage_stride, src, dst, face_bytes + nbytes);
                }
            }
        } else if constexpr (regime == REGIME_COLS) {
            const StageView sv =
                stage_view<regime, elem_bytes, face_row_bytes, face_bytes, tile_bytes, landing_align, compact>(
                    slot, vr, g.x_col_tiles);
            // the row's units u = h * X + s (tile half h, x tile s) to read: all of them (staged), or this core's
            // slice [slice_first, slice_first + slice_units) (shared: the rest arrives from the root's multicast)
            const uint32_t u0 = stage_shared ? slice_first : (gs ? gs_u0 : 0);
            const uint32_t u1 = stage_shared ? slice_first + slice_units : (gs ? gs_u1 : sv.halves * g.stage_count);
            for (uint32_t h = 0; h < sv.halves; ++h) {
                const uint32_t lo = h * g.stage_count;  // [s0, s1): the units of [u0, u1) in half h (may be empty)
                const uint32_t s0 = u0 > lo ? u0 - lo : 0;
                const uint32_t s1 = u1 > lo ? (u1 - lo < g.stage_count ? u1 - lo : g.stage_count) : 0;
                const uint32_t nr = vr - h * FACE_HEIGHT < FACE_HEIGHT ? vr - h * FACE_HEIGHT : FACE_HEIGHT;
                const uint32_t src = 2 * h * face_bytes;  // face 2h row 0: 64-B congruent with its slot
                for (uint32_t s = s0; s < s1; ++s) {
                    const uint32_t dst = sv.half[h] + s * 2 * sv.face_stride;
                    if (sv.face_stride == face_bytes) {  // one span: face 2h, then face 2h + 1 rows 0..nr-1
                        read(first + s, src, dst, face_bytes + nr * face_row_bytes);
                    } else {  // compact: the nr valid face rows of each face
                        read(first + s, src, dst, nr * face_row_bytes);
                        read(first + s, src + face_bytes, dst + sv.face_stride, nr * face_row_bytes);
                    }
                }
            }
        } else {
            uint32_t bytes = tile_bytes;
            if constexpr (regime == REGIME_OUTER) {
                if (vr <= FACE_HEIGHT) {  // only faces 0 / 1 rows < vr are picked
                    bytes = face_bytes + vr * face_row_bytes;
                }
            }
            const uint32_t s0 = gs ? gs_u0 : 0;
            const uint32_t s1 = gs ? gs_u1 : g.stage_count;
            for (uint32_t s = s0; s < s1; ++s) {
                read(first + s * g.stage_stride, 0, slot + s * tile_bytes, bytes);
            }
        }
        ++stage_issued;
    };

    // ---- I6: land this core's slice of block n's stage and push it to every peer of the group ----
    // the slice is the contiguous bytes [u0, u0 + nu) * unit_bytes of the slot in every regime (cols: unit u = h * X +
    // s at half[h] + s * 2 * face_stride = stage + u * 2 * face_stride; rows / outer: tile s at stage + s * tile_bytes)
    bool idx_started = false;
    auto idx_prologue = [&]() {
        MaybeDeviceZoneScope("ga_idx_prologue");
        for (uint32_t k = 0; k < idx_depth && k < g.core_num; ++k) {
            issue_idx();
        }
        idx_started = true;
    };
    auto gs_push = [&](uint32_t n) {
        {
            MaybeDeviceZoneScope("gs_slice_wait");  // this core's slice landed from DRAM
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, stage_trid(n));
        }
        if (!idx_started) {  // the index reads queue at DRAM behind every core's slice, not ahead of it
            idx_prologue();
        }
        // the writer pushes its (NoC1) peers' copies from the landed slice (a local flag)
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gs_landed0 + n)) = 1;
        MaybeDeviceZoneScope("gs_push");  // the slice's writes to this RISC's (NoC0) peers, their acks, the counts
        gs_push_slice<0u>(noc, gsb[n], gs_me, stage_slot(n), stage_base, stage_page_bytes, gs_sem0, common::NOC_TABLE);
    };

    // ---- schedule ----
    if constexpr (!gs_share) {
        idx_prologue();
    }
    issue_stage(block_at(g, g.core_first, end));
    if constexpr (gs_share) {
        // a shared second block (fresh slot 1) goes on the wire now, so its push does not wait for block 0's picks;
        // then every shared block's slice is landed and pushed before any wait on a peer
        const Block b0 = block_at(g, g.core_first, end);
        const uint32_t u1 = g.core_first + b0.len;
        if (stage_depth >= 2 && u1 < end && gs_shared(1)) {
            issue_stage(block_at(g, u1, end));
        }
        if (gs_shared(0)) {
            gs_push(0);
        }
        if (stage_issued >= 2 && gs_shared(1)) {
            gs_push(1);
        }
        if (!idx_started) {  // no shared block on this core
            idx_prologue();
        }
    }
    uint32_t k = 0;  // output tiles of this core so far
    for (uint32_t u = g.core_first; u < end;) {
        const Block b = block_at(g, u, end);
        const uint32_t next_u = u + b.len;
        if constexpr (stage_depth >= 2) {
            if (next_u < end && stage_issued == stage_pushed + 1) {  // the next block's stage on the wire
                issue_stage(block_at(g, next_u, end));
            }
        }
        const uint32_t stage = stage_slot(stage_pushed);
        const uint32_t bkey = b.key / bands;  // I9: the block's real key and band
        const uint32_t band = b.key - bkey * bands;
        const uint32_t vr_block = valid_rows(g, tile_row<regime>(g, bkey, b.i0));
        const StageView sv =
            stage_view<regime, elem_bytes, face_row_bytes, face_bytes, tile_bytes, landing_align, compact>(
                stage, vr_block, g.x_col_tiles);
        if (gs_shared(stage_pushed)) {
            MaybeDeviceZoneScope("ga_stage_wait");  // I6: the P - 1 peers' slices are in (this core's own landed)
            const GsBlock& gb = gsb[stage_pushed];
            noc_semaphore_wait(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gs_sem0 + stage_pushed)),
                gb.p1 - gb.p0 - 1);
            invalidate_l1_cache();  // the peers' slices were written by the NoC
        } else {
            MaybeDeviceZoneScope("ga_stage_wait");  // the stage's reads land (this core's slice when shared)
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, stage_trid(stage_pushed));
        }
        if constexpr (pad_gate) {
            if (stage_pushed == 0) {  // a local flag: the writer (same core) polls it
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gate_sem_id)) = 1;
            }
        }
        if constexpr (stage_shared) {  // one block per core: the whole row, assembled from every core's slice
            MaybeDeviceZoneScope("ga_stage_share");  // gather on the root + its one multicast
            const uint32_t unit_bytes = 2 * sv.face_stride;
            share_stage_row(
                stage_mcast,
                noc,
                stage,
                sv.halves * g.stage_count * unit_bytes,
                stage + slice_first * unit_bytes,
                slice_units * unit_bytes,
                root_x,
                root_y,
                get_semaphore(gather_sem_id),
                gathered);
        }
        cb_push_back(cb_stage, 1);
        ++stage_pushed;

        for (uint32_t t = 0; t < b.len; ++t, ++k) {
            // top up the index window: the read of tile k + idx_depth - 1 takes the slot of tile k - 1
            while (idx_issued < g.core_num && idx_issued < k + idx_depth) {
                issue_idx();
            }
            const uint32_t i = b.i0 + t;
            const uint32_t vr = valid_rows(g, tile_row<regime>(g, bkey, i));
            const Band bd = band_rows<bands, br>(vr, band);
            const uint32_t idx_slot = k % idx_depth;
            {
                MaybeDeviceZoneScope("ga_idx_wait");  // this tile's index lands (and the cb_out slot is free)
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, idx_slot + 1);
                cb_push_back(cb_idx, 1);  // the writer picks its faces from it meanwhile
                ++idx_pushed;
                cb_reserve_back(cb_out, 1);
            }
            if constexpr (num_trisc > 0) {
                // tile k is ready for the TRISC pickers: its stage and index landed (barriers above; the TRISCs fence
                // before reading), its cb_out page is reserved (the writer popped the page's previous tile)
                *get_cb_tiles_received_ptr(cb_ready) = k + 1;
            }

            const uint32_t idx_page = idx_base + idx_slot * idx_page_bytes;
            const uint32_t vc = gather::tile_cols<last_cols>(tile_col<regime>(g, bkey, i), g.out_col_tiles);
            const uint32_t out = get_write_ptr(cb_out);
            MaybeDeviceZoneScope("ga_pick");  // this RISC's picks of the tile (pure RISC work)
            pick_rows<
                regime,
                elem_bytes,
                face_row_bytes,
                face_bytes,
                tile_bytes,
                compact,
                ids_face_row_bytes,
                ids_face_bytes,
                pick_batch,
                last_cols>(idx_page, out, sv, bd.nb, 0, picker_bound(cum1, bd.nb), g.last, vc, bd.r0);
            cb_push_back(cb_out, 1);
        }
        if constexpr (stage_depth == 1) {
            if (next_u < end) {  // waits for the writer to release this block's stage
                issue_stage(block_at(g, next_u, end));
            }
        }
        u = next_u;
    }
    noc_async_read_barrier();
    if constexpr (stage_shared || gs_share) {
        noc_async_atomic_barrier();  // the gather count's / the peers' slot counts' increments
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
}
