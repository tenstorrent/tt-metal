// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs): matmul_piece + finish_piece, once per piece in transport
// order.
//
// matmul_piece: the piece's nominal CM x CN core block over nkb K-blocks of kb, fp32 DEST, into ONE caller-owned
//   fp32 cb_partial slot (TileRowMajor, row width CN; one reserve / one push of P = CM x CN per piece). On scatter -1
//   the in0 source of each K-block is the resident K-prefix (cb_shared_res) for the first nkb_res blocks and the
//   streamed K-suffix (cb_shared_str) after it. K-block outer, subblock inner: one matmul_block_k per (K-block,
//   subblock), packed with packer L1 accumulation (plainly for K-block 0). DEST sync (host plan, the caller's
//   dst_full_sync_en unless its subblock is unpack-bound): in half sync the pack of one subblock overlaps the math of
//   the next.
// finish_piece: by the piece's arrival count (host table): copy (chain start), add (relay / ring owner) or two adds
//   (line owner: the first arrival's sum goes back into cb_partial in place, fp32), every add in fp32 DEST, packed
//   bf16 into cb_finished. The caller waits / pops the inputs and reserves / pushes the output in whole slots
//   (P tiles) so every slot stays aligned.
// finish_lag L (host plan, cb_partial = L + 1 fp32 slots): 0 finishes each piece right after its matmul. L >= 1 lets
//   up to L pieces stay pending (matmul done, finish deferred) so a late arrival does not idle the FPU (and, through
//   the multicast feeds, its row / column): after each matmul the pending pieces whose arrival has landed (or that
//   have none) are finished oldest first, the rest are re-checked at every later K-block boundary of the next matmul,
//   and the oldest is finished blocking only when L pieces are pending. Finishes stay in piece order and the oldest
//   pending piece is always the front of cb_partial and of cb_land, so cb_finished, the hand-offs and the link
//   streams keep their order and every add is the lag-0 add (bit-identical). A line owner (two arrivals) is never
//   pending: its in-place first add must be the only live cb_partial slot.
//
// RAW LLK — measured helper bypass (do NOT "fix" back to compute_kernel_lib::matmul_block):
//   (1) the helper has no Blackhole row MOP (matmul_block_k<row_mop>: one math MOP per reuse row, bit-identical to
//       the per-tile MOP); (2) it reprograms the pack format and the L1-acc flag (each a packer STALLWAIT) before
//       every subblock's pack, here once per piece and one flip; (3) a finish between two K-blocks needs the matmul
//       state restored by the caller anyway (matmul_block's MATMUL-STATE-RESTORE CONTRACT).
//   Measured (perf_experiments/matmul_pack_overlap, 1x4 BH ring, compute alone = feed stubbed, fastest chip):
//   kimi_k3_dense_ffn_down_ring helper 351.7 us -> half sync + row MOP 312.2 (busiest-core FPU ideal 300.4);
//   kimi_k3_dense_ffn_down_packed4_ring 1627.7 -> 1295.1 (ideal 1201.5). Bit-identical to the helper.
//   (4) raw MATH-side DEST hand-off (host plan fast_handoff, perf_experiments/mm_loop_p6; first built in mm_kloop /
//       ystack_loop_ends): with the row MOP and one reuse row (or one reuse column) a subblock's matmul is one DEST
//       offset write and kb MOP runs. The helper path (tile_regs_acquire / commit + matmul_block_k) re-programs
//       ADDR_MOD_6 at the entry of every call and restores it at its exit (6 SETC16), re-checks the throttle MOP, and
//       the commit's DEST flip (a STALLWAIT + SETC16 of the MATH offset) is written again by the next call's
//       set_dst_write_addr; all of it sits on the MATH thread between two subblocks' MOPs, i.e. in the FPU bubble of
//       every hand-off (focus case: 11 subblocks x 33 K-blocks = 363 hand-offs per piece). Here ADDR_MOD_6 is
//       programmed once per run of subblocks (its DEST step is one tile for every 1 x w and h x 1 subblock), the
//       commit is the semaphore post alone (its stall drains the FPU, so the next offset write needs no stall of its
//       own), and the throttle flag still selects the LLK's throttled MOP per subblock. fast_exit restores both before
//       any other MATH work (finish, matmul re-init). No helper exposes a hand-off without those writes.
//       Bit-identical to the helper path (same MOPs, same DEST tiles, same packs).
//       Measured (kimi_k3_dense_ffn_down_packed4_ring on base_p6, LoudBox a08u24-lb1, same lease, fastest / slowest
//       chip in cycles at 1350 MHz): compute alone (feed stubbed) helper 1078.5 / 1079.7 us -> raw 1072.3 / 1073.6;
//       whole op 1090.2, 1090.8 / 1102.1, 1104.1 -> 1086.3, 1085.8 / 1103.2, 1102.2; zones: busiest core 261.5 -> 260.0
//       us per piece (FPU ideal 256.6): ~19 -> ~13 cycles per hand-off. Flat (+-0.4 us) on the 7 other perf cases it
//       reaches.
//   The "has the arrival landed" test of finish_lag is a non-blocking read of cb_land's tiles_received on UNPACK,
//   handed to MATH and PACK through the TRISC mailboxes (the cb_api.h read_tile_value pattern) so the three threads
//   branch alike; no helper offers a non-blocking CB poll on the compute side.
//
// Remainder fold (host plan "fold", perf_experiments/remainder_split): the core computes only its valid tiles: rows
//   r < vm of q main columns, plus its remainder tile(s) at window column q (mrs::block_of), as 1 x w subblocks (w <=
//   sb_w): per K-block first every full-width subblock, then each row's tail (q or q + 1 mod sb_w), the two passes
//   swapped on odd K-blocks so the subblock width changes once per K-block. Each output tile's K order is unchanged.
//   RAW LLK (row MOP, half sync): the Blackhole row MOP's outer loop count is the subblock width
//   (_llk_math_matmul_init_ builds it for the init's ct_dim); a narrower tail rewrites only that count (mop_sync +
//   mop_cfg[0]) instead of a full matmul_block_init (replay buffer, address mods, unpack MOP: identical for every 1 x w
//   subblock, reuse_a). The unpacker takes ct_dim per call. No helper offers ragged subblocks
//   (compute_kernel_lib::matmul_block needs CN % sb_w == 0).
//
// Column line subblocks (host plan "line_col", perf_experiments/ystack_mmloop): per piece the fold runs whichever
//   single-line orientation needs fewer subblocks per K-block: rows (1 x w, above) or columns (h x 1, h <= col_h = the
//   DEST half: one in1 tile held in srcA while h in0 rows stream through srcB). Every subblock hand-off costs the same
//   (~19 cycles per K-block at kb 6, measured for 1 x 1 .. 1 x 4 and 4 x 1), so fewer subblocks is the whole lever:
//   8 rows x (5 + remainder) take 16 row subblocks (1x4 + 1x1 / 1x2) but 11 columns (4x1 x 10 + the remainder 1x1),
//   measured 266.5 -> 263.5 us per piece (FPU ideal 256.6, bench). Ties keep the rows. Columns: the main columns in
//   balanced row groups (largest first), then the remainder column's rows; backward on odd K-blocks, so the MOP's
//   tile count changes at most twice per K-block. Each output tile's K order is unchanged (bit-identical).
//   RAW LLK: (1) unpack_col_k: the LLK unpack (_llk_unpack_AB_matmul_) decides the reuse per call from ct_dim >=
//   rt_dim, so a 1 x 1 under a column init would take the srcB-reuse branch against the column MOP; unpack_col_k is the
//   LLK's srcA-reuse branch for every h. It also keeps the per-K-step unpack thread short: the LLK call with run-time
//   (ct, rt) made 1 x 1 subblocks unpack-thread-bound (+10.9 % on the 8 x 5 + 1 block, bench). (2) row_mop_tiles
//   rewrites the column MOP's tile count as for the rows. (3) A firmware-throttle episode re-inits the MOP for the
//   calling shape (a 1 x 1 builds the srcB-reuse MOP); the next column subblock then rebuilds its own (mop_dirty).
//   Measured whole op (perf_experiments/ystack_loop_ends, kimi_k3_dense_ffn_down_packed4_ring, stacked halves, same
//   lease b08u08-row4, fastest chip): rows 1131.6 us -> columns 1103.6 us; no helper path can express it.
//
// The matmul leaves the packer's L1 accumulation enabled after its last K-block, and the eltwise chain's PackTile
// does not reset it, so it is cleared before every finish (otherwise the finish would accumulate onto the stale
// contents of cb_finished).
//
// Owner tail (host plan "ot_d" / "ot_rows", perf_experiments/owner_tail): the call's LAST piece is an owner piece,
//   stored by the writer once finished, and every one of its tiles completes only at its last K-block, so the whole
//   owner-block store (all cores at once, DRAM-write bound) followed the last matmul. Here that piece runs its first
//   nkb - ot_d K-blocks as above, then its last ot_d K-blocks ROW-OUTER: each core-block row runs all ot_d K-blocks
//   (1 x w row subblocks, one L1-accumulated pack per K-block, so each tile's K order is unchanged: bit-identical),
//   and every row group (ot_rows rows; ot_halve: half the rows left, down to ot_rows) is finished (the same ckl::add /
//   copy as finish_piece, on those rows' tiles) and pushed:
//   cb_partial and cb_finished are pushed and cb_land popped row group by row group (each push a whole number of rows
//   of CN tiles, so the later rows' pack indices stay non-negative relative to the moved write pointer). The writer
//   stores each row as soon as it is pushed, while the next rows run their K-blocks. The ot_d K-blocks' windows are
//   all held at once: the host keeps ot_d within d_stream (W) and the streamed A windows within d_shared, so they
//   are the windows the feed already holds (no L1, no extra DRAM bytes). A window's slot is found from the windows
//   popped before it (its CB is a ring of whole windows): the index may wrap below the read pointer (unsigned).
//   Work-conserving order: the lowest unfinished row whose next tail window has landed runs that K-block, so with
//   every tail window present the order is row-outer, and with the windows still trickling in (a feed-paced end) it
//   degrades to K-outer instead of idling the FPU until the last one lands (measured, static row-outer: up to 23 us
//   waiting for the 4th window, +2.2 / +7.5 us whole op). "Landed" is a non-blocking read of the rings' received
//   counters on UNPACK handed to MATH / PACK through the TRISC mailboxes (as front_ready), so the threads agree.
//   Each finish costs a pipeline drain and two re-inits (~0.7 us beyond its adds), so the groups halve (ot_halve:
//   4, 2, 1, 1 rows of 8): measured 0.8 us below one-row groups with the stores still hidden. ot_defer (one later
//   K-block between a group's push and its finish, to hide the drain) measured +1.0 us and is off by default.
//   RAW LLK (measured, perf_experiments/owner_tail): the tail reads up to ot_d held windows of each input ring at
//   their slot offsets (matmul_block_k on explicit, possibly wrapped, tile indices) and polls the rings without
//   blocking; compute_kernel_lib::matmul_block consumes one front window per K-block and has no non-blocking poll.
//   The finishes stay on the helper (ckl::add / ckl::copy). kimi_k3_dense_ffn_down_packed4_ring, cycles, three
//   leases: feed stubbed -16.9 / -16.8 us fastest / slowest chip, whole op -4.5 / +0.3 us (median); bit-identical.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_zones.hpp"

namespace ckl = compute_kernel_lib;

// Non-blocking: whether n tiles are at the front of cb (UNPACK reads the counter, MATH / PACK get its answer).
ALWI bool front_ready(uint32_t cb, uint32_t n) {
    uint32_t ready = 0;
    UNPACK({
        const uint16_t received =
            static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb))));
        const uint16_t avail = received - static_cast<uint16_t>(get_local_cb_interface(cb).tiles_acked);
        ready = avail >= n ? 1u : 0u;
        mailbox_write(ckernel::ThreadId::MathThreadId, ready);
        mailbox_write(ckernel::ThreadId::PackThreadId, ready);
    })
    MATH(ready = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(ready = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return ready != 0;
}

// Row MOP (Blackhole, built by matmul_block_init<true> for ct_dim = sb_w, rt_dim = 1): set its tile count (outer loop)
// to n for the next 1 x n subblocks. Everything else of the row MOP is the same for every 1 x n (reuse_a) subblock.
ALWI void row_mop_tiles([[maybe_unused]] uint32_t n, [[maybe_unused]] bool col = false) {
#ifdef ARCH_BLACKHOLE
    // not while the firmware's dynamic throttle runs its own (per-tile) MOP: on the way back the matmul re-inits the
    // row MOP with the calling subblock's ct_dim, the width tracked by the caller
    MATH(({
        if (throttled_mop_status == 0) {
            ckernel::mop_sync();  // the previous MOP has expanded: its config may change
            reinterpret_cast<volatile uint32_t*>(TENSIX_MOP_CFG_BASE)[0] = n;
            LLK_ASSERT_BLOCK(llk_assert_matmul_row_mop_ct_dim = col ? 1 : n);
            LLK_ASSERT_BLOCK(llk_assert_matmul_row_mop_rt_dim = col ? n : 1);
        }
    }));
#endif
}

// Column subblock (h x 1) unpack, k_steps K steps: per step one in1 tile (srcA, held for the column) then h in0 tiles
// (srcB) kt tiles apart (one A row each). The LLK's srcA-reuse branch of _llk_unpack_AB_matmul_ for every h >= 1 (see
// the file header); the MOP is the one matmul_block_init built for ct_dim 1, rt_dim > 1.
ALWI void unpack_col_k(
    [[maybe_unused]] uint32_t cb0,
    [[maybe_unused]] uint32_t cb1,
    [[maybe_unused]] uint32_t ia,
    [[maybe_unused]] uint32_t ib,
    [[maybe_unused]] uint32_t h,
    [[maybe_unused]] uint32_t k_steps,
    [[maybe_unused]] uint32_t in1_k_stride) {
    UNPACK(({
        const uint32_t id0 = get_operand_id(cb0);
        const uint32_t id1 = get_operand_id(cb1);
        const uint32_t base_a = get_local_cb_interface(id0).fifo_rd_ptr - 1;
        const uint32_t base_b = get_local_cb_interface(id1).fifo_rd_ptr - 1;
        const uint32_t ts_a = get_local_cb_interface(id0).fifo_page_size;
        const uint32_t ts_b = get_local_cb_interface(id1).fifo_page_size;
        volatile uint32_t* cfg = ckernel::get_cfg_pointer();
        TTI_MULDMAREG(0, p_gpr_unpack::TMP_LO, p_gpr_unpack::TILE_SIZE_B, p_gpr_unpack::KT_DIM);
        for (uint32_t k = 0; k < k_steps; ++k) {
            ckernel::unpacker::wait_for_next_context(2);
            _llk_unpack_configure_addresses_(base_b + ts_b * (ib + k * in1_k_stride), base_a + ts_a * (ia + k), cfg);
            ckernel::semaphore_post(ckernel::semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            TTI_UNPACR(
                p_srcs::SrcA, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TT_MOP(0, h - 1, unp_cfg_context == 0 ? 0 : 0xff);  // h in0 tiles
            ckernel::t6_semaphore_get(ckernel::semaphore::UNPACK_SYNC);
            ckernel::unpacker::switch_config_context(unp_cfg_context);
        }
    }));
}

void kernel_main() {
    constexpr uint32_t cb_shared_res = get_named_compile_time_arg_val("cb_shared_res");
    constexpr uint32_t cb_shared_str = get_named_compile_time_arg_val("cb_shared_str");
    constexpr uint32_t cb_stream = get_named_compile_time_arg_val("cb_stream");
    constexpr uint32_t cb_partial = get_named_compile_time_arg_val("cb_partial");
    constexpr uint32_t cb_land = get_named_compile_time_arg_val("cb_land");
    constexpr uint32_t cb_finished = get_named_compile_time_arg_val("cb_finished");
    constexpr bool sd_m2 = get_named_compile_time_arg_val("sd_m2") != 0;
    constexpr uint32_t CM = get_named_compile_time_arg_val("CM");
    constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
    constexpr uint32_t P = get_named_compile_time_arg_val("P");
    constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
    constexpr uint32_t nkb = get_named_compile_time_arg_val("nkb");
    constexpr uint32_t nkb_res = get_named_compile_time_arg_val("nkb_res");
    constexpr uint32_t NP = get_named_compile_time_arg_val("NP");
    constexpr uint32_t sb_h = get_named_compile_time_arg_val("sb_h");
    constexpr uint32_t sb_w = get_named_compile_time_arg_val("sb_w");
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;  // remainder fold (1 x w subblocks)
    static_assert(fold || (CM % sb_h == 0 && CN % sb_w == 0), "subblock must tile the core block");
    static_assert(!fold || sb_h == 1, "fold: 1 x w subblocks");
    constexpr uint32_t chunks_m = get_named_compile_time_arg_val("chunks_m");
    constexpr uint32_t n_row = get_named_compile_time_arg_val("n_row");
    constexpr uint32_t n_col = get_named_compile_time_arg_val("n_col");
    const uint32_t i_r = fold ? get_arg_val<uint32_t>(0) : 0;
    const uint32_t i_c = fold ? get_arg_val<uint32_t>(1) : 0;
    // column line subblocks (fold + row MOP): 0 rows only, 1 the orientation with fewer subblocks, 2 columns always
    constexpr uint32_t line_col = get_named_compile_time_arg_val("line_col");
    constexpr uint32_t col_h = get_named_compile_time_arg_val("col_h");  // tallest column subblock (the DEST half)
    constexpr uint32_t finish_lag = get_named_compile_time_arg_val("finish_lag");  // cb_partial = finish_lag + 1 slots
    // Blackhole row MOP (host: half sync only; every matmul_block_k below passes the init's ct_dim / rt_dim)
#ifdef ARCH_BLACKHOLE
    constexpr bool row_mop = get_named_compile_time_arg_val("row_mop") != 0;
    // raw MATH hand-off (see the file header): one reuse line per subblock (1 x w rows or h x 1 columns) only
    constexpr bool fast_handoff =
        row_mop && (fold || sb_h == 1 || sb_w == 1) && get_named_compile_time_arg_val("fast_handoff") != 0;
#else
    constexpr bool row_mop = false;
    constexpr bool fast_handoff = false;
#endif
    static_assert(line_col == 0 || (fold && row_mop && col_h >= 2), "column subblocks: fold, row MOP, col_h >= 2");

    // the shared operand (A on scatter -1, W on scatter -2) comes from the resident prefix when there is one
    constexpr uint32_t cb_shared_first = nkb_res > 0 ? cb_shared_res : cb_shared_str;
    constexpr uint32_t cb_in0 = sd_m2 ? cb_stream : cb_shared_first;
    constexpr uint32_t cb_in1 = sd_m2 ? cb_shared_first : cb_stream;
    constexpr bool prefix_suffix = !sd_m2 && nkb_res > 0 && nkb_res < nkb;
    // resident K-blocks spread over the K loop (host plan res_spread, packed4_feed) instead of the first nkb_res
    constexpr bool res_spread = get_named_compile_time_arg_val("res_spread") != 0;
    auto cb0_of = [](uint32_t b) {
        return (prefix_suffix && !mrs::res_block(b, nkb, nkb_res, res_spread)) ? cb_shared_str : cb_in0;
    };
    // owner tail (see the file header): the last piece's last ot_d K-blocks row-outer, rows finished ot_rows at a time
    constexpr uint32_t ot_d = get_named_compile_time_arg_val("ot_d");
    constexpr uint32_t ot_rows = get_named_compile_time_arg_val("ot_rows");     // rows per finish group (the last)
    constexpr bool ot_halve = get_named_compile_time_arg_val("ot_halve") != 0;  // groups halve down to ot_rows
    constexpr bool ot_defer = get_named_compile_time_arg_val("ot_defer") != 0;  // a later K-block before a finish
    static_assert(ot_d == 0 || (fold && !sd_m2 && ot_d < nkb && ot_rows >= 1), "owner tail: scatter -1 fold");
    constexpr uint32_t kp0 = nkb - ot_d;  // the owner tail's first K-block
    constexpr uint32_t win0 = CM * kb, win1 = kb * CN;
    // window capacities of the matmul input rings (whole windows): W stream, A K-suffix, A resident K-prefix
    constexpr uint32_t cap1 = get_named_compile_time_arg_val("d_stream");
    constexpr uint32_t cap_str = get_named_compile_time_arg_val("d_shared");
    constexpr uint32_t n_res_win = get_named_compile_time_arg_val("chunks_shared") * nkb_res;
    constexpr uint32_t cap_res = n_res_win > 0 ? n_res_win : 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_partial);

    CircularBuffer partial(cb_partial);
    DataflowBuffer partial_dfb(cb_partial), land_dfb(cb_land), fin_dfb(cb_finished);
    constexpr auto tiles = ckl::IterationShape::tiles(P);
    using ckl::input;
    using ckl::output;
    using WP = ckl::WaitPolicy;
    using PP = ckl::PopPolicy;
    using RP = ckl::ReservePolicy;
    using PS = ckl::PushPolicy;
    using M = ckl::InputTileMapping;
    constexpr auto in_partial = input(cb_partial, WP::None, PP::None, M::Block);
    constexpr auto in_land = input(cb_land, WP::None, PP::None, M::Block);
    constexpr auto out_finished = output(cb_finished, RP::None, PS::None);

    // ---- finish_piece of the front cb_partial slot (and the front cb_land slot when it has arrivals)
    auto finish = [&](uint32_t n_arr) {
        if (n_arr == 2) {
            MaybeDeviceZoneScope("cmp_fin_line1");
            // line owner: one arrival per pass. Pass 1 adds the first arrival back into cb_partial in place (fp32,
            // per-tile streaming: each tile is popped before its sum is packed into the freed slot); pass 2 below
            // adds the second. No indexed read of the second arrival: on a DRAM-landing ring of slots it can wrap.
            ckl::add<input(cb_partial), input(cb_land), output(cb_partial)>(tiles, partial_dfb, land_dfb, partial_dfb);
        }
        partial_dfb.wait_front(P);
        {
            MaybeDeviceZoneScope("cmp_wait_fin_slot");  // back-pressure: the port has not gathered slot p - d_fin
            fin_dfb.reserve_back(P);
        }
        if (n_arr == 0) {
            MaybeDeviceZoneScope("cmp_fin_copy");
            ckl::copy<in_partial, out_finished>(tiles, partial_dfb, fin_dfb);
        } else {
            {
                MaybeDeviceZoneScope("cmp_wait_land");  // the upstream chip's partial of this piece
                land_dfb.wait_front(P);
            }
            {
                MaybeDeviceZoneScope("cmp_fin_add");
                ckl::add<in_partial, in_land, out_finished>(tiles, partial_dfb, land_dfb, fin_dfb);
            }
            land_dfb.pop_front(P);
        }
        fin_dfb.push_back(P);
        partial_dfb.pop_front(P);
    };

    // ---- pending finishes (finish_lag >= 1): pieces [pend_first, pend_first + pend_n), oldest at every CB front
    uint32_t pend_first = 0, pend_n = 0;
    auto finish_front = [&]() {
        finish(mrs::read_piece(0, pend_first).n_arr);
        ++pend_first;
        --pend_n;
    };
    auto front_can_finish = [&]() { return mrs::read_piece(0, pend_first).n_arr == 0 || front_ready(cb_land, P); };

    // the matmul state (unpack formats, packer format and L1-acc flag, math MOP): before every piece's matmul and
    // after a finish run between two K-blocks
    uint32_t mop_w = sb_w;  // fold + row MOP: the subblock width (column: height) the math MOP is set for
    bool col = false;       // this piece runs column subblocks (line_col)
    [[maybe_unused]] bool mop_dirty = false;  // MATH: a throttle episode re-inited the MOP for another shape
    auto matmul_state = [&](uint32_t cb0, bool l1_acc) {
        reconfig_data_format(cb_in1, cb0);  // matmul: srcA = in1, srcB = in0
        PACK((pack_reconfig_data_format(cb_partial)));
        PACK((llk_pack_reconfig_l1_acc(l1_acc ? 1 : 0)));
        if (col) {
            ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, 1, col_h, kb);  // srcA reuse
            mop_w = col_h;
        } else {
            ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, sb_w, sb_h, kb);
            mop_w = sb_w;
        }
        MATH((mop_dirty = false));
    };

    // ---- raw MATH hand-off (fast_handoff, see the file header). fast_ready: ADDR_MOD_6 holds the row MOP's
    // next-tile step. fast_exit hands the MATH state back to the helpers: ADDR_MOD_6 = dest += 2, and the MATH DEST
    // offset at the current half (what the commit's flip leaves).
    [[maybe_unused]] bool fast_ready = false;
    auto fast_exit = [&]() {
        if constexpr (fast_handoff) {
            MATH(({
                if (fast_ready) {
                    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
                    fast_ready = false;
                }
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::SFPU1);
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
            }));
        }
    };
    // the hand-off of a subblock whose MATH ran on the fast path: post the half to PACK and flip (no offset write:
    // the next subblock writes its own)
    [[maybe_unused]] auto fast_commit = [&]() {
        MATH(({
            ckernel::math::set_math_semaphores();  // waits for the FPU, then hands the half to PACK
            math_sync_tile_dst_index = 0;
            ckernel::update_dest_offset_id();
        }));
    };
    // one 1 x sw (or sh x sw with one reuse line) subblock's matmul over kb K-steps into DEST 0, between a DEST
    // acquire and a commit: in0 tiles ia + k (row r's K-block), in1 tiles ib + k * CN (relative to the read pointers)
    auto mm_sub = [&](uint32_t cb0, uint32_t ia, uint32_t ib, uint32_t sw, uint32_t sh) {
        if constexpr (fold && row_mop) {
            if (sw != mop_w) {
                row_mop_tiles(sw);
                mop_w = sw;
            }
        }
        if constexpr (fast_handoff) {
#ifndef SKIP_COMPUTE  // perf ablation (MRS_ABLATE=compute): only the matmul is stubbed, as below
            UNPACK(({
                for (uint32_t k = 0; k < kb; ++k) {
                    llk_unpack_AB_matmul(cb0, cb_in1, ia + k, ib + k * CN, sw, sh, kb);
                }
            }));
#endif
            MATH(({
                ckernel::math::math_dest_wait();
#ifndef SKIP_COMPUTE
                if ((*ckernel::throttle_ptr) % 2 == 0 && ckernel::throttled_mop_status == 0) {
                    if (!fast_ready) {
                        matmul_row_mop_set_next_tile_addrmod(sw, sh);
                        fast_ready = true;
                    }
                    ckernel::math::
                        set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(0);
                    for (uint32_t k = 0; k < kb; ++k) {
                        ckernel::ckernel_template::run();
                    }
                } else {  // firmware throttle (or its MOP still programmed): the LLK path, which re-inits as needed
                    fast_ready = false;
                    ckernel::matmul_block_math_dynamic_throttle<row_mop>(cb0, cb_in1, 0, false, sw, sh, kb);
                }
#endif
            }));
            fast_commit();
        } else {
            tile_regs_acquire();
#ifndef SKIP_COMPUTE  // perf ablation (MRS_ABLATE=compute): only the LLK matmul call is stubbed, as in matmul_block
            ckernel::matmul_block_k<row_mop>(cb0, cb_in1, ia, ib, 0, false, sw, sh, kb, kb, CN);
#endif
            tile_regs_commit();
        }
    };
    // one h x 1 column subblock's matmul (line_col; the MOP built for ct_dim 1, rt_dim col_h) over kb K-steps into
    // DEST 0: in0 tiles ia + k (row r0's K-block; the h rows kb tiles apart), in1 tiles ib + k * CN
    [[maybe_unused]] auto mm_col = [&](uint32_t cb0, uint32_t ia, uint32_t ib, uint32_t h) {
        if (h != mop_w) {
            row_mop_tiles(h, true);
            mop_w = h;
        }
        if constexpr (fast_handoff) {
#ifndef SKIP_COMPUTE
            unpack_col_k(cb0, cb_in1, ia, ib, h, kb, CN);
#endif
            MATH((ckernel::math::math_dest_wait()));
        } else {
            tile_regs_acquire();
#ifndef SKIP_COMPUTE
            unpack_col_k(cb0, cb_in1, ia, ib, h, kb, CN);
#endif
        }
#ifndef SKIP_COMPUTE
        MATH(({
            if (mop_dirty && (*ckernel::throttle_ptr) % 2 == 0) {
                // back from a throttle episode: rebuild the column MOP (the LLK re-init uses the calling shape)
                llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, row_mop>(cb0, cb_in1, 0, 1, h > 1 ? h : 2);
                throttled_mop_status = 0;
                if (h == 1) {
                    row_mop_tiles(1, true);
                }
                mop_dirty = false;
                fast_ready = false;  // the init programs ADDR_MOD_6 back to dest += 2
            }
            const bool thr = throttled_mop_status != 0 || (*ckernel::throttle_ptr) % 2 != 0;
            if (fast_handoff && !thr) {
                if (!fast_ready) {
                    matmul_row_mop_set_next_tile_addrmod(1, h);  // one-tile DEST step, as every 1 x w row
                    fast_ready = true;
                }
                ckernel::math::
                    set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(0);
                for (uint32_t k = 0; k < kb; ++k) {
                    ckernel::ckernel_template::run();
                }
            } else {
                fast_ready = false;  // the LLK call leaves ADDR_MOD_6 at dest += 2
                ckernel::matmul_block_math_dynamic_throttle<row_mop>(cb0, cb_in1, 0, false, 1, h, kb);
                mop_dirty = mop_dirty || thr;
            }
        }));
#endif
        if constexpr (fast_handoff) {
            fast_commit();
        } else {
            tile_regs_commit();
        }
    };
    // the subblock's pack at tile offset off of cb_partial's write pointer (row stride CN); acc_on: switch the
    // packer's L1 accumulation on first (K-block 0 is packed plainly, the rest accumulate)
    auto pack_sub = [&](uint32_t off, uint32_t sw, uint32_t sh, bool acc_on) {
        tile_regs_wait();
        if (acc_on) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        ckl::pack_subblock_row_strided(0, cb_partial, off, CN, sh, sw);
        tile_regs_release();
    };

    // ---- owner tail: the last piece's K-blocks kp0 .. nkb - 1, row-outer, each row group finished as it completes
    auto owner_tail = [&](const mrs::CoreBlock& blk, uint32_t n_arr) {
        if constexpr (ot_d > 0) {
            while (pend_n > 0) {  // finish_lag: older pieces stay ahead of this one in cb_finished
                MaybeDeviceZoneScope("cmp_fin_trail");
                finish_front();
            }
            // windows popped from each ring before K-block kp0 of the last piece -> the slot of each tail window
            auto n_in = [&](uint32_t cb, uint32_t b_end) {
                uint32_t n = 0;
                for (uint32_t b = 0; b < b_end; ++b) {
                    n += cb0_of(b) == cb ? 1u : 0u;
                }
                return n;
            };
            const uint32_t c1 = (NP - 1) * nkb + kp0;
            const uint32_t c_str = (NP - 1) * n_in(cb_shared_str, nkb) + n_in(cb_shared_str, kp0);
            const uint32_t c_res = (NP - 1) * n_in(cb_shared_res, nkb) + n_in(cb_shared_res, kp0);
            // tile index (from the ring's read pointer) of the j-th window past c popped ones; may wrap (unsigned)
            auto woff = [](uint32_t c, uint32_t j, uint32_t cap, uint32_t win) {
                return (((c + j) % cap) - (c % cap)) * win;
            };
            constexpr uint32_t n_arr_sz = ot_d > 0 ? ot_d : 1;
            // tail window i: its A ring, its index among that ring's tail windows, its in0 / in1 tile offsets
            uint32_t cbs0[n_arr_sz], j0[n_arr_sz], off0[n_arr_sz], off1[n_arr_sz];
            uint32_t n_str = 0, n_res = 0;
            for (uint32_t i = 0; i < ot_d; ++i) {
                cbs0[i] = cb0_of(kp0 + i);
                j0[i] = cbs0[i] == cb_shared_str ? n_str++ : n_res++;
                off0[i] =
                    cbs0[i] == cb_shared_str ? woff(c_str, j0[i], cap_str, win0) : woff(c_res, j0[i], cap_res, win0);
                off1[i] = woff(c1, i, cap1, win1);
            }
            // tail windows landed (both operands), counted from the first: read on UNPACK without blocking (spinning
            // until at least `need`), handed to MATH and PACK through the TRISC mailboxes so the threads branch alike
            auto tail_avail = [&](uint32_t need) {
                uint32_t a = 0;
                UNPACK(({
                    auto wins = [](uint32_t cb, uint32_t win) {
                        const uint16_t rcv =
                            static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb))));
                        const uint16_t ack = static_cast<uint16_t>(get_local_cb_interface(cb).tiles_acked);
                        return static_cast<uint32_t>(static_cast<uint16_t>(rcv - ack)) / win;
                    };
                    do {
                        const uint32_t w1 = wins(cb_in1, win1);
                        const uint32_t ws = n_str > 0 ? wins(cb_shared_str, win0) : 0;
                        const uint32_t wr = n_res > 0 ? wins(cb_shared_res, win0) : 0;
                        a = 0;
                        while (a < ot_d && a < w1 && j0[a] < (cbs0[a] == cb_shared_str ? ws : wr)) {
                            ++a;
                        }
                    } while (a < need);
                    mailbox_write(ckernel::ThreadId::MathThreadId, a);
                    mailbox_write(ckernel::ThreadId::PackThreadId, a);
                }));
                MATH((a = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
                PACK((a = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
                return a;
            };
            uint32_t a = 0;
            {
                MaybeDeviceZoneScope("cmp_ot_wait");  // the first tail window
                a = tail_avail(1);
            }
            col = false;
            matmul_state(cbs0[0], true);  // row subblocks; K-block kp0 > 0 accumulates
            // one 1 x sw row subblock: in0 tile ia, in1 tile ib, packed at pi (row stride CN)
            auto sub = [&](uint32_t cb0, uint32_t ia, uint32_t ib, uint32_t pi, uint32_t sw) {
                if constexpr (row_mop) {
                    if (sw != mop_w) {
                        row_mop_tiles(sw);
                        mop_w = sw;
                    }
                }
                tile_regs_acquire();
#ifndef SKIP_COMPUTE
                ckernel::matmul_block_k<row_mop>(cb0, cb_in1, ia, ib, 0, false, sw, 1, kb, kb, CN);
#endif
                tile_regs_commit();
                tile_regs_wait();
                ckl::pack_subblock_row_strided(0, cb_partial, pi, CN, 1, sw);
                tile_regs_release();
            };
            // work-conserving order: the lowest unfinished row whose next tail window has landed runs that K-block
            // (every window present: row-outer; windows trickling in: K-outer), so the FPU never idles on a landed
            // window and the rows still complete lowest first. Each tile's K order is unchanged.
            uint32_t k[CM];  // tail K-blocks done per row
            for (uint32_t r = 0; r < CM; ++r) {
                k[r] = 0;
            }
            uint32_t done = 0;    // rows finished (cb_finished)
            uint32_t pushed = 0;  // rows pushed into cb_partial (>= done): the pack indices are relative to it
            // the lowest row from `from` whose next tail K-block has landed (blk.vm: none)
            auto pick = [&](uint32_t from) {
                uint32_t r = from;
                while (r < blk.vm && k[r] >= a) {
                    ++r;
                }
                return r;
            };
            // row r's next tail K-block (its 1 x w row subblocks)
            auto run_pair = [&](uint32_t r) {
                const uint32_t i = k[r];
                const uint32_t w = blk.vn + ((r - blk.rem_r0) < blk.rem_nr ? 1u : 0u);  // + the remainder tile
                const uint32_t t = w % sb_w;
                const uint32_t pr = (r - pushed) * CN;
                const uint32_t ia = off0[i] + r * kb;
                auto full = [&]() {
                    for (uint32_t c0 = 0; c0 + sb_w <= w; c0 += sb_w) {
                        sub(cbs0[i], ia, off1[i] + c0, pr + c0, sb_w);
                    }
                };
                auto tail = [&]() {
                    if (t != 0) {
                        sub(cbs0[i], ia, off1[i] + w - t, pr + w - t, t);
                    }
                };
                if (i & 1) {  // the subblock width changes once per K-block along a row
                    tail();
                    full();
                } else {
                    full();
                    tail();
                }
                ++k[r];
                if (a < ot_d) {
                    a = tail_avail(0);  // windows landed meanwhile
                }
            };
            while (done < CM) {
                // a group of ot_rows rows (ot_halve: half the rows left, at least ot_rows: fewer finishes, the
                // last ones still small); the one reaching the last valid row takes the rest of the slot (row
                // pointers stay whole slots: cb_partial / cb_land / cb_finished move by P per piece)
                const uint32_t left = blk.vm > done ? blk.vm - done : 0;
                const uint32_t gsz = ot_halve && left / 2 > ot_rows ? left / 2 : ot_rows;
                uint32_t g1 = done + gsz;
                if (g1 >= blk.vm) {
                    g1 = CM;
                }
                const uint32_t r_end = g1 < blk.vm ? g1 : blk.vm;
                bool complete = true;
                for (uint32_t r = done; r < r_end; ++r) {
                    complete = complete && k[r] == ot_d;
                }
                if (!complete) {
                    const uint32_t r = pick(done);
                    if (r == blk.vm) {  // every unfinished row waits for the next tail window
                        MaybeDeviceZoneScope("cmp_ot_wait");
                        a = tail_avail(a + 1);
                        continue;
                    }
                    run_pair(r);
                    continue;
                }
                const uint32_t nt = (g1 - done) * CN;
                partial.push_back(nt);
                pushed = g1;
                if constexpr (ot_defer) {
                    // one landed K-block of a later row first: this group's last packs reach cb_partial (PACK ->
                    // push -> UNPACK) under that matmul instead of stalling the finish
                    if (g1 < blk.vm) {
                        const uint32_t r = pick(g1);
                        if (r < blk.vm) {
                            run_pair(r);
                        }
                    }
                }
                PACK((llk_pack_reconfig_l1_acc(0)));  // the finish packs plainly
                {
                    MaybeDeviceZoneScope("cmp_ot_fin");
                    const auto rows = ckl::IterationShape::tiles(nt);
                    partial_dfb.wait_front(nt);
                    fin_dfb.reserve_back(nt);
                    if (n_arr == 0) {
                        ckl::copy<in_partial, out_finished>(rows, partial_dfb, fin_dfb);
                    } else {
                        land_dfb.wait_front(nt);
                        ckl::add<in_partial, in_land, out_finished>(rows, partial_dfb, land_dfb, fin_dfb);
                        land_dfb.pop_front(nt);
                    }
                    fin_dfb.push_back(nt);
                    partial_dfb.pop_front(nt);
                }
                done = g1;
                if (done < blk.vm) {
                    matmul_state(cbs0[0], true);
                }
            }
            if (a < ot_d) {
                a = tail_avail(ot_d);  // no valid rows: the tail windows still pop only once landed
            }
            cb_pop_front(cb_in1, ot_d * win1);
            if (n_str > 0) {
                cb_pop_front(cb_shared_str, n_str * win0);
            }
            if (n_res > 0) {
                cb_pop_front(cb_shared_res, n_res * win0);
            }
        }
    };

    for (uint32_t p = 0; p < NP; ++p) {
        const mrs::Piece pc = mrs::read_piece(0, p);

        // ---- matmul_piece: one caller-owned fp32 slot, L1-accumulated across the K-blocks
#if defined(MRS_ZONES)
        {
            // feed starvation, apart from the matmul: the piece's first K-block of both operands (the loop's own
            // per-K-block wait then returns at once; only the unpack thread blocks here)
            MaybeDeviceZoneScope("cmp_wait_feed");
            cb_wait_front(cb0_of(0), CM * kb);
            cb_wait_front(cb_in1, kb * CN);
        }
#endif
        [[maybe_unused]] const mrs::CoreBlock blk = mrs::core_block<fold>(0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
        [[maybe_unused]] bool l1acc_on = false;
        if constexpr (line_col != 0) {
            auto cdiv = [](uint32_t a, uint32_t d) { return (a + d - 1) / d; };
            const uint32_t n_rows = (blk.vm - blk.rem_nr) * cdiv(blk.vn, sb_w) + blk.rem_nr * cdiv(blk.vn + 1, sb_w);
            const uint32_t n_cols = blk.vn * cdiv(blk.vm, col_h) + cdiv(blk.rem_nr, col_h);
            col = line_col == 2 || n_cols < n_rows;
        }
        // owner tail: the call's last piece, an owner piece with at most one arrival (a line owner's in-place first add
        // needs the whole slot)
        const bool ot = ot_d > 0 && p == NP - 1 && pc.act == mrs::ACT_STORE && pc.n_arr <= 1;
        {
            MaybeDeviceZoneScope("cmp_mm");
            partial.reserve_back(P);
            matmul_state(cb_in0, false);
            const uint32_t nkb_run = ot ? kp0 : nkb;
            for (uint32_t b = 0; b < nkb_run; ++b) {
                const uint32_t cb0 = cb0_of(b);
                if constexpr (finish_lag > 0) {
                    // a pending piece whose arrival landed during the previous K-blocks: finish it now
                    if (b > 0 && pend_n > 0 && front_can_finish()) {
                        MaybeDeviceZoneScope("cmp_fin_inline");
                        fast_exit();
                        PACK((llk_pack_reconfig_l1_acc(0)));
                        do {
                            finish_front();
                        } while (pend_n > 0 && front_can_finish());
                        matmul_state(cb0, true);  // K-blocks > 0 accumulate
                    }
                }
                cb_wait_front(cb0, CM * kb);
                cb_wait_front(cb_in1, kb * CN);
                if constexpr (fold && line_col != 0) {
                    if (col) {
                        // one h x 1 subblock: rows r0 .. r0 + h - 1 of window column c
                        auto csub = [&](uint32_t r0, uint32_t c, uint32_t h) {
                            mm_col(cb0, r0 * kb, c, h);
                            pack_sub(r0 * CN + c, 1, h, b == 1 && !l1acc_on);
                            l1acc_on = l1acc_on || b == 1;
                        };
                        const uint32_t g_main = (blk.vm + col_h - 1) / col_h;
                        const uint32_t g_rem = (blk.rem_nr + col_h - 1) / col_h;
                        auto main_pass = [&](bool rev) {
                            for (uint32_t gi = 0; gi < g_main; ++gi) {
                                const mrs::Range rr = mrs::split(blk.vm, g_main, rev ? g_main - 1 - gi : gi);
                                for (uint32_t ci = 0; ci < blk.vn; ++ci) {
                                    csub(rr.off, rev ? blk.vn - 1 - ci : ci, rr.n);
                                }
                            }
                        };
                        auto rem_pass = [&](bool rev) {
                            for (uint32_t gi = 0; gi < g_rem; ++gi) {
                                const mrs::Range rr = mrs::split(blk.rem_nr, g_rem, rev ? g_rem - 1 - gi : gi);
                                csub(blk.rem_r0 + rr.off, blk.vn, rr.n);
                            }
                        };
                        if (b & 1) {
                            rem_pass(true);
                            main_pass(true);
                        } else {
                            main_pass(false);
                            rem_pass(false);
                        }
                        cb_pop_front(cb0, CM * kb);
                        cb_pop_front(cb_in1, kb * CN);
                        continue;
                    }
                }
                if constexpr (fold) {
                    // one 1 x sw subblock at (row r, window column c0)
                    auto sub = [&](uint32_t r, uint32_t c0, uint32_t sw) {
                        mm_sub(cb0, r * kb, c0, sw, 1);
                        pack_sub(r * CN + c0, sw, 1, b == 1 && !l1acc_on);
                        l1acc_on = l1acc_on || b == 1;
                    };
                    auto width = [&](uint32_t r) {
                        return blk.vn + ((r - blk.rem_r0) < blk.rem_nr ? 1u : 0u);  // + the remainder tile
                    };
                    auto full_pass = [&]() {
                        for (uint32_t r = 0; r < blk.vm; ++r) {
                            const uint32_t w = width(r);
                            for (uint32_t c0 = 0; c0 + sb_w <= w; c0 += sb_w) {
                                sub(r, c0, sb_w);
                            }
                        }
                    };
                    auto tail_pass = [&]() {
                        for (uint32_t r = 0; r < blk.vm; ++r) {
                            const uint32_t w = width(r);
                            const uint32_t t = w % sb_w;
                            if (t != 0) {
                                sub(r, w - t, t);
                            }
                        }
                    };
                    if (b & 1) {
                        tail_pass();
                        full_pass();
                    } else {
                        full_pass();
                        tail_pass();
                    }
                    cb_pop_front(cb0, CM * kb);
                    cb_pop_front(cb_in1, kb * CN);
                    continue;
                }
                for (uint32_t sr = 0; sr < CM / sb_h; ++sr) {
                    for (uint32_t sc = 0; sc < CN / sb_w; ++sc) {
                        mm_sub(cb0, sr * sb_h * kb, sc * sb_w, sb_w, sb_h);
                        pack_sub(sr * sb_h * CN + sc * sb_w, sb_w, sb_h, b == 1 && sr == 0 && sc == 0);
                    }
                }
                cb_pop_front(cb0, CM * kb);
                cb_pop_front(cb_in1, kb * CN);
            }
            fast_exit();  // the MATH state back to the helpers (owner tail, finish)
            if (ot) {
                owner_tail(blk, pc.n_arr);  // its K-blocks kp0 .. nkb - 1 and its finish, row group by row group
            } else {
                partial.push_back(P);
                PACK((llk_pack_reconfig_l1_acc(0)));  // the finish packs plainly (see the file header)
            }
        }

        // ---- finish_piece
        if (ot) {
            // finished inside owner_tail
        } else if constexpr (finish_lag == 0) {
            finish(pc.n_arr);
        } else {
            // keep at most finish_lag - 1 older pieces pending besides this one; a line owner drains them all first
            const uint32_t keep = pc.n_arr == 2 ? 0 : finish_lag - 1;
            while (pend_n > keep) {
                MaybeDeviceZoneScope("cmp_fin_trail");
                finish_front();
            }
            if (pc.n_arr == 2) {
                finish(2);
                pend_first = p + 1;
            } else {
                pend_first = pend_n == 0 ? p : pend_first;
                ++pend_n;
                while (pend_n > 0 && front_can_finish()) {
                    MaybeDeviceZoneScope("cmp_fin_now");
                    finish_front();
                }
            }
        }
    }
    while (pend_n > 0) {  // finish_lag >= 1: the pieces still pending after the last matmul
        MaybeDeviceZoneScope("cmp_fin_trail");
        finish_front();
    }
}
