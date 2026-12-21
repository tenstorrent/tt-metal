// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST (fp32_dest_acc_en), the case's math fidelity.
//
// MERGED W WINDOW + DEST-RESIDENT K (Perf 1): ring steps 0 and 1 run as ONE matmul while the weight streams in;
// steps 2 .. G-1 hold each output subblock in DEST across all of K. Perf 2: fast start, deferred drain, direct slot 0,
// early chain, output routing.
//
//   window   2 m_core rows (rows [0, m_core) of block blk[0], rows [m_core, 2 m_core) of blk[1]) in GROUPS of one
//            weight round (kb_w = one weight multicast round): per group, subblock-outer — each 1 x sb_w subblock runs
//            the group's K tiles in one ckernel::matmul_block_k (row MOP) and is packed once with packer L1 acc into
//            the fp32 cb_hold (the same 2 m_core x n_c tiles every group). FAST START: round 0 runs as K sub-rounds
//            (host _heads: kb_w / 4, kb_w / 4, kb_w / 2) that the A and weight feeds deliver as such, so the FPU starts
//            on 2 weight rows instead of a whole round (focus case: first matmul 5.25 -> 2.71 us). DEFERRED DRAIN:
//            each subblock pops the previous group's tiles of itself right before its own matmul, so no group
//            boundary waits for the previous group's last pack — one-round groups then cost nothing (Perf 1 grew them
//            1 -> 2 -> 4 to save boundaries; a bigger group only waits for its last round). DEST-resident over ALL of
//            K cannot run here: the weight streams in during the window, every subblock after the first would wait.
//   slot 0   blk[0]'s rows need no arrival (the chain start): in the window's LAST group their subblocks (they run
//            first) reload the previous groups' fp32 sum from cb_hold into DEST (srcA), run the group's K tiles on top
//            and pack bf16 straight into `finished` slot 0 — slot 0 is ready mid-group and there is no split pass.
//            Their cb_hold tiles are pushed unwritten (blk[1]'s L1-acc packs stay on blk[1]'s own tiles) and popped
//            after the window; blk[1]'s rows stay in cb_hold (fp32) — they still need upstream's step-0 piece.
//   steps    t = 2 .. G-1, DEST-resident K (subblock-outer / K-inner): each 1 x sb_w subblock accumulates ALL of K
//            in fp32 DEST (no spill, no reload, one acquire + one pack per subblock). With several subblocks the
//            step's A stays fronted until the last subblock, which pops each K-block right after consuming it (a
//            K-block the cb_act ring wrapped is addressed by pointing the UNPACK thread's fifo_rd_ptr at it).
//   adds     no step's matmul waits on the transport: a step's fp32 K-sums are held and its arrival is added at a free
//            DEST point of a LATER step (piece_add: held piece + arrival -> bf16 `finished`, the next slot).
//            EARLY CHAIN (multi-subblock cores where host early_chain() holds: G >= 4 and a ring step's matmul covers
//            1.3 transport hops; step_dest_chain_early): slot 1 = window hold + arrival 0 at step 2's middle; slot
//            t-1 = B(t-1) (cb_interm) + arrival t-2 at step t's start; the last step is finalized from its middle on
//            (subblock + arrival G-2 via DEST_TO_SRCA, the held ones via add_tiles, bf16 to the output CBs as they
//            finish), so the output write runs under the matmul instead of after it.
//            DEFERRED CHAIN (the gate off — a step short against a hop, HiFi2 or Kt <= 64 on the focus ring, where
//            the early chain binds; step_dest_chain): every slot half a step later — step 3 adds the window hold +
//            arrival 0 at its start (slot 1) and step 2's piece (B(2) = cb_interm; B(t) alternates cb_interm /
//            cb_hold) + arrival 1 before subblock n_sub / 2 (slot 2); the last step adds its own arrival after its
//            last subblock (DEST_TO_SRCA) and to its held subblocks after it (STEP-FINISH).
//            A lone-subblock core (m_core * n_c / sb_w == 1) has no free DEST point inside a DEST-resident step: it
//            keeps the merged op's schedule — step 2 K-block-outer (row MOP + matmul_block_k, the helper's sequence)
//            with the hold add at K-block defer_at and the arrival add on its last K-block; steps 3 .. DEST-resident
//            (step_dest_lone). Slot order stays 0, 1, 2 on every core.
//   output   OUTPUT ROUTING (pack_out, host out_route): the last step's piece tiles [0, w) go to cb_out (writer,
//            NoC0), pushed a subblock at a time as they finish; [w, piece) — the last subblock: the output tail of the
//            early chain and the K-block-outer steps — go to cb_out2 (reader, NoC1, idle once its A feed is done).
//   gate     dest_k_multi (CT arg 12; host act_plan: a whole step of A + one K-block fits the cb_act ring in L1) —
//            off, the multi-subblock cores run every step K-block-outer with the lone-core schedule.
//   arrival  STAMPED ARRIVALS (port_stamp2): each cb_arr slot is the piece + 1 tile (its trailer stamp, which the
//            writer polls and zeroes before it pushes the slot); every consumer pops piece + 1.
//
// Precision: every cross-chip add runs srcA(tf32) + srcB(bf16) -> fp32 DEST; the window's K-accumulation is fp32 in
// L1 (packer L1 acc), the DEST-resident steps accumulate all of K in fp32 DEST. Two Perf 2 changes move the rounding,
// not the formats: the fast start's K sub-rounds change the window's L1-acc order (99.9986% of outputs bit-identical
// to Perf 1, the rest 1 bf16 ulp), and slot 0's last-group reload runs the blk[0] partial through srcA (tf32, like the
// K-block-outer reload-on-last-block): 97.1% bit-identical, the rest 1 bf16 ulp. Vs the fp32 reference, PCC is equal
// or better on every measured shape; rel RMS is better at HiFi4 (focus 0.003072 -> 0.003051, PCC 0.99999541 ->
// 0.99999543) and +0.7% at HiFi2 (0.004910 -> 0.004945).
//
// RAW LLK — measured helper bypass (do NOT "fix" back to compute_kernel_lib::matmul_block): the helper calls
// ckernel::matmul_block<row_mop = false> once per inner-dim step (no row-MOP / k-steps knob: matmul_block_helpers.inl,
// the inner_dim loop) — a capability gap — and its loop is K-block-outer / subblock-inner with one DEST acquire + fp32
// spill per (K-block, subblock) and a reload on the last K-block, so it cannot keep a subblock in DEST across
// K-blocks (a capability gap). Isolated bench (perf_experiments/matmul_efficiency, steady ns per step): helper 40,319;
// row MOP + matmul_block_k 38,995 (bit-identical); DEST-resident K + row MOP + matmul_block_k 36,916 (HiFi4 peak
// 36,409). The hold add and the arrival adds run between / inside raw K loops, where no kernel_lib eltwise helper can
// run (compute_kernel_lib::add owns its CB / DEST lifecycle and init): add_init / add_tiles /
// add_reuse_dest_tiles<DEST_TO_SRCA> + pack, then the matmul state is restored (reconfig + row-MOP init). Perf 2 adds
// instances of the same gaps, no new kind: the fast start's sub-round groups (matmul_block_k with k_steps < kb_w);
// slot 0's reload (copy_block of an fp32 partial into DEST, then a raw K loop on top, packed into `finished`
// inside the window); the early chain's last-step finalize (DEST_TO_SRCA add + add_tiles, packed per subblock while
// the next one computes); pack_out (one DEST acquire packed out of order into two CBs: the helpers pack to one).
// Measured (perf_experiments/fuse_perf2, eval/ccl_perf, focus case, fastest / slowest chip): 162.9 / 169.9 ->
// 155.0 / 169.8 us.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

constexpr uint32_t cb_act = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_interm = get_compile_time_arg_val(2);  // fp32: K-block spills / held subblocks; srcA format
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_fin = get_compile_time_arg_val(4);
constexpr uint32_t cb_arr = get_compile_time_arg_val(5);
constexpr uint32_t kb = get_compile_time_arg_val(6);
constexpr uint32_t nkb = get_compile_time_arg_val(7);
constexpr uint32_t m_core = get_compile_time_arg_val(8);
constexpr uint32_t G = get_compile_time_arg_val(9);
constexpr uint32_t cb_hold = get_compile_time_arg_val(10);  // fp32, 2 m_core x n_c: the window's L1-acc target
constexpr uint32_t kb_w = get_compile_time_arg_val(11);     // window K-block (one weight round)
constexpr bool dest_k_multi = get_compile_time_arg_val(12) != 0;  // DEST-resident K on multi-subblock cores
constexpr bool early_chain = get_compile_time_arg_val(13) != 0;   // EARLY chain (host early_chain(); G >= 4)
static_assert(!early_chain || G >= 4, "the early chain needs G >= 4 (its last arrival is made at step G-1's start)");
constexpr uint32_t cb_out2 = get_compile_time_arg_val(14);  // OUTPUT ROUTING: the reader's (NoC1) part of the last piece
constexpr uint32_t a_head[] = {MRS_A_HEAD};  // FAST START: K tiles of window round 0's sub-rounds (host: _heads)
constexpr uint32_t n_ah = sizeof(a_head) / sizeof(a_head[0]);
#ifdef ARCH_BLACKHOLE
constexpr bool row_mop = true;  // Blackhole matmul row MOP (api/compute/matmul.h); bit-identical
#else
constexpr bool row_mop = false;
#endif

ALWI void mm_init(uint32_t sb_w) { ckernel::matmul_block_init<row_mop>(cb_act, cb_w, false, sb_w, 1, kb); }

// DEST[0 .. sb_w) += A[i0 .. i0 + kb) x W rows (i1 + k * n_c), k < kb: one call for the K-block's kb inner steps.
ALWI void mm_kblock(uint32_t i0, uint32_t i1, uint32_t n_c, uint32_t sb_w) {
    ckernel::matmul_block_k<row_mop>(cb_act, cb_w, i0, i1, 0, false, sb_w, 1, kb, kb, n_c);
}

// Pack DEST[0 .. n) bf16 into `finished` (one reserve/push per group, like the helper's SubblockMajor pack).
ALWI void pack_to_fin(uint32_t n) {
    cb_reserve_back(cb_fin, n);
    tile_regs_wait();
    PACK((pack_reconfig_data_format(cb_fin)));
    PACK((llk_pack_reconfig_l1_acc(0)));
    pack_block(0, cb_fin, n);
    tile_regs_release();
    cb_push_back(cb_fin, n);
}

// OUTPUT ROUTING (Perf 2): the last step's piece is written by BOTH data-movement RISCs: piece tiles [0, w) by the
// writer (BRISC, NoC0) from cb_out, in pushes of whole subblocks as they finish; [w, piece) — the last subblock, the
// last one finished on the K-block-outer steps and the early chain — by the reader (NCRISC, NoC1, idle once its A
// feed is done) from cb_out2. Host out_route: w = piece - sb_w (a lone-subblock core: piece - piece / 2).
// pack_out: DEST tiles [0, n) = piece tiles [p0, p0 + n), packed bf16 to whichever CB owns them and pushed (each CB
// receives its tiles in piece order on every path that uses this).
ALWI void pack_out(uint32_t p0, uint32_t n, uint32_t w) {
    const uint32_t nw = p0 >= w ? 0 : (w - p0 < n ? w - p0 : n), nr = n - nw;
    if (nw) {
        cb_reserve_back(cb_out, nw);
    }
    if (nr) {
        cb_reserve_back(cb_out2, nr);
    }
    tile_regs_wait();
    PACK((pack_reconfig_data_format(cb_out)));  // bf16 (cb_out2 is bf16 too)
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t j = 0; j < nw; ++j) {
        pack_tile<true>(j, cb_out, j);
    }
    for (uint32_t j = 0; j < nr; ++j) {
        pack_tile<true>(nw + j, cb_out2, j);
    }
    tile_regs_release();
    if (nw) {
        cb_push_back(cb_out, nw);
    }
    if (nr) {
        cb_push_back(cb_out2, nr);
    }
}

// DEST[0 .. sb_w) += arrival tiles [base, base + sb_w): matmul state on entry and exit.
ALWI void add_arrival(uint32_t base, uint32_t sb_w) {
    reconfig_data_format(cb_w, cb_interm, cb_act, cb_arr);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_arr);
    for (uint32_t j = 0; j < sb_w; ++j) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_arr, base + j, j);
    }
    reconfig_data_format(cb_interm, cb_w, cb_arr, cb_act);
    mm_init(sb_w);
}

ALWI void wait_arrival(uint32_t piece) {
    MaybeDeviceZoneScope("STEP-ARR-WAIT");
    cb_wait_front(cb_arr, piece);
}

// A held piece (fp32, front of `src`) + its arrival (cb_arr front) -> bf16 `finished` (the next slot). Runs with no
// DEST held by the step, then restores the matmul unpack/math state (row MOP init); the caller re-sets its pack format.
// It waits for the held piece itself: the window's last group is never drained, and the early chain adds B(t-1) at
// step t's start, right after the packer's last push of it.
ALWI void piece_add(uint32_t src, uint32_t piece, uint32_t sb_w) {
    MaybeDeviceZoneScope("DEFERRED-ADD");
    {
        MaybeDeviceZoneScope("DEFER-WAIT");
        cb_wait_front(cb_arr, piece);
    }
    cb_wait_front(src, piece);  // the held piece's last packs (the window's last group is never drained)
    reconfig_data_format(cb_w, src, cb_act, cb_arr);
    add_init(src, cb_arr);
    for (uint32_t i = 0; i < piece; i += sb_w) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < sb_w; ++j) {
            add_tiles(src, cb_arr, i + j, i + j, j);
        }
        tile_regs_commit();
        pack_to_fin(sb_w);
    }
    cb_pop_front(cb_arr, piece + 1);  // + the arrival slot's stamp tile (stamped arrivals)
    cb_pop_front(src, piece);
    reconfig_data_format(src, cb_w, cb_arr, cb_act);
    mm_init(sb_w);
}

// Step 2 (v1 schedule: lone-subblock cores and the gate-off K-block-outer path): the held step-1 rows + arrival 0.
ALWI void hold_add(uint32_t piece, uint32_t sb_w) { piece_add(cb_hold, piece, sb_w); }

// Window (steps 0 + 1) over 2 m_core rows, in GROUPS: window round 0's K sub-rounds (FAST START, host MRS_A_HEAD,
// e.g. 2, 2, 4 K tiles of kb_w = 8: the A and weight heads land in the same sub-rounds, so the FPU starts on 2 weight
// rows and works on every subblock while the next sub-round lands), then one group per weight round. Per group,
// subblock-outer: each 1 x sb_w subblock runs the group's K tiles in one matmul_block_k (row MOP) and is packed once
// with packer L1 acc into the fp32 cb_hold (the group's tiles, 2 m_core x n_c, the same L1 tiles every group). The
// first subblock waits for the group's weight + A; the last pops the group's A.
// DEFERRED DRAIN: each subblock pops the PREVIOUS group's cb_hold tiles of itself just before its own matmul (they
// were packed n_sub - 1 subblocks ago), so the packer may re-reserve (accumulate onto) them and no group boundary
// waits for the previous group's last pack. The last group's blk[1] tiles stay pushed (piece_add waits for them).
// SLOT 0: in the last group blk[0]'s subblocks (s < n_sub0, the first ones) reload the previous groups' sum from
// those tiles (srcA, tf32) before popping them, run the group's K tiles on top and pack bf16 to `finished` slot 0;
// the packer pushes their cb_hold tiles WITHOUT writing them (cb_hold's write position stays in step, so blk[1]'s
// L1-acc packs land on blk[1]'s own tiles), and the unpacker pops those stale tiles after the window.
ALWI void window(uint32_t n_c, uint32_t sb_w) {
    constexpr uint32_t rows = 2 * m_core;
    constexpr uint32_t n_grp = n_ah + nkb * kb / kb_w - 1;  // round 0's K sub-rounds, then rounds 1 ..
    const uint32_t nsb = n_c / sb_w, n_sub = rows * nsb;
    const uint32_t n_sub0 = m_core * nsb, piece = m_core * n_c;  // blk[0]: subblocks [0, n_sub0), tiles [0, piece)
    reconfig_data_format(cb_w, cb_act);
    PACK((pack_reconfig_data_format(cb_hold)));
    ckernel::matmul_block_init<row_mop>(cb_act, cb_w, false, sb_w, 1, kb_w);
    uint32_t k0 = 0;  // K tiles of the groups before this one
    for (uint32_t q = 0; q < n_grp; ++q) {
        const uint32_t kq = q < n_ah ? a_head[q] : kb_w;
        const bool first_group = q == 0, last_group = q + 1 == n_grp;
        for (uint32_t s = 0; s < n_sub; ++s) {
            const uint32_t sr = s / nsb, sc = s % nsb;
            const bool direct = last_group && s < n_sub0;  // SLOT 0: blk[0] in the last group, straight to `finished`
            if (!first_group) {
                cb_wait_front(cb_hold, sb_w);  // the previous group's pack of this subblock (deferred drain)
            }
            tile_regs_acquire();
            if (direct && !first_group) {
                // DEST = the previous groups' fp32 sum (srcA, tf32), the group's K tiles accumulate on top
                reconfig_data_format_srca(cb_w, cb_hold);
                copy_init(cb_hold);
                copy_block(cb_hold, 0, 0, sb_w);
                reconfig_data_format_srca(cb_hold, cb_w);
                ckernel::matmul_block_init<row_mop>(cb_act, cb_w, false, sb_w, 1, kb_w);
            }
            if (!first_group) {
                cb_pop_front(cb_hold, sb_w);
            }
            if (s == 0) {
                if (q < n_ah) {
                    MaybeDeviceZoneScope("WIN-WAIT");  // the fast start's sub-rounds landing (unpack)
                    cb_wait_front(cb_w, (k0 + kq) * n_c);
                    cb_wait_front(cb_act, rows * kq);
                } else {
                    cb_wait_front(cb_w, (k0 + kq) * n_c);  // the weight round lands while the window runs
                    cb_wait_front(cb_act, rows * kq);
                }
            }
            ckernel::matmul_block_k<row_mop>(cb_act, cb_w, sr * kq, k0 * n_c + sc * sb_w, 0, false, sb_w, 1, kq, kq, n_c);
            if (s == n_sub - 1) {
                cb_pop_front(cb_act, rows * kq);
            }
            tile_regs_commit();
            if (direct) {
                MaybeDeviceZoneScope("WINDOW-SLOT0");
                pack_to_fin(sb_w);  // bf16, no L1 acc
                cb_reserve_back(cb_hold, sb_w);  // cb_hold's write position in step (blk[1] packs onto its own tiles)
                cb_push_back(cb_hold, sb_w);     // nothing written: popped after the window
                continue;
            }
            cb_reserve_back(cb_hold, sb_w);
            tile_regs_wait();
            if (last_group && s == n_sub0) {
                PACK((pack_reconfig_data_format(cb_hold)));  // after slot 0's bf16 packs
            }
            PACK((llk_pack_reconfig_l1_acc(first_group ? 0 : 1)));
            pack_block(0, cb_hold, sb_w);
            tile_regs_release();
            cb_push_back(cb_hold, sb_w);
        }
        k0 += kq;
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    // blk[0]'s stale cb_hold tiles (pushed unwritten in the last group) off the front: blk[1] is the front now
    cb_wait_front(cb_hold, piece);
    cb_pop_front(cb_hold, piece);
}

// K-block-outer step (compute_kernel_lib::matmul_block's sequence: packer_l1_acc, LastBlockTarget::Out,
// SubblockMajor, in0 WaitAndPopPerKBlock, in1 resident + per-K-block base offset, arrival add before the last pack),
// row MOP + matmul_block_k; step 2 runs the hold add at the start of K-block defer_at (no DEST held there).
ALWI void step_kblock_outer(uint32_t t, uint32_t target, uint32_t n_c, uint32_t sb_w, uint32_t defer_at, uint32_t w) {
    const uint32_t piece = m_core * n_c, w_block = kb * n_c, nsb = n_c / sb_w, a_block = m_core * kb;
    reconfig_data_format(cb_w, cb_act);
    PACK((pack_reconfig_data_format(cb_interm)));
    mm_init(sb_w);
    bool reload = false;
    uint32_t next_arr = 0;
    for (uint32_t block = 0; block < nkb; ++block) {
        const bool last = block == nkb - 1;
        if (t == 2 && block == defer_at) {
            hold_add(piece, sb_w);
        }
        cb_wait_front(cb_act, a_block);
        for (uint32_t sr = 0; sr < m_core; ++sr) {
            for (uint32_t sc = 0; sc < nsb; ++sc) {
                tile_regs_acquire();
                if (reload) {
                    reconfig_data_format_srca(cb_w, cb_interm);
                    copy_init(cb_interm);
                    cb_wait_front(cb_interm, sb_w);
                    copy_block(cb_interm, 0, 0, sb_w);
                    cb_pop_front(cb_interm, sb_w);
                    reconfig_data_format_srca(cb_interm, cb_w);
                    mm_init(sb_w);
                }
                mm_kblock(sr * kb, block * w_block + sc * sb_w, n_c, sb_w);
                if (last) {
                    if (next_arr == 0) {
                        wait_arrival(piece);
                    }
                    add_arrival(next_arr, sb_w);
                    tile_regs_commit();
                    if (target == cb_out) {
                        pack_out(next_arr, sb_w, w);  // output routing: per subblock, the last one to the reader
                    } else {
                        cb_reserve_back(target, sb_w);
                        tile_regs_wait();
                        PACK((pack_reconfig_data_format(target)));
                        PACK((llk_pack_reconfig_l1_acc(0)));
                        pack_block(0, target, sb_w);
                        tile_regs_release();
                        cb_push_back(target, sb_w);
                    }
                    next_arr += sb_w;
                } else {
                    tile_regs_commit();
                    cb_reserve_back(cb_interm, sb_w);
                    tile_regs_wait();
                    PACK((pack_reconfig_data_format(cb_interm)));
                    PACK((llk_pack_reconfig_l1_acc(block == 0 ? 0 : 1)));
                    pack_block(0, cb_interm, sb_w);
                    tile_regs_release();
                    cb_push_back(cb_interm, sb_w);
                }
            }
        }
        if (nkb >= 2 && block < nkb - 2) {
            for (uint32_t s = 0; s < piece; s += sb_w) {
                cb_wait_front(cb_interm, sb_w);
                cb_pop_front(cb_interm, sb_w);
            }
        }
        if (block == nkb - 2) {
            reload = true;
        }
        cb_pop_front(cb_act, a_block);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
}

// Lone-subblock core (m_core * n_c / sb_w == 1), steps 3 .. G-1: DEST-resident K — the one 1 x sb_w subblock
// accumulates ALL of K in fp32 DEST, popping each K-block of A as it consumes it (any ring depth), then DEST += the
// step's arrival (DEST -> srcA, arrival -> srcB) and one bf16 pack. The weight is resident (it landed in the window).
ALWI void step_dest_lone(uint32_t target, uint32_t n_c, uint32_t sb_w, uint32_t w) {
    const uint32_t piece = m_core * n_c, w_block = kb * n_c, a_block = m_core * kb;
    reconfig_data_format(cb_w, cb_act);
    PACK((pack_reconfig_data_format(target)));
    PACK((llk_pack_reconfig_l1_acc(0)));
    mm_init(sb_w);
    tile_regs_acquire();
    for (uint32_t b = 0; b < nkb; ++b) {
        cb_wait_front(cb_act, a_block);
        mm_kblock(0, b * w_block, n_c, sb_w);
        cb_pop_front(cb_act, a_block);
    }
    wait_arrival(piece);
    add_arrival(0, sb_w);
    tile_regs_commit();
    if (target == cb_out) {
        pack_out(0, sb_w, w);  // output routing: the piece split between the writer and the reader
        return;
    }
    cb_reserve_back(target, sb_w);
    tile_regs_wait();
    pack_block(0, target, sb_w);
    tile_regs_release();
    cb_push_back(target, sb_w);
}

// DEFERRED CHAIN (multi-subblock DEST-resident cores): every piece's arrival add runs half a step later than in the
// K-block-outer schedule, at a free DEST point of the NEXT step, so the step's matmul never waits on the transport:
//   step 2      no add; its K-sums are held fp32 in B(2);
//   step 3      start: slot 1 = window hold (cb_hold, the blk[1] rows) + arrival 0; middle (before subblock n_sub/2):
//               slot 2 = B(2) + arrival 1; its own K-sums -> B(3);
//   step t > 3  middle: slot t-1 = B(t-1) + arrival t-2;
//   step G-1    its own last subblock + arrival G-2 -> cb_out2 (the reader's part), the held ones finished from
//               B(G-1) after it, a subblock at a time -> cb_out (STEP-FINISH; output routing, pack_out).
// Runs where host early_chain() is off (a step short against a transport hop; the early chain then binds).
// (G = 3: step 2 is the last step, its middle add is slot 1 from cb_hold.) B(t) alternates cb_interm (t even) /
// cb_hold (t odd), so step t holds its own subblocks while step t-1's piece still waits for its arrival.
ALWI void step_dest_chain(uint32_t t, uint32_t n_c, uint32_t sb_w, uint32_t w) {
    const uint32_t piece = m_core * n_c, w_block = kb * n_c, nsb = n_c / sb_w, a_block = m_core * kb;
    const uint32_t n_sub = m_core * nsb;  // > 1
    const bool last_step = t == G - 1;
    const uint32_t own = (t % 2 == 0) ? cb_interm : cb_hold;
    const uint32_t prev = (t % 2 == 0) ? cb_hold : cb_interm;  // B(t - 1); t == 2: the window hold
    const bool add_start = t == 3;
    const bool add_mid = t >= 3 || G == 3;
    reconfig_data_format(cb_w, cb_act);
    PACK((pack_reconfig_data_format(own)));
    PACK((llk_pack_reconfig_l1_acc(0)));
    mm_init(sb_w);
    uint32_t a_rd0 = 0, a_step = 0;
    UNPACK(({
        a_rd0 = get_local_cb_interface(cb_act).fifo_rd_ptr;
        a_step = a_block * get_local_cb_interface(cb_act).fifo_page_size;
    }));
    for (uint32_t s = 0; s < n_sub; ++s) {
        if (s == 0 && add_start) {
            piece_add(cb_hold, piece, sb_w);
            PACK((pack_reconfig_data_format(own)));
        }
        if (s == n_sub / 2 && add_mid) {
            piece_add(prev, piece, sb_w);
            PACK((pack_reconfig_data_format(own)));
        }
        const uint32_t sr = s / nsb, sc = s % nsb;
        const bool first_sb = s == 0, last_sb = s == n_sub - 1;
        tile_regs_acquire();
        for (uint32_t b = 0; b < nkb; ++b) {
            if (first_sb) {
                cb_wait_front(cb_act, (b + 1) * a_block);  // progressive: starts on the first K-block
            }
            UNPACK(({
                auto& ca = get_local_cb_interface(cb_act);
                uint32_t pa = a_rd0 + b * a_step;
                if (pa >= ca.fifo_limit) {
                    pa -= ca.fifo_size;
                }
                ca.fifo_rd_ptr = pa;
            }));
            mm_kblock(sr * kb, b * w_block + sc * sb_w, n_c, sb_w);
            if (last_sb) {
                cb_pop_front(cb_act, a_block);  // fifo_rd_ptr is exact here: it points at K-block b
            }
        }
        if (last_step && last_sb) {
            wait_arrival(piece);
            add_arrival(s * sb_w, sb_w);
            tile_regs_commit();
            pack_out(s * sb_w, sb_w, w);  // output routing: the last subblock (packed first here) -> the reader
        } else {
            // the fp32 K-sum, exact, held until its arrival is added (this step's end, or the next step's middle)
            tile_regs_commit();
            cb_reserve_back(own, sb_w);
            tile_regs_wait();
            pack_block(0, own, sb_w);
            tile_regs_release();
            cb_push_back(own, sb_w);
        }
    }
    if (last_step) {
        // held subblocks s < n_sub - 1: DEST = B(t) (srcA, fp32) + arrival (srcB), packed bf16 at their offsets.
        MaybeDeviceZoneScope("STEP-FINISH");
        reconfig_data_format(cb_w, own, cb_act, cb_arr);
        add_init(own, cb_arr);
        for (uint32_t s = 0; s + 1 < n_sub; ++s) {
            cb_wait_front(own, sb_w);
            tile_regs_acquire();
            for (uint32_t j = 0; j < sb_w; ++j) {
                add_tiles(own, cb_arr, j, s * sb_w + j, j);
            }
            tile_regs_commit();
            pack_out(s * sb_w, sb_w, w);  // the writer's tiles, pushed per subblock
            cb_pop_front(own, sb_w);
        }
        cb_pop_front(cb_arr, piece + 1);  // + the arrival slot's stamp tile (stamped arrivals)
        reconfig_data_format(own, cb_w, cb_arr, cb_act);
    }
}

// EARLY CHAIN (Perf 2; CT arg 13, host early_chain(): G >= 4 and a step covers 1.3 transport hops; multi-subblock
// DEST-resident cores): every slot half a step earlier than step_dest_chain, so the last step's arrival lands by
// the last step's middle:
//   step 2      slot 1 = window hold (cb_hold, the blk[1] rows) + arrival 0, before subblock n_sub / 2; its own
//               K-sums -> B(2) = cb_interm;
//   step t >= 3 start: slot t-1 = B(t-1) (cb_interm) + arrival t-2; not last: its own K-sums -> cb_interm;
//   step G-1    from its middle on: subblock mid - 1 (mid = ceil(n_sub / 2)) + arrival G-2 right after its K
//               loop (DEST_TO_SRCA) and the held subblocks before it (cb_interm + arrival) bf16 -> cb_out, pushed
//               together; every later subblock + arrival right after its K loop, pushed per subblock (the writer
//               writes each push while the next subblock computes; n_sub 2: subblock 0 at the middle, then 1); the
//               last subblock -> cb_out2 (output routing: the reader writes the tail on NoC1).
// Slot order 0, 1, 2, ... is unchanged; B(t) is consumed at step t+1's start before step t+1 packs into cb_interm.
ALWI void step_dest_chain_early(uint32_t t, uint32_t n_c, uint32_t sb_w, uint32_t w) {
    const uint32_t piece = m_core * n_c, w_block = kb * n_c, nsb = n_c / sb_w, a_block = m_core * kb;
    const uint32_t n_sub = m_core * nsb;  // > 1
    const bool last_step = t == G - 1;
    const bool direct_out = last_step;  // the last step finalized into cb_out from its middle on
    const uint32_t mid = (n_sub + 1) / 2;  // subblocks before the middle point (where arrival G-2 is expected)
    const uint32_t own = cb_interm;
    reconfig_data_format(cb_w, cb_act);
    PACK((pack_reconfig_data_format(direct_out ? cb_out : own)));
    PACK((llk_pack_reconfig_l1_acc(0)));
    mm_init(sb_w);
    uint32_t a_rd0 = 0, a_step = 0;
    UNPACK(({
        a_rd0 = get_local_cb_interface(cb_act).fifo_rd_ptr;
        a_step = a_block * get_local_cb_interface(cb_act).fifo_page_size;
    }));
    for (uint32_t s = 0; s < n_sub; ++s) {
        if (s == 0 && t >= 3) {
            piece_add(cb_interm, piece, sb_w);  // slot t-1 = B(t-1) + arrival t-2
            PACK((pack_reconfig_data_format(direct_out ? cb_out : own)));
        }
        if (s == n_sub / 2 && t == 2) {
            piece_add(cb_hold, piece, sb_w);  // slot 1 = window hold + arrival 0
            PACK((pack_reconfig_data_format(own)));
        }
        const uint32_t sr = s / nsb, sc = s % nsb;
        const bool first_sb = s == 0, last_sb = s == n_sub - 1;
        tile_regs_acquire();
        for (uint32_t b = 0; b < nkb; ++b) {
            if (first_sb) {
                cb_wait_front(cb_act, (b + 1) * a_block);  // progressive: starts on the first K-block
            }
            UNPACK(({
                auto& ca = get_local_cb_interface(cb_act);
                uint32_t pa = a_rd0 + b * a_step;
                if (pa >= ca.fifo_limit) {
                    pa -= ca.fifo_size;
                }
                ca.fifo_rd_ptr = pa;
            }));
            mm_kblock(sr * kb, b * w_block + sc * sb_w, n_c, sb_w);
            if (last_sb) {
                cb_pop_front(cb_act, a_block);  // fifo_rd_ptr is exact here: it points at K-block b
            }
        }
        if (direct_out && s + 1 < mid) {
            // before the step's middle: held fp32 (own), finalized at the middle once the arrival is in
            tile_regs_commit();
            cb_reserve_back(own, sb_w);
            tile_regs_wait();
            PACK((pack_reconfig_data_format(own)));
            pack_block(0, own, sb_w);
            tile_regs_release();
            cb_push_back(own, sb_w);
        } else if (direct_out && s + 1 == mid) {
            // the middle: this subblock + arrival G-2 (DEST_TO_SRCA), then the held ones (own + arrival), all packed
            // bf16 at their offsets of the first mid subblocks of cb_out, pushed together (the writer's first chunks)
            wait_arrival(piece);
            add_arrival(s * sb_w, sb_w);
            tile_regs_commit();
            cb_reserve_back(cb_out, mid * sb_w);
            tile_regs_wait();
            PACK((pack_reconfig_data_format(cb_out)));
            for (uint32_t j = 0; j < sb_w; ++j) {
                pack_tile<true>(j, cb_out, s * sb_w + j);
            }
            tile_regs_release();
            if (s > 0) {
                MaybeDeviceZoneScope("STEP-FINISH");
                reconfig_data_format(cb_w, own, cb_act, cb_arr);
                add_init(own, cb_arr);
                for (uint32_t h = 0; h < s; ++h) {
                    cb_wait_front(own, sb_w);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < sb_w; ++j) {
                        add_tiles(own, cb_arr, j, h * sb_w + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < sb_w; ++j) {
                        pack_tile<true>(j, cb_out, h * sb_w + j);
                    }
                    tile_regs_release();
                    cb_pop_front(own, sb_w);
                }
                reconfig_data_format(own, cb_w, cb_arr, cb_act);
                mm_init(sb_w);
            }
            cb_push_back(cb_out, mid * sb_w);
        } else if (direct_out) {
            // after the middle: straight from DEST, pushed per subblock (written while the next one computes); the
            // last subblock -> the reader (output routing)
            add_arrival(s * sb_w, sb_w);
            tile_regs_commit();
            pack_out(s * sb_w, sb_w, w);
        } else {
            tile_regs_commit();
            cb_reserve_back(own, sb_w);
            tile_regs_wait();
            pack_block(0, own, sb_w);
            tile_regs_release();
            cb_push_back(own, sb_w);
        }
    }
    if (direct_out) {
        cb_pop_front(cb_arr, piece + 1);  // + the arrival slot's stamp tile (stamped arrivals)
    }
}

void kernel_main() {
    const uint32_t n_c = get_arg_val<uint32_t>(0);       // output columns of this core
    const uint32_t sb_w = get_arg_val<uint32_t>(1);      // subblock width (divides n_c, <= DEST limit)
    const uint32_t defer_at = get_arg_val<uint32_t>(2);  // step-2 K-block of the hold add (K-block-outer steps)
    const uint32_t w_out = get_arg_val<uint32_t>(3);     // output routing: piece tiles [0, w_out) -> cb_out (writer)
    const uint32_t piece = m_core * n_c;
    const uint32_t w_block = kb * n_c;
    const bool lone = m_core * (n_c / sb_w) == 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_w, cb_out);

    // ---- window: steps 0 and 1 as one 2 m_core-row matmul, K-blocks paced by the weight feed ----
    {
        MaybeDeviceZoneScope("MATMUL-WINDOW");
        window(n_c, sb_w);
    }

    // ---- steps 2 .. G-1 ----
    for (uint32_t t = 2; t < G; ++t) {
        MaybeDeviceZoneScope("MATMUL-STEP");
        if (!lone && dest_k_multi) {
            if constexpr (early_chain) {
                step_dest_chain_early(t, n_c, sb_w, w_out);  // early chain: pops its arrivals itself
            } else {
                step_dest_chain(t, n_c, sb_w, w_out);  // deferred chain: pops its arrivals itself
            }
            continue;
        }
        const uint32_t target = (t + 1 < G) ? cb_fin : cb_out;
        if (lone && t != 2) {
            step_dest_lone(target, n_c, sb_w, w_out);
        } else {
            step_kblock_outer(t, target, n_c, sb_w, defer_at, w_out);
        }
        cb_pop_front(cb_arr, piece + 1);  // + the arrival slot's stamp tile (stamped arrivals)
    }
    cb_pop_front(cb_w, nkb * w_block);
}
