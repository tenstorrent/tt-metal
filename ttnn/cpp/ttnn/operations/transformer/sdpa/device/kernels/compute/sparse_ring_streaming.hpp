// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute helpers of sparse ring attention (sparse_ring_sdpa.cpp): the per-piece step over the resident Q
// chunks and the ring-iteration driver. Depends on primitives from compute_common.hpp (must be included first).
// The generic streaming helpers it shares with compute_streaming.hpp live in sdpa_streaming_common.hpp.

#pragma once

#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/chunked_prefill_utils.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_balance_plan.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_prof.hpp"

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/experimental/sdpa_sub_custom.h"
#include "internal/tt-1xx/cache.h"  // invalidate_l1_cache on every compute thread (plan records read from L1)
#endif
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/dataflow/circular_buffer.h"

// BH benefits from blocked pack at width 4; WH keeps the threshold at 8 because
// width-4 blocked-pack reconfiguration costs more than it saves there.
#ifdef ARCH_BLACKHOLE
constexpr uint32_t MIN_BLOCKED_PACK_TILES = 4;
#else
constexpr uint32_t MIN_BLOCKED_PACK_TILES = 8;
#endif
ALWI bool should_use_blocked_pack_width(uint32_t pack_width) { return pack_width >= MIN_BLOCKED_PACK_TILES; }

#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa_streaming_common.hpp"

#if defined(ARCH_WORMHOLE)
// Wormhole: a TRISC has 2 KB of local memory (Blackhole: 4 KB), 1 KB of which the firmware's CB table takes, so the
// deepest call chain here (kernel_main > res_run_groups > sdpa_resident_piece_step_compact > res_s5_flush >
// res_pv_member > LLK, ~1 KB of frames) overflows the stack into the CB table and the kernel hangs on its first call.
// The member / run tables, the piece list and the per-step state therefore live in an L1 scratch CB
// (cb_stack_scratch, one kSparseRingScratchPerTrisc region per TRISC) instead of on the stack. Blackhole keeps them on
// the stack. Offsets within a TRISC's region, bytes:
//   0 W[32]  64 off[32] (u16)  128 ResidentStepState (<= 256)  384 m_chunk[32]  416 m_width[32]  448 m_nruns[32]
//   512 m_cols[32 * 16]  1024 m_ws[32 * 16]  1600 blk_tiles[32]  1632 bias_cols[32]  1664 seg_mask[32]
//   1792 seg_first[32]  (end 1824)
#define SPARSE_RING_L1_TABLES 1
#if defined(TRISC_UNPACK)
constexpr uint32_t kSparseRingTriscIndex = 0;
#elif defined(TRISC_MATH)
constexpr uint32_t kSparseRingTriscIndex = 1;
#else
constexpr uint32_t kSparseRingTriscIndex = 2;
#endif
constexpr uint32_t kSparseRingScratchPerTrisc = 2048;
template <typename T = uint8_t>
inline T* sparse_ring_l1_scratch(uint32_t byte_offset) {
    constexpr uint32_t cb_stack_scratch = get_named_compile_time_arg_val("cb_stack_scratch");
    const uint32_t base = get_tile_address(cb_stack_scratch, 0) + kSparseRingTriscIndex * kSparseRingScratchPerTrisc;
    return reinterpret_cast<T*>(base + byte_offset);
}
#if defined(TRISC_UNPACK)
// The unpack thread's chain is still ~910 B at -O2 with the tables in L1 (budget ~830 B: 992 B of stack region less
// the kernel's globals); -Os brings it to ~670 B. The pack thread fits at -O2 (~720 B) and cannot build at -Os (a
// ttinsn immediate stops folding), so only the unpack thread is size-optimized.
#pragma GCC optimize("Os")
#endif
#endif

// ============ Resident Q: in-place slot state, lazy running max, fused per-piece steps ============

// Wormhole unpack and pack threads: these helpers are outlined to save code space, but every outlined frame on the
// deep resident-step chain saves its own registers on a ~720-770 B stack; on those threads they are inlined instead.
#if defined(ARCH_WORMHOLE) && (defined(TRISC_UNPACK) || defined(TRISC_PACK))
#define SR_WH_UNPACK_INLINE __attribute__((always_inline)) inline
#define SR_WH_UNPACK_LAMBDA_INLINE __attribute__((always_inline))
#else
#define SR_WH_UNPACK_LAMBDA_INLINE
#define SR_WH_UNPACK_INLINE __attribute__((noinline, noclone))
#endif

// Helpers of the per-piece step, reached from several sites on every TRISC: outlined to fit the kernel config buffer.

// Packs a DEST batch of units into the compact score scratch: unit u = member unit_g[u], score column unit_c0[u],
// width unit_cw[u]; row r of member g is at off[g] + r * W[g]. Blocked (one call per row) when the unit is at least
// MIN_BLOCKED_PACK_TILES wide, per tile otherwise; the pack width is reconfigured only when it changes (pk_w).
template <uint32_t Sq_chunk_t, uint32_t cb>
static __attribute__((noinline, noclone)) void res_pack_units(
    const uint8_t* unit_g,
    const uint8_t* unit_c0,
    const uint8_t* unit_cw,
    uint32_t uu,
    const uint16_t* off,
    const uint8_t* W,
    uint32_t& pk_w) {
    uint32_t dst = 0;
    for (uint32_t u = 0; u < uu; ++u) {
        const uint32_t cw = unit_cw[u];
        const bool blocked = should_use_blocked_pack_width(cw);
        const uint32_t want = blocked ? cw : 1u;
        if (want != pk_w) {
            configure_pack_width(cb, want);
            pk_w = want;
        }
        const uint32_t g = unit_g[u];
        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
            const uint32_t idx = off[g] + r * W[g] + unit_c0[u];
            if (blocked) {
                sdpa_pack_tile_ooo(dst, cb, idx);
                dst += cw;
            } else {
                for (uint32_t c = 0; c < cw; ++c) {
                    sdpa_pack_tile_ooo(dst++, cb, idx + c);
                }
            }
        }
    }
}

// Members sorted by width (stable insertion sort of the member rows, in place: the tables are the caller's one
// shared set, so no copy lands on the compute threads' stack), then stepped in groups of at most kQkCap scratch tiles
// (Sq_chunk_t x width per member).
template <uint32_t kRunStride, uint32_t Sq_chunk_t, uint32_t kQkCap, typename StepFn>
static __attribute__((noinline, noclone)) void res_run_groups(
    StepFn& run_step,
    uint8_t* members,
    uint8_t* widths,
    uint8_t* runs,
    uint8_t* runws,
    uint8_t* nruns,
    const uint32_t n,
    const bool apply_col_bias) {
    const auto swap8 = [](uint8_t* t, uint32_t a, uint32_t b) {
        const uint8_t x = t[a];
        t[a] = t[b];
        t[b] = x;
    };
    for (uint32_t i = 1; i < n; ++i) {
        for (uint32_t j = i; j > 0 && widths[j - 1] > widths[j]; --j) {
            swap8(members, j - 1, j);
            swap8(widths, j - 1, j);
            swap8(nruns, j - 1, j);
            for (uint32_t s = 0; s < kRunStride; ++s) {
                swap8(runs, (j - 1) * kRunStride + s, j * kRunStride + s);
                swap8(runws, (j - 1) * kRunStride + s, j * kRunStride + s);
            }
        }
    }
    uint32_t g0 = 0;
    while (g0 < n) {
        uint32_t g1 = g0;
        uint32_t tiles = 0;
        while (g1 < n && tiles + Sq_chunk_t * widths[g1] <= kQkCap) {
            tiles += Sq_chunk_t * widths[g1];
            ++g1;
        }
        ASSERT(g1 > g0);  // one member always fits: Sq_chunk_t x Sk_chunk_t <= kQkCap
        run_step(members + g0, g1 - g0, runs + g0 * kRunStride, runws + g0 * kRunStride, nruns + g0, apply_col_bias);
        g0 = g1;
    }
}

// Per-step state of the compact step's DEST-batch issue, shared with its flushes (res_s1_flush, res_s5_flush),
// which are outlined to fit the kernel config buffer.
template <uint32_t kDst, uint32_t kMaxMembers>
struct ResidentStepState {
    // The step's member tables (set once per step).
    const uint8_t* slots = nullptr;
    const uint8_t* run_cols = nullptr;
    const uint8_t* run_ws = nullptr;
    const uint8_t* n_runs = nullptr;
    const uint8_t* W = nullptr;
    const uint16_t* off = nullptr;
    uint32_t initialized_mask = 0;
    // The open DEST batch: units (member, first score column, width) and the tiles they occupy.
    uint8_t unit_g[kDst];
    uint8_t unit_c0[kDst];
    uint8_t unit_cw[kDst];
    uint32_t uu = 0;
    uint32_t uu_tiles = 0;
    uint32_t pk_w = 0;  // pack MOP width in effect (0: unknown)
    // S5/S6 interleave (see the step).
    uint8_t cbatch[kMaxMembers];   // S5 batch holding member g's last unit, valid for g < n_done
    uint32_t n_done = 0;           // members whose S5 units have all been issued (members finish in order)
    uint32_t batch_idx = 0;        // S5 batches flushed so far (the open batch has this index)
    bool batch_completes = false;  // the open S5 batch holds some member's last unit
    uint32_t init_cw = 0;          // broadcast-subtract MOP width in effect (0: a matmul MOP is)
    uint32_t pv_stride = 0;        // P@V MOP row stride in effect (0: the subtract MOP is)
    bool mm_fmt = false;           // unpacker srcA format: V (true) or the intermediate (false)
    bool v_waited = false;
    uint32_t v_wait_tiles = 0;  // the step's V entries (one piece, or a pair with pair_steps)
    uint32_t s6_next = 0;  // next member whose P@V is pending
};

// P@V of one member of the compact step (S6): pv_w-wide sub-blocks of its Sq_chunk_t x vDHt output, one DEST batch
// each, K dimension = the member's kept width (its run table; row stride w in the compact scratch), packed to the
// slot's rows of cb_prev_out and L1-accumulated for an initialized slot. The matmul MOP is (re)issued when the
// stride in effect differs, the pack MOP when the width in effect differs (pk_w is shared with the S5 packs).
// Outlined: it is reached from the S5 flush sites of the interleaved S5/S6 loop.
template <uint32_t Sq_chunk_t, uint32_t vDHt, uint32_t pv_w, uint32_t cb_qkt_im, uint32_t cb_v_in, uint32_t cb_prev_out>
static SR_WH_UNPACK_INLINE void res_pv_member(
    const uint32_t slot,
    const bool acc,
    const uint32_t w,
    const uint32_t off_g,
    const uint8_t* run_cols,
    const uint8_t* run_ws,
    const uint32_t n_runs,
    uint32_t& pv_stride,
    uint32_t& pk_w) {
    if (pv_stride != w) {
        sdpa_pv_mm_setup(cb_qkt_im, cb_v_in, false, pv_w, Sq_chunk_t, w);
        pv_stride = w;
    }
    const bool blocked = should_use_blocked_pack_width(pv_w);
    const uint32_t want = blocked ? pv_w : 1u;
    const uint32_t out_row0 = slot * Sq_chunk_t;
    for (uint32_t v0 = 0; v0 < vDHt; v0 += pv_w) {
        tile_regs_acquire();
        uint32_t col = 0;
        for (uint32_t s = 0; s < n_runs; ++s) {
            const uint32_t rw = run_ws[s];
            for (uint32_t t = 0; t < rw; ++t) {
                if constexpr (SRP_ABLATE & 4) {
                    continue;
                }
                sdpa_matmul_block_no_mop(
                    cb_qkt_im,
                    cb_v_in,
                    off_g + col + t,
                    (static_cast<uint32_t>(run_cols[s]) + t) * vDHt + v0,
                    0,
                    false,
                    pv_w,
                    Sq_chunk_t,
                    w);
            }
            col += rw;
        }
        tile_regs_commit();
        tile_regs_wait();
        if (want != pk_w) {
            configure_pack_width(cb_prev_out, want);
            pk_w = want;
        }
        PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
            const uint32_t idx = (out_row0 + r) * vDHt + v0;
            if (blocked) {
                sdpa_pack_tile_ooo(r * pv_w, cb_prev_out, idx);
            } else {
                for (uint32_t c = 0; c < pv_w; ++c) {
                    sdpa_pack_tile_ooo(r * pv_w + c, cb_prev_out, idx + c);
                }
            }
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        tile_regs_release();
    }
}

// S1 flush of the compact step: commit the open Q@K^T DEST batch and pack its units into the compact scratch.
template <uint32_t Sq_chunk_t, uint32_t cb_qkt_im, uint32_t kDst, uint32_t kMaxMembers>
static SR_WH_UNPACK_INLINE void res_s1_flush(ResidentStepState<kDst, kMaxMembers>& st) {
    if (st.uu == 0) {
        return;
    }
    tile_regs_commit();
    tile_regs_wait();
    if constexpr (!(SRP_ABLATE & 16)) {
        res_pack_units<Sq_chunk_t, cb_qkt_im>(st.unit_g, st.unit_c0, st.unit_cw, st.uu, st.off, st.W, st.pk_w);
    }
    tile_regs_release();
    st.uu = 0;
    st.uu_tiles = 0;
}

// S5 flush of the compact step: commit the open subtract batch, exp it in DEST on the pack thread (packer ReLU
// zero, so the subtracted-max underflow packs as 0), pack the units back in place, post the batch's PACK_DONE
// token if it holds some member's last unit, then issue the P@V (S6) of every member whose completion batch is at
// least one S5 batch old (all remaining members when `final`). See the step's S5 + S6 comment for the ordering.
template <
    uint32_t Sq_chunk_t,
    uint32_t vDHt,
    uint32_t pv_w,
    uint32_t kMaxRuns,
    uint32_t kDst,
    uint32_t kMaxMembers,
    uint32_t cb_qkt_im,
    uint32_t cb_v_in,
    uint32_t cb_prev_out>
static SR_WH_UNPACK_INLINE void res_s5_flush(ResidentStepState<kDst, kMaxMembers>& st, const bool final) {
    if (st.uu > 0) {
        tile_regs_commit();
        tile_regs_wait();
        PACK((llk_pack_relu_config(ReluConfig::zero())));
        constexpr int iterations = 32;
        constexpr VectorMode vector_mode_exp = VectorMode::None;
        for (uint32_t i = 0; i < st.uu_tiles; ++i) {
            if constexpr (SRP_ABLATE & 2) {
                break;
            }
            exp_packthread_tile<true, false, InputClamping::None, iterations>(i, vector_mode_exp);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        if constexpr (!(SRP_ABLATE & 32)) {
            res_pack_units<Sq_chunk_t, cb_qkt_im>(st.unit_g, st.unit_c0, st.unit_cw, st.uu, st.off, st.W, st.pk_w);
        }
        PACK((llk_pack_relu_config(ReluConfig::none())));
        if (st.batch_completes) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        }
        tile_regs_release();
        st.uu = 0;
        st.uu_tiles = 0;
        st.batch_completes = false;
        ++st.batch_idx;
    }
    // One packer switch to the Float32 output slots per flush (the pack MOP depends only on DEST's format: pk_w holds).
    bool pv_pack_fmt = false;
    while (st.s6_next < st.n_done && (final || static_cast<uint32_t>(st.cbatch[st.s6_next]) + 1u < st.batch_idx)) {
        const uint32_t g = st.s6_next;
        if (!pv_pack_fmt) {
            sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_prev_out>();
            pv_pack_fmt = true;
        }
        if (!st.v_waited) {
            CircularBuffer(cb_v_in).wait_front(st.v_wait_tiles);
            st.v_waited = true;
        }
        if (g == 0 || st.cbatch[g] != st.cbatch[g - 1]) {
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
        }
        if (!st.mm_fmt) {
            sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_v_in, cb_qkt_im, cb_qkt_im>();
            st.mm_fmt = true;
        }
        st.init_cw = 0;
        const uint32_t slot = st.slots[g];
        res_pv_member<Sq_chunk_t, vDHt, pv_w, cb_qkt_im, cb_v_in, cb_prev_out>(
            slot,
            ((st.initialized_mask >> slot) & 1u) != 0,
            st.W[g],
            st.off[g],
            st.run_cols + g * kMaxRuns,
            st.run_ws + g * kMaxRuns,
            st.n_runs[g],
            st.pv_stride,
            st.pk_w);
        ++st.s6_next;
    }
    if (pv_pack_fmt) {
        sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_qkt_im>();
    }
}

// Normalizes one slot from the front of the Float32 output and sum slots into cb_out. Per Q tile row the sum tile is
// first copied to bf16 in cb_recip_scratch (the matmul cannot unpack Float32 into the 16-bit DEST). Unpacker in the
// intermediate format and packer in cb_recip_scratch's on entry and exit.
// With `stats` (a side block), each row first pushes its stored max and its row sum to cb_side_stats for the writer.
template <
    uint32_t Sq_chunk_t,
    uint32_t vDHt,
    uint32_t cb_col_identity,
    uint32_t cb_recip_scratch,
    uint32_t cb_out,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t cb_max_in,
    uint32_t cb_side_stats,
    bool side_on>
static __attribute__((noinline, noclone)) void res_normalize_slot(
    [[maybe_unused]] const bool stats, [[maybe_unused]] const uint32_t max_row0) {
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t batch = vDHt < kDst ? vDHt : kDst;
    CircularBuffer(cb_col_identity).wait_front(1);
    sdpa_maybe_reconfig_data_format<cb_recip_scratch, cb_sum_in, cb_recip_scratch, cb_recip_scratch>();
    for (uint32_t s = 0; s < Sq_chunk_t; ++s) {
        copy_init(cb_sum_in);
        CircularBuffer(cb_sum_in).wait_front(1);
        CircularBuffer(cb_recip_scratch).reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_sum_in, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        if (s > 0) {
            sdpa_maybe_pack_reconfig_data_format<cb_out, cb_recip_scratch>();
        }
        configure_single_tile_pack(cb_recip_scratch);
        pack_tile(0, cb_recip_scratch);
        tile_regs_release();
        CircularBuffer(cb_recip_scratch).push_back(1);
        CircularBuffer(cb_sum_in).pop_front(1);

        if (side_on && stats) {
            sdpa_maybe_reconfig_data_format<cb_sum_in, cb_max_in, cb_recip_scratch, cb_recip_scratch>();
            copy_init(cb_max_in);
            CircularBuffer(cb_side_stats).reserve_back(2);
            tile_regs_acquire();
            copy_tile(cb_max_in, max_row0 + s, 0);
            tile_regs_commit();
            tile_regs_wait();
            configure_single_tile_pack(cb_side_stats);
            pack_tile(0, cb_side_stats);
            tile_regs_release();
            sdpa_maybe_reconfig_data_format<cb_max_in, cb_sum_in, cb_recip_scratch, cb_recip_scratch>();
        }
        sdpa_maybe_reconfig_data_format<cb_sum_in, cb_col_identity, cb_recip_scratch, cb_recip_scratch>();
        matmul_block_init(cb_recip_scratch, cb_col_identity, 0, 1, 1, 1);
        CircularBuffer(cb_recip_scratch).wait_front(1);
        if (side_on && stats) {
            // The row sum (column 0) before the reciprocal: the same product as below.
            tile_regs_acquire();
            matmul_block(cb_recip_scratch, cb_col_identity, 0, 0, 0, 0, 1, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_side_stats);
            tile_regs_release();
            CircularBuffer(cb_side_stats).push_back(2);
            configure_single_tile_pack(cb_recip_scratch);
        }
        tile_regs_acquire();
        matmul_block(cb_recip_scratch, cb_col_identity, 0, 0, 0, 0, 1, 1, 1);
        recip_tile_init();
#ifdef ARCH_BLACKHOLE
        MATH((recip_tile(0, VectorMode::C)));
#else
        MATH((recip_tile_first_column_wh_idst0_direct()));
#endif
        tile_regs_commit();
        CircularBuffer(cb_recip_scratch).pop_front(1);
        CircularBuffer(cb_recip_scratch).reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_recip_scratch);
        tile_regs_release();
        CircularBuffer(cb_recip_scratch).push_back(1);

        sdpa_maybe_reconfig_data_format<cb_col_identity, cb_prev_out, cb_recip_scratch, cb_recip_scratch>();
        mul_bcast_cols_init(cb_prev_out, cb_recip_scratch);
        sdpa_maybe_pack_reconfig_data_format<cb_recip_scratch, cb_out>();
        CircularBuffer(cb_prev_out).wait_front(vDHt);
        CircularBuffer(cb_recip_scratch).wait_front(1);
        CircularBuffer(cb_out).reserve_back(vDHt);
        for (uint32_t base = 0; base < vDHt; base += batch) {
            const uint32_t n = vDHt - base < batch ? vDHt - base : batch;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_prev_out, cb_recip_scratch, base + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        CircularBuffer(cb_out).push_back(vDHt);
        CircularBuffer(cb_recip_scratch).pop_front(1);
        CircularBuffer(cb_prev_out).pop_front(vDHt);
    }
    sdpa_maybe_reconfig_data_format<cb_prev_out, cb_recip_scratch, cb_recip_scratch, cb_recip_scratch>();
    sdpa_maybe_pack_reconfig_data_format<cb_out, cb_recip_scratch>();
}

// ---- Per-piece step ----
/**
 * One K/V piece (or pooled entry) applied to a group of resident Q chunks ("members"), in place on their slots.
 * The step batches matmul calls, packs and per-stage round trips:
 *  1. Compact score layout. Member g's scores occupy Sq_chunk_t rows of exactly W_g tiles (its kept width) at
 *     offset off[g] = sum of the earlier members' Sq_chunk_t x W; the row stride is W_g, not the piece width. A
 *     step can then hold every chunk of the head that keeps a block of the piece (the capacity is the scratch's
 *     tile count, qk_cap), so there is one step per piece instead of one per sub-group of four, and each stage
 *     runs several DEST batches back to back (half-sync DEST overlaps math and pack across them).
 *  2. Runs of adjacent kept blocks are one run of 2, 4, ... tiles (run_ws[g * kMaxRuns + s]); a unit of up to
 *     qk_cw_cap columns is one matmul call and, when it is >= MIN_BLOCKED_PACK_TILES wide, one pack call per row
 *     instead of one per tile. The same for the exp stage.
 *  3. P@V uses the widest sub-block DEST allows (pv_w = min(vDHt, kDst / Sq_chunk_t)): fewer matmul calls per
 *     member and blocked output packs.
 * Members with equal widths should be adjacent in the group (the caller sorts by width): the row-max reduce, the
 * subtract and the two P@V setups are configured per width and re-issued only when it changes.
 *  4. The exp stage and the P@V are interleaved per member (see S5 + S6 below): the P@V of the members
 *     finished in one S5 batch runs under the exp and packs of the next, with one PACK_DONE token per S5 batch.
 * The running max is lazy (S2-S4: the state is rescaled only when some row's max grows past a threshold), the row
 * sum is P x I (one partial sum per column, collapsed at normalization), and the pooled entries add their column
 * bias before the max. run_cols / run_ws / n_runs are per member; a pooled entry is one run of its active width from
 * column 0 with apply_col_bias.
 */
template <
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t scale_fp32,
    uint32_t qkt_subblock_w,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_sum_identity,
    uint32_t cb_max_scratch,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_in,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t cb_out,
    uint32_t cb_pooled_bias,
    uint32_t cb_key_bias,
    uint32_t v_cb_physical_width_t,
    uint32_t qk_cap,
    uint32_t stats_cap,
    uint32_t kStepPieces>
static SR_WH_UNPACK_INLINE void sdpa_resident_piece_step_compact(
    const uint8_t* slots,
    const uint32_t n_slots,
    const uint8_t* run_cols,
    const uint8_t* run_ws,
    const uint8_t* n_runs,
    const uint32_t initialized_mask,
    const bool apply_col_bias,
    const uint32_t n_entries,
    const uint8_t* bias_cols,
    const uint32_t n_bias) {
    SRP_BEGIN(0);
    SRP_BEGIN(1);
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t kBlockTiles = get_named_compile_time_arg_val("block_tiles");
    // A step covers n_entries (1, or 2 with kStepPieces == 2: pair steps) consecutive K/V entries of the CB. Run
    // columns are step columns: column c is tile c % Sk_chunk_t of entry c / Sk_chunk_t (runs never cross an entry),
    // so K^T tiles are addressed per entry and V rows, whose entries are contiguous rows of vDHt tiles, linearly.
    constexpr uint32_t kMaxRuns = (Sk_chunk_t / kBlockTiles) * kStepPieces;
    constexpr uint32_t kMaxMembers = 32;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t kt_entry_tiles = DHt * Sk_chunk_t;
    constexpr uint32_t v_entry_tiles = Sk_chunk_t * v_cb_physical_width_t;
    static_assert(v_cb_physical_width_t == vDHt, "resident mode addresses V rows at a vDHt tile stride");
    static_assert(Sk_chunk_t % kBlockTiles == 0, "a piece holds whole blocks");
    constexpr uint32_t max_cols_per_acq = kDst / Sq_chunk_t;
    static_assert(max_cols_per_acq >= 1, "one Q chunk row of one tile column must fit DEST");
    constexpr uint32_t qk_cw_cap = qkt_subblock_w < max_cols_per_acq ? qkt_subblock_w : max_cols_per_acq;
    constexpr uint32_t pv_w = vDHt < max_cols_per_acq ? vDHt : max_cols_per_acq;
    static_assert(vDHt % pv_w == 0, "vDHt must be a multiple of the P@V sub-block width");
    constexpr uint32_t pv_unit_tiles = Sq_chunk_t * pv_w;
    static_assert(pv_unit_tiles <= kDst, "a P@V sub-block must fit DEST");
    constexpr uint32_t stat_slots_per_acq = kDst / Sq_chunk_t;
    constexpr uint32_t alpha_slots_per_acq = kDst / (2 * Sq_chunk_t);
    static_assert(alpha_slots_per_acq >= 1, "the alpha and the new max of one slot must fit DEST together");
    static_assert(Sq_chunk_t <= kDst, "salad_correct_fused needs one Q chunk column in DEST");
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    ASSERT(n_slots >= 1 && n_slots <= kMaxMembers);
    const auto slot_init = [&](uint32_t g) -> bool { return ((initialized_mask >> slots[g]) & 1u) != 0; };
    const auto run_col = [&](uint32_t g, uint32_t s) -> uint32_t {
        return static_cast<uint32_t>(run_cols[g * kMaxRuns + s]);
    };
    const auto run_wd = [&](uint32_t g, uint32_t s) -> uint32_t {
        return static_cast<uint32_t>(run_ws[g * kMaxRuns + s]);
    };
    // Member widths and compact offsets.
#if defined(SPARSE_RING_L1_TABLES)
    static_assert(kMaxMembers <= 32, "the L1 scratch layout holds 32 members");
    uint8_t* const W = sparse_ring_l1_scratch<uint8_t>(0);
    uint16_t* const off = sparse_ring_l1_scratch<uint16_t>(64);
#else
    uint8_t W[kMaxMembers];
    uint16_t off[kMaxMembers];
#endif
    uint32_t total = 0;
    uint32_t q_wait_tiles = 0;
    for (uint32_t g = 0; g < n_slots; ++g) {
        uint32_t w = 0;
        for (uint32_t s = 0; s < n_runs[g]; ++s) {
            w += run_wd(g, s);
        }
        ASSERT(n_runs[g] >= 1 && w >= 1 && w <= Sk_chunk_t * n_entries);
        W[g] = static_cast<uint8_t>(w);
        off[g] = static_cast<uint16_t>(total);
        total += Sq_chunk_t * w;
        const uint32_t t = (static_cast<uint32_t>(slots[g]) + 1) * q_chunk_tiles;
        q_wait_tiles = t > q_wait_tiles ? t : q_wait_tiles;
    }
    ASSERT(total <= qk_cap);
    const auto sidx = [&](uint32_t g, uint32_t r, uint32_t c) -> uint32_t { return off[g] + r * W[g] + c; };

    // ---- S1: Q@K^T into the compact scratch. Units: (member, run, column batch of cw <= qk_cw_cap). ----
    ASSERT(n_entries >= 1 && n_entries <= kStepPieces && (!apply_col_bias || n_entries == 1));
    SRP_ADD(8, 1);
    SRP_ADD(9, total);
    SRP_ADD(11, n_slots);
    SRP_BEGIN(2);
    CircularBuffer(cb_qkt_im).reserve_back(qk_cap);
    CircularBuffer(cb_kt_in).wait_front(kt_entry_tiles * n_entries);
    CircularBuffer(cb_q_in).wait_front(q_wait_tiles);
    SRP_END(2);
    sdpa_maybe_pack_reconfig_data_format<cb_out, cb_qkt_im>();
    sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_kt_in, cb_qkt_im, cb_q_in>();
#if defined(SPARSE_RING_L1_TABLES)
    static_assert(
        sizeof(ResidentStepState<kDst, kMaxMembers>) <= 256, "the L1 scratch layout holds a 256 B step state");
    ResidentStepState<kDst, kMaxMembers>& st = *sparse_ring_l1_scratch<ResidentStepState<kDst, kMaxMembers>>(128);
    st = ResidentStepState<kDst, kMaxMembers>{};
#else
    ResidentStepState<kDst, kMaxMembers> st{};
#endif
    st.v_wait_tiles = v_entry_tiles * n_entries;
    st.slots = slots;
    st.run_cols = run_cols;
    st.run_ws = run_ws;
    st.n_runs = n_runs;
    st.W = W;
    st.off = off;
    st.initialized_mask = initialized_mask;
    {
        uint32_t mm_cw = 0;
        for (uint32_t g = 0; g < n_slots; ++g) {
            uint32_t col = 0;
            for (uint32_t s = 0; s < n_runs[g]; ++s) {
                const uint32_t rw = run_wd(g, s);
                for (uint32_t q0 = 0; q0 < rw;) {
                    const uint32_t cw = rw - q0 < qk_cw_cap ? rw - q0 : qk_cw_cap;
                    if (st.uu_tiles + Sq_chunk_t * cw > kDst) {
                        res_s1_flush<Sq_chunk_t, cb_qkt_im, kDst, kMaxMembers>(st);
                    }
                    if (st.uu == 0) {
                        tile_regs_acquire();
                    }
                    if (cw != mm_cw) {
                        sdpa_mm_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
                        mm_cw = cw;
                    }
                    uint32_t in0 = slots[g] * q_chunk_tiles;
                    const uint32_t c1 = run_col(g, s) + q0;
                    uint32_t in1 = (c1 / Sk_chunk_t) * kt_entry_tiles + c1 % Sk_chunk_t;
                    for (uint32_t d = 0; d < DHt; ++d) {
                        if constexpr (SRP_ABLATE & 1) {
                            break;
                        }
                        sdpa_matmul_block_no_mop(cb_q_in, cb_kt_in, in0, in1, st.uu_tiles, true, cw, Sq_chunk_t, DHt);
                        in0++;
                        in1 += Sk_chunk_t;
                    }
                    st.unit_g[st.uu] = static_cast<uint8_t>(g);
                    st.unit_c0[st.uu] = static_cast<uint8_t>(col + q0);
                    st.unit_cw[st.uu] = static_cast<uint8_t>(cw);
                    ++st.uu;
                    st.uu_tiles += Sq_chunk_t * cw;
                    q0 += cw;
                }
                col += rw;
            }
        }
        res_s1_flush<Sq_chunk_t, cb_qkt_im, kDst, kMaxMembers>(st);
    }
    sdpa_maybe_reconfig_data_format<cb_kt_in, cb_qkt_im, cb_q_in, cb_qkt_im>();
    if (apply_col_bias) {
        // Pooled entry: every member one contiguous run from column 0 with its own bias tile row (the same row for
        // each of its Q tile rows), consumed one at a time (the reader pushes them in member order). Only row 0 of
        // each bias tile is read.
        for (uint32_t g = 0; g < n_slots; ++g) {
            ASSERT(n_runs[g] == 1 && run_col(g, 0) == 0);
            CircularBuffer(cb_pooled_bias).wait_front(Sk_chunk_t);
            configure_single_tile_pack(cb_qkt_im);
            reconfig_data_format_srcb(cb_qkt_im, cb_pooled_bias);
            unary_bcast_init<BroadcastType::ROW>(cb_pooled_bias);
            PACK((llk_pack_reconfig_l1_acc(1)));
            for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                const uint32_t out_base = sidx(g, r, 0);
                constexpr uint32_t kBatch = compute_kernel_lib::DEST_AUTO_LIMIT;
                for (uint32_t i = 0; i < W[g]; i += kBatch) {
                    const uint32_t batch = (W[g] - i) < kBatch ? (W[g] - i) : kBatch;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < batch; ++j) {
                        unary_bcast<BroadcastType::ROW>(cb_pooled_bias, i + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < batch; ++j) {
                        pack_tile<true>(j, cb_qkt_im, out_base + i + j);
                    }
                    tile_regs_release();
                }
            }
            end_mask_l1_accumulate();
            unary_bcast_uninit<BroadcastType::ROW>(cb_pooled_bias);
            reconfig_data_format_srcb(cb_pooled_bias, cb_qkt_im);
            CircularBuffer(cb_pooled_bias).pop_front(Sk_chunk_t);
        }
    }
    if (n_bias > 0) {
        // Key bias: a kept block whose real tokens end inside a tile was computed over that whole tile; its padding
        // columns get the large negative bias before the max. Bias tile e (fronted in cb_key_bias by the caller, who
        // pops them after the step) belongs at step column bias_cols[e], in every member whose runs cover it.
        begin_mask_l1_accumulate<false>(cb_qkt_im, cb_key_bias);
        for (uint32_t e = 0; e < n_bias; ++e) {
            const uint32_t bc = bias_cols[e];
            for (uint32_t g = 0; g < n_slots; ++g) {
                uint32_t col = 0;
                for (uint32_t s = 0; s < n_runs[g]; ++s) {
                    const uint32_t rc = run_col(g, s);
                    const uint32_t rw = run_wd(g, s);
                    if (bc >= rc && bc < rc + rw) {
                        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                            l1_acc_tile_run(cb_key_bias, e, cb_qkt_im, sidx(g, r, col + bc - rc), 1);
                        }
                        break;
                    }
                    col += rw;
                }
            }
        }
        end_mask_l1_accumulate();
    }
    cb_push_back_hold_wr_ptr(cb_qkt_im, qk_cap);
    SRP_END(1);
    SRP_BEGIN(3);

    // Lazy rescale. S2 computes every member's new row max (this piece merged with the stored max) into the
    // scratch. The step rescales (S3 alpha + S4) only when some initialized row's max grew by more than
    // kLazyThrRaw raw logit units; otherwise the stored max stays and S5 subtracts it, so the exp's input
    // (score - stored max) * scale is <= 16 ln 2, inside the shifted exp's range (see kExpOctaves). A rescale
    // rounds every member's Float32 slots to bf16 (they pass through the 16-bit DEST), so the threshold makes it
    // rare: in practice only a row's first steps move its max that far. A slot's first step (uninitialized) only
    // copies its new max into the slot. Either way S5 subtracts cb_max_in, after the S3 packs are drained.
    constexpr float kScale = __builtin_bit_cast(float, scale_fp32);
    // The host rejects scales that are not finite and positive, so the threshold is positive: the unsigned compare
    // of bf16 bits below orders positive values. A scale so small that the quotient would overflow (below ~3e-38)
    // gets +inf directly (an overflowing division is not a constant expression), which only turns lazy rescaling
    // off: the exp inputs (score - max) * scale are then tiny anyway.
    constexpr float kLazyThrNum = 16.0f * 0.69314718055994531f;
    constexpr float kLazyThrRaw = kScale > kLazyThrNum / __FLT_MAX__ ? kLazyThrNum / kScale : __builtin_inff();
    constexpr uint16_t kLazyThrBits = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, kLazyThrRaw) >> 16);
    static_assert(kLazyThrRaw > 0.0f, "the lazy-rescale threshold needs a positive scale");
    uint32_t n_init = 0;
    for (uint32_t g = 0; g < n_slots; ++g) {
        n_init += slot_init(g) ? 1u : 0u;
    }
    bool rescale = false;
    CircularBuffer(cb_qkt_im).wait_front(qk_cap);
    {
        // ---- S2: row max over each member's W_g columns, eltwise-max with the slot's stored max, into the scratch.
        CircularBuffer(cb_max_scratch).reserve_back(stats_cap);
        configure_single_tile_pack(cb_max_scratch);
        uint32_t last_w = 0;
        for (uint32_t g0 = 0; g0 < n_slots; g0 += stat_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < stat_slots_per_acq ? n_slots - g0 : stat_slots_per_acq;
            tile_regs_acquire();
            bool any_init = false;
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                any_init |= slot_init(g0 + gg);
            }
            if (any_init) {
                if (last_w != 0) {
                    reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
                    last_w = 0;
                }
                sdpa_reduce_copy_tile_to_dst_init_short(cb_max_in);
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        copy_tile(cb_max_in, slots[g0 + gg] * Sq_chunk_t + r, gg * Sq_chunk_t + r);
                    }
                }
            }
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const uint32_t w = W[g0 + gg];
                if (w != last_w) {
                    if (last_w != 0) {
                        reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
                    }
                    reduce_block_max_row_init_runtime(cb_max_scratch, w, cb_qkt_im, cb_identity_scale_in, false);
                    last_w = w;
                }
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    reduce_block_max_row_runtime(
                        cb_qkt_im, cb_identity_scale_in, sidx(g0 + gg, r, 0), gg * Sq_chunk_t + r, false, false);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_max_scratch, slots[g0 + gg] * Sq_chunk_t + r);
                }
            }
            tile_regs_release();
        }
        if (last_w != 0) {
            reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
        }
        cb_push_back_hold_wr_ptr(cb_max_scratch, stats_cap);
        CircularBuffer(cb_max_scratch).wait_front(stats_cap);
        CircularBuffer(cb_exp_max_diff).reserve_back(stats_cap);
        cb_push_back_hold_wr_ptr(cb_exp_max_diff, stats_cap);
        CircularBuffer(cb_exp_max_diff).wait_front(stats_cap);

        // ---- S2b: the rescale test. d = new max - stored max of every initialized member (>= 0, column 0),
        //      column-max-reduced into one tile whose [0][0] is the largest growth. The unpack thread's RISC reads
        //      that word once the pack has landed (it polls the PACK_DONE token itself: a Tensix-side wait would not
        //      order its load) and read_tile_value hands the same word to the math and pack threads, so the three
        //      threads take the same branch. ----
        if (n_init > 0) {
            // d = new - stored max of every initialized member, DEST batches of up to kDst tiles, packed to the
            // alpha scratch pages 0..nd-1 (nd <= n_slots * Sq_chunk_t <= stats_cap).
            uint32_t nd = 0;
            configure_single_tile_pack(cb_exp_max_diff);
            for (uint32_t g = 0; g < n_slots;) {
                uint32_t nb = 0;
                tile_regs_acquire();
                sub_init(cb_max_scratch, cb_max_in);
                for (; g < n_slots && nb + Sq_chunk_t <= kDst; ++g) {
                    if (!slot_init(g)) {
                        continue;
                    }
                    const uint32_t row0 = slots[g] * Sq_chunk_t;
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sub_tiles(cb_max_scratch, cb_max_in, row0 + r, row0 + r, nb++);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < nb; ++i) {
                    sdpa_pack_tile_ooo(i, cb_exp_max_diff, nd + i);
                }
                tile_regs_release();
                nd += nb;
            }
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
            tile_regs_acquire();
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_exp_max_diff, cb_identity_scale_in, cb_exp_max_diff);
            for (uint32_t i = 0; i < nd; ++i) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_exp_max_diff, cb_identity_scale_in, i, 0, 0);
            }
            reduce_uninit();
            tile_regs_commit();
            tile_regs_wait();
            configure_single_tile_pack(cb_exp_max_diff);
            sdpa_pack_tile_ooo(0, cb_exp_max_diff, 0);
            tile_regs_release();
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK({
                ckernel::tensix_sync();
                while (ckernel::semaphore_read(semaphore::PACK_DONE) == 0) {
                }
                t6_semaphore_get<>(semaphore::PACK_DONE);
                invalidate_l1_cache();
            });
            const uint32_t growth = ckernel::read_tile_value(cb_exp_max_diff, 0, 0);
            // bf16 bits compared as a signed 16-bit integer: positive values keep their order and a sign-set word
            // (-0.0 or a tiny negative from rounding: no growth) is negative, so only positive growth above the
            // threshold rescales. (One signed compare: the riscv-tt GCC 15 crashes on the equivalent range check.)
            // See tenstorrent/tt-metal#67162.
            rescale = static_cast<int16_t>(growth & 0xFFFFu) > static_cast<int16_t>(kLazyThrBits);
        }

        // ---- S3: rescale: alpha = exp((old max - new max) * scale) into cb_exp_max_diff and the new max into every
        //      member's slot; otherwise only the first-step (uninitialized) members get their max copied. ----
        if (rescale) {
            exp_packthread_tile_init<EXP_APPROX_MODE>();
        }
        for (uint32_t g0 = 0; g0 < n_slots; g0 += alpha_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < alpha_slots_per_acq ? n_slots - g0 : alpha_slots_per_acq;
            uint32_t n_alpha = 0;
            uint32_t n_copy = 0;
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const bool init = slot_init(g0 + gg);
                n_alpha += (rescale && init) ? 1u : 0u;
                n_copy += (rescale || !init) ? 1u : 0u;
            }
            if (n_copy == 0) {
                continue;
            }
            tile_regs_acquire();
            if (n_alpha > 0) {
                sub_init(cb_max_in, cb_max_scratch);
                uint32_t a = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    const uint32_t row0 = slots[g0 + gg] * Sq_chunk_t;
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sub_tiles(cb_max_in, cb_max_scratch, row0 + r, row0 + r, a * Sq_chunk_t + r);
                    }
                    ++a;
                }
            }
            const uint32_t copy_base = n_alpha * Sq_chunk_t;
            copy_init(cb_max_scratch);
            {
                uint32_t c = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!rescale && slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        copy_tile(cb_max_scratch, slots[g0 + gg] * Sq_chunk_t + r, copy_base + c * Sq_chunk_t + r);
                    }
                    ++c;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if (n_alpha > 0) {
                for (uint32_t i = 0; i < copy_base; ++i) {
                    PACK((exp_tile_first_column<EXP_APPROX_MODE, scale_bf16>(i)));
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                configure_single_tile_pack(cb_exp_max_diff);
                uint32_t a = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sdpa_pack_tile_ooo(a * Sq_chunk_t + r, cb_exp_max_diff, slots[g0 + gg] * Sq_chunk_t + r);
                    }
                    ++a;
                }
            }
            configure_single_tile_pack(cb_max_in);
            {
                uint32_t c = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!rescale && slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sdpa_pack_tile_ooo(copy_base + c * Sq_chunk_t + r, cb_max_in, slots[g0 + gg] * Sq_chunk_t + r);
                    }
                    ++c;
                }
            }
            tile_regs_release();
        }
        PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));

        // ---- S4 (rescale only). ----
        if (rescale) {
            sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_prev_out, cb_qkt_im, cb_exp_max_diff>();
            sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_prev_out>();
            for (uint32_t g = 0; g < n_slots; ++g) {
                if (!slot_init(g)) {
                    continue;
                }
                salad_correct_fused<Sq_chunk_t, vDHt, kDst>(
                    cb_prev_out, cb_sum_in, cb_exp_max_diff, cb_prev_out, cb_sum_in, slots[g], slots[g], slots[g]);
            }
            sdpa_maybe_reconfig_data_format<cb_prev_out, cb_qkt_im, cb_exp_max_diff, cb_qkt_im>();
            sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_qkt_im>();
        }
    }  // S2-S4
    SRP_ADD(10, rescale ? 1u : 0u);
    SRP_END(3);
    SRP_BEGIN(4);

    // ---- S5 + S6, interleaved per member. S5: in-place exp of each member's scores (broadcast subtract on MATH, exp
    //      and packs on PACK). S6: P@V per member (res_pv_member), issued one S5 batch after the batch holding the
    //      member's last unit, so it overlaps the next batch's exp. PACK posts one PACK_DONE token per such batch and
    //      UNPACK takes it before that batch's first P@V, so few tokens are outstanding (capacity 15). The MOPs and
    //      the unpacker's srcA format are re-issued on every stage switch. ----
    exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();
    // Exp headroom: lowering the fast exp's constant (LREG13) by 256 per octave scales P by exactly 2^-kExpOctaves
    // (cancelled at normalization) and moves its saturation from 0.72 to kExpOctaves ln 2 + 0.72 above the stored
    // max, past the rescale threshold.
    PACK({
        constexpr uint32_t kExpOctaves = 28;
        constexpr float exp_c = 32500.818359375f - 256.0f * kExpOctaves;
        constexpr uint32_t exp_c_bits = __builtin_bit_cast(uint32_t, exp_c);
        TTI_SFPLOADI(0, 0xA, exp_c_bits & 0xFFFF);
        TTI_SFPLOADI(0, 0x8, exp_c_bits >> 16);
        TTI_SFPCONFIG(0, 13, 0);
    })
    CircularBuffer(cb_sum_identity).wait_front(1);
    {
        constexpr auto s5_flush =
            res_s5_flush<Sq_chunk_t, vDHt, pv_w, kMaxRuns, kDst, kMaxMembers, cb_qkt_im, cb_v_in, cb_prev_out>;
        st.pk_w = 0;  // S2/S3 packed at width 1 through configure_single_tile_pack: unknown to the shared tracker
        for (uint32_t g = 0; g < n_slots; ++g) {
            const uint32_t w = W[g];
            for (uint32_t c0 = 0; c0 < w;) {
                const uint32_t cw = w - c0 < max_cols_per_acq ? w - c0 : max_cols_per_acq;
                if (st.uu_tiles + Sq_chunk_t * cw > kDst) {
                    s5_flush(st, false);
                }
                if (cw != st.init_cw) {
                    // The bcast-subtract MOP is configured for a column width: flush the open batch before changing it
                    // (a flush may also have issued P@V matmuls, which leave init_cw at 0).
                    s5_flush(st, false);
                    if (st.mm_fmt) {
                        sdpa_maybe_reconfig_data_format<cb_v_in, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
                        st.mm_fmt = false;
                    }
                    sub_bcast_cols_init_short_custom(cb_qkt_im, cb_max_in, cw);
                    st.init_cw = cw;
                    st.pv_stride = 0;
                }
                if (st.uu == 0) {
                    tile_regs_acquire();
                }
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sub_tiles_bcast_cols_custom(
                        cb_qkt_im, cb_max_in, sidx(g, r, c0), slots[g] * Sq_chunk_t + r, st.uu_tiles + r * cw, cw);
                }
                st.unit_g[st.uu] = static_cast<uint8_t>(g);
                st.unit_c0[st.uu] = static_cast<uint8_t>(c0);
                st.unit_cw[st.uu] = static_cast<uint8_t>(cw);
                ++st.uu;
                st.uu_tiles += Sq_chunk_t * cw;
                c0 += cw;
            }
            st.cbatch[g] = static_cast<uint8_t>(st.batch_idx);
            st.batch_completes = true;
            st.n_done = g + 1;
        }
        s5_flush(st, true);
    }

    SRP_END(4);
    SRP_BEGIN(5);
    // ---- S6b: the row sums P@I in batches of stat_slots_per_acq members (matmul row stride W_g, re-issued when it
    //      changes), L1-accumulated onto the Float32 sum slots: one partial sum per column, collapsed at
    //      normalization. Every S5 token has been taken by now, so all exp'd scores are in L1. ----
    sdpa_maybe_reconfig_data_format<cb_v_in, cb_sum_identity, cb_qkt_im, cb_qkt_im>();
    sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_sum_in>();
    configure_single_tile_pack(cb_sum_in);
    {
        uint32_t rs_stride = 0;
        for (uint32_t g0 = 0; g0 < n_slots; g0 += stat_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < stat_slots_per_acq ? n_slots - g0 : stat_slots_per_acq;
            tile_regs_acquire();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const uint32_t g = g0 + gg;
                if (W[g] != rs_stride) {
                    sdpa_pv_mm_setup(cb_qkt_im, cb_sum_identity, false, 1, Sq_chunk_t, W[g]);
                    rs_stride = W[g];
                }
                for (uint32_t c = 0; c < W[g]; ++c) {
                    if constexpr (SRP_ABLATE & 8) {
                        break;
                    }
                    sdpa_matmul_block_no_mop(
                        cb_qkt_im, cb_sum_identity, sidx(g, 0, c), 0, gg * Sq_chunk_t, false, 1, Sq_chunk_t, W[g]);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            bool acc_on = false;
            PACK((llk_pack_reconfig_l1_acc(0)));
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const bool acc = slot_init(g0 + gg);
                if (acc != acc_on) {
                    PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
                    acc_on = acc;
                }
                const uint32_t out_row0 = slots[g0 + gg] * Sq_chunk_t;
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_sum_in, out_row0 + r);
                }
            }
            if (acc_on) {
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
            tile_regs_release();
        }
    }
    sdpa_maybe_reconfig_data_format<cb_sum_identity, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
    sdpa_maybe_pack_reconfig_data_format<cb_sum_in, cb_qkt_im>();

    CircularBuffer(cb_qkt_im).pop_front(qk_cap);
    CircularBuffer(cb_max_scratch).pop_front(stats_cap);
    CircularBuffer(cb_exp_max_diff).pop_front(stats_cap);
    PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
    SRP_END(5);
    SRP_END(0);
}

/**
 * One ring iteration of the resident step loop.
 *
 * Every K/V entry the reader pushes is consumed by the steps that need it and popped once, after the last of them.
 * The per-chunk flash state (running sum, running max, output accumulator) lives in the restore CBs {cb_sum_in,
 * cb_max_in, cb_prev_out}, one SLOT per resident chunk in Q-chunk order, updated in place (see
 * sdpa_resident_piece_step_compact for the contract). The slot CBs are filled once per pass, on its first active ring
 * iteration (exactly full, write pointer held at the base), and are neither pushed nor popped until its last ring
 * iteration, where res_normalize_slot consumes the n_res slots from the front in order and the unused slots are
 * popped, so every slot CB is empty with its pointers at the base for the next pass.
 *
 * Steps are per piece: per streamed piece, one step per group of the head's resident chunks that keep a block of it,
 * grouped until their compact scores fill kQkCap tiles; each chunk has its own run table of kept blocks (its Q
 * rows against those blocks' K^T columns / V rows, addressed in place in the staged entry). A piece streamed only for
 * another chain member is drained. A slot's state is created by its first step, at whichever piece (or pooled entry)
 * that falls; a chunk that keeps no block in the whole op gets a zero output. Dropped blocks are pooled by the column
 * bias of the pooled chunks that follow the local pieces on the pass's first active ring iteration: one full-width
 * step per resident chunk of the head, each with its own bias row (pushed by the reader in Q-chunk order after the
 * pooled K/V entry).
 *
 * The Q chunks a core owns can span two heads (a contiguous flat split); the reader streams the heads' pieces
 * interleaved per k, in head order, and this function mirrors that order. On the last ring iteration the normalized
 * output of every resident chunk is left in cb_out, in Q-chunk order, for the writer, and the resident Q chunks are
 * popped.
 */
template <
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t NH,
    uint32_t scale_fp32,
    uint32_t qkt_subblock_w,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_scratch,
    uint32_t cb_col_identity,
    uint32_t cb_recip_scratch,
    uint32_t cb_max_in,
    uint32_t cb_prev_out,
    uint32_t cb_out,
    uint32_t cb_sum_in,
    uint32_t local_padded_Nt,
    uint32_t kv_region_Nt,
    uint32_t chunk_size_t,
    uint32_t v_cb_physical_width_t,
    bool global_n_mask_enabled,
    bool local_n_mask_enabled,
    uint32_t local_n_padded_tiles,
    uint32_t cb_sparse_plan,
    uint32_t cb_pooled_bias,
    uint32_t pooled_chunks,
    uint32_t pooled_last_tiles,
    bool pooled_route,
    uint32_t resident_slots,
    uint32_t plan_block_words,
    uint32_t plan_header_words,
    uint32_t plan_rec_base,
    uint32_t num_q_passes,
    bool pair_steps,
    uint32_t kv_cb_pages,
    bool has_block_counts,
    uint32_t cb_key_bias,
    uint32_t key_bias_tiles,
    uint32_t cb_sum_identity,
    bool unit_table_on = false>
void sdpa_ring_resident(
    const uint32_t global_q_start,
    const uint32_t global_q_end,
    const uint32_t num_q_chunks,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t global_n_padded_tiles,
    uint32_t& initialized_slots,
    uint32_t& kv_pos,
    [[maybe_unused]] uint32_t& kb_pos,
    const bool is_last_ring_iter,
    const bool is_first_active_iter,
    [[maybe_unused]] const volatile uint8_t* block_counts,
    [[maybe_unused]] const volatile uint32_t* unit_table = nullptr) {
    static_assert(resident_slots >= 1 && resident_slots <= 32, "resident state is tracked in a 32-bit mask");
    SRP_BEGIN(7);
    // The step reconfigures the unpacker/packer only around the Q@K^T and P@V matmuls (whose inputs may be block
    // float) and the Float32 output and sum slots, and otherwise assumes the intermediate format.
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    static_assert(
        !sdpa_unpack_format_changed<cb_qkt_im, cb_max_in>() &&
            !sdpa_unpack_format_changed<cb_qkt_im, cb_max_scratch>() &&
            !sdpa_unpack_format_changed<cb_qkt_im, cb_exp_max_diff>() &&
            !sdpa_unpack_format_changed<cb_qkt_im, cb_identity_scale_in>() &&
            !sdpa_unpack_format_changed<cb_qkt_im, cb_recip_scratch>() &&
            !sdpa_unpack_format_changed<cb_qkt_im, cb_col_identity>() &&
            !sdpa_unpack_format_changed<cb_prev_out, cb_sum_in>(),
        "resident mode: the max, scratch and scale CBs must use the step's intermediate format, the output and sum "
        "slots one format");
#endif
#ifdef TRISC_PACK
    static_assert(
        pack_dst_format[cb_prev_out] == static_cast<uint32_t>(DataFormat::Float32) &&
            pack_dst_format[cb_sum_in] == static_cast<uint32_t>(DataFormat::Float32) &&
            pack_dst_format[cb_max_in] == pack_dst_format[cb_qkt_im] &&
            pack_dst_format[cb_max_scratch] == pack_dst_format[cb_qkt_im] &&
            pack_dst_format[cb_exp_max_diff] == pack_dst_format[cb_qkt_im] &&
            pack_dst_format[cb_recip_scratch] == pack_dst_format[cb_qkt_im],
        "resident mode: the output and sum slots must be Float32, the max and scratch CBs the step's intermediate "
        "format");
#endif
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t out_tiles = Sq_chunk_t * vDHt;
    constexpr uint32_t kt_entry_tiles = DHt * Sk_chunk_t;
    constexpr uint32_t v_entry_tiles = Sk_chunk_t * v_cb_physical_width_t;

    // Blocks of kBlockTiles tiles (block_tiles); a piece holds kBlocksPerPiece of them. The plan page carries this
    // shard's kept-block bits per resident chunk (block b: word b/32, bit b%32; only blocks holding a real token).
    constexpr uint32_t kBlockTiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t kBlocksPerPiece = Sk_chunk_t / kBlockTiles;
    constexpr uint32_t kBW = plan_block_words;
    // Words of union piece bits per record (piece k: word k/32, bit k%32).
    constexpr uint32_t kPW = get_named_compile_time_arg_val("plan_piece_words");
    static_assert(Sk_chunk_t % kBlockTiles == 0, "a piece holds whole blocks");
    static_assert(
        kBW >= 1 && kBW + kPW + 1 <= plan_header_words,
        "the plan header holds the block words, the union bits and the flag");
    static_assert(kBlocksPerPiece <= 255 && Sk_chunk_t <= 255, "run tables are byte-indexed");

    // CB capacities, as the program factory allocates them for resident Q: the score
    // scratch holds max(qk_tiles, slots x Sq_chunk_t x kBlockTiles); the max/alpha scratches and the max/sum slot
    // CBs hold Sq_chunk_t per slot; the out slot CB holds Sq_chunk_t x vDHt per slot. The step pushes and pops the
    // scratches at full capacity and the slot CBs are filled at full capacity, so the counts must match exactly.
    // The score scratch holds kGroupCap full-width chunks (the factory's kResidentGroup); a step packs as many
    // compact members as fit in kQkCap.
    constexpr uint32_t kGroupCap = resident_slots < 4 ? resident_slots : 4;
    constexpr uint32_t kQkTiles = Sq_chunk_t * Sk_chunk_t;
    // Pair steps: a step covers two consecutive pieces of a head, so it holds two pieces' widths per member (the
    // factory doubles the scratch the same way) and the run tables have room for both pieces' runs.
    constexpr uint32_t kStepPieces = pair_steps ? 2 : 1;
    constexpr uint32_t kRunStride = kBlocksPerPiece * kStepPieces;  // run-table entries per member
    static_assert(kRunStride <= 255, "run tables are byte-indexed");
    static_assert(!pair_steps || kv_cb_pages >= 2, "a pair needs two K/V entries in the CB");
    constexpr uint32_t kQkCap = kQkTiles > kGroupCap * Sq_chunk_t * Sk_chunk_t * kStepPieces
                                    ? kQkTiles
                                    : kGroupCap * Sq_chunk_t * Sk_chunk_t * kStepPieces;
    constexpr uint32_t kStatsCap = resident_slots * Sq_chunk_t;
    constexpr uint32_t kOutCap = resident_slots * out_tiles;
#ifdef TRISC_PACK
    // ASSERT is a statement, not an expression: keep it out of the PACK(...) expression macro.
    ASSERT(get_local_cb_interface(cb_qkt_im).fifo_num_pages == kQkCap);
    // The pair-step wrap check (kv_pos) assumes the K/V CBs hold exactly kv_cb_pages entries.
    ASSERT(get_local_cb_interface(cb_kt_in).fifo_num_pages == kv_cb_pages * kt_entry_tiles);
    ASSERT(get_local_cb_interface(cb_v_in).fifo_num_pages == kv_cb_pages * v_entry_tiles);
    ASSERT(get_local_cb_interface(cb_max_scratch).fifo_num_pages == kStatsCap);
    ASSERT(get_local_cb_interface(cb_exp_max_diff).fifo_num_pages == kStatsCap);
    ASSERT(get_local_cb_interface(cb_max_in).fifo_num_pages == kStatsCap);
    ASSERT(get_local_cb_interface(cb_sum_in).fifo_num_pages == kStatsCap);
    ASSERT(get_local_cb_interface(cb_prev_out).fifo_num_pages == kOutCap);
    if constexpr (key_bias_tiles > 0) {
        // The key-bias dummy-page wrap assumes the CB holds exactly key_bias_tiles pages.
        ASSERT(get_local_cb_interface(cb_key_bias).fifo_num_pages == key_bias_tiles);
    }
#endif

    // The pass's chunks (global_q_start / global_q_end bound the current pass).
    const uint32_t n_res = global_q_end - global_q_start;
    ASSERT(n_res <= resident_slots);

    // Chunk i's plan record: [kBW kept-block words][kPW union piece words][do_pooled]. With one plan page per ring
    // iteration (plan_rec_base != 0) the records are read in place, from L1, for the whole iteration: the page is
    // popped at the end of this call, and the plan CB holds two pages so the reader fills the next iteration's
    // meanwhile. A stack copy (kBW + kPW + 1 words per slot) would overflow the unpack and pack threads' stack (4 KB
    // shared with their globals). With a page per chunk (plan_rec_base == 0: a one-shard ring) each record is copied
    // and its page popped at once.
    constexpr uint32_t kRec = kBW + kPW + 1;
    constexpr bool kPlanInL1 = plan_rec_base != 0;
    [[maybe_unused]] uint32_t plan_copy[kPlanInL1 ? 1 : resident_slots * kRec];
    [[maybe_unused]] const volatile uint32_t* plan_l1 = nullptr;
    if constexpr (kPlanInL1) {
        SRP_BEGIN(12);
        CircularBuffer(cb_sparse_plan).wait_front(1);
        SRP_END(12);
        // UNPACK waited for the page and hands its address to MATH and PACK; every thread then reads it directly. The
        // fence drops L1 cache lines a thread kept from the page's previous use (Blackhole's RISC L1 cache is not
        // coherent with NoC writes).
        plan_l1 =
            reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_sparse_plan, 0)) + plan_rec_base;
        invalidate_l1_cache();
    } else {
        for (uint32_t i = 0; i < n_res; ++i) {
            CircularBuffer(cb_sparse_plan).wait_front(1);
            for (uint32_t w = 0; w < kRec; ++w) {
                plan_copy[i * kRec + w] = ckernel::read_tile_value(cb_sparse_plan, 0, w);
            }
            CircularBuffer(cb_sparse_plan).pop_front(1);
        }
    }
    const auto plan_word = [&](uint32_t i, uint32_t w) -> uint32_t {
        if constexpr (kPlanInL1) {
            return plan_l1[i * kRec + w];
        } else {
            return plan_copy[i * kRec + w];
        }
    };
    // With load balancing, global_q_start and global_q_end are positions in the core's unit table.
    // Must group chunks as the reader groups the streamed pieces: by query head, or with GQA by K/V head.
    constexpr uint32_t gqa_group = get_named_compile_time_arg_val("gqa_group");
    const auto res_head = [&](uint32_t i) -> uint32_t {
        if constexpr (gqa_group > 1) {
            static_assert(!unit_table_on, "GQA runs without load balancing");
            return ((global_q_start + i) / (num_q_chunks * gqa_group)) % (NH / gqa_group);
        } else if constexpr (unit_table_on) {
            return (sparse_balance::unit_of(unit_table[global_q_start + i]) / num_q_chunks) % NH;
        } else {
            return ((global_q_start + i) / num_q_chunks) % NH;
        }
    };
    constexpr bool side_on = get_named_compile_time_arg_val("side_on") == 1;
    [[maybe_unused]] constexpr uint32_t side_first = get_named_compile_time_arg_val("side_first");
    [[maybe_unused]] constexpr uint32_t cb_side_stats = get_named_compile_time_arg_val("cb_side_stats");
    [[maybe_unused]] const auto res_qchunk = [&](uint32_t i) -> uint32_t {
        if constexpr (gqa_group > 1) {
            const uint32_t u = global_q_start + i;
            return side_on ? sparse_balance::gqa_side_spread(u, num_q_chunks, NH, side_first, gqa_group).q_chunk
                           : (u % (gqa_group * num_q_chunks)) / gqa_group;
        } else if constexpr (unit_table_on) {
            return sparse_balance::unit_of(unit_table[global_q_start + i]) % num_q_chunks;
        } else {
            // The factory's static permutation within each head (the reader's unit_at).
            constexpr uint32_t s = get_named_compile_time_arg_val("q_perm_stride");
            const uint32_t j = (global_q_start + i) % num_q_chunks;
            return s == 1 ? j : (j * s) % num_q_chunks;
        }
    };
    // The same in every record of the iteration.
    [[maybe_unused]] const uint32_t do_pooled = n_res > 0 ? plan_word(0, kBW + kPW) : 0u;
    // Is piece k in chunk i's head-segment union?
    const auto union_bit = [&](uint32_t i, uint32_t k) -> bool {
        return ((plan_word(i, kBW + (k >> 5)) >> (k & 31)) & 1u) != 0;
    };
    // Does resident chunk i keep local block b (of this ring iteration's shard)?
    const auto block_kept = [&](uint32_t i, uint32_t b) -> bool {
        return b < kBW * 32 && ((plan_word(i, b >> 5) >> (b & 31)) & 1u) != 0;
    };
    // Real tokens of local block b of this ring iteration's shard, as the reader counts them (its byte table, or
    // the geometric length; chunked_prefill_utils.hpp).
    constexpr uint32_t kMaskNb = get_named_compile_time_arg_val("mask_nb");
    [[maybe_unused]] constexpr uint32_t kMaskNbPad = get_named_compile_time_arg_val("mask_nb_pad");
#if defined(SPARSE_LOGICAL_N_TENSOR)
    [[maybe_unused]] const uint32_t kLogicalN =
        reinterpret_cast<const volatile uint32_t*>(block_counts + SPARSE_LOGICAL_N_TENSOR)[0];
#else
    [[maybe_unused]] constexpr uint32_t kLogicalN = get_named_compile_time_arg_val("sparse_logical_n");
#endif
    const auto blk_count = [&](uint32_t b) -> uint32_t {
        if (b >= kMaskNb) {
            return 0;
        }
        if constexpr (has_block_counts) {
            return block_counts[ring_id * kMaskNbPad + b];
        } else {
            return sparse_blocks::geometric_len<kBlockTiles * 32>(local_padded_Nt * 32, kLogicalN, kMaskNb, ring_id, b);
        }
    };
    // Key-bias tiles the reader pushes after piece k: one per block whose real tokens end inside a tile.
    [[maybe_unused]] const auto piece_bias_tiles = [&](uint32_t k) -> uint32_t {
        uint32_t n = 0;
        for (uint32_t j = 0; j < kBlocksPerPiece; ++j) {
            n += blk_count(k * kBlocksPerPiece + j) % 32 != 0 ? 1u : 0u;
        }
        return n;
    };
    // Which resident chunks have state in their slot. Carried across ring iterations in initialized_slots: the slots
    // persist in L1 between calls.
    uint32_t initialized = is_first_active_iter ? 0u : initialized_slots;

    if (is_first_active_iter) {
        // Fill the slot CBs once, exactly full, write pointers held at the base (the step's state contract). Their
        // contents are written by each slot's first step and updated in place by every later one.
        CircularBuffer(cb_max_in).reserve_back(kStatsCap);
        cb_push_back_hold_wr_ptr(cb_max_in, kStatsCap);
        CircularBuffer(cb_sum_in).reserve_back(kStatsCap);
        cb_push_back_hold_wr_ptr(cb_sum_in, kStatsCap);
        CircularBuffer(cb_prev_out).reserve_back(kOutCap);
        cb_push_back_hold_wr_ptr(cb_prev_out, kOutCap);
        CircularBuffer(cb_max_in).wait_front(kStatsCap);
        CircularBuffer(cb_sum_in).wait_front(kStatsCap);
        CircularBuffer(cb_prev_out).wait_front(kOutCap);
    }

    // One piece, a pair of pieces, or a pooled entry for a group of resident chunks (every chunk of the head that
    // keeps a block, up to the scratch capacity): run_cols[g * kRunStride + s] is the step column where run s of
    // member g starts, run_ws[...] its width in tiles (adjacent kept blocks merged), n_runs[g] the run count.
    uint32_t step_entries = 1;  // K/V entries of the steps run_groups issues next (2 for a pair)
    // Key-bias tiles of the steps run_groups issues next (step columns, one per fronted cb_key_bias tile).
    const uint8_t* step_bias_cols = nullptr;
    uint32_t step_n_bias = 0;
    const auto run_step = [&](const uint8_t* slots,
                              const uint32_t n_slots,
                              const uint8_t* run_cols,
                              const uint8_t* run_ws,
                              const uint8_t* n_runs,
                              const bool apply_col_bias) {
        sdpa_resident_piece_step_compact<
            Sq_chunk_t,
            Sk_chunk_t,
            DHt,
            vDHt,
            scale_fp32,
            qkt_subblock_w,
            cb_q_in,
            cb_kt_in,
            cb_v_in,
            cb_qkt_im,
            cb_identity_scale_in,
            cb_sum_identity,
            cb_max_scratch,
            cb_exp_max_diff,
            cb_max_in,
            cb_sum_in,
            cb_prev_out,
            cb_out,
            cb_pooled_bias,
            cb_key_bias,
            v_cb_physical_width_t,
            kQkCap,
            kStatsCap,
            kStepPieces>(
            slots,
            n_slots,
            run_cols,
            run_ws,
            n_runs,
            initialized,
            apply_col_bias,
            step_entries,
            step_bias_cols,
            step_n_bias);
        for (uint32_t g = 0; g < n_slots; ++g) {
            initialized |= 1u << slots[g];
        }
    };
    // Member tables of the next step group: resident chunk index, kept width, run columns / widths (kRunStride per
    // member) and run count. One set, shared by the piece loop and the pooled loop and sorted in place by
    // res_run_groups: the stack holds no per-step or per-group copies (see the plan records above).
#if defined(SPARSE_RING_L1_TABLES)
    static_assert(resident_slots <= 32 && kRunStride <= 16, "the L1 scratch layout holds 32 members x 16 runs");
    uint8_t* const m_chunk = sparse_ring_l1_scratch<uint8_t>(384);
    uint8_t* const m_width = sparse_ring_l1_scratch<uint8_t>(416);
    uint8_t* const m_nruns = sparse_ring_l1_scratch<uint8_t>(448);
    uint8_t* const m_cols = sparse_ring_l1_scratch<uint8_t>(512);
    uint8_t* const m_ws = sparse_ring_l1_scratch<uint8_t>(1024);
#else
    uint8_t m_chunk[resident_slots];
    uint8_t m_width[resident_slots];
    uint8_t m_cols[resident_slots * kRunStride];
    uint8_t m_ws[resident_slots * kRunStride];
    uint8_t m_nruns[resident_slots];
#endif
    // The first n members sorted by width (in place) and stepped in groups of at most kQkCap scratch tiles
    // (res_run_groups, outlined: reached from the piece loop and the pooled loop).
    const auto run_groups = [&](const uint32_t n, const bool apply_col_bias) {
        res_run_groups<kRunStride, Sq_chunk_t, kQkCap>(
            run_step, m_chunk, m_width, m_cols, m_ws, m_nruns, n, apply_col_bias);
    };
    // One K/V entry, after its last step (or untouched: streamed for another chain member only). kv_pos is the K/V
    // CBs' read position in entries, carried across ring iterations and passes: a pair must not wrap the CB end,
    // since the step addresses its second entry right after the first.
    const auto pop_kv = [&]() {
        SRP_BEGIN(14);
        CircularBuffer(cb_kt_in).wait_front(kt_entry_tiles);
        sdpa_cb_pop_front_out_of_line(cb_kt_in, kt_entry_tiles);
        CircularBuffer(cb_v_in).wait_front(v_entry_tiles);
        sdpa_cb_pop_front_out_of_line(cb_v_in, v_entry_tiles);
        SRP_END(14);
        kv_pos = kv_pos + 1 == kv_cb_pages ? 0 : kv_pos + 1;
    };

    // Live tiles of piece k (logical_n boundary or padded local shard tail). A kept block covers only the tiles that
    // hold its real tokens, so it never reaches past them (checked in step_pieces).
    const auto active_sk = [&](uint32_t k) -> uint32_t {
        if constexpr (global_n_mask_enabled) {
            if (ring_iter_needs_global_n_mask && k == global_n_mask_chunk_id) {
                return Sk_chunk_t - global_n_padded_tiles;
            }
        }
        if constexpr (local_n_mask_enabled) {
            if (k == local_n_mask_chunk_id) {
                return Sk_chunk_t - local_n_padded_tiles;
            }
        }
        return Sk_chunk_t;
    };
    // One step group over np (1, or 2 for a pair) consecutive K/V entries holding pieces ks[0..np) of one head
    // (head_mask: its resident chunks): every chunk of the head that keeps a block of them, with its run table over
    // the step's columns (piece p's tile t is column p * Sk_chunk_t + t; adjacent kept blocks of one piece merged
    // into one run, never across pieces), stepped up to the scratch capacity; then the entries popped.
    const auto step_pieces = [&](uint32_t head_mask, const uint16_t* ks, uint32_t np) SR_WH_UNPACK_LAMBDA_INLINE {
    // The tiles holding each block's real tokens (block p * kBlocksPerPiece + j of the step), and the step column
    // of every block's last tile when its real tokens end inside it (one key-bias tile each, in the reader's push
    // order).
#if defined(SPARSE_RING_L1_TABLES)
        uint8_t* const blk_tiles = sparse_ring_l1_scratch<uint8_t>(1600);
        uint8_t* const bias_cols = sparse_ring_l1_scratch<uint8_t>(1632);
#else
        uint8_t blk_tiles[kRunStride];
        uint8_t bias_cols[kRunStride];
#endif
        uint32_t n_bias = 0;
        for (uint32_t p = 0; p < np; ++p) {
            for (uint32_t j = 0; j < kBlocksPerPiece; ++j) {
                const uint32_t c = blk_count(ks[p] * kBlocksPerPiece + j);
                const uint32_t tiles = (c + 31) / 32;
                blk_tiles[p * kBlocksPerPiece + j] = static_cast<uint8_t>(tiles);
                if (c % 32 != 0) {
                    bias_cols[n_bias++] = static_cast<uint8_t>(p * Sk_chunk_t + j * kBlockTiles + tiles - 1);
                }
            }
        }
        uint32_t n_group = 0;
        for (uint32_t i = 0; i < n_res; ++i) {
            if (((head_mask >> i) & 1u) == 0) {
                continue;
            }
            uint32_t cnt = 0;
            uint32_t width = 0;
            for (uint32_t p = 0; p < np; ++p) {
                [[maybe_unused]] const uint32_t sk = active_sk(ks[p]);
                bool prev_open = false;  // the previous block is kept and covers all its tiles: a run continues
                for (uint32_t j = 0; j < kBlocksPerPiece; ++j) {
                    const bool kept = block_kept(i, ks[p] * kBlocksPerPiece + j);
                    const uint32_t tiles = blk_tiles[p * kBlocksPerPiece + j];
                    if (kept) {
                        // The reader keeps only blocks with a real token; their tiles end inside the live part.
                        ASSERT(tiles > 0 && j * kBlockTiles + tiles <= sk);
                        if (prev_open) {
                            m_ws[n_group * kRunStride + cnt - 1] += tiles;
                        } else {
                            m_cols[n_group * kRunStride + cnt] = static_cast<uint8_t>(p * Sk_chunk_t + j * kBlockTiles);
                            m_ws[n_group * kRunStride + cnt] = static_cast<uint8_t>(tiles);
                            ++cnt;
                        }
                        width += tiles;
                    }
                    prev_open = kept && tiles == kBlockTiles;
                }
            }
            if (cnt == 0) {
                continue;
            }
            m_chunk[n_group] = static_cast<uint8_t>(i);
            m_width[n_group] = static_cast<uint8_t>(width);
            m_nruns[n_group] = static_cast<uint8_t>(cnt);
            ++n_group;
        }
        // The step's key-bias tiles: one piece's (pair steps pair at most one piece that has any), contiguous from
        // the CB front; the reader skipped to the base with dummy pages when they would have crossed the end.
        if constexpr (key_bias_tiles > 0) {
            if (n_bias > 0) {
                ASSERT(n_bias <= kBlocksPerPiece);
                if (kb_pos + n_bias > key_bias_tiles) {
                    CircularBuffer(cb_key_bias).wait_front(key_bias_tiles - kb_pos);
                    CircularBuffer(cb_key_bias).pop_front(key_bias_tiles - kb_pos);
                    kb_pos = 0;
                }
                CircularBuffer(cb_key_bias).wait_front(n_bias);
            }
        }
        if (n_group > 0) {
            step_entries = np;
            step_bias_cols = bias_cols;
            step_n_bias = n_bias;
            run_groups(n_group, false);
            step_entries = 1;
            step_n_bias = 0;
        }
        if constexpr (key_bias_tiles > 0) {
            if (n_bias > 0) {
                CircularBuffer(cb_key_bias).pop_front(n_bias);
                kb_pos = kb_pos + n_bias == key_bias_tiles ? 0 : kb_pos + n_bias;
            }
        }
        for (uint32_t p = 0; p < np; ++p) {
            pop_kv();
        }
    };
    const auto piece_live = [&](uint32_t k) -> bool {
        return kv_chunk_starts_before_logical_end<false, false, local_padded_Nt, chunk_size_t, kv_region_Nt>(
            ring_id, k * Sk_chunk_t, logical_nt);
    };

    // Local pieces of shard ring_id. Heads are interleaved per k in head order, exactly as the reader streams them.
    bool one_head = true;
    for (uint32_t i = 1; i < n_res; ++i) {
        one_head = one_head && res_head(i) == res_head(0);
    }
    SRP_BEGIN(13);
    if (pair_steps && one_head && n_res > 0) {
        // One head, so the reader's entries are this head's streamed pieces in k order. Step them two at a time when
        // neither is a masked tail piece, the pair does not wrap the K/V CB end and at most one of the two has
        // key-bias tiles (a step holds one piece's, contiguous in the CB); otherwise one at a time. The streamed
        // pieces are found from the union bits as they are stepped (no piece list: any number of pieces per shard).
        ASSERT(num_local_k_chunks <= 32 * kPW);  // the union words cover the shard's pieces (piece ids < 2^16)
        const auto next_piece = [&](uint32_t k) -> uint32_t {  // the first streamed piece >= k, else the end
            while (k < num_local_k_chunks && !(piece_live(k) && union_bit(0, k))) {
                ++k;
            }
            return k;
        };
        const uint32_t all = n_res >= 32 ? 0xFFFFFFFFu : (1u << n_res) - 1u;
        uint32_t k0 = next_piece(0);
        while (k0 < num_local_k_chunks) {
            const uint32_t k1 = next_piece(k0 + 1);
            bool pair = k1 < num_local_k_chunks && active_sk(k0) == Sk_chunk_t && active_sk(k1) == Sk_chunk_t &&
                        kv_pos + 2 <= kv_cb_pages;
            if constexpr (key_bias_tiles > 0) {
                pair = pair && (piece_bias_tiles(k0) == 0 || piece_bias_tiles(k1) == 0);
            }
            const uint16_t ks[2] = {static_cast<uint16_t>(k0), static_cast<uint16_t>(k1)};
            step_pieces(all, ks, pair ? 2u : 1u);
            k0 = pair ? next_piece(k1 + 1) : k1;
        }
    } else if (SRP_SCAN_OLD == 1 || (SRP_SCAN_OLD == 2 && sr_prof_pass == 0)) {
        for (uint32_t k = 0; k < num_local_k_chunks; ++k) {
            if (!piece_live(k)) {
                continue;
            }
            uint32_t heads_done = 0;
            for (uint32_t i0 = 0; i0 < n_res; ++i0) {
                if ((heads_done >> i0) & 1u) {
                    continue;
                }
                uint32_t head_mask = 0;
                for (uint32_t i = i0; i < n_res; ++i) {
                    if (res_head(i) == res_head(i0)) {
                        head_mask |= 1u << i;
                    }
                }
                heads_done |= head_mask;
                if (!union_bit(i0, k)) {
                    continue;
                }
                const uint16_t k16 = static_cast<uint16_t>(k);
                step_pieces(head_mask, &k16, 1);
            }
        }
    } else {
        // Head segments, once per call: segment j is every resident chunk of the head of its first chunk seg_first[j]
        // (the chunks of earlier segments excluded), in order of first chunk.
#if defined(SPARSE_RING_L1_TABLES)
        static_assert(resident_slots <= 32, "the L1 scratch layout holds 32 segments");
        uint32_t* const seg_mask = sparse_ring_l1_scratch<uint32_t>(1664);
        uint8_t* const seg_first = sparse_ring_l1_scratch<uint8_t>(1792);
#else
        uint32_t seg_mask[resident_slots];
        uint8_t seg_first[resident_slots];
#endif
        uint32_t n_seg = 0;
        {
            uint32_t heads_done = 0;
            for (uint32_t i0 = 0; i0 < n_res; ++i0) {
                if ((heads_done >> i0) & 1u) {
                    continue;
                }
                const uint32_t h0 = res_head(i0);
                uint32_t head_mask = 0;
                for (uint32_t i = i0; i < n_res; ++i) {
                    if (res_head(i) == h0) {
                        head_mask |= 1u << i;
                    }
                }
                heads_done |= head_mask;
                seg_mask[n_seg] = head_mask;
                seg_first[n_seg] = static_cast<uint8_t>(i0);
                ++n_seg;
            }
        }
        // The streamed pieces in k order, each for every segment whose union holds it (the reader's order): the set
        // bits of the segments' union words, OR-ed, instead of every piece of the shard.
        for (uint32_t w = 0; w < kPW; ++w) {
            uint32_t any = 0;
            for (uint32_t j = 0; j < n_seg; ++j) {
                any |= plan_word(seg_first[j], kBW + w);
            }
            while (any != 0) {
                const uint32_t k = w * 32 + static_cast<uint32_t>(__builtin_ctz(any));
                any &= any - 1;
                if (k >= num_local_k_chunks) {
                    break;
                }
                if (!piece_live(k)) {
                    continue;
                }
                const uint16_t k16 = static_cast<uint16_t>(k);
                for (uint32_t j = 0; j < n_seg; ++j) {
                    if (union_bit(seg_first[j], k)) {
                        step_pieces(seg_mask[j], &k16, 1);
                    }
                }
            }
        }
    }

    SRP_END(13);
    // Pooled chunks (pooled route only, on the pass's first active ring iteration): full-width steps over the head's
    // resident chunks in groups of the scratch capacity, each member with its own bias row (the reader pushes them in
    // Q-chunk order after the pooled K/V entry; the step consumes them one at a time).
    if constexpr (pooled_route) {
        if (do_pooled) {
            uint32_t heads_done = 0;
            for (uint32_t i0 = 0; i0 < n_res; ++i0) {
                if ((heads_done >> i0) & 1u) {
                    continue;
                }
                uint32_t head_mask = 0;
                for (uint32_t i = i0; i < n_res; ++i) {
                    if (res_head(i) == res_head(i0)) {
                        head_mask |= 1u << i;
                    }
                }
                heads_done |= head_mask;
                uint32_t n_p = 0;
                for (uint32_t i = i0; i < n_res; ++i) {
                    if (((head_mask >> i) & 1u) == 0) {
                        continue;
                    }
                    m_chunk[n_p] = static_cast<uint8_t>(i);
                    m_cols[n_p * kRunStride] = 0;  // one run from column 0
                    m_nruns[n_p] = 1;
                    ++n_p;
                }
                for (uint32_t pc = 0; pc < pooled_chunks; ++pc) {
                    const uint32_t active_width = (pc + 1 == pooled_chunks) ? pooled_last_tiles : Sk_chunk_t;
                    for (uint32_t g = 0; g < n_p; ++g) {
                        m_width[g] = static_cast<uint8_t>(active_width);
                        m_ws[g * kRunStride] = static_cast<uint8_t>(active_width);
                    }
                    // Equal widths: the in-place sort keeps the members in Q-chunk order, the reader's bias-row order.
                    run_groups(n_p, true);
                    pop_kv();
                }
            }
        }
    }
    initialized_slots = initialized;

    SRP_BEGIN(6);
    if (is_last_ring_iter) {
        // Normalize every resident chunk, in slot order, into cb_out for the writer: the sum and out slots are
        // consumed from the front. Then release the unused slots, the max slots and Q, so every slot CB is empty with
        // its pointers back at the base. A chunk that kept no block anywhere (its slot was never written: stale L1)
        // gets zeros, made as x - x from the identity scale tile (finite, fronted for the whole op), so its rows stay
        // finite for the layers that consume them.
        for (uint32_t i = 0; i < n_res; ++i) {
            const bool side = side_on && res_qchunk(i) >= side_first;
            if (((initialized >> i) & 1u) == 0) {
                reconfig_data_format(cb_identity_scale_in, cb_identity_scale_in);
                pack_reconfig_data_format(cb_out);
                configure_single_tile_pack(cb_out);
                zero_block(cb_identity_scale_in, cb_out, out_tiles);
                if (side) {
                    // A side block that kept nothing: max 0 and sum 0 (no weight in the merge).
                    pack_reconfig_data_format(cb_side_stats);
                    configure_single_tile_pack(cb_side_stats);
                    zero_block(cb_identity_scale_in, cb_side_stats, 2 * Sq_chunk_t);
                }
                pack_reconfig_data_format(cb_recip_scratch);  // res_normalize_slot's exit state
                sdpa_cb_pop_front_out_of_line(cb_sum_in, Sq_chunk_t);
                sdpa_cb_pop_front_out_of_line(cb_prev_out, out_tiles);
                continue;
            }
            res_normalize_slot<
                Sq_chunk_t,
                vDHt,
                cb_col_identity,
                cb_recip_scratch,
                cb_out,
                cb_sum_in,
                cb_prev_out,
                cb_max_in,
                cb_side_stats,
                side_on>(side, i * Sq_chunk_t);
        }
        if (n_res < resident_slots) {
            sdpa_cb_pop_front_out_of_line(cb_sum_in, (resident_slots - n_res) * Sq_chunk_t);
            sdpa_cb_pop_front_out_of_line(cb_prev_out, (resident_slots - n_res) * out_tiles);
        }
        sdpa_cb_pop_front_out_of_line(cb_max_in, kStatsCap);
        if constexpr (num_q_passes > 1) {
            // The reader fills cb_q_in to capacity every pass: pop it whole, so the next pass's Q starts at the base.
            CircularBuffer(cb_q_in).wait_front(resident_slots * q_chunk_tiles);
            sdpa_cb_pop_front_out_of_line(cb_q_in, resident_slots * q_chunk_tiles);
        } else {
            sdpa_cb_pop_front_out_of_line(cb_q_in, n_res * q_chunk_tiles);
        }
    }
    SRP_END(6);
    if constexpr (kPlanInL1) {
        // The plan records were read in place for the whole iteration.
        CircularBuffer(cb_sparse_plan).pop_front(1);
    }
    SRP_END(7);
}
