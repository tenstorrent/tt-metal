// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute for indexer_score. Per work unit (QC q-rows x KC k-cols), per output plane:
//   acc = sum_{h in group} act(q[h]@k^T)*w[h], causal -inf mask, then untilize (or block-max-pool).
//   act = relu when apply_relu, else identity (raw dot). num_out_groups==1 sums all heads -> 1 plane;
//   >1 keeps the groups separate. Heads stream in DEST passes (half-sync bf16); q/w resident when they fit.

#include "indexer_score_runtime_args.hpp"
#include "indexer_schedule.hpp"

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"         // IL.1 qk_transposed: one transpose of each masked S^T tile
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"     // block-max-pool: batched reduce_block_max_row (scaler-resident)
#include "api/dataflow/circular_buffer.h"  // Device 2.0 CircularBuffer wrapper (cb ops)
#include "indexer_score_metadata.hpp"

#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "indexer_score_common.hpp"                             // shared CB indices, compile-time dims, work-unit walk
#include "api/compute/experimental/indexer_mul_custom.h"
#include "block_maxima_pool.hpp"
#include "indexer_score_ranges.hpp"  // bring-up fork (PB.7C): per-device query-row ranges
#include "indexer_score_zones.hpp"   // diagnostic phase timers (IZ.1; off unless INDEXER_SCORE_ZONES)

// qk subblock height (head rows per DEST pass).
constexpr uint32_t heads_per_dest_pass = get_compile_time_arg_val(num_common_ct_args);
// heads buffered in cb_qk per matmul/mul phase chunk (multiple of HP).
constexpr uint32_t qk_batch_heads = get_compile_time_arg_val(num_common_ct_args + 1);
// k-cols batched per matmul<->mul mode switch in the full-strip path (1 = per-column).
constexpr uint32_t qk_col_batch = get_compile_time_arg_val(num_common_ct_args + 2);
// 1 = relu(q.kT) before the gate-mul; 0 = raw q.kT (no relu).
constexpr bool apply_relu = get_compile_time_arg_val(num_common_ct_args + 3) != 0;

// Fused single-head path (one head/plane, no relu, bf16 q; host-decided). Gate w folded onto q up front
// ((w*q).k == w*(q.k), valid without relu) so the matmul writes the gated score straight to the
// accumulator -- no cb_qk staging, no gate-mul phase. reduce_heads==1 keeps the per-row gate exact.
constexpr bool fuse_single = get_compile_time_arg_val(num_common_ct_args + 4) != 0;
// Fused + no mcast: stream k (waited incrementally in the matmul). Fused + mcast: k is one block, waited whole.
constexpr bool fused_stream_k = get_compile_time_arg_val(num_common_ct_args + 5) != 0;
// Fused ring visits physical K starts in the arrival-order permutation supplied in runtime args.
constexpr bool fused_ring_enabled = get_compile_time_arg_val(num_common_ct_args + 6) != 0;
constexpr bool shard_block_cyclic = get_compile_time_arg_val(num_common_ct_args + 7) != 0;
constexpr uint32_t shard_chunk_local = get_compile_time_arg_val(num_common_ct_args + 8);
constexpr uint32_t shard_key_stripes = get_compile_time_arg_val(num_common_ct_args + 9);
constexpr uint32_t shard_physical_sp = get_compile_time_arg_val(num_common_ct_args + 10);
// Metadata-derived causal values arrive through a reader-produced mailbox because compute cannot issue
// NoC reads. Appended after main's shard block, so both factories push these last. #55617 inserted
// shard_key_stripes ahead of the physical SP size, so these moved from +10/+11 to +11/+12.
constexpr bool chunk_start_from_metadata = get_compile_time_arg_val(num_common_ct_args + 11) != 0;
constexpr uint32_t cb_meta_derived = get_compile_time_arg_val(num_common_ct_args + 12);

// k-cols sharing ONE dest acquire in the blocked-custom mul (dest-bounded). One unpack context per head
// (w[h] + ct_dim qk cols), so unpack-context sync is paid 1/ct_dim of the per-tile bcast-mul rate.
constexpr uint32_t mul_ct_dim = (k_tiles_per_unit < heads_per_dest_pass) ? k_tiles_per_unit : heads_per_dest_pass;

// Head reduction splits into a matmul phase (fill cb_qk) and a mul phase (gate + head-reduce) so the
// matmul<->eltwise reconfig is per batch, not per head. Two impls: head-major (matmul_phase + mul_phase,
// blocked-custom MUL, qk_col_batch > 1) and per-column streaming FALLBACK (accumulate_heads,
// qk_col_batch == 1). The set_*/set_mul_* helpers are shared.

/** srcA<-k, srcB<-q matmul mode. Reconfig order matters: matmul maps in1->srcA, in0->srcB, so swapping
 *  it misreads bfp8 k (bf16 k unaffected). */
#ifdef INDEXER_SCORE_QK_T
// Bring-up fork (IL.1, qk_transposed): S^T = k q^T tiles. matmul_block(in0 = k -> srcB, in1 = q -> srcA, transpose
// in1): rows are keys, columns queries; one DEST pass = one k column x heads_per_dest_pass heads (ct_dim, the q row
// laid out [Dt][HG] by the reader so a dim tile's heads are adjacent). With INDEXER_SCORE_QK_LOFI the matmul alone
// runs LoFi: q (bfp4) in srcA keeps its <= 2 explicit mantissa bits of LoFi's 4, the keys (bfp8) in srcB their <= 6
// of 6, so every product is exact as at HiFi2 (K-30); the rest of the kernel keeps MATH_FIDELITY.
// (a macro: MATH_FIDELITY exists only in the math / unpack threads' builds, and this is used inside MATH(...) only)
#ifdef INDEXER_SCORE_QK_LOFI
#define QK_FIDELITY ckernel::MathFidelity::LoFi
#else
#define QK_FIDELITY MATH_FIDELITY
#endif

/** matmul_block_init with the qk matmul's own fidelity (matmul.h's, MATH_FIDELITY -> QK_FIDELITY). */
inline void qk_matmul_init_t(uint32_t in0_cb, uint32_t in1_cb, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    state_configure(in1_cb, in0_cb, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, 1 /*transpose*/, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<QK_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, 1 /*transpose*/, ct_dim, rt_dim)));
    MATH((throttled_mop_status = 0));
}

/** matmul_block with the qk matmul's own fidelity (matmul.h's, the dynamic throttle included). */
inline void qk_matmul_t(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_tile,
    uint32_t in1_tile,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    state_configure(in1_cb, in0_cb, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_tile, in1_tile, ct_dim, rt_dim, kt_dim)));
#ifdef TRISC_MATH
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            llk_math_matmul_init<QK_FIDELITY, MM_THROTTLE_MAX>(in0_cb, in1_cb, 1, ct_dim, rt_dim);
            throttled_mop_status = 1;
        }
        llk_math_matmul<QK_FIDELITY, MM_THROTTLE_MAX>(0, ct_dim, rt_dim);
    } else {
        if (throttled_mop_status != 0) {
            llk_math_matmul_init<QK_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, 1, ct_dim, rt_dim);
            throttled_mop_status = 0;
        }
        llk_math_matmul<QK_FIDELITY, MM_THROTTLE>(0, ct_dim, rt_dim);
    }
#endif
}
#endif

template <uint32_t q_cb, uint32_t k_cb, uint32_t qk_cb>
inline void set_matmul_mode() {
#ifdef INDEXER_SCORE_QK_T
    // IL.1: srcA <- q, srcB <- k (unconditional: the previous phase may have left mask / bf16 / scaler formats)
    reconfig_data_format(q_cb, k_cb);
    pack_reconfig_data_format(qk_cb);
    pack_reconfig_l1_acc(0);
    qk_matmul_init_t(k_cb, q_cb, heads_per_dest_pass /*ct_dim*/, 1 /*rt_dim*/, head_dim_tiles /*kt_dim*/);
    pack_relu_config(ReluConfig::zero());
    return;
#endif
    // guarded: srcA qk->k fires; srcB w->q is bf16->bf16 (skipped).
    reconfig_data_format(qk_cb, k_cb, cb_w, q_cb);
    // guarded: no-op in bf16; only the fp32-dest fallback reconfigs.
    pack_reconfig_data_format(cb_out_strip, qk_cb);
    pack_reconfig_l1_acc(0);  // cb_qk packs overwrite
    matmul_block_init<true /*row_mop*/>(
        q_cb, k_cb, 1 /*transpose k*/, 1 /*ct_dim*/, heads_per_dest_pass /*rt_dim*/, head_dim_tiles /*kt_dim*/);
    // relu(q.kT) in the packer when apply_relu; else linear, so the raw dot flows to the gate-mul.
    if constexpr (apply_relu) {
        pack_relu_config(ReluConfig::zero());
    } else {
        pack_relu_config(ReluConfig::none());
    }
}

/** One DEST pass of q.kT (relu'd in the packer when apply_relu): HP head-rows of q_row vs k_col, left in
 *  DEST (caller packs). q blocks are [QC][HG][Dt] so head rows stride head_dim_tiles. Assumes set_matmul_mode().
 *  All head-dim k-steps go in one matmul_block_k call on the row MOP (its init is matmul_block_init<true>). */
template <uint32_t q_cb, uint32_t k_cb>
inline void emit_qk_matmul_block(uint32_t head_in_group, uint32_t q_row, uint32_t k_col) {
#ifdef INDEXER_SCORE_QK_T
    // IL.1: DEST tile d = S^T of head head_in_group + d (q row [Dt][HG]: dim tile t's heads at (q_row Dt + t) HG)
    tile_regs_acquire();
    for (uint32_t dim_tile = 0; dim_tile < head_dim_tiles; ++dim_tile) {
        qk_matmul_t(
            k_cb,
            q_cb,
            k_col * head_dim_tiles + dim_tile,
            (q_row * head_dim_tiles + dim_tile) * heads_per_group + head_in_group,
            heads_per_dest_pass,
            1,
            head_dim_tiles);
    }
    tile_regs_commit();
    return;
#endif
    tile_regs_acquire();
    const uint32_t q_base = (q_row * heads_per_group + head_in_group) * head_dim_tiles;
    // k-step d: q tiles q_base + d (+ head * head_dim_tiles), k tile k_col * head_dim_tiles + d.
    matmul_block_k<true /*row_mop*/>(
        q_cb,
        k_cb,
        q_base,
        k_col * head_dim_tiles,
        0,
        1 /*transpose k*/,
        1,
        heads_per_dest_pass,
        head_dim_tiles,
        head_dim_tiles /*k_steps*/,
        1 /*in1_k_stride*/);
    tile_regs_commit();
}

/** One matmul-phase DEST pass: act(q-row q_row @ k-col k_col^T) block-packed into cb_qk front. */
template <uint32_t q_cb, uint32_t k_cb, uint32_t qk_cb>
void matmul_relu_pass(uint32_t head_in_group, uint32_t q_row, uint32_t k_col) {
    CircularBuffer qk(qk_cb);
    {
        IZ_SCOPE(Mm);
        emit_qk_matmul_block<q_cb, k_cb>(head_in_group, q_row, k_col);
    }
    IZ_SCOPE(Relu);
    qk.reserve_back(heads_per_dest_pass);
    tile_regs_wait();
    pack_block(0, qk_cb, heads_per_dest_pass);
    tile_regs_release();
    qk.push_back(heads_per_dest_pass);
}

/** srcA<-qk, srcB<-w + pack format for a mul+accumulate phase (shared; only the bcast-mul init differs). */
template <uint32_t qk_cb, uint32_t w_cb, uint32_t acc_cb>
inline void set_mul_reconfig() {
    pack_relu_config(ReluConfig::none());  // accumulator packs stay linear (negative gates)
    // guarded: srcA k->qk fires; srcB q->w is bf16->bf16 (skipped).
    reconfig_data_format(cb_k, qk_cb, cb_q, w_cb);
    pack_reconfig_data_format(qk_cb, acc_cb);  // guarded: qk/acc share acc_fmt -> no-op.
}

/** srcA<-qk, srcB<-w + bcast-mul mode for the mul+accumulate phase. */
template <uint32_t qk_cb, uint32_t w_cb, uint32_t acc_cb>
inline void set_mul_mode() {
#ifdef INDEXER_SCORE_QK_T
    // IL.1: S^T tiles: the gates broadcast as rows (the reader's row-0 gate tiles); MAC into DEST as the column form
    pack_relu_config(ReluConfig::none());
    reconfig_data_format(qk_cb, w_cb);
    pack_reconfig_data_format(acc_cb);
    // (mul_bcast_rows_init's unpack half; its math init once, with acc_to_dest: IZ.1 fix 5's duplicate init avoided)
    state_configure(qk_cb, w_cb, __builtin_LINE());
    MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::ROW, MATH_FIDELITY>(
        qk_cb, w_cb, 1 /*acc_to_dest*/)));
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(qk_cb, w_cb)));
    return;
#endif
    set_mul_reconfig<qk_cb, w_cb, acc_cb>();
    mul_bcast_cols_init(qk_cb, w_cb);
    // acc_to_dest=1: each mul MACs onto the same DEST tile (head 0 seeds the acquire-zeroed reg), so the
    // chunk's head reduction needs one pack, not a per-head packer-L1-acc RMW.
    MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
        qk_cb, w_cb, 1 /*acc_to_dest*/)));
}

/** Mul+accumulate `chunk_heads` resident heads via hw MAC: dst0 += sum_h qk[h]*w[w_base+h], packed once
 *  to acc_cb[acc_slot]. `first` overwrites the slot (l1_acc off); later chunks L1-accumulate. */
template <uint32_t qk_cb, uint32_t w_cb, uint32_t acc_cb>
void mul_accum_chunk(uint32_t w_base, uint32_t chunk_heads, bool first, uint32_t acc_slot) {
    CircularBuffer qk(qk_cb);
    qk.wait_front(chunk_heads);
    tile_regs_acquire();
    for (uint32_t head = 0; head < chunk_heads; ++head) {
#ifdef INDEXER_SCORE_QK_T
        mul_tiles_bcast_rows(qk_cb, w_cb, head, w_base + head, 0);  // IL.1: S^T x the gate row
#else
        mul_tiles_bcast_cols(qk_cb, w_cb, head, w_base + head, 0);
#endif
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(first ? 0 : 1);  // first chunk overwrites, later chunks accumulate
    pack_tile<true>(0, acc_cb, acc_slot);
    tile_regs_release();
    qk.pop_front(chunk_heads);
}

/** act(q.kT) DEST pass packed HEAD-MAJOR: head's `cols` cols land contiguous in cb_qk at slot
 *  (pack_head+d)*cols + col_in_batch (the layout the blocked mul streams as SrcA). q_head = global head
 *  for the matmul; pack_head = its index in the output group. Needs llk_matmul_pack out_of_order (generic
 *  pack misreads the matmul DEST layout). Caller reserves cols*reduce_heads once. */
template <uint32_t q_cb, uint32_t k_cb, uint32_t qk_cb>
void matmul_relu_pass_headmajor(
    uint32_t q_head, uint32_t pack_head, uint32_t r, uint32_t c, uint32_t col_in_batch, uint32_t cols) {
    {
        IZ_SCOPE(Mm);
        emit_qk_matmul_block<q_cb, k_cb>(q_head, r, c);
    }
    IZ_SCOPE(Relu);
    tile_regs_wait();
    for (uint32_t d = 0; d < heads_per_dest_pass; ++d) {
        PACK((llk_matmul_pack<DST_ACCUM_MODE, true /*out_of_order*/, PackMode::Default>(
            d,
            qk_cb,
            1 /*ntiles*/,
            (pack_head + d) * cols + col_in_batch)));  // act(q.kT), head-major slot
    }
    tile_regs_release();
}

/** Like set_mul_mode but with the blocked-custom bcast-col MUL (one unpack context per head: w[h] once +
 *  ct_dim qk cols, MAC-reduced in dest). Same reconfig. */
template <uint32_t qk_cb, uint32_t w_cb, uint32_t acc_cb>
inline void set_mul_mode_custom() {
    set_mul_reconfig<qk_cb, w_cb, acc_cb>();
    mul_bcast_cols_init_short_custom(qk_cb, w_cb);
}

/** Per-column (qk_col_batch==1) head reduction for tile (q_row, k_col): acc_cb[acc_slot] =
 *  sum_h act(q[h,q_row].k[k_col]^T)*w[h,q_row], MAC'd in DEST per chunk, L1-acc only across chunks. */
template <uint32_t acc_cb>
inline void accumulate_heads(uint32_t q_row, uint32_t k_col, uint32_t acc_slot) {
    CircularBuffer q(cb_q);
    bool first = true;
    for (uint32_t group_start = 0; group_start < num_heads; group_start += heads_per_group) {
        if constexpr (stream_heads) {
            q.wait_front(q_group_tiles);
        }
        // per chunk (cb_qk capacity): matmul it, then MAC its head sum into DEST once -- so the
        // matmul<->eltwise reinit and the acc pack are per chunk, not per head
        for (uint32_t chunk = 0; chunk < heads_per_group; chunk += qk_batch_heads) {
            const uint32_t chunk_end = chunk + qk_batch_heads;
            {
                IZ_SCOPE(MmCfg);
                set_matmul_mode<cb_q, cb_k, cb_qk>();
            }
            for (uint32_t head = chunk; head < chunk_end; head += heads_per_dest_pass) {
                matmul_relu_pass<cb_q, cb_k, cb_qk>(head, q_row, k_col);
            }
            {
                IZ_SCOPE(MulCfg);
                set_mul_mode<cb_qk, cb_w, acc_cb>();
            }
            // w is laid out [q_tiles_per_unit][num_heads] (see reader read_w_group)
            const uint32_t w_base = q_row * num_heads + group_start + chunk;
            IZ_SCOPE(Mul);
            mul_accum_chunk<cb_qk, cb_w, acc_cb>(w_base, qk_batch_heads, first, acc_slot);
            first = false;
        }
        if constexpr (stream_heads) {
            q.pop_front(q_group_tiles);
        }
    }
    pack_reconfig_l1_acc(0);  // done accumulating; downstream packs (mask, untilize) overwrite
}

/** Stamp the causal mask for absolute column `k_tile` onto acc slot `slot` (in place, no repush):
 *   - diagonal (k_tile == diag_tile): L1-ACCUMULATE the strict-upper -inf tile, keeping the lower tri.
 *   - past diagonal (incl. pad cols >= Tt): OVERWRITE with -inf, so stale-k garbage is discarded rather
 *     than turned to nan by `garbage + -inf`. */
template <uint32_t acc_cb, uint32_t mask_cb>
inline void stamp_mask_tile(uint32_t slot, uint32_t k_tile, uint32_t partial_tile, uint32_t partial_mask_idx) {
    const bool is_partial = (k_tile == partial_tile);
    const uint32_t midx = is_partial ? partial_mask_idx : key_compression_ratio;
    copy_init(mask_cb);
    pack_reconfig_l1_acc(is_partial ? 1 : 0);  // partial accumulates (keeps score); full -inf overwrites
    tile_regs_acquire();
    copy_tile(mask_cb, midx, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, acc_cb, slot);
    tile_regs_release();
    pack_reconfig_l1_acc(0);
}

// ---------------------------------------------------------------------------------------------------
// The three per-unit phases (in order from kernel_main):
//   PHASE 1 matmul_phase -- fill cb_qk with act(q.kT) for a batch of a row's k-cols
//   PHASE 2 mul_phase    -- gate-scale + head-reduce that batch into the accumulator
//   PHASE 3 (inline)     -- untilize the whole QC x KC unit in one pack_untilize bracket
// Phases 1/2 alternate per k-col batch (cb_qk holds one batch). A whole-row batch (qk_col_batch==KC) does
// one of each per row; a smaller batch (qk_col_batch < KC) interleaves per batch.
// ---------------------------------------------------------------------------------------------------

/** PHASE 1 -- fill cb_qk HEAD-MAJOR with act(q[:,q_row].k[col_base..]^T) for one k-col batch of q_row.
 *  One set_matmul_mode for the batch, one cb_qk reserve/push. */
inline void matmul_phase(uint32_t r, uint32_t col_base, uint32_t cols, uint32_t head_base) {
    const uint32_t batch_tiles = cols * reduce_heads;
    CircularBuffer qk(cb_qk);
    {
        IZ_SCOPE(MmCfg);
        set_matmul_mode<cb_q, cb_k, cb_qk>();
    }
    qk.reserve_back(batch_tiles);
    for (uint32_t col_in_batch = 0; col_in_batch < cols; ++col_in_batch) {
        // hl walks this group's heads [head_base, +reduce_heads), packed head-major at hl.
        for (uint32_t hl = 0; hl < reduce_heads; hl += heads_per_dest_pass) {
            matmul_relu_pass_headmajor<cb_q, cb_k, cb_qk>(
                head_base + hl, hl, r, col_base + col_in_batch, col_in_batch, cols);
        }
    }
    qk.push_back(batch_tiles);
}

/** PHASE 2 -- gate-multiply the batch's cb_qk by w and head-reduce into cb_acc_strip via the blocked
 *  bcast-col MUL. Per ct_dim-col sub-batch, one dest acquire holds the col accumulators; each head is one
 *  unpack context (w[h] once + ct_dim cols) MAC'ing onto dest[0..n_cols), so unpack-context sync is per
 *  head, not per (col, head). cb_qk is head-major; whole batch shares one set_mul_mode (w col-independent). */
inline void mul_phase(uint32_t r, uint32_t slot_base, uint32_t col_base, uint32_t cols, uint32_t head_base) {
    const uint32_t batch_tiles = cols * reduce_heads;
    // gate per (head, row); this group's heads are [head_base, +reduce_heads) of row r.
    const uint32_t w_base = r * num_heads + head_base;
    // gates used only here: wait now (after the matmuls) so the reader reads w behind the latency-critical
    // q/k. Cumulative -> no-op once the resident group is in.
    CircularBuffer qk(cb_qk);
    {
        IZ_SCOPE(MulCfg);
        CircularBuffer(cb_w).wait_front(w_group_tiles);  // gates popped in kernel_main
        set_mul_mode_custom<cb_qk, cb_w, cb_acc_strip>();
    }
    IZ_SCOPE(Mul);
    qk.wait_front(batch_tiles);
    for (uint32_t sub_base = 0; sub_base < cols; sub_base += mul_ct_dim) {
        const uint32_t n_cols = (sub_base + mul_ct_dim <= cols) ? mul_ct_dim : (cols - sub_base);
        tile_regs_acquire();
        for (uint32_t hl = 0; hl < reduce_heads; ++hl) {
            mul_tiles_bcast_cols_custom(cb_qk, cb_w, hl * cols + sub_base, w_base + hl, 0, n_cols);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t out_col = 0; out_col < n_cols; ++out_col) {
            pack_tile(out_col, cb_acc_strip, slot_base + col_base + sub_base + out_col);
        }
        tile_regs_release();
    }
    qk.pop_front(batch_tiles);
}

/** PHASE 1+2 fallback for head-streaming / KC==1 (qk_col_batch == 1): each k-col runs accumulate_heads
 *  (matmul + STANDARD bcast-mul per head group). Reads cb_w by index, so wait the gates here. */
inline void accumulate_row_streaming(uint32_t q_row, uint32_t slot_base) {
    {
        IZ_SCOPE(QWait);  // (the gates' wait: resident after the first band)
        CircularBuffer(cb_w).wait_front(w_group_tiles);
    }
    for (uint32_t k_col = 0; k_col < k_tiles_per_unit; ++k_col) {
        accumulate_heads<cb_acc_strip>(q_row, k_col, slot_base + k_col);
    }
}

/** Streaming pad: a phantom band carries no k/output -- it only keeps the row's q-mcast in lockstep (the
 *  reader re-issues the band-independent q reads on short columns). Drain exactly the q blocks the reader
 *  pushed for one band -- QC*KC tiles x (Hi/HB) head groups -- without compute. Mirrors the reader's loop. */
inline void drain_phantom_band_q() {
    CircularBuffer q(cb_q);
    for (uint32_t tile_idx = 0; tile_idx < q_tiles_per_unit * k_tiles_per_unit; ++tile_idx) {
        for (uint32_t group_start = 0; group_start < num_heads; group_start += heads_per_group) {
            q.wait_front(q_group_tiles);
            q.pop_front(q_group_tiles);
        }
    }
}

/** Fused single-head: scale resident q in place by gate w (per-query, bcast over head-dim).
 *  q tile (head_base, row r, dim d) *= w[r, head_base]. One mul per q-tile instead of the per-output
 *  gate-mul over KC columns. */
inline void scale_q_by_w_inplace(uint32_t head_base) {
    CircularBuffer q(cb_q);
    CircularBuffer w(cb_w);
    q.wait_front(q_group_tiles);
    w.wait_front(w_group_tiles);
    pack_relu_config(ReluConfig::none());
    reconfig_data_format(cb_k, cb_q, cb_acc_strip, cb_w);  // srcA->q, srcB->w (guarded)
    pack_reconfig_data_format(cb_out_strip, cb_q);         // pack->cb_q (bf16, in place)
    mul_bcast_cols_init(cb_q, cb_w);
    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
        const uint32_t w_idx = r * num_heads + head_base;
        for (uint32_t d = 0; d < head_dim_tiles; ++d) {
            const uint32_t q_idx = (r * heads_per_group + head_base) * head_dim_tiles + d;
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_q, cb_w, q_idx, w_idx, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_q, q_idx);  // gated q back in place
            tile_regs_release();
        }
    }
}

/** Fused single-head: srcA<-k, srcB<-q matmul mode packing straight to cb_acc_strip, no relu (raw dot;
 *  q pre-gated by scale_q_by_w_inplace). */
template <uint32_t q_cb, uint32_t k_cb, uint32_t acc_cb>
inline void set_matmul_to_acc_mode() {
    reconfig_data_format(cb_q, k_cb, cb_w, q_cb);  // srcA(q)->k, srcB(w)->q [guarded]
    pack_reconfig_data_format(cb_q, acc_cb);       // pack->acc
    pack_reconfig_l1_acc(0);
    matmul_block_init(q_cb, k_cb, 1 /*transpose k*/, 1 /*ct_dim*/, heads_per_dest_pass, head_dim_tiles);
    pack_relu_config(ReluConfig::none());
}

/** Fused single-head matmul of n_cols tiles (row r, cols [c_base, +n_cols)) in ONE tile_regs acquire --
 *  one DEST reg per col (n_cols <= DEST cap), each accumulating the head-dim matmul -- then pack together.
 *  Amortizes the per-output acquire/release + pack overhead. Assumes set_matmul_to_acc_mode ran. */
template <uint32_t q_cb, uint32_t k_cb, uint32_t acc_cb>
inline void matmul_cols_to_acc(uint32_t head, uint32_t r, uint32_t c_base, uint32_t n_cols, uint32_t acc_slot_base) {
    const uint32_t q_base = (r * heads_per_group + head) * head_dim_tiles;
    tile_regs_acquire();
    for (uint32_t col = 0; col < n_cols; ++col) {
        for (uint32_t d = 0; d < head_dim_tiles; ++d) {
            matmul_block(
                q_cb,
                k_cb,
                q_base + d,
                (c_base + col) * head_dim_tiles + d,
                col,
                1 /*transpose k*/,
                1,
                heads_per_dest_pass,
                head_dim_tiles);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t col = 0; col < n_cols; ++col) {
        pack_tile<true>(col, acc_cb, acc_slot_base + col);
    }
    tile_regs_release();
}

/** Row-max reduce each q-row of a masked unit in blocks of `tiles_per_block` k-tiles: block b's 32 row maxima land
 *  in column 0 of tile b of that row's push to out_cb (reduce_init's packer mask). One reduce_block_max_row per
 *  block folds its k-tiles into one DEST register with the 1.0 scaler resident in srcB, and up to a DEST's worth of
 *  blocks share an acquire (half-sync bf16 DEST, validated on the host). acc stays at the front. */
template <uint32_t acc_cb, uint32_t scaler_cb, uint32_t out_cb, uint32_t tiles_per_block>
inline void row_block_maxima() {
    constexpr uint32_t blocks = k_tiles_per_unit / tiles_per_block;
    constexpr uint32_t dest_tiles = 8;
    CircularBuffer acc(acc_cb);
    CircularBuffer out(out_cb);
    acc.wait_front(q_tiles_per_unit * k_tiles_per_unit);
    reduce_block_max_row_init<tiles_per_block>(acc_cb, scaler_cb, out_cb);
    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
        out.reserve_back(blocks);
        for (uint32_t b0 = 0; b0 < blocks; b0 += dest_tiles) {
            const uint32_t n = blocks - b0 < dest_tiles ? blocks - b0 : dest_tiles;
            tile_regs_acquire();
            for (uint32_t b = 0; b < n; ++b) {
                reduce_block_max_row<tiles_per_block>(
                    acc_cb, scaler_cb, r * k_tiles_per_unit + (b0 + b) * tiles_per_block, b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < n; ++b) {
                pack_tile<true>(b, out_cb, b0 + b);
            }
            tile_regs_release();
        }
        out.push_back(blocks);
    }
    reduce_block_max_row_uninit(acc_cb);
}

/** Block maxima of each q-row of a masked unit: k-tile c's 32 row maxima at block_max_datum(c, r) of that row's
 *  block_max_pooled_tiles push to out_cb. acc stays at the front. */
template <uint32_t acc_cb, uint32_t scaler_cb, uint32_t out_cb>
inline void pooled_block_maxima() {
    constexpr uint32_t out_tiles = indexer_ring_schedule::block_max_pooled_tiles(k_tiles_per_unit);
    static_assert(out_tiles <= 8, "indexer_score: a q-row's pooled block maxima must fit in half-sync bf16 DEST");
    CircularBuffer acc(acc_cb);
    CircularBuffer out(out_cb);
    acc.wait_front(q_tiles_per_unit * k_tiles_per_unit);
    indexer_block_maxima::init<k_tiles_per_unit>();
    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
        out.reserve_back(out_tiles);
        tile_regs_acquire();
        indexer_block_maxima::pool<k_tiles_per_unit>(acc_cb, scaler_cb, r * k_tiles_per_unit, 0);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < out_tiles; ++t) {
            pack_tile(t, out_cb);
        }
        tile_regs_release();
        out.push_back(out_tiles);
    }
    indexer_block_maxima::uninit();
}

#ifdef INDEXER_SCORE_BMAX_COMPUTE
// Bring-up fork (PB.FBM, block_max_compute): each masked accumulator tile's per-row max over its 32 keys (one block =
// one key tile) into cb_bmax_out (bf16, column 0), before the untilize reads the same tiles. EXACT: the tile is first
// copied to a bf16 tile (cb_bmax_tmp) by the same unpack (copy_tile and pack_untilize share UnpackToDestEn) and the
// same packer conversion the untilize uses, i.e. the very bf16 scores the op writes; the reduce then works on bf16
// values, which survive srcA and the reduce's 16-bit row transpose unchanged. (A reduce straight from the fp32
// accumulator lost the low bits before the pack: 1 bf16 ulp low on ~1 % of the maxes, 8x4 probe.)
constexpr uint32_t cb_bmax_out = get_named_compile_time_arg_val("cb_bmax_out");
constexpr uint32_t cb_bmax_scaler = get_named_compile_time_arg_val("cb_bmax_scaler");
constexpr uint32_t cb_bmax_tmp = get_named_compile_time_arg_val("cb_bmax_tmp");
#ifdef INDEXER_SCORE_FP32_DEST
constexpr uint32_t bmax_dest_tiles = 4;  // half-sync fp32 DEST
#else
constexpr uint32_t bmax_dest_tiles = 8;  // half-sync bf16 DEST
#endif

/** The unit's QC x KC accumulator tiles (pushed, masked; not popped: the untilize consumes them) -> as many column-0
 *  row-max tiles in cb_bmax_out, same order (strip r's KC tiles together). Leaves srcB on the bf16 scaler (cb_w's
 *  format, as the next matmul expects); the untilize reconfigures srcA and the packer itself. */
template <uint32_t unit_strip>
inline void block_max_rows() {
    CircularBuffer acc(cb_acc_strip);
    CircularBuffer tmp(cb_bmax_tmp);
    CircularBuffer out(cb_bmax_out);
#ifdef INDEXER_SCORE_QK_T
    // IL.1: cb_bmax_tmp (== cb_qkt) already holds the unit's bf16 [q, k] scores (transpose_unit_to_bf16); reduce them
    // and leave them for the untilize
    tmp.wait_front(unit_strip);
    out.reserve_back(unit_strip);
    reconfig_data_format(cb_bmax_tmp, cb_bmax_scaler);
    pack_reconfig_data_format(cb_bmax_out);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_bmax_tmp, cb_bmax_scaler, cb_bmax_out);
    for (uint32_t i = 0; i < unit_strip; i += bmax_dest_tiles) {
        const uint32_t n = (i + bmax_dest_tiles <= unit_strip) ? bmax_dest_tiles : (unit_strip - i);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_bmax_tmp, cb_bmax_scaler, i + j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, cb_bmax_out, i + j);
        }
        tile_regs_release();
    }
    reduce_uninit(cb_bmax_tmp);
    out.push_back(unit_strip);
    return;
#endif
    acc.wait_front(unit_strip);
    // (1) the written bf16 scores as tiles
    tmp.reserve_back(unit_strip);
    reconfig_data_format_srca(cb_mask, cb_acc_strip);
    pack_reconfig_data_format(cb_acc_strip, cb_bmax_tmp);
    copy_init(cb_acc_strip);
    for (uint32_t i = 0; i < unit_strip; i += bmax_dest_tiles) {
        const uint32_t n = (i + bmax_dest_tiles <= unit_strip) ? bmax_dest_tiles : (unit_strip - i);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            copy_tile(cb_acc_strip, i + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, cb_bmax_tmp, i + j);
        }
        tile_regs_release();
    }
    tmp.push_back(unit_strip);
    // (2) their row maxes
    tmp.wait_front(unit_strip);
    out.reserve_back(unit_strip);
    reconfig_data_format(cb_acc_strip, cb_bmax_tmp, cb_w, cb_bmax_scaler);  // srcA -> bf16 tiles, srcB -> scaler
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_bmax_tmp, cb_bmax_scaler, cb_bmax_out);
    for (uint32_t i = 0; i < unit_strip; i += bmax_dest_tiles) {
        const uint32_t n = (i + bmax_dest_tiles <= unit_strip) ? bmax_dest_tiles : (unit_strip - i);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_bmax_tmp, cb_bmax_scaler, i + j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, cb_bmax_out, i + j);
        }
        tile_regs_release();
    }
    reduce_uninit(cb_bmax_tmp);
    out.push_back(unit_strip);
    tmp.pop_front(unit_strip);
}
#endif

#ifdef INDEXER_SCORE_QK_T
constexpr uint32_t cb_qkt = get_named_compile_time_arg_val("cb_qkt");
#ifdef INDEXER_SCORE_FP32_DEST
constexpr uint32_t qkt_dest_tiles = 4;  // half-sync fp32 DEST
#else
constexpr uint32_t qkt_dest_tiles = 8;  // half-sync bf16 DEST
#endif
/** IL.1: the unit's masked S^T accumulator tiles (pushed, not popped) -> bf16 [q, k] tiles in cb_qkt, same slots,
 *  then pops the accumulator. The unpacker transposes the tile into srcA (faces 0, 2, 1, 3 and within each face: the
 *  bf16 transpose path, not transpose_tile's fp32 unpack-to-DEST + DEST transpose on the math thread), the math thread
 *  copies srcA to DEST and the packer writes bf16: the unpack (srcA) and pack conversions the old path's untilize
 *  applies to the same accumulator values (copy_tile's, DS41-389), so the same bf16 scores (op probe: 0 bytes differ
 *  from the HiFi2 path); the block max (PB.FBM, or main's block maxima) and the untilize then
 *  read these. */
template <uint32_t unit_strip>
inline void transpose_unit_to_bf16() {
    CircularBuffer acc(cb_acc_strip);
    CircularBuffer qkt(cb_qkt);
    acc.wait_front(unit_strip);
    qkt.reserve_back(unit_strip);
    reconfig_data_format_srca(cb_acc_strip);
    pack_reconfig_data_format(cb_qkt);
    pack_reconfig_l1_acc(0);
    state_configure(cb_acc_strip, __builtin_LINE());
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::NONE>(
        true /*transpose_of_faces*/, true /*within_face_16x16_transpose*/, cb_acc_strip)));
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(cb_acc_strip)));
    for (uint32_t i = 0; i < unit_strip; i += qkt_dest_tiles) {
        const uint32_t n = (i + qkt_dest_tiles <= unit_strip) ? qkt_dest_tiles : (unit_strip - i);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, false>(cb_acc_strip, i + j)));
            MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(
                j, cb_acc_strip)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, cb_qkt, i + j);
        }
        tile_regs_release();
    }
    qkt.push_back(unit_strip);
    acc.pop_front(unit_strip);
}
#endif

/** Stamp the causal -inf mask onto row r's masked suffix [valid, KC) in place (empty when fully valid).
 *  straddle_* shift the diagonal on the mid-slab boundary chip (0 elsewhere); see causal_diag_tile. */
inline void stamp_masked_suffix(
    const WorkUnitSpan& span,
    uint32_t q_row,
    uint32_t slot_base,
    uint32_t k_tiles_in_unit,
    uint32_t chunk_start_tiles,
    uint32_t straddle_q_tile,
    uint32_t straddle_jump_tiles) {
    const uint32_t k_tile0 = span.k_tile_start();
    const uint32_t q_row_abs = span.q_tile_start() + q_row;
    const uint32_t partial_tile = iscore::causal_partial_tile(
        q_row_abs, chunk_start_tiles, straddle_q_tile, straddle_jump_tiles, key_compression_ratio);
    const uint32_t partial_mask_idx = iscore::causal_mask_index(
        q_row_abs, chunk_start_tiles, straddle_q_tile, straddle_jump_tiles, key_compression_ratio);
    const uint32_t valid =
        row_valid_prefix(q_row_abs, k_tile0, k_tiles_in_unit, chunk_start_tiles, straddle_q_tile, straddle_jump_tiles);
    for (uint32_t k_col = valid; k_col < k_tiles_per_unit; ++k_col) {
        stamp_mask_tile<cb_acc_strip, cb_mask>(slot_base + k_col, k_tile0 + k_col, partial_tile, partial_mask_idx);
    }
}

/** Causal and runtime-prefix mask for a shard-major packed unit. Retain the monotonic prefix walk for
 *  contiguous/SP-only layouts. TP-striped logical tile ids can reset at stripe-capacity boundaries, so
 *  classify every physical column independently there. */
inline void stamp_masked_shard_major(
    const ShardMajorWorkUnitSpan<shard_block_cyclic, shard_chunk_local, shard_key_stripes, shard_physical_sp>&
        shard_span,
    uint32_t q_row,
    uint32_t slot_base,
    uint32_t k_tiles_in_unit,
    uint32_t chunk_start_tiles,
    uint32_t straddle_q_tile,
    uint32_t straddle_jump_tiles) {
    const uint32_t q_row_abs = shard_span.q_tile_start() + q_row;
    const uint32_t partial_tile = iscore::causal_partial_tile(
        q_row_abs, chunk_start_tiles, straddle_q_tile, straddle_jump_tiles, key_compression_ratio);
    const uint32_t partial_mask_idx = iscore::causal_mask_index(
        q_row_abs, chunk_start_tiles, straddle_q_tile, straddle_jump_tiles, key_compression_ratio);
    const uint32_t capacity = shard_span.capacity_tiles();
    if constexpr (!shard_block_cyclic || shard_key_stripes == shard_physical_sp) {
        uint32_t valid = 0;
        while (valid < k_tiles_in_unit && shard_span.logical_tile(valid) < partial_tile) {
            ++valid;
        }
        for (uint32_t k_col = valid; k_col < k_tiles_per_unit; ++k_col) {
            const uint32_t logical_tile = k_col < capacity ? shard_span.logical_tile(k_col) : 0xFFFFFFFFu;
            stamp_mask_tile<cb_acc_strip, cb_mask>(slot_base + k_col, logical_tile, partial_tile, partial_mask_idx);
        }
    } else {
        for (uint32_t k_col = 0; k_col < k_tiles_per_unit; ++k_col) {
            const uint32_t logical_tile = k_col < capacity ? shard_span.logical_tile(k_col) : 0xFFFFFFFFu;
            if (k_col >= k_tiles_in_unit || logical_tile >= shard_span.valid_k_len_tiles ||
                logical_tile >= partial_tile) {
                stamp_mask_tile<cb_acc_strip, cb_mask>(slot_base + k_col, logical_tile, partial_tile, partial_mask_idx);
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t schedule_blocks = get_named_compile_time_arg_val("schedule_blocks");
    constexpr uint32_t schedule_cols = get_named_compile_time_arg_val("schedule_cols");
    constexpr uint32_t schedule_groups = get_named_compile_time_arg_val("schedule_groups");
    constexpr uint32_t schedule_group_rows = get_named_compile_time_arg_val("schedule_group_rows");
    constexpr uint32_t schedule_max_bands = get_named_compile_time_arg_val("schedule_max_bands");
    constexpr uint32_t schedule_ring_size = get_named_compile_time_arg_val("schedule_ring_size");
    constexpr uint32_t schedule_units = get_named_compile_time_arg_val("schedule_units");
    // Banded schedule: this core owns a (group-phase x band) rectangle. groups stream in num_groups phases
    // (group = row_group0 + p*group_stride); each walks num_bands k-bands (band = band0 + j). One cell ==
    // one QC x KC work unit.
    IZ_INIT();
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    constexpr uint32_t group_stride = schedule_group_rows;
    constexpr uint32_t num_groups = schedule_groups;
    const auto schedule = indexer_schedule::for_core<fused_ring_enabled>(
        core_id, group_stride, {schedule_ring_size, schedule_units, 0, 0, schedule_blocks, schedule_cols});
    const uint32_t row_group0 = schedule.row_group;
    const uint32_t band0 = schedule.band_start;
    const uint32_t num_bands = schedule.band_count;
    constexpr uint32_t max_bands = schedule_max_bands;
    // Valid KV length in tiles: caps each cell's valid cols (mask suffix grows over the tail). Full when
    // unset (dense path unchanged). Hash-excluded.
    uint32_t kv_len_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::KvLength);
    // Per-device chunk-start offset (tiles); runtime so distinct values reuse one program.
    uint32_t chunk_start_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::ChunkStart);
    // Mid-slab boundary-chip diagonal straddle (tiles): q-rows >= straddle_q_tile jump by straddle_jump_tiles.
    // Both 0 on every non-boundary device and in the chunk-aligned case, leaving the diagonal linear.
    uint32_t straddle_q_tile = get_common_arg_val<uint32_t>(indexer_common::compute::StraddleQ);
    uint32_t straddle_jump_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::StraddleJump);
    const uint32_t block_max_from_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::BlockMaxFrom);

#ifdef INDEXER_SCORE_QK_T
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_q, cb_qk);  // IL.1: in0 = k (srcB), in1 = q (srcA)
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_qk);
#endif

    if constexpr (chunk_start_from_metadata) {
        // Consume the unconditional mailbox publication before the zero-work return.
        CircularBuffer cb_derived(cb_meta_derived);
        cb_derived.wait_front(1);
        kv_len_tiles = ckernel::read_tile_value(cb_meta_derived, 0, indexer_score_kv_len_tiles_word);
        chunk_start_tiles = ckernel::read_tile_value(cb_meta_derived, 0, indexer_score_chunk_start_tiles_word);
        straddle_q_tile = ckernel::read_tile_value(cb_meta_derived, 0, indexer_score_straddle_q_tile_word);
        straddle_jump_tiles = ckernel::read_tile_value(cb_meta_derived, 0, indexer_score_straddle_jump_tiles_word);
        cb_derived.pop_front(1);
    }
    if (num_groups == 0 || num_bands == 0) {
        return;
    }

#ifdef INDEXER_SCORE_QK_T
    qk_matmul_init_t(cb_k, cb_q, heads_per_dest_pass, 1, head_dim_tiles);
#else
    matmul_block_init<true /*row_mop*/>(
        cb_q, cb_k, 1 /*transpose k*/, 1 /*ct_dim*/, heads_per_dest_pass /*rt_dim*/, head_dim_tiles /*kt_dim*/);
#endif
    CircularBuffer(cb_mask).wait_front(num_mask_tiles);  // never popped
    if constexpr (block_pool || block_max_out) {
        CircularBuffer(cb_scaler).wait_front(1);  // 1.0 reduce-MAX scaler, reused, never popped
    }

#ifdef INDEXER_SCORE_BMAX_COMPUTE
    CircularBuffer(cb_bmax_scaler).wait_front(1);  // PB.FBM: the reader's 1.0 reduce-MAX scaler, never popped
#endif
    CircularBuffer k(cb_k);
    CircularBuffer acc(cb_acc_strip);
    CircularBuffer q(cb_q);

    WorkUnitSpan span;
    span.set_valid_k_len_tiles(kv_len_tiles);
    ShardMajorWorkUnitSpan<shard_block_cyclic, shard_chunk_local, shard_key_stripes, shard_physical_sp> shard_span;
    shard_span.set_valid_k_len_tiles(kv_len_tiles);

    constexpr uint32_t unit_strip = q_tiles_per_unit * k_tiles_per_unit;  // QC x KC accumulator slots
    constexpr uint32_t q_row_tiles = q_group_tiles / q_tiles_per_unit;    // heads_per_group * head_dim_tiles

    // group-OUTER, band-INNER: q/w resident for a group's whole band run; each band is one QC x KC unit.
    // A partial last band (valid < KC) is masked in stamp_masked_suffix. Streaming pads the loop to
    // max_bands for q-mcast lockstep: a phantom band [num_bands, max_bands) only drains the re-issued q
    // (no k/compute/output). Resident never pads.
    const uint32_t band_iters = stream_heads ? max_bands : num_bands;
#ifdef IZ_ON
    const uint32_t iz_loop_t0 = iz::clk();
#endif
    for (uint32_t phase = 0; phase < num_groups; ++phase) {
        auto ring_schedule = indexer_ring_schedule::
            for_lane<shard_physical_sp, k_len_tiles, k_tiles_per_unit, schedule_blocks, schedule_cols>(band0);
        const uint32_t group = row_group0 + phase * group_stride;
#ifdef INDEXER_SCORE_RANGES
        {  // PB.7C: this group's range: its kv_len and causal geometry (natural blocks: no straddle)
            constexpr uint32_t ranges_base = get_named_compile_time_arg_val("ranges_base");
            const auto range = indexer_ranges::find(
                [](uint32_t i) { return get_common_arg_val<uint32_t>(i); }, ranges_base, group * q_tiles_per_unit);
            shard_span.set_valid_k_len_tiles(range.kv_len_tiles);
            chunk_start_tiles = range.chunk_start_tiles;
        }
#endif
        for (uint32_t band_i = 0; band_i < band_iters; ++band_i) {
            uint32_t band = band_i;
            uint32_t k_tiles_in_unit = 0;
            if constexpr (fused_ring_enabled) {
                uint32_t physical_start = 0;
                ring_schedule.next(
                    [](uint32_t shard) { return get_common_arg_val<uint32_t>(indexer_common::compute::Count + shard); },
                    physical_start);
                shard_span.set(group, physical_start, k_len_tiles / shard_physical_sp);
                k_tiles_in_unit = shard_span.k_tiles();
            } else {
                span.set(group, band0 + band);
                k_tiles_in_unit = span.k_tiles();
            }
            if constexpr (stream_heads) {
                if (band >= num_bands) {
                    drain_phantom_band_q();  // q-mcast rendezvous only; no compute/output
                    continue;
                }
            }
            // kv_len is runtime-variable while the work split is compiled for K capacity. Cells
            // wholly past that prefix have no K/output work. Head streaming still receives one
            // q-mcast block per band, so drain it to keep the row rendezvous in lockstep.
            if (k_tiles_in_unit == 0) {
                if constexpr (stream_heads) {
                    drain_phantom_band_q();
                }
                continue;
            }
            // Fused + streamed k waits incrementally inside the matmul (overlap the DRAM read); all other
            // paths wait the whole chunk here.
            IZ_COUNT(Units);
            if constexpr (!fuse_single || !fused_stream_k) {
                IZ_SCOPE(KWait);
                k.wait_front(k_chunk_tiles);
            }
            // Fused single-head: gate resident q by w IN PLACE once per group load (band 0; q is reused
            // across bands, so per-band scaling would compound w). One pass per output plane's head.
            if constexpr (fuse_single) {
                if (band == 0) {
                    for (uint32_t g = 0; g < num_out_groups; ++g) {
                        scale_q_by_w_inplace(g * reduce_heads);
                    }
                }
            }

            // One output plane per group (g-major): group g sums only its reduce_heads heads into the
            // accumulator, then untilizes/pools its own plane. num_out_groups==1 = head-summed (one plane);
            // >1 = per-group planes. k/q/w resident across all groups.
            for (uint32_t g = 0; g < num_out_groups; ++g) {
                const uint32_t head_base = g * reduce_heads;
                if constexpr (fuse_single) {
                    // Matmul the whole unit straight to the accumulator (q pre-gated). Matmul-all then
                    // mask-all keeps ONE matmul-mode set and ONE srcA reconfig.
                    acc.reserve_back(unit_strip);
                    set_matmul_to_acc_mode<cb_q, cb_k, cb_acc_strip>();
                    {
                        // mm_col_batch: DEST column batch (half-sync bf16 capacity), shared with the reader's
                        // k-stream chunk so producer/consumer granularities match (indexer_score_common.hpp).
                        // Column-outer: wait only this sub-chunk's k tiles, matmul for ALL rows, then next --
                        // consuming k as the reader streams it. k indexed absolutely into cb_k.
                        for (uint32_t c = 0; c < k_tiles_per_unit; c += mm_col_batch) {
                            const uint32_t c_end =
                                (c + mm_col_batch <= k_tiles_per_unit) ? (c + mm_col_batch) : k_tiles_per_unit;
                            const uint32_t n = c_end - c;
                            if constexpr (fused_stream_k) {
                                k.wait_front(c_end * head_dim_tiles);  // streamed: wait k cols [0, c_end)
                            }
                            for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
                                matmul_cols_to_acc<cb_q, cb_k, cb_acc_strip>(
                                    head_base, r, c, n, r * k_tiles_per_unit + c);
                            }
                        }
                    }
                    // Matmul left srcA in k's format; the mask copies a bf16 -inf tile -> reconfig srcA to bf16.
                    reconfig_data_format_srca(cb_k, cb_mask);
                    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
                        if constexpr (fused_ring_enabled) {
                            stamp_masked_shard_major(
                                shard_span,
                                r,
                                r * k_tiles_per_unit,
                                k_tiles_in_unit,
                                chunk_start_tiles,
                                straddle_q_tile,
                                straddle_jump_tiles);
                        } else {
                            stamp_masked_suffix(
                                span,
                                r,
                                r * k_tiles_per_unit,
                                k_tiles_in_unit,
                                chunk_start_tiles,
                                straddle_q_tile,
                                straddle_jump_tiles);
                        }
                    }
                    acc.push_back(unit_strip);
                } else {
                    acc.reserve_back(unit_strip);
                    for (uint32_t q_row = 0; q_row < q_tiles_per_unit; ++q_row) {
                        // wait q rows 0..q_row only (reader pushes per row), so row 0 runs while row 1
                        // arrives. Cumulative + non-consuming -> immediate once resident; no-op for g>0.
                        if constexpr (!stream_heads) {
                            IZ_SCOPE(QWait);
                            q.wait_front((q_row + 1) * q_row_tiles);
                        }
                        const uint32_t slot_base = q_row * k_tiles_per_unit;

                        // PHASE 1 (matmul) + PHASE 2 (mul) per k-col batch (cb_qk holds one batch, so they
                        // alternate); a whole-row batch = one of each per row.
                        if constexpr (qk_col_batch > 1) {
                            for (uint32_t col_base = 0; col_base < k_tiles_per_unit; col_base += qk_col_batch) {
                                const uint32_t cols = (col_base + qk_col_batch <= k_tiles_per_unit)
                                                          ? qk_col_batch
                                                          : (k_tiles_per_unit - col_base);
                                matmul_phase(q_row, col_base, cols, head_base);          // act(q.kT)->cb_qk
                                mul_phase(q_row, slot_base, col_base, cols, head_base);  // gate-mul + reduce
                            }
                        } else {
                            // head-streaming / KC==1 fallback (all heads -> one plane; G==1 only).
                            accumulate_row_streaming(q_row, slot_base);
                        }

#ifdef IZ_ON
                        iz::Scope iz_mask(iz::Mask);
#endif
#ifdef INDEXER_SCORE_FP32_DEST
                        // Bring-up fork: the mul phase (either path) left srcA in cb_qk's format, Float32 under
                        // fp32 DEST, but the mask copies Float16_b -inf tiles (in bf16 DEST both are Float16_b, so
                        // the source never reconfigured here). Without this the mask tile is unpacked as fp32:
                        // rows 16..31 of every full -inf tile stay unmasked and the diagonal tiles are wrong.
                        reconfig_data_format_srca(cb_qk, cb_mask);
#endif

                        if constexpr (fused_ring_enabled) {
                            stamp_masked_shard_major(
                                shard_span,
                                q_row,
                                slot_base,
                                k_tiles_in_unit,
                                chunk_start_tiles,
                                straddle_q_tile,
                                straddle_jump_tiles);
                        } else {
                            stamp_masked_suffix(
                                span,
                                q_row,
                                slot_base,
                                k_tiles_in_unit,
                                chunk_start_tiles,
                                straddle_q_tile,
                                straddle_jump_tiles);
                        }
                    }
                    acc.push_back(unit_strip);
                }

                // PHASE 3 -- emit this plane's output. block_size==0: untilize the QC strips in one
                // pack_untilize bracket. block-pool: row-max over the masked unit, each block
                // folded to one col-0 tile (writer reads col 0). Future keys are -inf so straddling/future
                // blocks pool correctly.
                if constexpr (block_pool) {
                    row_block_maxima<cb_acc_strip, cb_scaler, cb_out_strip, block_tiles>();
                    acc.pop_front(unit_strip);
                } else {
#ifdef INDEXER_SCORE_QK_T
                    {
                        IZ_SCOPE(Bmax);
                        transpose_unit_to_bf16<unit_strip>();  // IL.1: S^T -> bf16 [q, k] tiles (pops the acc)
                    }
                    // IL.1: the maxima and the untilize read the bf16 [q, k] tiles (the written scores: exact maxima,
                    // DS41-389)
                    constexpr uint32_t cb_scores = cb_qkt;
#else
                    constexpr uint32_t cb_scores = cb_acc_strip;
#endif
#ifdef INDEXER_SCORE_BMAX_COMPUTE
                    {
                        IZ_SCOPE(Bmax);
                        block_max_rows<unit_strip>();  // PB.FBM: the block maxes first (the writer reads them per
                                                       // strip)
                    }
#endif
                    if constexpr (block_max_out) {
                        if (kv_len_tiles >= block_max_from_tiles) {
                            IZ_SCOPE(Bmax);
                            reconfig_data_format(cb_scores, cb_scaler);
                            pack_reconfig_data_format(cb_block_max);
                            pooled_block_maxima<cb_scores, cb_scaler, cb_block_max>();
                        }
                    }
                    IZ_SCOPE(Until);
                    compute_kernel_lib::untilize<k_tiles_per_unit, cb_scores, cb_out_strip>(q_tiles_per_unit);
                }
            }

            k.pop_front(k_chunk_tiles);
        }
        // Group's units are done: release its resident q/w block. The reader always pushes the group; when every
        // unit is kv-empty, no compute path dereferences q/w, so pop_front returns that credit without a wait.
        CircularBuffer(cb_w).pop_front(w_group_tiles);  // gates waited in the mul/scale phase
        if constexpr (!stream_heads) {
            q.pop_front(q_group_tiles);
        }
    }
#ifdef IZ_ON
    iz::sums[iz::Loop] = iz::clk() - iz_loop_t0;
    IZ_EMIT_ONE(MmCfg);
    IZ_EMIT_ONE(Mm);
    IZ_EMIT_ONE(Relu);
    IZ_EMIT_ONE(MulCfg);
    IZ_EMIT_ONE(Mul);
    IZ_EMIT_ONE(Mask);
    IZ_EMIT_ONE(Bmax);
    IZ_EMIT_ONE(Until);
    IZ_EMIT_ONE(KWait);
    IZ_EMIT_ONE(QWait);
    IZ_EMIT_ONE(Loop);
    IZ_EMIT_ONE(Units);
#endif
}
