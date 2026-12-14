// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Streaming SDPA compute helpers shared by compute_streaming.hpp and sparse_ring_streaming.hpp.
// Depends on primitives from compute_common.hpp (must be included first). The includer must also define
// should_use_blocked_pack_width(uint32_t) before including this header: each op sets its own blocked-pack threshold.

#pragma once

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "api/compute/experimental/matmul_custom.h"
#ifdef T1874_PV_ONES_CB

// t1874 PV hook v3: the merge and the last step keep the production mul_tiles_bcast_cols, with the op's ones column
// (bf16 1.0 in column 0 of every row, written once by the writer's generate_bcast_col_scalar) as the factor in place
// of exp(max diff) and of 1 / sum. The ring joint kernel names that CB before it includes this header.
#ifndef T1874_PV_ONES_CB
#error "t1874 PV hook: this tree builds the ring joint SDPA kernel only"
#endif
#endif /* T1874_PV_ONES_CB */
#include "api/compute/experimental/sdpa_sub_custom.h"
#endif
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef SDPA_CARRIED_STATS_FP32
#ifndef ARCH_BLACKHOLE
#error "SDPA_CARRIED_STATS_FP32 (diagnostic carried_stats_fp32) is implemented for Blackhole only"
#endif
#include <type_traits>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#endif

// SDPA_MATMUL_FIDELITY overrides the fidelity of the QK^T and softmax @ V matmuls. A LoFi replay image is
// specific to the matmul's shape, so each PV setup re-records it instead of reusing the last one whenever a LoFi
// image can be live: a LoFi override, or a LoFi compute config, whose normalize_row records a LoFi image between
// two PV setups. HiFi levels all record the same image, so HiFi over HiFi can reuse it.
#ifdef SDPA_MATMUL_FIDELITY
constexpr bool sdpa_matmul_fidelity_set = true;
constexpr MathFidelity sdpa_matmul_fidelity = static_cast<MathFidelity>(SDPA_MATMUL_FIDELITY);
#else
constexpr bool sdpa_matmul_fidelity_set = false;
constexpr MathFidelity sdpa_matmul_fidelity = MathFidelity::LoFi;
#endif
// The compute config's fidelity as seen by every TRISC (MATH_FIDELITY exists only on math and pack).
#ifdef SDPA_COMPUTE_LOFI
constexpr bool sdpa_compute_lofi = true;
#else
constexpr bool sdpa_compute_lofi = false;
#endif

ALWI void sdpa_mm_init(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    if constexpr (sdpa_matmul_fidelity_set) {
        mm_no_mop_init_short_fidelity<sdpa_matmul_fidelity>(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        mm_no_mop_init_short(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    }
}

ALWI void sdpa_mm_reinit(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    if constexpr (sdpa_matmul_fidelity_set) {
        mm_no_mop_reinit_short_fidelity<sdpa_matmul_fidelity>(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        mm_no_mop_reinit_short(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    }
}

ALWI void sdpa_pv_mm_setup(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    if constexpr ((sdpa_matmul_fidelity_set && sdpa_matmul_fidelity == MathFidelity::LoFi) || sdpa_compute_lofi) {
        sdpa_mm_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        sdpa_mm_reinit(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    }
}

ALWI void sdpa_matmul_block_no_mop(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_index,
    uint32_t in1_index,
    uint32_t idst,
    bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    if constexpr (sdpa_matmul_fidelity_set) {
        matmul_block_no_mop_fidelity<sdpa_matmul_fidelity>(
            in0_cb, in1_cb, in0_index, in1_index, idst, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        matmul_block_no_mop(in0_cb, in1_cb, in0_index, in1_index, idst, transpose, ct_dim, rt_dim, kt_dim);
    }
}

// Template-driven profiling: MaybeDeviceZoneScopedN(ENABLED, name)
// When ENABLED=true: RAII profileScope writes timestamps (same as DeviceZoneScopedN)
// When ENABLED=false: empty struct, zero overhead (compiler eliminates entirely)
#if defined(PROFILE_STREAMING)
// Not supported by the streaming profiler: these template-gated zones use the DRAM profiler's hash ids.
#define MaybeDeviceZoneScopedN(ENABLED, name)
#elif defined(PROFILE_KERNEL)
template <bool Enabled, uint32_t timer_id>
struct MaybeProfileScope {
    inline __attribute__((always_inline)) MaybeProfileScope() {}
    inline __attribute__((always_inline)) ~MaybeProfileScope() {}
};
template <uint32_t timer_id>
struct MaybeProfileScope<true, timer_id> : kernel_profiler::profileScope<timer_id> {};

#define MaybeDeviceZoneScopedN(ENABLED, name)                                  \
    DO_PRAGMA(message(PROFILER_MSG_NAME(name)));                               \
    auto constexpr hash = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(name)); \
    MaybeProfileScope<ENABLED, hash> zone;
#else
#define MaybeDeviceZoneScopedN(ENABLED, name)
#endif

// --- Outlined out-of-order pack (code-size) ---
// pack_tile<true>() (absolute-address pack) inlines the full
// llk_pack -> program_packer_destination GPR->FLOP address-programming sequence at every
// call site. That inlined sequence is the single largest contributor to the PACK-thread
// (TRISC2) text and overflows the TENSIX kernel-config buffer under watcher on Wormhole.
// Outlining to one noinline copy trades a jal/ret per pack for a large code-size reduction.
//
// The jal/ret is NOT free on the hot inner loop. Empirically (wan2_2 BH perf check), the
// softmax-exp pack in sub_exp_block_bcast_cols is the only perf-critical site: outlining it
// alone caused the full regression (~70% -> ~66% math util), and re-inlining only it fully
// recovers perf. So we keep that one site inlined via pack_tile<true>() directly and outline
// everything else (output/SV drain, salad correction/sum, mask L1-accumulate) through this
// wrapper. That keeps almost all of the Wormhole code-size win (only the exp pack's ~few
// static copies return) with no measurable BH perf cost. On MATH/UNPACK threads pack_tile is
// a no-op, so the outlined wrapper collapses to an empty inline function (zero overhead).
#ifdef TRISC_PACK
__attribute__((noinline, noclone)) static void sdpa_pack_tile_ooo(uint32_t dst, uint32_t cb, uint32_t idx) {
    llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(dst, cb, idx);
}
#else
ALWI void sdpa_pack_tile_ooo(uint32_t, uint32_t, uint32_t) {}
#endif

#ifdef SDPA_CARRIED_STATS_FP32
// Diagnostic carried_stats_fp32: the carried sum CBs are Float32 while fp32_dest_acc_en is off at compile time, so
// the host table gives Float16_b as the packer source of every CB. Inside the run-time enable_fp32_dest_acc()
// bracket DEST is 32 bit and the packer is told so here: Float32 source, the CB's own destination format.
// Like every packer reconfig this clears L1 accumulation; the caller sets it again.
#ifdef TRISC_PACK
inline void sdpa_pack_fp32_src_impl(uint32_t cb) {
    const uint32_t id = get_output_id(cb);
    using fmt_t = std::remove_cv_t<std::remove_reference_t<decltype(pack_src_format[0])>>;
    _llk_pack_reconfig_data_format_<true>(
        static_cast<fmt_t>(DataFormat::Float32),
        pack_dst_format[id],
        get_local_cb_interface(id).fifo_page_size,
        get_output_tile_c_dim(id),
        get_output_num_faces(id),
        false);
}
#endif
ALWI void sdpa_pack_fp32_src(uint32_t cb) { PACK((sdpa_pack_fp32_src_impl(cb))); }
#endif

static __attribute__((noinline, noclone)) void sdpa_cb_pop_front_out_of_line(uint32_t cb_id, uint32_t num_tiles) {
    CircularBuffer(cb_id).pop_front(num_tiles);
}

/**
 * Push tiles to make them visible for UNPACK reads, but rewind wr_ptr so
 * subsequent pack_tile<true> offsets remain relative to a stable base.
 * This eliminates the need for separate row buffers.
 */
ALWI void cb_push_back_hold_wr_ptr(uint32_t cb_id, uint32_t num_tiles) {
    CircularBuffer(cb_id).push_back(num_tiles);
    PACK(({
        auto& intf = get_local_cb_interface(cb_id);
        intf.fifo_wr_ptr -= num_tiles * intf.fifo_page_size;
        uint32_t fifo_start = intf.fifo_limit - intf.fifo_size;
        if (intf.fifo_wr_ptr < fifo_start) {
            intf.fifo_wr_ptr += intf.fifo_size;
        }
    }));
}

// Sentinel for "no CB" — beyond the valid 0-31 range.
constexpr uint32_t INVALID_CB = 32;

template <uint32_t old_cb, uint32_t new_cb>
ALWI void sdpa_maybe_pack_reconfig_data_format() {
#ifdef TRISC_PACK
    if constexpr (pack_dst_format[old_cb] != pack_dst_format[new_cb]) {
        pack_reconfig_data_format(old_cb, new_cb);
    }
#endif
}

template <uint32_t old_cb, uint32_t new_cb>
constexpr bool sdpa_unpack_format_changed() {
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    return unpack_src_format[old_cb] != unpack_src_format[new_cb] ||
           unpack_dst_format[old_cb] != unpack_dst_format[new_cb] ||
           unpack_tile_face_r_dim[old_cb] != unpack_tile_face_r_dim[new_cb] ||
           unpack_tile_num_faces[old_cb] != unpack_tile_num_faces[new_cb];
#else
    return false;
#endif
}

template <uint32_t srca_old_cb, uint32_t srca_new_cb, uint32_t srcb_old_cb, uint32_t srcb_new_cb>
ALWI void sdpa_maybe_reconfig_data_format() {
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    if constexpr (
        sdpa_unpack_format_changed<srca_old_cb, srca_new_cb>() ||
        sdpa_unpack_format_changed<srcb_old_cb, srcb_new_cb>()) {
        reconfig_data_format(srca_old_cb, srca_new_cb, srcb_old_cb, srcb_new_cb);
    }
#endif
}

// Keep this out-of-line even on BH: repeated pack-width configuration sites
// inflate SDPA streaming code size more than this call costs in measured cases.
static __attribute__((noinline, noclone)) void configure_pack_width(uint32_t cb, uint32_t pack_width) {
    // Pure MOP refresh: addrmod and packer strides are already configured from
    // the initial pack init, and changing pack_width only requires re-issuing
    // the MOP. Skipping the packer-strides reconfig saves a THCON stall per
    // call on the SDPA streaming hot path.
    PACK((llk_pack_init<
          ckernel::PackMode::Default,
          false /* zero_output */,
          true /* skip_addrmod_config */,
          true /* skip_packer_strides */>(cb, pack_width)));
}

ALWI void configure_single_tile_pack(uint32_t cb) { configure_pack_width(cb, 1); }

ALWI bool configure_row_pack_width(uint32_t cb, uint32_t pack_width) {
    const bool use_blocked_pack_width = should_use_blocked_pack_width(pack_width);
    configure_pack_width(cb, use_blocked_pack_width ? pack_width : 1);
    return use_blocked_pack_width;
}

// kPackDoneMax: PACK_DONE's counter capacity. A post at the maximum is lost, so callers size it to the most tokens
// they keep outstanding.
template <uint32_t kPackDoneMax = 2>
ALWI void init_sdpa_streaming_semaphores() {
    static_assert(kPackDoneMax >= 1 && kPackDoneMax <= 15, "SEMINIT's max value is a 4-bit field");
    // reduce_trigger runs the QK row-max reduce as a split MOP gated by a PACK->UNPACK handshake on
    // two T6 tokens (firmware inits neither). FPU_SFPU, posted after pack + mask + push, gates run()#2
    // (and run()#1 on the non-overlap path). UNPACK_MATH_DONE (the first-half token) is borrowed (unused elsewhere
    // in SDPA): PACK posts it early, once the first half is committed, to gate run()#1 on the overlap
    // path so it overlaps the second-half pack.
    PACK((t6_semaphore_init(semaphore::FPU_SFPU, 0, 1)));
    PACK((t6_semaphore_init(semaphore::UNPACK_MATH_DONE, 0, 1)));
    // PACK_DONE carries pack->unpack "in-place row committed" tokens. The pipelined in-place V drain
    // keeps up to two outstanding (column blocks kt and kt+1); every other streaming user posts and takes one.
    PACK((t6_semaphore_init(semaphore::PACK_DONE, 0, kPackDoneMax)));
}

#if defined(TRISC_MATH) && defined(ARCH_WORMHOLE)
ALWI void recip_tile_first_column_wh_idst0_direct() {
    // WH SDPA normalize always operates on DST tile 0. The generic unary-SFPU
    // launcher around recip_tile_first_column() records a larger replay program
    // than this path needs. Keep the first-column reciprocal math identical,
    // but inline only the VectorMode::C traversal so the replay stays within
    // the SFPU replay slots and does not overwrite the no-mop matmul region.
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    math::set_addr_mod_base();

#pragma GCC unroll 0
    for (int face = 0; face < 2; face++) {
        ckernel::sfpu::calculate_recip_first_column<DST_ACCUM_MODE>();
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
    }

    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    math::clear_addr_mod_base();
}
#endif

// Raw pack: caller must have already called configure_row_pack_width(out_cb, pack_width).
// Use this in tight loops after configuring once at the loop boundary.
ALWI void pack_contiguous_rows_nocfg(
    uint32_t out_cb,
    uint32_t row_base,
    uint32_t row_count,
    uint32_t row_stride,
    uint32_t col_base,
    uint32_t pack_width) {
    uint32_t dst_index = 0;
    const bool use_blocked_pack_width = should_use_blocked_pack_width(pack_width);
    for (uint32_t row = 0; row < row_count; ++row) {
        uint32_t out_tile_index = (row_base + row) * row_stride + col_base;
        if (use_blocked_pack_width) {
            sdpa_pack_tile_ooo(dst_index, out_cb, out_tile_index);
            dst_index += pack_width;
        } else {
            for (uint32_t col = 0; col < pack_width; ++col) {
                sdpa_pack_tile_ooo(dst_index++, out_cb, out_tile_index + col);
            }
        }
    }
}

// Safe pack: configures MOP then packs. Use for one-off calls or first-in-group.
ALWI void pack_contiguous_rows(
    uint32_t out_cb,
    uint32_t row_base,
    uint32_t row_count,
    uint32_t row_stride,
    uint32_t col_base,
    uint32_t pack_width) {
    configure_row_pack_width(out_cb, pack_width);
    pack_contiguous_rows_nocfg(out_cb, row_base, row_count, row_stride, col_base, pack_width);
}

/**
 * Fused SALAD correction: output correction + sum correction in one init cycle.
 * Folds the sum correction tile(s) into the output correction's last DEST batch
 * when there's room, or appends a minimal extra batch otherwise.
 * Eliminates the separate init + acquire/release overhead for sum correction.
 *
 * ob_q_subblock controls read offset for out_in_cb and bcast_cb (0 when popped row-by-row).
 * sum_q_subblock controls read offset for sum_in_cb (cumulative when not popped per-row).
 */
template <uint32_t sbh_t, uint32_t sbw_t, uint32_t dst_size>
void salad_correct_fused(
    uint32_t out_in_cb,
    uint32_t sum_in_cb,
    uint32_t bcast_cb,
    uint32_t out_out_cb,
    uint32_t sum_out_cb,
    uint32_t ob_q_subblock,
    uint32_t sum_q_subblock,
    uint32_t write_q_subblock) {
    constexpr uint32_t tiles_per_row = sbh_t;
    constexpr uint32_t tiles_per_column = sbw_t;
    constexpr uint32_t col_batch = (dst_size / sbh_t < sbw_t) ? dst_size / sbh_t : sbw_t;
    constexpr uint32_t last_out_cols = (sbw_t % col_batch == 0) ? col_batch : (sbw_t % col_batch);
#ifdef SDPA_CARRIED_STATS_FP32
    // The carried sum is Float32: it never joins a bf16 output batch, it is corrected below in the fp32 DEST bracket.
    constexpr bool can_fuse_last = false;
#else
#ifndef T1874_PV_ONES_CB
    constexpr bool can_fuse_last = (last_out_cols * sbh_t + sbh_t <= dst_size);
#else /* T1874_PV_ONES_CB */
    // t1874 PV hook: the carried sum is never updated.
    constexpr bool can_fuse_last = false && (last_out_cols * sbh_t + sbh_t <= dst_size);
#endif /* T1874_PV_ONES_CB */
#endif

    // out_in_cb and bcast_cb may be popped row-by-row (ob_q_subblock=0) while
    // sum_in_cb retains cumulative indexing (sum_q_subblock=salad_row).
    const uint32_t ob_row_base = ob_q_subblock * tiles_per_row;
    const uint32_t sum_row_base = sum_q_subblock * tiles_per_row;
    const uint32_t write_row_base = write_q_subblock * tiles_per_row;

#ifndef T1874_PV_ONES_CB
    mul_bcast_cols_init(out_in_cb, bcast_cb);
#else /* T1874_PV_ONES_CB */
    // t1874 PV hook v3: previous out times the ones column (factor exactly 1.0), same LLK as production; the caller's
    // L1 accumulation adds it to out_out_cb.
    CircularBuffer(T1874_PV_ONES_CB).wait_front(1);
    mul_bcast_cols_init(out_in_cb, T1874_PV_ONES_CB);
#endif /* T1874_PV_ONES_CB */

    CircularBuffer(out_in_cb).wait_front((ob_q_subblock + 1) * tiles_per_row * tiles_per_column);
    CircularBuffer(sum_in_cb).wait_front((sum_q_subblock + 1) * tiles_per_row);
    CircularBuffer(bcast_cb).wait_front((ob_q_subblock + 1) * tiles_per_row);

    constexpr uint32_t last_batch_rem = tiles_per_column % col_batch;
    for (uint32_t col_base = 0; col_base < tiles_per_column; col_base += col_batch) {
        const uint32_t cur_cols =
            (col_base + col_batch <= tiles_per_column) ? col_batch : (last_batch_rem > 0 ? last_batch_rem : col_batch);
        const bool is_last_out_batch = (col_base + cur_cols >= tiles_per_column);
        const bool fuse_sum_here = can_fuse_last && is_last_out_batch;

        tile_regs_acquire();
        uint32_t dst_index = 0;
        for (uint32_t i = 0; i < tiles_per_row; i++) {
            for (uint32_t j = 0; j < cur_cols; j++) {
                uint32_t in0_tile_index = (ob_row_base + i) * tiles_per_column + col_base + j;
#ifndef T1874_PV_ONES_CB
                mul_tiles_bcast_cols(out_in_cb, bcast_cb, in0_tile_index, ob_row_base + i, dst_index++);
#else /* T1874_PV_ONES_CB */
                mul_tiles_bcast_cols(out_in_cb, T1874_PV_ONES_CB, in0_tile_index, 0, dst_index++);  // t1874 PV hook v3
#endif /* T1874_PV_ONES_CB */
            }
        }
        if (fuse_sum_here) {
            for (uint32_t i = 0; i < tiles_per_row; i++) {
                mul_tiles_bcast_cols(sum_in_cb, bcast_cb, sum_row_base + i, ob_row_base + i, dst_index++);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_contiguous_rows(out_out_cb, write_row_base, tiles_per_row, tiles_per_column, col_base, cur_cols);
        dst_index = tiles_per_row * cur_cols;
        if (fuse_sum_here) {
            configure_single_tile_pack(sum_out_cb);
            for (uint32_t i = 0; i < tiles_per_row; i++) {
                sdpa_pack_tile_ooo(dst_index++, sum_out_cb, write_row_base + i);
            }
        }
        tile_regs_release();
    }

#if defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 1
    // Storage only: the bf16 sequence (16-bit DEST, FPU multiply, L1 accumulation); the Float32 sum pages change
    // only the unpacker source format and the packer destination format.
    reconfig_data_format_srca<false>(sum_in_cb);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tiles_per_row; i++) {
        mul_tiles_bcast_cols(sum_in_cb, bcast_cb, sum_row_base + i, ob_row_base + i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    configure_single_tile_pack(sum_out_cb);
    pack_reconfig_data_format<false, false>(sum_out_cb);
    pack_reconfig_l1_acc(1);
    for (uint32_t i = 0; i < tiles_per_row; i++) {
        sdpa_pack_tile_ooo(i, sum_out_cb, write_row_base + i);
    }
    tile_regs_release();
    // Back to the formats of the output tiles, L1 accumulation still on (the caller turns it off).
    reconfig_data_format_srca<false>(out_in_cb);
    pack_reconfig_data_format<false, false>(out_out_cb);
    pack_reconfig_l1_acc(1);
#elif defined(SDPA_CARRIED_STATS_FP32)
    // Sum correction with a 32-bit DEST, one tile per DEST section:
    // DST[0] = Float32 sum tile (unpacked straight to DEST), DST[1] = column broadcast of the bf16 factor,
    // DST[0] *= DST[1] on the SFPU, then a Float32-source pack with L1 accumulation onto sum_out_cb.
    enable_fp32_dest_acc();
    configure_single_tile_pack(sum_out_cb);
    sdpa_pack_fp32_src(sum_out_cb);
    pack_reconfig_l1_acc(1);
    for (uint32_t i = 0; i < tiles_per_row; i++) {
        tile_regs_acquire();
        copy_init<true>(sum_in_cb);
        reconfig_data_format_srca<true>(sum_in_cb);
        copy_tile<true>(sum_in_cb, sum_row_base + i, 0);
        // srcA back to the bf16 operand format before the FPU broadcast (the factor itself comes in on srcB).
        reconfig_data_format_srca<true>(out_in_cb);
        unary_bcast_init<BroadcastType::COL, true>(bcast_cb);
        unary_bcast<BroadcastType::COL, true>(bcast_cb, ob_row_base + i, 1);
        mul_binary_tile_init();
        mul_binary_tile<true>(0, 1, 0);
        tile_regs_commit<true>();
        tile_regs_wait();
        pack_tile<true, true>(0, sum_out_cb, write_row_base + i);
        tile_regs_release<true>();
    }
    disable_fp32_dest_acc();
    // Back to the state the bf16 path leaves: bf16 packer formats with L1 accumulation on (the caller turns it
    // off) and the mul_bcast_cols unpack/math setup. srcA is already back to bf16 (last loop iteration).
    pack_reconfig_data_format<false, false>(out_out_cb);
    pack_reconfig_l1_acc(1);
    mul_bcast_cols_init(out_in_cb, bcast_cb);
#else
#ifndef T1874_PV_ONES_CB
    if constexpr (!can_fuse_last) {
#else /* T1874_PV_ONES_CB */
    if constexpr (false && !can_fuse_last) {  // t1874 PV hook: no sum correction
#endif /* T1874_PV_ONES_CB */
        tile_regs_acquire();
        for (uint32_t i = 0; i < tiles_per_row; i++) {
            mul_tiles_bcast_cols(sum_in_cb, bcast_cb, sum_row_base + i, ob_row_base + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        configure_single_tile_pack(sum_out_cb);
        for (uint32_t i = 0; i < tiles_per_row; i++) {
            sdpa_pack_tile_ooo(i, sum_out_cb, write_row_base + i);
        }
        tile_regs_release();
    }
#endif
#ifdef T1874_PV_ONES_CB
    // t1874 PV hook: same exit pack state as the unpatched body (single-tile MOP).
    configure_single_tile_pack(sum_out_cb);
#endif /* T1874_PV_ONES_CB */
}

/**
 * L1-accumulate a contiguous run of `count` mask tiles (mask_cb[mask_base + i]) onto the matching
 * contiguous out positions (out_cb[out_base + i]). Tiles are processed in DEST_AUTO_LIMIT-sized
 * batches so the tile_regs acquire/release overhead is paid once per batch, not once per tile.
 * Caller brackets with begin/end_mask_l1_accumulate (sets up the copy + L1-accumulate pack state).
 */
static inline void l1_acc_tile_run(
    uint32_t mask_cb, uint32_t mask_base, uint32_t out_cb, uint32_t out_base, uint32_t count) {
    constexpr uint32_t kBatch = compute_kernel_lib::DEST_AUTO_LIMIT;
    for (uint32_t i = 0; i < count; i += kBatch) {
        const uint32_t batch = (count - i) < kBatch ? (count - i) : kBatch;
        tile_regs_acquire();
        for (uint32_t j = 0; j < batch; j++) {
            copy_tile(mask_cb, mask_base + i + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < batch; j++) {
            pack_tile<true>(j, out_cb, out_base + i + j);
        }
        tile_regs_release();
    }
}

/**
 * Open a single-tile L1-accumulate pack onto cb_qkt_im for a mask stamp/apply. MOP is configured
 * for actual_sbw tiles (blocked matmul), so reconfigure pack state for 1 tile per pack and enable
 * L1 accumulation. Close with end_mask_l1_accumulate.
 *
 * reconfig_dt: when true, reconfigure the unpacker srcA data format (fp16 from Q@KT) to the mask
 * format so block-float (bfp8/bfp4) masks are not mis-decoded as fp16; no-op when formats match.
 * The dense provided-mask path needs this; the lightweight palette is always fp16 and does not.
 */
template <bool reconfig_dt>
static inline void begin_mask_l1_accumulate(uint32_t cb_qkt_im, uint32_t cb_mask_in) {
    configure_single_tile_pack(cb_qkt_im);
    if constexpr (reconfig_dt) {
        reconfig_data_format_srca(cb_qkt_im, cb_mask_in);
        copy_init(cb_mask_in);
    } else {
        copy_init(cb_mask_in);
    }
    PACK((llk_pack_reconfig_l1_acc(1)));
}

static inline void end_mask_l1_accumulate() { PACK((llk_pack_reconfig_l1_acc(0))); }

/**
 * Per-row streaming normalization: matmul_reduce + recip-in-DST + mul_bcast_cols.
 * Consumes (pops) sum and output tiles, writes normalized output.
 * scratch_cb is a 1-tile CB reused for the reciprocal intermediate.
 */
template <
    bool profiling_enabled,
    uint32_t head_dim_t_,
    uint32_t dst_size,
    uint32_t col_identity_cb,
    uint32_t scratch_cb,
    uint32_t normalized_out_cb,
    uint32_t scale_fp32 = 0,
    bool use_attention_sink = false,
    uint32_t cb_attention_sink = INVALID_CB,
    bool sink_per_row = false>
static __attribute__((noinline, noclone)) void normalize_row_streaming(
    uint32_t cur_sum_cb,
    uint32_t cur_out_cb,
    uint32_t sbh,
    [[maybe_unused]] uint32_t cur_max_cb_rt = 0,
    [[maybe_unused]] uint32_t sink_row_offset = 0) {
    // Dense SDPA supplies one scalar tile; sparse SDPA supplies a first-column vector of head
    // scalars per tile row. Fold exp((sink - max)*scale) into the col-reduced denominator (DST[0]).
    if constexpr (use_attention_sink) {
        CircularBuffer(cb_attention_sink).wait_front(sink_per_row ? sink_row_offset + sbh : 1);
        CircularBuffer(cur_max_cb_rt).wait_front(sink_row_offset + sbh);
    }
#ifdef SDPA_CARRIED_STATS_FP32
    static_assert(!use_attention_sink, "SDPA_CARRIED_STATS_FP32 does not support the attention sink");
#endif
    configure_single_tile_pack(scratch_cb);
    for (uint32_t s = 0; s < sbh; s++) {
        // 1+2. Fused matmul_reduce + recip: sum × col_identity → recip → 1/sum in scratch
        {
            MaybeDeviceZoneScopedN(profiling_enabled, "NORM_MATMUL_RECIP");
#if defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 3
            // The Float32 sum is reduced and inverted with a 32-bit DEST: unpack the tile straight to DST[0], SFPU
            // row sum (result in column 0), SFPU reciprocal of the first columns. The pack to the bf16 scratch_cb
            // with a Float32 packer source is the only fp32 -> bf16 conversion of the denominator.
            sdpa_maybe_reconfig_data_format<normalized_out_cb, col_identity_cb, normalized_out_cb, scratch_cb>();
            sdpa_maybe_pack_reconfig_data_format<normalized_out_cb, scratch_cb>();

            CircularBuffer(cur_sum_cb).wait_front(1);

            CircularBuffer(scratch_cb).reserve_back(1);
            enable_fp32_dest_acc();
            sdpa_pack_fp32_src(scratch_cb);
            pack_reconfig_l1_acc(0);
            tile_regs_acquire();
            copy_init<true>(cur_sum_cb);
            reconfig_data_format_srca<true>(cur_sum_cb);
            copy_tile<true>(cur_sum_cb, 0, 0);
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32, true>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW, true>(0);
            recip_tile_init<ReciprocalDestAcc::FP32>();
            recip_tile<ReciprocalDestAcc::FP32>(0 /*dst_index*/, VectorMode::C);
            tile_regs_commit<true>();

            tile_regs_wait();
            pack_tile<true, true>(0, scratch_cb, 0);
            tile_regs_release<true>();
            disable_fp32_dest_acc();
            // Back to the bf16 state the batches below assume: packer formats of scratch_cb with L1 accumulation
            // off, and srcA in the format of the output tiles.
            pack_reconfig_data_format<false, false>(scratch_cb);
            pack_reconfig_l1_acc(0);
            reconfig_data_format_srca<false>(cur_out_cb);
#else
#if defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 2
            // The Float32 sum goes to the bf16 scratch_cb once, through a 32-bit DEST and a Float32 packer source: the
            // only fp32 -> bf16 conversion of the denominator. The reduction and reciprocal below read that copy.
            CircularBuffer(cur_sum_cb).wait_front(1);
            CircularBuffer(scratch_cb).reserve_back(1);
            enable_fp32_dest_acc();
            sdpa_pack_fp32_src(scratch_cb);
            pack_reconfig_l1_acc(0);
            tile_regs_acquire();
            copy_init<true>(cur_sum_cb);
            reconfig_data_format_srca<true>(cur_sum_cb);
            copy_tile<true>(cur_sum_cb, 0, 0);
            tile_regs_commit<true>();
            tile_regs_wait();
            pack_tile<true, true>(0, scratch_cb, 0);
            tile_regs_release<true>();
            disable_fp32_dest_acc();
            pack_reconfig_data_format<false, false>(scratch_cb);
            pack_reconfig_l1_acc(0);
            CircularBuffer(scratch_cb).push_back(1);
            CircularBuffer(scratch_cb).wait_front(1);
            constexpr uint32_t reduce_in_cb = scratch_cb;
#else
            const uint32_t reduce_in_cb = cur_sum_cb;
#endif
            constexpr uint32_t N = 1;
            matmul_block_init(reduce_in_cb, col_identity_cb, 0, N, 1, N);
            sdpa_maybe_reconfig_data_format<normalized_out_cb, col_identity_cb, normalized_out_cb, scratch_cb>();
#if defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 2
            // The copy above left srcA on the Float32 sum.
            reconfig_data_format_srca<false>(col_identity_cb);
#elif defined(SDPA_CARRIED_STATS_FP32)
            // Storage only: the Float32 sum page comes in on srcB.
            reconfig_data_format_srcb<false>(cur_sum_cb);
#endif
            // Pack format follows scratch_cb for the reciprocal intermediate. The old/new form folds away
            // when scratch and normalized output formats match, and reconfigures after rows that packed output.
            sdpa_maybe_pack_reconfig_data_format<normalized_out_cb, scratch_cb>();

            CircularBuffer(col_identity_cb).wait_front(N);
            CircularBuffer(cur_sum_cb).wait_front(1);

#if !(defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 2)
            CircularBuffer(scratch_cb).reserve_back(1);
#endif
            tile_regs_acquire();
            matmul_block(reduce_in_cb, col_identity_cb, 0, 0, 0, 0, N, 1, N);
            if constexpr (use_attention_sink) {
                // DST[1] = exp((sink[s] - max[row_offset+s]) * scale); DST[0] += DST[1].
                // max - sink with a negated scale is equivalent and avoids expanding the sink
                // scalar to a first-column vector for every Q tile.
                // The sink can have its own format (e.g. bfloat8_b): unpack from max/sink, then restore
                // the matmul formats that the next row's folded reconfig assumes. scratch_cb stands in
                // for cur_max: every caller allocates both in the intermediate format.
                sdpa_maybe_reconfig_data_format<col_identity_cb, scratch_cb, scratch_cb, cb_attention_sink>();
                if constexpr (sink_per_row) {
                    // Sparse SDPA packs different heads in each row; both inputs hold a first-column vector.
                    sub_init(cur_max_cb_rt, cb_attention_sink);
                    sub_tiles(cur_max_cb_rt, cb_attention_sink, sink_row_offset + s, sink_row_offset + s, 1);
                } else {
                    sub_bcast_scalar_init(cur_max_cb_rt, cb_attention_sink);
                    sub_tiles_bcast_scalar(cur_max_cb_rt, cb_attention_sink, sink_row_offset + s, 0, 1);
                }
                sdpa_maybe_reconfig_data_format<scratch_cb, col_identity_cb, cb_attention_sink, scratch_cb>();
                // The custom first-column exp needs generic unary SFPU addrmod state, but not the
                // Blackhole approximate exp_init macro/replay setup used by exp_tile<true>.
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::exponential, DST_ACCUM_MODE>()));
                constexpr uint16_t scale_bf16 = scale_fp32 >> 16;
                constexpr uint16_t negated_scale_bf16 = scale_bf16 ^ 0x8000;
                MATH((exp_tile_first_column<EXP_APPROX_MODE, negated_scale_bf16>(1)));
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
#ifdef ARCH_BLACKHOLE
            recip_tile_init();
            MATH((recip_tile(0 /*dst_index*/, VectorMode::C)));
#else
            recip_tile_init();
            MATH((recip_tile_first_column_wh_idst0_direct()));
#endif
            tile_regs_commit();

            tile_regs_wait();
#if defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 2
            // The reduction has read the bf16 copy of the sum: its page takes the reciprocal.
            CircularBuffer(scratch_cb).pop_front(1);
            CircularBuffer(scratch_cb).reserve_back(1);
#endif
            pack_tile(0, scratch_cb);
            tile_regs_release();
#if defined(SDPA_CARRIED_STATS_FP32) && SDPA_CARRIED_STATS_FP32 == 1
            reconfig_data_format_srcb<false>(scratch_cb);
#endif
#endif
            CircularBuffer(scratch_cb).push_back(1);

            CircularBuffer(cur_sum_cb).pop_front(1);
        }

        // 3. Normalize: multiply output tiles by bcast_cols(1/sum)
        // Process in batches of up to dst_size tiles (DST capacity).
        {
            MaybeDeviceZoneScopedN(profiling_enabled, "NORM_MUL_BCAST");
            constexpr uint32_t batch = (head_dim_t_ < dst_size) ? head_dim_t_ : dst_size;
#ifndef T1874_PV_ONES_CB
            mul_bcast_cols_init(cur_out_cb, scratch_cb);
#else /* T1874_PV_ONES_CB */
            mul_bcast_cols_init(cur_out_cb, col_identity_cb);  // t1874 PV hook v3: times the ones column, not 1 / sum
#endif /* T1874_PV_ONES_CB */
            // Pack output to normalized_out_cb; old/new skips when it has the same format as scratch.
            sdpa_maybe_pack_reconfig_data_format<scratch_cb, normalized_out_cb>();
            CircularBuffer(cur_out_cb).wait_front(head_dim_t_);
            CircularBuffer(scratch_cb).wait_front(1);

            CircularBuffer(normalized_out_cb).reserve_back(head_dim_t_);
            for (uint32_t base = 0; base < head_dim_t_; base += batch) {
                constexpr uint32_t last_batch = head_dim_t_ % batch;
                const uint32_t cur_batch = (base + batch <= head_dim_t_) ? batch : last_batch;
                tile_regs_acquire();
                for (uint32_t j = 0; j < cur_batch; ++j) {
#ifndef T1874_PV_ONES_CB
                    mul_tiles_bcast_cols(cur_out_cb, scratch_cb, base + j, 0, j);
#else /* T1874_PV_ONES_CB */
                    mul_tiles_bcast_cols(cur_out_cb, col_identity_cb, base + j, 0, j);  // t1874 PV hook v3
#endif /* T1874_PV_ONES_CB */
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < cur_batch; ++j) {
                    pack_tile(j, normalized_out_cb);
                }
                tile_regs_release();
            }
            CircularBuffer(normalized_out_cb).push_back(head_dim_t_);

            CircularBuffer(scratch_cb).pop_front(1);
            CircularBuffer(cur_out_cb).pop_front(head_dim_t_);
        }
    }
    // Restore pack format to scratch_cb (im_df = Float16_b) so that subsequent ops
    // (e.g. salad_correct_fused on the next K-chunk's drain row) pack to F16b CBs
    // with the right format. Without this, when normalized_out_cb has a different
    // format (e.g. Bfp8 output dtype), the format register stays Bfp8 and the next
    // pack to a F16b CB writes garbage that's later mis-decoded by F16b unpacks.
    sdpa_maybe_pack_reconfig_data_format<normalized_out_cb, scratch_cb>();
}
