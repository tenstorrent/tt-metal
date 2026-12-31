// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#define LLK_ZEROFLAG_OUTLINE 1

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/tile_constants.h"
#include "compute_common.hpp"
#include "sol_sdpa_streaming.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/sol_sdpa_work.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/fused_op_indexer.hpp"

void kernel_main() {
    constexpr uint32_t NH = get_named_compile_time_arg_val("NH");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
    constexpr uint32_t Sq_chunk_t = get_named_compile_time_arg_val("Sq_chunk_t");
    constexpr uint32_t C_t = get_named_compile_time_arg_val("pooled_chunk_t");
    constexpr uint32_t kMaxExactBlocks = get_named_compile_time_arg_val("max_exact_blocks");
    constexpr uint32_t kMaxExactTiles = get_named_compile_time_arg_val("max_exact_tiles");
    constexpr uint32_t q_local_padded_Nt = get_named_compile_time_arg_val("q_local_padded_Nt");
    constexpr uint32_t nb = get_named_compile_time_arg_val("nb");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t resident_slots = get_named_compile_time_arg_val("resident_slots");
    constexpr uint32_t proxy_group_slots = get_named_compile_time_arg_val("proxy_group_slots");
    constexpr uint32_t max_group_slots = get_named_compile_time_arg_val("max_group_slots");
    constexpr uint32_t kQkCap = get_named_compile_time_arg_val("qk_cap");
    constexpr uint32_t kExpDiffCap = get_named_compile_time_arg_val("exp_diff_cap");
    constexpr uint32_t scale_fp32 = get_named_compile_time_arg_val("scale_fp32");
    constexpr uint32_t logical_n_ct = get_named_compile_time_arg_val("logical_n");
    constexpr bool has_logical_n_tensor = get_named_compile_time_arg_val("has_logical_n_tensor") == 1;
    constexpr bool use_direct_passes = get_named_compile_time_arg_val("use_direct_passes") == 1;
    constexpr bool dyn_work = get_named_compile_time_arg_val("dyn_work") == 1;
    constexpr uint32_t cb_work_c = get_named_compile_time_arg_val("cb_work_c");

    constexpr uint32_t cb_q_in = get_named_compile_time_arg_val("cb_q_in");
    constexpr uint32_t cb_kt_in = get_named_compile_time_arg_val("cb_kt_in");
    constexpr uint32_t cb_v_in = get_named_compile_time_arg_val("cb_v_in");
    constexpr uint32_t cb_qkt_im = get_named_compile_time_arg_val("cb_qkt_im");
    constexpr uint32_t cb_prev_out = get_named_compile_time_arg_val("cb_prev_out");
    constexpr uint32_t cb_sum_in = get_named_compile_time_arg_val("cb_sum_in");
    constexpr uint32_t cb_max_in = get_named_compile_time_arg_val("cb_max_in");
    constexpr uint32_t cb_max_scratch = get_named_compile_time_arg_val("cb_max_scratch");
    constexpr uint32_t cb_exp_max_diff = get_named_compile_time_arg_val("cb_exp_max_diff");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_identity_scale_in = get_named_compile_time_arg_val("cb_identity_scale_in");
    constexpr uint32_t cb_col_identity = get_named_compile_time_arg_val("cb_col_identity");
    constexpr uint32_t cb_recip_scratch = get_named_compile_time_arg_val("cb_recip_scratch");
    constexpr uint32_t cb_q_avg_row = get_named_compile_time_arg_val("cb_q_avg_row");
    constexpr uint32_t cb_proxy_scores = get_named_compile_time_arg_val("cb_proxy_scores");
    constexpr uint32_t cb_pooled_bias = get_named_compile_time_arg_val("cb_pooled_bias");
    constexpr uint32_t cb_key_bias = get_named_compile_time_arg_val("cb_key_bias");
    constexpr uint32_t cb_route_plan = get_named_compile_time_arg_val("cb_route_plan");
    constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");

    constexpr uint32_t kBlockTokens = Sq_chunk_t * 32;
    constexpr uint32_t kC = C_t * 32;
    constexpr uint32_t num_pooled_chunks = (nb + kC - 1u) / kC;
    constexpr uint32_t shard_tokens = q_local_padded_Nt * 32;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t kStatsCap = resident_slots * Sq_chunk_t;
    constexpr uint32_t kOutCap = resident_slots * q_chunk_tiles;

    // Common runtime args.
    const uint32_t my_ring_id = get_common_arg_val<uint32_t>(0);
    uint32_t active_ring_iter_mask = get_common_arg_val<uint32_t>(1);
    const uint32_t transport_rank = get_common_arg_val<uint32_t>(2);
    const uint32_t forward_writes_expected = get_common_arg_val<uint32_t>(3);
    const uint32_t backward_writes_expected = get_common_arg_val<uint32_t>(4);

    // Per-core runtime args (direct per-pass descriptors or cyclic multi-head fallback).
    uint32_t argidx = 0;
    uint32_t total_passes = 0u;
    uint32_t direct_rt_base = 0u;
    [[maybe_unused]] uint32_t fb_head_start = NH;
    [[maybe_unused]] uint32_t fb_head_stride = 1u;
    [[maybe_unused]] uint32_t fb_q_start = 0u;
    [[maybe_unused]] uint32_t fb_q_stride = 1u;
    if constexpr (dyn_work) {
        // Pass descriptors arrive from the Reader through cb_work_c.
    } else if constexpr (use_direct_passes) {
        total_passes = get_arg_val<uint32_t>(argidx++);
        direct_rt_base = argidx;
    } else {
        fb_head_start = get_arg_val<uint32_t>(argidx++);
        fb_head_stride = get_arg_val<uint32_t>(argidx++);
        fb_q_start = get_arg_val<uint32_t>(argidx++);
        fb_q_stride = get_arg_val<uint32_t>(argidx++);
    }

    // Hardware startup & canonical format state: unpacker=(cb_qkt_im, cb_qkt_im), packer=cb_qkt_im.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_kt_in, cb_qkt_im);
    matmul_init(cb_q_in, cb_kt_in);
    sdpa_maybe_reconfig_data_format<cb_kt_in, cb_qkt_im, cb_q_in, cb_qkt_im>();
    init_sdpa_streaming_semaphores<15>();

    // Constant tiles generated once by Writer.
    CircularBuffer(cb_identity_scale_in).wait_front(1);
    CircularBuffer(cb_col_identity).wait_front(1);
    CircularBuffer(cb_q_avg_row).wait_front(4);

    uint32_t logical_n = logical_n_ct;
    if constexpr (has_logical_n_tensor) {
        CircularBuffer(cb_meta).wait_front(1);
        const volatile uint32_t* meta =
            reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_meta, 0));
        invalidate_l1_cache();
        logical_n = meta[0];
        active_ring_iter_mask = meta[2];
        CircularBuffer(cb_meta).pop_front(1);
    }

    [[maybe_unused]] uint32_t fb_n_passes = 0u;
    [[maybe_unused]] uint32_t fb_q_count = 0u;
    if constexpr (!use_direct_passes) {
        fb_n_passes = sol_work::compute_head_n_passes(nb, fb_q_stride, resident_slots);
        fb_q_count = sol_work::compute_core_total_q(nb, fb_q_start, fb_q_stride);
        if (fb_q_count > 0u && fb_head_start < NH) {
            const uint32_t n_heads = 1u + (NH - 1u - fb_head_start) / fb_head_stride;
            total_passes = n_heads * fb_n_passes;
        }
    }

    [[maybe_unused]] uint32_t fb_pass = 0u;
    for (uint32_t pidx_outer = 0; dyn_work || pidx_outer < total_passes; ++pidx_outer) {
        uint32_t h_unused = 0u;
        uint16_t pass_qbs[sol_sdpa_compute::kMaxResidentSlots];
        uint32_t n_res = 0u;
        if constexpr (dyn_work) {
            CircularBuffer(cb_work_c).wait_front(1);
            invalidate_l1_cache();
            const uint32_t w0 = read_tile_value(cb_work_c, 0, 0);
            const uint32_t w1 = read_tile_value(cb_work_c, 0, 1);
            CircularBuffer(cb_work_c).pop_front(1);
            if (w0 == sol_work::kDynSentinel) {
                break;
            }
            n_res = sol_work::build_pass_qbs_direct(w0, w1, h_unused, pass_qbs);
        } else if constexpr (use_direct_passes) {
            const uint32_t w0 = get_arg_val<uint32_t>(direct_rt_base + 2u * pidx_outer);
            const uint32_t w1 = get_arg_val<uint32_t>(direct_rt_base + 2u * pidx_outer + 1u);
            n_res = sol_work::build_pass_qbs_direct(w0, w1, h_unused, pass_qbs);
        } else {
            n_res = sol_work::build_pass_qbs_cyclic(fb_q_count, fb_q_start, fb_q_stride, fb_n_passes, fb_pass, pass_qbs);
            if (++fb_pass == fb_n_passes) {
                fb_pass = 0u;
            }
        }
        if (n_res == 0u) {
            continue;
        }
            ASSERT(n_res >= 1 && n_res <= resident_slots);

            // Identify which resident slots (at most one) have a partial tail Q length (0 < q_len < 64).
            uint32_t tail_slot_mask = 0u;
            for (uint32_t g = 0; g < n_res; ++g) {
                const uint32_t q_local_blk = static_cast<uint32_t>(pass_qbs[g]);
                const uint32_t q_len =
                    sparse_blocks::geometric_len<kBlockTokens>(shard_tokens, logical_n, nb, my_ring_id, q_local_blk);
                if (q_len > 0u && q_len < kBlockTokens) {
                    tail_slot_mask |= (1u << g);
                }
            }

            // Wait for this pass's Q blocks (Reader always fills cb_q_in to resident_slots capacity).
            CircularBuffer(cb_q_in).wait_front(resident_slots * q_chunk_tiles);

            // Open slot state CBs in place for the entire pass (write ptr held at base).
            CircularBuffer(cb_max_in).reserve_back(kStatsCap);
            cb_push_back_hold_wr_ptr(cb_max_in, kStatsCap);
            CircularBuffer(cb_sum_in).reserve_back(kStatsCap);
            cb_push_back_hold_wr_ptr(cb_sum_in, kStatsCap);
            CircularBuffer(cb_prev_out).reserve_back(kOutCap);
            cb_push_back_hold_wr_ptr(cb_prev_out, kOutCap);
            CircularBuffer(cb_max_in).wait_front(kStatsCap);
            CircularBuffer(cb_sum_in).wait_front(kStatsCap);
            CircularBuffer(cb_prev_out).wait_front(kOutCap);

            uint32_t initialized = 0u;

            if constexpr (ring_size == 1) {
                if ((active_ring_iter_mask & 1u) != 0u) {
                    for (uint32_t pc = 0; pc < num_pooled_chunks; ++pc) {
                        sol_sdpa_compute::sol_process_pooled_chunk<
                            Sq_chunk_t,
                            DHt,
                            C_t,
                            kMaxExactBlocks,
                            kMaxExactTiles,
                            scale_fp32,
                            resident_slots,
                            proxy_group_slots,
                            max_group_slots,
                            kQkCap,
                            kExpDiffCap,
                            cb_q_in,
                            cb_kt_in,
                            cb_v_in,
                            cb_qkt_im,
                            cb_identity_scale_in,
                            cb_max_scratch,
                            cb_exp_max_diff,
                            cb_max_in,
                            cb_sum_in,
                            cb_prev_out,
                            cb_q_avg_row,
                            cb_proxy_scores,
                            cb_pooled_bias,
                            cb_key_bias,
                            cb_route_plan>(n_res, tail_slot_mask, 0u, pc, nb, shard_tokens, logical_n, initialized);
                    }
                }
            } else {
                RingSDPAOpIndexer indexer(ring_size, transport_rank, forward_writes_expected, backward_writes_expected);
                for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
                    const uint32_t ring_id = indexer.get_next_ring_id_and_sync();
                    if (((active_ring_iter_mask >> ring_iter) & 1u) == 0u) {
                        continue;
                    }
                    for (uint32_t pc = 0; pc < num_pooled_chunks; ++pc) {
                        sol_sdpa_compute::sol_process_pooled_chunk<
                            Sq_chunk_t,
                            DHt,
                            C_t,
                            kMaxExactBlocks,
                            kMaxExactTiles,
                            scale_fp32,
                            resident_slots,
                            proxy_group_slots,
                            max_group_slots,
                            kQkCap,
                            kExpDiffCap,
                            cb_q_in,
                            cb_kt_in,
                            cb_v_in,
                            cb_qkt_im,
                            cb_identity_scale_in,
                            cb_max_scratch,
                            cb_exp_max_diff,
                            cb_max_in,
                            cb_sum_in,
                            cb_prev_out,
                            cb_q_avg_row,
                            cb_proxy_scores,
                            cb_pooled_bias,
                            cb_key_bias,
                            cb_route_plan>(
                            n_res, tail_slot_mask, ring_id, pc, nb, shard_tokens, logical_n, initialized);
                    }
                }
            }

            // Ensure all in-place PACK writes to cb_prev_out & cb_sum_in have landed before normalization.
            if (initialized != 0u) {
                PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
                UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
                UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
            }

            // Final normalization of each resident slot into cb_out (zeros for uninitialized/padding slots).
            for (uint32_t g = 0; g < n_res; ++g) {
                if (((initialized >> g) & 1u) == 0u) {
                    configure_single_tile_pack(cb_out);
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        zero_block(cb_identity_scale_in, cb_out, DHt);
                    }
                    sdpa_cb_pop_front_out_of_line(cb_sum_in, Sq_chunk_t);
                    sdpa_cb_pop_front_out_of_line(cb_prev_out, q_chunk_tiles);
                    continue;
                }
                sol_sdpa_compute::sol_normalize_slot<
                    Sq_chunk_t,
                    DHt,
                    cb_col_identity,
                    cb_recip_scratch,
                    cb_out,
                    cb_sum_in,
                    cb_prev_out>();
            }
            if (n_res < resident_slots) {
                sdpa_cb_pop_front_out_of_line(cb_sum_in, (resident_slots - n_res) * Sq_chunk_t);
                sdpa_cb_pop_front_out_of_line(cb_prev_out, (resident_slots - n_res) * q_chunk_tiles);
            }
            sdpa_cb_pop_front_out_of_line(cb_max_in, kStatsCap);
            sdpa_cb_pop_front_out_of_line(cb_q_in, resident_slots * q_chunk_tiles);
    }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    DeviceTimestampedData("C_STEP1", sol_sdpa_compute::g_sol_cprof.step1);
    DeviceTimestampedData("C_STEP3", sol_sdpa_compute::g_sol_cprof.step3);
    DeviceTimestampedData("C_WAIT_K", sol_sdpa_compute::g_sol_cprof.wait_k);
    DeviceTimestampedData("C_S1", sol_sdpa_compute::g_sol_cprof.s1);
    DeviceTimestampedData("C_S2", sol_sdpa_compute::g_sol_cprof.s2);
    DeviceTimestampedData("C_S2B", sol_sdpa_compute::g_sol_cprof.s2b);
    DeviceTimestampedData("C_S3_S4", sol_sdpa_compute::g_sol_cprof.s3_s4);
    DeviceTimestampedData("C_S5_S6", sol_sdpa_compute::g_sol_cprof.s5_s6);
    DeviceTimestampedData("C_S6B", sol_sdpa_compute::g_sol_cprof.s6b);
    DeviceTimestampedData("C_SUBGRPS", sol_sdpa_compute::g_sol_cprof.subgrps);
#endif
}
