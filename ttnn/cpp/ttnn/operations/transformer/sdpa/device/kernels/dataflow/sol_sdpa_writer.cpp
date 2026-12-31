// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <type_traits>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

#include "chunked_prefill_utils.hpp"
#include "dataflow_common.hpp"
#include "metadata_scalar_read.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/sol_sdpa_work.hpp"

namespace sol_writer_detail {

constexpr uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Compile-time BF16 LUT for 1.0f / len (len = 1..64); avoids software FP division on NCRISC.
struct InvLenLut {
    uint16_t val[65] = {};
    constexpr InvLenLut() {
        val[0] = 0u;
        for (uint32_t i = 1; i <= 64; ++i) {
            val[i] = f32_to_bf16_rne(1.0f / static_cast<float>(i));
        }
    }
};
constexpr InvLenLut kInvLenLut{};

// Write row 0 columns [0, len) = val across a 2-tile row [base_tile, base_tile + 1] (BF16).
inline void fill_q_avg_row0_pair(uint32_t cb_base_addr, uint32_t first_tile_idx, uint32_t len, uint16_t val) {
    constexpr uint32_t kBf16TileElems = 1024;
    volatile tt_l1_ptr uint16_t* base =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_base_addr) + first_tile_idx * kBf16TileElems;
    for (uint32_t c = 0; c < len; ++c) {
        const uint32_t ti = c >> 5;
        const uint32_t col = c & 31u;
        const uint32_t elem_off = (col < 16u) ? col : (256u + col - 16u);
        base[ti * kBf16TileElems + elem_off] = val;
    }
}

}  // namespace sol_writer_detail

void kernel_main() {
    using namespace sol_writer_detail;

    // Positional compile-time args: TensorAccessorArgs only.
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto logical_n_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    // Named compile-time args.
    constexpr uint32_t NH = get_named_compile_time_arg_val("NH");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
    constexpr uint32_t Sq_chunk_t = get_named_compile_time_arg_val("Sq_chunk_t");
    constexpr uint32_t q_local_padded_Nt = get_named_compile_time_arg_val("q_local_padded_Nt");
    constexpr uint32_t nb = get_named_compile_time_arg_val("nb");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t resident_slots = get_named_compile_time_arg_val("resident_slots");
    constexpr uint32_t identity_scalar_packed = get_named_compile_time_arg_val("identity_scalar_packed");
    constexpr uint32_t logical_n_ct = get_named_compile_time_arg_val("logical_n");
    constexpr bool has_logical_n_tensor = get_named_compile_time_arg_val("has_logical_n_tensor") == 1;
    constexpr bool use_direct_passes = get_named_compile_time_arg_val("use_direct_passes") == 1;
    constexpr bool dyn_work = get_named_compile_time_arg_val("dyn_work") == 1;
    constexpr uint32_t cb_work_w = get_named_compile_time_arg_val("cb_work_w");

    constexpr uint32_t cb_identity_scale_in = get_named_compile_time_arg_val("cb_identity_scale_in");
    constexpr uint32_t cb_col_identity = get_named_compile_time_arg_val("cb_col_identity");
    constexpr uint32_t cb_q_avg_row = get_named_compile_time_arg_val("cb_q_avg_row");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");

    constexpr uint32_t kBlockTokens = Sq_chunk_t * 32;
    constexpr uint32_t shard_tokens = q_local_padded_Nt * 32;
    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    // Common runtime args.
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t logical_n_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t my_ring_id = get_common_arg_val<uint32_t>(2);

    // Per-core runtime args.
    uint32_t argidx = 0;
    uint32_t total_passes = 0u;
    uint32_t direct_rt_base = 0u;
    [[maybe_unused]] uint32_t fb_head_start = NH;
    [[maybe_unused]] uint32_t fb_head_stride = 1u;
    [[maybe_unused]] uint32_t fb_q_start = 0u;
    [[maybe_unused]] uint32_t fb_q_stride = 1u;
    if constexpr (dyn_work) {
        // Pass descriptors arrive from the Reader through cb_work_w.
    } else if constexpr (use_direct_passes) {
        total_passes = get_arg_val<uint32_t>(argidx++);
        direct_rt_base = argidx;
    } else {
        fb_head_start = get_arg_val<uint32_t>(argidx++);
        fb_head_stride = get_arg_val<uint32_t>(argidx++);
        fb_q_start = get_arg_val<uint32_t>(argidx++);
        fb_q_stride = get_arg_val<uint32_t>(argidx++);
    }

    Noc noc;

    // Resolve live logical_n (using cb_col_identity L1 as scratch before generating constant tiles).
    uint32_t logical_n = logical_n_ct;
    if constexpr (has_logical_n_tensor) {
        const uint32_t raw_n = trace_metadata::read_metadata_scalar_u32(
            noc, logical_n_args, logical_n_addr, CircularBuffer(cb_col_identity).get_write_ptr());
        const uint32_t max_n = shard_tokens * ring_size;
        logical_n = raw_n > max_n ? max_n : raw_n;
    }

    // 1. Constant tiles for compute: cb_col_identity (+1 column, then neg_identity_tiles -1 columns for the fused
    //    exact -m injection), cb_identity_scale_in, cb_q_avg_row.
    {
        constexpr uint32_t neg_identity_tiles = get_named_compile_time_arg_val("neg_identity_tiles");
        for (uint32_t t = 0; t <= neg_identity_tiles; ++t) {
            fill_tile_zeros<get_tile_size(cb_col_identity)>(noc, cb_col_identity, 0);
            generate_bcast_col_scalar(
                CircularBuffer(cb_col_identity), t == 0 ? identity_scalar_packed : (identity_scalar_packed ^ 0x80008000u));
        }
    }
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();

    // cb_q_avg_row: tiles 0..1 = 1/64 in row 0 (full 64-row Q block); tiles 2..3 = 1/tail_q_len in row 0 cols 0..tail_q_len-1.
    {
        uint32_t tail_q_len = kBlockTokens;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t len_b =
                sparse_blocks::geometric_len<kBlockTokens>(shard_tokens, logical_n, nb, my_ring_id, b);
            if (len_b > 0u && len_b < kBlockTokens) {
                tail_q_len = len_b;
                break;
            }
        }
        CircularBuffer cb_qavg(cb_q_avg_row);
        cb_qavg.reserve_back(4);
        for (uint32_t t = 0; t < 4; ++t) {
            fill_tile_zeros<get_tile_size(cb_q_avg_row), false>(noc, cb_q_avg_row, t);
        }
        noc.write_zeros_l1_barrier();
        const uint32_t qavg_addr = cb_qavg.get_write_ptr();
        fill_q_avg_row0_pair(qavg_addr, 0u, kBlockTokens, kInvLenLut.val[kBlockTokens]);
        fill_q_avg_row0_pair(qavg_addr, 2u, tail_q_len, kInvLenLut.val[tail_q_len]);
        (void)*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qavg_addr + 3u * get_tile_size(cb_q_avg_row));
        cb_qavg.push_back(4);
    }

    // 2. Drain normalized output tiles from cb_out to DRAM for every (head, pass, slot).
    const auto out_writer = TensorAccessor(out_args, out_addr);
    constexpr bool output_has_no_padding = (q_local_padded_Nt % Sq_chunk_t) == 0;
    const auto out_generator = PaddedAddrGenerator(out_writer, StaticTensorTileShape<1, NH, q_local_padded_Nt, DHt>());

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

    [[maybe_unused]] uint32_t fb_h = fb_head_start;
    [[maybe_unused]] uint32_t fb_pass = 0u;
    for (uint32_t pidx_outer = 0; dyn_work || pidx_outer < total_passes; ++pidx_outer) {
        uint32_t h = 0u;
        uint16_t pass_qbs[32];
        uint32_t n_res = 0u;
        if constexpr (dyn_work) {
            CircularBuffer cb_wk(cb_work_w);
            cb_wk.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint32_t* p =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_wk.get_read_ptr());
            const uint32_t w0 = p[0];
            const uint32_t w1 = p[1];
            cb_wk.pop_front(1);
            if (w0 == sol_work::kDynSentinel) {
                break;
            }
            n_res = sol_work::build_pass_qbs_direct(w0, w1, h, pass_qbs);
        } else if constexpr (use_direct_passes) {
            const uint32_t w0 = get_arg_val<uint32_t>(direct_rt_base + 2u * pidx_outer);
            const uint32_t w1 = get_arg_val<uint32_t>(direct_rt_base + 2u * pidx_outer + 1u);
            n_res = sol_work::build_pass_qbs_direct(w0, w1, h, pass_qbs);
        } else {
            h = fb_h;
            n_res = sol_work::build_pass_qbs_cyclic(fb_q_count, fb_q_start, fb_q_stride, fb_n_passes, fb_pass, pass_qbs);
            if (++fb_pass == fb_n_passes) {
                fb_pass = 0u;
                fb_h += fb_head_stride;
            }
        }
        if (n_res == 0u) {
            continue;
        }
        for (uint32_t g = 0; g < n_res; ++g) {
            const uint32_t qb = static_cast<uint32_t>(pass_qbs[g]);
            const Slice dst_slice(0, h, qb * Sq_chunk_t, qb * Sq_chunk_t + Sq_chunk_t, 0, DHt);
            write_block_row_grouped_trid<output_has_no_padding>(
                noc, out_generator, dst_slice, q_local_padded_Nt, cb_out, tile_bytes, /*sbh=*/1, /*flush_trid=*/0);
        }
        noc.async_write_barrier();
    }
}
