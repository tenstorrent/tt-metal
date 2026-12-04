// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fused DSA indexer's reader side (FUSED_INDEXER), run before anything is scored.
//
// Loads this core's compute inputs into `ix_in` as 32x32 bf16 tiles whose row 0 is the data, at fixed offsets:
//     [q_a (q_lora / 32) | cos (rope / 32) | sin | trans_mat | key (D / 32) | k_norm weight | k_norm bias | ones]
// (the query part only on cores with query tiles, the key part only on cores with key tiles), and its wq_b columns
// into `ix_wqb` (k-major, t_q per k). Copies the row's head weights into this core's head_weights shard. Then waits
// until every core's query tiles have landed in every query shard and the key row is in the key cache
// (`ix_ready`, released by core 0's writer), so the score below sees this step's query, weights and key.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

template <typename WeightsDfb>
FORCE_INLINE void run_indexer_prologue_reader(WeightsDfb& weights_dfb) {
    constexpr uint32_t q_lora_t = get_arg(args::ix_q_lora_t);
    constexpr uint32_t rope_t = get_arg(args::ix_rope_t);
    constexpr uint32_t head_t = get_arg(args::ix_head_t);
    constexpr uint32_t w_t = get_arg(args::ix_w_t);  // Hi / 32 head-weight tiles
    constexpr uint32_t t_q = get_arg(args::ix_t_q);
    constexpr uint32_t total_q = get_arg(args::ix_total_q);
    constexpr uint32_t n_in = get_arg(args::ix_n_in);
    constexpr uint32_t key_tile = get_arg(args::ix_key_tile);  // the row's first key tile; the weights follow
    constexpr bool row_tiled = get_arg(args::ix_row_tiled) != 0;
    constexpr uint32_t kCos = q_lora_t, kSin = kCos + rope_t, kTrans = kSin + rope_t, kKey = kTrans + 1,
                       kKw = kKey + head_t, kOnes = kKw + 2 * head_t;
    constexpr uint32_t kFaceBytes = 16 * 16 * 2;  // a bf16 face: face 1's row 0 starts here
    constexpr uint32_t kHalfRow = 32;

    const uint32_t num_q = get_arg(args::ix_num_q);
    const uint32_t q_first = get_arg(args::ix_q_first);
    const uint32_t num_k = get_arg(args::ix_num_k);

    const auto row = TensorAccessor(tensor::ix_row);
    // Row 0 (64 B) of the row's 32-wide column tile `t` -> `dst_lo` (its first 16 values) and `dst_hi` (the rest).
    auto read_row_tile = [&](uint32_t t, uint32_t dst_lo, uint32_t dst_hi) {
        if constexpr (row_tiled) {
            noc_async_read(row.get_noc_addr(t, 0), dst_lo, kHalfRow);
            noc_async_read(row.get_noc_addr(t, kFaceBytes), dst_hi, kHalfRow);
        } else {
            noc_async_read(row.get_noc_addr(0, t * 2 * kHalfRow), dst_lo, kHalfRow);
            noc_async_read(row.get_noc_addr(0, t * 2 * kHalfRow + kHalfRow), dst_hi, kHalfRow);
        }
    };

    if (num_q > 0 || num_k > 0) {
        DataflowBuffer in(dfb::ix_in);
        const auto cos_t = TensorAccessor(tensor::ix_cos);
        const auto sin_t = TensorAccessor(tensor::ix_sin);
        const auto trans = TensorAccessor(tensor::ix_trans);
        in.reserve_back(n_in);
        const uint32_t base = in.get_write_ptr();
        const uint32_t tb = in.get_entry_size();
        auto tile = [&](uint32_t i) { return base + i * tb; };
        if (num_q > 0) {
            for (uint32_t t = 0; t < q_lora_t; ++t) {
                read_row_tile(t, tile(t), tile(t) + kFaceBytes);
            }
        }
        for (uint32_t r = 0; r < rope_t; ++r) {
            noc_async_read_page(r, cos_t, tile(kCos + r));
            noc_async_read_page(r, sin_t, tile(kSin + r));
        }
        noc_async_read_page(0, trans, tile(kTrans));
        if (num_k > 0) {
            const auto k_norm = TensorAccessor(tensor::ix_k_norm);
            for (uint32_t u = 0; u < head_t; ++u) {
                read_row_tile(key_tile + u, tile(kKey + u), tile(kKey + u) + kFaceBytes);
            }
            for (uint32_t u = 0; u < 2 * head_t; ++u) {
                noc_async_read_page(u, k_norm, tile(kKw + u));
            }
            auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile(kOnes));
            for (uint32_t w = 0; w < tb / sizeof(uint32_t); ++w) {
                ones[w] = 0x3F803F80;  // bf16 1.0, 1.0
            }
        }
        noc_async_read_barrier();
        in.push_back(n_in);  // the RMS statistics start while wq_b streams in
        if (num_q > 0) {
            // wq_b in chunks of ix_k_chunk k rows, each read under its own transaction id and pushed as soon as it
            // lands, so the matmul runs behind the DRAM reads
            constexpr uint32_t k_chunk = get_arg(args::ix_k_chunk);
            constexpr uint32_t n_chunks = (q_lora_t + k_chunk - 1) / k_chunk;
            static_assert(n_chunks <= 15, "one NoC transaction id per chunk");
            DataflowBuffer wqb(dfb::ix_wqb);
            const auto wq = TensorAccessor(tensor::ix_wqb);
            wqb.reserve_back(q_lora_t * t_q);
            const uint32_t wb = wqb.get_entry_size();
            uint32_t dst = wqb.get_write_ptr();
            for (uint32_t c = 0; c < n_chunks; ++c) {
                noc_async_read_set_trid(c + 1);
                for (uint32_t k = c * k_chunk; k < q_lora_t && k < (c + 1) * k_chunk; ++k) {
                    for (uint32_t j = 0; j < t_q; ++j) {
                        if (j < num_q) {
                            noc_async_read_page(k * total_q + q_first + j, wq, dst);
                        }
                        dst += wb;
                    }
                }
            }
            noc_async_read_set_trid(0);
            for (uint32_t c = 0; c < n_chunks; ++c) {
                noc_async_read_barrier_with_trid(c + 1);
                const uint32_t rows = (c + 1) * k_chunk <= q_lora_t ? k_chunk : q_lora_t - c * k_chunk;
                wqb.push_back(rows * t_q);
            }
            noc_async_read_barrier();
        }
    }

    // This step's head weights into this core's shard, read by the score once the reader publishes it.
    const uint32_t w_dst = weights_dfb.get_write_ptr();
    for (uint32_t t = 0; t < w_t; ++t) {
        read_row_tile(key_tile + head_t + t, w_dst + t * 2 * kHalfRow, w_dst + t * 2 * kHalfRow + kHalfRow);
    }
    noc_async_read_barrier();

    Semaphore ready(sem::ix_ready);
    ready.wait(1);
    invalidate_l1_cache();
}
