// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <algorithm>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/semaphore.h"
#include "api/tensor/tensor_accessor.h"

#include "chunked_prefill_utils.hpp"
#include "dataflow_common.hpp"
#include "fused_op_receiver.hpp"
#include "metadata_scalar_read.hpp"
#include "ring_utils.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/sol_sdpa_work.hpp"

#define SOL_SDPA_HOT __attribute__((noinline, optimize("O2")))

namespace sol_reader_detail {

constexpr uint32_t kBlockTiles = 2;
constexpr uint32_t kBlockTokens = 64;
constexpr uint32_t kMaxResidentSlots = 32;
constexpr uint32_t kMaxSinks = 16;
constexpr uint32_t kBiasTableWords = 33;
constexpr uint32_t kFaceWords = 128;    // 16x16 bf16 = 512 B = 128 u32
constexpr uint32_t kFaceRowWords = 8;   // 16 bf16 = 32 B = 8 u32
constexpr uint32_t kBf16TileBytes = 2048;

struct Bf16Threshold {
    uint32_t lo;
    uint32_t limit;
    bool nonneg;
    bool impossible;
};

// Bit-exact 16-bit BF16 threshold descriptor: passes iff (!is_nan(s16) && ordered(s16 << 16) > ordered(tau_bits)).
// - nonneg=true:  passes iff ((s16 - lo) < limit)  (impossible sets lo=0x10000, limit=0)
// - nonneg=false: passes iff ((s16 < 0x7F81u) | ((s16 - 0x8000u) < limit))
FORCE_INLINE Bf16Threshold make_bf16_threshold(uint32_t tau_bits) {
    const uint32_t mag = tau_bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return {0x10000u, 0u, true, true};
    }
    if ((tau_bits & 0x80000000u) == 0u || mag == 0u) {
        const uint32_t lo = (mag >> 16) + 1u;
        if (lo > 0x7F80u) {
            return {0x10000u, 0u, true, true};
        }
        return {lo, 0x7F81u - lo, true, false};
    }
    const uint32_t limit = ((mag - 1u) >> 16) + 1u;
    return {0x8000u, limit, false, false};
}

FORCE_INLINE uint32_t range_mask_in_word(uint32_t lo, uint32_t hi, uint32_t w_base) {
    if (lo > hi || hi < w_base || lo >= w_base + 32u) {
        return 0u;
    }
    const uint32_t l = (lo > w_base) ? (lo - w_base) : 0u;
    const uint32_t r = (hi < w_base + 31u) ? (hi - w_base) : 31u;
    const uint32_t hi_mask = (r == 31u) ? 0xFFFFFFFFu : ((1u << (r + 1u)) - 1u);
    return hi_mask & (~0u << l);
}

FORCE_INLINE void or_range_bits(uint32_t (&bits)[4], uint32_t active_t, uint32_t lo, uint32_t hi) {
    for (uint32_t ti = 0; ti < active_t; ++ti) {
        bits[ti] |= range_mask_in_word(lo, hi, ti << 5);
    }
}

// Deterministic batch iterator over 128-bit union_exact_bits (must match sol_sdpa_streaming.hpp verbatim).
template <uint32_t kMaxExactBlocks>
FORCE_INLINE uint32_t sol_next_exact_batch(
    const uint32_t (&union_bits)[4], uint32_t active_blocks, uint32_t& cur, uint8_t (&batch_t)[kMaxExactBlocks]) {
    uint32_t cnt = 0;
    while (cur < active_blocks && cnt < kMaxExactBlocks) {
        const uint32_t w = cur >> 5;
        const uint32_t b = cur & 31u;
        const uint32_t rem = union_bits[w] >> b;
        if (rem == 0u) {
            cur = (w + 1u) << 5;
            continue;
        }
        const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(rem));
        const uint32_t t = cur + tz;
        if (t >= active_blocks) {
            cur = active_blocks;
            break;
        }
        batch_t[cnt++] = static_cast<uint8_t>(t);
        cur = t + 1u;
    }
    return cnt;
}

// Fill a bf16 tile with 0 on columns [0, real_cols) and neg_bf16 on [real_cols, 32) across all 4 faces.
SOL_SDPA_HOT void generate_key_bias_tile(const Noc& noc, uint32_t dst_addr, uint32_t real_cols, uint32_t neg_bf16) {
    const uint8_t noc_id = noc.get_noc_id();
    uint32_t vals[2 * kFaceRowWords];
    for (uint32_t w = 0; w < 2 * kFaceRowWords; ++w) {
        const uint32_t lo = (2u * w < real_cols) ? 0u : neg_bf16;
        const uint32_t hi = (2u * w + 1u < real_cols) ? 0u : neg_bf16;
        vals[w] = lo | (hi << 16);
    }
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    for (uint32_t r = 0; r < 16; ++r) {
        volatile tt_l1_ptr uint32_t* row0 = p + r * kFaceRowWords;
        volatile tt_l1_ptr uint32_t* row1 = p + kFaceWords + r * kFaceRowWords;
        for (uint32_t w = 0; w < kFaceRowWords; ++w) {
            row0[w] = vals[w];
            row1[w] = vals[kFaceRowWords + w];
        }
    }
    // Order RISC stores before NoC L1->L1 copy of faces 0/1 -> faces 2/3.
    (void)p[2 * kFaceWords - 1];
    UnicastEndpoint src;
    noc.async_read(
        src,
        CoreLocalMem<uint32_t>(dst_addr + kBf16TileBytes / 2),
        kBf16TileBytes / 2,
        {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = dst_addr},
        {});
}

template <uint32_t kMaxExactBlocks>
struct ExactBatchPlan {
    uint8_t batch_t[kMaxExactBlocks];
    uint8_t blk_tiles[kMaxExactBlocks];
    uint8_t blk_col0[kMaxExactBlocks];
    uint8_t bias_real_cols[kMaxExactBlocks];
    uint32_t nb_blk;
    uint32_t batch_tiles;
    uint32_t n_bias;
};

template <uint32_t DHt, uint32_t kTileBytes, uint32_t kMaxExactBlocks, typename ReaderT>
__attribute__((noinline)) void issue_k_reads_noinline(
    const Noc& noc,
    const ReaderT& k_reader,
    uint32_t h_base,
    uint32_t kv_shard_row0,
    uint32_t blk_start,
    const ExactBatchPlan<kMaxExactBlocks>& bpl,
    uint32_t dst_base) {
    const uint32_t d_stride = bpl.batch_tiles * kTileBytes;
    for (uint32_t j = 0; j < bpl.nb_blk; ++j) {
        const uint32_t kb = blk_start + static_cast<uint32_t>(bpl.batch_t[j]);
        const uint32_t src_row0 = kv_shard_row0 + kb * kBlockTiles;
        const uint32_t bt = static_cast<uint32_t>(bpl.blk_tiles[j]);
        uint32_t col = static_cast<uint32_t>(bpl.blk_col0[j]);
        uint32_t tile_base = h_base + src_row0 * DHt;
        for (uint32_t r = 0; r < bt; ++r, ++col, tile_base += DHt) {
            uint32_t dst_addr = dst_base + col * kTileBytes;
            for (uint32_t d = 0; d < DHt; ++d, dst_addr += d_stride) {
                noc.async_read(
                    k_reader, CoreLocalMem<uint32_t>(dst_addr), kTileBytes, {.page_id = tile_base + d}, {});
            }
        }
    }
}

template <uint32_t DHt, uint32_t kTileBytes, uint32_t kMaxExactBlocks, typename ReaderT>
__attribute__((noinline)) void issue_v_reads_noinline(
    const Noc& noc,
    const ReaderT& v_reader,
    uint32_t h_base,
    uint32_t kv_shard_row0,
    uint32_t blk_start,
    const ExactBatchPlan<kMaxExactBlocks>& bpl,
    uint32_t dst_base) {
    for (uint32_t j = 0; j < bpl.nb_blk; ++j) {
        const uint32_t kb = blk_start + static_cast<uint32_t>(bpl.batch_t[j]);
        const uint32_t src_row0 = kv_shard_row0 + kb * kBlockTiles;
        const uint32_t bt = static_cast<uint32_t>(bpl.blk_tiles[j]);
        uint32_t dst_addr = dst_base + static_cast<uint32_t>(bpl.blk_col0[j]) * DHt * kTileBytes;
        uint32_t tile_base = h_base + src_row0 * DHt;
        for (uint32_t r = 0; r < bt; ++r, tile_base += DHt) {
            for (uint32_t d = 0; d < DHt; ++d, dst_addr += kTileBytes) {
                noc.async_read(
                    v_reader, CoreLocalMem<uint32_t>(dst_addr), kTileBytes, {.page_id = tile_base + d}, {});
            }
        }
    }
}

// Route one resident slot g from cb_proxy_scores row 0 (active_t tiles).
// Compiled at -O2 (SOL_SDPA_HOT) with precomputed chunk/band bitmasks and branchless 16-bit BF16 threshold checks.
template <bool kTrackDensity>
SOL_SDPA_HOT bool route_slot_from_proxy(
    uint32_t proxy_base_addr,
    uint32_t active_t,
    const uint32_t (&chunk_valid_bits)[4],
    const uint32_t (&chunk_forced_bits)[4],
    uint32_t chunk_valid_count,
    bool slot_live_q,
    bool slot_force_all,
    const Bf16Threshold& thresh,
    uint32_t band_lo,
    uint32_t band_hi,
    uint32_t (&slot_bits)[4],
    uint32_t (&union_bits)[4],
    uint32_t& kept_cells,
    uint32_t& total_cells) {
    slot_bits[0] = 0u;
    slot_bits[1] = 0u;
    slot_bits[2] = 0u;
    slot_bits[3] = 0u;
    if (!slot_live_q) {
        return false;
    }

    if constexpr (kTrackDensity) {
        total_cells += chunk_valid_count;
    }

    if (slot_force_all) {
        for (uint32_t ti = 0; ti < active_t; ++ti) {
            const uint32_t vw = chunk_valid_bits[ti];
            slot_bits[ti] = vw;
            union_bits[ti] |= vw;
        }
        if constexpr (kTrackDensity) {
            kept_cells += chunk_valid_count;
        }
        return false;
    }

    bool has_approx = false;
    uint32_t local_kept = 0u;
    const uint32_t lo = thresh.lo;
    const uint32_t limit = thresh.limit;
    const bool nonneg = thresh.nonneg;
    const bool impossible = thresh.impossible;

    for (uint32_t ti = 0; ti < active_t; ++ti) {
        const uint32_t valid_w = chunk_valid_bits[ti];
        if (valid_w == 0u) {
            continue;
        }
        const uint32_t forced_w = (chunk_forced_bits[ti] | range_mask_in_word(band_lo, band_hi, ti << 5)) & valid_w;
        uint32_t bits_w = forced_w;

        if (forced_w != valid_w && !impossible) {
            const volatile tt_l1_ptr uint32_t* f0 =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(proxy_base_addr + ti * kBf16TileBytes);
            const volatile tt_l1_ptr uint32_t* f1 = f0 + kFaceWords;
            uint32_t score_bits = 0u;
            if (nonneg) {
#pragma GCC unroll 8
                for (uint32_t i = 0; i < kFaceRowWords; ++i) {
                    const uint32_t w = f0[i];
                    const uint32_t p0 = static_cast<uint32_t>(((w & 0xFFFFu) - lo) < limit);
                    const uint32_t p1 = static_cast<uint32_t>(((w >> 16) - lo) < limit);
                    score_bits |= (p0 << (2u * i)) | (p1 << (2u * i + 1u));
                }
#pragma GCC unroll 8
                for (uint32_t i = 0; i < kFaceRowWords; ++i) {
                    const uint32_t w = f1[i];
                    const uint32_t p0 = static_cast<uint32_t>(((w & 0xFFFFu) - lo) < limit);
                    const uint32_t p1 = static_cast<uint32_t>(((w >> 16) - lo) < limit);
                    score_bits |= (p0 << (16u + 2u * i)) | (p1 << (16u + 2u * i + 1u));
                }
            } else {
#pragma GCC unroll 8
                for (uint32_t i = 0; i < kFaceRowWords; ++i) {
                    const uint32_t w = f0[i];
                    const uint32_t s0 = w & 0xFFFFu;
                    const uint32_t s1 = w >> 16;
                    const uint32_t p0 = static_cast<uint32_t>((s0 < 0x7F81u) | ((s0 - 0x8000u) < limit));
                    const uint32_t p1 = static_cast<uint32_t>((s1 < 0x7F81u) | ((s1 - 0x8000u) < limit));
                    score_bits |= (p0 << (2u * i)) | (p1 << (2u * i + 1u));
                }
#pragma GCC unroll 8
                for (uint32_t i = 0; i < kFaceRowWords; ++i) {
                    const uint32_t w = f1[i];
                    const uint32_t s0 = w & 0xFFFFu;
                    const uint32_t s1 = w >> 16;
                    const uint32_t p0 = static_cast<uint32_t>((s0 < 0x7F81u) | ((s0 - 0x8000u) < limit));
                    const uint32_t p1 = static_cast<uint32_t>((s1 < 0x7F81u) | ((s1 - 0x8000u) < limit));
                    score_bits |= (p0 << (16u + 2u * i)) | (p1 << (16u + 2u * i + 1u));
                }
            }
            bits_w = (forced_w | score_bits) & valid_w;
        }

        slot_bits[ti] = bits_w;
        union_bits[ti] |= bits_w;
        if (bits_w != valid_w) {
            has_approx = true;
        }
        if constexpr (kTrackDensity) {
            local_kept += static_cast<uint32_t>(__builtin_popcount(bits_w));
        }
    }
    if constexpr (kTrackDensity) {
        kept_cells += local_kept;
    }
    return has_approx;
}

// Write ONLY row 0 of active_t tiles in cb_pooled_bias (compute reads row 0 via unary_bcast<ROW>).
// Fast straight-line 4-entry LUT path for all_full chunks (handles full and partial-width tiles alike).
SOL_SDPA_HOT void write_pooled_bias_row0(
    uint32_t dst_addr,
    uint32_t active_t,
    uint32_t active_blocks,
    bool all_full,
    const uint32_t (&chunk_valid_bits)[4],
    const uint16_t* chunk_len_bias,
    const uint32_t (&slot_bits)[4],
    uint32_t neg_bf16) {
    if (all_full) {
        const uint32_t lut[4] = {0u, neg_bf16, neg_bf16 << 16, neg_bf16 | (neg_bf16 << 16)};
        for (uint32_t ti = 0; ti < active_t; ++ti) {
            volatile tt_l1_ptr uint32_t* f0 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr + ti * kBf16TileBytes);
            volatile tt_l1_ptr uint32_t* f1 = f0 + kFaceWords;
            const uint32_t m = slot_bits[ti] | ~chunk_valid_bits[ti];
            f0[0] = lut[m & 3u];
            f0[1] = lut[(m >> 2) & 3u];
            f0[2] = lut[(m >> 4) & 3u];
            f0[3] = lut[(m >> 6) & 3u];
            f0[4] = lut[(m >> 8) & 3u];
            f0[5] = lut[(m >> 10) & 3u];
            f0[6] = lut[(m >> 12) & 3u];
            f0[7] = lut[(m >> 14) & 3u];
            f1[0] = lut[(m >> 16) & 3u];
            f1[1] = lut[(m >> 18) & 3u];
            f1[2] = lut[(m >> 20) & 3u];
            f1[3] = lut[(m >> 22) & 3u];
            f1[4] = lut[(m >> 24) & 3u];
            f1[5] = lut[(m >> 26) & 3u];
            f1[6] = lut[(m >> 28) & 3u];
            f1[7] = lut[(m >> 30) & 3u];
        }
    } else {
        for (uint32_t ti = 0; ti < active_t; ++ti) {
            volatile tt_l1_ptr uint32_t* tile =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr + ti * kBf16TileBytes);
            const uint32_t bits_w = slot_bits[ti];
            const uint32_t base_t = ti * 32u;
            for (uint32_t w = 0; w < 2 * kFaceRowWords; ++w) {
                const uint32_t c0 = 2u * w;
                const uint32_t c1 = c0 + 1u;
                const uint32_t t0 = base_t + c0;
                const uint32_t t1 = base_t + c1;
                const uint32_t lo = (t0 >= active_blocks || ((bits_w >> c0) & 1u) != 0u)
                                        ? neg_bf16
                                        : static_cast<uint32_t>(chunk_len_bias[t0]);
                const uint32_t hi = (t1 >= active_blocks || ((bits_w >> c1) & 1u) != 0u)
                                        ? neg_bf16
                                        : static_cast<uint32_t>(chunk_len_bias[t1]);
                tile[w < kFaceRowWords ? w : (kFaceWords + w - kFaceRowWords)] = lo | (hi << 16);
            }
        }
    }
    if (active_t > 0u) {
        // Flush RISC stores before CB push.
        (void)*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            dst_addr + (active_t - 1u) * kBf16TileBytes + (kFaceWords + kFaceRowWords - 1u) * sizeof(uint32_t));
    }
}

struct McastSender {
    uint32_t seg0_x0, seg0_y0, seg0_x1, seg0_y1, seg0_ndests;
    uint32_t seg1_x0, seg1_y0, seg1_x1, seg1_y1, seg1_ndests;
    uint32_t valid_sem_id, recv_sem_id;

    __attribute__((noinline)) void send(const Noc& noc, uint32_t l1_addr, uint32_t size_bytes) const {
        Semaphore<> valid_sem(valid_sem_id);
        Semaphore<> recv_sem(recv_sem_id);
        if (seg0_ndests == 1u && seg1_ndests == 0u) {
            // Fast 1-follower unicast path: both payload and relay_unicast traverse NOC_UNICAST_WRITE_VC
            // in strict FIFO order without multicast VC locking.
            noc.async_write(
                CoreLocalMem<uint32_t>(l1_addr),
                UnicastEndpoint{},
                size_bytes,
                {},
                {.noc_x = seg0_x0, .noc_y = seg0_y0, .addr = l1_addr});
            valid_sem.relay_unicast(noc, recv_sem, seg0_x0, seg0_y0);
            noc.async_writes_flushed();
            return;
        }
        if (seg0_ndests > 0u) {
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(l1_addr),
                MulticastEndpoint{},
                size_bytes,
                seg0_ndests,
                {},
                {.noc_x_start = seg0_x0,
                 .noc_y_start = seg0_y0,
                 .noc_x_end = seg0_x1,
                 .noc_y_end = seg0_y1,
                 .addr = l1_addr},
                /*linked=*/true);
            valid_sem.relay_multicast(
                noc, recv_sem, seg0_x0, seg0_y0, seg0_x1, seg0_y1, seg0_ndests, /*linked=*/false);
        }
        if (seg1_ndests > 0u) {
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(l1_addr),
                MulticastEndpoint{},
                size_bytes,
                seg1_ndests,
                {},
                {.noc_x_start = seg1_x0,
                 .noc_y_start = seg1_y0,
                 .noc_x_end = seg1_x1,
                 .noc_y_end = seg1_y1,
                 .addr = l1_addr},
                /*linked=*/true);
            valid_sem.relay_multicast(
                noc, recv_sem, seg1_x0, seg1_y0, seg1_x1, seg1_y1, seg1_ndests, /*linked=*/false);
        }
        noc.async_writes_flushed();
    }
};

}  // namespace sol_reader_detail

void kernel_main() {
    using namespace sol_reader_detail;

    // Positional compile-time args: TensorAccessorArgs only.
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto gathered_k_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto gathered_v_args = TensorAccessorArgs<gathered_k_args.next_compile_time_args_offset()>();
    constexpr auto pooled_k_args = TensorAccessorArgs<gathered_v_args.next_compile_time_args_offset()>();
    constexpr auto pooled_v_args = TensorAccessorArgs<pooled_k_args.next_compile_time_args_offset()>();
    constexpr auto thresholds_args = TensorAccessorArgs<pooled_v_args.next_compile_time_args_offset()>();
    constexpr auto exact_mask_args = TensorAccessorArgs<thresholds_args.next_compile_time_args_offset()>();
    constexpr auto logical_n_args = TensorAccessorArgs<exact_mask_args.next_compile_time_args_offset()>();
    constexpr auto density_stats_args = TensorAccessorArgs<logical_n_args.next_compile_time_args_offset()>();

    // Named compile-time args.
    constexpr uint32_t NH = get_named_compile_time_arg_val("NH");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
    constexpr uint32_t Sq_chunk_t = get_named_compile_time_arg_val("Sq_chunk_t");
    constexpr uint32_t C_t = get_named_compile_time_arg_val("pooled_chunk_t");
    constexpr uint32_t kMaxExactBlocks = get_named_compile_time_arg_val("max_exact_blocks");
    constexpr uint32_t kMaxExactTiles = get_named_compile_time_arg_val("max_exact_tiles");
    constexpr uint32_t q_local_padded_Nt = get_named_compile_time_arg_val("q_local_padded_Nt");
    constexpr uint32_t gathered_padded_Nt = get_named_compile_time_arg_val("gathered_padded_Nt");
    constexpr uint32_t nb = get_named_compile_time_arg_val("nb");
    constexpr uint32_t nb_pad = get_named_compile_time_arg_val("nb_pad");
    constexpr uint32_t shard_pooled_Nt = get_named_compile_time_arg_val("shard_pooled_Nt");
    constexpr uint32_t pooled_total_Nt = get_named_compile_time_arg_val("pooled_total_Nt");
    constexpr uint32_t pooled_nh = get_named_compile_time_arg_val("pooled_nh");
    constexpr uint32_t pooled_v_head_offset = get_named_compile_time_arg_val("pooled_v_head_offset");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t resident_slots = get_named_compile_time_arg_val("resident_slots");
    constexpr uint32_t proxy_group_slots = get_named_compile_time_arg_val("proxy_group_slots");
    constexpr uint32_t logical_n_ct = get_named_compile_time_arg_val("logical_n");
    constexpr bool has_logical_n_tensor = get_named_compile_time_arg_val("has_logical_n_tensor") == 1;
    constexpr bool has_exact_block_mask = get_named_compile_time_arg_val("has_exact_block_mask") == 1;
    constexpr bool has_density_stats = get_named_compile_time_arg_val("has_density_stats") == 1;
    constexpr uint32_t thresholds_page_bytes = get_named_compile_time_arg_val("thresholds_page_bytes");
    constexpr uint32_t exact_mask_bytes = get_named_compile_time_arg_val("exact_mask_bytes");
    constexpr int32_t band = static_cast<int32_t>(get_named_compile_time_arg_val("band"));
    constexpr bool dense_prefix_queries = get_named_compile_time_arg_val("dense_prefix_queries") == 1;
    constexpr uint32_t num_sinks = get_named_compile_time_arg_val("num_sinks");
    constexpr uint32_t num_q_readers = get_named_compile_time_arg_val("num_q_readers");

    constexpr uint32_t cb_q_in = get_named_compile_time_arg_val("cb_q_in");
    constexpr uint32_t cb_kt_in = get_named_compile_time_arg_val("cb_kt_in");
    constexpr uint32_t cb_v_in = get_named_compile_time_arg_val("cb_v_in");
    constexpr uint32_t cb_proxy_scores = get_named_compile_time_arg_val("cb_proxy_scores");
    constexpr uint32_t cb_pooled_bias = get_named_compile_time_arg_val("cb_pooled_bias");
    constexpr uint32_t cb_key_bias = get_named_compile_time_arg_val("cb_key_bias");
    constexpr uint32_t cb_route_plan = get_named_compile_time_arg_val("cb_route_plan");
    constexpr uint32_t cb_thresholds = get_named_compile_time_arg_val("cb_thresholds");
    constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
    constexpr uint32_t cb_mcast_union = get_named_compile_time_arg_val("cb_mcast_union");
    constexpr uint32_t cb_exact_mask = get_named_compile_time_arg_val("cb_exact_mask");
    constexpr uint32_t mcast_ack_sem_id = get_named_compile_time_arg_val("mcast_ack_sem_id");
    constexpr uint32_t mcast_recv_sem_id = get_named_compile_time_arg_val("mcast_recv_sem_id");
    constexpr uint32_t mcast_valid_sem_id = get_named_compile_time_arg_val("mcast_valid_sem_id");

    constexpr uint32_t kC = C_t * 32;
    constexpr uint32_t num_pooled_chunks = (nb + kC - 1u) / kC;
    constexpr uint32_t shard_tokens = q_local_padded_Nt * 32;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t kKvSlotTiles = kMaxExactTiles * DHt;

    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_kt_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t q_barrier_raw = get_barrier_read_threshold<q_tile_bytes, num_q_readers>();
    constexpr uint32_t q_barrier_threshold = q_barrier_raw > 0u ? q_barrier_raw : 1u;

    // Common runtime args.
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    [[maybe_unused]] const uint32_t gathered_k_addr = get_common_arg_val<uint32_t>(3);
    [[maybe_unused]] const uint32_t gathered_v_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t pooled_k_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t pooled_v_addr = (pooled_v_head_offset != 0) ? pooled_k_addr : get_common_arg_val<uint32_t>(6);
    const uint32_t thresholds_addr = get_common_arg_val<uint32_t>(7);
    [[maybe_unused]] const uint32_t exact_mask_addr = get_common_arg_val<uint32_t>(8);
    [[maybe_unused]] const uint32_t logical_n_addr = get_common_arg_val<uint32_t>(9);
    [[maybe_unused]] const uint32_t density_stats_addr = get_common_arg_val<uint32_t>(10);
    const uint32_t my_ring_id = get_common_arg_val<uint32_t>(11);
    uint32_t active_ring_iter_mask = get_common_arg_val<uint32_t>(12);

    // Unpack pooled bias LUT (len = 0..64 -> bf16 ln(len)/scale, entry 0 = -30000 bf16).
    uint16_t bias_lut[kBlockTokens + 1];
    for (uint32_t w = 0; w < kBiasTableWords; ++w) {
        const uint32_t word = get_common_arg_val<uint32_t>(13u + w);
        const uint32_t i0 = 2u * w;
        const uint32_t i1 = i0 + 1u;
        if (i0 <= kBlockTokens) {
            bias_lut[i0] = static_cast<uint16_t>(word & 0xFFFFu);
        }
        if (i1 <= kBlockTokens) {
            bias_lut[i1] = static_cast<uint16_t>(word >> 16);
        }
    }
    const uint32_t neg_bf16 = static_cast<uint32_t>(bias_lut[0]);

    uint32_t sink_start[kMaxSinks];
    uint32_t sink_stop[kMaxSinks];
    for (uint32_t s = 0; s < num_sinks; ++s) {
        sink_start[s] = get_common_arg_val<uint32_t>(46u + 2u * s);
        sink_stop[s] = get_common_arg_val<uint32_t>(46u + 2u * s + 1u);
    }

    // Per-core runtime args.
    uint32_t argidx = 0;
    const uint32_t core_idx = get_arg_val<uint32_t>(argidx++);
    const uint32_t head_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t head_stride = get_arg_val<uint32_t>(argidx++);
    const uint32_t q_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t q_stride = get_arg_val<uint32_t>(argidx++);
    const uint32_t waves_per_pass = get_arg_val<uint32_t>(argidx++);
    const uint32_t mc_meta = get_arg_val<uint32_t>(argidx++);
    const uint32_t mc_leader = get_arg_val<uint32_t>(argidx++);
    const uint32_t mc_seg0 = get_arg_val<uint32_t>(argidx++);
    const uint32_t mc_seg1 = get_arg_val<uint32_t>(argidx++);
    const bool mcast_enabled = (mc_meta & 1u) != 0u;
    const bool mcast_is_leader = ((mc_meta >> 1u) & 1u) != 0u;
    const uint32_t mcast_n_followers = (mc_meta >> 2u) & 0x3Fu;
    const uint32_t mcast_local_idx = (mc_meta >> 8u) & 0x3Fu;
    const uint32_t mcast_leader_x = mc_leader & 0xFFu;
    const uint32_t mcast_leader_y = (mc_leader >> 8u) & 0xFFu;

    RingSDPAOpReceiver fused_op_receiver;
    if constexpr (ring_size > 1) {
        fused_op_receiver = RingSDPAOpReceiver(/*wait_for_op_signal=*/true, argidx);
    }
    const auto ring_seq_start = fused_op_receiver.seq;

    Noc noc;

    // Permanent scratchpad address for 16-byte head-group exact-union exchange (identical L1 addr on all cores).
    CircularBuffer cb_mu(cb_mcast_union);
    cb_mu.reserve_back(1);
    const uint32_t mcast_union_addr = cb_mu.get_write_ptr();

    Semaphore<> mcast_ack_sem(mcast_ack_sem_id);
    Semaphore<> mcast_recv_sem(mcast_recv_sem_id);

    const McastSender mcast_sender{
        .seg0_x0 = mc_seg0 & 0xFFu,
        .seg0_y0 = (mc_seg0 >> 8u) & 0xFFu,
        .seg0_x1 = (mc_seg0 >> 16u) & 0xFFu,
        .seg0_y1 = (mc_seg0 >> 24u) & 0xFFu,
        .seg0_ndests = (mc_meta >> 16u) & 0xFFu,
        .seg1_x0 = mc_seg1 & 0xFFu,
        .seg1_y0 = (mc_seg1 >> 8u) & 0xFFu,
        .seg1_x1 = (mc_seg1 >> 16u) & 0xFFu,
        .seg1_y1 = (mc_seg1 >> 24u) & 0xFFu,
        .seg1_ndests = (mc_meta >> 24u) & 0xFFu,
        .valid_sem_id = mcast_valid_sem_id,
        .recv_sem_id = mcast_recv_sem_id,
    };

    // Resolve live logical_n (from DRAM tensor if provided) and publish to Compute via cb_meta.
    uint32_t logical_n = logical_n_ct;
    if constexpr (has_logical_n_tensor) {
        CircularBuffer meta_cb(cb_meta);
        meta_cb.reserve_back(1);
        const uint32_t meta_addr = meta_cb.get_write_ptr();
        const uint32_t raw_n = trace_metadata::read_metadata_scalar_u32(noc, logical_n_args, logical_n_addr, meta_addr);
        const uint32_t max_n = shard_tokens * ring_size;
        logical_n = raw_n > max_n ? max_n : raw_n;
        const uint32_t logical_nt = (logical_n + 31u) / 32u;
        if constexpr (ring_size == 1) {
            active_ring_iter_mask = (logical_n > 0u) ? 1u : 0u;
        } else {
            auto seq = ring_seq_start;
            auto noop = [](uint32_t, uint32_t) {};
            active_ring_iter_mask = 0u;
            for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
                const uint32_t rid = seq.get_next_ring_id(noop);
                if (rid * shard_tokens < logical_n) {
                    active_ring_iter_mask |= (1u << ring_iter);
                }
            }
        }
        CoreLocalMem<volatile uint32_t> meta_words(meta_addr);
        meta_words[0] = logical_n;
        meta_words[1] = logical_nt;
        meta_words[2] = active_ring_iter_mask;
        const uint32_t meta_flush = meta_words[2];
        (void)meta_flush;
        meta_cb.push_back(1);
    }

    // Load exact_block_mask once into L1 if present.
    [[maybe_unused]] const volatile tt_l1_ptr uint32_t* exact_mask_l1 = nullptr;
    if constexpr (has_exact_block_mask) {
        const uint32_t em_addr = CircularBuffer(cb_exact_mask).get_write_ptr();
        const auto em_reader = TensorAccessor(exact_mask_args, exact_mask_addr);
        noc.async_read(em_reader, CoreLocalMem<uint32_t>(em_addr), exact_mask_bytes, {.page_id = 0}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        exact_mask_l1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(em_addr);
    }

    // Tensor accessors and shapes.
    const auto q_generator =
        PaddedAddrGenerator(TensorAccessor(q_args, q_addr), StaticTensorTileShape<1, NH, q_local_padded_Nt, DHt>());
    const auto local_k_reader = TensorAccessor(k_args, k_addr);
    const auto local_v_reader = TensorAccessor(v_args, v_addr);
    [[maybe_unused]] const auto gathered_k_reader = [&]() {
        if constexpr (ring_size > 1) {
            return TensorAccessor(gathered_k_args, gathered_k_addr);
        } else {
            return local_k_reader;
        }
    }();
    [[maybe_unused]] const auto gathered_v_reader = [&]() {
        if constexpr (ring_size > 1) {
            return TensorAccessor(gathered_v_args, gathered_v_addr);
        } else {
            return local_v_reader;
        }
    }();
    const StaticTensorTileShape<1, NH, q_local_padded_Nt, DHt> local_kv_shape;
    [[maybe_unused]] const StaticTensorTileShape<1, NH, gathered_padded_Nt, DHt> gathered_kv_shape;
    const auto pooled_k_generator = PaddedAddrGenerator(
        TensorAccessor(pooled_k_args, pooled_k_addr), StaticTensorTileShape<1, pooled_nh, pooled_total_Nt, DHt>());
    const auto pooled_v_generator = PaddedAddrGenerator(
        TensorAccessor(pooled_v_args, pooled_v_addr), StaticTensorTileShape<1, pooled_nh, pooled_total_Nt, DHt>());
    const auto thresholds_reader = TensorAccessor(thresholds_args, thresholds_addr);

    const auto block_overlaps_sink = [&](uint32_t tok_start, uint32_t len) -> bool {
        if (len == 0u || num_sinks == 0u) {
            return false;
        }
        const uint32_t tok_end = tok_start + len;
        for (uint32_t s = 0; s < num_sinks; ++s) {
            if (tok_start < sink_stop[s] && tok_end > sink_start[s]) {
                return true;
            }
        }
        return false;
    };

    uint32_t kept_cells = 0u;
    uint32_t total_cells = 0u;
    bool ring_arrived_all = false;

    const uint32_t thresh_l1_addr = CircularBuffer(cb_thresholds).get_write_ptr();
    const volatile tt_l1_ptr uint32_t* thresh_bits_l1 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(thresh_l1_addr);

    const uint32_t n_passes = sol_work::compute_head_n_passes(nb, q_stride, resident_slots);
    const uint32_t q_count = sol_work::compute_core_total_q(nb, q_start, q_stride, n_passes, waves_per_pass);

#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    auto read_clk = []() -> uint32_t {
        return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    };
    uint64_t prof_ring_wait = 0, prof_kc_vc = 0, prof_route = 0, prof_res_k = 0, prof_fetch_k = 0, prof_res_v = 0,
             prof_fetch_v = 0, prof_batches = 0, prof_blocks = 0;
#endif

    for (uint32_t h = head_start; h < NH; h += head_stride) {
        if (q_count == 0u) {
            continue;
        }

        // Load head h's thresholds page ([nb_pad] float32 raw dot-product units) once per head.
        noc.async_read(
            thresholds_reader, CoreLocalMem<uint32_t>(thresh_l1_addr), thresholds_page_bytes, {.page_id = h}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t pass = 0; pass < n_passes; ++pass) {
            uint16_t pass_qbs[kMaxResidentSlots];
            const uint32_t n_res =
                sol_work::build_pass_qbs(nb, q_start, q_stride, n_passes, waves_per_pass, pass, pass_qbs);
            if (n_res == 0u) {
                continue;
            }

            // Precompute per-slot Q metadata and load Q blocks into cb_q_in once for this pass.
            uint32_t slot_q_global_blk[kMaxResidentSlots];
            bool slot_live_q[kMaxResidentSlots];
            bool slot_force_all[kMaxResidentSlots];
            Bf16Threshold slot_thresh[kMaxResidentSlots];

            for (uint32_t g = 0; g < n_res; ++g) {
                const uint32_t qb = static_cast<uint32_t>(pass_qbs[g]);
                slot_q_global_blk[g] = my_ring_id * nb + qb;
                const uint32_t q_len =
                    sparse_blocks::geometric_len<kBlockTokens>(shard_tokens, logical_n, nb, my_ring_id, qb);
                slot_live_q[g] = (q_len > 0u);
                const bool is_sink_q =
                    dense_prefix_queries && block_overlaps_sink(my_ring_id * shard_tokens + qb * kBlockTokens, q_len);
                bool em_q = false;
                if constexpr (has_exact_block_mask) {
                    em_q = (exact_mask_l1[my_ring_id * nb_pad + qb] != 0u);
                }
                slot_force_all[g] = is_sink_q || em_q;
                slot_thresh[g] = make_bf16_threshold(thresh_bits_l1[qb]);

                const Slice q_slice(0, h, qb * Sq_chunk_t, qb * Sq_chunk_t + Sq_chunk_t, 0, DHt);
                read_block(q_generator, q_slice, q_local_padded_Nt, cb_q_in, q_tile_bytes, false, q_barrier_threshold);
            }
            if (n_res < resident_slots) {
                const uint32_t pad_tiles = (resident_slots - n_res) * q_chunk_tiles;
                CircularBuffer cb_q(cb_q_in);
                cb_q.reserve_back(pad_tiles);
                cb_q.push_back(pad_tiles);
            }

            // Stream shards in RingIdSequencer order (overlap with ring all-gather on pass 0).
            auto ring_seq_replay = ring_seq_start;
            for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
                uint32_t ring_id = 0u;
                if constexpr (ring_size > 1) {
                    if (!ring_arrived_all) {
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                        const uint32_t t_rw = read_clk();
#endif
                        ring_id = fused_op_receiver.get_next_ring_id_and_sync();
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                        prof_ring_wait += static_cast<uint32_t>(read_clk() - t_rw);
#endif
                    } else {
                        ring_id = ring_seq_replay.get_next_ring_id([](uint32_t, uint32_t) {});
                    }
                }
                if (((active_ring_iter_mask >> ring_iter) & 1u) == 0u) {
                    continue;
                }

                const bool source_is_local = (ring_size == 1) || (ring_id == my_ring_id);
                const uint32_t kv_shard_row0 = source_is_local ? 0u : (ring_id * q_local_padded_Nt);
                const uint32_t pooled_shard_row0 = ring_id * shard_pooled_Nt;

                for (uint32_t pc = 0; pc < num_pooled_chunks; ++pc) {
                    const uint32_t blk_start = pc * kC;
                    const uint32_t rem_blocks = nb - blk_start;
                    const uint32_t active_blocks = rem_blocks < kC ? rem_blocks : kC;
                    const uint32_t active_t = (active_blocks + 31u) / 32u;

                    // 1. Push KC[ring_id, pc] (transposed) into cb_kt_in; on leader, push to own compute
                    //    immediately and prefetch VC DRAM reads behind KC multicast + chunk metadata precompute.
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                    const uint32_t t_kv_c = read_clk();
#endif
                    const uint32_t p_row0 = pooled_shard_row0 + pc * C_t;
                    const Slice pk_slice(0, h, p_row0, p_row0 + active_t, 0, DHt);
                    const Slice pv_slice(0, h + pooled_v_head_offset, p_row0, p_row0 + active_t, 0, DHt);
                    CircularBuffer cb_kt(cb_kt_in);
                    CircularBuffer cb_v(cb_v_in);
                    bool vc_prefetched = false;
                    uint32_t v_addr_cb = 0u;
                    {
                        cb_kt.reserve_back(kKvSlotTiles);
                        const uint32_t kt_addr = cb_kt.get_write_ptr();
                        if (!mcast_enabled || mcast_is_leader) {
                            fetch_block(
                                pooled_k_generator, pk_slice, pooled_total_Nt, cb_kt_in, kt_addr, k_tile_bytes, true);
                            cb_kt.push_back(kKvSlotTiles);
                            if (mcast_enabled) {
                                if (cb_v.pages_reservable_at_back(kKvSlotTiles)) {
                                    cb_v.reserve_back(kKvSlotTiles);
                                    v_addr_cb = cb_v.get_write_ptr();
                                    pooled_v_generator.issue_reads(
                                        pv_slice,
                                        pooled_total_Nt,
                                        cb_v_in,
                                        v_addr_cb,
                                        DHt * v_tile_bytes,
                                        v_tile_bytes,
                                        0);
                                    noc.write_zeros_l1_barrier();
                                    vc_prefetched = true;
                                }
                                mcast_ack_sem.wait(mcast_n_followers);
                                mcast_ack_sem.set(0u);
                                mcast_sender.send(noc, kt_addr, active_t * DHt * k_tile_bytes);
                            }
                        } else {
                            mcast_ack_sem.up(noc, mcast_leader_x, mcast_leader_y, 1u);
                            mcast_recv_sem.wait(1u);
                            mcast_recv_sem.set(0u);
                            cb_kt.push_back(kKvSlotTiles);
                        }
                    }
                    uint8_t chunk_len[kC];
                    uint16_t chunk_len_bias[kC];
                    uint32_t chunk_valid_bits[4] = {0u, 0u, 0u, 0u};
                    uint32_t chunk_forced_bits[4] = {0u, 0u, 0u, 0u};
                    uint32_t chunk_valid_count = 0u;
                    const uint32_t shard_tok_base = ring_id * shard_tokens;
                    const uint32_t chunk_global_blk0 = ring_id * nb + blk_start;
                    const bool chunk_all_full =
                        (active_blocks > 0u) &&
                        (sparse_blocks::geometric_len<kBlockTokens>(
                             shard_tokens, logical_n, nb, ring_id, blk_start + active_blocks - 1u) == kBlockTokens);
                    {
                        if (!mcast_enabled || mcast_is_leader) {
                            if (!vc_prefetched) {
                                cb_v.reserve_back(kKvSlotTiles);
                                v_addr_cb = cb_v.get_write_ptr();
                                pooled_v_generator.issue_reads(
                                    pv_slice,
                                    pooled_total_Nt,
                                    cb_v_in,
                                    v_addr_cb,
                                    DHt * v_tile_bytes,
                                    v_tile_bytes,
                                    0);
                            }
                        } else {
                            cb_v.reserve_back(kKvSlotTiles);
                            mcast_ack_sem.up(noc, mcast_leader_x, mcast_leader_y, 1u);
                        }
                        // Precompute packed valid/forced bitmasks (and partial-chunk lengths/biases) while VC is in flight.
                        if (chunk_all_full) {
                            chunk_valid_count = active_blocks;
                            for (uint32_t ti = 0; ti < active_t; ++ti) {
                                const uint32_t rem = active_blocks - (ti << 5);
                                chunk_valid_bits[ti] = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
                            }
                            if constexpr (num_sinks > 0u) {
                                const uint32_t tok0 = shard_tok_base + blk_start * kBlockTokens;
                                const uint32_t tok_end = tok0 + active_blocks * kBlockTokens;
                                for (uint32_t s = 0; s < num_sinks; ++s) {
                                    if (sink_start[s] < sink_stop[s] && sink_stop[s] > tok0 && sink_start[s] < tok_end) {
                                        const uint32_t t_lo =
                                            (sink_start[s] > tok0) ? ((sink_start[s] - tok0) >> 6) : 0u;
                                        const uint32_t t_hi = (sink_stop[s] < tok_end)
                                                                  ? ((sink_stop[s] - 1u - tok0) >> 6)
                                                                  : (active_blocks - 1u);
                                        or_range_bits(chunk_forced_bits, active_t, t_lo, t_hi);
                                    }
                                }
                            }
                            if constexpr (has_exact_block_mask) {
                                const uint32_t em_base = ring_id * nb_pad + blk_start;
                                for (uint32_t t = 0; t < active_blocks; ++t) {
                                    if (exact_mask_l1[em_base + t] != 0u) {
                                        chunk_forced_bits[t >> 5] |= (1u << (t & 31u));
                                    }
                                }
                            }
                        } else {
                            for (uint32_t t = 0; t < active_blocks; ++t) {
                                const uint32_t kb = blk_start + t;
                                const uint32_t len_t = sparse_blocks::geometric_len<kBlockTokens>(
                                    shard_tokens, logical_n, nb, ring_id, kb);
                                chunk_len[t] = static_cast<uint8_t>(len_t);
                                chunk_len_bias[t] = bias_lut[len_t];
                                if (len_t > 0u) {
                                    const uint32_t w = t >> 5;
                                    const uint32_t bit = 1u << (t & 31u);
                                    chunk_valid_bits[w] |= bit;
                                    ++chunk_valid_count;
                                    bool fk = block_overlaps_sink(shard_tok_base + kb * kBlockTokens, len_t);
                                    if constexpr (has_exact_block_mask) {
                                        fk = fk || (exact_mask_l1[ring_id * nb_pad + kb] != 0u);
                                    }
                                    if (fk) {
                                        chunk_forced_bits[w] |= bit;
                                    }
                                }
                            }
                        }
                        if (!mcast_enabled || mcast_is_leader) {
                            noc.async_read_barrier();
                            noc.write_zeros_l1_barrier();
                            cb_v.push_back(kKvSlotTiles);
                            if (mcast_enabled) {
                                mcast_ack_sem.wait(mcast_n_followers);
                                mcast_ack_sem.set(0u);
                                mcast_sender.send(noc, v_addr_cb, active_t * DHt * v_tile_bytes);
                            }
                        } else {
                            mcast_recv_sem.wait(1u);
                            mcast_recv_sem.set(0u);
                            cb_v.push_back(kKvSlotTiles);
                        }
                    }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                    prof_kc_vc += static_cast<uint32_t>(read_clk() - t_kv_c);
                    const uint32_t t_rt = read_clk();
#endif

                    // 2a-2c. Route slots in Step 1+3 sub-groups of proxy_group_slots so cb_qkt_im stays compact.
                    uint32_t union_exact_bits[4] = {0u, 0u, 0u, 0u};
                    uint32_t slot_exact_bits[kMaxResidentSlots][4];

                    CircularBuffer cb_ps(cb_proxy_scores);
                    CircularBuffer cb_rp(cb_route_plan);
                    CircularBuffer cb_pb(cb_pooled_bias);
                    for (uint32_t pg0 = 0; pg0 < n_res; pg0 += proxy_group_slots) {
                        const uint32_t n_pg =
                            (n_res - pg0 < proxy_group_slots) ? (n_res - pg0) : proxy_group_slots;
                        const bool is_last_pg = (pg0 + n_pg >= n_res);
                        uint32_t sub_has_approx_mask = 0u;
                        uint32_t pb_pushed_mask = 0u;

                        for (uint32_t lg = 0; lg < n_pg; ++lg) {
                            const uint32_t g = pg0 + lg;
                            uint32_t band_lo = active_blocks;
                            uint32_t band_hi = 0u;
                            if constexpr (band >= 0) {
                                const int32_t qg = static_cast<int32_t>(slot_q_global_blk[g]);
                                const int32_t lo_g = qg - band;
                                const int32_t hi_g = qg + band;
                                const int32_t c0 = static_cast<int32_t>(chunk_global_blk0);
                                const int32_t c1 = c0 + static_cast<int32_t>(active_blocks) - 1;
                                if (hi_g >= c0 && lo_g <= c1) {
                                    band_lo = (lo_g > c0) ? static_cast<uint32_t>(lo_g - c0) : 0u;
                                    band_hi = (hi_g < c1) ? static_cast<uint32_t>(hi_g - c0) : (active_blocks - 1u);
                                }
                            }

                            cb_ps.wait_front(C_t);
                            invalidate_l1_cache();
                            const bool has_approx = route_slot_from_proxy<has_density_stats>(
                                cb_ps.get_read_ptr(),
                                active_t,
                                chunk_valid_bits,
                                chunk_forced_bits,
                                chunk_valid_count,
                                slot_live_q[g],
                                slot_force_all[g],
                                slot_thresh[g],
                                band_lo,
                                band_hi,
                                slot_exact_bits[g],
                                union_exact_bits,
                                kept_cells,
                                total_cells);
                            cb_ps.pop_front(C_t);
                            if (has_approx) {
                                sub_has_approx_mask |= (1u << lg);
                                // Overlap first 2 pooled-bias writes with Compute's remaining Step 1b slots.
                                if (cb_pb.pages_reservable_at_back(C_t)) {
                                    cb_pb.reserve_back(C_t);
                                    write_pooled_bias_row0(
                                        cb_pb.get_write_ptr(),
                                        active_t,
                                        active_blocks,
                                        chunk_all_full,
                                        chunk_valid_bits,
                                        chunk_len_bias,
                                        slot_exact_bits[g],
                                        neg_bf16);
                                    cb_pb.push_back(C_t);
                                    pb_pushed_mask |= (1u << lg);
                                }
                            }
                        }

                        // 2a-bis. On the last sub-group, all n_res slots have been routed: perform sub-group
                        // exact-union all-reduce (16 bytes) so leader & followers stream identical exact batches.
                        if (is_last_pg && mcast_enabled) {
                            CoreLocalMem<volatile uint32_t> u_mem(mcast_union_addr);
                            if (mcast_is_leader) {
                                mcast_ack_sem.wait(mcast_n_followers);
                                mcast_ack_sem.set(0u);
                                invalidate_l1_cache();
                                for (uint32_t fg = 1u; fg <= mcast_n_followers; ++fg) {
                                    for (uint32_t w = 0; w < 4u; ++w) {
                                        union_exact_bits[w] |= u_mem[fg * 4u + w];
                                    }
                                }
                                for (uint32_t w = 0; w < 4u; ++w) {
                                    u_mem[w] = union_exact_bits[w];
                                }
                                const uint32_t u_flush = u_mem[3];
                                (void)u_flush;
                                mcast_sender.send(noc, mcast_union_addr, 16u);
                            } else {
                                for (uint32_t w = 0; w < 4u; ++w) {
                                    u_mem[w] = union_exact_bits[w];
                                }
                                const uint32_t u_flush = u_mem[3];
                                (void)u_flush;
                                noc.async_write(
                                    CoreLocalMem<uint32_t>(mcast_union_addr),
                                    UnicastEndpoint{},
                                    16u,
                                    {},
                                    {.noc_x = mcast_leader_x,
                                     .noc_y = mcast_leader_y,
                                     .addr = mcast_union_addr + mcast_local_idx * 16u});
                                noc.async_writes_flushed();
                                mcast_ack_sem.up(noc, mcast_leader_x, mcast_leader_y, 1u);
                                mcast_recv_sem.wait(1u);
                                mcast_recv_sem.set(0u);
                                invalidate_l1_cache();
                                for (uint32_t w = 0; w < 4u; ++w) {
                                    union_exact_bits[w] = u_mem[w];
                                }
                            }
                        }

                        // Publish sub-group approx mask (and full exact routing plan on the last sub-group).
                        {
                            cb_rp.reserve_back(1);
                            CoreLocalMem<volatile uint32_t> plan(cb_rp.get_write_ptr());
                            plan[0] = sub_has_approx_mask;
                            if (is_last_pg) {
                                for (uint32_t w = 0; w < 4; ++w) {
                                    plan[1u + w] = union_exact_bits[w];
                                }
                                for (uint32_t g = 0; g < n_res; ++g) {
                                    for (uint32_t w = 0; w < 4; ++w) {
                                        plan[5u + g * 4u + w] = slot_exact_bits[g][w];
                                    }
                                }
                                const uint32_t plan_flush = plan[4u + n_res * 4u];
                                (void)plan_flush;
                            } else {
                                const uint32_t plan_flush = plan[0];
                                (void)plan_flush;
                            }
                            cb_rp.push_back(1);
                        }

                        // Generate row-0 pooled bias tiles for any remaining approx slots in this sub-group.
                        const uint32_t pb_rem_mask = sub_has_approx_mask & ~pb_pushed_mask;
                        if (pb_rem_mask != 0u) {
                            for (uint32_t lg = 0; lg < n_pg; ++lg) {
                                if (((pb_rem_mask >> lg) & 1u) == 0u) {
                                    continue;
                                }
                                cb_pb.reserve_back(C_t);
                                write_pooled_bias_row0(
                                    cb_pb.get_write_ptr(),
                                    active_t,
                                    active_blocks,
                                    chunk_all_full,
                                    chunk_valid_bits,
                                    chunk_len_bias,
                                    slot_exact_bits[pg0 + lg],
                                    neg_bf16);
                                cb_pb.push_back(C_t);
                            }
                        }
                    }

                    // 2d. Immediately stream exact K/V batches (overlaps Compute Step 3 approx softmax!).
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                    prof_route += static_cast<uint32_t>(read_clk() - t_rt);
#endif
                    ExactBatchPlan<kMaxExactBlocks> plans[2];
                    uint32_t cur = 0u;
                    const auto prepare_batch = [&](ExactBatchPlan<kMaxExactBlocks>& pl) {
                        pl.nb_blk =
                            sol_next_exact_batch<kMaxExactBlocks>(union_exact_bits, active_blocks, cur, pl.batch_t);
                        if (chunk_all_full) {
                            for (uint32_t j = 0; j < pl.nb_blk; ++j) {
                                pl.blk_col0[j] = static_cast<uint8_t>(j * kBlockTiles);
                                pl.blk_tiles[j] = static_cast<uint8_t>(kBlockTiles);
                            }
                            pl.batch_tiles = pl.nb_blk * kBlockTiles;
                            pl.n_bias = 0u;
                            return;
                        }
                        uint32_t batch_tiles = 0u;
                        uint32_t n_bias = 0u;
                        for (uint32_t j = 0; j < pl.nb_blk; ++j) {
                            const uint32_t len_j = static_cast<uint32_t>(chunk_len[pl.batch_t[j]]);
                            const uint32_t bt = (len_j + 31u) >> 5;
                            pl.blk_col0[j] = static_cast<uint8_t>(batch_tiles);
                            pl.blk_tiles[j] = static_cast<uint8_t>(bt);
                            if ((len_j & 31u) != 0u) {
                                pl.bias_real_cols[n_bias++] = static_cast<uint8_t>(len_j & 31u);
                            }
                            batch_tiles += bt;
                        }
                        pl.batch_tiles = batch_tiles;
                        pl.n_bias = n_bias;
                    };

                    const uint32_t local_h_base = local_kv_shape.id_of(0, h, 0, 0);
                    const uint32_t gathered_h_base = gathered_kv_shape.id_of(0, h, 0, 0);

                    const auto launch_k_reads = [&](const ExactBatchPlan<kMaxExactBlocks>& bpl, uint32_t dst_base) {
                        if constexpr (ring_size == 1) {
                            issue_k_reads_noinline<DHt, k_tile_bytes, kMaxExactBlocks>(
                                noc, local_k_reader, local_h_base, kv_shard_row0, blk_start, bpl, dst_base);
                        } else if (source_is_local) {
                            issue_k_reads_noinline<DHt, k_tile_bytes, kMaxExactBlocks>(
                                noc, local_k_reader, local_h_base, kv_shard_row0, blk_start, bpl, dst_base);
                        } else {
                            issue_k_reads_noinline<DHt, k_tile_bytes, kMaxExactBlocks>(
                                noc, gathered_k_reader, gathered_h_base, kv_shard_row0, blk_start, bpl, dst_base);
                        }
                    };

                    const auto launch_v_reads = [&](const ExactBatchPlan<kMaxExactBlocks>& bpl, uint32_t dst_base) {
                        if constexpr (ring_size == 1) {
                            issue_v_reads_noinline<DHt, v_tile_bytes, kMaxExactBlocks>(
                                noc, local_v_reader, local_h_base, kv_shard_row0, blk_start, bpl, dst_base);
                        } else if (source_is_local) {
                            issue_v_reads_noinline<DHt, v_tile_bytes, kMaxExactBlocks>(
                                noc, local_v_reader, local_h_base, kv_shard_row0, blk_start, bpl, dst_base);
                        } else {
                            issue_v_reads_noinline<DHt, v_tile_bytes, kMaxExactBlocks>(
                                noc, gathered_v_reader, gathered_h_base, kv_shard_row0, blk_start, bpl, dst_base);
                        }
                    };

                    uint32_t pidx = 0u;
                    prepare_batch(plans[0]);
                    bool k_prefetched = false;
                    uint32_t kt_base = 0u;
                    while (plans[pidx].nb_blk > 0u) {
                        const ExactBatchPlan<kMaxExactBlocks>& pl = plans[pidx];
                        const uint32_t next_pidx = pidx ^ 1u;
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                        ++prof_batches;
                        prof_blocks += pl.nb_blk;
#endif
                        bool v_prefetched = false;
                        uint32_t v_base = 0u;

                        // Fetch K (transposed tile order [d * batch_tiles + col]) into cb_kt_in.
                        // On leader: push to own compute immediately, then prefetch V DRAM reads while waiting
                        // for follower acks and multicasting K.
                        {
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                            const uint32_t t_rk = read_clk();
#endif
                            if (!mcast_enabled || mcast_is_leader) {
                                if (!k_prefetched) {
                                    cb_kt.reserve_back(kKvSlotTiles);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                    const uint32_t t_fk0 = read_clk();
                                    prof_res_k += static_cast<uint32_t>(t_fk0 - t_rk);
#endif
                                    kt_base = cb_kt.get_write_ptr();
                                    launch_k_reads(pl, kt_base);
                                }
                                k_prefetched = false;
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                const uint32_t t_fk = read_clk();
#endif
                                noc.async_read_barrier();
                                cb_kt.push_back(kKvSlotTiles);
                                if (mcast_enabled) {
                                    if (cb_v.pages_reservable_at_back(kKvSlotTiles)) {
                                        cb_v.reserve_back(kKvSlotTiles);
                                        v_base = cb_v.get_write_ptr();
                                        launch_v_reads(pl, v_base);
                                        v_prefetched = true;
                                    }
                                    mcast_ack_sem.wait(mcast_n_followers);
                                    mcast_ack_sem.set(0u);
                                    mcast_sender.send(noc, kt_base, pl.batch_tiles * DHt * k_tile_bytes);
                                }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                prof_fetch_k += static_cast<uint32_t>(read_clk() - t_fk);
#endif
                            } else {
                                cb_kt.reserve_back(kKvSlotTiles);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                const uint32_t t_fk = read_clk();
                                prof_res_k += static_cast<uint32_t>(t_fk - t_rk);
#endif
                                mcast_ack_sem.up(noc, mcast_leader_x, mcast_leader_y, 1u);
                                mcast_recv_sem.wait(1u);
                                mcast_recv_sem.set(0u);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                prof_fetch_k += static_cast<uint32_t>(read_clk() - t_fk);
#endif
                                cb_kt.push_back(kKvSlotTiles);
                            }
                        }

                        // Fetch V ([col * DHt + d]) into cb_v_in, hiding next-batch prep behind V DRAM reads,
                        // and on leader prefetching next batch's K behind V multicast when cb_kt has space.
                        {
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                            const uint32_t t_rv = read_clk();
#endif
                            if (!mcast_enabled || mcast_is_leader) {
                                if (!v_prefetched) {
                                    cb_v.reserve_back(kKvSlotTiles);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                    const uint32_t t_fv0 = read_clk();
                                    prof_res_v += static_cast<uint32_t>(t_fv0 - t_rv);
#endif
                                    v_base = cb_v.get_write_ptr();
                                    launch_v_reads(pl, v_base);
                                }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                const uint32_t t_fv = read_clk();
#endif
                                // Overlap next batch metadata computation while V reads are in flight.
                                prepare_batch(plans[next_pidx]);
                                noc.async_read_barrier();
                                cb_v.push_back(kKvSlotTiles);
                                if (mcast_enabled) {
                                    if (plans[next_pidx].nb_blk > 0u && pl.n_bias == 0u &&
                                        cb_kt.pages_reservable_at_back(kKvSlotTiles)) {
                                        cb_kt.reserve_back(kKvSlotTiles);
                                        kt_base = cb_kt.get_write_ptr();
                                        launch_k_reads(plans[next_pidx], kt_base);
                                        k_prefetched = true;
                                    }
                                    mcast_ack_sem.wait(mcast_n_followers);
                                    mcast_ack_sem.set(0u);
                                    mcast_sender.send(noc, v_base, pl.batch_tiles * DHt * v_tile_bytes);
                                }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                prof_fetch_v += static_cast<uint32_t>(read_clk() - t_fv);
#endif
                            } else {
                                cb_v.reserve_back(kKvSlotTiles);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                const uint32_t t_fv = read_clk();
                                prof_res_v += static_cast<uint32_t>(t_fv - t_rv);
#endif
                                mcast_ack_sem.up(noc, mcast_leader_x, mcast_leader_y, 1u);
                                prepare_batch(plans[next_pidx]);
                                mcast_recv_sem.wait(1u);
                                mcast_recv_sem.set(0u);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
                                prof_fetch_v += static_cast<uint32_t>(read_clk() - t_fv);
#endif
                                cb_v.push_back(kKvSlotTiles);
                            }
                        }

                        // Generate key-bias tile for the partial-tile tail block (at most one per sequence).
                        if (pl.n_bias > 0u) {
                            CircularBuffer cb_kb(cb_key_bias);
                            cb_kb.reserve_back(1u);
                            generate_key_bias_tile(noc, cb_kb.get_write_ptr(), pl.bias_real_cols[0], neg_bf16);
                            noc.async_read_barrier();
                            cb_kb.push_back(1u);
                        }

                        pidx = next_pidx;
                    }
                }
            }
            ring_arrived_all = true;
        }
    }

    // Write per-core {kept_cells, total_cells} to density_stats row core_idx if requested.
    if constexpr (has_density_stats) {
        CircularBuffer meta_cb(cb_meta);
        meta_cb.reserve_back(1);
        const uint32_t meta_addr = meta_cb.get_write_ptr();
        CoreLocalMem<volatile uint32_t> stats(meta_addr);
        stats[0] = kept_cells;
        stats[1] = total_cells;
        const uint32_t stats_flush = stats[1];
        (void)stats_flush;
        const auto ds_writer = TensorAccessor(density_stats_args, density_stats_addr);
        noc.async_write(
            CoreLocalMem<uint32_t>(meta_addr), ds_writer, 2u * sizeof(uint32_t), {}, {.page_id = core_idx});
        noc.async_write_barrier();
    }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    DeviceTimestampedData("R_RING_WAIT", prof_ring_wait);
    DeviceTimestampedData("R_KC_VC", prof_kc_vc);
    DeviceTimestampedData("R_ROUTE", prof_route);
    DeviceTimestampedData("R_RES_K", prof_res_k);
    DeviceTimestampedData("R_FETCH_K", prof_fetch_k);
    DeviceTimestampedData("R_RES_V", prof_res_v);
    DeviceTimestampedData("R_FETCH_V", prof_fetch_v);
    DeviceTimestampedData("R_BATCHES", prof_batches);
    DeviceTimestampedData("R_BLOCKS", prof_blocks);
#endif
}
