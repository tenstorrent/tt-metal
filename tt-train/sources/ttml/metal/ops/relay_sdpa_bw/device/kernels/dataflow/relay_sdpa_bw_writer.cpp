// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/kernels/dataflow/relay_dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/relay_schedule.hpp"

namespace {

namespace cb = ttml::metal::ops::relay_sdpa_bw::cb;
using ttml::metal::ops::relay_sdpa_bw::BlockPair;
using ttml::metal::ops::relay_sdpa_bw::kNoCore;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;

constexpr uint32_t kCores = get_compile_time_arg_val(0);
constexpr uint32_t Wt = get_compile_time_arg_val(1);
constexpr uint32_t Bt = get_compile_time_arg_val(2);
constexpr uint32_t kReadySem[2] = {get_compile_time_arg_val(3), get_compile_time_arg_val(4)};
constexpr uint32_t kEndpointSem[2] = {get_compile_time_arg_val(5), get_compile_time_arg_val(6)};
constexpr uint32_t kSpillDoneSem = get_compile_time_arg_val(7);
constexpr uint32_t kPublishSrcSem = get_compile_time_arg_val(8);
constexpr auto kKeyArgs = TensorAccessorArgs<9>();
constexpr auto kValueArgs = TensorAccessorArgs<kKeyArgs.next_compile_time_args_offset()>();
constexpr auto kGradKeyArgs = TensorAccessorArgs<kValueArgs.next_compile_time_args_offset()>();
constexpr auto kGradValueArgs = TensorAccessorArgs<kGradKeyArgs.next_compile_time_args_offset()>();
constexpr auto kGradKeyPartialArgs = TensorAccessorArgs<kGradValueArgs.next_compile_time_args_offset()>();
constexpr auto kGradValuePartialArgs = TensorAccessorArgs<kGradKeyPartialArgs.next_compile_time_args_offset()>();

constexpr uint32_t kRowTiles = Bt * Wt;
constexpr RelaySchedule kSched(kCores);
constexpr uint32_t kSeqTiles = kSched.T() * Bt;

constexpr uint32_t cb_key = cb::kKey;
constexpr uint32_t cb_value = cb::kValue;
constexpr uint32_t cb_stat_block = cb::kStatBlock;
constexpr uint32_t cb_stats_dram = cb::kStatsDram;
constexpr uint32_t cb_mask = cb::kAttnMask;
constexpr uint32_t cb_zero = cb::kFence;
constexpr uint32_t cb_seed_lo = cb::kNegLseLo;
constexpr uint32_t cb_seed_mid = cb::kNegLseMid;
constexpr uint32_t cb_seed_hi = cb::kNegLseHi;
constexpr uint32_t cb_neg_d_hi = cb::kNegDHi;
constexpr uint32_t cb_neg_d_mid = cb::kNegDMid;
constexpr uint32_t cb_grad_key_seed = cb::kGradKeySeed;
constexpr uint32_t cb_grad_key_out = cb::kGradKeyOut;
constexpr uint32_t cb_grad_value_seed = cb::kGradValueSeed;
constexpr uint32_t cb_grad_value_out = cb::kGradValueOut;
constexpr uint32_t cb_neg_d_lo = cb::kNegDLo;
constexpr uint32_t cb_stats_ready = cb::kStatsReady;

void zero_statistic_tiles(uint32_t cb) {
    fill_tile_zeros(get_write_ptr(cb), 2U * Bt * get_tile_size(cb));
}

// Only row 0 of the statistic tiles is written later, so they are zeroed once. c_8 is compute's static
// zero operand, read without a wait: compute waits c_6 first, which is pushed after the zero fill has landed.
void init_constant_tiles() {
    fill_tile_zeros(get_write_ptr(cb_zero), get_tile_size(cb_zero));
    zero_statistic_tiles(cb_seed_hi);
    zero_statistic_tiles(cb_neg_d_hi);
    zero_statistic_tiles(cb_seed_mid);
    zero_statistic_tiles(cb_neg_d_mid);
    zero_statistic_tiles(cb_seed_lo);
    zero_statistic_tiles(cb_neg_d_lo);
    cb_reserve_back(cb_mask, onetile);
    // Compute forms S^T, so the diagonal tile is live where the key index (row) is at most the query index (column).
    fill_causal_mask_tile<uint16_t, uint16_t{0}, relay_dataflow::kBf16MinusInf, /*transposed=*/true>(cb_mask);
    noc_async_read_barrier();
    cb_push_back(cb_mask, onetile);
}

// Split K (TRID 1) and V (TRID 2) so compute starts transposing K while V streams from DRAM.
template <typename KeyT, typename ValueT>
void load_kv_column(const KeyT& key, const ValueT& value, uint32_t key_start) {
    constexpr uint32_t kKeyTrid = 1U;
    constexpr uint32_t kValTrid = 2U;
    noc_async_read_set_trid(kKeyTrid);
    read_tiles_by_row<false>(cb_key, key, key_start, kRowTiles, get_tile_size(cb_key), kRowTiles);
    noc_async_read_set_trid(kValTrid);
    read_tiles_by_row<false>(cb_value, value, key_start, kRowTiles, get_tile_size(cb_value), kRowTiles);
    noc_async_read_set_trid(0U);
    noc_async_read_barrier_with_trid(kKeyTrid);
    cb_push_back(cb_key, kRowTiles);
    noc_async_read_barrier_with_trid(kValTrid);
    cb_push_back(cb_value, kRowTiles);
}

// Deferred dK, dV DRAM seeds: loaded after K, V and the column's first statistics so they overlap compute.
// The seeds land on the c_20 / c_23 memory, whose last write-back by this RISC ended with a barrier.
template <typename GradKeyT, typename GradValueT>
void load_grad_seeds(const GradKeyT& grad_key, const GradValueT& grad_value, uint32_t grad_start) {
    const uint32_t grad_bytes = get_tile_size(cb_grad_key_seed);
    read_tiles_by_row<false>(cb_grad_key_seed, grad_key, grad_start, kRowTiles, grad_bytes, kRowTiles);
    read_tiles_by_row<false>(cb_grad_value_seed, grad_value, grad_start, kRowTiles, grad_bytes, kRowTiles);
    noc_async_read_barrier();
    cb_push_back(cb_grad_key_seed, kRowTiles);
    cb_push_back(cb_grad_value_seed, kRowTiles);
}

// c_5 holds [L slot 0][L slot 1][D slot 0][D slot 1], Bt pages each.
void gather_dram_statistics(uint32_t slot, uint32_t block, uint32_t stats_dram_base) {
    const uint32_t page_bytes = get_tile_size(cb_stats_dram);
    const uint32_t l_base = stats_dram_base + slot * Bt * page_bytes;
    const uint32_t d_base = stats_dram_base + (2U + slot) * Bt * page_bytes;
    cb_wait_front(cb_stats_ready, onetile);
    invalidate_l1_cache();
    for (uint32_t k = 0; k < Bt; ++k) {
        relay_dataflow::gather_statistic_block(
            l_base + k * page_bytes, d_base + k * page_bytes, block + k * relay_dataflow::kStatBlockBytes);
    }
    cb_pop_front(cb_stats_ready, onetile);
}

void expand_statistics(uint32_t block) {
    cb_reserve_back(cb_seed_hi, Bt);
    cb_reserve_back(cb_neg_d_hi, Bt);
    cb_reserve_back(cb_seed_mid, Bt);
    cb_reserve_back(cb_neg_d_mid, Bt);
    cb_reserve_back(cb_seed_lo, Bt);
    cb_reserve_back(cb_neg_d_lo, Bt);
    const uint32_t tile_bytes = get_tile_size(cb_seed_hi);
    const uint32_t seed_hi = get_write_ptr(cb_seed_hi);
    const uint32_t neg_d_hi = get_write_ptr(cb_neg_d_hi);
    const uint32_t seed_mid = get_write_ptr(cb_seed_mid);
    const uint32_t neg_d_mid = get_write_ptr(cb_neg_d_mid);
    const uint32_t seed_lo = get_write_ptr(cb_seed_lo);
    const uint32_t neg_d_lo = get_write_ptr(cb_neg_d_lo);
    for (uint32_t k = 0; k < Bt; ++k) {
        relay_dataflow::expand_statistic_block(
            block + k * relay_dataflow::kStatBlockBytes,
            seed_hi + k * tile_bytes,
            neg_d_hi + k * tile_bytes,
            seed_mid + k * tile_bytes,
            neg_d_mid + k * tile_bytes,
            seed_lo + k * tile_bytes,
            neg_d_lo + k * tile_bytes);
    }
    cb_push_back(cb_seed_hi, Bt);
    cb_push_back(cb_neg_d_hi, Bt);
    cb_push_back(cb_seed_mid, Bt);
    cb_push_back(cb_neg_d_mid, Bt);
    cb_push_back(cb_seed_lo, Bt);
    cb_push_back(cb_neg_d_lo, Bt);
}

// A DRAM-loaded packet's block is built here from L and D; a forwarded packet's block arrived with it, under the
// slot's readiness tag.
void prepare_statistics(uint32_t i, uint32_t t, uint32_t s, uint32_t block_base, uint32_t stats_dram_base) {
    const uint32_t slot = s % 2U;
    const uint32_t block = block_base + slot * Bt * relay_dataflow::kStatBlockBytes;
    if (kSched.prev_consumer(i, t) == kNoCore) {
        gather_dram_statistics(slot, block, stats_dram_base);
    } else {
        noc_semaphore_wait_min(get_sem_ptr(kReadySem[slot]), s + 1U);
    }
    expand_statistics(block);
}

// E_c <- s after this core's inter-streak spill at s - 1 has landed so peers reloading that row see the spilled dQ:
// loopback multicast over the group rectangle, completed before the source word is reused.
void publish_endpoint(uint32_t c, uint32_t t, uint32_t s, uint64_t endpoint_mcast_addr) {
    const uint32_t i = kSched.pair(c, t - 1U).i;
    if (kSched.next_consumer(i, t - 1U) != kNoCore || !kSched.has_later_active(i, t - 1U)) {
        return;
    }
    noc_semaphore_wait_min(get_sem_ptr(kSpillDoneSem), s);
    *get_sem_ptr(kPublishSrcSem) = s;
    noc_semaphore_set_multicast_loopback_src(get_semaphore(kPublishSrcSem), endpoint_mcast_addr, kCores);
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t x0 = get_arg_val<uint32_t>(1);
    const uint32_t y0 = get_arg_val<uint32_t>(2);
    const uint32_t x1 = get_arg_val<uint32_t>(3);
    const uint32_t y1 = get_arg_val<uint32_t>(4);
    const uint32_t first_kv = get_arg_val<uint32_t>(5);
    const uint32_t num_kv = get_arg_val<uint32_t>(6);
    const uint32_t kv_stride = get_arg_val<uint32_t>(7);
    const uint32_t group_size = get_arg_val<uint32_t>(8);

    const auto key = TensorAccessor(kKeyArgs, get_common_arg_val<uint32_t>(0));
    const auto value = TensorAccessor(kValueArgs, get_common_arg_val<uint32_t>(1));
    const auto grad_key = TensorAccessor(kGradKeyArgs, get_common_arg_val<uint32_t>(2));
    const auto grad_value = TensorAccessor(kGradValueArgs, get_common_arg_val<uint32_t>(3));
    const auto grad_key_partial = TensorAccessor(kGradKeyPartialArgs, get_common_arg_val<uint32_t>(4));
    const auto grad_value_partial = TensorAccessor(kGradValuePartialArgs, get_common_arg_val<uint32_t>(5));

    const uint32_t block_base = get_write_ptr(cb_stat_block);
    const uint32_t stats_dram_base = get_write_ptr(cb_stats_dram);
    const uint64_t endpoint_mcast_addr =
        get_noc_multicast_addr(x0, y0, x1, y1, get_semaphore(kEndpointSem[c == 2U ? 1U : 0U]));
    const uint32_t grad_bytes = get_tile_size(cb_grad_value_out);

    init_constant_tiles();

    uint32_t s = 0U;
    for (uint32_t r = 0U, kv = first_kv; r < num_kv; ++r, kv += kv_stride) {
        const uint32_t kv_base = kv * kSeqTiles * Wt;
        for (uint32_t gi = 0U; gi < group_size; ++gi) {
            const bool seeded = gi > 0U;
            const bool carry_in = gi > 0U;
            const bool carry_out = gi + 1U < group_size;
            for (uint32_t t = 0U; t <= kSched.last_step(); ++t, ++s) {
                const BlockPair p = kSched.pair(c, t);
                const uint32_t column_offset = (p.j - 1U) * kRowTiles;
                const uint32_t grad_start = kv_base + column_offset;
                bool pending_seed = false;
                if ((t == 0U && !carry_in) || kSched.changes_column(c, t)) {
                    load_kv_column(key, value, grad_start);
                    pending_seed = seeded || kSched.revisits_column(c, t);
                }
                prepare_statistics(p.i, t, s, block_base, stats_dram_base);
                if (pending_seed) {
                    load_grad_seeds(grad_key_partial, grad_value_partial, grad_start);
                }
                if (t > 0U && c <= 2U) {
                    publish_endpoint(c, t, s, endpoint_mcast_addr);
                }
                if ((t == kSched.last_step() && !carry_out) ||
                    (t < kSched.last_step() && kSched.changes_column(c, t + 1U))) {
                    // The final write takes the bf16 tiles compute packed at the fp32 tile stride.
                    if (!carry_out && kSched.leaves_column_for_good(c, t)) {
                        write_tiles_by_row(cb_grad_value_out, grad_value, grad_start, kRowTiles, grad_bytes, kRowTiles);
                        write_tiles_by_row(cb_grad_key_out, grad_key, grad_start, kRowTiles, grad_bytes, kRowTiles);
                    } else {
                        write_tiles_by_row(
                            cb_grad_value_out, grad_value_partial, grad_start, kRowTiles, grad_bytes, kRowTiles);
                        write_tiles_by_row(
                            cb_grad_key_out, grad_key_partial, grad_start, kRowTiles, grad_bytes, kRowTiles);
                    }
                }
            }
        }
    }
}
