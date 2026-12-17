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
using ttml::metal::ops::relay_sdpa_bw::kGroupRects;
using ttml::metal::ops::relay_sdpa_bw::kHeadCarryIn;
using ttml::metal::ops::relay_sdpa_bw::kHeadCarryOut;
using ttml::metal::ops::relay_sdpa_bw::kHeadSeeded;
using ttml::metal::ops::relay_sdpa_bw::kNoCore;
using ttml::metal::ops::relay_sdpa_bw::LinearPipelineSchedule;
using ttml::metal::ops::relay_sdpa_bw::noc_rect_coord;
using ttml::metal::ops::relay_sdpa_bw::RelayHeadPlan;
using ttml::metal::ops::relay_sdpa_bw::RelayPass;
using ttml::metal::ops::relay_sdpa_bw::RelayPassKind;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayScheduleMode;

constexpr uint32_t kCores = get_compile_time_arg_val(0);
constexpr uint32_t Wt = get_compile_time_arg_val(1);
constexpr uint32_t Bt = get_compile_time_arg_val(2);
constexpr uint32_t kReadySem[2] = {get_compile_time_arg_val(3), get_compile_time_arg_val(4)};
constexpr uint32_t kEndpointSem[2] = {get_compile_time_arg_val(5), get_compile_time_arg_val(6)};
constexpr uint32_t kSpillDoneSem = get_compile_time_arg_val(7);
constexpr uint32_t kPublishSrcSem = get_compile_time_arg_val(8);
constexpr auto kMode = static_cast<RelayScheduleMode>(get_compile_time_arg_val(9));
constexpr uint32_t kSeqTiles = get_compile_time_arg_val(10);
constexpr uint32_t kPassReaderDoneSem = get_compile_time_arg_val(11);
constexpr uint32_t kBarrierCountSem = get_compile_time_arg_val(12);
constexpr uint32_t kPassDoneSem = get_compile_time_arg_val(13);
constexpr bool kDualColumn = get_compile_time_arg_val(14) != 0U;
constexpr auto kKeyArgs = TensorAccessorArgs<15>();
constexpr auto kValueArgs = TensorAccessorArgs<kKeyArgs.next_compile_time_args_offset()>();
constexpr auto kGradKeyArgs = TensorAccessorArgs<kValueArgs.next_compile_time_args_offset()>();
constexpr auto kGradValueArgs = TensorAccessorArgs<kGradKeyArgs.next_compile_time_args_offset()>();

constexpr uint32_t kRowTiles = Bt * Wt;
constexpr RelaySchedule kSched(kCores, kMode);
constexpr uint32_t kTotalBlocks = (kSeqTiles + Bt - 1U) / Bt;
constexpr RelayHeadPlan kHeadPlan(kCores, kTotalBlocks, kMode);
constexpr bool kMultiPass = kHeadPlan.multi_pass();

constexpr uint32_t cb_key = cb::kKey;
constexpr uint32_t cb_value = cb::kValue;
constexpr uint32_t cb_key_slot[2] = {cb::kKey, cb::kKeySlot1};
constexpr uint32_t cb_value_slot[2] = {cb::kValue, cb::kValueSlot1};
constexpr uint32_t cb_grad_key_accum_slot[2] = {cb::kGradKeyAccum, cb::kGradKeyAccum1};
constexpr uint32_t cb_stat_block = cb::kStatBlock;
constexpr uint32_t cb_stats_dram = cb::kStatsDram;
constexpr uint32_t cb_mask = cb::kAttnMask;
constexpr uint32_t cb_zero = cb::kFence;
constexpr uint32_t cb_seed_lo = cb::kNegLseLo;
constexpr uint32_t cb_seed_hi = cb::kNegLseHi;
constexpr uint32_t cb_neg_d_hi = cb::kNegDHi;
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
    zero_statistic_tiles(cb_seed_lo);
    zero_statistic_tiles(cb_neg_d_lo);
    cb_reserve_back(cb_mask, onetile);
    relay_dataflow::fill_transposed_causal_mask_tile(get_write_ptr(cb_mask));
    noc_async_read_barrier();
    cb_push_back(cb_mask, onetile);
}

template <typename Accessor>
void read_column_block(uint32_t cb, const Accessor& tensor, uint32_t start, uint32_t live_tiles) {
    cb_reserve_back(cb, kRowTiles);
    relay_dataflow::read_pages_zero_padded(tensor, start, get_write_ptr(cb), live_tiles, kRowTiles, get_tile_size(cb));
}

// Split K (TRID 1) and V (TRID 2) so compute starts transposing K while V streams from DRAM.
template <typename KeyT, typename ValueT>
void load_kv_column(const KeyT& key, const ValueT& value, uint32_t key_start, uint32_t live_tiles) {
    constexpr uint32_t kKeyTrid = 1U;
    constexpr uint32_t kValTrid = 2U;
    noc_async_read_set_trid(kKeyTrid);
    read_column_block(cb_key, key, key_start, live_tiles);
    noc_async_read_set_trid(kValTrid);
    read_column_block(cb_value, value, key_start, live_tiles);
    noc_async_read_set_trid(0U);
    noc_async_read_barrier_with_trid(kKeyTrid);
    cb_push_back(cb_key, kRowTiles);
    noc_async_read_barrier_with_trid(kValTrid);
    cb_push_back(cb_value, kRowTiles);
}

template <typename Accessor>
void read_column_block_dual_noc(
    uint32_t cb, const Accessor& tensor, uint32_t start, uint32_t live_tiles, uint32_t noc_mask) {
    cb_reserve_back(cb, kRowTiles);
    relay_dataflow::read_pages_zero_padded_dual_noc(
        tensor, start, get_write_ptr(cb), live_tiles, kRowTiles, get_tile_size(cb), noc_mask);
}

template <typename KeyT, typename ValueT>
void load_kv_column_dual_noc(
    uint32_t cb_k,
    uint32_t cb_v,
    const KeyT& key,
    const ValueT& value,
    uint32_t key_start,
    uint32_t live_tiles,
    uint32_t noc_mask) {
    constexpr uint32_t kKeyTrid = 1U;
    constexpr uint32_t kValTrid = 2U;
    noc_async_read_set_trid(kKeyTrid, 0U);
    noc_async_read_set_trid(kKeyTrid, 1U);
    read_column_block_dual_noc(cb_k, key, key_start, live_tiles, noc_mask);
    noc_async_read_set_trid(kValTrid, 0U);
    noc_async_read_set_trid(kValTrid, 1U);
    read_column_block_dual_noc(cb_v, value, key_start, live_tiles, noc_mask);
    noc_async_read_set_trid(0U, 0U);
    noc_async_read_set_trid(0U, 1U);
    noc_async_read_barrier_with_trid(kKeyTrid, 0U);
    noc_async_read_barrier_with_trid(kKeyTrid, 1U);
    cb_push_back(cb_k, kRowTiles);
    noc_async_read_barrier_with_trid(kValTrid, 0U);
    noc_async_read_barrier_with_trid(kValTrid, 1U);
    cb_push_back(cb_v, kRowTiles);
}

// Deferred dK, dV DRAM seeds: loaded after K, V and the column's first statistics so they overlap compute.
// The seeds land on the c_20 / c_23 memory, whose last write-back by this RISC ended with a barrier.
template <typename GradKeyT, typename GradValueT>
void load_grad_seeds(const GradKeyT& grad_key, const GradValueT& grad_value, uint32_t grad_start, uint32_t live_tiles) {
    read_column_block(cb_grad_key_seed, grad_key, grad_start, live_tiles);
    read_column_block(cb_grad_value_seed, grad_value, grad_start, live_tiles);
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
    cb_reserve_back(cb_seed_lo, Bt);
    cb_reserve_back(cb_neg_d_lo, Bt);
    const uint32_t hi_bytes = get_tile_size(cb_seed_hi);
    const uint32_t lo_bytes = get_tile_size(cb_seed_lo);
    const uint32_t seed_hi = get_write_ptr(cb_seed_hi);
    const uint32_t neg_d_hi = get_write_ptr(cb_neg_d_hi);
    const uint32_t seed_lo = get_write_ptr(cb_seed_lo);
    const uint32_t neg_d_lo = get_write_ptr(cb_neg_d_lo);
    for (uint32_t k = 0; k < Bt; ++k) {
        relay_dataflow::expand_statistic_block(
            block + k * relay_dataflow::kStatBlockBytes,
            seed_hi + k * hi_bytes,
            neg_d_hi + k * hi_bytes,
            seed_lo + k * lo_bytes,
            neg_d_lo + k * lo_bytes);
    }
    cb_push_back(cb_seed_hi, Bt);
    cb_push_back(cb_neg_d_hi, Bt);
    cb_push_back(cb_seed_lo, Bt);
    cb_push_back(cb_neg_d_lo, Bt);
}

// A DRAM-loaded packet's block is built here from L and D; a forwarded packet's block arrived with it, under the
// slot's readiness tag.
void prepare_statistics_from(bool from_dram, uint32_t s, uint32_t block_base, uint32_t stats_dram_base) {
    const uint32_t slot = s % 2U;
    const uint32_t block = block_base + slot * Bt * relay_dataflow::kStatBlockBytes;
    if (from_dram) {
        gather_dram_statistics(slot, block, stats_dram_base);
    } else {
        noc_semaphore_wait_min(get_sem_ptr(kReadySem[slot]), s + 1U);
    }
    expand_statistics(block);
}

void prepare_statistics(uint32_t i, uint32_t t, uint32_t s, uint32_t block_base, uint32_t stats_dram_base) {
    prepare_statistics_from(kSched.prev_consumer(i, t) == kNoCore, s, block_base, stats_dram_base);
}

uint32_t endpoint_sem(uint32_t c) {
    return kEndpointSem[c == 2U ? 1U : 0U];
}

struct GroupRect {
    uint32_t packed;
    uint32_t other_cores;
};

void read_group_rects(GroupRect (&rects)[kGroupRects]) {
    for (uint32_t r = 0U; r < kGroupRects; ++r) {
        rects[r].packed = get_arg_val<uint32_t>(1U + 2U * r);
        rects[r].other_cores = get_arg_val<uint32_t>(2U + 2U * r);
    }
}

// Multicast a semaphore value across the group's 1..3 rectangles (excluding self) and then update self.
// Loopback is avoided because a rectangle can be this core alone.
void multicast_group_sem(const GroupRect (&rects)[kGroupRects], uint32_t sem_id, uint32_t value) {
    const uint32_t sem_addr = get_semaphore(sem_id);
    *get_sem_ptr(kPublishSrcSem) = value;
    for (const GroupRect& rect : rects) {
        if (rect.other_cores > 0U) {
            const uint64_t addr = get_noc_multicast_addr(
                noc_rect_coord(rect.packed, 0U),
                noc_rect_coord(rect.packed, 1U),
                noc_rect_coord(rect.packed, 2U),
                noc_rect_coord(rect.packed, 3U),
                sem_addr);
            noc_semaphore_set_multicast(get_semaphore(kPublishSrcSem), addr, rect.other_cores);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_set(get_sem_ptr(sem_id), value);
}

void publish_endpoint_tag(uint32_t tag, const GroupRect (&rects)[kGroupRects], uint32_t sem_id) {
    noc_semaphore_wait_min(get_sem_ptr(kSpillDoneSem), tag);
    multicast_group_sem(rects, sem_id, tag);
}

// E_c <- s after this core's inter-streak spill at s - 1 has landed so peers reloading that row see the spilled dQ.
void publish_endpoint(uint32_t c, uint32_t t, uint32_t s, const GroupRect (&rects)[kGroupRects]) {
    const uint32_t i = kSched.pair(c, t - 1U).i;
    if (kSched.next_consumer(i, t - 1U) != kNoCore || !kSched.has_later_active(i, t - 1U)) {
        return;
    }
    publish_endpoint_tag(s, rects, endpoint_sem(c));
}

struct MultiPassWriterCore {
    uint32_t pos;
    GroupRect rects[kGroupRects];
    uint32_t strip0_x;
    uint32_t strip0_y;
    uint32_t root_x;
    uint32_t root_y;
    uint32_t sub0_x;
    uint32_t sub0_y;
    uint32_t heads;
};

constexpr uint32_t kSinglePassHeadsArg = 1U + 2U * kGroupRects;
constexpr uint32_t kMultiPassHeadsArg = 3U + 2U * kGroupRects;

MultiPassWriterCore read_mp_writer_core() {
    MultiPassWriterCore core{};
    core.pos = get_arg_val<uint32_t>(0);
    read_group_rects(core.rects);
    const uint32_t strip0_root = get_arg_val<uint32_t>(1U + 2U * kGroupRects);
    const uint32_t sub0 = get_arg_val<uint32_t>(2U + 2U * kGroupRects);
    core.strip0_x = noc_rect_coord(strip0_root, 0U);
    core.strip0_y = noc_rect_coord(strip0_root, 1U);
    core.root_x = noc_rect_coord(strip0_root, 2U);
    core.root_y = noc_rect_coord(strip0_root, 3U);
    core.sub0_x = noc_rect_coord(sub0, 0U);
    core.sub0_y = noc_rect_coord(sub0, 1U);
    core.heads = get_arg_val<uint32_t>(kMultiPassHeadsArg);
    return core;
}

void pass_barrier(const MultiPassWriterCore& core, uint32_t barrier_id) {
    if (core.pos + 1U == kCores) {
        noc_semaphore_wait_min(get_sem_ptr(kBarrierCountSem), barrier_id * (kCores - 1U));
        multicast_group_sem(core.rects, kPassDoneSem, barrier_id);
    } else {
        const uint32_t cnt_addr = static_cast<uint32_t>(get_semaphore(kBarrierCountSem));
        noc_semaphore_inc(get_noc_addr(core.root_x, core.root_y, cnt_addr), 1U);
        noc_semaphore_wait_min(get_sem_ptr(kPassDoneSem), barrier_id);
    }
}

void publish_linear_endpoint(uint32_t tag, uint32_t reloader_x, uint32_t reloader_y) {
    noc_semaphore_wait_min(get_sem_ptr(kSpillDoneSem), tag);
    const uint32_t sem_addr = static_cast<uint32_t>(get_semaphore(kEndpointSem[0]));
    noc_inline_dw_write(get_noc_addr(reloader_x, reloader_y, sem_addr), tag);
    noc_async_write_barrier();
}

template <typename KeyT, typename ValueT, typename GradKeyT, typename GradValueT>
void run_causal_diag_writer(
    const MultiPassWriterCore& core,
    const RelayPass& pass,
    const KeyT& key,
    const ValueT& value,
    const GradKeyT& grad_key,
    const GradValueT& grad_value,
    uint32_t key_base,
    uint32_t grad_base,
    bool head_seeded,
    uint32_t s_base,
    uint32_t block_base,
    uint32_t stats_dram_base,
    uint32_t grad_bytes) {
    const RelaySchedule sched(pass.active_cores, RelayScheduleMode::Causal);
    const uint32_t c = sched.snake_core_at(core.pos);
    const uint32_t ep_sem = endpoint_sem(c);
    for (uint32_t t = 0U; t < pass.steps; ++t) {
        const uint32_t s = s_base + t;
        const BlockPair p = sched.pair(c, t);
        const uint32_t gj = pass.col_base + p.j;
        const uint32_t col_off = (gj - 1U) * kRowTiles;
        const uint32_t grad_start = grad_base + col_off;
        const uint32_t live_tiles = relay_dataflow::live_block_tiles(gj, Bt, kSeqTiles) * Wt;
        if (t > 0U && c <= 2U) {
            const uint32_t prev_i = sched.pair(c, t - 1U).i;
            if (sched.next_consumer(prev_i, t - 1U) == kNoCore && sched.has_later_active(prev_i, t - 1U)) {
                publish_endpoint_tag(s, core.rects, ep_sem);
            }
        }
        bool pending_seed = false;
        if ((t == 0U && !pass.k_carry_in) || sched.changes_column(c, t)) {
            load_kv_column(key, value, key_base + col_off, live_tiles);
            pending_seed = head_seeded || sched.revisits_column(c, t);
        }
        prepare_statistics_from(sched.prev_consumer(p.i, t) == kNoCore, s, block_base, stats_dram_base);
        if (pending_seed) {
            load_grad_seeds(grad_key, grad_value, grad_start, live_tiles);
        }
        if ((t + 1U == pass.steps && !pass.k_carry_out) ||
            (t + 1U < pass.steps && sched.changes_column(c, t + 1U))) {
            write_tiles_by_row(cb_grad_value_out, grad_value, grad_start, live_tiles, grad_bytes, kRowTiles);
            write_tiles_by_row(cb_grad_key_out, grad_key, grad_start, live_tiles, grad_bytes, kRowTiles);
        }
    }
}

template <typename KeyT, typename ValueT, typename GradKeyT, typename GradValueT>
void run_linear_writer(
    const MultiPassWriterCore& core,
    const RelayPass& pass,
    const KeyT& key,
    const ValueT& value,
    const GradKeyT& grad_key,
    const GradValueT& grad_value,
    uint32_t key_base,
    uint32_t grad_base,
    bool head_seeded,
    uint32_t s_base,
    uint32_t block_base,
    uint32_t stats_dram_base,
    uint32_t grad_bytes,
    uint32_t& pass_seq,
    uint32_t& barrier_id) {
    const bool active = core.pos < pass.active_cores;
    const uint32_t sub_idx = active ? core.pos / pass.sub_cores : 0U;
    const uint32_t sub_pos = active ? core.pos % pass.sub_cores : 0U;
    const uint32_t gj = active ? kHeadPlan.linear_column(pass, core.pos) : 1U;
    const uint32_t col_off = (gj - 1U) * kRowTiles;
    const uint32_t grad_start = grad_base + col_off;
    const uint32_t live_tiles = active ? relay_dataflow::live_block_tiles(gj, Bt, kSeqTiles) * Wt : 0U;
    if (active) {
        const uint32_t n_rows = RelayHeadPlan::sub_strip_rows(pass, sub_idx);
        const LinearPipelineSchedule lin(pass.sub_cores, n_rows);
        const uint32_t lin_p = sub_pos + 1U;
        const uint32_t rel_x = pass.num_sub_strips > 1U ? core.sub0_x : core.strip0_x;
        const uint32_t rel_y = pass.num_sub_strips > 1U ? core.sub0_y : core.strip0_y;
        bool pending_seed = false;
        if (!pass.k_carry_in) {
            load_kv_column(key, value, key_base + col_off, live_tiles);
            pending_seed = sub_idx == 0U && (head_seeded || pass.k_seeded_in_head);
        }
        for (uint32_t t = 0U; t < n_rows; ++t) {
            const uint32_t s = s_base + t;
            if (t > 0U && lin_p == pass.sub_cores && t < pass.sub_cores) {
                publish_linear_endpoint(s, rel_x, rel_y);
            }
            prepare_statistics_from(lin.prev_consumer(lin_p, t) == kNoCore, s, block_base, stats_dram_base);
            if (pending_seed) {
                load_grad_seeds(grad_key, grad_value, grad_start, live_tiles);
                pending_seed = false;
            }
        }
    }
    noc_semaphore_wait_min(get_sem_ptr(kPassReaderDoneSem), ++pass_seq);
    for (uint32_t turn = 0U; turn < pass.num_sub_strips; ++turn) {
        if (active && sub_idx == turn && !pass.k_carry_out) {
            if (turn > 0U) {
                read_column_block(cb_grad_key_seed, grad_key, grad_start, live_tiles);
                read_column_block(cb_grad_value_seed, grad_value, grad_start, live_tiles);
                noc_async_read_barrier();
                cb_push_back(cb_grad_key_seed, kRowTiles);
                cb_push_back(cb_grad_value_seed, kRowTiles);
            }
            write_tiles_by_row(cb_grad_value_out, grad_value, grad_start, live_tiles, grad_bytes, kRowTiles);
            write_tiles_by_row(cb_grad_key_out, grad_key, grad_start, live_tiles, grad_bytes, kRowTiles);
        }
        pass_barrier(core, ++barrier_id);
    }
}

template <typename KeyT, typename ValueT, typename GradKeyT, typename GradValueT>
void run_multi_pass_writer(
    const KeyT& key,
    const ValueT& value,
    const GradKeyT& grad_key,
    const GradValueT& grad_value,
    uint32_t block_base,
    uint32_t stats_dram_base,
    uint32_t grad_bytes) {
    const MultiPassWriterCore core = read_mp_writer_core();
    uint32_t s_base = 0U;
    uint32_t pass_seq = 0U;
    uint32_t barrier_id = 0U;
    for (uint32_t n = 0U; n < core.heads; ++n) {
        const uint32_t arg = kMultiPassHeadsArg + 1U + 3U * n;
        const uint32_t key_base = get_arg_val<uint32_t>(arg) * kSeqTiles * Wt;
        const uint32_t grad_base = get_arg_val<uint32_t>(arg + 1U) * kSeqTiles * Wt;
        const bool head_seeded = (get_arg_val<uint32_t>(arg + 2U) & kHeadSeeded) != 0U;
        for (uint32_t p_idx = 0U; p_idx < kHeadPlan.num_passes(); ++p_idx) {
            const RelayPass pass = kHeadPlan.pass(p_idx);
            if (pass.kind == RelayPassKind::LinearFull) {
                run_linear_writer(
                    core,
                    pass,
                    key,
                    value,
                    grad_key,
                    grad_value,
                    key_base,
                    grad_base,
                    head_seeded,
                    s_base,
                    block_base,
                    stats_dram_base,
                    grad_bytes,
                    pass_seq,
                    barrier_id);
            } else {
                if (core.pos < pass.active_cores) {
                    if (pass.kind == RelayPassKind::CausalDiag) {
                        run_causal_diag_writer(
                            core,
                            pass,
                            key,
                            value,
                            grad_key,
                            grad_value,
                            key_base,
                            grad_base,
                            head_seeded,
                            s_base,
                            block_base,
                            stats_dram_base,
                            grad_bytes);
                    } else {
                        const uint32_t gj = pass.col_base + 1U;
                        const uint32_t col_off = (gj - 1U) * kRowTiles;
                        const uint32_t grad_start = grad_base + col_off;
                        const uint32_t live_tiles = relay_dataflow::live_block_tiles(gj, Bt, kSeqTiles) * Wt;
                        load_kv_column(key, value, key_base + col_off, live_tiles);
                        prepare_statistics_from(/*from_dram=*/true, s_base, block_base, stats_dram_base);
                        if (head_seeded) {
                            load_grad_seeds(grad_key, grad_value, grad_start, live_tiles);
                        }
                        write_tiles_by_row(cb_grad_value_out, grad_value, grad_start, live_tiles, grad_bytes, kRowTiles);
                        write_tiles_by_row(cb_grad_key_out, grad_key, grad_start, live_tiles, grad_bytes, kRowTiles);
                    }
                }
                noc_semaphore_wait_min(get_sem_ptr(kPassReaderDoneSem), ++pass_seq);
                pass_barrier(core, ++barrier_id);
            }
            s_base += pass.steps;
        }
    }
    noc_async_atomic_barrier();
}

template <typename KeyT, typename ValueT, typename GradKeyT, typename GradValueT>
void run_dual_column_writer(
    uint32_t c,
    uint32_t heads,
    const GroupRect (&rects)[kGroupRects],
    const KeyT& key,
    const ValueT& value,
    const GradKeyT& grad_key,
    const GradValueT& grad_value,
    uint32_t block_base,
    uint32_t stats_dram_base,
    uint32_t grad_bytes) {
    constexpr uint32_t kHeadsArg = 1U + 2U * kGroupRects;
    const uint32_t dram_noc_mask = relay_dataflow::shortest_dram_noc_mask();
    const uint32_t j0 = kSched.pair(c, 0U).j;
    const uint32_t j1 = kSched.M() - j0;
    const uint32_t col_off0 = (j0 - 1U) * kRowTiles;
    const uint32_t col_off1 = (j1 - 1U) * kRowTiles;
    const uint32_t live0 = relay_dataflow::live_block_tiles(j0, Bt, kSeqTiles) * Wt;
    const uint32_t live1 = relay_dataflow::live_block_tiles(j1, Bt, kSeqTiles) * Wt;
    const uint32_t prefetch_slot1_step = kSched.first_column_switch(c) - 1U;

    uint32_t s = 0U;
    for (uint32_t n = 0U; n < heads; ++n) {
        const uint32_t arg = kHeadsArg + 1U + 3U * n;
        const uint32_t key_base = get_arg_val<uint32_t>(arg) * kSeqTiles * Wt;
        const uint32_t grad_base = get_arg_val<uint32_t>(arg + 1U) * kSeqTiles * Wt;
        const uint32_t flags = get_arg_val<uint32_t>(arg + 2U);
        const bool carry_in = (flags & kHeadCarryIn) != 0U;
        const bool carry_out = (flags & kHeadCarryOut) != 0U;
        for (uint32_t t = 0U; t <= kSched.last_step(); ++t, ++s) {
            const BlockPair p = kSched.pair(c, t);
            if (t == 0U && !carry_in) {
                load_kv_column_dual_noc(
                    cb_key_slot[0], cb_value_slot[0], key, value, key_base + col_off0, live0, dram_noc_mask);
            }
            prepare_statistics(p.i, t, s, block_base, stats_dram_base);
            if (t > 0U && c <= 2U) {
                publish_endpoint(c, t, s, rects);
            }
            if (!carry_in && t == prefetch_slot1_step) {
                load_kv_column_dual_noc(
                    cb_key_slot[1], cb_value_slot[1], key, value, key_base + col_off1, live1, dram_noc_mask);
            }
            if (t == kSched.last_step() && !carry_out) {
                relay_dataflow::write_tiles_by_row_dual_noc</*UseBarrier=*/false>(
                    cb_grad_key_accum_slot[0], grad_key, grad_base + col_off0, live0, grad_bytes, kRowTiles, dram_noc_mask);
                relay_dataflow::write_tiles_by_row_dual_noc</*UseBarrier=*/true>(
                    cb_grad_key_accum_slot[1], grad_key, grad_base + col_off1, live1, grad_bytes, kRowTiles, dram_noc_mask);
                cb_pop_front(cb_grad_key_accum_slot[0], kRowTiles);
                relay_dataflow::write_tiles_by_row_dual_noc(
                    cb_grad_value_out, grad_value, grad_base + col_off0, live0, grad_bytes, kRowTiles, dram_noc_mask);
                relay_dataflow::write_tiles_by_row_dual_noc(
                    cb_grad_value_out, grad_value, grad_base + col_off1, live1, grad_bytes, kRowTiles, dram_noc_mask);
            }
        }
    }
}

}  // namespace

void kernel_main() {
    const auto key = TensorAccessor(kKeyArgs, get_common_arg_val<uint32_t>(0));
    const auto value = TensorAccessor(kValueArgs, get_common_arg_val<uint32_t>(1));
    const auto grad_key = TensorAccessor(kGradKeyArgs, get_common_arg_val<uint32_t>(2));
    const auto grad_value = TensorAccessor(kGradValueArgs, get_common_arg_val<uint32_t>(3));

    const uint32_t block_base = get_write_ptr(cb_stat_block);
    const uint32_t stats_dram_base = get_write_ptr(cb_stats_dram);
    const uint32_t grad_bytes = get_tile_size(cb_grad_value_out);

    init_constant_tiles();

    if constexpr (kMultiPass) {
        run_multi_pass_writer(key, value, grad_key, grad_value, block_base, stats_dram_base, grad_bytes);
        return;
    }

    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t heads = get_arg_val<uint32_t>(kSinglePassHeadsArg);
    GroupRect rects[kGroupRects];
    read_group_rects(rects);

    if constexpr (kDualColumn) {
        run_dual_column_writer(
            c, heads, rects, key, value, grad_key, grad_value, block_base, stats_dram_base, grad_bytes);
        return;
    }
    uint32_t s = 0U;
    for (uint32_t n = 0U; n < heads; ++n) {
        const uint32_t arg = kSinglePassHeadsArg + 1U + 3U * n;
        const uint32_t key_base = get_arg_val<uint32_t>(arg) * kSeqTiles * Wt;
        const uint32_t grad_base = get_arg_val<uint32_t>(arg + 1U) * kSeqTiles * Wt;
        const uint32_t flags = get_arg_val<uint32_t>(arg + 2U);
        const bool seeded = (flags & kHeadSeeded) != 0U;
        const bool carry_in = (flags & kHeadCarryIn) != 0U;
        const bool carry_out = (flags & kHeadCarryOut) != 0U;
        for (uint32_t t = 0U; t <= kSched.last_step(); ++t, ++s) {
            const BlockPair p = kSched.pair(c, t);
            const uint32_t column_offset = (p.j - 1U) * kRowTiles;
            const uint32_t grad_start = grad_base + column_offset;
            const uint32_t live_tiles = relay_dataflow::live_block_tiles(p.j, Bt, kSeqTiles) * Wt;
            bool pending_seed = false;
            if ((t == 0U && !carry_in) || kSched.changes_column(c, t)) {
                load_kv_column(key, value, key_base + column_offset, live_tiles);
                pending_seed = seeded || kSched.revisits_column(c, t);
            }
            prepare_statistics(p.i, t, s, block_base, stats_dram_base);
            if (pending_seed) {
                load_grad_seeds(grad_key, grad_value, grad_start, live_tiles);
            }
            if (t > 0U && c <= 2U) {
                publish_endpoint(c, t, s, rects);
            }
            if ((t == kSched.last_step() && !carry_out) ||
                (t < kSched.last_step() && kSched.changes_column(c, t + 1U))) {
                write_tiles_by_row(cb_grad_value_out, grad_value, grad_start, live_tiles, grad_bytes, kRowTiles);
                write_tiles_by_row(cb_grad_key_out, grad_key, grad_start, live_tiles, grad_bytes, kRowTiles);
            }
        }
    }
}
