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
using ttml::metal::ops::relay_sdpa_bw::kNoCore;
using ttml::metal::ops::relay_sdpa_bw::LinearPipelineSchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayHeadPlan;
using ttml::metal::ops::relay_sdpa_bw::RelayPass;
using ttml::metal::ops::relay_sdpa_bw::RelayPassKind;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayScheduleMode;

constexpr uint32_t kCores = get_compile_time_arg_val(0);
constexpr uint32_t kWt = get_compile_time_arg_val(1);
constexpr uint32_t kBt = get_compile_time_arg_val(2);
constexpr uint32_t kReady0Sem = get_compile_time_arg_val(3);
constexpr uint32_t kReady1Sem = get_compile_time_arg_val(4);
constexpr uint32_t kCreditFromPrevSem = get_compile_time_arg_val(5);
constexpr uint32_t kCreditFromNextSem = get_compile_time_arg_val(6);
constexpr uint32_t kEndpoint1Sem = get_compile_time_arg_val(7);
constexpr uint32_t kEndpoint2Sem = get_compile_time_arg_val(8);
constexpr uint32_t kSpillDoneSem = get_compile_time_arg_val(9);
constexpr auto kMode = static_cast<RelayScheduleMode>(get_compile_time_arg_val(10));
constexpr uint32_t kSeqTiles = get_compile_time_arg_val(11);
constexpr uint32_t kPassReaderDoneSem = get_compile_time_arg_val(12);
constexpr uint32_t kPassDoneSem = get_compile_time_arg_val(13);
constexpr auto kQueryArgs = TensorAccessorArgs<14>();
constexpr auto kGradOutputArgs = TensorAccessorArgs<kQueryArgs.next_compile_time_args_offset()>();
constexpr auto kLseArgs = TensorAccessorArgs<kGradOutputArgs.next_compile_time_args_offset()>();
constexpr auto kRowSumArgs = TensorAccessorArgs<kLseArgs.next_compile_time_args_offset()>();
constexpr auto kGradQueryArgs = TensorAccessorArgs<kRowSumArgs.next_compile_time_args_offset()>();

constexpr uint32_t cb_query = cb::kQuery;
constexpr uint32_t cb_grad_output = cb::kGradOutput;
constexpr uint32_t cb_stat_block = cb::kStatBlock;
constexpr uint32_t cb_stats = cb::kStatsDram;
constexpr uint32_t cb_slot_release = cb::kSlotRelease;
constexpr uint32_t cb_grad_query_in = cb::kGradQuerySeed;
constexpr uint32_t cb_grad_query_out = cb::kGradQueryOut;
constexpr uint32_t cb_stats_ready = cb::kStatsReady;

constexpr uint32_t kRowTiles = kBt * kWt;
constexpr uint32_t kStatBlockBytes = relay_dataflow::kStatBlockBytes;

constexpr RelaySchedule kSchedule(kCores, kMode);
constexpr uint32_t kLastStep = kSchedule.last_step();
constexpr uint32_t kTotalBlocks = (kSeqTiles + kBt - 1U) / kBt;
constexpr RelayHeadPlan kHeadPlan(kCores, kTotalBlocks, kMode);
constexpr bool kMultiPass = kHeadPlan.multi_pass();
constexpr uint32_t kHeadsArg = 5U;

constexpr uint32_t ready_sem_id(uint32_t slot) {
    return slot == 0U ? kReady0Sem : kReady1Sem;
}

// Steps of all heads run as one schedule: global step s is local step s mod (kLastStep + 1) of head
// s / (kLastStep + 1). Semaphore tags and slot parities count global steps.
struct Core {
    uint32_t id;
    uint32_t prev;
    uint32_t prev_x;
    uint32_t prev_y;
    uint32_t next_x;
    uint32_t next_y;
    uint32_t last_step;
};

// Slot-0 addresses of the packet buffers. Every core allocates the same CBs on the same range, so a local slot
// address is also the receiver's.
struct Layout {
    uint32_t query;
    uint32_t grad_output;
    uint32_t stat_block;
    uint32_t stats;
    uint32_t grad_query;
    uint32_t tile_bytes;
    uint32_t stat_tile_bytes;
    uint32_t grad_tile_bytes;
    uint32_t dram_noc_mask;
};

struct Slot {
    uint32_t query;
    uint32_t grad_output;
    uint32_t stat_block;
    uint32_t lse;
    uint32_t row_sum;
    uint32_t grad_query;
};

template <typename Q, typename O, typename L, typename D, typename G>
struct RowTensors {
    Q query;
    O grad_output;
    L lse;
    D row_sum;
    G grad_query;
};

template <typename Q, typename O, typename L, typename D, typename G>
RowTensors<Q, O, L, D, G> make_row_tensors(Q query, O grad_output, L lse, D row_sum, G grad_query) {
    return {query, grad_output, lse, row_sum, grad_query};
}

Core read_core_args() {
    const uint32_t id = get_arg_val<uint32_t>(0);
    return {
        id,
        kSchedule.prev_neighbor(id),
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3),
        get_arg_val<uint32_t>(4),
        get_arg_val<uint32_t>(kHeadsArg) * (kLastStep + 1U) - 1U};
}

uint32_t query_head(uint32_t n) {
    return get_arg_val<uint32_t>(kHeadsArg + 1U + n);
}

Layout capture_layout() {
    return {
        get_write_ptr(cb_query),
        get_write_ptr(cb_grad_output),
        get_write_ptr(cb_stat_block),
        get_write_ptr(cb_stats),
        get_write_ptr(cb_grad_query_in),
        static_cast<uint32_t>(get_tile_size(cb_query)),
        static_cast<uint32_t>(get_tile_size(cb_stats)),
        static_cast<uint32_t>(get_tile_size(cb_grad_query_in)),
        relay_dataflow::shortest_dram_noc_mask()};
}

// c_5 holds [L slot 0][L slot 1][D slot 0][D slot 1].
Slot slot_of(const Layout& layout, uint32_t s) {
    const uint32_t packet_bytes = kRowTiles * layout.tile_bytes;
    const uint32_t stat_bytes = kBt * layout.stat_tile_bytes;
    return {
        layout.query + s * packet_bytes,
        layout.grad_output + s * packet_bytes,
        layout.stat_block + s * kBt * kStatBlockBytes,
        layout.stats + s * stat_bytes,
        layout.stats + (2U + s) * stat_bytes,
        layout.grad_query + s * kRowTiles * layout.grad_tile_bytes};
}

uint32_t stat_page(uint32_t bh, uint32_t i) {
    return bh * kSeqTiles + (i - 1U) * kBt;
}

uint32_t row_page(uint32_t bh, uint32_t i) {
    return stat_page(bh, i) * kWt;
}

uint32_t live_row_tiles(uint32_t i) {
    return relay_dataflow::live_block_tiles(i, kBt, kSeqTiles) * kWt;
}

uint64_t neighbor_addr(const Core& core, uint32_t neighbor, uint32_t l1_addr) {
    return neighbor == core.prev ? get_noc_addr(core.prev_x, core.prev_y, l1_addr)
                                 : get_noc_addr(core.next_x, core.next_y, l1_addr);
}

template <typename Rows>
void load_immutable_fields(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t s) {
    const Slot slot = slot_of(layout, s);
    const uint32_t first_row_page = row_page(bh, i);
    const uint32_t first_stat_page = stat_page(bh, i);
    const uint32_t live_tiles = live_row_tiles(i);
    const uint32_t live_stats = live_tiles / kWt;
    using relay_dataflow::read_pages_zero_padded_dual_noc;
    read_pages_zero_padded_dual_noc(
        rows.query, first_row_page, slot.query, live_tiles, kRowTiles, layout.tile_bytes, layout.dram_noc_mask);
    read_pages_zero_padded_dual_noc(
        rows.grad_output,
        first_row_page,
        slot.grad_output,
        live_tiles,
        kRowTiles,
        layout.tile_bytes,
        layout.dram_noc_mask);
    read_pages_zero_padded_dual_noc(
        rows.lse, first_stat_page, slot.lse, live_stats, kBt, layout.stat_tile_bytes, layout.dram_noc_mask);
    read_pages_zero_padded_dual_noc(
        rows.row_sum, first_stat_page, slot.row_sum, live_stats, kBt, layout.stat_tile_bytes, layout.dram_noc_mask);
    relay_dataflow::dual_noc_read_barrier();
    cb_reserve_back(cb_stats_ready, 1U);
    cb_push_back(cb_stats_ready, 1U);
}

// The endpoint copy certifies the spill at t_prev(i, t), not t - 1: the row is inactive at t - 1.
template <typename Rows>
void reload_grad_query(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t t, uint32_t s) {
    const uint32_t endpoint_sem = kSchedule.spill_endpoint(i, t) == 1U ? kEndpoint1Sem : kEndpoint2Sem;
    noc_semaphore_wait_min(get_sem_ptr(endpoint_sem), s - t + kSchedule.endpoint_threshold(i, t));
    const uint32_t dst = slot_of(layout, s % 2U).grad_query;
    relay_dataflow::read_pages_zero_padded_dual_noc(
        rows.grad_query,
        row_page(bh, i),
        dst,
        live_row_tiles(i),
        kRowTiles,
        layout.grad_tile_bytes,
        layout.dram_noc_mask);
    relay_dataflow::dual_noc_read_barrier();
}

// A row's first streak reads no dQ: compute overwrites the slot on the row's first visit.
template <typename Rows>
void receive_packet(
    const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t t, uint32_t s, bool prefetched) {
    if (!prefetched) {
        cb_reserve_back(cb_query, kRowTiles);
        cb_reserve_back(cb_grad_output, kRowTiles);
    }
    cb_reserve_back(cb_grad_query_in, kRowTiles);
    if (kSchedule.prev_consumer(i, t) != kNoCore) {
        noc_semaphore_wait_min(get_sem_ptr(ready_sem_id(s % 2U)), s + 1U);
    } else {
        if (!prefetched) {
            load_immutable_fields(rows, layout, bh, i, s % 2U);
        }
        if (kSchedule.is_later_streak_start(i, t)) {
            reload_grad_query(rows, layout, bh, i, t, s);
        }
    }
    cb_push_back(cb_query, kRowTiles);
    cb_push_back(cb_grad_output, kRowTiles);
    cb_push_back(cb_grad_query_in, kRowTiles);
}

// The next step may be the first of the next head, of query head next_bh.
template <typename Rows>
bool prefetch_next_packet(
    const Rows& rows, const Core& core, const Layout& layout, uint32_t t, uint32_t s, uint32_t next_bh) {
    if (s == core.last_step) {
        return false;
    }
    const uint32_t u = t == kLastStep ? 0U : t + 1U;
    const uint32_t next_row = kSchedule.pair(core.id, u).i;
    if (kSchedule.prev_consumer(next_row, u) != kNoCore) {
        return false;
    }
    cb_reserve_back(cb_query, kRowTiles);
    cb_reserve_back(cb_grad_output, kRowTiles);
    load_immutable_fields(rows, layout, next_bh, next_row, (s + 1U) % 2U);
    return true;
}

template <typename DstAddr>
void early_forward_immutable(const Layout& layout, uint32_t s, bool stat_ready, DstAddr dst_addr) {
    const Slot src = slot_of(layout, s % 2U);
    const Slot dst = slot_of(layout, (s + 1U) % 2U);
    const uint32_t packet_bytes = kRowTiles * layout.tile_bytes;
    noc_async_write(src.query, dst_addr(dst.query), packet_bytes);
    noc_async_write(src.grad_output, dst_addr(dst.grad_output), packet_bytes);
    if (stat_ready) {
        noc_async_write(src.stat_block, dst_addr(dst.stat_block), kBt * kStatBlockBytes);
    }
}

template <typename DstAddr>
void finish_forward_grad_query(const Layout& layout, uint32_t s, bool stat_sent, DstAddr dst_addr) {
    const Slot src = slot_of(layout, s % 2U);
    const Slot dst = slot_of(layout, (s + 1U) % 2U);
    if (!stat_sent) {
        noc_async_write(src.stat_block, dst_addr(dst.stat_block), kBt * kStatBlockBytes);
    }
    noc_async_write(src.grad_query, dst_addr(dst.grad_query), kRowTiles * layout.grad_tile_bytes);
    noc_async_write_barrier();
}

template <typename DstAddr>
void write_packet(const Layout& layout, uint32_t s, DstAddr dst_addr) {
    const Slot src = slot_of(layout, s % 2U);
    const Slot dst = slot_of(layout, (s + 1U) % 2U);
    const uint32_t packet_bytes = kRowTiles * layout.tile_bytes;
    noc_async_write(src.query, dst_addr(dst.query), packet_bytes);
    noc_async_write(src.grad_output, dst_addr(dst.grad_output), packet_bytes);
    noc_async_write(src.stat_block, dst_addr(dst.stat_block), kBt * kStatBlockBytes);
    noc_async_write(src.grad_query, dst_addr(dst.grad_query), kRowTiles * layout.grad_tile_bytes);
    noc_async_write_barrier();
}

// Core 1's column 1 -> T transition: the destination slot was freed by compute's pop of s - 1.
void forward_to_self(const Layout& layout, uint32_t s) {
    const uint32_t u = s + 1U;
    cb_reserve_back(cb_query, kRowTiles);
    cb_reserve_back(cb_grad_output, kRowTiles);
    cb_reserve_back(cb_grad_query_in, kRowTiles);
    write_packet(layout, s, [](uint32_t addr) { return get_noc_addr(addr); });
    noc_semaphore_set(get_sem_ptr(ready_sem_id(u % 2U)), u + 1U);
}

// Destinations 0 and 1 hold initial permits; later ones need the receiver's release of u - 2, tagged u + 1.
void start_forward_to_neighbor(const Core& core, const Layout& layout, uint32_t receiver, uint32_t s, bool stat_ready) {
    const uint32_t u = s + 1U;
    if (u >= 2U) {
        const uint32_t credit_sem = receiver == core.prev ? kCreditFromPrevSem : kCreditFromNextSem;
        noc_semaphore_wait_min(get_sem_ptr(credit_sem), u + 1U);
    }
    early_forward_immutable(layout, s, stat_ready, [&](uint32_t addr) { return neighbor_addr(core, receiver, addr); });
}

void finish_forward_to_neighbor(const Core& core, const Layout& layout, uint32_t receiver, uint32_t s, bool stat_sent) {
    const uint32_t u = s + 1U;
    finish_forward_grad_query(
        layout, s, stat_sent, [&](uint32_t addr) { return neighbor_addr(core, receiver, addr); });
    const uint32_t ready_addr = static_cast<uint32_t>(get_semaphore(ready_sem_id(u % 2U)));
    noc_inline_dw_write(neighbor_addr(core, receiver, ready_addr), u + 1U);
}

template <typename Rows>
void spill_grad_query(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t t, uint32_t s) {
    const uint32_t src = slot_of(layout, s % 2U).grad_query;
    relay_dataflow::write_pages_dual_noc(
        rows.grad_query, row_page(bh, i), src, live_row_tiles(i), layout.grad_tile_bytes, layout.dram_noc_mask);
    relay_dataflow::dual_noc_write_barrier();
    if (kSchedule.has_later_active(i, t)) {
        noc_semaphore_set(get_sem_ptr(kSpillDoneSem), s + 1U);
    }
}

template <typename Rows>
void send_packet(
    const Rows& rows, const Core& core, const Layout& layout, uint32_t bh, uint32_t i, uint32_t t, uint32_t s) {
    const uint32_t receiver = kSchedule.next_consumer(i, t);
    const bool stat_ready = kSchedule.prev_consumer(i, t) != kNoCore;
    if (receiver != kNoCore && receiver != core.id) {
        start_forward_to_neighbor(core, layout, receiver, s, stat_ready);
    }
    cb_wait_front(cb_grad_query_out, kRowTiles);
    if (receiver == core.id) {
        forward_to_self(layout, s);
    } else if (receiver != kNoCore) {
        finish_forward_to_neighbor(core, layout, receiver, s, stat_ready);
    } else {
        spill_grad_query(rows, layout, bh, i, t, s);
    }
    cb_pop_front(cb_grad_query_out, kRowTiles);
}

// The barrier completes the forward's readiness write before the slot is released.
void release_slot(const Core& core, uint32_t s) {
    cb_wait_front(cb_slot_release, 1U);
    cb_pop_front(cb_slot_release, 1U);
    noc_async_write_barrier();
    const uint32_t u = s + 2U;
    if (u > core.last_step) {
        return;
    }
    const uint32_t producer = kSchedule.producer(core.id, u % (kLastStep + 1U));
    if (producer == core.id) {
        return;
    }
    const uint32_t credit_sem = producer == core.prev ? kCreditFromNextSem : kCreditFromPrevSem;
    const uint32_t credit_addr = static_cast<uint32_t>(get_semaphore(credit_sem));
    noc_inline_dw_write(neighbor_addr(core, producer, credit_addr), u + 1U);
}

uint64_t dir_neighbor_addr(const Core& core, bool to_prev, uint32_t l1_addr) {
    return to_prev ? get_noc_addr(core.prev_x, core.prev_y, l1_addr) : get_noc_addr(core.next_x, core.next_y, l1_addr);
}

template <typename Rows>
void load_grad_query_dram(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t gi, uint32_t slot) {
    const uint32_t dst = slot_of(layout, slot).grad_query;
    relay_dataflow::read_pages_zero_padded_dual_noc(
        rows.grad_query,
        row_page(bh, gi),
        dst,
        live_row_tiles(gi),
        kRowTiles,
        layout.grad_tile_bytes,
        layout.dram_noc_mask);
    relay_dataflow::dual_noc_read_barrier();
}

template <typename Rows>
void spill_grad_query_mp(
    const Rows& rows, const Layout& layout, uint32_t bh, uint32_t gi, uint32_t s, bool inter_streak) {
    const uint32_t src = slot_of(layout, s % 2U).grad_query;
    relay_dataflow::write_pages_dual_noc(
        rows.grad_query, row_page(bh, gi), src, live_row_tiles(gi), layout.grad_tile_bytes, layout.dram_noc_mask);
    relay_dataflow::dual_noc_write_barrier();
    if (inter_streak) {
        noc_semaphore_set(get_sem_ptr(kSpillDoneSem), s + 1U);
    }
}

void start_forward_dir(
    const Core& core, const Layout& layout, bool to_prev, uint32_t s, uint32_t local_t, bool stat_ready) {
    const uint32_t u = s + 1U;
    if (local_t >= 1U) {
        const uint32_t credit_sem = to_prev ? kCreditFromPrevSem : kCreditFromNextSem;
        noc_semaphore_wait_min(get_sem_ptr(credit_sem), u + 1U);
    }
    early_forward_immutable(
        layout, s, stat_ready, [&](uint32_t addr) { return dir_neighbor_addr(core, to_prev, addr); });
}

void finish_forward_dir(const Core& core, const Layout& layout, bool to_prev, uint32_t s, bool stat_sent) {
    const uint32_t u = s + 1U;
    finish_forward_grad_query(
        layout, s, stat_sent, [&](uint32_t addr) { return dir_neighbor_addr(core, to_prev, addr); });
    const uint32_t ready_addr = static_cast<uint32_t>(get_semaphore(ready_sem_id(u % 2U)));
    noc_inline_dw_write(dir_neighbor_addr(core, to_prev, ready_addr), u + 1U);
}

void release_dir(
    const Core& core, uint32_t s, uint32_t local_t, uint32_t my_steps, bool prod_self, bool prod_is_prev) {
    cb_wait_front(cb_slot_release, 1U);
    cb_pop_front(cb_slot_release, 1U);
    noc_async_write_barrier();
    if (local_t + 2U >= my_steps || prod_self) {
        return;
    }
    const uint32_t credit_sem = prod_is_prev ? kCreditFromNextSem : kCreditFromPrevSem;
    const uint32_t credit_addr = static_cast<uint32_t>(get_semaphore(credit_sem));
    noc_inline_dw_write(dir_neighbor_addr(core, prod_is_prev, credit_addr), s + 3U);
}

void align_slot_parity() {
    cb_reserve_back(cb_query, kRowTiles);
    cb_push_back(cb_query, kRowTiles);
    cb_reserve_back(cb_grad_output, kRowTiles);
    cb_push_back(cb_grad_output, kRowTiles);
    cb_reserve_back(cb_grad_query_in, kRowTiles);
    cb_push_back(cb_grad_query_in, kRowTiles);
    cb_wait_front(cb_grad_query_out, kRowTiles);
    cb_pop_front(cb_grad_query_out, kRowTiles);
}

template <typename Rows>
void run_causal_diag_pass(
    const Rows& rows,
    const Core& core,
    const Layout& layout,
    const RelayPass& pass,
    uint32_t bh,
    uint32_t s_base,
    uint32_t& local_slots) {
    const uint32_t pos = core.id;
    const RelaySchedule sched(pass.active_cores, RelayScheduleMode::Causal);
    const uint32_t c = sched.snake_core_at(pos);
    bool prefetched = false;
    for (uint32_t t = 0U; t < pass.steps; ++t) {
        const uint32_t s = s_base + t;
        const uint32_t li = sched.pair(c, t).i;
        const uint32_t gi = pass.row_base + li;
        if (!prefetched) {
            cb_reserve_back(cb_query, kRowTiles);
            cb_reserve_back(cb_grad_output, kRowTiles);
        }
        cb_reserve_back(cb_grad_query_in, kRowTiles);
        if (sched.prev_consumer(li, t) != kNoCore) {
            noc_semaphore_wait_min(get_sem_ptr(ready_sem_id(s % 2U)), s + 1U);
        } else {
            if (!prefetched) {
                load_immutable_fields(rows, layout, bh, gi, s % 2U);
            }
            if (sched.is_later_streak_start(li, t)) {
                const uint32_t ep_sem = sched.spill_endpoint(li, t) == 1U ? kEndpoint1Sem : kEndpoint2Sem;
                noc_semaphore_wait_min(get_sem_ptr(ep_sem), s_base + sched.endpoint_threshold(li, t));
                load_grad_query_dram(rows, layout, bh, gi, s % 2U);
            } else if (pass.row_seeded) {
                load_grad_query_dram(rows, layout, bh, gi, s % 2U);
            }
        }
        cb_push_back(cb_query, kRowTiles);
        cb_push_back(cb_grad_output, kRowTiles);
        cb_push_back(cb_grad_query_in, kRowTiles);

        prefetched = false;
        if (t + 1U < pass.steps) {
            const uint32_t ni = sched.pair(c, t + 1U).i;
            if (sched.prev_consumer(ni, t + 1U) == kNoCore) {
                cb_reserve_back(cb_query, kRowTiles);
                cb_reserve_back(cb_grad_output, kRowTiles);
                load_immutable_fields(rows, layout, bh, pass.row_base + ni, (s + 1U) % 2U);
                prefetched = true;
            }
        }

        const uint32_t receiver = sched.next_consumer(li, t);
        const bool stat_ready = sched.prev_consumer(li, t) != kNoCore;
        if (receiver != kNoCore && receiver != c) {
            start_forward_dir(core, layout, sched.snake_index_of(receiver) < pos, s, t, stat_ready);
        }
        cb_wait_front(cb_grad_query_out, kRowTiles);
        if (receiver == c) {
            forward_to_self(layout, s);
        } else if (receiver != kNoCore) {
            finish_forward_dir(core, layout, sched.snake_index_of(receiver) < pos, s, stat_ready);
        } else {
            spill_grad_query_mp(rows, layout, bh, gi, s, sched.has_later_active(li, t));
        }
        cb_pop_front(cb_grad_query_out, kRowTiles);

        bool prod_self = true;
        bool prod_prev = false;
        if (t + 2U < pass.steps) {
            const uint32_t prod = sched.producer(c, t + 2U);
            prod_self = prod == c;
            prod_prev = sched.snake_index_of(prod) < pos;
        }
        release_dir(core, s, t, pass.steps, prod_self, prod_prev);
        ++local_slots;
    }
}

template <typename Rows>
void run_linear_pass(
    const Rows& rows,
    const Core& core,
    const Layout& layout,
    const RelayPass& pass,
    uint32_t bh,
    uint32_t s_base,
    uint32_t& local_slots) {
    const uint32_t pos = core.id;
    const uint32_t sub_idx = pos / pass.sub_cores;
    const uint32_t lin_p = (pos % pass.sub_cores) + 1U;
    const uint32_t n_rows = RelayHeadPlan::sub_strip_rows(pass, sub_idx);
    const uint32_t r0 = RelayHeadPlan::sub_strip_row_base(pass, sub_idx);
    const LinearPipelineSchedule lin(pass.sub_cores, n_rows);
    bool prefetched = false;
    for (uint32_t t = 0U; t < n_rows; ++t) {
        const uint32_t s = s_base + t;
        const uint32_t gi = r0 + lin.row_at(lin_p, t);
        if (!prefetched) {
            cb_reserve_back(cb_query, kRowTiles);
            cb_reserve_back(cb_grad_output, kRowTiles);
        }
        cb_reserve_back(cb_grad_query_in, kRowTiles);
        if (lin.prev_consumer(lin_p, t) != kNoCore) {
            noc_semaphore_wait_min(get_sem_ptr(ready_sem_id(s % 2U)), s + 1U);
        } else {
            if (!prefetched) {
                load_immutable_fields(rows, layout, bh, gi, s % 2U);
            }
            if (lin.is_later_streak_start(lin_p, t)) {
                noc_semaphore_wait_min(get_sem_ptr(kEndpoint1Sem), s_base + lin.endpoint_threshold(t));
                load_grad_query_dram(rows, layout, bh, gi, s % 2U);
            } else if (pass.row_seeded) {
                load_grad_query_dram(rows, layout, bh, gi, s % 2U);
            }
        }
        cb_push_back(cb_query, kRowTiles);
        cb_push_back(cb_grad_output, kRowTiles);
        cb_push_back(cb_grad_query_in, kRowTiles);

        prefetched = false;
        if (t + 1U < n_rows && lin.prev_consumer(lin_p, t + 1U) == kNoCore) {
            cb_reserve_back(cb_query, kRowTiles);
            cb_reserve_back(cb_grad_output, kRowTiles);
            load_immutable_fields(rows, layout, bh, r0 + lin.row_at(lin_p, t + 1U), (s + 1U) % 2U);
            prefetched = true;
        }

        const bool fwd_next = lin.next_consumer(lin_p, t) != kNoCore;
        const bool stat_ready = lin.prev_consumer(lin_p, t) != kNoCore;
        if (fwd_next) {
            start_forward_dir(core, layout, /*to_prev=*/false, s, t, stat_ready);
        }
        cb_wait_front(cb_grad_query_out, kRowTiles);
        if (fwd_next) {
            finish_forward_dir(core, layout, /*to_prev=*/false, s, stat_ready);
        } else {
            spill_grad_query_mp(rows, layout, bh, gi, s, lin.is_inter_streak_spill(lin_p, t));
        }
        cb_pop_front(cb_grad_query_out, kRowTiles);

        const bool prod_self = t + 2U >= n_rows || lin.producer(lin_p, t + 2U) == lin_p;
        release_dir(core, s, t, n_rows, prod_self, /*prod_is_prev=*/true);
        ++local_slots;
    }
}

template <typename Rows>
void run_single_block_pass(
    const Rows& rows, const Layout& layout, const RelayPass& pass, uint32_t bh, uint32_t s_base, uint32_t& local_slots) {
    const uint32_t gi = pass.row_base + 1U;
    cb_reserve_back(cb_query, kRowTiles);
    cb_reserve_back(cb_grad_output, kRowTiles);
    cb_reserve_back(cb_grad_query_in, kRowTiles);
    load_immutable_fields(rows, layout, bh, gi, s_base % 2U);
    if (pass.row_seeded) {
        load_grad_query_dram(rows, layout, bh, gi, s_base % 2U);
    }
    cb_push_back(cb_query, kRowTiles);
    cb_push_back(cb_grad_output, kRowTiles);
    cb_push_back(cb_grad_query_in, kRowTiles);

    cb_wait_front(cb_grad_query_out, kRowTiles);
    spill_grad_query_mp(rows, layout, bh, gi, s_base, /*inter_streak=*/false);
    cb_pop_front(cb_grad_query_out, kRowTiles);
    cb_wait_front(cb_slot_release, 1U);
    cb_pop_front(cb_slot_release, 1U);
    ++local_slots;
}

template <typename Rows>
void run_multi_pass_reader(const Rows& rows, const Layout& layout) {
    const Core core{
        get_arg_val<uint32_t>(0),
        0U,
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3),
        get_arg_val<uint32_t>(4),
        0U};
    const uint32_t heads = get_arg_val<uint32_t>(kHeadsArg);
    uint32_t s_base = 0U;
    uint32_t local_slots = 0U;
    uint32_t pass_seq = 0U;
    uint32_t target_barrier = 0U;
    for (uint32_t n = 0U; n < heads; ++n) {
        const uint32_t bh = query_head(n);
        for (uint32_t p_idx = 0U; p_idx < kHeadPlan.num_passes(); ++p_idx) {
            const RelayPass pass = kHeadPlan.pass(p_idx);
            if (core.id < pass.active_cores) {
                if (pass.kind == RelayPassKind::CausalDiag) {
                    run_causal_diag_pass(rows, core, layout, pass, bh, s_base, local_slots);
                } else if (pass.kind == RelayPassKind::LinearFull) {
                    run_linear_pass(rows, core, layout, pass, bh, s_base, local_slots);
                } else {
                    run_single_block_pass(rows, layout, pass, bh, s_base, local_slots);
                }
            }
            noc_async_write_barrier();
            noc_semaphore_set(get_sem_ptr(kPassReaderDoneSem), ++pass_seq);
            target_barrier += pass.num_sub_strips;
            noc_semaphore_wait_min(get_sem_ptr(kPassDoneSem), target_barrier);
            s_base += pass.steps;
            if ((local_slots & 1U) != (s_base & 1U)) {
                align_slot_parity();
                ++local_slots;
            }
        }
    }
    relay_dataflow::dual_noc_write_barrier();
}

}  // namespace

void kernel_main() {
    const Layout layout = capture_layout();
    const auto rows = make_row_tensors(
        TensorAccessor(kQueryArgs, get_common_arg_val<uint32_t>(0)),
        TensorAccessor(kGradOutputArgs, get_common_arg_val<uint32_t>(1)),
        TensorAccessor(kLseArgs, get_common_arg_val<uint32_t>(2)),
        TensorAccessor(kRowSumArgs, get_common_arg_val<uint32_t>(3)),
        TensorAccessor(kGradQueryArgs, get_common_arg_val<uint32_t>(4)));
    if constexpr (kMultiPass) {
        run_multi_pass_reader(rows, layout);
        return;
    }

    const Core core = read_core_args();

    bool prefetched = false;
    uint32_t s = 0U;
    for (uint32_t n = 0U; s <= core.last_step; ++n) {
        const uint32_t bh = query_head(n);
        const uint32_t next_bh = s + kLastStep < core.last_step ? query_head(n + 1U) : bh;
        for (uint32_t t = 0U; t <= kLastStep; ++t, ++s) {
            const uint32_t i = kSchedule.pair(core.id, t).i;
            receive_packet(rows, layout, bh, i, t, s, prefetched);
            prefetched = prefetch_next_packet(rows, core, layout, t, s, t == kLastStep ? next_bh : bh);
            send_packet(rows, core, layout, bh, i, t, s);
            release_slot(core, s);
        }
    }
    relay_dataflow::dual_noc_write_barrier();
}
