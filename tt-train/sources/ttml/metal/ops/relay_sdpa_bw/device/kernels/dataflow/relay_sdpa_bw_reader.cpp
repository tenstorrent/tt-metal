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
constexpr auto kQueryArgs = TensorAccessorArgs<11>();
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
constexpr uint32_t kT = kSchedule.T();
constexpr uint32_t kLastStep = kSchedule.last_step();

constexpr uint32_t ready_sem_id(uint32_t slot) {
    return slot == 0U ? kReady0Sem : kReady1Sem;
}

struct Neighbor {
    uint32_t x;
    uint32_t y;
    uint8_t noc;

    uint64_t addr(uint32_t l1_addr) const {
        return get_noc_addr(x, y, l1_addr, noc);
    }

    void signal(uint32_t sem, uint32_t tag) const {
        noc_inline_dw_write(addr(get_semaphore(sem)), tag, /*be=*/0xF, noc);
    }
};

Neighbor make_neighbor(uint32_t x, uint32_t y) {
    const int32_t dx = static_cast<int32_t>(x) - my_x[0];
    const int32_t dy = static_cast<int32_t>(y) - my_y[0];
    return {x, y, ttml::metal::ops::relay_sdpa_bw::relay_neighbor_noc(dx, dy, noc_size_x, noc_size_y)};
}

// Steps of all heads run as one schedule: global step s is local step s mod (kLastStep + 1) of head
// s / (kLastStep + 1). Semaphore tags and slot parities count global steps.
struct Core {
    uint32_t id;
    uint32_t prev;
    Neighbor prev_route;
    Neighbor next_route;
    uint32_t first_kv;
    uint32_t num_kv;
    uint32_t kv_stride;
    uint32_t group_size;
    uint32_t last_step;

    const Neighbor& route(uint32_t neighbor) const {
        return neighbor == prev ? prev_route : next_route;
    }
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
    const uint32_t first_kv = get_arg_val<uint32_t>(5);
    const uint32_t num_kv = get_arg_val<uint32_t>(6);
    const uint32_t kv_stride = get_arg_val<uint32_t>(7);
    const uint32_t group_size = get_arg_val<uint32_t>(8);
    return {
        id,
        kSchedule.prev_neighbor(id),
        make_neighbor(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2)),
        make_neighbor(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)),
        first_kv,
        num_kv,
        kv_stride,
        group_size,
        num_kv * group_size * (kLastStep + 1U) - 1U};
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
        static_cast<uint32_t>(get_tile_size(cb_grad_query_in))};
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

uint32_t row_page(uint32_t bh, uint32_t i) {
    return (bh * kT + i - 1U) * kRowTiles;
}

uint32_t stat_page(uint32_t bh, uint32_t i) {
    return (bh * kT + i - 1U) * kBt;
}

template <typename Rows>
void load_immutable_fields(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t s) {
    const Slot slot = slot_of(layout, s);
    const uint32_t first_row_page = row_page(bh, i);
    const uint32_t first_stat_page = stat_page(bh, i);
    using relay_dataflow::read_pages;
    read_pages(rows.query, first_row_page, slot.query, kRowTiles, layout.tile_bytes);
    read_pages(rows.grad_output, first_row_page, slot.grad_output, kRowTiles, layout.tile_bytes);
    read_pages(rows.lse, first_stat_page, slot.lse, kBt, layout.stat_tile_bytes);
    read_pages(rows.row_sum, first_stat_page, slot.row_sum, kBt, layout.stat_tile_bytes);
    noc_async_read_barrier();
    cb_reserve_back(cb_stats_ready, 1U);
    cb_push_back(cb_stats_ready, 1U);
}

// The endpoint copy certifies the spill at t_prev(i, t), not t - 1: the row is inactive at t - 1.
template <typename Rows>
void reload_grad_query(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t t, uint32_t s) {
    const uint32_t endpoint_sem = kSchedule.spill_endpoint(i, t) == 1U ? kEndpoint1Sem : kEndpoint2Sem;
    noc_semaphore_wait_min(get_sem_ptr(endpoint_sem), s - t + kSchedule.endpoint_threshold(i, t));
    const uint32_t dst = slot_of(layout, s % 2U).grad_query;
    relay_dataflow::read_pages(rows.grad_query, row_page(bh, i), dst, kRowTiles, layout.grad_tile_bytes);
    noc_async_read_barrier();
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

void early_forward_immutable(const Layout& layout, uint32_t s, bool stat_ready, const Neighbor& peer) {
    const Slot src = slot_of(layout, s % 2U);
    const Slot dst = slot_of(layout, (s + 1U) % 2U);
    const uint32_t packet_bytes = kRowTiles * layout.tile_bytes;
    noc_async_write(src.query, peer.addr(dst.query), packet_bytes, peer.noc);
    noc_async_write(src.grad_output, peer.addr(dst.grad_output), packet_bytes, peer.noc);
    if (stat_ready) {
        noc_async_write(src.stat_block, peer.addr(dst.stat_block), kBt * kStatBlockBytes, peer.noc);
    }
}

void finish_forward_grad_query(const Layout& layout, uint32_t s, bool stat_sent, const Neighbor& peer) {
    const Slot src = slot_of(layout, s % 2U);
    const Slot dst = slot_of(layout, (s + 1U) % 2U);
    if (!stat_sent) {
        noc_async_write(src.stat_block, peer.addr(dst.stat_block), kBt * kStatBlockBytes, peer.noc);
    }
    noc_async_write(src.grad_query, peer.addr(dst.grad_query), kRowTiles * layout.grad_tile_bytes, peer.noc);
    noc_async_write_barrier(peer.noc);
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
    early_forward_immutable(layout, s, stat_ready, core.route(receiver));
}

void finish_forward_to_neighbor(const Core& core, const Layout& layout, uint32_t receiver, uint32_t s, bool stat_sent) {
    const uint32_t u = s + 1U;
    const auto& peer = core.route(receiver);
    finish_forward_grad_query(layout, s, stat_sent, peer);
    peer.signal(ready_sem_id(u % 2U), u + 1U);
}

template <typename Rows>
void spill_grad_query(const Rows& rows, const Layout& layout, uint32_t bh, uint32_t i, uint32_t t, uint32_t s) {
    const uint32_t src = slot_of(layout, s % 2U).grad_query;
    relay_dataflow::write_pages(rows.grad_query, row_page(bh, i), src, kRowTiles, layout.grad_tile_bytes);
    noc_async_write_barrier();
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

// Ready and credit writes can target different neighbors on different NoCs.
void drain_neighbor_writes() {
    noc_async_write_barrier(0U);
    noc_async_write_barrier(1U);
}

// Complete the forward's readiness write before releasing the slot.
void release_slot(const Core& core, uint32_t s) {
    cb_wait_front(cb_slot_release, 1U);
    cb_pop_front(cb_slot_release, 1U);
    drain_neighbor_writes();
    const uint32_t u = s + 2U;
    if (u > core.last_step) {
        return;
    }
    const uint32_t producer = kSchedule.producer(core.id, u % (kLastStep + 1U));
    if (producer == core.id) {
        return;
    }
    const uint32_t credit_sem = producer == core.prev ? kCreditFromNextSem : kCreditFromPrevSem;
    core.route(producer).signal(credit_sem, u + 1U);
}

}  // namespace

void kernel_main() {
    const Core core = read_core_args();
    const Layout layout = capture_layout();
    const auto rows = make_row_tensors(
        TensorAccessor(kQueryArgs, get_common_arg_val<uint32_t>(0)),
        TensorAccessor(kGradOutputArgs, get_common_arg_val<uint32_t>(1)),
        TensorAccessor(kLseArgs, get_common_arg_val<uint32_t>(2)),
        TensorAccessor(kRowSumArgs, get_common_arg_val<uint32_t>(3)),
        TensorAccessor(kGradQueryArgs, get_common_arg_val<uint32_t>(4)));

    bool prefetched = false;
    uint32_t s = 0U;
    for (uint32_t r = 0U, kv = core.first_kv; r < core.num_kv; ++r, kv += core.kv_stride) {
        for (uint32_t gi = 0U; gi < core.group_size; ++gi) {
            const uint32_t bh = kv * core.group_size + gi;
            const uint32_t next_bh =
                gi + 1U < core.group_size ? bh + 1U
                                          : (r + 1U < core.num_kv ? (kv + core.kv_stride) * core.group_size : bh);
            for (uint32_t t = 0U; t <= kLastStep; ++t, ++s) {
                const uint32_t i = kSchedule.pair(core.id, t).i;
                receive_packet(rows, layout, bh, i, t, s, prefetched);
                prefetched = prefetch_next_packet(rows, core, layout, t, s, t == kLastStep ? next_bh : bh);
                send_packet(rows, core, layout, bh, i, t, s);
                release_slot(core, s);
            }
        }
    }
    drain_neighbor_writes();
}
