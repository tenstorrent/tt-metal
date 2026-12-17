// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "combine_host.hpp"
#include "ttnn/operations/experimental/moe_block/common/kernels/quantized_row.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <tuple>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

RowSlot row_slot(uint32_t W, uint32_t format, uint32_t producers) {
    namespace qr = quantized_row;
    const auto f = static_cast<qr::Format>(format);
    TT_FATAL(
        format <= 2 && qr::valid_shape(f, W, producers),
        "routed_experts_combine: rows of {} values in format {} from {} producers (quantized_row.hpp)",
        W,
        format,
        producers);
    RowSlot p;
    p.format = format;
    p.producers = qr::is_quantized(f) ? producers : 0;
    p.row_bytes = qr::row_bytes(f, W, p.producers);
    p.out_row_bytes = W * 2;
    p.row_tiles = (W + qr::kFlatTileValues - 1) / qr::kFlatTileValues;
    p.slot_bytes = align64(align64(p.row_bytes) + 32);
    p.row_page_bytes = qr::row_page_bytes(f);
    p.factor_page_bytes = qr::factor_page_bytes(f);
    p.cells_bytes = qr::cells_bytes(f, p.producers);
    return p;
}

StateLayout state_layout(uint32_t N, uint32_t A, uint32_t grants_per_source, uint32_t row_headers) {
    const uint32_t AP = (A + 3) / 4 * 4;
    const uint32_t rw = align64(4ull * N * AP);
    StateLayout s;
    s.grants_per_source = grants_per_source;
    s.credits_received_offset = 0;
    s.rows_sent_offset = rw;
    s.credits_to_return_offset = 2 * rw;
    s.ring_layouts_received_offset = 3 * rw;
    s.ring_layouts_to_forward_offset = 4 * rw;
    s.rows_sent_at_call_start_offset = 5 * rw;
    s.counts_offset = 6 * rw;
    if (grants_per_source) {  // (shared landing: the grant rings, before the counts)
        s.grant_ids_offset = s.counts_offset;
        s.grant_snapshots_offset = align64(s.grant_ids_offset + 4ull * N * AP * grants_per_source);
        s.counts_offset = align64(s.grant_snapshots_offset + 4ull * N * AP * (1 + grants_per_source));
    }
    s.misc_words_offset = s.counts_offset + 512;
    s.row_headers_offset = s.misc_words_offset + kMiscBytes;
    s.rings_offset = align64(
        s.row_headers_offset + N * row_headers * kHeaderStride + row_headers * 4 * AP * (1 + grants_per_source));
    return s;
}

uint32_t acc_cb_bytes(uint32_t S, uint32_t A, const RowSlot& row, uint32_t rows, uint32_t tab) {
    const uint32_t max_tokens_per_accumulator = (S + A - 1) / A;
    const uint32_t NT = row.row_tiles;
    return align64(tab) + align64(rows * NT * row.row_page_bytes) + align64(rows * 32) +
           align64(max_tokens_per_accumulator * NT * 4096) + align64(2 * NT * kTile) + align64(rows * kTile) +
           align64(rows * NT * row.factor_page_bytes) + align64((rows + 1) * row.cells_bytes) +
           align64(kFinishedCbPages * 32) + align64(32);
}

CombineLayout combine_l1_layout(
    uint32_t N,
    uint32_t S,
    uint32_t W,
    uint32_t A,
    uint32_t arena_bytes,
    bool accumulators_on_ports,
    uint32_t injection_ring_slots_wanted,
    uint32_t depth,
    uint32_t local_ring_slots_reserved,
    bool shared_landing,
    uint32_t pool_slots,
    uint32_t row_headers,
    uint32_t row_format,
    uint32_t row_producers) {
    const auto pc = row_slot(W, row_format, row_producers);
    const int64_t slot_bytes = pc.slot_bytes;
    const int64_t state_bytes = state_layout(N, A, shared_landing ? kGrants : 0, row_headers).rings_offset;
    const uint32_t max_tokens_per_accumulator = (S + A - 1) / A;
    CombineLayout out;
    out.slot_bytes = pc.slot_bytes;
    out.accumulator_fp32_bytes = max_tokens_per_accumulator * pc.row_tiles * 4096;
    out.accumulator_cb_bytes = acc_cb_bytes(S, A, pc, pool_slots > 0 ? kPoolRows : 2);
    out.state_bytes = static_cast<uint32_t>(state_bytes);
    const int64_t arena = arena_bytes;
    int64_t accumulator_cb_bytes = out.accumulator_cb_bytes;
    auto fail = [&](std::string why) {
        out.fits = false;
        out.why = std::move(why);
        return out;
    };
    int64_t injection_ring_slots = injection_ring_slots_wanted;
    const int64_t kept = accumulators_on_ports
                             ? (local_ring_slots_reserved + std::min<int64_t>(32, injection_ring_slots)) * slot_bytes
                             : local_ring_slots_reserved * slot_bytes;
    // (Python floor division: a negative budget floors toward -inf)
    auto fdiv = [](int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
    // (the landing pool on the flat cores: each accumulator's share of their slots, nothing in its own L1)
    const bool landing_on_flat_expert_cores = pool_slots > 0;
    const int64_t fit = landing_on_flat_expert_cores
                            ? static_cast<int64_t>(pool_slots / A)
                            : fdiv(arena - state_bytes - accumulator_cb_bytes - kept, slot_bytes);
    const int64_t landing_slots_cap = !shared_landing
                                          ? std::numeric_limits<int64_t>::max()
                                          : int64_t(landing_on_flat_expert_cores ? kSharedFlatPslMax : kSharedPslMax);
    const int64_t landing_slots_per_accumulator =
        std::min<int64_t>({static_cast<int64_t>(depth) * (N - 1), fit, landing_slots_cap});
    if (shared_landing && landing_on_flat_expert_cores) {  // (CB_TAB holds the pool's owners / free list: sized by it)
        out.accumulator_cb_bytes = acc_cb_bytes(
            S, A, pc, kPoolRows, acc_tab_bytes(true, static_cast<uint32_t>(landing_slots_per_accumulator)));
        accumulator_cb_bytes = out.accumulator_cb_bytes;
    }
    out.landing_slots_per_accumulator = static_cast<int32_t>(landing_slots_per_accumulator);
    out.landing_slots_per_source = N > 1 ? static_cast<int32_t>(fdiv(landing_slots_per_accumulator, N - 1)) : 0;
    out.has_landing_slots = true;
    if (landing_slots_per_accumulator < static_cast<int64_t>(N) - 1) {
        return fail(
            fmt::format("landing pool {} < {} slots (one per source chip)", landing_slots_per_accumulator, N - 1));
    }
    if (landing_slots_per_accumulator >= 4096) {
        return fail("landing pool >= 4096 slots (12-bit ring fields)");
    }
    const int64_t accumulator_area =
        state_bytes + (landing_on_flat_expert_cores ? 0 : landing_slots_per_accumulator * slot_bytes);
    const int64_t accumulator_area_end = align64(accumulator_area) + accumulator_cb_bytes;
    int64_t local_ring_slots = 0, accumulator_core_bytes = 0, port_core_bytes = 0;
    if (accumulators_on_ports) {
        local_ring_slots = std::min<int64_t>(
            16,
            fdiv(arena - accumulator_area_end - std::min<int64_t>(32, injection_ring_slots) * slot_bytes, slot_bytes));
        injection_ring_slots = std::min<int64_t>(
            injection_ring_slots, fdiv(arena - accumulator_area_end - local_ring_slots * slot_bytes, slot_bytes));
        if (local_ring_slots < 2 || injection_ring_slots < 8) {
            return fail(fmt::format(
                "accumulators_on_ports: local ring {} / injection ring {} slots",
                local_ring_slots,
                injection_ring_slots));
        }
        accumulator_core_bytes =
            accumulator_area_end + local_ring_slots * slot_bytes + injection_ring_slots * slot_bytes;
        port_core_bytes = accumulator_core_bytes;
    } else {
        local_ring_slots = std::min<int64_t>(16, fdiv(arena - accumulator_area_end, slot_bytes));
        if (local_ring_slots < 2) {
            return fail(fmt::format("no room for the accumulators' local ring ({} slots)", local_ring_slots));
        }
        accumulator_core_bytes = accumulator_area_end + local_ring_slots * slot_bytes;
        port_core_bytes = align64(state_bytes + injection_ring_slots * slot_bytes) + kTabCbBytes;
        if (port_core_bytes > arena) {
            return fail(fmt::format("port: {} KB > the arena's {} KB", port_core_bytes >> 10, arena >> 10));
        }
    }
    out.injection_ring_slots = static_cast<uint32_t>(injection_ring_slots);
    out.local_ring_slots = static_cast<uint32_t>(local_ring_slots);
    out.accumulator_core_bytes = static_cast<uint32_t>(accumulator_core_bytes);
    out.port_core_bytes = static_cast<uint32_t>(port_core_bytes);
    out.has_ring_sizes = true;
    return out;
}

CombineAuto combine_auto(
    uint32_t N,
    uint32_t S,
    uint32_t W,
    uint32_t free_core_count,
    uint32_t port_core_count,
    uint32_t arena_bytes,
    uint32_t depth,
    uint32_t a_max,
    std::optional<CombineMode> mode,
    CombineLanding landing,
    uint32_t pool_slots,
    uint32_t row_headers,
    uint32_t row_format,
    uint32_t row_producers) {
    const bool shared_landing = landing_shared(landing);
    if (!landing_on_flat(landing)) {
        pool_slots = 0;
    }
    CombineAuto res;
    std::vector<std::string> why;
    auto score = [](const CombineAutoChoice& c) {
        return std::make_tuple(
            std::min<uint32_t>(c.layout.landing_slots_per_source, 3),
            std::min<uint32_t>(c.layout.injection_ring_slots, 64),
            c.layout.landing_slots_per_source,
            c.local_ring_slots_reserved,
            c.layout.landing_slots_per_accumulator);
    };
    for (const bool accumulators_on_ports : {false, true}) {
        const int64_t accumulator_core_budget = accumulators_on_ports
                                                    ? static_cast<int64_t>(free_core_count)
                                                    : static_cast<int64_t>(free_core_count) - port_core_count;
        // (the y writers address the chip's ports, then every accumulator: at most kHandoffDests destinations -
        // DeepSeek V4.1-Flash's narrower rows leave cores for 27 accumulators, 35 destinations with its 8 ports)
        const int64_t A = std::min<int64_t>(
            {static_cast<int64_t>(a_max), accumulator_core_budget, int64_t(kHandoffDests) - port_core_count});
        const char* name = accumulators_on_ports ? "accumulators_on_ports" : "ports apart";
        if (mode.has_value() && *mode != (accumulators_on_ports ? CombineMode::AccOnPorts : CombineMode::PortsApart)) {
            continue;
        }
        if (A < 1 || (accumulators_on_ports && static_cast<int64_t>(port_core_count) > A)) {
            why.push_back(fmt::format("{}: {} accumulator cores", name, A));
            continue;
        }
        std::optional<CombineAutoChoice> mode_best;
        CombineLayout last;
        for (const uint32_t local_reserve : {8u, 2u}) {
            for (const uint32_t injection_slots : {64u, 32u, 16u, 8u}) {
                auto lay = combine_l1_layout(
                    N,
                    S,
                    W,
                    static_cast<uint32_t>(A),
                    arena_bytes,
                    accumulators_on_ports,
                    injection_slots,
                    depth,
                    local_reserve,
                    shared_landing,
                    pool_slots,
                    row_headers,
                    row_format,
                    row_producers);
                if (!lay.fits) {
                    last = lay;
                    continue;
                }
                CombineAutoChoice cand{
                    accumulators_on_ports,
                    static_cast<uint32_t>(A),
                    injection_slots,
                    depth,
                    local_reserve,
                    shared_landing,
                    lay};
                if (!mode_best || score(cand) > score(*mode_best)) {
                    mode_best = cand;
                }
            }
        }
        if (!mode_best) {
            why.push_back(fmt::format("{} A {}: {} at the shallowest rings", name, A, last.why));
            continue;
        }
        (accumulators_on_ports ? res.accumulators_on_ports : res.ports_apart) = mode_best;
    }
    for (const auto* m : {&res.ports_apart, &res.accumulators_on_ports}) {  // (the modes ranked as combine_choice_key)
        if (!m->has_value()) {
            continue;
        }
        uint32_t a_ref = (*m)->accumulator_count;
        for (const auto* o : {&res.ports_apart, &res.accumulators_on_ports}) {
            a_ref = o->has_value() ? std::max(a_ref, (*o)->accumulator_count) : a_ref;
        }
        if (!res.best || combine_choice_key(**m, a_ref) > combine_choice_key(*res.best, a_ref)) {
            res.best = *m;
        }
    }
    res.fits = res.best.has_value();
    if (!res.fits) {
        for (size_t i = 0; i < why.size(); ++i) {
            res.why += (i ? "; " : "") + why[i];
        }
    }
    return res;
}

std::tuple<uint32_t, bool, uint32_t, uint32_t, uint32_t, uint32_t> combine_choice_key(
    const CombineAutoChoice& c, uint32_t a_ref) {
    return std::make_tuple(
        std::min<uint32_t>(c.layout.landing_slots_per_source, 3),
        2 * c.accumulator_count >= a_ref,
        std::min<uint32_t>(c.layout.injection_ring_slots, 64),
        static_cast<uint32_t>(c.layout.landing_slots_per_source),
        c.accumulator_count,
        c.layout.local_ring_slots);
}

CreditPolicy credit_policy(
    uint32_t N, uint32_t landing_slots_per_source, bool shared_landing, std::optional<uint32_t> batch) {
    // Batch b pending credits per source snapshot, including any initial grants.
    // - > 16 chips (a Galaxy): 8, or 6 us old - with 31 sources the snapshots' own traffic counts;
    // - 16 chips (a Galaxy's 4x4 sub-torus) with landing rings (each source its own receive slots): 4 - with the ports
    //   spread over the core columns (port_placement.cpp) the rows drain fast enough that a batch of 8 holds the
    //   sources back;
    // - a shared landing (one receive pool for all sources) at <= 16 chips: 1 - a credit is on its source's critical
    //   path;
    // - fewer chips with landing rings: at most half a source's slots (D), else a source with D slots waits for 8
    //   consumed rows (or the age).
    // A config's credit_batch wins.
    CreditPolicy p;
    const uint32_t b = batch                        ? std::max<uint32_t>(1, *batch)
                       : N > 16                     ? 8u
                       : N == 16 && !shared_landing ? 4u
                       : shared_landing             ? 1u
                                                    : std::clamp<uint32_t>(landing_slots_per_source / 2, 1, 8);
    p.return_credits_after_rows = b;
    p.idle_snapshot_rows = b;
    return p;
}

uint32_t acc_on_ports_arena_reserve(uint32_t flat_static_bytes) {
    return align64(flat_static_bytes) + kWriterWordsRows * 64 + 2048;
}

uint32_t exchange_arena_reserve(uint32_t static_cb_bytes) { return acc_on_ports_arena_reserve(static_cb_bytes) + 1024; }

uint32_t exchange_arena_bytes(uint32_t largest_free_bytes, uint32_t reserve) {
    const int64_t rows =
        (static_cast<int64_t>(largest_free_bytes) - reserve) / 64 / 32 * 32 - kWriterWordsRows - kArgsRows;
    TT_FATAL(
        rows > 0,
        "routed_experts_combine: no L1 left for the arena ({} B free, {} B reserve)",
        largest_free_bytes,
        reserve);
    return static_cast<uint32_t>(rows * 64);
}

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
