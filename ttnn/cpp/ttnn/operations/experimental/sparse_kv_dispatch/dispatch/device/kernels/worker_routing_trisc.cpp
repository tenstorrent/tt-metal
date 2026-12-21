// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch worker, CPU part on the TRISCs (dispatch_common.hpp plan layout):
//   - for each landed slot of its classes (class c on TRISC c % 3), wait for the arrival count and optional sequence
//     stamps, decode the packet entries, route them (straight on, turn: span), and write the slot's plan: the rows a
//     port gets, and per row its onward ports with their entry words;
//   - between decodes, route this chip's own rows of walker 3 pi + t (worker_origin.hpp) into the rings.
// The worker (BRISC / NCRISC) moves the rows (NoC reads and writes), opens and publishes the onward slots and returns
// credits. No NoC here; only small L1 words.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "dispatch_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_semaphore.hpp"
#include "worker_origin.hpp"

constexpr uint32_t kRowsPerPublish = 4;  // routed rows between ring publishes (the DM RISCs start on them)
template <size_t Offset, size_t Size>
constexpr auto ring_spans() {
    std::array<uint8_t, Size> spans{};
    for (size_t i = 0; i < Size; ++i) {
        spans[i] = kernel_compile_time_args[Offset + i];
    }
    return spans;
}

constexpr bool sharded_history = get_named_compile_time_arg_val("sharded_history");
constexpr bool direct_history = get_named_compile_time_arg_val("direct_history");
constexpr uint32_t history_split = get_named_compile_time_arg_val("history_split");
constexpr uint32_t sp_axis = get_named_compile_time_arg_val("sp_axis");
constexpr bool tp_sharded_queries = get_named_compile_time_arg_val("tp_sharded_queries");
constexpr auto link_count = get_named_compile_time_arg_val("link_count");
constexpr auto origin_offset = get_named_compile_time_arg_val("origin_offset");
constexpr auto part = get_named_compile_time_arg_val("part");
constexpr auto planner_count = get_named_compile_time_arg_val("planner_count");
constexpr auto replay_mode = get_named_compile_time_arg_val("replay_mode");
constexpr auto sequence_stamps = get_named_compile_time_arg_val("sequence_stamps");
constexpr uint32_t chip_count = get_named_compile_time_arg_val("chip_count");
constexpr uint32_t mesh_rows = get_named_compile_time_arg_val("mesh_rows");
constexpr uint32_t mesh_columns = get_named_compile_time_arg_val("mesh_columns");
constexpr bool wrap_columns = get_named_compile_time_arg_val("wrap_columns") != 0;
constexpr bool wrap_rows = get_named_compile_time_arg_val("wrap_rows") != 0;
constexpr uint32_t hop_class_count = get_named_compile_time_arg_val("hop_class_count");
constexpr uint32_t rows_per_packet = get_named_compile_time_arg_val("rows_per_packet");
constexpr uint32_t pool = get_named_compile_time_arg_val("pool");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t stripe = get_named_compile_time_arg_val("stripe");
constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl");
constexpr uint32_t cb_pool = get_named_compile_time_arg_val("cb_pool");
constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan");
constexpr uint32_t packet_slot_bytes = slot_bytes(rows_per_packet, row_bytes);
constexpr uint32_t trisc_index = UNPACK(0) MATH(1) PACK(2);
static constexpr auto x_spans = ring_spans<0, wrap_columns ? (2u << mesh_columns) : 1>();
static constexpr auto y_spans = ring_spans<x_spans.size(), wrap_rows ? (2u << mesh_rows) : 1>();
constexpr uint32_t walker_count = kRoutingTriscs * planner_count;

constexpr uint32_t bitmap_words_per_block = stripe / 32;
using MeshRouting = Routing<mesh_rows, mesh_columns, wrap_columns, wrap_rows>;

struct OriginRouter {
    const MeshRouting& routing;
    uint32_t local_mesh_row;
    uint32_t local_mesh_column;
    uint32_t local_chip_mask;
    uint32_t plan_base;
    const uint32_t planner_index = get_arg_val<uint32_t>(WorkerRuntimeArgs::planner_index);
    const uint32_t walker = kRoutingTriscs * planner_index + trisc_index;
    const uint32_t origin_base = plan_base + origin_offset;
    volatile OriginRoutingParameters* routing_params = reinterpret_cast<volatile OriginRoutingParameters*>(origin_base);
    volatile uint32_t* ring_headers[2] = {
        reinterpret_cast<volatile uint32_t*>(origin_base + origin_ring_offset(trisc_index, 0)),
        reinterpret_cast<volatile uint32_t*>(origin_base + origin_ring_offset(trisc_index, 1))};
    uint32_t produced[2] = {0, 0};
    bool routing_ready = false;
    bool routing_done = false;
    bool in_unit = false;
    bool in_word = false;
    uint32_t rows_routed = 0;  // (a publish every kRowsPerPublish rows begun: the ones before are complete)
    Deal deal{};
    uint32_t unit_index = 0;
    uint32_t unit_count = 0;
    uint32_t first_line_index = 0;
    uint32_t bitmap_word = 0;
    uint32_t first_group_word = 0;
    uint32_t group_word_end = 0;
    uint32_t assigned_row_mask = 0;
    uint32_t pending_rows = 0;
    uint32_t requester_count = 0;
    uint32_t local_block = 0;
    uint32_t word_in_block = 0;
    uint32_t first_bitmap_word = 0;
    uint32_t bitmap_word_end = 0;
    uint32_t use_summary = 0;
    uint32_t local_owner_index = 0;
    uint32_t active_port_mask = 0;
    uint32_t lines = 0;
    uint32_t requester_masks_address = 0;
    uint32_t has_split = 0;
    uint32_t split_block = 0;
    uint32_t words[chip_count];
    uint32_t requesting_chips[chip_count];
    uint32_t available_entries(uint32_t r) { return kOriginRingN - (produced[r] - ring_headers[r][kOriginConsumed]); }
    // Stage one entry in the selected ring. The data movement processor sees it when the producer count is
    // published.
    void append_entry(
        uint32_t r, uint32_t port_and_flags, uint32_t routing_word, uint32_t destination_mask, uint32_t local_row) {
        auto& entry = reinterpret_cast<volatile OriginEntry*>(
            ring_headers[r] + kOriginRingHeader / sizeof(uint32_t))[produced[r] % kOriginRingN];
        entry.port_and_flags = port_and_flags;
        entry.routing_word = routing_word;
        entry.destination_mask = destination_mask;
        entry.local_row = local_row;
        ++produced[r];
    }

    // the rows this call routes: its part's; a recording routes every part's, a REST row's entries tagged kOriginRest
    bool block_rest(uint32_t gblock) { return has_split != 0 && gblock >= split_block; }
    bool block_in_part(uint32_t gblock) {
        if constexpr (part == kAllRows || replay_mode == kRecordRoutes) {
            return true;
        }
        return block_rest(gblock) == (part == kRestRows);
    }

    // Make the staged entries visible before either consumer sees its new producer count.
    void publish_ring_counts() {
        local_semaphore::fence();
        ring_headers[0][kOriginProduced] = produced[0];
        ring_headers[1][kOriginProduced] = produced[1];
    }

    // Only the first 127 queries can request rows preceding this chunk. TwoBankIndex rotates the
    // first SP shard to query row zero. These queries therefore touch at most two successive SP
    // shards and only the first TP stripe of each when queries are TP sequence sharded.
    uint32_t history_distance = 0;
    uint32_t history_start = 0;
    static constexpr uint32_t chunk = stripe * chip_count;
    static constexpr uint32_t tp = sp_axis == 0 ? mesh_columns : mesh_rows;
    static constexpr uint32_t sp = sp_axis == 0 ? mesh_rows : mesh_columns;
    static constexpr uint32_t shard = stripe * tp;

    uint32_t receivers(uint32_t s) const {
        uint32_t mask = 0;
        for (uint32_t t = 0; t < (tp_sharded_queries ? 1u : tp); ++t) {
            mask |= 1u << (sp_axis == 0 ? s * mesh_columns + t : t * mesh_columns + s);
        }
        return mask;
    }

    void emit_history() {
        const uint32_t distance = history_distance;
        history_distance += walker_count;
        const uint32_t offset = history_start % chunk;
        const uint32_t first = offset / shard;
        const uint32_t until_next = shard - offset % shard;
        uint32_t mask = receivers(first);
        // TwoBankIndex clips individual keys at end-1. Padded queries still reference the
        // old tail, even when the valid input ends exactly on this shard boundary.
        if (128 - distance > until_next) {
            mask |= receivers((first + 1) % sp);
        }
        const uint32_t row = history_split + (offset + 2 * chunk - distance) % (2 * chunk);
        route_row(mask, row, kHistoryRow | row, kOriginRest);
    }

    // up to `budget` rows; true if anything happened
    bool route_ready_rows(uint32_t budget) {
        if (routing_done) {
            return false;
        }
        if (!routing_ready) {
            if (routing_params->ready == 0) {
                return false;
            }
            local_semaphore::fence();
            if constexpr (direct_history) {
                history_start = routing_params->history_start;
                active_port_mask = routing_params->active_port_mask;
                if (part != kPrefixRows &&
                    (sharded_history || routing_params->history_entry % chip_count == routing_params->owner_index)) {
                    history_distance = walker + 1;
                }
            }
            if constexpr (replay_mode == kReplayRoutes) {
                if (routing_params->replay) {
                    // Only history is layer-dependent. The recorded rows bypass the rings.
                    if constexpr (!direct_history) {
                        routing_done = true;
                        return true;
                    }
                    routing_ready = true;
                }
            }
            if (!routing_ready) {
                deal = Deal{
                    routing_params->first_work_unit,
                    routing_params->cold_unit_count,
                    routing_params->cold_split,
                    routing_params->hot_split,
                    routing_params->first_group,
                    routing_params->first_hot_group};
                first_bitmap_word = routing_params->first_bitmap_word;
                bitmap_word_end = routing_params->bitmap_word_end;
                use_summary = routing_params->use_summary;
                local_owner_index = routing_params->owner_index;
                active_port_mask = routing_params->active_port_mask;
                lines = routing_params->bitmap_lines_address;
                requester_masks_address = routing_params->requester_masks_address;
                has_split = routing_params->has_split;
                split_block = routing_params->split_block;
                first_line_index = routing_params->first_line_by_trisc[trisc_index];
                unit_count = routing_params->units_by_trisc[trisc_index];
                routing_ready = true;
            }
        }
        const uint32_t p0 = produced[0];
        const uint32_t p1 = produced[1];
        bool moved = false;
        while (budget != 0) {
            if constexpr (direct_history) {
                if constexpr (sharded_history) {
                    // Preserve the walker's normal row-to-link distribution. Each chip emits only its own four rows.
                    while (history_distance && history_distance < 128 && history_distance <= history_start &&
                           ((history_start - history_distance) % 128) / (128 / chip_count) !=
                               routing_params->owner_index) {
                        history_distance += walker_count;
                    }
                }
                if (history_distance && history_distance < 128 && history_distance <= history_start) {
                    if (available_entries(0) < kMeshDirections + 1 || available_entries(1) < kMeshDirections + 1) {
                        break;
                    }
                    emit_history();
                    moved = true;
                    --budget;
                    continue;
                }
            }
            if (!in_word) {
                if (!in_unit) {
                    if (unit_index == unit_count) {
                        publish_ring_counts();
                        local_semaphore::fence();
                        ring_headers[0][kOriginFin] = 1;
                        ring_headers[1][kOriginFin] = 1;
                        routing_done = true;
                        return true;
                    }
                    if (routing_params->lines_ready <= unit_index) {
                        break;  // (this unit's lines are still being read)
                    }
                    local_semaphore::fence();
                    const uint32_t work_unit = walker + unit_index * walker_count;
                    const uint32_t g = deal.group(work_unit);
                    assigned_row_mask = deal.rows(work_unit);
                    first_group_word =
                        g * kBitmapWordsPerGroup > first_bitmap_word ? g * kBitmapWordsPerGroup : first_bitmap_word;
                    group_word_end = g * kBitmapWordsPerGroup + kBitmapWordsPerGroup < bitmap_word_end
                                         ? g * kBitmapWordsPerGroup + kBitmapWordsPerGroup
                                         : bitmap_word_end;
                    bitmap_word = first_group_word;
                    in_unit = true;
                }
                if (bitmap_word == group_word_end) {
                    in_unit = false;
                    ++unit_index;
                    continue;
                }
                load_requesting_chips();
                in_word = true;
            }
            if (pending_rows == 0) {
                in_word = false;
                ++bitmap_word;
                continue;
            }
            constexpr uint32_t kMaxEntriesPerRow = kMeshDirections + 1;  // One local copy and one per outgoing port.
            if (available_entries(0) < kMaxEntriesPerRow || available_entries(1) < kMaxEntriesPerRow) {
                break;  // (the DM RISCs are behind: decode meanwhile)
            }
            if (++rows_routed % kRowsPerPublish == 0) {  // the rows so far to the DM RISCs now, not at the round's end
                publish_ring_counts();
            }
            const uint32_t k = __builtin_ctz(pending_rows);
            pending_rows &= pending_rows - 1;
            --budget;
            moved = true;
            emit_row(k);
        }
        if (produced[0] != p0 || produced[1] != p1) {
            publish_ring_counts();
        }
        return moved;
    }

    // Collect the chip bitmaps for the current word and keep only pending rows assigned to this walker.
    void load_requesting_chips() {
        const uint32_t u = bitmap_word - first_bitmap_word;
        local_block = u / bitmap_words_per_block;
        word_in_block = u % bitmap_words_per_block;
        pending_rows = 0;
        requester_count = 0;
        if (block_in_part(local_owner_index + local_block * chip_count)) {
            const uint32_t jj = first_line_index + unit_index;
            const volatile uint32_t* p =
                reinterpret_cast<volatile uint32_t*>(lines + jj * chip_count * 64) + (bitmap_word % 16);
            const uint32_t smask =
                use_summary ? reinterpret_cast<volatile uint32_t*>(
                                  requester_masks_address)[jj * kBitmapWordsPerGroup + (bitmap_word - first_group_word)]
                            : ~0u;
            if (smask != ~0u) {
                for (uint32_t m = smask; m != 0; m &= m - 1) {
                    const uint32_t i = __builtin_ctz(m);
                    const uint32_t v = p[i * 16];
                    words[requester_count] = v;
                    requesting_chips[requester_count++] = i;
                    pending_rows |= v;
                }
            } else {
                for (uint32_t i = 0; i < chip_count; ++i) {
                    const uint32_t v = routing_params->owned_words_by_chip[i] > u ? p[i * 16] : 0;
                    if (v != 0) {
                        words[requester_count] = v;
                        requesting_chips[requester_count++] = i;
                        pending_rows |= v;
                    }
                }
            }
            pending_rows &= assigned_row_mask;
        }
    }

    // For one bit in the current bitmap word, queue a local copy if needed and a route for each outgoing branch.
    void emit_row(uint32_t k) {
        uint32_t mask = 0;
        for (uint32_t z = 0; z < requester_count; ++z) {
            mask |= ((words[z] >> k) & 1) << requesting_chips[z];
        }
        const uint32_t in_block = word_in_block * 32 + k;
        const uint32_t row = (local_owner_index + local_block * chip_count) * stripe + in_block;
        const uint32_t local = local_block * stripe + in_block;
        const uint32_t tag =
            replay_mode == kRecordRoutes && block_rest(local_owner_index + local_block * chip_count) ? kOriginRest : 0;
        if constexpr (direct_history) {
            // The plan still ranks history at its old virtual addresses. Suppress those workspace reads.
            if (row >= history_split && row - history_split - history_start % chunk >= chunk) {
                return;
            }
        }
        route_row(mask, row, local, tag);
    }

    void route_row(uint32_t mask, uint32_t row, uint32_t local, uint32_t tag) {
        if (mask & local_chip_mask) {
            append_entry(0, kOriginKindCopy | tag, 0, 0, local);
        }
        const uint32_t m = mask & ~local_chip_mask;
        if (m == 0) {
            return;
        }
        const RowTree<mesh_rows, mesh_columns, wrap_columns, wrap_rows> tree(m);
        const uint32_t order = tree.order(routing, local_mesh_row, local_mesh_column, row);
        const uint32_t tie = hbit(row, kTieBit);
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t q =
                d * link_count + lane_of(row, link_count);  // (a row's link by its hash, not the walker's)
            if (!(active_port_mask >> q & 1)) {
                continue;
            }
            const uint32_t hops = tree.own_hops(routing, local_mesh_row, local_mesh_column, order, d, tie);
            if (hops != 0) {
                append_entry(origin_risc(q, planner_index), q | tag, entry_word0(row, hops, 0, order), m, local);
            }
        }
    }
};

// Write each row's onward routes and count the packet rows per direction so the worker can check staging
// capacity.
void decode_packet_rows(
    const MeshRouting& routing,
    uint32_t local_mesh_row,
    uint32_t local_mesh_column,
    uint32_t packet_direction,
    uint32_t slot_l1,
    uint32_t entry_count,
    volatile PacketPlanHeader* packet_plan) {
    const bool packet_moves_along_x = is_x_direction(packet_direction);
    auto* entries = reinterpret_cast<volatile uint32_t*>(slot_l1 + kSlotHeaderBytes);
    uint32_t need[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < entry_count; ++i) {
        const uint32_t w0 = entries[2 * i];
        const uint32_t m = entries[2 * i + 1];
        const uint32_t g = entry_row(w0);
        const uint32_t hops = entry_hops(w0);
        const uint32_t gen = entry_gen(w0);
        const uint32_t order = entry_order(w0);
        auto& row_route = reinterpret_cast<volatile RowRoute*>(packet_plan + 1)[i];
        uint32_t meta = 0;
        uint32_t outgoing_count = 0;
        // Append one onward copy to this row's route.
        auto out = [&](uint32_t outgoing_direction, uint32_t remaining_hops) {
            row_route.routing_entries[outgoing_count] = entry_word0(g, remaining_hops, gen + 1, order);
            meta |= outgoing_direction << direction_shift(outgoing_count);
            ++outgoing_count;
            ++need[outgoing_direction];
        };
        if (hops > 1) {
            out(packet_direction, hops - 1);
        }
        if (packet_moves_along_x == (order == 0)) {
            const uint32_t turn_span =
                routing.turn(!packet_moves_along_x, local_mesh_row, local_mesh_column, m, hbit(g, kTieBit));
            const uint32_t positive_turn_direction = packet_moves_along_x ? kPositiveY : kPositiveX;
            if (span_fwd(turn_span)) {
                out(positive_turn_direction, span_fwd(turn_span));
            }
            if (span_bwd(turn_span)) {
                out(opposite_direction(positive_turn_direction), span_bwd(turn_span));
            }
        }
        row_route.directions = meta | outgoing_count;
    }

    for (uint32_t outgoing_direction = 0; outgoing_direction < 4; ++outgoing_direction) {
        packet_plan->rows_per_direction[outgoing_direction] = need[outgoing_direction];
    }
}

void kernel_main() {
    const uint32_t incoming_port_direction = get_arg_val<uint32_t>(WorkerRuntimeArgs::incoming_direction);
    const uint32_t local_chip_index = get_arg_val<uint32_t>(WorkerRuntimeArgs::chip_index);

    // the worker's release (after the chip barrier, the plans' packet numbers zeroed); MATH and PACK wait in
    // get_tile_address's mailbox until UNPACK has passed it
    UNPACK((cb_wait_front(cb_plan, 1)));
    const uint32_t plan_base = align64(get_tile_address(cb_plan, 0));
    const uint32_t ctrl = get_tile_address(cb_ctrl, 0);
    const uint32_t pool_base = align64(get_tile_address(cb_pool, 0));
    auto* worker_control = reinterpret_cast<volatile WorkerControl*>(ctrl);

    const MeshRouting routing{x_spans.data(), y_spans.data()};
    const uint32_t local_mesh_row = local_chip_index / mesh_columns;
    const uint32_t local_mesh_column = local_chip_index % mesh_columns;
    const uint32_t packet_direction = opposite_direction(incoming_port_direction);
    const uint32_t local_chip_mask = 1u << local_chip_index;

    OriginRouter origin{routing, local_mesh_row, local_mesh_column, local_chip_mask, plan_base};
    uint32_t done[hop_class_count];
    bool ended[hop_class_count];
    uint32_t left = 0;
    for (uint32_t c = 0; c < hop_class_count; ++c) {
        done[c] = 0;
        ended[c] = c % kRoutingTriscs != trisc_index;
        left += ended[c] ? 0 : 1;
    }
    while (left != 0 || !origin.routing_done) {
        bool did = false;
        for (uint32_t c = 0; c < hop_class_count; ++c) {
            if (ended[c] || worker_control->arrived_packets[c] == done[c]) {
                continue;
            }
            did = true;
            const uint32_t s = done[c] % pool;
            const uint32_t slot_l1 = pool_base + pool_offset(c, s, pool, packet_slot_bytes);
            auto* h = reinterpret_cast<volatile uint32_t*>(slot_l1);
            if constexpr (sequence_stamps) {
                const uint32_t want = kSeqMagic | (done[c] + 1);
                while (h[kHeaderSequenceStamp] != want) {
                }
                auto* tr = reinterpret_cast<volatile uint32_t*>(
                    slot_l1 + seq_trailer(rows_per_packet, row_bytes, h[kHeaderEntryCount], h[kHeaderEndFlag] != 0));
                while (tr[0] != want) {
                }
            }
            local_semaphore::fence();
            auto* packet_plan = reinterpret_cast<volatile PacketPlanHeader*>(
                plan_base + pool_offset(c, s, pool, 1) * plan_slot_bytes(rows_per_packet));
            if (h[kHeaderEndFlag]) {
                ended[c] = true;
                --left;
            } else {
                decode_packet_rows(
                    routing,
                    local_mesh_row,
                    local_mesh_column,
                    packet_direction,
                    slot_l1,
                    h[kHeaderEntryCount],
                    packet_plan);
            }
            local_semaphore::fence();
            packet_plan->packet_sequence = done[c] + 1;  // (the plan is the worker's now)
            ++done[c];
        }
        origin.route_ready_rows(did ? 2 : 32);  // (decoding first: the forwarded traffic)
    }
}
