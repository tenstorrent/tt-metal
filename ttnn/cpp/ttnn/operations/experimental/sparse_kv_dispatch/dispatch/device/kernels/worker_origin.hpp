// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch: the planners' work on the worker cores. Worker core i is producer i of class 0 (freed words
// freed_origin_slots, its own class-0 staging after the worker's, dispatch_common.hpp origin_slot_off). Its TRISCs
// route: walker w = 3 i + t (TRISC t) takes units w, w + 3 P, ... (the planner's dealing over 3 P walkers) and writes
// origin entries (a row's port, entry word 0, mask, local row; or a local copy) into rings in L1, one ring a (TRISC,
// DM RISC). BRISC reads the slices' headers, summaries and lines first (and, on core 0, does the chip barrier and the
// slice exchange); then BRISC and NCRISC place their rings' rows in class-0 staging (DRAM reads over the NoC), publish
// them to TX and send done(0), between forwarding (forwarding first). Port q goes to DM RISC origin_risc(q, i); copies
// to BRISC. Layout: the origin area at origin_offset in the plan CB: the params (kOriginParamsBytes), then the 6 rings.
#pragma once

#include <cstdint>

#include "dispatch_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"

constexpr uint32_t kRoutingTriscs = 3;
constexpr uint32_t kDataMovementRiscs = 2;
constexpr uint32_t kBitmapWordsPerGroup = 2;

// BRISC fills these fields before publishing ready to the routing TRISCs.
struct alignas(64) OriginRoutingParameters {
    uint32_t ready;
    uint32_t first_work_unit;
    uint32_t cold_unit_count;
    uint32_t cold_split;
    uint32_t hot_split;
    uint32_t first_group;
    uint32_t first_hot_group;
    uint32_t first_bitmap_word;
    uint32_t use_summary;
    uint32_t owner_index;
    uint32_t has_split;
    uint32_t split_block;
    uint32_t active_port_mask;
    uint32_t bitmap_lines_address;
    uint32_t requester_masks_address;
    uint32_t cache_slot_base;
    uint32_t bitmap_word_end;
    uint32_t first_line_by_trisc[kRoutingTriscs];
    uint32_t units_by_trisc[kRoutingTriscs];
    uint32_t replay;
    uint32_t lines_ready;
    uint32_t history_start;
    uint32_t history_entry;
    uint32_t owned_words_by_chip[kPlanTableMaxDevices];
};

enum DispatchPart : uint32_t { kAllRows, kPrefixRows, kRestRows };
enum DispatchReplayMode : uint32_t { kReplayDisabled, kRecordRoutes, kReplayRoutes };
enum RecorderStatus : uint32_t { kRecorded, kReplayed, kRoutedAgain };

struct OriginEntry {
    uint32_t port_and_flags;
    uint32_t routing_word;
    uint32_t destination_mask;
    uint32_t local_row;
};

struct alignas(64) ReplayHeader {
    uint32_t recorder_count;
    uint32_t link_count;
    uint32_t active_port_mask;
    uint32_t format_tag;
    uint32_t direct_history;
    uint32_t generation;
};

struct alignas(64) RecorderSummary {
    uint32_t prefix_entries;
    uint32_t rest_entries;
    uint32_t status;
};
constexpr uint32_t recorder_summary_offset(uint32_t recorder) {
    return sizeof(ReplayHeader) + recorder * sizeof(RecorderSummary);
}
constexpr uint32_t kReplayPageBytes = 4096;
constexpr uint32_t kReplayEntriesPerPage = kReplayPageBytes / sizeof(OriginEntry);
constexpr uint32_t kRecorderSlots = (kReplayPageBytes - sizeof(ReplayHeader)) / sizeof(RecorderSummary);
constexpr uint32_t kRecordBatchEntries = 64;
// A transient local_row with this bit holds the virtual global row, even for local copies.
constexpr uint32_t kHistoryRow = 1u << 31;
constexpr uint32_t kOriginPortMask = 0xff;
constexpr uint32_t kRecorderOverflow = UINT32_MAX;

constexpr uint32_t kOriginRingN = 256;  // entries a ring (16 B each)
constexpr uint32_t kOriginRingHeader = 64;
constexpr uint32_t kOriginRingBytes = kOriginRingHeader + kOriginRingN * sizeof(OriginEntry);
constexpr uint32_t kOriginParamsBytes = sizeof(OriginRoutingParameters);
constexpr uint32_t kOriginRings = kRoutingTriscs * kDataMovementRiscs;  // (TRISC t, DM RISC r) at t * 2 + r
constexpr uint32_t origin_bytes() { return kOriginParamsBytes + kOriginRings * kOriginRingBytes; }
// the DM RISC that places planner pi's rows for port q = d * L + l: (q + pi) % 2, so (with 2 links) each link's rows
// are placed by BRISC on half the cores and by NCRISC on the other half
constexpr uint32_t origin_risc(uint32_t q, uint32_t pi) { return (q + pi) % 2; }
// Each recorder writes its prefix entries from the beginning of its segment and its REST entries from the end.
// Page zero holds a ReplayHeader followed by one RecorderSummary per recorder.
constexpr uint32_t kRecMagicPT = 0x4b565032;  // "KVP2" (two streams a recorder)
// a recorder's capacity in entries for `rows` own rows over `recorders`: up to 5 entries a row (4 directions and its
// local copy), x2 for the deal's imbalance, plus the coarsest deal's lumps (3 walkers' 64-row groups); a multiple of 4
// (every stream starts on 64 B). A recorder past it marks overflow and the replays route instead (exact).
template <typename Count>
constexpr Count recorder_capacity(Count rows, Count recorders) {
    constexpr Count max_entries_per_row = kMeshDirections + 1;  // onward ports and a local copy
    constexpr Count entries_per_line = 64 / sizeof(OriginEntry);
    const Count entries_per_recorder = (max_entries_per_row * rows + recorders - 1) / recorders;
    const Count group_rows = kBitmapWordsPerGroup * kPlanTableRowsPerWord;
    const Count capacity = 2 * entries_per_recorder + kRoutingTriscs * max_entries_per_row * group_rows + group_rows;
    return (capacity + entries_per_line - 1) / entries_per_line * entries_per_line;
}
constexpr uint32_t origin_ring_offset(uint32_t t, uint32_t r) {
    return kOriginParamsBytes + (t * 2 + r) * kOriginRingBytes;
}
// ring header words: produced (the TRISC), fin (the TRISC: no more), consumed (the DM RISC, its own 16 B)
constexpr uint32_t kOriginProduced = 0;
constexpr uint32_t kOriginFin = 1;
constexpr uint32_t kOriginConsumed = 4;
// entry word 0: port q | kOriginKindCopy (a local copy, no port) | kOriginRest (a REST row: not in the PREFIX part)
constexpr uint32_t kOriginKindCopy = 1u << 8;
constexpr uint32_t kOriginRest = 1u << 12;

// The dealing: units v (of this part) -> group and row mask
struct Deal {
    uint32_t v_first;
    uint32_t n_cold;
    uint32_t cold_split;
    uint32_t hot_split;
    uint32_t g_lo;
    uint32_t g_hot;
    uint32_t group(uint32_t v0) const {
        const uint32_t v = v0 + v_first;
        return v < n_cold ? g_lo + v / cold_split : g_hot + (v - n_cold) / hot_split;
    }
    uint32_t rows(uint32_t v0) const {
        const uint32_t v = v0 + v_first;
        const uint32_t s = v < n_cold ? cold_split : hot_split;
        const uint32_t part = v < n_cold ? v % cold_split : (v - n_cold) % hot_split;
        const uint32_t n = 32 / s;
        return s == 1 ? ~0u : ((1u << n) - 1) << (part * n);
    }
};
