// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <array>
#include <vector>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

#include "flat_routed_expert_device_operation_types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

// Layout constants shared by the planner and the program factory.
inline constexpr uint32_t kKBlk = 8;      // K tiles per gate/up weight / x block
inline constexpr uint32_t kRmChunks = 4;  // x feeder: row-major chunks (32 rows x SBT tiles) buffered
inline constexpr uint32_t kSbSlots = 3;   // x feeder: tilized super-blocks buffered
// the tiles' bytes in the formats the op moves (x / h / weights / y)
inline constexpr uint32_t kBf16TileBytes = tt::tile_size(tt::DataFormat::Float16_b);
inline constexpr uint32_t kBfp8TileBytes = tt::tile_size(tt::DataFormat::Bfp8_b);
inline constexpr uint32_t kBfp4TileBytes = tt::tile_size(tt::DataFormat::Bfp4_b);
// a bf16 element (x is read row major in bf16)
inline constexpr uint32_t kBf16Bytes = tt::datum_size(tt::DataFormat::Float16_b);
// The per-core arena's allocation unit (offsets aligned to it, the arena sized in it: arena_tiles): the plan's own
// granularity, not a tile size.
inline constexpr uint32_t kArenaUnitBytes = 2048;
// The down cores' arena keeps one arena unit past the output region (the plan's down bytes; the program factory's
// row-major out CB stops short of it).
inline constexpr uint32_t kDownOutMarginBytes = kArenaUnitBytes;
// A down core's bank pattern: an entry of 4 bits a DRAM bank, a 32-bit word of them (at most 8 banks).
inline constexpr uint32_t kBankPatternEntryBits = 4;
// fp32 DST tiles in a half-sync DST (the gate/up compute accumulates in fp32): a gate/up sub-block, or a row pass,
// computes at most this many tiles at once
inline constexpr uint32_t kDstFp32HalfSyncTiles = 4;

// The spatial pipeline's layout: role cores, the work split and the per-core L1 arena. A pure function of the
// device grid and the config (the program factory, the host wrapper's scratch tensors and the weight layout all use
// the same plan). One subgrid; the gate/up cores read their own weight blocks (each weight slot's cores from the
// slot's bank); even gate/up and down splits; x read once by the direct feeders and fed along unicast snakes.
struct FlatRoutedExpertPlan {
    using Core = tt::tt_metal::CoreCoord;

    // ---- shapes
    uint32_t hidden = 0, intermediate = 0;              // H, I (elements)
    uint32_t experts_per_chip = 0, global_experts = 0;  // E, the global expert count
    uint32_t max_tokens_per_expert = 0;                 // m: the capacity
    uint32_t hidden_tiles = 0, intermediate_tiles = 0;  // H / 32, I / 32
    uint32_t weight_tile_bytes = 0;                     // a weight tile (bfp8 1088, bfp4 576)
    uint32_t x_tile_bytes = kBfp8TileBytes;             // an x tile after the tilize (bf16 with layout.x_bf16)
    uint32_t h_tile_bytes = kBfp8TileBytes;             // an h tile after gate/up (bf16 with layout.h_bf16)
    uint32_t dram_banks = 0;

    // ---- the gate/up split and its sub-blocks
    // weight slots the gate/up cores' weights are packed in: one a DRAM bank (slot r in bank r), the gate/up cores of a
    // slot reading its region
    uint32_t gate_up_weight_slots = 8;
    // whole gate / up tile pairs a gate/up core (0 with 16-column units: units_per_core)
    uint32_t gate_up_pairs_per_core = 1;
    uint32_t row_tiles_per_sub_block = 1;  // row tiles (32 rows) a gate/up sub-block
    uint32_t x_ring_blocks = 24;           // the gate/up cores' x ring: K-blocks of row_tiles_per_sub_block row tiles
    uint32_t gate_up_dst_tiles = 8;        // DST tiles a gate/up sub-block may use
    bool gate_up_row_passes = false;  // gate/up runs a sub-block's K-blocks once a row tile (the x ring holds them)
    uint32_t gate_up_k_blocks = 1;    // K-blocks (kKBlk tiles) over H
    uint32_t weight_block_tiles = 1;  // a gate/up weight block: kKBlk x gate_up_weight_tiles_per_row
    uint32_t column_groups_per_weight_slot = 1;  // gate/up column groups a weight slot holds
    uint32_t gate_up_cores_per_weight_slot = 1;  // gate/up cores reading a weight slot (as many as its column groups)
    // the gate/up weight ring in K-blocks: 2 expert slices where they fit, else the largest of 1.75 / 1.5 / 1.25 / 1
    // that does (a ring that is not whole experts is a stream ring: block b of the stream in slot b % ring, kernels/
    // gate_up_compute.cpp)
    uint32_t gate_up_weight_ring_blocks = 1;
    bool gate_up_drisc_stream = false;
    // (LAB, a bank: its first [0] gate/up cores are fed by DRISC seat 0, the next [1] by seat 1, the rest read)
    std::vector<std::array<uint32_t, 2>> gate_up_seat_cores;
    // the pin chunk (the op's `pin`) where the gate/up ring holds two whole experts - the pinned schedule's regions -
    // else 0: a smaller ring has no region for a cycling expert, so the schedule stays in plain order
    uint32_t pin = 0;
    // 16-column units in a full-sync DST: the gate/up compute runs one row tile in column passes of this many units in
    // a half-sync DST (the matmul costs ~30% less); 0: one pass
    uint32_t gate_up_col_pass_units = 0;
    // half-width gate / up tiles (16-column units): a unit's weight tile holds [gate | up] of 16 columns (the
    // activation runs face-wise, glu_faces.hpp)
    bool half_width_gate_up = false;
    // LAB (Mistral 5 / Ergo, FLAT_NONGATED=1): non-gated experts h = relu(x Wu)^2. gate_up_pairs_per_core is then the
    // up tiles a core (gate_up_weight_tiles_per_row = h_tiles_per_core = it, column_groups = It / it)
    bool nongated = false;
    // 16-column units (half_width_gate_up; gate_up_pairs_per_core is then 0): a core's gate/up block is
    // units_per_core weight tiles a row ([gate | up] of units cg units_per_core ..), its h a run of h_tiles_per_core h
    // tiles from K tile cg units_per_core / 2, the first / last one half its own when cg units_per_core /
    // (cg + 1) units_per_core is odd. Generic widths: gate_up_weight_tiles_per_row (2 pairs / units),
    // h_tiles_per_core (pairs / (units + 1) / 2), column_groups (It / pairs / 2 It / units)
    uint32_t units_per_core = 0, gate_up_weight_tiles_per_row = 2, h_tiles_per_core = 1, column_groups = 0;
    // gate/up core j of weight slot r
    uint32_t gate_up_core_index(uint32_t r, uint32_t j) const { return r * gate_up_cores_per_weight_slot + j; }

    // ---- the x feeders
    uint32_t super_block_tiles = 32;    // x tiles (K) a super-block
    uint32_t row_segment_bytes = 2048;  // a row-major row's slice of a super-block (super_block_tiles x 64 B)
    uint32_t super_blocks = 1;          // super-blocks over H
    // wide gate/up blocks (> 4 tiles a row) that do not use row passes: compiled full-sync unless
    // gate_up_col_pass_units != 0 (column passes compile half-sync while keeping row passes off)
    bool gate_up_full_sync = false;
    // the program's static (non-arena) CBs, bytes a core: 0 - every CB is in the arena (h_local 3 and the pack CB 16 on
    // the gate/up cores, meta 6 and counts / regions / ids 7 at one offset on every arena core). Kept for callers that
    // size the L1 below the arena (nothing to leave).
    uint32_t static_l1_bytes = 0;
    // the schedule page (CB 6) and the dynamic counts (CB 7): bytes, and 4 x the schedule scratch buffer the program
    // factory sizes (schedule_scratch_bytes)
    uint32_t schedule_page_bytes = 0, dynamic_counts_bytes = 0;
    // Each gate/up worker reads a weight block in equal pieces. The window counts pieces in flight.
    uint32_t gate_up_reads_in_flight = 2;
    uint32_t gate_up_block_pieces = 1;

    // ---- the down projection
    uint32_t down_chains = 7;               // the chains the gate/up cores' h is forwarded along
    uint32_t down_output_columns = 0;       // output tile columns over the down cores (hidden_tiles)
    uint32_t down_h_buffer_tiles = 0;       // one down h buffer: a sub-block's h
    uint32_t down_h_buffers = 3;            // h buffers a down core
    float down_weight_ring_experts = 2.0f;  // the down weight ring: experts it holds (2 pinned, else 1.5)
    std::vector<uint32_t> down_columns_per_core, down_first_columns;  // per down core: its output columns, first one
    // LAB down K-split (FLAT_DN_KSPLIT=k, FLAT_DN_KCOLS=c): the hidden tiles are spread over teams of k down cores, at
    // most c output columns a team (teams may differ by one column). Member s of a team holds h K-tiles [s Ks, (s + 1) Ks)
    // (Ks = down_k_tiles = It / k) and computes partials of all its team's columns; then the team reduce-scatters. k = 1: off.
    uint32_t down_ksplit = 1, down_k_tiles = 0, down_slice_chains = 1;
    // (LAB K-split: members 0 .. down_owners - 1 of a team own its columns, split evenly with the first ones taking the
    // remainder, and write y; the others only send partials - FLAT_DN_OWNERS, default k. down_out_columns: the most
    // columns an owner has)
    uint32_t down_owners = 1, down_out_columns = 0;
    bool down_is_owner(uint32_t d) const { return down_ksplit <= 1 || down_member.at(d) < down_owners; }
    // per down core (k > 1): its first K tile, member and team, and the output columns it owns: the first one, that
    // one's place within the team, how many
    std::vector<uint32_t> down_k_first, down_member, down_team, down_out_first, down_out_offset, down_out_count;
    std::vector<std::vector<uint32_t>> down_teams;  // team t: its down core indices by member
    // the down cores by kernel set (same columns computed, same place and number of columns written), the cores that
    // write y first; the y writers are numbered in this order
    struct DownGroup {
        uint32_t columns = 0, out_offset = 0, out_columns = 0;
        bool owner = true;
        std::vector<uint32_t> cores;
    };
    std::vector<DownGroup> down_groups() const;
    uint32_t down_part_tile_bytes = 2048;  // (LAB: the partials' tile, bf16 or bfp8 with FLAT_RS_BFP8)
    uint32_t down_rs_depth = 2;                                // (LAB: sub-blocks of partials in flight, FLAT_RS_DEPTH)
    uint32_t down_partial_offset = 0, down_reduce_offset = 0;  // (k > 1: the partial CB 17, the reduce CB 18)

    // ---- the arena (per core, offsets aligned to kArenaUnitBytes)
    // the gate/up cores: weight ring at 0, x ring, h_local (CB 3), the pack CB (16); the down cores: weight ring at 0,
    // h buffers, output; the x feeders: row-major chunks at 0, super-blocks; every arena core: the
    // schedule page (CB 6) and the dynamic counts (CB 7) at one offset past every role's own bytes (one address on all
    // of them, as the static CBs had)
    uint32_t x_ring_offset = 0, h_local_offset = 0, pack_cb_offset = 0;
    uint32_t down_h_offset = 0, down_output_offset = 0;
    // Gather 64 tiles per read barrier, with two batches in flight. Each
    // 32-row plane has full 1,024-value row strides even for 512-value segments.
    uint32_t gather_batch() const { return 2 * tt::constants::TILE_WIDTH / super_block_tiles; }
    uint32_t feeder_input_bytes(bool packed) const {
        return tt::constants::TILE_HEIGHT *
               (packed ? 2 * gather_batch() * kBfp8TileBytes : kRmChunks * row_segment_bytes);
    }
    uint32_t super_block_offset = 0;
    uint32_t arena_tiles = 0;  // the arena's bytes a core in kArenaUnitBytes units
    uint32_t schedule_page_offset = 0, dynamic_counts_offset = 0;
    // arena bytes each role uses (the arena is max of them: the rest of a role core's arena is free)
    uint32_t gate_up_arena_bytes = 0, down_arena_bytes = 0, x_feeder_arena_bytes = 0;
    // a weight slot's gate/up region (bytes per core region)
    uint32_t gate_up_weight_region_bytes = 0;
    // The down weights' layout (down_weight_reader.cpp reads by it, flat_weight_regions packs by it):
    // - bank pattern: down_bank_pattern[d] holds dram_banks entries of 4 bits; entry j is the bank holding the core's
    //   blocks k with k % dram_banks == j. The planner names the banks nearest the core (most cores one bank in every
    //   entry, the rest a few nearby banks).
    // - regions: a region is the size of one entry's blocks of the widest core (down_weight_region_bytes). In each bank
    //   it uses, a core stores its blocks of that bank consecutively, in order of k, from region
    //   down_weight_region_base[d] on; down_weight_regions_per_bank is the regions a bank (the down weight tensor's
    //   height).
    // So block k sits in bank b = pattern[k % dram_banks], at region_base x region_bytes + ((k / dram_banks) x
    // (entries naming b) + (entries naming b before k % dram_banks)) blocks.
    uint32_t down_weight_region_bytes = 0;
    std::vector<uint32_t> down_bank_pattern, down_weight_region_base;
    uint32_t down_weight_regions_per_bank = 0;

    // ---- role cores (logical)
    // each DRAM bank's anchor: its optimal worker core (gate/up cores are placed by their NOC0 hops from it)
    std::vector<Core> bank_anchor_cores;
    std::vector<Core> gate_up_cores, idle_gate_up_cores, x_feeder_cores, down_cores;
    std::vector<Core> coordinator_cores;  // the core that holds the call's done words (the first down core)
    // the gate/up rectangles: x0, x1, y0, y1
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>> gate_up_rectangles;
    // the down chains: each down core's predecessor / successor, and the chains' first cores
    std::map<uint32_t, uint32_t> down_chain_predecessor, down_chain_successor;
    std::vector<uint32_t> down_chain_heads;

    // gate_up_cores + down_cores + x_feeder_cores + idle_gate_up_cores
    std::vector<Core> arena_cores() const;
    // The arena a call leaves free on the flat expert cores, up to arena_end (the caller's arena bytes a core): cores
    // with the same free spans ([begin, end) offsets, 64 B aligned) - what the combine lands rows in
    // (CombineLanding::FlatCores). Gate/up: past its own bytes up to CBs 6 / 7; x feeders: after their row-major
    // and tilized super-block buffers up to CBs 6 / 7;
    // idle / spare cores: all of it (no kernel there, no CB bound); every arena core: past CBs 6 / 7. Down cores: past
    // CBs 6 / 7 (their out CB takes the room up to them).
    struct FreeL1 {
        std::vector<Core> cores;
        std::vector<std::pair<uint32_t, uint32_t>> spans;
    };
    std::vector<FreeL1> free_l1(uint32_t arena_end) const;
    // the cores that run kernels / bind CBs 6 / 7 (gate/up, down, feeders)
    std::vector<Core> work_cores() const;
    // the gate/up rectangle a core is in
    uint32_t rectangle_of(const Core& c) const;
    // a down core's K-block (tiles) at its output columns
    static uint32_t down_k_block_tiles(uint32_t columns, uint32_t intermediate_tiles);
};

// The expert schedule's sizes, from one place for the plan (CBs 6 / 7 in its arena) and the program factory (the
// kernels' named args schedule_page_bytes / schedule_scratch_bytes / max_experts):
// - the local expert capacity the schedule's arrays are sized for (expert_schedule.hpp): 16, 32 or 64;
uint32_t flat_schedule_max_experts(uint32_t experts_per_chip);
// - the schedule page (CB 6, schedule_meta.hpp: 2 + 6 x capacity words): 32 B an expert of capacity (512 / 1024 /
//   2048 B);
uint32_t flat_schedule_page_bytes(uint32_t experts_per_chip);
// - one schedule scratch buffer (CB 7 holds four, two a data-movement RISC: expert_schedule.hpp schedule_scratch): the
//   counts row (4 B a global expert) then the ids (4 B a local expert), each rounded up to 64 B, in the first power of
//   two from 512 B that holds both. `dram_alignment` is the device's DRAM read alignment.
uint32_t flat_schedule_scratch_bytes(uint32_t global_experts, uint32_t experts_per_chip, uint32_t dram_alignment);

// Builds the plan for the mesh device's chips (all of them laid out as its first local chip, as the program is).
FlatRoutedExpertPlan make_flat_routed_expert_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const FlatRoutedExpertConfig& cfg);

// The plan for a mesh device and config, cached for the process (keyed by the mesh device's id and shape and the
// config fields the plan depends on): what the program factory, the weight layout and the done words use.
std::shared_ptr<const FlatRoutedExpertPlan> flat_routed_expert_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const FlatRoutedExpertConfig& cfg);

// Greedy maximal rectangles over a core list (one range per core makes every dispatch write a unicast).
tt::tt_metal::CoreRangeSet rect_ranges(const std::vector<tt::tt_metal::CoreCoord>& cores);

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
