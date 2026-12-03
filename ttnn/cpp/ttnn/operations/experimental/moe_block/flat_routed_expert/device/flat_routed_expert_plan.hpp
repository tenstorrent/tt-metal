// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/mesh_coord.hpp>

#include "flat_routed_expert_device_operation_types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

// LAB (Ergo, the route norm on the down cores): the DRAM table of g rows as tiles (this chip's local experts, each g
// row broadcast over 32 rows: tile (local expert, column tile) at local expert x Ht + column tile, bf16 TILE). Set
// (addr != 0) before the plan: the down cores then multiply y by g[e] and send each row's partial sum of squares (of y
// before g) with the row; the combine's accumulator readers sum the partials and scale the row by
// w x rsqrt(sum / H + eps) (routed_experts_combine REC_RN). A process-wide lab registry.
struct LabRouteNormDn {
    uint32_t addr = 0;
    float eps = 1e-6f;
};
LabRouteNormDn& lab_route_norm_dn();
inline constexpr uint32_t kRnPartialBytes = 1024;  // a row's partials area in a combine slot: 64 writers x 16 B
inline constexpr uint32_t kRnMaxCols = 6;  // down columns a core with the route norm: y + g temp + sums in 8 fp32 DEST

// Layout constants shared by the planner and the program factory.
inline constexpr uint32_t kKBlk = 8;        // K tiles per gate/up weight / x block
inline constexpr uint32_t kBf8Tile = 1088;  // bfp8 tile bytes
inline constexpr uint32_t kRmChunks = 4;    // x relay: row-major chunks (32 rows x SBT tiles) buffered
inline constexpr uint32_t kSbSlots = 3;     // x relay: tilized super-blocks buffered

// The spatial pipeline's layout: role cores, the work split and the per-core L1 arena. A pure function of the
// device grid and the config (the program factory, the host wrapper's scratch tensors and the weight layout all use
// the same plan). One subgrid; the gate/up cores read their own weight blocks (each weight slot's cores from the
// slot's bank); even gate/up and down splits; x read once by the helper relays and fed along unicast snakes.
struct FlatRoutedExpertPlan {
    using Core = tt::tt_metal::CoreCoord;
    // shapes
    uint32_t H = 0, I = 0, E = 0, NG = 0, m = 0, Ht = 0, It = 0;
    uint32_t w_tile = 0;  // weight tile bytes
    uint32_t x_tile = kBf8Tile;  // x tile bytes after the tilize (bf16 2048 with layout.x_bf16)
    uint32_t h_tile = kBf8Tile;  // h tile bytes after gate/up (bf16 2048 with layout.h_bf16)
    uint32_t banks = 0;
    // gate/up split, sub-blocks
    uint32_t n_rd_sg = 16;
    uint32_t np = 1, mt = 1, x_slots = 24, dst_tiles = 8;
    bool gu_rp = false;
    uint32_t s = 1, v = 1, nk_gu = 1, slot = 1, rg = 1, r_ = 1, ring_g = 1;
    // half-width gate / up tiles (16-column units): a unit's weight tile holds [gate | up] of 16 columns (the
    // activation runs face-wise, glu_faces.hpp)
    bool hg = false;
    // 16-column units (hg; np is then 0): a core's gate/up block is nu weight tiles a row ([gate | up] of units cg nu
    // ..), its h a run of hpc h tiles from K tile cg nu / 2, the first / last one half its own when cg nu / (cg + 1) nu
    // is odd. Generic widths: gwt weight tiles a row (2 np / nu), hpc h tiles a row (np / (nu + 1) / 2), ngrp column
    // groups (It / np / 2 It / nu)
    uint32_t nu = 0, gwt = 2, hpc = 1, ngrp = 0;
    // gate/up core j of weight slot r
    uint32_t gu_at(uint32_t r, uint32_t j) const { return r * r_ + j; }
    // relays
    uint32_t nh = 1, land_slots = 3, vstride = 2, sbt = 32, seg = 2048, nsb = 1;
    // gate/up fp32 in a full-sync DST (the whole sub-block in one K loop: wide gate/up blocks, gwt > 4)
    bool gu_full_sync = false;
    // LAB (Ergo, FLAT_LAB_NONGATED=1): non-gated experts, h = relu(x up)^2: a core's gate/up block is np UP tiles a
    // row (gwt = hpc = np, ngrp = It / np), so the h exchange and the down side are the pairs layout's
    bool ng = false;
    // LAB (FLAT_LAB_NG_SPLIT="3,3,2", non-gated): uneven up tiles a core - a weight slot's cores take lab_split[j] tiles
    // each (np is then the most); slot r's cores start at K-tile r S + the tiles before them (S = the list's sum)
    std::vector<uint32_t> lab_split;
    uint32_t lab_np(uint32_t j) const { return lab_split.empty() ? np : lab_split.at(j); }
    uint32_t lab_slot_sum() const {
        uint32_t s = 0;
        for (uint32_t v : lab_split) {
            s += v;
        }
        return lab_split.empty() ? rg * np : s;
    }
    uint32_t lab_k0(uint32_t r, uint32_t j) const {  // the core's first h K-tile (its column group's)
        if (lab_split.empty()) {
            return (r * rg + j) * np;
        }
        uint32_t k = r * lab_slot_sum();
        for (uint32_t i = 0; i < j; ++i) {
            k += lab_split[i];
        }
        return k;
    }
    // LAB (FLAT_LAB_MTD): the down side's own sub-block (mt_d row tiles, mt % mt_d == 0): each gate/up sub-block goes to
    // the down cores as mt / mt_d down sub-blocks (h buffers of mt_d rows). s_d / v_d: the down side's S / V.
    uint32_t mt_d = 0, s_d = 0, v_d = 0;
    // LAB (lab_route_norm_dn): the down cores' route-norm CBs (g ring 8, sum of squares 9, ones 10, partials 11) at rn_off
    bool rn_dn = false;
    uint32_t rn_off = 0, rn_bytes = 0;
    // the program's static (non-arena) CBs, bytes a core: 0 - every CB is in the arena (h_local 3 and the pack CB 16 on
    // the gate/up cores, meta 6 and counts / regions / ids 7 at one offset on every arena core). Kept for callers that
    // size the L1 below the arena (nothing to leave).
    uint32_t static_l1_bytes = 0;
    // meta (6) and the dynamic counts (7): bytes, and 4 x the half the program factory sizes (SE_DYN_HALF)
    uint32_t meta_bytes = 0, dyn_bytes = 0;
    // reader cell 0: idle (kept out of the relay / down pool, so the cells the others take are where they were)
    Core spare{0, 0};
    // weight slots (one per reader cell, slot r in bank r % banks)
    uint32_t n_slots = 0;
    // weight reads in flight a gate/up core (pieces), and the pieces a weight block is read as (the most of at least
    // 6 KB each)
    static constexpr uint32_t gu_depth = 2;
    uint32_t gu_pieces = 1;
    // down
    uint32_t d_ch = 7, rem_cols = 0, h_tiles = 0, hbuf = 3;
    float dring = 2.0f;
    std::vector<uint32_t> pcds, col0s;
    // arena (per core, 2 KB aligned offsets)
    // hl_off / hp_off: the gate/up cores' h_local (3) and pack (16) CBs; meta_off / dyn_off: CBs 6 / 7 on every arena
    // core, past every role's own bytes (one address on all of them, as the static CBs had)
    uint32_t x_off = 0, hl_off = 0, hp_off = 0, h_off = 0, o_off = 0, sb_off = 0, land_off = 0, arena_tiles = 0;
    uint32_t meta_off = 0, dyn_off = 0;
    // arena bytes each role uses (the arena is max of them: the rest of a role core's arena is free)
    uint32_t gu_bytes = 0, dn_bytes = 0, relay_bytes = 0;
    // weight regions (bytes per core region)
    uint32_t region_bytes = 0;
    // the down cores' weight blocks rotate over the banks: block k of down core d in bank (d + k) % banks, at
    // d * wd_rot_region + (k / banks) blocks, like unified_routed_expert_ffn's one-tile-row ND shards
    uint32_t wd_rot_region = 0;
    // role cores (logical)
    std::vector<Core> readers, gu, gu_idle, relays, down, coords;
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>> rects;  // x0, x1, y0, y1
    std::map<uint32_t, uint32_t> d_pred, d_succ;
    std::vector<uint32_t> d_heads;

    std::vector<Core> arena_cores() const;  // gu + down + relays + gu_idle + spare
    // The arena a call leaves free on the flat cells, up to arena_end (the caller's arena bytes a core): cells with the
    // same free spans ([begin, end) offsets, 64 B aligned) - what the combine lands rows in
    // (CombineLanding::FlatCores). Gate/up: past its own bytes up to CBs 6 / 7; primary relays: below their landing
    // rings (they read / tilize nothing) and past them; helper relays: from the landing rings' offset (they only send);
    // idle / spare cells: all of it (no kernel there, no CB bound); every arena core: past CBs 6 / 7. Down cores: past
    // CBs 6 / 7 (their out CB takes the room up to them).
    struct FreeL1 {
        std::vector<Core> cells;
        std::vector<std::pair<uint32_t, uint32_t>> spans;
    };
    std::vector<FreeL1> free_l1(uint32_t arena_end) const;
    // the cells that run kernels / bind CBs 6 / 7 (gate/up, down, relays)
    std::vector<Core> work_cores() const;
    uint32_t rect_of(const Core& c) const;
    static uint32_t kd_of(uint32_t pcd, uint32_t it);
};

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
