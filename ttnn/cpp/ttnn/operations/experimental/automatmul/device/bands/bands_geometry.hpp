// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// BANDS geometry (port of _bands.py: strip_set, layout, shape5, width_rings, ring_slot, chunk_blocks and the
// activation-sender helpers). Shared by the BANDS program factory and, later, the BANDS cost model.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "../automatmul_weight_layout.hpp"

namespace ttnn::experimental::prim::automatmul::bands {

inline constexpr uint32_t L1_BUDGET5_SMALL = 900 * 1024;
inline constexpr uint32_t L1_BUDGET5 = 1400 * 1024;  // AMM_BANDS_L1 default
inline constexpr uint32_t SEM_WV = 0, SEM_WC = 1, SEM_AC = 2, SEM_AV0 = 3, S_MAX = 4;
inline constexpr uint32_t NSEM5 = SEM_AV0 + S_MAX + 1;
inline constexpr uint32_t COMPACT_COLS = 4;
inline constexpr uint32_t WSTREAM_PARTNER_SLOTS = 7;
inline constexpr uint32_t RING_SENDERS = 1;
inline constexpr std::array<std::pair<int, int>, 8> EP_NOC0{
    {{0, 11}, {0, 2}, {0, 9}, {0, 5}, {9, 11}, {9, 3}, {9, 8}, {9, 6}}};
inline constexpr int NOC_GX = 17, NOC_GY = 12;

struct Group {
    Strip strip;
    std::vector<Core> cores;  // one per band
    uint32_t reader = 0;      // index into cores of the core that reads the strip from DRAM
    std::pair<int, int> ep;
    Core slot;
};

struct Rect {
    std::array<uint32_t, 4> noc0;  // x0, y0, x1, y1 (NoC0 coordinates)
    std::vector<Core> cores;
};

struct BandRects {
    std::vector<Rect> rects;
    Core sender;
    std::set<Core> members;
};

struct Layout {
    std::vector<std::vector<uint32_t>> bands;  // rows of each band
    std::vector<Group> groups;
    uint32_t h = 0;
    uint64_t cost = 0;
    std::vector<BandRects> rects;
};

struct Shape5 {
    uint32_t th = 32, Mt = 0, m_r = 0, act_tb = 0, kb = 0, NB = 0, D = 0, Da = 0;
    bool spill = false;
    uint32_t KCB = 1, l1 = 0;
    bool w_res = false, a_res = false;
    uint32_t wmax = 0, ks = 1, Kt = 0;
};

std::optional<std::vector<Strip>> strip_set(const WeightLayout& w, uint32_t cs);
bool compact_allowed(const WeightLayout& w);
std::pair<uint32_t, std::pair<int, int>> rd_cost(const WeightLayout& w, uint32_t bank, const Core& core);
// layout(P, cs, compact); nullopt if P bands do not fit
std::optional<Layout> layout(const WeightLayout& w, uint32_t P, uint32_t cs, bool compact);
// P8: the same layout from the per-thread memo without a copy (the planner's callers)
std::shared_ptr<const std::optional<Layout>> layout_ptr(const WeightLayout& w, uint32_t P, uint32_t cs, bool compact);
uint32_t cb_budget5(std::optional<uint32_t> l1b_kb, std::optional<uint32_t> cb_room);
std::optional<Shape5> shape5(
    const WeightLayout& w,
    const Epilogue& epi,
    uint32_t M,
    uint32_t P,
    std::optional<uint32_t> th,
    uint32_t cs,
    uint32_t ks,
    std::optional<uint32_t> l1b_kb,
    std::optional<uint32_t> cb_room);
// ({width: ring depth Dw}, KCB) or nullopt
std::optional<std::pair<std::map<uint32_t, uint32_t>, uint32_t>> width_rings(
    const std::vector<uint32_t>& widths,
    uint32_t D,
    uint32_t NB,
    uint32_t kb,
    bool spill,
    uint32_t KCB0,
    std::optional<uint32_t> Da);
uint32_t ring_slot(const std::vector<uint32_t>& widths, const std::map<uint32_t, uint32_t>& Dw, uint32_t kb, uint32_t NB);
uint32_t chunk_blocks(uint32_t nb, uint32_t ring, uint32_t blk_bytes, uint32_t cap);
uint32_t act_senders(uint32_t P, uint32_t th, bool resident, bool l1_par, uint32_t nchunk, uint32_t nmembers);
uint32_t mc_route_hops(const std::array<uint32_t, 2>& src, const std::array<uint32_t, 4>& rect_noc0, bool noc1);
// ([x_start, y_start, x_end, y_end, ndst] per rectangle with a destination, count)
std::pair<std::vector<uint32_t>, uint32_t> mc_rect_args(const std::vector<Rect>& rects, const Core& sender, bool noc1);
std::vector<Core> start_corner_order(
    const WeightLayout& w, const std::vector<Core>& order, const std::vector<Rect>& rects, bool noc1);
// (band index, reader core, partners) of one strip group, as the weight stream is built
std::vector<std::tuple<uint32_t, Core, std::vector<Core>>> wstream_readers(const Group& g, uint32_t ks);

}  // namespace ttnn::experimental::prim::automatmul::bands
