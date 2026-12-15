#include <cstdlib>
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>

#include <fmt/format.h>
#include "ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp"
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace plan_detail {
using Core = tt::tt_metal::CoreCoord;

// ---- Tuned values: chosen by measurement on the Galaxy loads (the numbers where they were recorded; the rest were set
// with the op, #64988, without a per-value measurement in the history)
// Row tiles a gate/up sub-block at most (128 rows): the plan tries them first and halves them only when nothing fits
// (make_flat_routed_expert_plan: GLM-5.3 128 rows + 2 h buffers 531.5 / 540.2 us uniform / hot, 64 rows + 3 532.0 /
// 563.2).
constexpr uint32_t MT_MAX = 4;
// default number of h chains for down cores (flat us at Galaxy loads: GLM-5.3 4 / 7 / 10 chains 533.2 / 532.0 / 531.2,
// K3 3 / 4 / 7 1294.1 / 1294.1 / 1294.3, V4.1-Flash 4 / 7 634.6 / 639.0)
constexpr uint32_t D_CHAINS = 4;
// The gate/up cores' x ring in K-blocks of a sub-block's rows, the largest that fits the arena beside the weight ring
// (set with the op; row passes need a ring of a sub-block's K-blocks: 24 holds GLM-5.3's).
constexpr std::array<uint32_t, 3> kXRingBlocks = {24, 16, 12};
// The gate/up split: at most 8 weight tiles a K row a core, over at most 64 gate/up cores (the fixed rectangles' 4 x 10
// + 3 x 8); the fewest tiles a core that split evenly (the models' splits: the search's comment below).
constexpr uint32_t kMaxGateUpTilesPerCore = 8;
constexpr uint32_t kMaxGateUpCores = 64;
// The gate/up weight ring holds two experts' gate/up weights (with pinning: the pinned expert's and one cycling), or
// where two do not fit (I 6144 at H 6144) the largest of these: the next expert's blocks then land in the ring's
// free blocks while the current runs, and its last pass frees the current's (one expert alone: the next expert's
// weights wait for that last pass; 1.75: Mistral Large 4 -19% at 8K tokens, M4 -18% at 16K)
constexpr std::array<float, 5> kGateUpRingExperts = {2.0f, 1.75f, 1.5f, 1.25f, 1.0f};
// The DST budget of a gate/up sub-block with row passes: 8 tiles - the sub-block's rows go in passes of
// kDstFp32HalfSyncTiles - for blocks of at most 2 gate / up pairs (4 tiles a row); 16-column units of 3 / 4 pairs'
// width run a sub-block of one row tile in a full-sync fp32 DST, 8 tiles too. Set with the op.
constexpr uint32_t kGateUpRowPassDstTiles = 8;
constexpr uint32_t kRowPassMaxPairs = 2;
constexpr uint32_t kDstFp32FullSyncTiles = 8;
// A gate/up weight block is read as the most of 4 / 2 pieces of at least 6 KB each, else whole (the measurements: the
// comment where the plan picks them).
constexpr std::array<uint32_t, 2> kGateUpReadPieceSplits = {4, 2};
constexpr uint32_t kMinGateUpReadPieceBytes = 6 * 1024;
// x super-blocks: the most K tiles of 32 / 16 / 8 that divide H (set with the op: 32 tiles, 1024 columns, is one
// feeder read segment of 2 KB a row).
constexpr std::array<uint32_t, 3> kSuperBlockTiles = {32, 16, 8};
// The down split: at most 32 down cores (the rest of the grid is the combine's; the measurement: the comment where
// the plan splits), at most 16 output columns a core, and a down weight block of the most K tiles of 8 / 4 / 2 / 1 with
// at most 16 tiles (K tiles x columns).
constexpr uint32_t kMaxDownCores = 32;
constexpr uint32_t kMaxDownColumns = 16;
constexpr std::array<uint32_t, 4> kDownKBlockTiles = {8, 4, 2, 1};
constexpr uint32_t kMaxDownBlockTiles = 16;
// The down weight ring holds 1.5 experts' down weights (2 with pinning: the pinned schedule's ring regions).
constexpr float kDownRingExperts = 1.5f, kDownRingExpertsPinned = 2.0f;
// Smaller down rings, largest first, where the ring above does not fit the arena
constexpr std::array<float, 2> kDownRingExpertsFallback = {1.25f, 1.0f};
// ---- What the op is built for
// at least 256 tokens an expert (the x feeders' split), at most 64 local experts (the schedule's capacity)
constexpr uint32_t kMinTokensPerExpert = 256;
constexpr uint32_t kMaxLocalExperts = 64;
// ---- The grid geometry: a hand-tuned layout for the Blackhole worker grid
// Ten rows, the DRAM banks' anchor cores (each bank's optimal worker core) in column 0 and an east column E (a p150's
// 11 x 10 grid: E = 6; a Galaxy chip's 12 x 10, one column less harvested: E = 7), the x relays in the columns east of
// the anchors (1, E + 1). The layout is written for the p150 (E = 6) and moved east by E - 6 on a wider grid. Its
// rectangles, rows and relay search orders were placed by hand for that grid, not derived from it.
constexpr uint32_t kRelayLandingSlots = 2;
struct BlackholeLayout {
    static constexpr std::array<uint32_t, 6> kWestPrimaryRows = {4, 5, 3, 6, 2, 7};
    static constexpr std::array<uint32_t, 6> kEastPrimaryRows = {3, 4, 2, 5, 1, 6};
    static constexpr std::array<uint32_t, 9> kWestHelperRows = {5, 3, 6, 2, 7, 1, 8, 0, 9};
    static constexpr std::array<uint32_t, 9> kEastHelperRows = {4, 2, 5, 1, 6, 0, 7, 8, 9};
    // the rows the layout uses (a 10-row grid)
    static constexpr uint32_t kRow0 = 0, kRow1 = 9, kRows = 10;
    // the anchors' columns: west 0; east 6 on the p150 the layout is written for, whose grid is 11 wide
    static constexpr uint32_t kWestAnchorColumn = 0, kP150EastAnchorColumn = 6, kP150GridWidth = 11;
    // the fixed gate/up rectangles (p150 columns): 4 x 10 west in columns 2 .. 5, 3 x 8 east in columns 8 .. 10
    static constexpr uint32_t kWestX0 = 2, kWestX1 = 5, kEastX0 = 8, kEastX1 = 10, kEastRows = 8;
    // the rectangles shaped to a smaller split: the west one at least 4 columns wide, the east one at most 4
    static constexpr uint32_t kMinWestWidth = 4, kMaxEastWidth = 4;
    // preferred row offsets (from kRow0) for the 4 symmetric direct x feeders, aligning with both snake heads
    static constexpr std::array<uint32_t, 4> kDirectFeederRowOffsets = {6, 5, 4, 7};
    // a relay column with no free core: the free core nearest it, a column away counting as 2 rows from the middle
    static constexpr int kRelayColumnWeight = 2;
};
using Layout = BlackholeLayout;
// (the fixed rectangles hold the most gate/up cores the split takes; the relay columns sit between the anchors and
// the rectangles)
static_assert(
    (Layout::kWestX1 - Layout::kWestX0 + 1) * Layout::kRows +
        (Layout::kEastX1 - Layout::kEastX0 + 1) * Layout::kEastRows ==
    kMaxGateUpCores);
static_assert(Layout::kWestX0 == Layout::kWestAnchorColumn + 2 && Layout::kEastX0 == Layout::kP150EastAnchorColumn + 2);

// ---- Search constants
// the gate/up min-max bank swap search: at most this many swaps; a swap must lower the worst mean by more than this
constexpr uint32_t kMaxSlotSwaps = 4096;
constexpr double kMeanTolerance = 1e-9;
// "no candidate yet" for the searches' minimums (any real cost is below it)
constexpr int kNoCandidate = 1 << 30;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

// an arena offset / size rounded up to the arena's unit
uint32_t al(uint32_t b) { return (b + kArenaUnitBytes - 1) / kArenaUnitBytes * kArenaUnitBytes; }

// The chip the plan is read from: the mesh's first coordinate, on every rank. Its owner computes the answers and
// exchanges them (reference_answers), so every rank builds the same plan whichever chips it owns.
tt::tt_metal::distributed::MeshCoordinate flat_reference_coord(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    return tt::tt_metal::distributed::MeshCoordinate::zero_coordinate(mesh_device.shape().dims());
}

// `words` uint32 words computed by `compute` on the reference chip's owner, returned on every rank.
std::vector<uint32_t> reference_answers(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t words,
    const std::function<std::vector<uint32_t>(const tt::tt_metal::distributed::MeshCoordinate&)>& compute) {
    const auto reference = flat_reference_coord(mesh_device);
    const auto records = ttnn::operations::ccl::common::exchange_chip_records(
        mesh_device,
        ttnn::operations::ccl::common::mesh_distributed_context(mesh_device),
        words,
        [&reference, &compute, words](const tt::tt_metal::distributed::MeshCoordinate& coord) {
            return coord == reference ? compute(coord) : std::vector<uint32_t>(words, 0);
        });
    return records.at(reference.to_linear_index(mesh_device.shape()));
}
int pmod(int a, int n) { return ((a % n) + n) % n; }
// Python round(): half to even
uint32_t pyround(double v) { return static_cast<uint32_t>(std::nearbyint(v)); }

// Hops from src to dst along one NoC torus of the chip's NoC grid (`torus`: the device's grid_size()): NOC0 travels
// +x then +y, NOC1 -x then -y (both wrap).
int noc_hops(const Core& src, const Core& dst, int noc, const Core& torus) {
    const int nx = int(torus.x), ny = int(torus.y);
    if (noc == 0) {
        return pmod(int(dst.x) - int(src.x), nx) + pmod(int(dst.y) - int(src.y), ny);
    }
    return pmod(int(src.x) - int(dst.x), nx) + pmod(int(src.y) - int(dst.y), ny);
}

// (DST tiles the gate/up sub-block may use, row passes?): fp32 DEST holds kDstFp32HalfSyncTiles; row passes (at most
// kRowPassMaxPairs pairs, the x ring holds a sub-block's K-blocks) keep kGateUpRowPassDstTiles. With 16-column units
// (units) a block of 3 / 4 pairs' width runs the sub-block in a full-sync fp32 DST (kDstFp32FullSyncTiles: one row tile
// of up to 8 tiles).
std::pair<uint32_t, bool> gu_dst(uint32_t np, uint32_t ht, uint32_t x_slots, bool units = false) {
    // (np: the gate/up width in pairs; a units width w is w / 2 rounded up)
    if (np > kRowPassMaxPairs && 2 * np <= kDstFp32FullSyncTiles && units && ht / kKBlk <= x_slots) {
        return {kDstFp32FullSyncTiles, true};
    }
    const bool rp = np <= kRowPassMaxPairs && ht / kKBlk <= x_slots;
    return rp ? std::pair<uint32_t, bool>{kGateUpRowPassDstTiles, true}
              : std::pair<uint32_t, bool>{kDstFp32HalfSyncTiles, false};
}

// Greedy nearest (by `noc` hops on the NoC grid `torus`) path through `cores` (down indices), cut into n chains.
std::vector<std::vector<uint32_t>> chains(
    const std::vector<uint32_t>& ids,
    const std::vector<Core>& down,
    const std::function<Core(const Core&)>& phys,
    uint32_t n,
    int noc,
    const Core& torus) {
    std::vector<uint32_t> left = ids, path;
    auto first = std::min_element(left.begin(), left.end(), [&](uint32_t a, uint32_t b) {
        const auto ka = noc == 0 ? std::make_pair(int(down[a].y), int(down[a].x))
                                 : std::make_pair(-int(down[a].y), -int(down[a].x));
        const auto kb = noc == 0 ? std::make_pair(int(down[b].y), int(down[b].x))
                                 : std::make_pair(-int(down[b].y), -int(down[b].x));
        return ka < kb;
    });
    path.push_back(*first);
    left.erase(first);
    while (!left.empty()) {
        const Core cur = phys(down[path.back()]);
        auto nxt = std::min_element(left.begin(), left.end(), [&](uint32_t a, uint32_t b) {
            return noc_hops(cur, phys(down[a]), noc, torus) < noc_hops(cur, phys(down[b]), noc, torus);
        });
        path.push_back(*nxt);
        left.erase(nxt);
    }
    const uint32_t L = path.size() / n;
    std::vector<std::vector<uint32_t>> out;
    for (uint32_t i = 0; i < n; ++i) {
        const auto b = path.begin() + i * L;
        out.emplace_back(b, i + 1 < n ? b + L : path.end());
    }
    return out;
}
}  // namespace plan_detail
using namespace plan_detail;

uint32_t flat_schedule_max_experts(uint32_t experts_per_chip) {
    if (experts_per_chip <= 16) {
        return 16;
    }
    return experts_per_chip <= 32 ? 32 : 64;
}

uint32_t flat_schedule_page_bytes(uint32_t experts_per_chip) {
    // (32 B an expert of capacity >= the page's (2 + 6 x capacity) x 4 B)
    return 32 * flat_schedule_max_experts(experts_per_chip);
}

uint32_t flat_schedule_scratch_bytes(uint32_t global_experts, uint32_t experts_per_chip, uint32_t dram_alignment) {
    // (the rows are read from DRAM: each read's L1 destination at the DRAM read alignment)
    auto up = [dram_alignment](uint32_t bytes) {
        return (bytes + dram_alignment - 1) / dram_alignment * dram_alignment;
    };
    const uint32_t need = up(4 * global_experts) + up(4 * experts_per_chip);
    uint32_t bytes = 512;
    while (bytes < need) {
        bytes *= 2;
    }
    return bytes;
}

uint32_t FlatRoutedExpertPlan::down_k_block_tiles(uint32_t columns, uint32_t intermediate_tiles) {
    for (uint32_t k : kDownKBlockTiles) {
        if (k * columns <= kMaxDownBlockTiles && intermediate_tiles % k == 0) {
            return k;
        }
    }
    TT_THROW("flat_routed_expert: no down K-block for {} columns", columns);
}

uint32_t FlatRoutedExpertPlan::rectangle_of(const Core& c) const {
    for (uint32_t i = 0; i < gate_up_rectangles.size(); ++i) {
        const auto [x0, x1, y0, y1] = gate_up_rectangles[i];
        if (x0 <= c.x && c.x <= x1 && y0 <= c.y && c.y <= y1) {
            return i;
        }
    }
    TT_THROW("flat_routed_expert: core ({}, {}) in no gate/up rectangle", c.x, c.y);
}

std::vector<Core> FlatRoutedExpertPlan::arena_cores() const {
    std::vector<Core> out = gate_up_cores;
    for (const auto* l : {&down_cores, &relay_cores, &idle_gate_up_cores}) {
        out.insert(out.end(), l->begin(), l->end());
    }
    return out;
}

std::vector<Core> FlatRoutedExpertPlan::work_cores() const {
    std::vector<Core> out = gate_up_cores;
    for (const auto* l : {&down_cores, &relay_cores}) {
        out.insert(out.end(), l->begin(), l->end());
    }
    return out;
}

std::vector<FlatRoutedExpertPlan::FreeL1> FlatRoutedExpertPlan::free_l1(uint32_t arena_end) const {
    if (std::getenv("GLM_PR2") != nullptr) {
    // (spans start 64 B aligned: the combine's pool args give a span's start in 64 B units, combine_program.cpp)
    constexpr uint32_t kSpanAlignBytes = 64;
    auto a64 = [](uint32_t x) { return (x + kSpanAlignBytes - 1) & ~(kSpanAlignBytes - 1); };
    const uint32_t tail = a64(dynamic_counts_offset + dynamic_counts_bytes);
    std::vector<FreeL1> out;
    auto add = [&](std::vector<Core> cores, const std::vector<std::pair<uint32_t, uint32_t>>& spans) {
        std::vector<std::pair<uint32_t, uint32_t>> ok;
        for (auto [b, e] : spans) {
            b = a64(b);
            if (e > b) {
                ok.emplace_back(b, e);
            }
        }
        if (!cores.empty() && !ok.empty()) {
            out.push_back({std::move(cores), std::move(ok)});
        }
    };
    const uint32_t nr =
        static_cast<uint32_t>(gate_up_rectangles.size());  // (relay_cores 0 .. nr - 1: the primaries, then helpers)
    add(gate_up_cores, {{gate_up_arena_bytes, schedule_page_offset}, {tail, arena_end}});
    add(down_cores, {{tail, arena_end}});
    add(std::vector<Core>(relay_cores.begin(), relay_cores.begin() + std::min<size_t>(nr, relay_cores.size())),
        {{0, relay_landing_offset}, {relay_arena_bytes, schedule_page_offset}, {tail, arena_end}});
    if (relay_cores.size() > nr) {
        add(std::vector<Core>(relay_cores.begin() + nr, relay_cores.end()),
            {{relay_landing_offset, schedule_page_offset}, {tail, arena_end}});
    }
    add(idle_gate_up_cores, {{0, arena_end}});
    return out;
    } else {
    // (spans start 64 B aligned: the combine's pool args give a span's start in 64 B units, combine_program.cpp)
    constexpr uint32_t kSpanAlignBytes = 64;
    auto a64 = [](uint32_t x) { return (x + kSpanAlignBytes - 1) & ~(kSpanAlignBytes - 1); };
    const uint32_t tail = a64(dynamic_counts_offset + dynamic_counts_bytes);
    std::vector<FreeL1> out;
    auto add = [&](std::vector<Core> cores, const std::vector<std::pair<uint32_t, uint32_t>>& spans) {
        std::vector<std::pair<uint32_t, uint32_t>> ok;
        for (auto [b, e] : spans) {
            b = a64(b);
            if (e > b) {
                ok.emplace_back(b, e);
            }
        }
        if (!cores.empty() && !ok.empty()) {
            out.push_back({std::move(cores), std::move(ok)});
        }
    };
    add(gate_up_cores, {{gate_up_arena_bytes, schedule_page_offset}, {tail, arena_end}});
    add(down_cores, {{tail, arena_end}});
    // All four x feeders use [0, relay_landing_offset) for rm_cb + sb_cb.
    add(relay_cores, {{relay_landing_offset, schedule_page_offset}, {tail, arena_end}});
    add(idle_gate_up_cores, {{0, arena_end}});
    return out;
    }
}

tt::tt_metal::CoreRangeSet rect_ranges(const std::vector<Core>& cores) {
    std::set<std::pair<uint32_t, uint32_t>> left;
    for (const auto& c : cores) {
        left.insert({c.x, c.y});
    }
    std::vector<std::pair<uint32_t, uint32_t>> order(left.begin(), left.end());
    std::sort(order.begin(), order.end(), [](auto a, auto b) {
        return std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first);
    });
    std::vector<tt::tt_metal::CoreRange> rects;
    for (const auto& [x0, y0] : order) {
        if (!left.contains({x0, y0})) {
            continue;
        }
        uint32_t x1 = x0, y1 = y0;
        while (left.contains({x1 + 1, y0})) {
            ++x1;
        }
        auto row_full = [&](uint32_t y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                if (!left.contains({x, y})) {
                    return false;
                }
            }
            return true;
        };
        while (row_full(y1 + 1)) {
            ++y1;
        }
        for (uint32_t x = x0; x <= x1; ++x) {
            for (uint32_t y = y0; y <= y1; ++y) {
                left.erase({x, y});
            }
        }
        rects.emplace_back(Core(x0, y0), Core(x1, y1));
    }
    return tt::tt_metal::CoreRangeSet(rects);
}

namespace plan_detail {
// The plan at at most mt_max row tiles a sub-block and hbuf_max down-core h buffers, its arena under `budget` bytes a
// core where it can (the caller checks the arena against the budget).
FlatRoutedExpertPlan make_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& cfg,
    uint32_t budget,
    uint32_t mt_max,
    uint32_t hbuf_max) {
    if (std::getenv("GLM_PR2") != nullptr) {
    auto* device = &mesh_device;
    FlatRoutedExpertPlan p;
    p.hidden = cfg.hidden;
    p.intermediate = cfg.intermediate;
    p.experts_per_chip = cfg.experts_per_chip;
    p.global_experts = cfg.num_global_experts;
    p.max_tokens_per_expert = cfg.max_tokens;
    TT_FATAL(
        p.hidden % (kKBlk * TILE_WIDTH) == 0 && p.intermediate % TILE_WIDTH == 0 &&
            p.max_tokens_per_expert % TILE_HEIGHT == 0,
        "flat_routed_expert: H % 256, I % 32, m % 32");
    TT_FATAL(
        p.max_tokens_per_expert >= kMinTokensPerExpert,
        "flat_routed_expert: the op is built for >= 256 tokens per expert (helper relays)");
    TT_FATAL(
        p.experts_per_chip >= 1 && p.experts_per_chip <= kMaxLocalExperts, "flat_routed_expert: 1..64 local experts");
    p.hidden_tiles = p.hidden / TILE_WIDTH;
    p.intermediate_tiles = p.intermediate / TILE_WIDTH;
    p.weight_tile_bytes = cfg.weights_bf8 ? kBfp8TileBytes : kBfp4TileBytes;
    p.x_tile_bytes = cfg.layout.x_tile();  // (x after the tilize: bfp8, or bf16 with layout.x_bf16)
    p.h_tile_bytes = cfg.layout.h_tile();  // (h after gate/up: bfp8, or bf16 with layout.h_bf16)
    p.dram_banks = device->dram_grid_size().x;
    const auto phys = [device](const Core& c) { return device->worker_core_from_logical_core(c); };

    const auto grid = device->compute_with_storage_grid_size();
    TT_FATAL(grid.y >= Layout::kRows, "flat_routed_expert: laid out for a 10-row Blackhole grid (got {} rows)", grid.y);
    constexpr uint32_t row0 = Layout::kRow0, row1 = Layout::kRow1, nrows = Layout::kRows;
    // The banks' anchors: each DRAM bank's optimal worker core, in columns 0 and E (E = 6 on a p150's 11 x 10, 7 on
    // a Galaxy chip's 12 x 10). Queried before the rectangles are sized: the rectangles stay off the anchor columns
    // and the columns east of them (1, E + 1: the x relays).
    std::vector<Core> opt;
    {
        const uint32_t banks = p.dram_banks;
        const auto words = reference_answers(
            mesh_device, 2 * banks, [&mesh_device, banks](const tt::tt_metal::distributed::MeshCoordinate& coord) {
                const auto by_bank = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(
                    tt::tt_metal::NOC::NOC_0, coord);
                ttnn::operations::ccl::common::RecordWriter writer(2 * banks);
                // (in bank id order: an unordered map)
                for (uint32_t b = 0; b < banks; ++b) {
                    writer.put_core(by_bank.at(b));
                }
                return writer.finish();
            });
        ttnn::operations::ccl::common::RecordReader reader(words);
        opt.reserve(banks);
        for (uint32_t b = 0; b < banks; ++b) {
            opt.push_back(reader.get_core());
        }
    }
    uint32_t east0 = 0;
    for (const auto& c : opt) {
        east0 = std::max<uint32_t>(east0, c.x);
    }
    TT_FATAL(
        east0 >= Layout::kP150EastAnchorColumn,
        "flat_routed_expert: east bank anchors in column {} (expected >= 6)",
        east0);
    // The gate/up rectangles: the fixed 4 x 10 west (columns 2..5) and 3 x 8 east, or (shaped below) the columns
    // between and beyond the anchor / relay column pairs: west from column 2 up to E - 1, east from E + 2 to the
    // grid's edge (at most 4 wide).
    const uint32_t a_x0 = Layout::kWestX0, b_x0 = east0 + (Layout::kEastX0 - Layout::kP150EastAnchorColumn);
    TT_FATAL(
        grid.x > b_x0,
        "flat_routed_expert: no column east of the east anchor and relay columns on a {}-wide grid",
        grid.x);
    const uint32_t hb_max = std::min(nrows, Layout::kEastRows);
    p.gate_up_rectangles = {
        {Layout::kWestX0, Layout::kWestX1, row0, row1}, {Layout::kEastX0, Layout::kEastX1, row0, row0 + hb_max - 1}};
    // even split: the 2 It weight tiles a K row ([gate | up] 16-column units) over at most 64 gate/up cores, the fewest
    // tiles a core that divide them evenly over a multiple of the DRAM banks (one weight slot a bank: every bank holds
    // and serves the same share of each expert's gate/up weights); whole gate / up tile pairs (NP = tiles / 2) where
    // they give the same tiles a core, else 16-column units. GLM-5.3 / -Flash, K2.7: 64 cores x 2 (pairs); K3, M3
    // (I 3072): 64 x 3 units; V4.1-Flash (I 2304): 48 x 3 units (64 cores would leave the slowest with 3 as well);
    // I 640: 40 x 1 unit
    bool found = false;
    const uint32_t tiles = 2 * p.intermediate_tiles, slots = p.dram_banks;
    TT_FATAL(slots >= 1, "flat_routed_expert: no DRAM banks");
    for (uint32_t per = (tiles + kMaxGateUpCores - 1) / kMaxGateUpCores; per <= kMaxGateUpTilesPerCore && !found;
         ++per) {
        if (tiles % per != 0 || (tiles / per) % slots != 0) {
            continue;
        }
        const uint32_t np = per / 2;
        const bool pairs_ok =
            per % 2 == 0 && p.intermediate_tiles % np == 0 && (p.intermediate_tiles / np) % slots == 0;
        // whole pairs where DST holds a row of them, else 16-column units (a width of 3 / 4 pairs: a full-sync DST)
        const uint32_t k_blocks = p.hidden_tiles / kKBlk;
        for (float ring_experts : kGateUpRingExperts) {
            const uint32_t ring_blocks = static_cast<uint32_t>(std::lround(ring_experts * k_blocks));
            for (bool pairs : {true, false}) {
                if (pairs && !pairs_ok) {
                    continue;
                }
                // Allow an x ring of k_blocks when wider than kXRingBlocks (H=7168 -> 28): enables column passes on
                // M4 and MT=2 row passes on 16-column units like DeepSeek-V4-Pro (-24.3% at 4x4-10240), while K2.7
                // (pairs) stays unchanged on x_ring=24 MT=2.
                std::vector<uint32_t> x_rings(kXRingBlocks.begin(), kXRingBlocks.end());
                if (k_blocks > x_rings.front()) {
                    x_rings.insert(x_rings.begin(), k_blocks);
                }
                for (uint32_t xs : x_rings) {
                    const uint32_t dst = pairs ? gu_dst(np, p.hidden_tiles, xs).first
                                               : gu_dst((per + 1) / 2, p.hidden_tiles, xs, true).first;
                    const uint32_t mt_ = std::min(dst / per, mt_max);
                    // (a gate/up core's arena: the weight ring and the x ring)
                    if (mt_ >= 1 &&
                        ring_blocks * kKBlk * per * p.weight_tile_bytes + xs * mt_ * kKBlk * p.x_tile_bytes <= budget) {
                        p.gate_up_pairs_per_core = pairs ? np : 0;
                        p.units_per_core = pairs ? 0 : per;
                        p.half_width_gate_up = !pairs;
                        p.x_ring_blocks = xs;
                        p.gate_up_weight_ring_blocks = ring_blocks;
                        found = true;
                        break;
                    }
                }
                if (found) {
                    break;
                }
            }
            if (found) {
                break;
            }
        }
    }
    TT_FATAL(
        found,
        "flat_routed_expert: no even gate/up split for I {} ({} weight tiles a K row over at most 64 cores, a multiple "
        "of the {} DRAM banks)",
        p.intermediate,
        2 * p.intermediate_tiles,
        slots);
    p.gate_up_weight_tiles_per_row = p.units_per_core ? p.units_per_core : 2 * p.gate_up_pairs_per_core;
    p.h_tiles_per_core = p.units_per_core ? (p.units_per_core + 1) / 2 : p.gate_up_pairs_per_core;
    p.column_groups = p.units_per_core ? 2 * p.intermediate_tiles / p.units_per_core
                                       : p.intermediate_tiles / p.gate_up_pairs_per_core;
    // A split of fewer gate/up cores than the fixed rectangles' 64 (V4.1-Flash: 48), or units not exactly 64: shape the
    // rectangles to the split, so the cores left over do down work
    const bool auto_shape =
        p.column_groups < kMaxGateUpCores || (p.units_per_core && p.column_groups != kMaxGateUpCores);
    if (auto_shape) {  // rectangles of exactly the split's cores (aw columns x hA + bw columns x hB)
        const uint32_t aw_max = east0 - a_x0,
                       bw_cap = std::min<uint32_t>(Layout::kMaxEastWidth, uint32_t(grid.x) - b_x0);
        const uint32_t want = p.column_groups;
        bool shaped = false;
        int best = kNoCandidate;
        for (uint32_t aw = Layout::kMinWestWidth; aw <= aw_max; ++aw) {
            for (uint32_t bw = 1; bw <= bw_cap; ++bw) {
                for (uint32_t hb = 1; hb <= hb_max; ++hb) {
                    if (want < bw * hb || (want - bw * hb) % aw || (want - bw * hb) / aw > nrows ||
                        want - bw * hb == 0) {
                        continue;
                    }
                    const int ha = (want - bw * hb) / aw;
                    const int imb = std::abs(int(aw) * ha - int(bw * hb));
                    if (imb < best) {
                        best = imb;
                        // west anchored against the east anchor column; east in p150 columns (shifted by E - 6 below)
                        p.gate_up_rectangles = {
                            {east0 - aw, east0 - 1, row0, row0 + ha - 1},
                            {b_x0 - (east0 - Layout::kP150EastAnchorColumn),
                             b_x0 - (east0 - Layout::kP150EastAnchorColumn) + bw - 1,
                             row0,
                             row0 + hb - 1}};
                        shaped = true;
                    }
                }
            }
        }
        TT_FATAL(shaped, "flat_routed_expert: no rectangle pair of {} gate/up cores in {} rows", want, nrows);
    }
    std::tie(p.gate_up_dst_tiles, p.gate_up_row_passes) =
        gu_dst((p.gate_up_weight_tiles_per_row + 1) / 2, p.hidden_tiles, p.x_ring_blocks, p.units_per_core != 0);
    const uint32_t mt_cap = std::min(p.gate_up_dst_tiles / p.gate_up_weight_tiles_per_row, MT_MAX);
    p.row_tiles_per_sub_block = std::min({mt_cap, mt_max, std::max(1u, p.max_tokens_per_expert / TILE_HEIGHT)});
    // the pieces a gate/up weight block is read as: the most (1 / 2 / 4) of at least 6 KB each. bfp4 16-column-unit
    // blocks of 3 tiles a row (13.5 KB: K3, V4.1-Flash, M3) as 2 pieces, pair blocks (9 KB: GLM-5.3 / -Flash, K2.7)
    // whole (flat us at Galaxy loads, 1 / 2 / 4 pieces: K3 1328.3 / 1294.1 / 1347.5, V4.1-Flash 634.6 / 609.3 / -,
    // GLM-5.3 532.0 / 569.1 / 596.3, GLM-5.3-Flash 407.4 / 435.6 / -)
    const uint32_t block_bytes = kKBlk * p.gate_up_weight_tiles_per_row * p.weight_tile_bytes;
    p.gate_up_block_pieces = 1;
    for (uint32_t k : kGateUpReadPieceSplits) {
        if (block_bytes / k >= kMinGateUpReadPieceBytes && (kKBlk * p.gate_up_weight_tiles_per_row) % k == 0) {
            p.gate_up_block_pieces = k;
            break;
        }
    }
    // wide gate/up blocks (gwt > 4) with row passes: gate/up in a full-sync DST
    p.gate_up_full_sync = p.gate_up_weight_tiles_per_row > kDstFp32HalfSyncTiles && p.gate_up_row_passes &&
                          p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row > kDstFp32HalfSyncTiles;
    // A full-sync row of 16-column units (width > 4 tiles, one row tile a sub-block): split into half-sync column
    // passes so each pass runs in a half-sync DST (~30% cheaper per tile and hides GLU SFPU). Passes end on 32-column
    // h-tile boundaries (2 units), so even widths round col_pass_units up to even (e.g. 6 -> 4+2, 8 -> 4+4; odd 5 ->
    // 2+3 / 3+2). Each pass runs every K block over its columns, so the x ring holds the whole K row until the last.
    if (p.gate_up_full_sync && p.row_tiles_per_sub_block == 1 && p.x_ring_blocks >= p.hidden_tiles / kKBlk) {
        const uint32_t passes = (p.units_per_core + kDstFp32HalfSyncTiles - 1) / kDstFp32HalfSyncTiles;
        uint32_t col_units = (p.units_per_core + passes - 1) / passes;
        if ((p.units_per_core & 1u) == 0u && (col_units & 1u) != 0u) {
            col_units = std::min(col_units + 1u, kDstFp32HalfSyncTiles);
        }
        p.gate_up_col_pass_units = col_units;
    } else {
        p.gate_up_col_pass_units = 0;
    }
    TT_FATAL(
        p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row <= p.gate_up_dst_tiles,
        "flat_routed_expert: sub-block split");
    const uint32_t sub_block_rows = p.row_tiles_per_sub_block * TILE_HEIGHT;
    const uint32_t m_pad = (p.max_tokens_per_expert + sub_block_rows - 1) / sub_block_rows * sub_block_rows;
    p.helper_relays_per_primary = 1;
    p.relay_landing_slots = kRelayLandingSlots;
    // pinning needs the gate/up ring's two whole-expert regions (the pinned expert's and a cycling one); a stream ring
    // (not whole experts) only runs the plain order
    p.pin = p.gate_up_weight_ring_blocks == 2 * (p.hidden_tiles / kKBlk) ? cfg.pin : 0;
    // the down weight ring: two whole experts with pinning (the pinned schedule's regions), else 1.5
    p.down_weight_ring_experts = p.pin ? kDownRingExpertsPinned : kDownRingExperts;

    // ---- layout ----
    p.bank_anchor_cores = opt;
    std::set<uint32_t> rcols;
    for (const auto& c : p.bank_anchor_cores) {
        rcols.insert(c.x);
    }
    // The bank anchors in a west column 0 and an east column E (Blackhole p150 11 x 10: E = 6; a Galaxy chip's
    // 12 x 10, one column less harvested: E = 7), the x relays in the columns east of them (1, E + 1). The layout is
    // written for E = 6 and moved east by E - 6: the east gate/up rectangle and the east relays; a wider west block
    // leaves its extra column to the down cores (as are all columns east of the east rectangle).
    const uint32_t east = rcols.size() == 2 ? *rcols.rbegin() : 0;
    TT_FATAL(
        rcols.size() == 2 && *rcols.begin() == Layout::kWestAnchorColumn && east >= Layout::kP150EastAnchorColumn &&
            grid.x >= Layout::kP150GridWidth + (east - Layout::kP150EastAnchorColumn),
        "flat_routed_expert: laid out for Blackhole grids with the DRAM banks' anchor cores in columns 0 and E "
        "(E >= 6) and room for the east rectangle; got a {} x {} grid with anchors in columns {}",
        grid.x,
        grid.y,
        [&] {  // (as text: a vector has no fmt formatter in every unity batch)
            std::string cols;
            for (const auto c : rcols) {
                cols += (cols.empty() ? "" : ", ") + std::to_string(c);
            }
            return cols;
        }());
    const uint32_t shift = east - Layout::kP150EastAnchorColumn;
    for (auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
        if (x0 > Layout::kP150EastAnchorColumn) {  // the east rectangle
            x0 += shift;
            x1 += shift;
        }
    }
    std::vector<Core> gu_all;
    for (const auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
        for (uint32_t y = y0; y <= y1; ++y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                gu_all.emplace_back(x, y);
            }
        }
    }
    std::set<std::pair<uint32_t, uint32_t>> taken;
    for (const auto& c : gu_all) {
        taken.insert({c.x, c.y});
    }
    auto first_free = [&](uint32_t x, const auto& ys) {
        for (uint32_t y : ys) {
            if (y >= row0 && y <= row1 && !taken.contains({x, y})) {
                return Core(x, y);
            }
        }
        for (uint32_t y = row0; y <= row1; ++y) {
            if (!taken.contains({x, y})) {
                return Core(x, y);
            }
        }
        // the column is full: the free core nearest to it
        int best = kNoCandidate;
        Core bc(0, 0);
        for (uint32_t y = row0; y <= row1; ++y) {
            for (uint32_t xx = 0; xx < grid.x; ++xx) {
                const int d =
                    Layout::kRelayColumnWeight * std::abs(int(xx) - int(x)) + std::abs(int(y) - int(row0 + row1) / 2);
                if (!taken.contains({xx, y}) && d < best) {
                    best = d;
                    bc = Core(xx, y);
                }
            }
        }
        TT_FATAL(best < kNoCandidate, "flat_routed_expert: no free relay core near column {}", x);
        return bc;
    };
    const uint32_t rx_w = Layout::kWestAnchorColumn + 1, rx_e = east + 1;
    p.relay_cores = {first_free(rx_w, Layout::kWestPrimaryRows), first_free(rx_e, Layout::kEastPrimaryRows)};
    for (const auto& c : p.relay_cores) {
        taken.insert({c.x, c.y});
    }
    {  // the helpers: relay NR + k is rectangle k's
        Core a = first_free(rx_w, Layout::kWestHelperRows);
        Core b = first_free(rx_e, Layout::kEastHelperRows);
        p.relay_cores.push_back(a);
        p.relay_cores.push_back(b);
        taken.insert({a.x, a.y});
        taken.insert({b.x, b.y});
    }
    for (uint32_t y = row0; y <= row1; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (!taken.contains({x, y})) {
                p.down_cores.emplace_back(x, y);
            }
        }
    }
    {  // the anchor cores and their east neighbours last: a down-core cap takes the other cores first
        std::set<std::pair<uint32_t, uint32_t>> rd;
        for (const auto& c : p.bank_anchor_cores) {
            rd.insert({c.x, c.y});
            rd.insert({c.x + 1, c.y});
        }
        std::stable_partition(
            p.down_cores.begin(), p.down_cores.end(), [&](const Core& c) { return !rd.contains({c.x, c.y}); });
    }
    // NOC0 hops from bank b's anchor to a core: the direction its read responses travel (every bank to every core of
    // the grid, computed on the reference chip's owner and exchanged: the same on every rank)
    const uint32_t nbanks = opt.size();
    const auto hop_grid = mesh_device.compute_with_storage_grid_size();
    const uint32_t grid_cores = static_cast<uint32_t>(hop_grid.x * hop_grid.y);
    const auto bank_hop_table = reference_answers(
        mesh_device,
        nbanks * grid_cores,
        [&mesh_device, &opt, hop_grid, nbanks](const tt::tt_metal::distributed::MeshCoordinate& coord) {
            std::vector<uint32_t> out;
            out.reserve(nbanks * hop_grid.x * hop_grid.y);
            for (uint32_t b = 0; b < nbanks; ++b) {
                for (uint32_t y = 0; y < hop_grid.y; ++y) {
                    for (uint32_t x = 0; x < hop_grid.x; ++x) {
                        out.push_back(tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                            &mesh_device, coord, opt.at(b), Core(x, y), tt::tt_metal::NOC::NOC_0));
                    }
                }
            }
            return out;
        });
    auto bank_hops = [&](uint32_t b, const Core& c) {
        return bank_hop_table.at(b * grid_cores + c.y * hop_grid.x + c.x);
    };
    // integer caps summing to `total`, even over the banks (the first total % banks one more)
    auto even_caps = [&](uint32_t total) {
        std::vector<uint32_t> c(nbanks, total / nbanks);
        for (uint32_t b = 0; b < total % nbanks; ++b) {
            ++c[b];
        }
        return c;
    };
    // The down cores are the free cores in row-major order (row by row, left to right), the bank anchors and their east
    // neighbours last (above). They are not picked by distance to the DRAM banks: that would take exactly those
    // anchor-side cores, and the combine puts its ports on the cores the flat expert leaves free - with those gone the
    // ports share one or two columns. Distance to DRAM is handled instead by which bank(s) each down core reads from
    // (the bank patterns below).
    uint32_t ND = p.down_cores.size();
    const uint32_t n_slots = p.dram_banks;  // (weight slot r: bank r)
    p.gate_up_weight_slots = n_slots;
    p.sub_blocks_per_expert = m_pad / sub_block_rows;
    p.sub_blocks_per_chip = p.experts_per_chip * p.sub_blocks_per_expert;
    p.gate_up_k_blocks = p.hidden_tiles / kKBlk;
    p.weight_block_tiles = kKBlk * p.gate_up_weight_tiles_per_row;
    p.column_groups_per_weight_slot = p.column_groups / p.gate_up_weight_slots;
    p.gate_up_cores_per_weight_slot = p.column_groups_per_weight_slot;
    TT_FATAL(
        p.column_groups % p.gate_up_weight_slots == 0,
        "flat_routed_expert: {} gate/up column groups over {} weight slots",
        p.column_groups,
        p.gate_up_weight_slots);
    // each gate/up core writes its h slice to every chain head, the chains forward it
    p.down_chains = D_CHAINS;
    p.down_output_columns = p.hidden_tiles;
    // even split: the output tile columns over at most 32 down cores, the fewest cores with the fewest columns a core
    // (GLM-5.3 / M3 32 x 6, K2.7 32 x 7, GLM-5.3-Flash 32 x 4, V4.1-Flash 32 x 5, K3 28 x 4; K3 at M 2048, us per
    // expert: 26 down 5 columns max 409, 28 / 30 at 4 384, 32 at 4 400); the rest of the cores are left to the combine
    if (!p.down_cores.empty()) {
        const uint32_t n = std::min<uint32_t>(kMaxDownCores, p.down_cores.size());
        const uint32_t per = (p.down_output_columns + n - 1) / n;
        p.down_cores.resize(std::min<size_t>(p.down_cores.size(), (p.down_output_columns + per - 1) / per));
        ND = p.down_cores.size();
    }
    if (ND > p.down_output_columns) {
        // more down cores than output tile columns (small H on a wide grid): keep the first rem_cols (in row-major
        // order); the rest stay idle
        p.down_cores.resize(p.down_output_columns);
        ND = p.down_cores.size();
    }
    const uint32_t base_p = p.down_output_columns / ND, extra = p.down_output_columns % ND;
    p.down_columns_per_core.resize(ND);
    p.down_first_columns.resize(ND);
    for (uint32_t d = 0; d < ND; ++d) {
        p.down_columns_per_core[d] = base_p + (d < extra ? 1 : 0);
    }
    for (uint32_t d = 0, c0 = 0; d < ND; ++d) {
        p.down_first_columns[d] = c0;
        c0 += p.down_columns_per_core[d];
    }
    const uint32_t pcd = *std::max_element(p.down_columns_per_core.begin(), p.down_columns_per_core.end());
    TT_FATAL(
        pcd <= kMaxDownColumns &&
            *std::min_element(p.down_columns_per_core.begin(), p.down_columns_per_core.end()) >= 1,
        "flat_routed_expert: down columns");
    const uint32_t x_bytes = p.row_tiles_per_sub_block * kKBlk * p.x_tile_bytes;
    p.down_h_buffer_tiles = p.intermediate_tiles * p.row_tiles_per_sub_block;  // one down h buffer: a sub-block
    const uint32_t out_tiles = p.row_tiles_per_sub_block * pcd;

    // gate/up cores per weight slot (every gate/up core reads its own blocks on NOC0): each slot's cores by the NOC0
    // hops from its bank's anchor (the bank's optimal worker core, next to its endpoint) to the core, the direction its
    // reads' responses travel (exact on this chip: harvesting- and routing-aware); all pairs (slot, core) taken nearest
    // first rather than round-robin nearest (which left the last slots 15-21 hops)
    std::vector<std::vector<uint32_t>> per_slot(n_slots);
    std::vector<bool> placed(gu_all.size(), false);
    {
        const uint32_t n_cores = gu_all.size();
        const auto hops = reference_answers(
            mesh_device,
            n_slots * n_cores,
            [&mesh_device, &opt, &gu_all, n_slots, n_cores](const tt::tt_metal::distributed::MeshCoordinate& coord) {
                std::vector<uint32_t> out;
                out.reserve(n_slots * n_cores);
                for (uint32_t r = 0; r < n_slots; ++r) {
                    for (uint32_t ci = 0; ci < n_cores; ++ci) {
                        out.push_back(tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                            &mesh_device, coord, opt.at(r), gu_all[ci], tt::tt_metal::NOC::NOC_0));
                    }
                }
                return out;
            });
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;  // (hops, slot, core)
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t ci = 0; ci < n_cores; ++ci) {
                pairs.emplace_back(hops.at(r * n_cores + ci), r, ci);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, r, ci] : pairs) {
            if (!placed[ci] && per_slot[r].size() < p.gate_up_cores_per_weight_slot) {
                per_slot[r].push_back(ci);
                placed[ci] = true;
            }
        }
        // Then min-max: every core waits for the whole expert and each bank serves 1/banks of it, so the cost to cut is
        // the highest mean reader distance of a slot (bank) - and nearest-first leaves the last slot the far cores no
        // other slot took. Repeatedly: take the worst slot, find the swap of one of its cores with a core of another
        // slot that most lowers the higher of the two slots' means below the worst's; stop when there is none (or after
        // kMaxSlotSwaps swaps). Swaps keep every slot's core count, so only which core reads which slot changes, not
        // the weights' layout.
        auto core_hops = [&](uint32_t r, uint32_t ci) { return hops.at(r * n_cores + ci); };  // (slot r, core ci)
        auto slot_hops = [&](uint32_t r) {  // (total hops of slot r's cores)
            uint32_t s = 0;
            for (uint32_t ci : per_slot[r]) {
                s += core_hops(r, ci);
            }
            return s;
        };
        for (uint32_t it = 0; it < kMaxSlotSwaps; ++it) {
            uint32_t worst = 0;
            double worst_mean = -1;
            for (uint32_t r = 0; r < n_slots; ++r) {
                const double m = per_slot[r].empty() ? 0.0 : double(slot_hops(r)) / per_slot[r].size();
                if (m > worst_mean) {
                    worst_mean = m;
                    worst = r;
                }
            }
            double best = worst_mean;
            int swap_i = -1, swap_slot = -1, swap_j = -1;  // (worst slot's i-th core <-> swap_slot's j-th)
            std::vector<uint32_t> totals(n_slots);         // (each slot's total hops, once an iteration)
            for (uint32_t r = 0; r < n_slots; ++r) {
                totals[r] = slot_hops(r);
            }
            const uint32_t worst_total = totals[worst];
            for (uint32_t i = 0; i < per_slot[worst].size(); ++i) {
                const uint32_t a = per_slot[worst][i];
                for (uint32_t s = 0; s < n_slots; ++s) {
                    if (s == worst) {
                        continue;
                    }
                    const uint32_t other_total = totals[s];
                    for (uint32_t j = 0; j < per_slot[s].size(); ++j) {
                        const uint32_t b = per_slot[s][j];
                        const double mean_worst =
                            double(worst_total - core_hops(worst, a) + core_hops(worst, b)) / per_slot[worst].size();
                        const double mean_other =
                            double(other_total - core_hops(s, b) + core_hops(s, a)) / per_slot[s].size();
                        if (std::max(mean_worst, mean_other) + kMeanTolerance < best) {
                            best = std::max(mean_worst, mean_other);
                            swap_i = i;
                            swap_slot = s;
                            swap_j = j;
                        }
                    }
                }
            }
            if (swap_i < 0) {
                break;
            }
            std::swap(per_slot[worst][swap_i], per_slot[swap_slot][swap_j]);
        }
    }
    for (uint32_t r = 0; r < n_slots; ++r) {
        for (uint32_t ci : per_slot[r]) {
            p.gate_up_cores.push_back(gu_all[ci]);
        }
    }
    for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
        if (!placed[ci]) {
            p.idle_gate_up_cores.push_back(gu_all[ci]);
        }
    }

    // ---- arena (per-role layout, 2 KB aligned) ----
    p.x_ring_offset = al(p.gate_up_weight_ring_blocks * p.weight_block_tiles * p.weight_tile_bytes);
    p.h_local_offset =
        p.x_ring_offset + al(p.x_ring_blocks * x_bytes);  // gate/up: weight ring, x ring, then h_local and the pack CB
    // the down weight ring's tiles (the largest core's) at `experts` experts
    auto down_ring_tiles = [&](float experts) {
        uint32_t tiles = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            const uint32_t kd =
                FlatRoutedExpertPlan::down_k_block_tiles(p.down_columns_per_core[d], p.intermediate_tiles);
            const uint32_t k_blocks = p.intermediate_tiles / kd;  // (kd divides the intermediate tiles)
            tiles = std::max(tiles, pyround(experts * k_blocks) * kd * p.down_columns_per_core[d]);
        }
        return tiles;
    };
    const uint32_t out_bytes = al(2 * out_tiles * kBfp8TileBytes);
    // where the ring does not fit beside two h buffers (I 6144 at H 6144), a smaller one, down to one
    // expert (the next expert's blocks then land as the current's last sub-block frees them)
    for (float experts : kDownRingExpertsFallback) {
        if (experts >= p.down_weight_ring_experts ||
            al(down_ring_tiles(p.down_weight_ring_experts) * p.weight_tile_bytes) +
                    al(2 * p.down_h_buffer_tiles * p.h_tile_bytes) + al(pcd * kBf16TileBytes) + kDownOutMarginBytes <=
                budget) {
            continue;
        }
        p.down_weight_ring_experts = experts;
    }
    p.down_h_offset = al(down_ring_tiles(p.down_weight_ring_experts) * p.weight_tile_bytes);
    const uint32_t three_h_bytes =
        p.down_h_offset + al(3 * p.down_h_buffer_tiles * p.h_tile_bytes) + out_bytes + kDownOutMarginBytes;
    p.down_h_buffers = hbuf_max >= 3 && three_h_bytes <= budget ? 3 : 2;
    p.down_output_offset = p.down_h_offset + al(p.down_h_buffers * p.down_h_buffer_tiles * p.h_tile_bytes);
    const uint32_t dn_bytes = std::min(p.down_output_offset + out_bytes + kDownOutMarginBytes, budget);
    TT_FATAL(
        p.down_output_offset + al(pcd * kBf16TileBytes) + kDownOutMarginBytes <= budget,
        "flat_routed_expert: down core arena does not fit");
    // gate/up: h_local (CB 3: hbuf x MT x hpc h tiles) and the pack CB (16: one bf16 tile) after the x ring
    p.pack_cb_offset =
        p.h_local_offset + al(p.down_h_buffers * p.row_tiles_per_sub_block * p.h_tiles_per_core * p.h_tile_bytes);
    const uint32_t gu_bytes = p.pack_cb_offset + al(kBf16TileBytes);
    // (CBs 6 / 7, as the program factory sizes them: schedule_page_bytes, 4 x schedule_scratch_bytes)
    p.schedule_page_bytes = flat_schedule_page_bytes(p.experts_per_chip);
    p.dynamic_counts_bytes = 4 * flat_schedule_scratch_bytes(
                                     p.global_experts,
                                     p.experts_per_chip,
                                     tt::tt_metal::experimental::get_device_properties(mesh_device).dram_alignment());
    p.static_l1_bytes = 0;  // (every CB is in the arena)
    TT_FATAL(gu_bytes <= budget, "flat_routed_expert: gate/up core arena does not fit");
    for (uint32_t t : kSuperBlockTiles) {
        if (p.hidden_tiles % t == 0 && t % kKBlk == 0) {
            p.super_block_tiles = t;
            break;
        }
    }
    p.row_segment_bytes = p.super_block_tiles * TILE_WIDTH * kBf16Bytes;
    p.super_blocks = p.hidden_tiles / p.super_block_tiles;
    p.super_block_offset = al(kRmChunks * TILE_HEIGHT * p.row_segment_bytes);
    p.relay_landing_offset =
        p.super_block_offset + al(kSbSlots * p.row_tiles_per_sub_block * p.super_block_tiles * p.x_tile_bytes);
    // x read once by the helpers: two rectangles full of gate/up cores on the snakes, one helper each - each helper
    // reads / tilizes half of x (super-blocks g % 2 == k) and writes every super-block into both primaries' landing
    // rings (2 slots each); the primaries read nothing and feed only their own snake. x leaves DRAM once and no relay
    // sends more than a primary did before (GLM-5.3 / GLM-Flash / K3 / K2.7 at Galaxy loads 522 / 380 / 1216 / 807 ->
    // 483 / 355 / 1181 / 749 us, never slower at M 32..1024 or under six routings)
    for (uint32_t k = 0; k < 2; ++k) {
        const auto [x0, x1, y0, y1] = p.gate_up_rectangles[k];
        uint32_t n = 0;
        for (const auto& c : p.gate_up_cores) {
            n += p.rectangle_of(c) == k;
        }
        TT_FATAL(
            n == (x1 - x0 + 1) * (y1 - y0 + 1),
            "flat_routed_expert: gate/up rectangle {} is not full ({} of {} cores): the x snakes need full rectangles",
            k,
            n,
            (x1 - x0 + 1) * (y1 - y0 + 1));
    }
    const uint32_t relay_bytes = p.relay_landing_offset + al(2 * p.relay_landing_slots * p.row_tiles_per_sub_block *
                                                             p.super_block_tiles * p.x_tile_bytes);
    TT_FATAL(relay_bytes <= budget, "flat_routed_expert: relay arena does not fit");
    // CBs 6 / 7 at one offset on every arena core, past every role's bytes (in arena_tiles: the caller's fit to the
    // budget counts them)
    p.schedule_page_offset = al(std::max({gu_bytes, dn_bytes, relay_bytes}));
    p.dynamic_counts_offset = p.schedule_page_offset + al(p.schedule_page_bytes);
    p.arena_tiles = (p.dynamic_counts_offset + al(p.dynamic_counts_bytes) + kArenaUnitBytes - 1) / kArenaUnitBytes;
    p.gate_up_arena_bytes = gu_bytes;
    p.down_arena_bytes = dn_bytes;
    p.relay_arena_bytes = relay_bytes;
    p.relay_stride = 1 + p.helper_relays_per_primary;
    p.gate_up_weight_region_bytes = p.experts_per_chip * p.gate_up_k_blocks * p.column_groups_per_weight_slot *
                                    p.weight_block_tiles * p.weight_tile_bytes;
    // The down cores' bank patterns (the layout: FlatRoutedExpertPlan::down_bank_pattern). Each core reads from the
    // bank(s) nearest it rather than rotating over all banks, aiming at an even column load a bank (a target of
    // columns x entries a bank). Over the (hops, bank, core) pairs, nearest first:
    //   1. a whole core (all its entries) to a bank, at most ND / banks cores a bank, while the bank is under target;
    //   2. the cores left: their next entries to the bank while it is under target;
    //   3. entries still left (uneven column counts): to the bank furthest below its target, which may then pass it.
    {
        const uint32_t banks = p.dram_banks;
        TT_FATAL(
            banks >= 1 && banks <= 32 / kBankPatternEntryBits && banks == nbanks,
            "flat_routed_expert: down bank patterns need 1-8 banks, the same as the device's (dram_banks {}, device "
            "{})",
            banks,
            nbanks);
        std::vector<std::vector<uint32_t>> pat(ND, std::vector<uint32_t>(banks, 0));
        uint32_t total = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            total += p.down_columns_per_core[d] * banks;
        }
        const auto capb = even_caps(total);
        const uint32_t whole = ND / banks;
        std::vector<uint32_t> load(banks, 0), next(ND, 0), cores_in(banks, 0);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;
        for (uint32_t b = 0; b < banks; ++b) {
            for (uint32_t d = 0; d < ND; ++d) {
                pairs.emplace_back(bank_hops(b, p.down_cores[d]), b, d);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, b, d] : pairs) {
            const uint32_t w = p.down_columns_per_core[d] * banks;
            if (next[d] == 0 && cores_in[b] < whole && load[b] + w <= capb[b]) {
                std::fill(pat[d].begin(), pat[d].end(), b);
                next[d] = banks;
                load[b] += w;
                ++cores_in[b];
            }
        }
        for (const auto& [h, b, d] : pairs) {
            const uint32_t w = p.down_columns_per_core[d];
            while (next[d] < banks && load[b] + w <= capb[b]) {
                pat[d][next[d]++] = b;
                load[b] += w;
            }
        }
        for (uint32_t d = 0; d < ND; ++d) {
            while (next[d] < banks) {
                uint32_t b = 0;  // (the bank furthest under its cap)
                for (uint32_t bb = 1; bb < banks; ++bb) {
                    if (int(capb[bb]) - int(load[bb]) > int(capb[b]) - int(load[b])) {
                        b = bb;
                    }
                }
                pat[d][next[d]++] = b;
                load[b] += p.down_columns_per_core[d];
            }
        }
        // Region bases: a core naming bank b in c entries takes c consecutive regions in b, from one base for all of
        // its banks (the first region free in every one of them). One-bank cores go first, filling each bank from
        // region 0; a split core can leave a gap in its less-used bank.
        p.down_bank_pattern.assign(ND, 0);
        p.down_weight_region_base.assign(ND, 0);
        uint32_t region_tiles = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(
                               p.down_columns_per_core[d], p.intermediate_tiles),
                           nb = p.experts_per_chip * (p.intermediate_tiles / kd);
            region_tiles = std::max(region_tiles, (nb + banks - 1) / banks * kd * p.down_columns_per_core[d]);
            uint32_t v = 0;
            for (uint32_t j = 0; j < banks; ++j) {
                v |= pat[d][j] << (kBankPatternEntryBits * j);
            }
            p.down_bank_pattern[d] = v;
        }
        std::vector<uint32_t> fill(banks, 0), order(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            order[d] = d;
        }
        auto banks_of = [&](uint32_t d) { return std::set<uint32_t>(pat[d].begin(), pat[d].end()).size(); };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return banks_of(a) < banks_of(b); });
        for (const uint32_t d : order) {
            std::map<uint32_t, uint32_t> count;  // positions a bank
            for (const uint32_t b : pat[d]) {
                ++count[b];
            }
            uint32_t u = 0;
            for (const auto& [b, c] : count) {
                u = std::max(u, fill[b]);
            }
            for (const auto& [b, c] : count) {
                fill[b] = std::max(fill[b], u + c);
            }
            p.down_weight_region_base[d] = u;
            p.down_weight_regions_per_bank =
                std::max(p.down_weight_regions_per_bank, *std::max_element(fill.begin(), fill.end()));
        }
        p.down_weight_region_bytes = region_tiles * p.weight_tile_bytes;
    }
    p.coordinator_cores.push_back(p.down_cores[0]);

    // ---- down chains: D_CH chains through the down cores ----
    {
        std::vector<uint32_t> ids(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            ids[d] = d;
        }
        // (hops on the chip's NoC torus: the device's whole NoC grid)
        for (const auto& seg : chains(ids, p.down_cores, phys, p.down_chains, 1, device->grid_size())) {
            p.down_chain_heads.push_back(seg.front());
            for (size_t i = 0; i + 1 < seg.size(); ++i) {
                p.down_chain_successor[seg[i]] = seg[i + 1];
                p.down_chain_predecessor[seg[i + 1]] = seg[i];
            }
        }
    }
    return p;
    } else {
    auto* device = &mesh_device;
    FlatRoutedExpertPlan p;
    p.hidden = cfg.hidden;
    p.intermediate = cfg.intermediate;
    p.experts_per_chip = cfg.experts_per_chip;
    p.global_experts = cfg.num_global_experts;
    p.max_tokens_per_expert = cfg.max_tokens;
    TT_FATAL(
        p.hidden % (kKBlk * TILE_WIDTH) == 0 && p.intermediate % TILE_WIDTH == 0 &&
            p.max_tokens_per_expert % TILE_HEIGHT == 0,
        "flat_routed_expert: H % 256, I % 32, m % 32");
    TT_FATAL(
        p.max_tokens_per_expert >= kMinTokensPerExpert,
        "flat_routed_expert: the op is built for >= 256 tokens per expert (x feeders)");
    TT_FATAL(
        p.experts_per_chip >= 1 && p.experts_per_chip <= kMaxLocalExperts, "flat_routed_expert: 1..64 local experts");
    p.hidden_tiles = p.hidden / TILE_WIDTH;
    p.intermediate_tiles = p.intermediate / TILE_WIDTH;
    p.weight_tile_bytes = cfg.weights_bf8 ? kBfp8TileBytes : kBfp4TileBytes;
    p.x_tile_bytes = cfg.layout.x_tile();  // (x after the tilize: bfp8, or bf16 with layout.x_bf16)
    p.h_tile_bytes = cfg.layout.h_tile();  // (h after gate/up: bfp8, or bf16 with layout.h_bf16)
    p.dram_banks = device->dram_grid_size().x;
    const auto phys = [device](const Core& c) { return device->worker_core_from_logical_core(c); };

    const auto grid = device->compute_with_storage_grid_size();
    TT_FATAL(grid.y >= Layout::kRows, "flat_routed_expert: laid out for a 10-row Blackhole grid (got {} rows)", grid.y);
    constexpr uint32_t row0 = Layout::kRow0, row1 = Layout::kRow1, nrows = Layout::kRows;
    // The banks' anchors: each DRAM bank's optimal worker core, in columns 0 and E (E = 6 on a p150's 11 x 10, 7 on
    // a Galaxy chip's 12 x 10). Queried before the rectangles are sized: the rectangles stay off the anchor columns
    // and the columns east of them (1, E + 1: the x relays).
    std::vector<Core> opt;
    {
        const uint32_t banks = p.dram_banks;
        const auto words = reference_answers(
            mesh_device, 2 * banks, [&mesh_device, banks](const tt::tt_metal::distributed::MeshCoordinate& coord) {
                const auto by_bank = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(
                    tt::tt_metal::NOC::NOC_0, coord);
                ttnn::operations::ccl::common::RecordWriter writer(2 * banks);
                // (in bank id order: an unordered map)
                for (uint32_t b = 0; b < banks; ++b) {
                    writer.put_core(by_bank.at(b));
                }
                return writer.finish();
            });
        ttnn::operations::ccl::common::RecordReader reader(words);
        opt.reserve(banks);
        for (uint32_t b = 0; b < banks; ++b) {
            opt.push_back(reader.get_core());
        }
    }
    uint32_t east0 = 0;
    for (const auto& c : opt) {
        east0 = std::max<uint32_t>(east0, c.x);
    }
    TT_FATAL(
        east0 >= Layout::kP150EastAnchorColumn,
        "flat_routed_expert: east bank anchors in column {} (expected >= 6)",
        east0);
    // The gate/up rectangles: the fixed 4 x 10 west (columns 2..5) and 3 x 8 east, or (shaped below) the columns
    // between and beyond the anchor / relay column pairs: west from column 2 up to E - 1, east from E + 2 to the
    // grid's edge (at most 4 wide).
    const uint32_t a_x0 = Layout::kWestX0, b_x0 = east0 + (Layout::kEastX0 - Layout::kP150EastAnchorColumn);
    TT_FATAL(
        grid.x > b_x0,
        "flat_routed_expert: no column east of the east anchor and relay columns on a {}-wide grid",
        grid.x);
    const uint32_t hb_max = std::min(nrows, Layout::kEastRows);
    p.gate_up_rectangles = {
        {Layout::kWestX0, Layout::kWestX1, row0, row1}, {Layout::kEastX0, Layout::kEastX1, row0, row0 + hb_max - 1}};
    // even split: the 2 It weight tiles a K row ([gate | up] 16-column units) over at most 64 gate/up cores, the fewest
    // tiles a core that divide them evenly over a multiple of the DRAM banks (one weight slot a bank: every bank holds
    // and serves the same share of each expert's gate/up weights); whole gate / up tile pairs (NP = tiles / 2) where
    // they give the same tiles a core, else 16-column units. GLM-5.3 / -Flash, K2.7: 64 cores x 2 (pairs); K3, M3
    // (I 3072): 64 x 3 units; V4.1-Flash (I 2304): 48 x 3 units (64 cores would leave the slowest with 3 as well);
    // I 640: 40 x 1 unit
    bool found = false;
    const uint32_t tiles = 2 * p.intermediate_tiles, slots = p.dram_banks;
    TT_FATAL(slots >= 1, "flat_routed_expert: no DRAM banks");
    for (uint32_t per = (tiles + kMaxGateUpCores - 1) / kMaxGateUpCores; per <= kMaxGateUpTilesPerCore && !found;
         ++per) {
        if (tiles % per != 0 || (tiles / per) % slots != 0) {
            continue;
        }
        const uint32_t np = per / 2;
        const bool pairs_ok =
            per % 2 == 0 && p.intermediate_tiles % np == 0 && (p.intermediate_tiles / np) % slots == 0;
        // whole pairs where DST holds a row of them, else 16-column units (a width of 3 / 4 pairs: a full-sync DST)
        const uint32_t k_blocks = p.hidden_tiles / kKBlk;
        for (float ring_experts : kGateUpRingExperts) {
            const uint32_t ring_blocks = static_cast<uint32_t>(std::lround(ring_experts * k_blocks));
            for (bool pairs : {true, false}) {
                if (pairs && !pairs_ok) {
                    continue;
                }
                // Allow an x ring of k_blocks when wider than kXRingBlocks (H=7168 -> 28): enables column passes on
                // M4 and MT=2 row passes on 16-column units like DeepSeek-V4-Pro (-24.3% at 4x4-10240), while K2.7
                // (pairs) stays unchanged on x_ring=24 MT=2.
                std::vector<uint32_t> x_rings(kXRingBlocks.begin(), kXRingBlocks.end());
                if (k_blocks > x_rings.front()) {
                    x_rings.insert(x_rings.begin(), k_blocks);
                }
                for (uint32_t xs : x_rings) {
                    const uint32_t dst = pairs ? gu_dst(np, p.hidden_tiles, xs).first
                                               : gu_dst((per + 1) / 2, p.hidden_tiles, xs, true).first;
                    const uint32_t mt_ = std::min(dst / per, mt_max);
                    // (a gate/up core's arena: the weight ring and the x ring)
                    if (mt_ >= 1 &&
                        ring_blocks * kKBlk * per * p.weight_tile_bytes + xs * mt_ * kKBlk * p.x_tile_bytes <= budget) {
                        p.gate_up_pairs_per_core = pairs ? np : 0;
                        p.units_per_core = pairs ? 0 : per;
                        p.half_width_gate_up = !pairs;
                        p.x_ring_blocks = xs;
                        p.gate_up_weight_ring_blocks = ring_blocks;
                        found = true;
                        break;
                    }
                }
                if (found) {
                    break;
                }
            }
            if (found) {
                break;
            }
        }
    }
    TT_FATAL(
        found,
        "flat_routed_expert: no even gate/up split for I {} ({} weight tiles a K row over at most 64 cores, a multiple "
        "of the {} DRAM banks)",
        p.intermediate,
        2 * p.intermediate_tiles,
        slots);
    p.gate_up_weight_tiles_per_row = p.units_per_core ? p.units_per_core : 2 * p.gate_up_pairs_per_core;
    p.h_tiles_per_core = p.units_per_core ? (p.units_per_core + 1) / 2 : p.gate_up_pairs_per_core;
    p.column_groups = p.units_per_core ? 2 * p.intermediate_tiles / p.units_per_core
                                       : p.intermediate_tiles / p.gate_up_pairs_per_core;
    // A split of fewer gate/up cores than the fixed rectangles' 64 (V4.1-Flash: 48), or units not exactly 64: shape the
    // rectangles to the split, so the cores left over do down work
    const bool auto_shape =
        p.column_groups < kMaxGateUpCores || (p.units_per_core && p.column_groups != kMaxGateUpCores);
    if (auto_shape) {  // rectangles of exactly the split's cores (aw columns x hA + bw columns x hB)
        const uint32_t aw_max = east0 - a_x0,
                       bw_cap = std::min<uint32_t>(Layout::kMaxEastWidth, uint32_t(grid.x) - b_x0);
        const uint32_t want = p.column_groups;
        bool shaped = false;
        int best = kNoCandidate;
        for (uint32_t aw = Layout::kMinWestWidth; aw <= aw_max; ++aw) {
            for (uint32_t bw = 1; bw <= bw_cap; ++bw) {
                for (uint32_t hb = 1; hb <= hb_max; ++hb) {
                    if (want < bw * hb || (want - bw * hb) % aw || (want - bw * hb) / aw > nrows ||
                        want - bw * hb == 0) {
                        continue;
                    }
                    const int ha = (want - bw * hb) / aw;
                    const int imb = std::abs(int(aw) * ha - int(bw * hb));
                    if (imb < best) {
                        best = imb;
                        // west anchored against the east anchor column; east in p150 columns (shifted by E - 6 below)
                        p.gate_up_rectangles = {
                            {east0 - aw, east0 - 1, row0, row0 + ha - 1},
                            {b_x0 - (east0 - Layout::kP150EastAnchorColumn),
                             b_x0 - (east0 - Layout::kP150EastAnchorColumn) + bw - 1,
                             row0,
                             row0 + hb - 1}};
                        shaped = true;
                    }
                }
            }
        }
        TT_FATAL(shaped, "flat_routed_expert: no rectangle pair of {} gate/up cores in {} rows", want, nrows);
    }
    std::tie(p.gate_up_dst_tiles, p.gate_up_row_passes) =
        gu_dst((p.gate_up_weight_tiles_per_row + 1) / 2, p.hidden_tiles, p.x_ring_blocks, p.units_per_core != 0);
    // Cap MT to 2 (64 rows) when half-sync row passes would split MT=4 anyway: eliminates multi-pass stall, keeps
    // 3 down h-buffers + larger x_ring, and reduces combine tail latency.
    constexpr uint32_t kHalfSyncRowPassMtCap = 2;
    const uint32_t effective_mt_max = (p.gate_up_row_passes && p.gate_up_weight_tiles_per_row <= kDstFp32HalfSyncTiles)
                                          ? std::min(MT_MAX, kHalfSyncRowPassMtCap)
                                          : MT_MAX;
    const uint32_t mt_cap = std::min(p.gate_up_dst_tiles / p.gate_up_weight_tiles_per_row, effective_mt_max);
    p.row_tiles_per_sub_block = std::min({mt_cap, mt_max, std::max(1u, p.max_tokens_per_expert / TILE_HEIGHT)});
    // the pieces a gate/up weight block is read as: the most (1 / 2 / 4) of at least 6 KB each. bfp4 16-column-unit
    // blocks of 3 tiles a row (13.5 KB: K3, V4.1-Flash, M3) as 2 pieces, pair blocks (9 KB: GLM-5.3 / -Flash, K2.7)
    // whole (flat us at Galaxy loads, 1 / 2 / 4 pieces: K3 1328.3 / 1294.1 / 1347.5, V4.1-Flash 634.6 / 609.3 / -,
    // GLM-5.3 532.0 / 569.1 / 596.3, GLM-5.3-Flash 407.4 / 435.6 / -)
    const uint32_t block_bytes = kKBlk * p.gate_up_weight_tiles_per_row * p.weight_tile_bytes;
    p.gate_up_block_pieces = 1;
    for (uint32_t k : kGateUpReadPieceSplits) {
        if (block_bytes / k >= kMinGateUpReadPieceBytes && (kKBlk * p.gate_up_weight_tiles_per_row) % k == 0) {
            p.gate_up_block_pieces = k;
            break;
        }
    }
    // wide gate/up blocks (gwt > 4) with row passes: gate/up in a full-sync DST
    p.gate_up_full_sync = p.gate_up_weight_tiles_per_row > kDstFp32HalfSyncTiles && p.gate_up_row_passes &&
                          p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row > kDstFp32HalfSyncTiles;
    // A full-sync row of 16-column units (width > 4 tiles, one row tile a sub-block): split into half-sync column
    // passes so each pass runs in a half-sync DST (~30% cheaper per tile and hides GLU SFPU). Passes end on 32-column
    // h-tile boundaries (2 units), so even widths round col_pass_units up to even (e.g. 6 -> 4+2, 8 -> 4+4; odd 5 ->
    // 2+3 / 3+2). Each pass runs every K block over its columns, so the x ring holds the whole K row until the last.
    if (p.gate_up_full_sync && p.row_tiles_per_sub_block == 1 && p.x_ring_blocks >= p.hidden_tiles / kKBlk) {
        const uint32_t passes = (p.units_per_core + kDstFp32HalfSyncTiles - 1) / kDstFp32HalfSyncTiles;
        uint32_t col_units = (p.units_per_core + passes - 1) / passes;
        if ((p.units_per_core & 1u) == 0u && (col_units & 1u) != 0u) {
            col_units = std::min(col_units + 1u, kDstFp32HalfSyncTiles);
        }
        p.gate_up_col_pass_units = col_units;
    } else {
        p.gate_up_col_pass_units = 0;
    }
    TT_FATAL(
        p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row <= p.gate_up_dst_tiles,
        "flat_routed_expert: sub-block split");
    const uint32_t sub_block_rows = p.row_tiles_per_sub_block * TILE_HEIGHT;
    const uint32_t m_pad = (p.max_tokens_per_expert + sub_block_rows - 1) / sub_block_rows * sub_block_rows;
    // pinning needs the gate/up ring's two whole-expert regions (the pinned expert's and a cycling one); a stream ring
    // (not whole experts) only runs the plain order
    p.pin = p.gate_up_weight_ring_blocks == 2 * (p.hidden_tiles / kKBlk) ? cfg.pin : 0;
    // the down weight ring: two whole experts with pinning (the pinned schedule's regions), else 1.5
    p.down_weight_ring_experts = p.pin ? kDownRingExpertsPinned : kDownRingExperts;

    // ---- layout ----
    p.bank_anchor_cores = opt;
    std::set<uint32_t> rcols;
    for (const auto& c : p.bank_anchor_cores) {
        rcols.insert(c.x);
    }
    // The bank anchors in a west column 0 and an east column E (Blackhole p150 11 x 10: E = 6; a Galaxy chip's
    // 12 x 10, one column less harvested: E = 7), the x relays in the columns east of them (1, E + 1). The layout is
    // written for E = 6 and moved east by E - 6: the east gate/up rectangle and the east relays; a wider west block
    // leaves its extra column to the down cores (as are all columns east of the east rectangle).
    const uint32_t east = rcols.size() == 2 ? *rcols.rbegin() : 0;
    TT_FATAL(
        rcols.size() == 2 && *rcols.begin() == Layout::kWestAnchorColumn && east >= Layout::kP150EastAnchorColumn &&
            grid.x >= Layout::kP150GridWidth + (east - Layout::kP150EastAnchorColumn),
        "flat_routed_expert: laid out for Blackhole grids with the DRAM banks' anchor cores in columns 0 and E "
        "(E >= 6) and room for the east rectangle; got a {} x {} grid with anchors in columns {}",
        grid.x,
        grid.y,
        [&] {  // (as text: a vector has no fmt formatter in every unity batch)
            std::string cols;
            for (const auto c : rcols) {
                cols += (cols.empty() ? "" : ", ") + std::to_string(c);
            }
            return cols;
        }());
    const uint32_t shift = east - Layout::kP150EastAnchorColumn;
    for (auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
        if (x0 > Layout::kP150EastAnchorColumn) {  // the east rectangle
            x0 += shift;
            x1 += shift;
        }
    }
    std::vector<Core> gu_all;
    for (const auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
        for (uint32_t y = y0; y <= y1; ++y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                gu_all.emplace_back(x, y);
            }
        }
    }
    std::set<std::pair<uint32_t, uint32_t>> taken;
    for (const auto& c : gu_all) {
        taken.insert({c.x, c.y});
    }
    auto first_free = [&](uint32_t x, const auto& ys) {
        for (uint32_t y : ys) {
            if (y >= row0 && y <= row1 && !taken.contains({x, y})) {
                return Core(x, y);
            }
        }
        for (uint32_t y = row0; y <= row1; ++y) {
            if (!taken.contains({x, y})) {
                return Core(x, y);
            }
        }
        // the column is full: the free core nearest to it
        int best = kNoCandidate;
        Core bc(0, 0);
        for (uint32_t y = row0; y <= row1; ++y) {
            for (uint32_t xx = 0; xx < grid.x; ++xx) {
                const int d =
                    Layout::kRelayColumnWeight * std::abs(int(xx) - int(x)) + std::abs(int(y) - int(row0 + row1) / 2);
                if (!taken.contains({xx, y}) && d < best) {
                    best = d;
                    bc = Core(xx, y);
                }
            }
        }
        TT_FATAL(best < kNoCandidate, "flat_routed_expert: no free relay core near column {}", x);
        return bc;
    };
    // Alternate between the two feeder columns, taking two cores in each.
    const std::array<uint32_t, 4> feeder_cols = {
        Layout::kWestAnchorColumn + 1, east + 1, Layout::kWestAnchorColumn + 1, east + 1};
    std::array<uint32_t, Layout::kDirectFeederRowOffsets.size()> preferred_feeder_rows;
    for (size_t i = 0; i < Layout::kDirectFeederRowOffsets.size(); ++i) {
        preferred_feeder_rows[i] = std::min(row0 + Layout::kDirectFeederRowOffsets[i], row1);
    }
    p.relay_cores.clear();
    for (uint32_t feeder = 0; feeder < feeder_cols.size(); ++feeder) {
        Core c = first_free(feeder_cols[feeder], preferred_feeder_rows);
        p.relay_cores.push_back(c);
        taken.insert({c.x, c.y});
    }
    for (uint32_t y = row0; y <= row1; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (!taken.contains({x, y})) {
                p.down_cores.emplace_back(x, y);
            }
        }
    }
    {  // the anchor cores and their east neighbours last: a down-core cap takes the other cores first
        std::set<std::pair<uint32_t, uint32_t>> rd;
        for (const auto& c : p.bank_anchor_cores) {
            rd.insert({c.x, c.y});
            rd.insert({c.x + 1, c.y});
        }
        std::stable_partition(
            p.down_cores.begin(), p.down_cores.end(), [&](const Core& c) { return !rd.contains({c.x, c.y}); });
    }
    // NOC0 hops from bank b's anchor to a core: the direction its read responses travel (every bank to every core of
    // the grid, computed on the reference chip's owner and exchanged: the same on every rank)
    const uint32_t nbanks = opt.size();
    const auto hop_grid = mesh_device.compute_with_storage_grid_size();
    const uint32_t grid_cores = static_cast<uint32_t>(hop_grid.x * hop_grid.y);
    const auto bank_hop_table = reference_answers(
        mesh_device,
        nbanks * grid_cores,
        [&mesh_device, &opt, hop_grid, nbanks](const tt::tt_metal::distributed::MeshCoordinate& coord) {
            std::vector<uint32_t> out;
            out.reserve(nbanks * hop_grid.x * hop_grid.y);
            for (uint32_t b = 0; b < nbanks; ++b) {
                for (uint32_t y = 0; y < hop_grid.y; ++y) {
                    for (uint32_t x = 0; x < hop_grid.x; ++x) {
                        out.push_back(tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                            &mesh_device, coord, opt.at(b), Core(x, y), tt::tt_metal::NOC::NOC_0));
                    }
                }
            }
            return out;
        });
    auto bank_hops = [&](uint32_t b, const Core& c) {
        return bank_hop_table.at(b * grid_cores + c.y * hop_grid.x + c.x);
    };
    // integer caps summing to `total`, even over the banks (the first total % banks one more)
    auto even_caps = [&](uint32_t total) {
        std::vector<uint32_t> c(nbanks, total / nbanks);
        for (uint32_t b = 0; b < total % nbanks; ++b) {
            ++c[b];
        }
        return c;
    };
    // The down cores are the free cores in row-major order (row by row, left to right), the bank anchors and their east
    // neighbours last (above). They are not picked by distance to the DRAM banks: that would take exactly those
    // anchor-side cores, and the combine puts its ports on the cores the flat expert leaves free - with those gone the
    // ports share one or two columns. Distance to DRAM is handled instead by which bank(s) each down core reads from
    // (the bank patterns below).
    uint32_t ND = p.down_cores.size();
    const uint32_t n_slots = p.dram_banks;  // (weight slot r: bank r)
    p.gate_up_weight_slots = n_slots;
    p.sub_blocks_per_expert = m_pad / sub_block_rows;
    p.sub_blocks_per_chip = p.experts_per_chip * p.sub_blocks_per_expert;
    p.gate_up_k_blocks = p.hidden_tiles / kKBlk;
    p.weight_block_tiles = kKBlk * p.gate_up_weight_tiles_per_row;
    p.column_groups_per_weight_slot = p.column_groups / p.gate_up_weight_slots;
    p.gate_up_cores_per_weight_slot = p.column_groups_per_weight_slot;
    TT_FATAL(
        p.column_groups % p.gate_up_weight_slots == 0,
        "flat_routed_expert: {} gate/up column groups over {} weight slots",
        p.column_groups,
        p.gate_up_weight_slots);
    // each gate/up core writes its h slice to every chain head, the chains forward it
    p.down_chains = D_CHAINS;
    p.down_output_columns = p.hidden_tiles;
    // even split: the output tile columns over at most 32 down cores, the fewest cores with the fewest columns a core
    // (GLM-5.3 / M3 32 x 6, K2.7 32 x 7, GLM-5.3-Flash 32 x 4, V4.1-Flash 32 x 5, K3 28 x 4; K3 at M 2048, us per
    // expert: 26 down 5 columns max 409, 28 / 30 at 4 384, 32 at 4 400); the rest of the cores are left to the combine
    if (!p.down_cores.empty()) {
        const uint32_t n = std::min<uint32_t>(kMaxDownCores, p.down_cores.size());
        const uint32_t per = (p.down_output_columns + n - 1) / n;
        p.down_cores.resize(std::min<size_t>(p.down_cores.size(), (p.down_output_columns + per - 1) / per));
        ND = p.down_cores.size();
    }
    if (ND > p.down_output_columns) {
        // more down cores than output tile columns (small H on a wide grid): keep the first rem_cols (in row-major
        // order); the rest stay idle
        p.down_cores.resize(p.down_output_columns);
        ND = p.down_cores.size();
    }
    // Limit the chain length when down receives smaller, more frequent h buffers.
    if (p.gate_up_pairs_per_core == 1 && p.experts_per_chip >= 16 && p.gate_up_row_passes &&
        p.row_tiles_per_sub_block == 2 && ND == 32) {
        p.down_chains = 8;
    }
    const uint32_t base_p = p.down_output_columns / ND, extra = p.down_output_columns % ND;
    p.down_columns_per_core.resize(ND);
    p.down_first_columns.resize(ND);
    for (uint32_t d = 0; d < ND; ++d) {
        p.down_columns_per_core[d] = base_p + (d < extra ? 1 : 0);
    }
    for (uint32_t d = 0, c0 = 0; d < ND; ++d) {
        p.down_first_columns[d] = c0;
        c0 += p.down_columns_per_core[d];
    }
    const uint32_t pcd = *std::max_element(p.down_columns_per_core.begin(), p.down_columns_per_core.end());
    TT_FATAL(
        pcd <= kMaxDownColumns &&
            *std::min_element(p.down_columns_per_core.begin(), p.down_columns_per_core.end()) >= 1,
        "flat_routed_expert: down columns");
    const uint32_t x_bytes = p.row_tiles_per_sub_block * kKBlk * p.x_tile_bytes;
    p.down_h_buffer_tiles = p.intermediate_tiles * p.row_tiles_per_sub_block;  // one down h buffer: a sub-block
    const uint32_t out_tiles = p.row_tiles_per_sub_block * pcd;

    // gate/up cores per weight slot (every gate/up core reads its own blocks on NOC0): each slot's cores by the NOC0
    // hops from its bank's anchor (the bank's optimal worker core, next to its endpoint) to the core, the direction its
    // reads' responses travel (exact on this chip: harvesting- and routing-aware); all pairs (slot, core) taken nearest
    // first rather than round-robin nearest (which left the last slots 15-21 hops)
    std::vector<std::vector<uint32_t>> per_slot(n_slots);
    std::vector<bool> placed(gu_all.size(), false);
    {
        const uint32_t n_cores = gu_all.size();
        const auto hops = reference_answers(
            mesh_device,
            n_slots * n_cores,
            [&mesh_device, &opt, &gu_all, n_slots, n_cores](const tt::tt_metal::distributed::MeshCoordinate& coord) {
                std::vector<uint32_t> out;
                out.reserve(n_slots * n_cores);
                for (uint32_t r = 0; r < n_slots; ++r) {
                    for (uint32_t ci = 0; ci < n_cores; ++ci) {
                        out.push_back(tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                            &mesh_device, coord, opt.at(r), gu_all[ci], tt::tt_metal::NOC::NOC_0));
                    }
                }
                return out;
            });
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;  // (hops, slot, core)
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t ci = 0; ci < n_cores; ++ci) {
                pairs.emplace_back(hops.at(r * n_cores + ci), r, ci);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, r, ci] : pairs) {
            if (!placed[ci] && per_slot[r].size() < p.gate_up_cores_per_weight_slot) {
                per_slot[r].push_back(ci);
                placed[ci] = true;
            }
        }
        // Then min-max: every core waits for the whole expert and each bank serves 1/banks of it, so the cost to cut is
        // the highest mean reader distance of a slot (bank) - and nearest-first leaves the last slot the far cores no
        // other slot took. Repeatedly: take the worst slot, find the swap of one of its cores with a core of another
        // slot that most lowers the higher of the two slots' means below the worst's; stop when there is none (or after
        // kMaxSlotSwaps swaps). Swaps keep every slot's core count, so only which core reads which slot changes, not
        // the weights' layout.
        auto core_hops = [&](uint32_t r, uint32_t ci) { return hops.at(r * n_cores + ci); };  // (slot r, core ci)
        auto slot_hops = [&](uint32_t r) {  // (total hops of slot r's cores)
            uint32_t s = 0;
            for (uint32_t ci : per_slot[r]) {
                s += core_hops(r, ci);
            }
            return s;
        };
        for (uint32_t it = 0; it < kMaxSlotSwaps; ++it) {
            uint32_t worst = 0;
            double worst_mean = -1;
            for (uint32_t r = 0; r < n_slots; ++r) {
                const double m = per_slot[r].empty() ? 0.0 : double(slot_hops(r)) / per_slot[r].size();
                if (m > worst_mean) {
                    worst_mean = m;
                    worst = r;
                }
            }
            double best = worst_mean;
            int swap_i = -1, swap_slot = -1, swap_j = -1;  // (worst slot's i-th core <-> swap_slot's j-th)
            std::vector<uint32_t> totals(n_slots);         // (each slot's total hops, once an iteration)
            for (uint32_t r = 0; r < n_slots; ++r) {
                totals[r] = slot_hops(r);
            }
            const uint32_t worst_total = totals[worst];
            for (uint32_t i = 0; i < per_slot[worst].size(); ++i) {
                const uint32_t a = per_slot[worst][i];
                for (uint32_t s = 0; s < n_slots; ++s) {
                    if (s == worst) {
                        continue;
                    }
                    const uint32_t other_total = totals[s];
                    for (uint32_t j = 0; j < per_slot[s].size(); ++j) {
                        const uint32_t b = per_slot[s][j];
                        const double mean_worst =
                            double(worst_total - core_hops(worst, a) + core_hops(worst, b)) / per_slot[worst].size();
                        const double mean_other =
                            double(other_total - core_hops(s, b) + core_hops(s, a)) / per_slot[s].size();
                        if (std::max(mean_worst, mean_other) + kMeanTolerance < best) {
                            best = std::max(mean_worst, mean_other);
                            swap_i = i;
                            swap_slot = s;
                            swap_j = j;
                        }
                    }
                }
            }
            if (swap_i < 0) {
                break;
            }
            std::swap(per_slot[worst][swap_i], per_slot[swap_slot][swap_j]);
        }
    }
    for (uint32_t r = 0; r < n_slots; ++r) {
        for (uint32_t ci : per_slot[r]) {
            p.gate_up_cores.push_back(gu_all[ci]);
        }
    }
    for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
        if (!placed[ci]) {
            p.idle_gate_up_cores.push_back(gu_all[ci]);
        }
    }

    // ---- arena (per-role layout, 2 KB aligned) ----
    p.x_ring_offset = al(p.gate_up_weight_ring_blocks * p.weight_block_tiles * p.weight_tile_bytes);
    p.h_local_offset =
        p.x_ring_offset + al(p.x_ring_blocks * x_bytes);  // gate/up: weight ring, x ring, then h_local and the pack CB
    // the down weight ring's tiles (the largest core's) at `experts` experts
    auto down_ring_tiles = [&](float experts) {
        uint32_t tiles = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            const uint32_t kd =
                FlatRoutedExpertPlan::down_k_block_tiles(p.down_columns_per_core[d], p.intermediate_tiles);
            const uint32_t k_blocks = p.intermediate_tiles / kd;  // (kd divides the intermediate tiles)
            tiles = std::max(tiles, pyround(experts * k_blocks) * kd * p.down_columns_per_core[d]);
        }
        return tiles;
    };
    const uint32_t out_bytes = al(2 * out_tiles * kBfp8TileBytes);
    // where the ring does not fit beside two h buffers (I 6144 at H 6144), a smaller one, down to one
    // expert (the next expert's blocks then land as the current's last sub-block frees them)
    for (float experts : kDownRingExpertsFallback) {
        if (experts >= p.down_weight_ring_experts ||
            al(down_ring_tiles(p.down_weight_ring_experts) * p.weight_tile_bytes) +
                    al(2 * p.down_h_buffer_tiles * p.h_tile_bytes) + al(pcd * kBf16TileBytes) + kDownOutMarginBytes <=
                budget) {
            continue;
        }
        p.down_weight_ring_experts = experts;
    }
    p.down_h_offset = al(down_ring_tiles(p.down_weight_ring_experts) * p.weight_tile_bytes);
    const uint32_t three_h_bytes =
        p.down_h_offset + al(3 * p.down_h_buffer_tiles * p.h_tile_bytes) + out_bytes + kDownOutMarginBytes;
    p.down_h_buffers = hbuf_max >= 3 && three_h_bytes <= budget ? 3 : 2;
    p.down_output_offset = p.down_h_offset + al(p.down_h_buffers * p.down_h_buffer_tiles * p.h_tile_bytes);
    const uint32_t dn_bytes = std::min(p.down_output_offset + out_bytes + kDownOutMarginBytes, budget);
    TT_FATAL(
        p.down_output_offset + al(pcd * kBf16TileBytes) + kDownOutMarginBytes <= budget,
        "flat_routed_expert: down core arena does not fit");
    // gate/up: h_local (CB 3: hbuf x MT x hpc h tiles) and the pack CB (16: one bf16 tile) after the x ring
    p.pack_cb_offset =
        p.h_local_offset + al(p.down_h_buffers * p.row_tiles_per_sub_block * p.h_tiles_per_core * p.h_tile_bytes);
    const uint32_t gu_bytes = p.pack_cb_offset + al(kBf16TileBytes);
    // (CBs 6 / 7, as the program factory sizes them: schedule_page_bytes, 4 x schedule_scratch_bytes)
    p.schedule_page_bytes = flat_schedule_page_bytes(p.experts_per_chip);
    p.dynamic_counts_bytes = 4 * flat_schedule_scratch_bytes(
                                     p.global_experts,
                                     p.experts_per_chip,
                                     tt::tt_metal::experimental::get_device_properties(mesh_device).dram_alignment());
    p.static_l1_bytes = 0;  // (every CB is in the arena)
    TT_FATAL(gu_bytes <= budget, "flat_routed_expert: gate/up core arena does not fit");
    for (uint32_t t : kSuperBlockTiles) {
        if (p.hidden_tiles % t == 0 && t % kKBlk == 0) {
            p.super_block_tiles = t;
            break;
        }
    }
    p.row_segment_bytes = p.super_block_tiles * TILE_WIDTH * kBf16Bytes;
    p.super_blocks = p.hidden_tiles / p.super_block_tiles;
    p.super_block_offset = al(kRmChunks * TILE_HEIGHT * p.row_segment_bytes);
    p.relay_landing_offset =
        p.super_block_offset + al(kSbSlots * p.row_tiles_per_sub_block * p.super_block_tiles * p.x_tile_bytes);
    // x read once by the 4 symmetric direct feeders: two rectangles full of gate/up cores on the snakes. Each feeder
    // reads and tilizes one quarter of x (global_sb % 4 == feeder_index) and injects every super-block directly
    // into both snake heads' x rings on NOC 0.
    for (uint32_t k = 0; k < 2; ++k) {
        const auto [x0, x1, y0, y1] = p.gate_up_rectangles[k];
        uint32_t n = 0;
        for (const auto& c : p.gate_up_cores) {
            n += p.rectangle_of(c) == k;
        }
        TT_FATAL(
            n == (x1 - x0 + 1) * (y1 - y0 + 1),
            "flat_routed_expert: gate/up rectangle {} is not full ({} of {} cores): the x snakes need full rectangles",
            k,
            n,
            (x1 - x0 + 1) * (y1 - y0 + 1));
    }
    const uint32_t relay_bytes = p.relay_landing_offset;
    TT_FATAL(relay_bytes <= budget, "flat_routed_expert: relay arena does not fit");
    // CBs 6 / 7 at one offset on every arena core, past every role's bytes (in arena_tiles: the caller's fit to the
    // budget counts them)
    p.schedule_page_offset = al(std::max({gu_bytes, dn_bytes, relay_bytes}));
    p.dynamic_counts_offset = p.schedule_page_offset + al(p.schedule_page_bytes);
    p.arena_tiles = (p.dynamic_counts_offset + al(p.dynamic_counts_bytes) + kArenaUnitBytes - 1) / kArenaUnitBytes;
    p.gate_up_arena_bytes = gu_bytes;
    p.down_arena_bytes = dn_bytes;
    p.relay_arena_bytes = relay_bytes;
    p.gate_up_weight_region_bytes = p.experts_per_chip * p.gate_up_k_blocks * p.column_groups_per_weight_slot *
                                    p.weight_block_tiles * p.weight_tile_bytes;
    // The down cores' bank patterns (the layout: FlatRoutedExpertPlan::down_bank_pattern). Each core reads from the
    // bank(s) nearest it rather than rotating over all banks, aiming at an even column load a bank (a target of
    // columns x entries a bank). Over the (hops, bank, core) pairs, nearest first:
    //   1. a whole core (all its entries) to a bank, at most ND / banks cores a bank, while the bank is under target;
    //   2. the cores left: their next entries to the bank while it is under target;
    //   3. entries still left (uneven column counts): to the bank furthest below its target, which may then pass it.
    {
        const uint32_t banks = p.dram_banks;
        TT_FATAL(
            banks >= 1 && banks <= 32 / kBankPatternEntryBits && banks == nbanks,
            "flat_routed_expert: down bank patterns need 1-8 banks, the same as the device's (dram_banks {}, device "
            "{})",
            banks,
            nbanks);
        std::vector<std::vector<uint32_t>> pat(ND, std::vector<uint32_t>(banks, 0));
        uint32_t total = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            total += p.down_columns_per_core[d] * banks;
        }
        const auto capb = even_caps(total);
        const uint32_t whole = ND / banks;
        std::vector<uint32_t> load(banks, 0), next(ND, 0), cores_in(banks, 0);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;
        for (uint32_t b = 0; b < banks; ++b) {
            for (uint32_t d = 0; d < ND; ++d) {
                pairs.emplace_back(bank_hops(b, p.down_cores[d]), b, d);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, b, d] : pairs) {
            const uint32_t w = p.down_columns_per_core[d] * banks;
            if (next[d] == 0 && cores_in[b] < whole && load[b] + w <= capb[b]) {
                std::fill(pat[d].begin(), pat[d].end(), b);
                next[d] = banks;
                load[b] += w;
                ++cores_in[b];
            }
        }
        for (const auto& [h, b, d] : pairs) {
            const uint32_t w = p.down_columns_per_core[d];
            while (next[d] < banks && load[b] + w <= capb[b]) {
                pat[d][next[d]++] = b;
                load[b] += w;
            }
        }
        for (uint32_t d = 0; d < ND; ++d) {
            while (next[d] < banks) {
                uint32_t b = 0;  // (the bank furthest under its cap)
                for (uint32_t bb = 1; bb < banks; ++bb) {
                    if (int(capb[bb]) - int(load[bb]) > int(capb[b]) - int(load[b])) {
                        b = bb;
                    }
                }
                pat[d][next[d]++] = b;
                load[b] += p.down_columns_per_core[d];
            }
        }
        // Region bases: a core naming bank b in c entries takes c consecutive regions in b, from one base for all of
        // its banks (the first region free in every one of them). One-bank cores go first, filling each bank from
        // region 0; a split core can leave a gap in its less-used bank.
        p.down_bank_pattern.assign(ND, 0);
        p.down_weight_region_base.assign(ND, 0);
        uint32_t region_tiles = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(
                               p.down_columns_per_core[d], p.intermediate_tiles),
                           nb = p.experts_per_chip * (p.intermediate_tiles / kd);
            region_tiles = std::max(region_tiles, (nb + banks - 1) / banks * kd * p.down_columns_per_core[d]);
            uint32_t v = 0;
            for (uint32_t j = 0; j < banks; ++j) {
                v |= pat[d][j] << (kBankPatternEntryBits * j);
            }
            p.down_bank_pattern[d] = v;
        }
        std::vector<uint32_t> fill(banks, 0), order(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            order[d] = d;
        }
        auto banks_of = [&](uint32_t d) { return std::set<uint32_t>(pat[d].begin(), pat[d].end()).size(); };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return banks_of(a) < banks_of(b); });
        for (const uint32_t d : order) {
            std::map<uint32_t, uint32_t> count;  // positions a bank
            for (const uint32_t b : pat[d]) {
                ++count[b];
            }
            uint32_t u = 0;
            for (const auto& [b, c] : count) {
                u = std::max(u, fill[b]);
            }
            for (const auto& [b, c] : count) {
                fill[b] = std::max(fill[b], u + c);
            }
            p.down_weight_region_base[d] = u;
            p.down_weight_regions_per_bank =
                std::max(p.down_weight_regions_per_bank, *std::max_element(fill.begin(), fill.end()));
        }
        p.down_weight_region_bytes = region_tiles * p.weight_tile_bytes;
    }
    p.coordinator_cores.push_back(p.down_cores[0]);

    // ---- down chains: D_CH chains through the down cores ----
    {
        std::vector<uint32_t> ids(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            ids[d] = d;
        }
        // (hops on the chip's NoC torus: the device's whole NoC grid)
        for (const auto& seg : chains(ids, p.down_cores, phys, p.down_chains, 1, device->grid_size())) {
            p.down_chain_heads.push_back(seg.front());
            for (size_t i = 0; i + 1 < seg.size(); ++i) {
                p.down_chain_successor[seg[i]] = seg[i + 1];
                p.down_chain_predecessor[seg[i + 1]] = seg[i];
            }
        }
    }
    return p;
    }
}
}  // namespace plan_detail

FlatRoutedExpertPlan make_flat_routed_expert_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const FlatRoutedExpertConfig& cfg) {
    // The arena's budget a core: the allocator's L1 bank, or less (layout.arena_bytes: the MoE block's combine arena).
    // The plan fits it keeping the 128-row sub-blocks first - 3 down-core h buffers, then 2 - and only then halves the
    // sub-block rows (GLM-5.3 at Galaxy loads, flat us uniform / hot: 128 rows + 2 h buffers 531.5 / 540.2, 64 rows + 3
    // 532.0 / 563.2 - and 128 rows + 3 do not fit the block's arena at 8x4 chunk 5120)
    const uint32_t bank = static_cast<uint32_t>(mesh_device.allocator()->get_bank_size(tt::tt_metal::BufferType::L1));
    const int32_t want = cfg.layout.arena_bytes;
    const uint32_t budget = want > 0 ? std::min<uint32_t>(bank, static_cast<uint32_t>(want)) : bank;
    std::string tried;
    for (uint32_t mt = MT_MAX; mt >= 1; mt /= 2) {
        for (uint32_t hbuf : {3u, 2u}) {
            try {
                auto p = make_plan(mesh_device, cfg, budget, mt, hbuf);
                if (p.arena_tiles * kArenaUnitBytes <= budget) {
                    return p;
                }
                tried += fmt::format(
                    "{}{} rows {} h buffers: {} B",
                    tried.empty() ? "" : "; ",
                    p.row_tiles_per_sub_block * TILE_HEIGHT,
                    p.down_h_buffers,
                    p.arena_tiles * kArenaUnitBytes);
                // (fewer rows than mt: the rows a sub-block were already at their least)
                mt = std::min(mt, p.row_tiles_per_sub_block);
            } catch (const std::exception& e) {
                tried += fmt::format(
                    "{}{} rows {} h buffers: {}",
                    tried.empty() ? "" : "; ",
                    mt * TILE_HEIGHT,
                    hbuf,
                    std::string(e.what()).substr(0, 160));
            }
        }
    }
    TT_THROW("flat_routed_expert: no plan fits the arena's {} B a core ({})", budget, tried);
}
std::shared_ptr<const FlatRoutedExpertPlan> flat_routed_expert_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const FlatRoutedExpertConfig& c) {
    // (the plan ignores the program-only fields: activation, y formats, fidelity, the combine overlap)
    using Key = std::
        tuple<int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, uint32_t, std::vector<uint32_t>>;
    static std::mutex mu;
    static std::map<Key, std::shared_ptr<const FlatRoutedExpertPlan>> cache;
    const Key key{
        mesh_device.id(),
        static_cast<uint32_t>(mesh_device.shape().mesh_size()),
        c.hidden,
        c.intermediate,
        c.experts_per_chip,
        c.num_global_experts,
        c.max_tokens,
        c.weights_bf8,
        c.pin,
        c.layout.key()};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it == cache.end()) {
        auto plan = std::make_shared<const FlatRoutedExpertPlan>(make_flat_routed_expert_plan(mesh_device, c));
        log_debug(
            tt::LogOp,
            "flat_routed_expert plan ({}): gate/up row passes {} sub-block rows {}",
            c.layout.str(),
            plan->gate_up_row_passes,
            plan->row_tiles_per_sub_block * TILE_HEIGHT);
        it = cache.emplace(key, std::move(plan)).first;
    }
    return it->second;
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
