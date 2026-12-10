// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <set>
#include <string>
#include <tuple>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

// The program's knobs, each defined once here.
// A band read, at most (whole sticks; one NoC packet).
constexpr i64 kPadgridReadBytes = 8192;
// The writer harts: one a NEO.
constexpr i64 kPadgridWriters = kCompute;
// The weight reader's id sorts before the band reader's, so that it takes the first data-movement hart.
constexpr const char* kPadgridWeightReader = "a_weight_reader";
// The streamed head-first wave's landing words, one a share.
constexpr i64 kPadHeadMaxShares = 9;
// The head-first wave's bias read by its rows: the weights of a page's issue, a tile's stream and the multicast's
// fixed cost.
constexpr i64 kHeadBiasIssue = 49;
constexpr i64 kHeadBiasStream = 25;
constexpr i64 kHeadBiasFixed = 400;
// Regime COL: the part's DRAM banks, the injectors' paced asks to DRAM, the band reader's hold at a head injector
// and the band's flag.
constexpr i64 kColDramBanks = 2;
constexpr i64 kColHeadGroups = 2;
constexpr i64 kColPaceFirst = 300;
constexpr i64 kColPace = 380;
constexpr i64 kColBandHold = 192;
constexpr const char* kColBandSemaphore = "col_b";

i64 pad_ceil_div(i64 a, i64 b) { return (a + b - 1) / b; }

using PadLink = std::tuple<i64, i64, i64, i64>;
using PadXY = std::pair<i64, i64>;

// The directed NoC links the bytes of a read travel from core `src` to its reader `dst`: along the source's row to the
// reader's column, then along that column.
std::vector<PadLink> band_route(const PadXY& src, const PadXY& dst) {
    const auto [sx, sy] = src;
    const auto [dx, dy] = dst;
    std::vector<PadLink> links;
    i64 step = dx > sx ? 1 : -1;
    for (i64 x = sx; step > 0 ? x < dx : x > dx; x += step) {
        links.emplace_back(0, sy, x, step);
    }
    step = dy > sy ? 1 : -1;
    for (i64 y = sy; step > 0 ? y < dy : y > dy; y += step) {
        links.emplace_back(1, dx, y, step);
    }
    return links;
}

// The slot of each cluster, cluster (m, n) at index n * g_m + m, an index into `slots`: every N group keeps its own
// slots, its M groups dealt to them by the least (heaviest link's bytes, sum of squared link bytes) of the bands'
// staging over swaps of two M groups of one N group, first improvement, from the op's order, until no swap improves.
std::vector<i64> band_placement(const Plan& plan, const std::vector<PadXY>& slots) {
    const i64 g_m = plan.g_m;
    const i64 g_n = plan.g_n;
    std::vector<std::map<PadXY, i64>> sources;
    bool any = false;
    for (i64 m = 0; m < g_m; ++m) {
        sources.push_back(plan.band_sources(m));
        any = any || !sources.back().empty();
    }
    std::vector<i64> order(static_cast<std::size_t>(g_m * g_n));
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<i64>(i);
    }
    if (!any) {
        return order;
    }
    std::map<std::pair<i64, i64>, std::map<PadLink, i64>> routes;
    auto route = [&](i64 m, i64 index) -> const std::map<PadLink, i64>& {
        const auto key = std::make_pair(m, index);
        auto it = routes.find(key);
        if (it == routes.end()) {
            std::map<PadLink, i64> links;
            for (const auto& [src, size] : sources[m]) {
                for (const auto& link : band_route(src, slots[index])) {
                    links[link] += size;
                }
            }
            it = routes.emplace(key, std::move(links)).first;
        }
        return it->second;
    };
    std::map<PadLink, i64> load;
    auto move = [&](i64 m, i64 index, i64 sign) {
        for (const auto& [link, size] : route(m, index)) {
            load[link] += sign * size;
        }
    };
    for (i64 n = 0; n < g_n; ++n) {
        for (i64 m = 0; m < g_m; ++m) {
            move(m, order[n * g_m + m], 1);
        }
    }
    auto cost = [&]() {
        i64 most = 0;
        __int128 squares = 0;
        for (const auto& [link, bytes] : load) {
            most = std::max(most, bytes);
            squares += static_cast<__int128>(bytes) * bytes;
        }
        return std::make_pair(most, squares);
    };
    auto best = cost();
    bool improved = true;
    while (improved) {
        improved = false;
        for (i64 n = 0; n < g_n; ++n) {
            for (i64 a = 0; a < g_m; ++a) {
                for (i64 b = a + 1; b < g_m; ++b) {
                    const i64 i = n * g_m + a;
                    const i64 j = n * g_m + b;
                    move(a, order[i], -1);
                    move(b, order[j], -1);
                    std::swap(order[i], order[j]);
                    move(a, order[i], 1);
                    move(b, order[j], 1);
                    const auto now = cost();
                    if (now < best) {
                        best = now;
                        improved = true;
                    } else {
                        move(a, order[i], -1);
                        move(b, order[j], -1);
                        std::swap(order[i], order[j]);
                        move(a, order[i], 1);
                        move(b, order[j], 1);
                    }
                }
            }
        }
    }
    return order;
}

// [first, last + 1) of the output rows M group m computes (the real positions of its padded tile-rows).
std::pair<i64, i64> group_out_rows(const Plan& plan, i64 m) {
    const Geometry& g = plan.geo;
    const auto [first, rows] = plan.group_span(m);
    std::optional<i64> lo, hi;
    for (i64 p = first; p < first + rows; ++p) {
        const i64 n = p * kTile / plan.img_out();
        for (i64 r = 0; r < kTile; ++r) {
            const i64 q = p * kTile - n * plan.img_out() + r;
            const i64 row = q / plan.wp;
            const i64 j = q % plan.wp;
            if (j < g.w_out) {
                const i64 o = n * g.h_out * g.w_out + row * g.w_out + j;
                lo = lo ? std::min(*lo, o) : o;
                hi = hi ? std::max(*hi, o + 1) : o + 1;
            }
        }
    }
    return {lo.value_or(0), hi.value_or(0)};
}

// The image row of M group m's band at which cluster (m, n)'s band reader starts its walk.
i64 band_turn_of(const Plan& plan, i64 m, i64 n) {
    return n * static_cast<i64>(plan.real_runs_of(m).size()) / plan.g_n;
}

}  // namespace

bool head_bias_rows(const Plan& plan) {
    const i64 first = plan.head_rows().front() * plan.head_unit();
    return plan.n_b() * (kHeadBiasIssue + kHeadBiasStream) + kHeadBiasFixed > first * kHeadBiasIssue;
}

CoreValues head_wave_args(const Plan& plan, const CoreValues& values, bool has_bias) {
    CoreValues out;
    for (const auto& name : kHeadWaveArgs) {
        out[name];
    }
    const i64 unit = plan.head_unit();  // the slots of a share's row
    const std::vector<i64> rows = plan.head_rows();
    auto rows_before = [&](i64 count) {
        i64 sum = 0;
        for (i64 i = 0; i < count; ++i) {
            sum += rows[i];
        }
        return sum;
    };
    for (const auto& [core, begin_value] : values.at("wmc_share_begin")) {
        const bool inj = begin_value < values.at("wmc_share_end").at(core);
        const i64 rank = values.at("wmc_rank").at(core);
        const i64 count = values.at("wmc_num_inj").at(core);
        TT_FATAL(count == static_cast<i64>(rows.size()), "conv2d codegen: {} injectors, {} shares", count, rows.size());
        const i64 begin = inj ? rows_before(rank) * unit : 0;
        const i64 end = inj ? rows_before(rank + 1) * unit : 0;
        const i64 rects = values.at("wmc_num_rects").at(core);
        TT_FATAL(end < 1024 && count <= 32 && rects <= kWmcMaxRects, "conv2d codegen: a head-first wave out of range");
        const i64 first_turn = inj && rank < static_cast<i64>(values.at("wmc_dram_readers").at(core)) ? 1 : 0;
        const i64 bias = has_bias && values.at("wmc_bias_inj").at(core) ? 1 : 0;
        const i64 last = inj && rank == count - 1 ? 1 : 0;
        out["wmc_head"][core] = static_cast<std::uint32_t>(
            begin | end << 10 | first_turn << 20 | bias << 21 | (inj ? rank : 0) << 22 | last << 27);
        for (i64 r = 0; r < kWmcMaxRects; ++r) {
            const std::string prefix = "wmc_r" + std::to_string(r) + "_";
            const i64 sx = values.at(prefix + "sx").at(core);
            const i64 sy = values.at(prefix + "sy").at(core);
            const i64 ex = values.at(prefix + "ex").at(core);
            const i64 ey = values.at(prefix + "ey").at(core);
            const i64 dests = values.at(prefix + "dests").at(core);
            TT_FATAL(std::max({sx, sy, ex, ey, dests}) < 64, "conv2d codegen: a wave rectangle out of range");
            out["wmc_rc" + std::to_string(r)][core] =
                static_cast<std::uint32_t>(sx | sy << 6 | ex << 12 | ey << 18 | dests << 24);
        }
    }
    return out;
}

namespace {

// The wait, in units of 64 cycles, of COL injector `me`'s band reader before its first request.
i64 col_band_hold(i64 me) { return me < kColHeadGroups ? std::min<i64>(15, kColBandHold / 64) : 0; }

i64 wave_rects_of(
    const Plan& plan, tt::tt_metal::distributed::MeshDevice& device, const std::vector<CoreCoord>& slots) {
    if (!plan.wmc()) {
        return 1;
    }
    const auto grid = device.compute_with_storage_grid_size();
    const CoreValues values = wmc_runtime_args(plan, device, slots, static_cast<i64>(grid.x), {});
    i64 most = 0;
    for (const auto& [core, rects] : values.at("wmc_num_rects")) {
        most = std::max<i64>(most, rects);
    }
    return most;
}

}  // namespace

std::vector<CoreCoord> padgrid_slots(const Plan& plan, const CoreCoord& grid) {
    const i64 width = static_cast<i64>(grid.x) / plan.g_n;
    const bool blocks = width && plan.g_m % width == 0 && plan.g_m / width <= static_cast<i64>(grid.y);
    if (blocks && compact_placement(plan, grid)) {
        std::vector<CoreCoord> slots;
        for (i64 n = 0; n < plan.g_n; ++n) {
            for (i64 m = 0; m < plan.g_m; ++m) {
                slots.emplace_back(n * width + m % width, m / width);
            }
        }
        return slots;
    }
    return plan_cores(plan, grid);
}

std::vector<CoreCoord> padgrid_cores(const Plan& plan, const CoreCoord& grid) {
    const std::vector<CoreCoord> slots = padgrid_slots(plan, grid);
    // Only where the output's shards follow the clusters: with the shards row-major, a cluster moved for its band
    // moves away from the shards it stores into.
    if (!holders_of(plan, slots)) {
        return slots;
    }
    std::vector<PadXY> at;
    for (const auto& c : slots) {
        at.emplace_back(c.x, c.y);
    }
    std::vector<CoreCoord> cores;
    for (const i64 i : band_placement(plan, at)) {
        cores.push_back(slots[i]);
    }
    return cores;
}

std::optional<std::vector<CoreCoord>> holders_of(const Plan& plan, const std::vector<CoreCoord>& cores) {
    std::vector<std::pair<i64, i64>> rows;
    for (i64 m = 0; m < plan.g_m; ++m) {
        rows.push_back(group_out_rows(plan, m));
    }
    std::set<CoreCoord> used;
    std::vector<CoreCoord> out;
    const i64 shard_rows = plan.out_shard_rows();
    for (i64 h = 0; h < plan.out_shards(); ++h) {
        const i64 lo = h * shard_rows;
        const i64 hi = (h + 1) * shard_rows;
        std::vector<i64> overlap;
        std::vector<i64> by_overlap;
        for (i64 m = 0; m < plan.g_m; ++m) {
            overlap.push_back(std::max<i64>(0, std::min(hi, rows[m].second) - std::max(lo, rows[m].first)));
            by_overlap.push_back(m);
        }
        std::stable_sort(by_overlap.begin(), by_overlap.end(), [&](i64 a, i64 b) { return -overlap[a] < -overlap[b]; });
        std::optional<CoreCoord> free;
        for (const i64 m : by_overlap) {
            if (!overlap[m]) {
                continue;
            }
            for (i64 n = 0; n < plan.g_n && !free; ++n) {
                const CoreCoord& c = cores[n * plan.g_m + m];
                if (!used.count(c)) {
                    free = c;
                }
            }
            if (free) {
                break;
            }
        }
        if (!free) {
            return std::nullopt;
        }
        used.insert(*free);
        out.push_back(*free);
    }
    return out;
}

tt::tt_metal::MemoryConfig padgrid_output_memory_config(const Plan& plan, const CoreCoord& grid) {
    const std::array<uint32_t, 2> shape = {
        static_cast<uint32_t>(plan.out_shard_rows()), static_cast<uint32_t>(plan.geo.n_t() * kTile)};
    const auto held = holders_of(plan, padgrid_cores(plan, grid));
    if (held) {
        std::vector<tt::tt_metal::CoreRange> ranges;
        for (const auto& c : *held) {
            ranges.emplace_back(c, c);
        }
        const tt::tt_metal::ShardSpec shard(
            tt::tt_metal::CoreRangeSet(ranges), shape, tt::tt_metal::ShardOrientation::ROW_MAJOR);
        return tt::tt_metal::MemoryConfig{
            tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
    }
    const auto shard_set = tt::tt_metal::num_cores_to_corerangeset(plan.out_shards(), grid, true);
    auto cores = tt::tt_metal::corerange_to_cores(shard_set, std::nullopt, true);
    cores.resize(std::min<std::size_t>(cores.size(), static_cast<std::size_t>(plan.out_shards())));
    const tt::tt_metal::ShardSpec shard(cores_to_set(cores), shape, tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

i64 row_pieces(const Plan& plan) {
    const Geometry& g = plan.geo;
    i64 most = 1;
    for (i64 p = 0; p < plan.m_pad_t(); ++p) {
        const i64 n = p * kTile / plan.img_out();
        const i64 q0 = p * kTile - n * plan.img_out();
        i64 r = 0;
        i64 count = 0;
        while (r < kTile) {
            const i64 row = (q0 + r) / plan.wp;
            const i64 j = (q0 + r) % plan.wp;
            if (j >= g.w_out) {
                r += plan.wp - j;
                continue;
            }
            i64 length = std::min(g.w_out - j, kTile - r);
            i64 o = n * g.h_out * g.w_out + row * g.w_out + j;
            while (length) {
                const i64 piece = std::min({length, 16 - r % 16, 16 - o % 16});
                ++count;
                r += piece;
                o += piece;
                length -= piece;
            }
        }
        most = std::max(most, count);
    }
    return most;
}

bool padgrid_head_wave(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device) {
    const auto grid = device.compute_with_storage_grid_size();
    return plan.head_wave(wave_rects_of(plan, device, padgrid_slots(plan, grid)));
}

bool col_regime(const Plan& plan, bool head, const ColCall& call) {
    const Geometry& geo = plan.geo;
    if (!plan.stair || !head || plan.group_rows_pad != 7 || plan.wp != 16 || geo.kh != 3) {
        return false;
    }
    if (geo.sh != 1 || geo.sw != 1 || geo.dh != 1 || geo.dw != 1) {
        return false;
    }
    if (plan.n_b() != plan.C() || plan.group_tile_rows() != 7 || plan.img_out() != 7 * kTile) {
        return false;
    }
    if (!(plan.stair_len() == 7 && plan.stair_passes() == 1) || plan.m_pad_t() != plan.g_m * 7) {
        return false;
    }
    if (geo.k_t() != geo.taps() * geo.c_in_t() || geo.k_t() != 72) {
        return false;
    }
    if (plan.n_b() % kColDramBanks || geo.n_t() % kColDramBanks) {
        return false;
    }
    const bool row_reads = geo.in_shard_rows % geo.w == 0 && geo.w * geo.stick_bytes() <= kPadgridReadBytes &&
                           (geo.h * geo.w) % geo.in_shard_rows == 0;
    if (!row_reads) {
        return false;
    }
    for (i64 m = 0; m < plan.g_m; ++m) {
        if (plan.band_of(m).first != m * plan.hp() * plan.wp) {
            return false;
        }
    }
    if (plan.g_m != geo.n || plan.n_b() > geo.c_in_t()) {
        return false;
    }
    return call.fidelity == tt::tt_metal::MathFidelity::LoFi && !call.fp32_dest_acc_en && call.has_bias &&
           call.row_major;
}

std::optional<ColWave> col_wave_args(
    const Plan& plan, tt::tt_metal::distributed::MeshDevice& device, const std::vector<CoreCoord>& cores) {
    ColWave wave;
    for (i64 n = 0; n < plan.g_n; ++n) {
        const std::vector<CoreCoord> group(cores.begin() + n * plan.g_m, cores.begin() + (n + 1) * plan.g_m);
        i64 x0 = group.front().x, x1 = group.front().x, y0 = group.front().y, y1 = group.front().y;
        std::set<CoreCoord> distinct;
        for (const auto& c : group) {
            x0 = std::min<i64>(x0, c.x);
            x1 = std::max<i64>(x1, c.x);
            y0 = std::min<i64>(y0, c.y);
            y1 = std::max<i64>(y1, c.y);
            distinct.insert(c);
        }
        if (static_cast<i64>(distinct.size()) != (x1 - x0 + 1) * (y1 - y0 + 1) || group.size() < 2) {
            return std::nullopt;
        }
        auto reach = [&](const CoreCoord& c) {
            const i64 x = c.x;
            const i64 y = c.y;
            return std::max(std::abs(x - x0), std::abs(x - x1)) + std::max(std::abs(y - y0), std::abs(y - y1));
        };
        std::vector<CoreCoord> order = group;
        std::stable_sort(order.begin(), order.end(), [&](const CoreCoord& a, const CoreCoord& b) {
            return std::make_tuple(reach(a), a.y, a.x) < std::make_tuple(reach(b), b.y, b.x);
        });
        const CoreCoord lo = device.worker_core_from_logical_core(CoreCoord(x0, y0));
        const CoreCoord hi = device.worker_core_from_logical_core(CoreCoord(x1, y1));
        if (std::max({lo.x, lo.y, hi.x, hi.y}) >= 32 || n * plan.n_b() >= 1024) {
            return std::nullopt;
        }
        if (static_cast<i64>(hi.x) - static_cast<i64>(lo.x) != x1 - x0 ||
            static_cast<i64>(hi.y) - static_cast<i64>(lo.y) != y1 - y0) {
            return std::nullopt;
        }
        for (const auto& c : group) {
            wave.root[c] = static_cast<std::uint32_t>(
                n * plan.n_b() | static_cast<i64>(lo.x) << 11 | static_cast<i64>(lo.y) << 16 |
                static_cast<i64>(hi.x) << 21 | static_cast<i64>(hi.y) << 26);
            const auto it =
                std::find_if(order.begin(), order.end(), [&](const CoreCoord& o) { return o.x == c.x && o.y == c.y; });
            wave.me[c] = static_cast<std::uint32_t>(it - order.begin());
        }
    }
    return wave;
}

bool padgrid_col(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device, const ColCall& call) {
    if (!col_regime(plan, padgrid_head_wave(plan, device), call)) {
        return false;
    }
    return col_wave_args(plan, device, padgrid_cores(plan, device.compute_with_storage_grid_size())).has_value();
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::DataflowBufferSpec;
using tt::tt_metal::DataMovementHardwareConfig;
using tt::tt_metal::DFBSpecName;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::SemaphoreSpec;
using tt::tt_metal::SemaphoreSpecName;
using tt::tt_metal::TensorParamName;

constexpr const char* kPadgridKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";

// The op's wave semaphores and arguments (as kWmc* in conv2d_codegen_program_factory.cpp).
const std::vector<std::string> kPadWmcSemaphores = {
    "wmc_ready", "wmc_landed", "wmc_tok0", "wmc_tok1", "wmc_tok2", "wmc_val"};
const std::vector<std::string> kPadWmcDchainSemaphores = {"wmc_dgo"};
const std::vector<std::string> kPadWmcDchainArgs = {"wmc_dram_readers", "wmc_dnext"};
const std::vector<std::string> kPadWmcPullArgs = {"wmc_src", "wmc_nself", "wmc_self0", "wmc_self1"};
const std::vector<std::string> kPadWmcBiasSemaphores = {"wmc_bias"};
const std::vector<std::string> kPadWmcBiasArgs = {"wmc_bias_inj"};

std::vector<std::string> pad_wmc_runtime_arg_names() {
    std::vector<std::string> names = {
        "wmc_share_begin",
        "wmc_share_end",
        "wmc_others",
        "wmc_rank",
        "wmc_num_inj",
        "wmc_next",
        "wmc_first",
        "wmc_num_rects"};
    for (i64 r = 0; r < cg::kWmcMaxRects; ++r) {
        for (const char* f : {"sx", "sy", "ex", "ey", "dests"}) {
            names.push_back("wmc_r" + std::to_string(r) + "_" + f);
        }
    }
    return names;
}

std::uint32_t pad_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit a 32-bit argument",
        value);
    return static_cast<std::uint32_t>(value);
}

i64 pad_tile_bytes(tt::tt_metal::DataType dtype) {
    return static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(dtype)));
}

DataflowBufferSpec pad_ring(const std::string& name, i64 entries, tt::tt_metal::DataType dtype) {
    const tt::DataFormat format = tt::tt_metal::datatype_to_dataformat_converter(dtype);
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = pad_u32(static_cast<i64>(tt::tile_size(format))),
        .num_entries = pad_u32(entries),
        .data_format_metadata = format,
    };
}

DataMovementHardwareConfig pad_explicit_sync(DataMovementHardwareConfig hw, const std::vector<std::string>& dfbs) {
    tt::tt_metal::Group<DFBSpecName> names;
    for (const auto& name : dfbs) {
        names.push_back(DFBSpecName{name});
    }
    hw.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = names};
    return hw;
}

void pad_set_args(KernelSpec::CompileTimeArgs& args, const std::vector<std::pair<std::string, i64>>& values) {
    for (const auto& [name, value] : values) {
        args[name] = pad_u32(value);
    }
}

void pad_bind_semaphores(KernelSpec& kernel, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        kernel.semaphore_bindings.push_back({.semaphore_spec_name = SemaphoreSpecName{name}, .accessor_name = name});
    }
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenPadgridProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const i64 C = cg::kCompute;
    const i64 W = cg::kPadgridWriters;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    const bool has_bias = inputs.bias.has_value();
    TT_FATAL(plan.kind == cg::PlanKind::Pad, "conv2d codegen: the PADGRID program takes a PadPlan");
    TT_FATAL(has_bias == geo.has_bias, "conv2d codegen: the plan was sized for another bias setting");
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) == geo.k_t() * cg::kTile,
        "conv2d: the prepared weight has {} rows, the plan's window {}",
        weight.padded_shape()[2],
        geo.k_t() * cg::kTile);
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    // The slots (the wave's members and the work units, in the slots' order) and the clusters, cluster (m, n) at
    // cores[n * g_m + m].
    const std::vector<CoreCoord> slots = cg::padgrid_slots(plan, grid);
    const std::vector<CoreCoord> cores = cg::padgrid_cores(plan, grid);
    std::vector<CoreCoord> sorted_slots = slots;
    std::sort(sorted_slots.begin(), sorted_slots.end(), [](const CoreCoord& a, const CoreCoord& b) {
        return std::make_pair(a.y, a.x) < std::make_pair(b.y, b.x);
    });
    const tt::tt_metal::CoreRangeSet core_set = cg::cores_to_set(sorted_slots);

    // The clusters in two work units, each with its own compute kernel, writer and output ring.
    const std::size_t half = slots.size() / 2;
    const std::vector<std::pair<std::string, std::vector<CoreCoord>>> units = {
        {"a", std::vector<CoreCoord>(slots.begin(), slots.begin() + half)},
        {"b", std::vector<CoreCoord>(slots.begin() + half, slots.end())}};
    TT_FATAL(half > 0, "PADGRID: two work units of clusters (a plan with the wave)");
    const auto in_dtype = input.dtype();
    const auto out_dtype = output.dtype();

    // The head-first wave: its shares, its readers and a bias injector for every group.
    const bool head = plan.head_wave(cg::wave_rects_of(plan, *device, slots));
    cg::Plan wave_plan = plan;
    wave_plan.head_first = head;
    const bool wmc_bias = wave_plan.wmc_bias_inject();
    std::vector<std::string> semaphores;
    std::vector<std::string> wave_semaphores;
    if (head) {
        for (i64 j = 0; j < cg::kPadHeadMaxShares; ++j) {
            wave_semaphores.push_back("wmc_w" + std::to_string(j));
        }
    } else {
        wave_semaphores = kPadWmcSemaphores;
    }
    if (plan.wmc()) {
        semaphores.insert(semaphores.end(), wave_semaphores.begin(), wave_semaphores.end());
        if (wmc_bias) {
            semaphores.insert(semaphores.end(), kPadWmcBiasSemaphores.begin(), kPadWmcBiasSemaphores.end());
        }
    }
    const bool stair = plan.stair;

    // Regime COL: its own band reader, weight reader and compute kernel, the writer's path column-major. Only where its
    // weight wave can run.
    bool col = cg::col_regime(
        plan,
        head,
        cg::ColCall{
            .fidelity = params.math_fidelity,
            .fp32_dest_acc_en = params.fp32_dest_acc_en,
            .has_bias = has_bias,
            .row_major = input.layout() == tt::tt_metal::Layout::ROW_MAJOR});
    std::optional<cg::ColWave> col_wave;
    if (col) {
        col_wave = cg::col_wave_args(plan, *device, cores);
        col = col_wave.has_value();
    }
    const i64 tile_bytes_in = pad_tile_bytes(in_dtype);
    const i64 col_bias_entries = col && has_bias ? cg::pad_ceil_div(cg::kTile * geo.stick_bytes(), tile_bytes_in) : 0;
    bool col_compact = false;

    tt::tt_metal::Group<DataflowBufferSpec> dfbs;
    if (col) {
        // the band ring: the band, then the bias's stick and the 31 a window tile spans behind it (no bias ring); the
        // weight ring: an entry behind the slice for the wave's landing flags
        dfbs.push_back(pad_ring("cb_band", plan.band_entries() + col_bias_entries, in_dtype));
        dfbs.push_back(pad_ring("cb_weight", plan.weight_entries() + 1, weight.dtype()));
        // The pack stores a NEO's image column in the output's layout and the writers send whole tiles: written for
        // 14 x 14 outputs.
        col_compact = geo.h_out == 14 && geo.w_out == 14 && plan.out_entries() >= 28;
    } else {
        dfbs.push_back(pad_ring("cb_band", plan.band_entries(), in_dtype));
        dfbs.push_back(pad_ring("cb_weight", plan.weight_entries(), weight.dtype()));
        if (has_bias) {
            dfbs.push_back(pad_ring("cb_bias", plan.bias_entries(), inputs.bias->dtype()));
        }
    }
    for (const auto& [u, nodes] : units) {
        dfbs.push_back(pad_ring("cb_out_" + u, plan.out_entries(), out_dtype));
    }

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = TensorParamName{"input"}, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    if (has_bias) {
        tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    }
    tensor_parameters.push_back({.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});

    KernelSpec::CompilerOptions::Defines bias_defines;
    if (has_bias) {
        bias_defines["CONV2D_HAS_BIAS"] = "1";
    }
    const std::vector<std::pair<std::string, i64>> channel_ct = {
        {"n_tiles", geo.n_t()}, {"n_block_tiles", plan.n_b()}, {"n_subblock_tiles", plan.n_sub()}};
    const std::vector<std::pair<std::string, i64>> grid_ct = {
        {"row_pitch", plan.wp}, {"img_out", plan.img_out()}, {"m_pad_tiles", plan.m_pad_t()}};
    const std::vector<std::pair<std::string, i64>> image_ct = {{"group_tile_rows", plan.group_tile_rows()}};
    const i64 page_pitch = static_cast<i64>(input.mesh_buffer().aligned_page_size());
    // STAIR's and COL's defines of the compute kernel and the writer
    KernelSpec::CompilerOptions::Defines regime_defines;
    if (stair) {
        regime_defines["CONV2D_PADGRID_STAIR"] = "1";
    }
    if (col) {
        regime_defines["CONV2D_PADGRID_COL"] = "1";
    }
    if (col_compact) {
        regime_defines["CONV2D_COL_COMPACT"] = "1";
    }

    // The band reader.
    KernelSpec band_reader{
        .unique_id = KernelSpecName{"band_reader"},
        .num_threads = 1,
    };
    band_reader.hw_config = pad_explicit_sync(ttnn::create_reader_datamovement_config(), {"cb_band"});
    band_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_band"}, "cb_band"));
    band_reader.tensor_bindings.push_back(
        {.tensor_parameter_name = TensorParamName{"input"}, .accessor_name = "input"});
    if (!col) {
        band_reader.source = std::string(kPadgridKernelDir) + "conv2d_padgrid_band_reader.cpp";
        pad_set_args(
            band_reader.compile_time_args,
            {{"batch", geo.n},
             {"in_h", geo.h},
             {"in_w", geo.w},
             {"pad_top", geo.pt},
             {"pad_left", geo.pl},
             {"row_pitch", plan.wp},
             {"padded_rows", plan.hp()},
             {"stick_bytes", geo.stick_bytes()},
             {"page_pitch", page_pitch},
             {"in_shard_rows", geo.in_shard_rows},
             {"read_bytes", cg::kPadgridReadBytes},
             {"band_entries", plan.band_entries()}});
        band_reader.runtime_arg_schema.runtime_arg_names = {"band_lo", "band_count", "band_turn"};
    } else {  // COL's band reader: the cluster's image by its rows, and the bias's stick behind the band
        band_reader.source = std::string(kPadgridKernelDir) + "conv2d_col_band_reader.cpp";
        band_reader.compiler_options.defines = bias_defines;
        if (has_bias) {
            band_reader.tensor_bindings.push_back(
                {.tensor_parameter_name = TensorParamName{"bias"}, .accessor_name = "bias"});
        }
        pad_bind_semaphores(band_reader, {cg::kColBandSemaphore});
        pad_set_args(
            band_reader.compile_time_args,
            {{"col_b_id", 0},
             {"in_h", geo.h},
             {"in_w", geo.w},
             {"pad_top", geo.pt},
             {"pad_left", geo.pl},
             {"row_pitch", plan.wp},
             {"stick_bytes", geo.stick_bytes()},
             {"page_pitch", page_pitch},
             {"in_shard_rows", geo.in_shard_rows},
             {"band_entries", plan.band_entries()},
             {"entry_bytes", tile_bytes_in}});
        if (has_bias) {
            pad_set_args(
                band_reader.compile_time_args,
                {{"bias_entries", col_bias_entries},
                 {"n_block_tiles", plan.n_b()},
                 {"dram_banks", cg::kColDramBanks},
                 {"tile_bytes", pad_tile_bytes(inputs.bias->dtype())}});
        }
        band_reader.runtime_arg_schema.runtime_arg_names = {"band_arg"};
    }

    // The weight reader: the op's kernel and its arguments, as the op builds them.
    cg::CoreValues wmc_values;
    if (plan.wmc()) {
        wmc_values = cg::wmc_runtime_args(wave_plan, *device, slots, static_cast<i64>(grid.x), {});
    }
    auto any_set = [&](const std::string& name) {
        const auto it = wmc_values.find(name);
        if (it == wmc_values.end()) {
            return false;
        }
        return std::any_of(it->second.begin(), it->second.end(), [](const auto& kv) { return kv.second != 0; });
    };
    auto drop = [&](const std::vector<std::string>& names) {
        for (const auto& name : names) {
            wmc_values.erase(name);
        }
    };
    TT_FATAL(!any_set("wmc_self"), "PADGRID: no member pulls its slice (the slice in one ring)");
    const cg::CoreValues head_values = head ? cg::head_wave_args(plan, wmc_values, has_bias) : cg::CoreValues{};
    drop({"wmc_self"});
    drop(kPadWmcPullArgs);
    const bool wmc_dchain = any_set("wmc_dnext");
    if (wmc_dchain) {
        semaphores.insert(semaphores.end(), kPadWmcDchainSemaphores.begin(), kPadWmcDchainSemaphores.end());
    } else {
        drop(kPadWmcDchainArgs);
    }
    if (!wmc_bias) {
        drop(kPadWmcBiasArgs);
    }
    if (head) {  // the wave's arguments are its packed words (and the turn on DRAM, where the group's reads chain)
        cg::CoreValues packed = head_values;
        if (wmc_dchain) {
            packed["wmc_dnext"] = wmc_values.at("wmc_dnext");
        }
        wmc_values = std::move(packed);
    }

    KernelSpec weight_reader{
        .unique_id = KernelSpecName{cg::kPadgridWeightReader},
        .num_threads = 1,
    };
    std::vector<std::string> weight_args;
    if (!col) {
        weight_reader.source = std::string(kPadgridKernelDir) + "conv2d_weight_reader.cpp";
        if (plan.wmc()) {
            std::vector<std::string> explicit_dfbs = {"cb_weight"};
            if (has_bias) {
                explicit_dfbs.push_back("cb_bias");
            }
            weight_reader.hw_config = pad_explicit_sync(ttnn::create_reader_datamovement_config(), explicit_dfbs);
        } else {
            weight_reader.hw_config = ttnn::create_reader_datamovement_config();
        }
        auto defines = bias_defines;
        if (plan.wmc()) {
            defines["CONV2D_WMC"] = "1";
        }
        if (wmc_dchain) {
            defines["CONV2D_WMC_DCHAIN"] = "1";
        }
        if (wmc_bias) {
            defines["CONV2D_WMC_BIAS"] = "1";
        }
        if (head && has_bias && cg::head_bias_rows(plan)) {
            defines["CONV2D_WMC_BIAS_ROWS"] = "1";
        }
        if (head) {
            defines["CONV2D_WMC_HEAD"] = "1";
        } else if (plan.wmc_pipe()) {
            defines["CONV2D_WMC_PIPE"] = "1";
        }
        weight_reader.compiler_options.defines = defines;
        weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
        weight_reader.tensor_bindings.push_back(
            {.tensor_parameter_name = TensorParamName{"weight"}, .accessor_name = "weight"});
        if (has_bias) {
            weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
            weight_reader.tensor_bindings.push_back(
                {.tensor_parameter_name = TensorParamName{"bias"}, .accessor_name = "bias"});
        }
        pad_set_args(weight_reader.compile_time_args, channel_ct);
        pad_set_args(
            weight_reader.compile_time_args,
            {{"k_lo_tiles", geo.k_t()}, {"kw_lo_tiles", geo.k_t()}, {"k_tiles", geo.k_t()}});
        if (plan.wmc()) {
            pad_bind_semaphores(weight_reader, wave_semaphores);
            if (wmc_dchain) {
                pad_bind_semaphores(weight_reader, kPadWmcDchainSemaphores);
            }
            if (wmc_bias) {
                pad_bind_semaphores(weight_reader, kPadWmcBiasSemaphores);
            }
        }
        weight_args = {"col_start"};
        if (head) {
            weight_args.insert(weight_args.end(), cg::kHeadWaveArgs.begin(), cg::kHeadWaveArgs.end());
            if (wmc_dchain) {
                weight_args.push_back("wmc_dnext");
            }
        } else {
            if (plan.wmc()) {
                const auto names = pad_wmc_runtime_arg_names();
                weight_args.insert(weight_args.end(), names.begin(), names.end());
            }
            if (wmc_dchain) {
                weight_args.insert(weight_args.end(), kPadWmcDchainArgs.begin(), kPadWmcDchainArgs.end());
            }
            if (wmc_bias) {
                weight_args.insert(weight_args.end(), kPadWmcBiasArgs.begin(), kPadWmcBiasArgs.end());
            }
        }
    } else {  // COL's weight reader: every cluster of an N group injects part of the slice, in the order of use
        semaphores = {cg::kColBandSemaphore};
        weight_reader.source = std::string(kPadgridKernelDir) + "conv2d_col_weight_reader.cpp";
        weight_reader.hw_config = pad_explicit_sync(ttnn::create_reader_datamovement_config(), {"cb_weight"});
        weight_reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
        weight_reader.tensor_bindings.push_back(
            {.tensor_parameter_name = TensorParamName{"weight"}, .accessor_name = "weight"});
        pad_set_args(weight_reader.compile_time_args, channel_ct);
        pad_set_args(
            weight_reader.compile_time_args,
            {{"k_tiles", geo.k_t()},
             {"kperm_kw", geo.kw},
             {"kperm_c", geo.c_in_t()},
             {"dram_banks", cg::kColDramBanks},
             {"tile_bytes", pad_tile_bytes(weight.dtype())},
             {"injectors", plan.g_m},
             {"head_groups", cg::kColHeadGroups},
             {"pace_first", cg::kColPaceFirst},
             {"pace", cg::kColPace}});
        weight_args = {"col_root", "col_me"};
    }
    for (const auto& name : weight_args) {
        weight_reader.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // Work unit u's compute kernel (its output ring cb_out_<u>, the kernels' cb_out_tiles: NEO t's column, a tile
    // pushed as it is packed) and writer (writer thread t takes NEO t's column).
    auto unit_compute = [&](const std::string& u) {
        KernelSpec compute{
            .unique_id = KernelSpecName{"compute_" + u},
            .source = std::string(kPadgridKernelDir) + (col ? "conv2d_col_compute.cpp" : "conv2d_padgrid_compute.cpp"),
            .num_threads = pad_u32(C),
        };
        compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
            .fpu_math_fidelity = params.math_fidelity,
            .sfpu_precision_mode =
                params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
            .enable_32_bit_dest = params.fp32_dest_acc_en,
            .double_buffer_dest = true,
        };
        auto defines = bias_defines;
        defines["CONV2D_PADGRID_TILE_PUSH"] = "1";
        if (head) {  // the head-first wave's plans wait for the slice K tile-row by K tile-row
            defines["CONV2D_PADGRID_ROWWAIT"] = "1";
        }
        for (const auto& [name, value] : regime_defines) {
            defines[name] = value;
        }
        compute.compiler_options.defines = defines;
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_band"}, "cb_band"));
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
        compute.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_out_" + u}, "cb_out_tiles"));
        if (has_bias && !col) {
            compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_bias"}, "cb_bias"));
        }
        pad_set_args(compute.compile_time_args, channel_ct);
        pad_set_args(compute.compile_time_args, grid_ct);
        pad_set_args(compute.compile_time_args, image_ct);
        pad_set_args(
            compute.compile_time_args,
            {{"compute_threads", C},
             {"unit_tile_rows", plan.m_b},
             {"k_tiles", geo.k_t()},
             {"in_c_tiles", geo.c_in_t()},
             {"kernel_w", geo.kw},
             {"taps", geo.taps()},
             {"img_skip", plan.img_in() - plan.img_out()},
             {"band_entries", plan.band_entries()},
             {"activation", static_cast<i64>(params.activation)},
             {"tag_threads", 0}});
        if (stair) {
            pad_set_args(compute.compile_time_args, {{"stair_len", plan.stair_len()}});
        }
        if (col) {
            pad_set_args(
                compute.compile_time_args,
                {{"bias_entries", col_bias_entries}, {"col_b_id", 0}, {"dram_banks", cg::kColDramBanks}});
        }
        compute.runtime_arg_schema.runtime_arg_names = {"num_rounds", "row_start", "band_lo"};
        if (!head) {
            compute.runtime_arg_schema.runtime_arg_names.push_back("wmc_shares");
        }
        return compute;
    };
    auto unit_writer = [&](const std::string& u) {
        KernelSpec writer{
            .unique_id = KernelSpecName{"writer_" + u},
            .source = std::string(kPadgridKernelDir) + "conv2d_padgrid_writer.cpp",
            .num_threads = pad_u32(W),
        };
        writer.hw_config = pad_explicit_sync(ttnn::create_writer_datamovement_config(), {"cb_out_" + u});
        writer.compiler_options.defines = regime_defines;
        writer.dfb_bindings.push_back(tt::tt_metal::ConsumerOf(DFBSpecName{"cb_out_" + u}, "cb_out_tiles"));
        writer.tensor_bindings.push_back(
            {.tensor_parameter_name = TensorParamName{"output"}, .accessor_name = "output"});
        pad_set_args(writer.compile_time_args, channel_ct);
        pad_set_args(writer.compile_time_args, grid_ct);
        pad_set_args(writer.compile_time_args, image_ct);
        pad_set_args(
            writer.compile_time_args,
            {{"compute_threads", C},
             {"writer_threads", W},
             {"unit_tile_rows", plan.m_b},
             {"out_h", geo.h_out},
             {"out_w", geo.w_out},
             {"shard_pages", plan.out_shard_rows() / cg::kTile * geo.n_t()},
             {"tile_bytes", pad_tile_bytes(out_dtype)},
             {"row_pieces", cg::row_pieces(plan)}});
        if (stair) {
            pad_set_args(writer.compile_time_args, {{"stair_len", plan.stair_len()}});
        }
        writer.runtime_arg_schema.runtime_arg_names = {"num_rounds", "row_start", "col_start"};
        return writer;
    };

    tt::tt_metal::Group<KernelSpec> kernels = {band_reader, weight_reader};
    tt::tt_metal::Group<tt::tt_metal::WorkUnitSpec> work_units;
    for (const auto& [u, nodes] : units) {
        kernels.push_back(unit_compute(u));
        kernels.push_back(unit_writer(u));
        work_units.push_back(tt::tt_metal::WorkUnitSpec{
            .name = "unit_" + u,
            .kernels =
                {KernelSpecName{"band_reader"},
                 KernelSpecName{cg::kPadgridWeightReader},
                 KernelSpecName{"compute_" + u},
                 KernelSpecName{"writer_" + u}},
            .target_nodes = cg::cores_to_set(nodes)});
    }
    tt::tt_metal::Group<SemaphoreSpec> semaphore_specs;
    for (const auto& name : semaphores) {
        semaphore_specs.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{name}, .target_nodes = core_set});
    }
    ProgramSpec spec{
        .name = "conv2d_padgrid",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dfbs),
        .semaphores = std::move(semaphore_specs),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    // Cluster (m, n) = cores[n * g_m + m]: the NEOs' units (the slots' rounds, or STAIR's passes), the M group's first
    // padded tile-row, the N group's first channel tile, the band and its reader's first row.
    struct PadCoreArgs {
        i64 num_rounds = 0, row_start = 0, col_start = 0, band_lo = 0, band_count = 0, band_turn = 0;
    };
    std::map<CoreCoord, PadCoreArgs> per_core;
    for (i64 n = 0; n < plan.g_n; ++n) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            PadCoreArgs a;
            a.num_rounds = stair ? plan.stair_group_passes(m) : plan.group_rounds(m).second;
            a.row_start = plan.group_span(m).first;
            a.col_start = n * plan.n_b();
            std::tie(a.band_lo, a.band_count) = plan.band_of(m);
            a.band_turn = cg::band_turn_of(plan, m, n);
            per_core[cores[n * plan.g_m + m]] = a;
        }
    }

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    KernelRunArgs band_args{.kernel = KernelSpecName{"band_reader"}};
    KernelRunArgs weight_run{.kernel = KernelSpecName{cg::kPadgridWeightReader}};
    if (col) {
        // the COL band reader's word: the cluster's image (bits 0-15), its first channel tile (16-25), the shard of
        // its image it starts with, its N group's turn (26-27), and the wait before its first request (28-31)
        const i64 shard_turns = std::min<i64>(4, std::max<i64>(1, cg::pad_ceil_div(geo.h * geo.w, geo.in_shard_rows)));
        for (const auto& [core, a] : per_core) {
            const i64 word = a.band_lo / (plan.hp() * plan.wp) | a.col_start << 16 |
                             (a.col_start / plan.n_b() % shard_turns) << 26 |
                             cg::col_band_hold(col_wave->me.at(core)) << 28;
            band_args.runtime_arg_values["band_arg"][core] = static_cast<std::uint32_t>(word);
        }
        for (const auto& core : cores) {
            weight_run.runtime_arg_values["col_root"][core] = col_wave->root.at(core);
            weight_run.runtime_arg_values["col_me"][core] = col_wave->me.at(core);
        }
    } else {
        for (const auto& [core, a] : per_core) {
            band_args.runtime_arg_values["band_lo"][core] = pad_u32(a.band_lo);
            band_args.runtime_arg_values["band_count"][core] = pad_u32(a.band_count);
            band_args.runtime_arg_values["band_turn"][core] = pad_u32(a.band_turn);
            weight_run.runtime_arg_values["col_start"][core] = pad_u32(a.col_start);
        }
        for (const auto& name : weight_args) {
            if (name == "col_start") {
                continue;
            }
            for (const auto& [core, value] : wmc_values.at(name)) {
                weight_run.runtime_arg_values[name][core] = value;
            }
        }
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(band_args));
    run_args.kernel_run_args.push_back(std::move(weight_run));
    for (const auto& [u, nodes] : units) {
        KernelRunArgs compute_run{.kernel = KernelSpecName{"compute_" + u}};
        KernelRunArgs writer_run{.kernel = KernelSpecName{"writer_" + u}};
        for (const auto& core : nodes) {
            const PadCoreArgs& a = per_core.at(core);
            compute_run.runtime_arg_values["num_rounds"][core] = pad_u32(a.num_rounds);
            compute_run.runtime_arg_values["row_start"][core] = pad_u32(a.row_start);
            compute_run.runtime_arg_values["band_lo"][core] = pad_u32(a.band_lo);
            if (!head) {
                // without the head-first wave the compute waits for the slice share by share
                compute_run.runtime_arg_values["wmc_shares"][core] =
                    plan.wmc() ? wmc_values.at("wmc_num_inj").at(core) : 1u;
            }
            writer_run.runtime_arg_values["num_rounds"][core] = pad_u32(a.num_rounds);
            writer_run.runtime_arg_values["row_start"][core] = pad_u32(a.row_start);
            writer_run.runtime_arg_values["col_start"][core] = pad_u32(a.col_start);
        }
        run_args.kernel_run_args.push_back(std::move(compute_run));
        run_args.kernel_run_args.push_back(std::move(writer_run));
    }
    run_args.tensor_args.insert({TensorParamName{"input"}, input.mesh_tensor()});
    run_args.tensor_args.insert({TensorParamName{"weight"}, weight.mesh_tensor()});
    if (has_bias) {
        run_args.tensor_args.insert({TensorParamName{"bias"}, inputs.bias->mesh_tensor()});
    }
    run_args.tensor_args.insert({TensorParamName{"output"}, output.mesh_tensor()});
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
