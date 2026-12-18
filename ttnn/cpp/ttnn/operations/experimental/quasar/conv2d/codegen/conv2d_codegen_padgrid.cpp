// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
// The head-first wave's bias read by its rows: the weights of a page's issue, a tile's stream and the multicast's
// fixed cost.
constexpr i64 kHeadBiasIssue = 49;
constexpr i64 kHeadBiasStream = 25;
constexpr i64 kHeadBiasFixed = 400;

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
    static_assert(kHeadMaxShares <= 32, "the head-first wave: a rank in five bits of wmc_head");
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
        // The weight reader has kHeadMaxShares landing words and indexes them by the rank.
        TT_FATAL(
            end < 1024 && count <= kHeadMaxShares && rects <= kWmcMaxRects,
            "conv2d codegen: a head-first wave out of range");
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
    std::vector<CoreCoord> slots = padgrid_slots(plan, grid);
    // Only where the output's shards follow the clusters: with the shards row-major, a cluster moved for its band
    // moves away from the shards it stores into. A plan with the row pass is placed for its bands all the same: its
    // bands come from the native op's shards, where two clusters of a band and the bands next to it read one core.
    // So is a plan whose output keeps the native op's shards (Geometry::native_out_rows): the band's delivery is the
    // longer of the two ways.
    const bool native_shards = plan.geo.in_untilize || plan.geo.native_out_rows != 0;
    if (!native_shards && !holders_of(plan, slots)) {
        return slots;
    }
    std::vector<PadXY> at;
    at.reserve(slots.size());
    for (const auto& c : slots) {
        at.emplace_back(c.x, c.y);
    }
    const auto order = band_placement(plan, at);
    std::vector<CoreCoord> cores;
    cores.reserve(order.size());
    for (const i64 i : order) {
        cores.push_back(slots[i]);
    }
    return cores;
}

std::optional<std::vector<CoreCoord>> holders_of(const Plan& plan, const std::vector<CoreCoord>& cores) {
    // With the row pass the output keeps the native op's shards (the grid's first cores, row-major), which whatever
    // reads it next takes for granted. So does the output of every call whose native shards are those
    // (Geometry::native_out_rows): the clusters store into them where they lie.
    if (plan.geo.in_untilize || plan.geo.native_out_rows != 0) {
        return std::nullopt;
    }
    std::vector<std::pair<i64, i64>> rows;
    rows.reserve(static_cast<std::size_t>(plan.g_m));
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
                if (!used.contains(c)) {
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
    if (plan.geo.in_untilize) {
        // The native op's memory config itself, not only its shards: the input's cores where the output follows
        // them (a trailing core may hold no shard), as one core range set.
        const i64 cores = plan.out_cores() ? plan.out_cores() : plan.out_shards();
        const tt::tt_metal::ShardSpec shard(
            tt::tt_metal::num_cores_to_corerangeset(static_cast<uint32_t>(cores), grid, true),
            shape,
            tt::tt_metal::ShardOrientation::ROW_MAJOR);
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

bool padgrid_head_wave(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device) {
    const auto grid = device.compute_with_storage_grid_size();
    return plan.head_wave(wave_rects_of(plan, device, padgrid_slots(plan, grid)));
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

// The row pass: the launch's nonce (a common runtime argument of the band reader and the compute kernels) and a
// compute kernel's tile-rows of its cluster's shard.
constexpr const char* kRowPassNonce = "row_pass_nonce";
constexpr const char* kRowPassTileRows = "row_pass_tile_rows";

// Every launch of a program with the row pass has a nonce of its own, never zero: a cluster's ready words carry it, so
// what an earlier launch of the cached program left in the ready block is not taken for this one's. The launches'
// count is spread over the word's bits (an odd multiplier: one nonce a count), so that what other data left in a
// landing slot is no likely nonce either.
std::uint32_t row_pass_next_nonce() {
    static std::atomic<std::uint32_t> launches{0};
    std::uint32_t count = ++launches;
    if (count == 0) {
        count = ++launches;
    }
    return count * 0x9E3779B1u;
}

// The kernels that take the nonce: the band reader and each work unit's compute kernel.
std::vector<std::string> row_pass_nonce_kernels() { return {"band_reader", "compute_a", "compute_b"}; }

void pad_tensor_args(ProgramRunArgs& run_args, const Conv2dCodegenInputs& inputs, const Tensor& output) {
    run_args.tensor_args.insert({TensorParamName{"input"}, inputs.input.mesh_tensor()});
    run_args.tensor_args.insert({TensorParamName{"weight"}, inputs.weight.mesh_tensor()});
    if (inputs.bias.has_value()) {
        run_args.tensor_args.insert({TensorParamName{"bias"}, inputs.bias->mesh_tensor()});
    }
    run_args.tensor_args.insert({TensorParamName{"output"}, output.mesh_tensor()});
}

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

ttnn::device_operation::ProgramArtifacts padgrid_artifacts(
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
        for (i64 j = 0; j < cg::kHeadMaxShares; ++j) {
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
    TT_FATAL(
        !stair || plan.stair_passes() <= cg::kPadgridStairMaxPasses,
        "conv2d codegen: {} STAIR passes a NEO, the compute kernel's table holds {}",
        plan.stair_passes(),
        cg::kPadgridStairMaxPasses);
    TT_FATAL(
        !stair || plan.row_pieces() <= cg::kPadgridStairRowPieces,
        "conv2d codegen: {} pieces a tile-row, the STAIR writer's table holds {}",
        plan.row_pieces(),
        cg::kPadgridStairRowPieces);

    // With the row pass the band's ring has one entry more, behind the band: the cluster's ready block.
    tt::tt_metal::Group<DataflowBufferSpec> dfbs;
    dfbs.push_back(
        pad_ring("cb_band", plan.band_entries() + (geo.in_untilize ? cg::kRowPassReadyEntries : 0), in_dtype));
    dfbs.push_back(pad_ring("cb_weight", plan.weight_entries(), weight.dtype()));
    if (has_bias) {
        dfbs.push_back(pad_ring("cb_bias", plan.bias_entries(), inputs.bias->dtype()));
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
    // The row pass: the input is in tile layout until its clusters have untilized it, then a stick's bytes a stick.
    const bool row_pass = geo.in_untilize;
    const i64 in_shard_tile_rows = geo.in_shard_rows / cg::kTile;
    if (row_pass) {
        TT_FATAL(
            input.layout() == tt::tt_metal::Layout::TILE, "conv2d codegen: the row pass takes an input in tile layout");
        TT_FATAL(
            geo.in_shard_rows % cg::kTile == 0,
            "conv2d codegen: the row pass takes shards of whole tile-rows, and the input's shards have {} rows",
            geo.in_shard_rows);
        TT_FATAL(
            geo.c_in_t() <= cg::kRowPassSectionTiles,
            "conv2d codegen: the row pass takes a tile-row of {} tiles at most, and the input's has {}",
            cg::kRowPassSectionTiles,
            geo.c_in_t());
        TT_FATAL(
            !geo.in_shard_cores.empty(), "conv2d codegen: the row pass takes an input in shards, and none is stated");
        for (const auto& [x, y] : geo.in_shard_cores) {
            TT_FATAL(
                std::find(slots.begin(), slots.end(), CoreCoord(x, y)) != slots.end(),
                "conv2d codegen: the input's shard on core ({}, {}) has no cluster of the plan to convert it",
                x,
                y);
        }
    }
    const i64 page_pitch = row_pass ? geo.stick_bytes() : static_cast<i64>(input.mesh_buffer().aligned_page_size());
    KernelSpec::CompilerOptions::Defines row_pass_defines;
    if (row_pass) {
        // (the cluster's word, its NEOs' words, and kRowPassMaxSources + 1 landing slots of 16 bytes each)
        const i64 ready_bytes = (3 + cg::kRowPassMaxSources) * cg::kRowPassReadyWords * 4;
        const i64 ready_block_bytes = cg::kRowPassReadyEntries * pad_tile_bytes(in_dtype);
        TT_FATAL(
            ready_bytes <= ready_block_bytes,
            "conv2d codegen: the row pass's ready words and landing slots take {} B, and the ready block has {} B",
            ready_bytes,
            ready_block_bytes);
        row_pass_defines["CONV2D_PADGRID_ROW_PASS"] = "1";
    }
    // STAIR's define of the compute kernel and the writer, and with it BLOCKS's where the plan's passes are blocks:
    // the rounds' row groups (conv2d_padgrid_stair.hpp), which both kernels deal by.
    KernelSpec::CompilerOptions::Defines regime_defines;
    std::vector<std::pair<std::string, i64>> blocks_ct;
    if (stair) {
        regime_defines["CONV2D_PADGRID_STAIR"] = "1";
    }
    if (plan.blocks) {
        TT_FATAL(stair, "conv2d codegen: BLOCKS is a STAIR plan's deal");
        const auto deal = plan.block_deal();
        TT_FATAL(deal.has_value(), "conv2d codegen: the plan has no BLOCKS deal");
        regime_defines["CONV2D_PADGRID_BLOCKS"] = "1";
        blocks_ct = {
            {"block_rows", deal->rows}, {"block_late_rows", deal->late_rows}, {"block_late_round", deal->late_round}};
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
    band_reader.runtime_arg_schema.runtime_arg_names = {
        "band_lo", "band_count", "band_turn", "band_head_rows", "band_head_entries"};
    if (row_pass) {
        band_reader.compiler_options.defines = row_pass_defines;
        pad_set_args(
            band_reader.compile_time_args,
            {{"row_pass_words", cg::kRowPassReadyWords}, {"row_pass_max_sources", cg::kRowPassMaxSources}});
        band_reader.runtime_arg_schema.common_runtime_arg_names = {kRowPassNonce};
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
        defines["CONV2D_WMC_HEAD_MAX_SHARES"] = std::to_string(cg::kHeadMaxShares);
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
    for (const auto& name : weight_args) {
        weight_reader.runtime_arg_schema.runtime_arg_names.push_back(name);
    }

    // Work unit u's compute kernel (its output ring cb_out_<u>, the kernels' cb_out_tiles: NEO t's column, a tile
    // pushed as it is packed) and writer (writer thread t takes NEO t's column).
    auto unit_compute = [&](const std::string& u) {
        KernelSpec compute{
            .unique_id = KernelSpecName{"compute_" + u},
            .source = std::string(kPadgridKernelDir) + "conv2d_padgrid_compute.cpp",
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
        for (const auto& [name, value] : row_pass_defines) {
            defines[name] = value;
        }
        compute.compiler_options.defines = defines;
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_band"}, "cb_band"));
        compute.dfb_bindings.push_back(tt::tt_metal::AllConsumerOf(DFBSpecName{"cb_weight"}, "cb_weight"));
        compute.dfb_bindings.push_back(tt::tt_metal::ProducerOf(DFBSpecName{"cb_out_" + u}, "cb_out_tiles"));
        if (has_bias) {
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
            pad_set_args(
                compute.compile_time_args,
                {{"stair_len", plan.stair_len()},
                 {"stair_passes", plan.stair_passes()},
                 {"stair_max_passes", cg::kPadgridStairMaxPasses}});
            pad_set_args(compute.compile_time_args, blocks_ct);
        }
        compute.runtime_arg_schema.runtime_arg_names = {"num_rounds", "row_start", "band_lo"};
        if (!head) {
            compute.runtime_arg_schema.runtime_arg_names.push_back("wmc_shares");
        }
        if (row_pass) {
            // The NEOs reach their cluster's shard of the input by its address in L1.
            compute.tensor_bindings.push_back(
                {.tensor_parameter_name = TensorParamName{"input"}, .accessor_name = "input"});
            pad_set_args(compute.compile_time_args, {{"row_pass_section_tiles", cg::kRowPassSectionTiles}});
            compute.runtime_arg_schema.runtime_arg_names.push_back(kRowPassTileRows);
            compute.runtime_arg_schema.common_runtime_arg_names = {kRowPassNonce};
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
             {"row_pieces", plan.row_pieces()}});
        if (stair) {
            pad_set_args(
                writer.compile_time_args,
                {{"stair_len", plan.stair_len()},
                 {"stair_max_len", plan.stair_len_cap()},
                 {"stair_passes", plan.stair_passes()},
                 {"stair_row_pieces", cg::kPadgridStairRowPieces}});
            pad_set_args(writer.compile_time_args, blocks_ct);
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
    // padded tile-row, the N group's first channel tile, the band, its reader's first row and the head it hands over
    // ahead of the rest (its image rows and its entries; none where the reader's walk does not start at the band's
    // first image row, which then lands last).
    struct PadCoreArgs {
        i64 num_rounds = 0, row_start = 0, col_start = 0, band_lo = 0, band_count = 0, band_turn = 0;
        i64 band_head_rows = 0, band_head_entries = 0;
    };
    std::map<CoreCoord, PadCoreArgs> per_core;
    for (i64 n = 0; n < plan.g_n; ++n) {
        for (i64 m = 0; m < plan.g_m; ++m) {
            PadCoreArgs a;
            a.num_rounds = stair ? plan.stair_group_passes(m) : plan.group_rounds(m).second;
            TT_FATAL(
                !stair || a.num_rounds <= plan.stair_passes(),
                "conv2d codegen: M group {} has {} STAIR passes, a whole group {}",
                m,
                a.num_rounds,
                plan.stair_passes());
            a.row_start = plan.group_span(m).first;
            a.col_start = n * plan.n_b();
            std::tie(a.band_lo, a.band_count) = plan.band_of(m);
            a.band_turn = cg::band_turn_of(plan, m, n);
            if (a.band_turn == 0) {
                std::tie(a.band_head_rows, a.band_head_entries) = plan.band_head_of(m);
            }
            per_core[cores[n * plan.g_m + m]] = a;
        }
    }

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    KernelRunArgs band_args{.kernel = KernelSpecName{"band_reader"}};
    KernelRunArgs weight_run{.kernel = KernelSpecName{cg::kPadgridWeightReader}};
    for (const auto& [core, a] : per_core) {
        band_args.runtime_arg_values["band_lo"][core] = pad_u32(a.band_lo);
        band_args.runtime_arg_values["band_count"][core] = pad_u32(a.band_count);
        band_args.runtime_arg_values["band_turn"][core] = pad_u32(a.band_turn);
        band_args.runtime_arg_values["band_head_rows"][core] = pad_u32(a.band_head_rows);
        band_args.runtime_arg_values["band_head_entries"][core] = pad_u32(a.band_head_entries);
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

    // The row pass: a core's tile-rows of the input (its shard's, less what the last shard lacks; none on a core
    // without a shard), and this launch's nonce.
    const std::uint32_t nonce = row_pass ? row_pass_next_nonce() : 0;
    auto shard_tile_rows_of = [&](const CoreCoord& core) -> i64 {
        const i64 total = (geo.source_sticks() + cg::kTile - 1) / cg::kTile;
        for (std::size_t k = 0; k < geo.in_shard_cores.size(); ++k) {
            if (CoreCoord(geo.in_shard_cores[k].first, geo.in_shard_cores[k].second) == core) {
                const i64 before = static_cast<i64>(k) * in_shard_tile_rows;
                return std::max<i64>(0, std::min(in_shard_tile_rows, total - before));
            }
        }
        return 0;
    };
    if (row_pass) {
        band_args.common_runtime_arg_values[kRowPassNonce] = nonce;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(band_args));
    run_args.kernel_run_args.push_back(std::move(weight_run));
    for (const auto& [u, nodes] : units) {
        KernelRunArgs compute_run{.kernel = KernelSpecName{"compute_" + u}};
        KernelRunArgs writer_run{.kernel = KernelSpecName{"writer_" + u}};
        if (row_pass) {
            compute_run.common_runtime_arg_values[kRowPassNonce] = nonce;
        }
        for (const auto& core : nodes) {
            const PadCoreArgs& a = per_core.at(core);
            if (row_pass) {
                compute_run.runtime_arg_values[kRowPassTileRows][core] = pad_u32(shard_tile_rows_of(core));
            }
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
    pad_tensor_args(run_args, inputs, output);
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenPadgridProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    return padgrid_artifacts(params, inputs, output);
}

ttnn::device_operation::ProgramArtifacts Conv2dCodegenPadgridRowPassProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    TT_FATAL(params.plan.geo.in_untilize, "conv2d codegen: the row pass's program takes a plan with the row pass");
    return padgrid_artifacts(params, inputs, output);
}

ProgramRunArgs Conv2dCodegenPadgridRowPassProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& /*params*/,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: this call's tensors (the NEOs reach the input's shard through its binding), and its own nonce.
    const std::uint32_t nonce = row_pass_next_nonce();
    ProgramRunArgs run_args;
    for (const auto& id : row_pass_nonce_kernels()) {
        ProgramRunArgs::KernelRunArgs run{.kernel = KernelSpecName{id}};
        run.common_runtime_arg_values[kRowPassNonce] = nonce;
        run_args.kernel_run_args.push_back(std::move(run));
    }
    pad_tensor_args(run_args, inputs, output);
    return run_args;
}

}  // namespace ttnn::prim
