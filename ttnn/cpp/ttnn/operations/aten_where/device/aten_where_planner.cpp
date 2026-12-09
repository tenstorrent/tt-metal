// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where_planner.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/assert.hpp>

#include "kernels/aten_where_args.hpp"

namespace ttnn::operations::aten_where::planner {

namespace {

namespace aw = ::aten_where;

// Choice (the Python planner's CB_L1_BUDGET_BYTES): L1 bytes per core the streaming CBs may take with two blocks in
// flight; caps block_tiles.
constexpr uint32_t CB_L1_BUDGET_BYTES = 1U << 20U;
// Choice (PUSH_TILES): output tiles per CB handoff inside a block, so compute and the writer start on a block's first
// tile while its later reads are still in flight.
constexpr uint32_t PUSH_TILES = 1;
// Hardware fact, not a knob: the NoC's per-transaction-id outstanding-read counter tops out at 255 (the kernels'
// NOC_MAX_TRANSACTION_ID_COUNT, a device-side define the reader static_asserts against); a push group's reads share
// one id, so it bounds push_tiles.
constexpr uint32_t NOC_MAX_TRANSACTION_ID_COUNT = 255;
// Choice (AFFINITY_SLACK_TILES): tiles the bank-affine split may add to the plain split's per-core maximum when no
// affine split fits at it.
constexpr uint32_t AFFINITY_SLACK_TILES = 1;

struct DramAnchors {
    uint32_t num_banks = 0;
    std::vector<CoreCoord> anchor0;
    std::vector<CoreCoord> anchor1;
};

uint32_t operand_mode(Kind kind, const std::optional<std::vector<uint32_t>>& shape) {
    switch (kind) {
        case Kind::NUMBER: return aw::MODE_NUMBER;
        case Kind::NONE: return aw::MODE_STREAM;
        case Kind::BATCH: return aw::MODE_BCAST_BATCH;
        case Kind::ROW: return aw::MODE_BCAST_ROW;
        case Kind::COL: return aw::MODE_BCAST_COL;
        case Kind::SCALAR: {
            uint64_t numel = 1;
            for (uint32_t d : *shape) {
                numel *= d;
            }
            return numel == 1 ? aw::MODE_ELEMENT : aw::MODE_BCAST_SCALAR;
        }
    }
    return aw::MODE_STREAM;
}

bool is_bcast_mode(uint32_t mode) { return mode >= aw::MODE_BCAST_BATCH && mode <= aw::MODE_BCAST_SCALAR; }

void lead_map(const PlanInputs& in, std::vector<uint32_t>& sizes, std::array<std::vector<uint32_t>, 3>& strides) {
    const auto& out = in.out_shape;
    const size_t lead_len = out.size() > 2 ? out.size() - 2 : 0;
    std::vector<std::pair<uint32_t, std::array<bool, 3>>> dims;
    for (size_t i = 0; i < lead_len; ++i) {
        const uint32_t size = out[i];
        if (size == 1) {
            continue;
        }
        std::array<bool, 3> varies{};
        for (size_t x = 0; x < 3; ++x) {
            const auto& shape = in.operand_shapes[x];
            const size_t lx = (shape.has_value() && shape->size() > 2) ? shape->size() - 2 : 0;
            const auto j = static_cast<int64_t>(i) - (static_cast<int64_t>(lead_len) - static_cast<int64_t>(lx));
            varies[x] = j >= 0 && (*shape)[static_cast<size_t>(j)] != 1;
        }
        if (!dims.empty() && dims.back().second == varies) {
            dims.back().first *= size;
        } else {
            dims.emplace_back(size, varies);
        }
    }
    sizes.clear();
    for (const auto& d : dims) {
        sizes.push_back(d.first);
    }
    for (size_t x = 0; x < 3; ++x) {
        strides[x].assign(dims.size(), 0);
        uint32_t acc = 1;
        for (size_t d = dims.size(); d-- > 0;) {
            if (dims[d].second[x]) {
                strides[x][d] = acc;
                acc *= dims[d].first;
            }
        }
    }
}

uint32_t lead_reuse(const std::vector<uint32_t>& sizes, const std::vector<uint32_t>& strides_x) {
    uint32_t r_m = 1;
    for (size_t d = sizes.size(); d-- > 0;) {
        if (strides_x[d] != 0) {
            break;
        }
        r_m *= sizes[d];
    }
    return r_m;
}

uint32_t choose_walk_order(
    const std::array<uint32_t, 3>& modes,
    const std::array<uint32_t, 3>& page_bytes,
    const std::vector<uint32_t>& sizes,
    const std::array<std::vector<uint32_t>, 3>& strides,
    uint32_t tensor_ht,
    uint32_t tensor_wt,
    uint32_t core_tiles_max) {
    std::array<double, 3> score{};
    for (size_t x = 0; x < 3; ++x) {
        const uint32_t mode = modes[x];
        if (!is_bcast_mode(mode)) {
            continue;
        }
        const uint32_t r_w = (mode == aw::MODE_BCAST_COL || mode == aw::MODE_BCAST_SCALAR) ? tensor_wt : 1;
        const uint32_t r_h = (mode == aw::MODE_BCAST_ROW || mode == aw::MODE_BCAST_SCALAR) ? tensor_ht : 1;
        const uint32_t r_m = lead_reuse(sizes, strides[x]);
        const std::array<uint32_t, 3> reuse{r_w, r_h, r_m};  // indexed by WALK_W_INNER, WALK_H_INNER, WALK_MAT_INNER
        for (size_t axis = 0; axis < 3; ++axis) {
            score[axis] += page_bytes[x] * (1.0 - (1.0 / std::min(reuse[axis], core_tiles_max)));
        }
    }
    uint32_t best = aw::WALK_W_INNER;
    for (uint32_t axis : {aw::WALK_H_INNER, aw::WALK_MAT_INNER}) {
        if (score[axis] > score[best]) {
            best = axis;
        }
    }
    return best;
}

std::vector<uint32_t> noc1_operands(
    const std::array<uint32_t, 3>& modes,
    const std::array<uint32_t, 3>& page_bytes,
    uint32_t out_page,
    const std::array<uint32_t, 3>& batch_runs) {
    double batch = 0.0;
    std::vector<uint32_t> stream;
    for (uint32_t x = 0; x < 3; ++x) {
        if (modes[x] == aw::MODE_BCAST_BATCH) {
            batch += static_cast<double>(page_bytes[x]) / batch_runs[x];
        }
        if (modes[x] == aw::MODE_STREAM) {
            stream.push_back(x);
        }
    }
    using Key = std::tuple<double, double, size_t, std::vector<int>>;
    std::optional<Key> best_key;
    std::vector<uint32_t> best;
    for (uint32_t mask = 0; mask < (1U << stream.size()); ++mask) {
        std::vector<uint32_t> moved;
        for (size_t i = 0; i < stream.size(); ++i) {
            if (((mask >> i) & 1U) != 0) {
                moved.push_back(stream[i]);
            }
        }
        double noc0 = batch;
        double noc1 = out_page;
        for (uint32_t x : stream) {
            if (std::find(moved.begin(), moved.end(), x) == moved.end()) {
                noc0 += page_bytes[x];
            } else {
                noc1 += page_bytes[x];
            }
        }
        std::vector<int> neg;
        neg.reserve(moved.size());
        for (uint32_t x : moved) {
            neg.push_back(-static_cast<int>(x));
        }
        Key key{std::max(noc0, noc1), noc0, moved.size(), std::move(neg)};
        if (!best_key.has_value() || key < *best_key) {
            best_key = std::move(key);
            best = moved;
        }
    }
    return best;
}

std::vector<uint32_t> range_lengths(uint32_t total_tiles, uint32_t num_cores) {
    const uint64_t base = total_tiles / num_cores;
    const uint64_t rem = total_tiles % num_cores;
    std::vector<uint32_t> lengths(num_cores);
    for (uint64_t i = 0; i < num_cores; ++i) {
        lengths[i] = static_cast<uint32_t>(base + (((i + 1) * rem) / num_cores) - ((i * rem) / num_cores));
    }
    return lengths;
}

struct Split {
    CoreRangeSet all_cores;
    std::vector<CoreRange1D> assignment;
    uint32_t core_tiles_max = 0;
};

Split split_walk(const CoreCoord& grid, uint32_t total_tiles, uint32_t num_cores) {
    Split split;
    split.all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, grid, true);
    const auto cores = tt::tt_metal::corerange_to_cores(split.all_cores, std::nullopt, true);
    const auto lengths = range_lengths(total_tiles, num_cores);
    uint32_t start = 0;
    for (size_t i = 0; i < cores.size() && i < lengths.size(); ++i) {
        split.assignment.push_back({cores[i], start, lengths[i]});
        start += lengths[i];
        split.core_tiles_max = std::max(split.core_tiles_max, lengths[i]);
    }
    TT_FATAL(start == total_tiles, "aten_where: the split covers {} of {} tiles", start, total_tiles);
    return split;
}

uint32_t page_of(uint32_t k, uint32_t walk_order, uint32_t mat, uint32_t ht, uint32_t wt) {
    const auto c = walk_coords(k, walk_order, mat, ht, wt);
    return ((c[0] * ht) + c[1]) * wt + c[2];
}

uint32_t declustered_cores(
    uint32_t num_cores, uint32_t walk_order, uint32_t mat, uint32_t ht, uint32_t wt, uint32_t num_banks) {
    const uint32_t total_tiles = mat * ht * wt;
    auto start_banks = [&](uint32_t n) {
        std::set<uint32_t> banks;
        uint32_t start = 0;
        for (uint32_t length : range_lengths(total_tiles, n)) {
            banks.insert(page_of(start, walk_order, mat, ht, wt) % num_banks);
            start += length;
        }
        return static_cast<uint32_t>(banks.size());
    };
    if (2 * start_banks(num_cores) >= std::min(num_banks, num_cores)) {
        return num_cores;
    }
    const int64_t low = std::max<int64_t>(static_cast<int64_t>(num_cores) - num_banks, 0);
    for (int64_t n = static_cast<int64_t>(num_cores) - 1; n > low; --n) {
        const auto un = static_cast<uint32_t>(n);
        if (start_banks(un) >= std::min(num_banks, un)) {
            return un;
        }
    }
    return num_cores;
}

int64_t py_mod(int64_t a, int64_t b) { return ((a % b) + b) % b; }

std::optional<Split> affine_split_at(
    uint32_t gx,
    uint32_t gy,
    uint32_t num_cores,
    uint32_t core_tiles_max,
    uint32_t walk_order,
    uint32_t mat,
    uint32_t ht,
    uint32_t wt,
    const DramAnchors& dram) {
    uint32_t seg_len = wt;
    uint32_t stride = 1;
    if (walk_order == aw::WALK_H_INNER) {
        seg_len = ht;
        stride = wt;
    } else if (walk_order == aw::WALK_MAT_INNER) {
        seg_len = mat;
        stride = ht * wt;
    }
    const uint32_t num_banks = dram.num_banks;
    const uint32_t total_tiles = mat * ht * wt;
    const uint32_t num_segs = total_tiles / seg_len;
    if (num_banks == 0 || stride % num_banks != 0 || dram.anchor0.size() != num_banks ||
        dram.anchor1.size() != num_banks || seg_len < core_tiles_max ||
        static_cast<uint64_t>(num_segs) * tt::div_up(seg_len, core_tiles_max) > num_cores) {
        return std::nullopt;
    }
    auto cost = [&](uint32_t bank, const CoreCoord& core) {
        int64_t c = 0;
        for (const auto* a : {&dram.anchor0, &dram.anchor1}) {
            const CoreCoord& anchor = (*a)[bank];
            c += py_mod(static_cast<int64_t>(core.x) - static_cast<int64_t>(anchor.x), gx) +
                 py_mod(static_cast<int64_t>(core.y) - static_cast<int64_t>(anchor.y), gy);
        }
        return c;
    };
    std::vector<CoreCoord> cores;
    cores.reserve(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        cores.emplace_back(i % gx, i / gx);
    }
    std::vector<uint32_t> seg_bank(num_segs);
    for (uint32_t j = 0; j < num_segs; ++j) {
        seg_bank[j] = page_of(j * seg_len, walk_order, mat, ht, wt) % num_banks;
    }
    const uint32_t need = tt::div_up(seg_len, core_tiles_max);
    std::vector<std::tuple<int64_t, uint32_t, uint32_t>> pairs;
    pairs.reserve(static_cast<size_t>(num_cores) * num_segs);
    for (uint32_t ci = 0; ci < num_cores; ++ci) {
        for (uint32_t j = 0; j < num_segs; ++j) {
            pairs.emplace_back(cost(seg_bank[j], cores[ci]), ci, j);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    std::map<uint32_t, uint32_t> owner;
    std::vector<uint32_t> count(num_segs, 0);
    for (const auto& [c, ci, j] : pairs) {
        if (!owner.contains(ci) && count[j] < need) {
            owner[ci] = j;
            count[j] += 1;
        }
    }
    std::vector<std::pair<int64_t, uint32_t>> order;
    order.reserve(owner.size());
    for (const auto& [ci, j] : owner) {
        order.emplace_back(cost(seg_bank[j], cores[ci]), ci);
    }
    std::sort(order.begin(), order.end());
    std::vector<std::vector<uint32_t>> by_seg(num_segs);
    for (const auto& [c, ci] : order) {
        by_seg[owner[ci]].push_back(ci);
    }
    Split split;
    for (uint32_t j = 0; j < num_segs; ++j) {
        const auto& seg_cores = by_seg[j];
        const auto n_cores = static_cast<uint64_t>(seg_cores.size());
        TT_FATAL(n_cores > 0, "aten_where: segment {} of the bank-affine split has no core", j);
        const uint64_t base = seg_len / n_cores;
        const uint64_t rem = seg_len % n_cores;
        uint32_t start = j * seg_len;
        for (uint64_t i = 0; i < n_cores; ++i) {
            const auto n = static_cast<uint32_t>(base + (((i + 1) * rem) / n_cores) - ((i * rem) / n_cores));
            split.assignment.push_back({cores[seg_cores[i]], start, n});
            start += n;
            split.core_tiles_max = std::max(split.core_tiles_max, n);
        }
    }
    std::vector<CoreRange> ranges;
    ranges.reserve(owner.size());
    for (const auto& [ci, j] : owner) {
        ranges.emplace_back(cores[ci], cores[ci]);
    }
    split.all_cores = CoreRangeSet(ranges).merge_ranges();
    return split;
}

const DramAnchors& dram_anchors(int device_id, tt::tt_metal::IDevice* device) {
    static std::map<int, DramAnchors> cache;
    auto it = cache.find(device_id);
    if (it == cache.end()) {
        DramAnchors anchors;
        anchors.num_banks = device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        anchors.anchor0 = device->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::NOC_0);
        anchors.anchor1 = device->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::NOC_1);
        it = cache.emplace(device_id, std::move(anchors)).first;
    }
    return it->second;
}

Plan build_plan(const PlanInputs& in, tt::tt_metal::IDevice* device) {
    const auto& out = in.out_shape;
    TT_FATAL(!out.empty(), "aten_where: the output shape has rank 0");
    Plan plan;
    for (size_t x = 0; x < 3; ++x) {
        plan.modes[x] = operand_mode(in.kinds[x], in.operand_shapes[x]);
    }
    const std::array<uint32_t, 3> page_bytes{in.cond_page_bytes, in.value_page_bytes, in.value_page_bytes};

    // Tile index space: rank 1 counts as (1, W).
    uint32_t mat = 1;
    for (size_t i = 0; i + 2 < out.size(); ++i) {
        mat *= out[i];
    }
    plan.tensor_mat = mat;
    plan.tensor_ht = out.size() > 1 ? tt::div_up(out[out.size() - 2], tt::constants::TILE_HEIGHT) : 1;
    plan.tensor_wt = tt::div_up(out.back(), tt::constants::TILE_WIDTH);
    const uint32_t total_tiles = plan.tensor_mat * plan.tensor_ht * plan.tensor_wt;
    TT_FATAL(total_tiles > 0, "aten_where: the output has no tiles");
    lead_map(in, plan.lead_sizes, plan.lead_strides);

    const CoreCoord grid{in.grid_x, in.grid_y};
    Split split = split_walk(grid, total_tiles, std::min(in.grid_x * in.grid_y, total_tiles));
    plan.walk_order = choose_walk_order(
        plan.modes,
        page_bytes,
        plan.lead_sizes,
        plan.lead_strides,
        plan.tensor_ht,
        plan.tensor_wt,
        split.core_tiles_max);

    bool affine = false;
    if (in.all_dram) {
        const DramAnchors& dram = dram_anchors(in.device_id, device);
        const auto num_cores = static_cast<uint32_t>(split.assignment.size());
        for (uint32_t tiles_max = split.core_tiles_max; tiles_max <= split.core_tiles_max + AFFINITY_SLACK_TILES;
             ++tiles_max) {
            auto a = affine_split_at(
                in.grid_x,
                in.grid_y,
                num_cores,
                tiles_max,
                plan.walk_order,
                plan.tensor_mat,
                plan.tensor_ht,
                plan.tensor_wt,
                dram);
            if (a.has_value()) {
                split = std::move(*a);
                affine = true;
                break;
            }
        }
        if (!affine) {
            const uint32_t n = declustered_cores(
                num_cores, plan.walk_order, plan.tensor_mat, plan.tensor_ht, plan.tensor_wt, dram.num_banks);
            if (n != num_cores) {
                split = split_walk(grid, total_tiles, n);
            }
        }
    }
    plan.all_cores = split.all_cores;
    plan.assignment = std::move(split.assignment);
    plan.core_tiles_max = split.core_tiles_max;

    // Split reader.
    std::array<uint32_t, 3> batch_runs{1, 1, 1};
    if (plan.walk_order == aw::WALK_MAT_INNER) {
        for (size_t x = 0; x < 3; ++x) {
            batch_runs[x] = std::min(lead_reuse(plan.lead_sizes, plan.lead_strides[x]), plan.core_tiles_max);
        }
    }
    for (uint32_t x : noc1_operands(plan.modes, page_bytes, in.value_page_bytes, batch_runs)) {
        plan.modes[x] = aw::MODE_STREAM_NOC1;
    }

    // Block knobs.
    uint32_t stream_bytes_per_tile = in.value_page_bytes;
    uint32_t reads_per_tile = 0;
    for (size_t x = 0; x < 3; ++x) {
        if (plan.modes[x] != aw::MODE_ELEMENT && plan.modes[x] != aw::MODE_NUMBER) {
            stream_bytes_per_tile += page_bytes[x];
            reads_per_tile += 1;
        }
    }
    const uint32_t block_tiles_cap = CB_L1_BUDGET_BYTES / (2 * stream_bytes_per_tile);
    plan.block_tiles = std::min(plan.core_tiles_max, block_tiles_cap);
    TT_FATAL(plan.block_tiles > 0, "aten_where: a tile of every streaming operand does not fit the CB budget");
    plan.cb_depth = tt::div_up(plan.core_tiles_max, plan.block_tiles) > 1 ? 2 : 1;
    plan.push_tiles =
        std::min({PUSH_TILES, plan.block_tiles, NOC_MAX_TRANSACTION_ID_COUNT / std::max(reads_per_tile, 1U)});
    plan.stream_pages = plan.cb_depth * plan.block_tiles;
    plan.dest_block = 1;  // DEST_BLOCK_TILES: one output tile per DEST window

    const uint32_t h = out.size() > 1 ? out[out.size() - 2] : 1;
    const uint32_t w = out.back();
    plan.valid_rows_last =
        (h % tt::constants::TILE_HEIGHT) != 0 ? h % tt::constants::TILE_HEIGHT : tt::constants::TILE_HEIGHT;
    plan.valid_cols_last =
        (w % tt::constants::TILE_WIDTH) != 0 ? w % tt::constants::TILE_WIDTH : tt::constants::TILE_WIDTH;
    return plan;
}

struct PlanInputsLess {
    bool operator()(const PlanInputs& l, const PlanInputs& r) const {
        return std::tie(
                   l.out_shape,
                   l.operand_shapes,
                   l.kinds,
                   l.cond_page_bytes,
                   l.value_page_bytes,
                   l.all_dram,
                   l.grid_x,
                   l.grid_y,
                   l.device_id) <
               std::tie(
                   r.out_shape,
                   r.operand_shapes,
                   r.kinds,
                   r.cond_page_bytes,
                   r.value_page_bytes,
                   r.all_dram,
                   r.grid_x,
                   r.grid_y,
                   r.device_id);
    }
};

}  // namespace

std::array<uint32_t, 3> walk_coords(uint32_t k, uint32_t walk_order, uint32_t mat, uint32_t ht, uint32_t wt) {
    if (walk_order == ::aten_where::WALK_W_INNER) {
        return {k / (ht * wt), (k / wt) % ht, k % wt};
    }
    if (walk_order == ::aten_where::WALK_H_INNER) {
        return {k / (ht * wt), k % ht, (k / ht) % wt};
    }
    TT_FATAL(walk_order == ::aten_where::WALK_MAT_INNER, "aten_where: unknown walk order {}", walk_order);
    return {k % mat, k / (mat * wt), (k / mat) % wt};
}

std::vector<uint32_t> lead_tail(const Plan& plan, uint32_t m) {
    const size_t n = plan.lead_sizes.size();
    std::vector<uint32_t> digits(n);
    for (size_t d = n; d-- > 0;) {
        digits[d] = m % plan.lead_sizes[d];
        m /= plan.lead_sizes[d];
    }
    std::vector<uint32_t> tail = digits;
    for (size_t x = 0; x < 3; ++x) {
        uint32_t idx = 0;
        for (size_t d = 0; d < n; ++d) {
            idx += digits[d] * plan.lead_strides[x][d];
        }
        tail.push_back(idx);
    }
    return tail;
}

const Plan& solve_plan(const PlanInputs& inputs, tt::tt_metal::IDevice* device) {
    static std::mutex mutex;
    static std::map<PlanInputs, Plan, PlanInputsLess> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = memo.find(inputs);
    if (it == memo.end()) {
        it = memo.emplace(inputs, build_plan(inputs, device)).first;
    }
    return it->second;
}

}  // namespace ttnn::operations::aten_where::planner
