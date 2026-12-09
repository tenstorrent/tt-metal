// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_planner.hpp"

#include <algorithm>
#include <optional>
#include <set>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/work_split.hpp>

#include "kernels/aten_cat_args.hpp"

namespace ttnn::operations::aten_cat {

using namespace tt::tt_metal;

namespace {

constexpr uint64_t kPlannerTile = tt::constants::TILE_HEIGHT;

using PlannerShape = std::vector<uint64_t>;

// The kept inputs' shapes, a rank-1 (W,) viewed as (1, W) (then dim 1).
std::vector<PlannerShape> planner_shapes(const std::vector<Tensor>& kept, uint32_t& d) {
    std::vector<PlannerShape> shapes;
    shapes.reserve(kept.size());
    for (const Tensor& t : kept) {
        const auto& s = t.logical_shape();
        PlannerShape v;
        if (s.rank() == 1) {
            v.push_back(1);
        }
        for (size_t i = 0; i < s.rank(); ++i) {
            v.push_back(s[static_cast<int32_t>(i)]);
        }
        shapes.push_back(std::move(v));
    }
    if (kept[0].logical_shape().rank() == 1) {
        d = 1;
    }
    return shapes;
}

uint64_t planner_prod(const PlannerShape& s, size_t begin, size_t end) {
    uint64_t p = 1;
    for (size_t i = begin; i < end; ++i) {
        p *= s[i];
    }
    return p;
}

struct PlannerBankClasses {
    uint32_t banks = 0;
    std::vector<BankClass> classes;  // x0, cols, mask, count
};

std::optional<PlannerBankClasses> planner_bank_classes(const CoreCoord& grid, IDevice* device) {
    const auto homes_cores = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
    std::vector<uint32_t> homes_per_bank;
    homes_per_bank.reserve(homes_cores.size());
    for (const auto& c : homes_cores) {
        homes_per_bank.push_back(static_cast<uint32_t>(c.x));
    }
    const auto banks = static_cast<uint32_t>(homes_per_bank.size());
    const std::set<uint32_t> home_set(homes_per_bank.begin(), homes_per_bank.end());
    const std::vector<uint32_t> homes(home_set.begin(), home_set.end());
    if (homes.size() < 2 || homes.size() > ::aten_cat::MAX_BANK_CLASSES || banks > 32 || homes.back() >= grid.x) {
        return std::nullopt;
    }
    std::vector<uint32_t> bounds{0};
    bounds.insert(bounds.end(), homes.begin() + 1, homes.end());
    bounds.push_back(static_cast<uint32_t>(grid.x));
    PlannerBankClasses result;
    result.banks = banks;
    for (size_t h = 0; h < homes.size(); ++h) {
        BankClass c;
        c.x0 = bounds[h];
        c.cols = bounds[h + 1] - bounds[h];
        for (uint32_t b = 0; b < banks; ++b) {
            if (homes_per_bank[b] == homes[h]) {
                c.mask |= 1u << b;
                ++c.count;
            }
        }
        result.classes.push_back(c);
    }
    return result;
}

}  // namespace

AtenCatPlan plan_aten_cat(const std::vector<Tensor>& kept, uint32_t dim, const Tensor& output) {
    TT_FATAL(!kept.empty(), "aten_cat: no input has elements");
    AtenCatPlan plan;

    // Tags (aten_cat.py INPUT_TAGGERS) on the kept shapes.
    const uint32_t orig_rank = kept[0].logical_shape().rank();
    const bool cat_w = dim == orig_rank - 1;
    const bool cat_h = !cat_w && dim + 2 == orig_rank;
    uint32_t d = dim;
    const std::vector<PlannerShape> shapes = planner_shapes(kept, d);
    const size_t rank = shapes[0].size();

    bool dim_aligned = true;
    if (cat_w || cat_h) {
        for (const auto& s : shapes) {
            dim_aligned = dim_aligned && s[d] % kPlannerTile == 0;
        }
    }
    const uint64_t tag_h = shapes[0][rank - 2];
    const uint64_t tag_w = shapes[0][rank - 1];
    bool across_aligned = true;
    if (cat_w) {
        across_aligned = tag_h % kPlannerTile == 0;
    } else if (cat_h) {
        across_aligned = tag_w % kPlannerTile == 0;
    } else {
        across_aligned = tag_h % kPlannerTile == 0 && tag_w % kPlannerTile == 0;
    }

    if (dim_aligned) {
        plan.regime = ::aten_cat::regime::TILE_RUNS;
    } else {
        plan.regime = cat_h ? ::aten_cat::regime::ASSEMBLE_H : ::aten_cat::regime::ASSEMBLE_W;
    }
    const bool tile_runs = plan.regime == ::aten_cat::regime::TILE_RUNS;
    plan.mask_padding = !tile_runs || !across_aligned;

    plan.tile_bytes = static_cast<uint32_t>(output.buffer()->page_size());
    plan.elem_bytes = output.element_size();

    PlannerShape out = shapes[0];
    out[d] = 0;
    for (const auto& s : shapes) {
        out[d] += s[d];
    }
    const uint64_t out_h = out[rank - 2];
    const uint64_t out_w = out[rank - 1];
    const uint64_t ht = tt::div_up(out_h, kPlannerTile);
    const uint64_t wt = tt::div_up(out_w, kPlannerTile);

    uint64_t group_count = 0;
    uint64_t total_tiles = 0;
    if (tile_runs) {
        if (d + 2 < rank) {  // outer
            group_count = planner_prod(out, 0, d);
            const uint64_t inner = planner_prod(out, d + 1, rank - 2) * ht * wt;
            for (const auto& s : shapes) {
                plan.runs.push_back(static_cast<uint32_t>(s[d] * inner));
            }
        } else if (d + 2 == rank) {  // h
            group_count = planner_prod(out, 0, rank - 2);
            for (const auto& s : shapes) {
                plan.runs.push_back(static_cast<uint32_t>((s[d] / kPlannerTile) * wt));
            }
        } else {  // w
            group_count = planner_prod(out, 0, rank - 2) * ht;
            for (const auto& s : shapes) {
                plan.runs.push_back(static_cast<uint32_t>(s[d] / kPlannerTile));
            }
        }
        uint64_t run_out = 0;
        for (uint32_t r : plan.runs) {
            run_out += r;
        }
        plan.run_out = static_cast<uint32_t>(run_out);
        total_tiles = group_count * run_out;
    } else {
        TT_FATAL(rank >= 2 && (d + 2 == rank || d + 1 == rank), "assemble serves cat_dim h and w");
        uint64_t off = 0;
        for (const auto& s : shapes) {
            plan.along.push_back(static_cast<uint32_t>(s[d]));
            plan.offs.push_back(static_cast<uint32_t>(off));
            off += s[d];
        }
        plan.total_along = static_cast<uint32_t>(off);
        const uint64_t matrices = planner_prod(out, 0, rank - 2);
        if (d + 2 == rank) {
            group_count = matrices;
            plan.out_along_tiles = static_cast<uint32_t>(ht);
            plan.inner = static_cast<uint32_t>(wt);
        } else {
            group_count = matrices * ht;
            plan.out_along_tiles = static_cast<uint32_t>(wt);
            plan.inner = 1;
        }
        total_tiles = group_count * plan.out_along_tiles * plan.inner;
    }

    plan.ht_count = static_cast<uint32_t>(ht);
    plan.wt_count = static_cast<uint32_t>(wt);
    plan.valid_rows_last = static_cast<uint32_t>(out_h - (kPlannerTile * (ht - 1)));
    plan.valid_cols_last = static_cast<uint32_t>(out_w - (kPlannerTile * (wt - 1)));
    TT_FATAL(
        total_tiles == output.buffer()->num_pages(),
        "aten_cat: {} output pages planned, the output holds {}",
        total_tiles,
        output.buffer()->num_pages());
    plan.total_tiles = static_cast<uint32_t>(total_tiles);

    // Contiguous row-wise split (MIN_TILES_PER_CORE = 1).
    const CoreCoord grid = output.device()->compute_with_storage_grid_size();
    plan.grid_x = static_cast<uint32_t>(grid.x);
    const auto num_cores = static_cast<uint32_t>(std::min<uint64_t>(grid.x * grid.y, total_tiles));
    plan.base_tiles = plan.total_tiles / num_cores;
    plan.extra_tiles = plan.total_tiles % num_cores;
    plan.core_set = num_cores_to_corerangeset(num_cores, grid, /*row_wise=*/true);

    // DRAM bank classes and the bank-affine split (tile_runs only; WRITE_NOCS_BY_BANK is off).
    std::optional<PlannerBankClasses> bank_classes;
    if (tile_runs && output.memory_config().buffer_type() == BufferType::DRAM) {
        bank_classes = planner_bank_classes(grid, static_cast<IDevice*>(output.device()));
    }
    if (bank_classes.has_value()) {
        const uint32_t banks = bank_classes->banks;
        plan.banks = banks;
        for (size_t h = 0; h < bank_classes->classes.size(); ++h) {
            plan.classes[h] = bank_classes->classes[h];
        }
        bool aligned = std::all_of(plan.runs.begin(), plan.runs.end(), [&](uint32_t r) { return r % banks == 0; });
        if (!aligned && group_count == 1) {
            aligned = true;
            uint64_t prefix = 0;
            for (uint32_t r : plan.runs) {
                aligned = aligned && prefix % banks == 0;
                prefix += r;
            }
        }
        if (aligned) {
            plan.bank_split = true;
            const uint32_t cycles = plan.total_tiles / banks;
            const uint32_t rest = plan.total_tiles % banks;
            std::vector<CoreRange> ranges;
            for (size_t h = 0; h < bank_classes->classes.size(); ++h) {
                BankClass& c = plan.classes[h];
                uint32_t pages = cycles * c.count;
                for (uint32_t b = 0; b < rest; ++b) {
                    pages += (c.mask >> b) & 1u;
                }
                const uint32_t used = std::min<uint32_t>(c.cols * static_cast<uint32_t>(grid.y), pages);
                if (used != 0) {
                    c.base = pages / used;
                    c.extra = pages % used;
                }
                const uint32_t full_rows = used / c.cols;
                const uint32_t part = used % c.cols;
                if (full_rows != 0) {
                    ranges.emplace_back(CoreCoord(c.x0, 0), CoreCoord(c.x0 + c.cols - 1, full_rows - 1));
                }
                if (part != 0) {
                    ranges.emplace_back(CoreCoord(c.x0, full_rows), CoreCoord(c.x0 + part - 1, full_rows));
                }
            }
            plan.core_set = CoreRangeSet(ranges).merge_ranges();
        }
    }

    plan.writer_zeros = tile_runs ? plan.mask_padding : plan.regime == ::aten_cat::regime::ASSEMBLE_H;
    const bool one_block_per_core = plan.base_tiles + (plan.extra_tiles != 0 ? 1u : 0u) <= ::aten_cat::BLOCK_TILES;
    plan.writer_shares = !tile_runs && one_block_per_core;
    TT_FATAL(
        !(plan.writer_shares && plan.regime == ::aten_cat::regime::ASSEMBLE_H) || ::aten_cat::CB_DEPTH_BLOCKS >= 2,
        "aten_cat: CB_DEPTH_BLOCKS {} < 2",
        ::aten_cat::CB_DEPTH_BLOCKS);

    plan.staging_tiles = ::aten_cat::STAGING_SOURCES_PER_TILE * ::aten_cat::BLOCK_TILES;
    plan.staging_cb_tiles =
        tile_runs ? 0 : plan.staging_tiles + (plan.regime == ::aten_cat::regime::ASSEMBLE_W ? 1u : 0u);
    return plan;
}

}  // namespace ttnn::operations::aten_cat
