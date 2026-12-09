// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_planner.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <set>
#include <utility>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/work_split.hpp>

namespace ttnn::operations::aten_cat {

using namespace tt::tt_metal;

namespace {

constexpr uint64_t kTileHeight = tt::constants::TILE_HEIGHT;
constexpr uint64_t kTileWidth = tt::constants::TILE_WIDTH;
// A class's banks are the bits of one uint32 mask (the Python's `banks > 32` bound).
constexpr uint32_t kMaxMaskBanks = std::numeric_limits<uint32_t>::digits;

// Size i of a kept input in the planner's view, where a rank-1 (W,) is (1, W).
uint64_t view_size(const Tensor& t, uint32_t i) {
    const ttnn::Shape& shape = t.logical_shape();
    if (shape.rank() == 1) {
        return i == 0 ? 1 : shape[0];
    }
    return shape[static_cast<int32_t>(i)];
}

// The device a plan is solved for: its worker grid and its DRAM bank classes follow from it alone. A mesh is told apart
// by its address, its id and its shape (a reshape keeps the id and may change the reference device), and the grid is
// compared too.
struct DeviceKey {
    const tt::tt_metal::distributed::MeshDevice* mesh = nullptr;
    int id = 0;
    std::optional<tt::tt_metal::distributed::MeshShape> shape;
    CoreCoord grid;
};

DeviceKey device_key(const tt::tt_metal::distributed::MeshDevice* mesh, const CoreCoord& grid) {
    return DeviceKey{.mesh = mesh, .id = mesh->id(), .shape = mesh->shape(), .grid = grid};
}

bool same_device(const DeviceKey& key, const tt::tt_metal::distributed::MeshDevice* mesh, const CoreCoord& grid) {
    return key.mesh == mesh && key.id == mesh->id() && key.shape == mesh->shape() && key.grid == grid;
}

// The DRAM bank classes of a device (aten_cat_args.hpp class_field): each DRAM bank's optimal worker column (NoC0) is
// the logical column just east of the bank's DRAM column. Class h = the banks of the h-th such home column and the
// logical columns from it to the next home column (class 0 from column 0). `found` false with fewer than 2 or more than
// MAX_BANK_CLASSES DRAM columns.
struct DeviceBankClasses {
    DeviceKey device;
    bool found = false;
    uint32_t banks = 1;
    uint32_t num_classes = 0;
    std::array<BankClass, ::aten_cat::MAX_BANK_CLASSES> classes{};  // x0, cols, mask and count; the split's fields 0
};

DeviceBankClasses query_bank_classes(const tt::tt_metal::distributed::MeshDevice* mesh, const CoreCoord& grid) {
    DeviceBankClasses result;
    result.device = device_key(mesh, grid);
    const IDevice* device = mesh;  // the reference device's assignment, the Python's device query
    const std::vector<CoreCoord> homes_cores = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
    std::vector<uint32_t> homes_per_bank;
    homes_per_bank.reserve(homes_cores.size());
    for (const CoreCoord& core : homes_cores) {
        homes_per_bank.push_back(static_cast<uint32_t>(core.x));
    }
    const auto banks = static_cast<uint32_t>(homes_per_bank.size());
    const std::set<uint32_t> home_set(homes_per_bank.begin(), homes_per_bank.end());
    const std::vector<uint32_t> homes(home_set.begin(), home_set.end());
    if (homes.size() < 2 || homes.size() > ::aten_cat::MAX_BANK_CLASSES || banks > kMaxMaskBanks ||
        homes.back() >= grid.x) {
        return result;
    }
    result.found = true;
    result.banks = banks;
    result.num_classes = static_cast<uint32_t>(homes.size());
    for (size_t h = 0; h < homes.size(); ++h) {
        BankClass& c = result.classes[h];
        c.x0 = h == 0 ? 0 : homes[h];
        c.cols = (h + 1 < homes.size() ? homes[h + 1] : static_cast<uint32_t>(grid.x)) - c.x0;
        for (uint32_t b = 0; b < banks; ++b) {
            if (homes_per_bank[b] == homes[h]) {
                c.mask |= 1u << b;
                ++c.count;
            }
        }
    }
    return result;
}

// A device's bank classes: per-device state, queried on the thread's first tile_runs cat into DRAM on that device and
// kept (its DRAM banks and its worker grid do not change), so no later solve queries the device.
const DeviceBankClasses& bank_classes_of(const tt::tt_metal::distributed::MeshDevice* mesh, const CoreCoord& grid) {
    thread_local DeviceBankClasses cached;
    if (!same_device(cached.device, mesh, grid)) {
        cached = query_bank_classes(mesh, grid);
    }
    return cached;
}

// The device's bank classes into the plan, and the bank-affine split: chosen when every input page sits in its output
// page's bank (run lengths, or with one group the prefixes, multiples of the bank count), so each core reads and writes
// only its own column's banks. Class h's pages (p mod banks in its mask) over its first `used` cores, ±1 page.
void plan_bank_split(AtenCatPlan& plan, const DeviceBankClasses& device_classes, uint64_t group_count) {
    plan.banks = device_classes.banks;
    plan.num_classes = device_classes.num_classes;
    plan.classes = device_classes.classes;
    const uint32_t banks = plan.banks;
    bool aligned = std::all_of(plan.runs.begin(), plan.runs.end(), [banks](uint32_t r) { return r % banks == 0; });
    if (!aligned && group_count == 1) {
        aligned = true;
        uint64_t prefix = 0;
        for (const uint32_t r : plan.runs) {
            aligned = aligned && prefix % banks == 0;
            prefix += r;
        }
    }
    if (!aligned) {
        return;
    }
    plan.bank_split = true;
    const uint32_t cycles = plan.total_tiles / banks;
    const uint32_t rest = plan.total_tiles % banks;
    for (uint32_t h = 0; h < plan.num_classes; ++h) {
        BankClass& c = plan.classes[h];
        uint32_t pages = cycles * c.count;
        for (uint32_t b = 0; b < rest; ++b) {
            pages += (c.mask >> b) & 1u;
        }
        c.used = std::min<uint32_t>(c.cols * static_cast<uint32_t>(plan.grid.y), pages);
        if (c.used != 0) {
            c.base = pages / c.used;
            c.extra = pages % c.used;
        }
    }
}

// The reader's common runtime args with every input-address slot 0 (AtenCatPlan::reader_values).
std::vector<uint32_t> reader_common_values(const AtenCatPlan& plan) {
    const bool tile_runs = plan.regime == ::aten_cat::regime::TILE_RUNS;
    const size_t n_inputs = tile_runs ? plan.runs.size() : plan.along.size();
    const uint32_t table = tile_runs ? static_cast<uint32_t>(::aten_cat::tile_runs_arg::TABLE)
                                     : static_cast<uint32_t>(::aten_cat::assemble_arg::TABLE);
    const uint32_t stride = tile_runs ? ::aten_cat::TABLE_STRIDE : ::aten_cat::ASSEMBLE_TABLE_STRIDE;
    std::vector<uint32_t> args(table + (stride * n_inputs), 0u);
    args[::aten_cat::common_arg::N_INPUTS] = static_cast<uint32_t>(n_inputs);
    args[::aten_cat::common_arg::HT] = plan.ht_count;
    args[::aten_cat::common_arg::WT] = plan.wt_count;
    args[::aten_cat::common_arg::VALID_ROWS_LAST] = plan.valid_rows_last;
    args[::aten_cat::common_arg::VALID_COLS_LAST] = plan.valid_cols_last;
    args[::aten_cat::common_arg::GRID_X] = static_cast<uint32_t>(plan.grid.x);
    args[::aten_cat::common_arg::BASE_TILES] = plan.base_tiles;
    args[::aten_cat::common_arg::EXTRA_TILES] = plan.extra_tiles;
    if (tile_runs) {
        args[::aten_cat::tile_runs_arg::RUN_OUT] = plan.run_out;
        args[::aten_cat::tile_runs_arg::BANKS] = plan.banks;
        for (uint32_t h = 0; h < ::aten_cat::MAX_BANK_CLASSES; ++h) {
            const BankClass& c = plan.classes[h];
            const uint32_t at = ::aten_cat::tile_runs_arg::CLASS + (::aten_cat::CLASS_STRIDE * h);
            args[at + ::aten_cat::class_field::FIRST_COLUMN] = c.x0;
            args[at + ::aten_cat::class_field::COLUMNS] = c.cols;
            args[at + ::aten_cat::class_field::PAGES_PER_CORE] = c.base;
            args[at + ::aten_cat::class_field::CORES_WITH_EXTRA] = c.extra;
            args[at + ::aten_cat::class_field::BANK_MASK] = c.mask;
            args[at + ::aten_cat::class_field::BANK_COUNT] = c.count;
        }
        for (size_t k = 0; k < n_inputs; ++k) {
            args[table + (stride * k) + ::aten_cat::run_record::RUN_PAGES] = plan.runs[k];
        }
    } else {
        args[::aten_cat::assemble_arg::OUT_ALONG_TILES] = plan.out_along_tiles;
        args[::aten_cat::assemble_arg::INNER] = plan.inner;
        args[::aten_cat::assemble_arg::TOTAL_ALONG] = plan.total_along;
        for (size_t k = 0; k < n_inputs; ++k) {
            args[table + (stride * k) + ::aten_cat::assemble_record::ALONG_DIM] = plan.along[k];
            args[table + (stride * k) + ::aten_cat::assemble_record::DIM_OFFSET] = plan.offs[k];
        }
    }
    return args;
}

// The Python planner proper: what create_program_descriptor derives from the kept shapes, dim, the output's buffer type
// and the device.
AtenCatPlan solve_plan(
    const std::vector<Tensor>& kept,
    uint32_t dim,
    BufferType output_buffer_type,
    const tt::tt_metal::distributed::MeshDevice* mesh,
    const CoreCoord& grid) {
    const Tensor& first = kept.front();
    AtenCatPlan plan;

    // Tags (aten_cat.py INPUT_TAGGERS) on the kept shapes; a rank-1 (W,) is viewed as (1, W), its dim 0 as dim 1.
    const auto orig_rank = static_cast<uint32_t>(first.logical_shape().rank());
    const bool cat_w = dim + 1 == orig_rank;
    const bool cat_h = dim + 2 == orig_rank;
    const uint32_t rank = std::max<uint32_t>(orig_rank, 2);
    const uint32_t d = orig_rank == 1 ? 1 : dim;

    std::vector<uint64_t> out(rank);  // the output's shape, in the same view
    for (uint32_t i = 0; i < rank; ++i) {
        out[i] = view_size(first, i);
    }
    out[d] = 0;
    bool dim_aligned = true;  // dim_alignment: an outer dim always is
    for (const Tensor& t : kept) {
        const uint64_t size = view_size(t, d);
        out[d] += size;
        if (cat_w) {
            dim_aligned = dim_aligned && size % kTileWidth == 0;
        } else if (cat_h) {
            dim_aligned = dim_aligned && size % kTileHeight == 0;
        }
    }
    const uint64_t in_h = view_size(first, rank - 2);
    const uint64_t in_w = view_size(first, rank - 1);
    bool across_aligned = true;  // alignment: the output's last two dims other than dim, on kept[0]
    if (cat_w) {
        across_aligned = in_h % kTileHeight == 0;
    } else if (cat_h) {
        across_aligned = in_w % kTileWidth == 0;
    } else {
        across_aligned = in_h % kTileHeight == 0 && in_w % kTileWidth == 0;
    }

    // tile_runs iff whole tiles move along dim; else assemble along the cat dim (an outer dim is never non_aligned).
    if (dim_aligned) {
        plan.regime = ::aten_cat::regime::TILE_RUNS;
    } else {
        plan.regime = cat_h ? ::aten_cat::regime::ASSEMBLE_H : ::aten_cat::regime::ASSEMBLE_W;
    }
    const bool tile_runs = plan.regime == ::aten_cat::regime::TILE_RUNS;
    // assemble always masks (its valid counts are runtime args); tile_runs only when there is padding across dim
    plan.mask_padding = !tile_runs || !across_aligned;

    auto prod = [&out](uint32_t begin, uint32_t end) {
        uint64_t p = 1;
        for (uint32_t i = begin; i < end; ++i) {
            p *= out[i];
        }
        return p;
    };
    const uint64_t out_h = out[rank - 2];
    const uint64_t out_w = out[rank - 1];
    const uint64_t ht = tt::div_up(out_h, kTileHeight);  // each (..., H, W) image is tile-padded on its own
    const uint64_t wt = tt::div_up(out_w, kTileWidth);

    uint64_t group_count = 0;
    uint64_t total_tiles = 0;
    if (tile_runs) {
        // Output page g·run_out + prefix_k + i is input k's page g·run_k + i.
        uint64_t run_out = 0;
        plan.runs.reserve(kept.size());
        if (d + 2 < rank) {  // outer: each input is a run of whole matrices per group
            group_count = prod(0, d);
            const uint64_t inner = prod(d + 1, rank - 2) * ht * wt;
            for (const Tensor& t : kept) {
                plan.runs.push_back(static_cast<uint32_t>(view_size(t, d) * inner));
            }
        } else if (d + 2 == rank) {  // h: per matrix, input k's tile rows follow input k-1's
            group_count = prod(0, rank - 2);
            for (const Tensor& t : kept) {
                plan.runs.push_back(static_cast<uint32_t>((view_size(t, d) / kTileHeight) * wt));
            }
        } else {  // w: per tile row, input k's tile columns follow input k-1's
            group_count = prod(0, rank - 2) * ht;
            for (const Tensor& t : kept) {
                plan.runs.push_back(static_cast<uint32_t>(view_size(t, d) / kTileWidth));
            }
        }
        for (const uint32_t run : plan.runs) {
            run_out += run;
        }
        plan.run_out = static_cast<uint32_t>(run_out);
        total_tiles = group_count * run_out;
    } else {
        // Output page (g·out_along_tiles + t)·inner + j covers positions [32t, 32t + 32) along dim; input k's positions
        // [0, along_k) land at [off_k, off_k + along_k).
        TT_FATAL(d + 2 == rank || d + 1 == rank, "aten_cat: assemble serves cat_dim h and w");
        plan.along.reserve(kept.size());
        plan.offs.reserve(kept.size());
        uint64_t off = 0;
        for (const Tensor& t : kept) {
            const uint64_t size = view_size(t, d);
            plan.along.push_back(static_cast<uint32_t>(size));
            plan.offs.push_back(static_cast<uint32_t>(off));
            off += size;
        }
        plan.total_along = static_cast<uint32_t>(off);
        const uint64_t matrices = prod(0, rank - 2);
        if (d + 2 == rank) {  // h: group = matrix, tile rows along dim, Wt tile columns per tile row
            group_count = matrices;
            plan.out_along_tiles = static_cast<uint32_t>(ht);
            plan.inner = static_cast<uint32_t>(wt);
        } else {  // w: group = tile row, tile columns along dim
            group_count = matrices * ht;
            plan.out_along_tiles = static_cast<uint32_t>(wt);
            plan.inner = 1;
        }
        total_tiles = group_count * plan.out_along_tiles * plan.inner;
    }

    // Mask geometry: valid_rows = min(32, H - 32·ht), valid_cols = min(32, W - 32·wt).
    plan.ht_count = static_cast<uint32_t>(ht);
    plan.wt_count = static_cast<uint32_t>(wt);
    plan.valid_rows_last = static_cast<uint32_t>(out_h - (kTileHeight * (ht - 1)));
    plan.valid_cols_last = static_cast<uint32_t>(out_w - (kTileWidth * (wt - 1)));
    plan.total_tiles = static_cast<uint32_t>(total_tiles);

    // Contiguous row-wise split, balanced ±1 page (MIN_TILES_PER_CORE = 1): core idx holds base + (idx < extra) pages.
    plan.grid = grid;
    plan.num_cores = static_cast<uint32_t>(std::min<uint64_t>(plan.grid.x * plan.grid.y, total_tiles));
    plan.base_tiles = plan.total_tiles / plan.num_cores;
    plan.extra_tiles = plan.total_tiles % plan.num_cores;

    // DRAM bank classes and the bank-affine split (tile_runs into DRAM; WRITE_NOCS_BY_BANK is off).
    if (tile_runs && output_buffer_type == BufferType::DRAM) {
        const DeviceBankClasses& device_classes = bank_classes_of(mesh, plan.grid);
        if (device_classes.found) {
            plan_bank_split(plan, device_classes, group_count);
        }
    }

    // The writer zeroes the whole-face-row padding: tile_runs with the mask on, assemble_h (ASSEMBLE_ZEROS_ON_WRITER).
    plan.writer_zeros = tile_runs ? plan.mask_padding : plan.regime == ::aten_cat::regime::ASSEMBLE_H;
    // The writer shares each tile's assembly when every core holds one block (ASSEMBLE_SPLIT_READS / ASSEMBLE_W_SPLIT).
    const bool one_block_per_core = plan.base_tiles + (plan.extra_tiles != 0 ? 1u : 0u) <= ::aten_cat::BLOCK_TILES;
    plan.writer_shares = !tile_runs && one_block_per_core;
    // Perf 2: an assemble_h writer stages its rows in cb::OUTPUT_TILES' second block.
    TT_FATAL(
        !(plan.writer_shares && plan.regime == ::aten_cat::regime::ASSEMBLE_H) || ::aten_cat::CB_DEPTH_BLOCKS >= 2,
        "aten_cat: CB_DEPTH_BLOCKS {} < 2",
        ::aten_cat::CB_DEPTH_BLOCKS);

    plan.staging_tiles = ::aten_cat::STAGING_SOURCES_PER_TILE * ::aten_cat::BLOCK_TILES;
    plan.staging_cb_tiles =
        tile_runs ? 0 : plan.staging_tiles + (plan.regime == ::aten_cat::regime::ASSEMBLE_W ? 1u : 0u);
    plan.reader_values = reader_common_values(plan);
    return plan;
}

// The thread's last solve and what it read besides the device: dim, the output's buffer type, kept[0]'s shape (the rank
// and every size outside dim) and each kept input's size along dim.
struct SolveMemo {
    bool valid = false;
    DeviceKey device;
    uint32_t dim = 0;
    BufferType output_buffer_type = BufferType::DRAM;
    std::optional<ttnn::Shape> first_shape;
    std::vector<uint32_t> along;
    AtenCatPlan plan;
};

// Does the memo hold the plan of this call?
bool memo_holds(
    const SolveMemo& memo,
    const std::vector<Tensor>& kept,
    uint32_t dim,
    BufferType output_buffer_type,
    const tt::tt_metal::distributed::MeshDevice* mesh,
    const CoreCoord& grid) {
    if (!memo.valid || memo.dim != dim || memo.output_buffer_type != output_buffer_type ||
        memo.along.size() != kept.size() || !same_device(memo.device, mesh, grid) ||
        memo.first_shape != kept.front().logical_shape()) {
        return false;
    }
    for (size_t k = 0; k < kept.size(); ++k) {
        if (memo.along[k] != kept[k].logical_shape()[static_cast<int32_t>(dim)]) {
            return false;
        }
    }
    return true;
}

}  // namespace

const AtenCatPlan& solve_aten_cat(const std::vector<Tensor>& kept, uint32_t dim, BufferType output_buffer_type) {
    TT_FATAL(!kept.empty(), "aten_cat: no input has elements");
    const tt::tt_metal::distributed::MeshDevice* mesh = kept.front().device();
    const CoreCoord grid = mesh->compute_with_storage_grid_size();
    thread_local SolveMemo memo;
    if (memo_holds(memo, kept, dim, output_buffer_type, mesh, grid)) {
        return memo.plan;
    }
    memo.valid = false;  // a solve that throws leaves no entry behind
    memo.plan = solve_plan(kept, dim, output_buffer_type, mesh, grid);
    memo.device = device_key(mesh, grid);
    memo.dim = dim;
    memo.output_buffer_type = output_buffer_type;
    memo.first_shape = kept.front().logical_shape();
    memo.along.clear();
    memo.along.reserve(kept.size());
    for (const Tensor& t : kept) {
        memo.along.push_back(t.logical_shape()[static_cast<int32_t>(dim)]);
    }
    memo.valid = true;
    return memo.plan;
}

CoreRangeSet aten_cat_core_set(const AtenCatPlan& plan) {
    if (!plan.bank_split) {
        return num_cores_to_corerangeset(plan.num_cores, plan.grid, /*row_wise=*/true);
    }
    // Each class's first `used` cores of its columns, row by row (idx = y·cols + x - x0).
    std::vector<CoreRange> ranges;
    ranges.reserve(2 * static_cast<size_t>(plan.num_classes));
    for (uint32_t h = 0; h < plan.num_classes; ++h) {
        const BankClass& c = plan.classes[h];
        const uint32_t full_rows = c.used / c.cols;
        const uint32_t part = c.used % c.cols;
        if (full_rows != 0) {
            ranges.emplace_back(CoreCoord(c.x0, 0), CoreCoord(c.x0 + c.cols - 1, full_rows - 1));
        }
        if (part != 0) {
            ranges.emplace_back(CoreCoord(c.x0, full_rows), CoreCoord(c.x0 + part - 1, full_rows));
        }
    }
    return CoreRangeSet(std::move(ranges)).merge_ranges();
}

uint32_t input_address_slot(const AtenCatPlan& plan, size_t k) {
    const auto record = static_cast<uint32_t>(k);
    if (plan.regime == ::aten_cat::regime::TILE_RUNS) {
        return ::aten_cat::tile_runs_arg::TABLE + (::aten_cat::TABLE_STRIDE * record) +
               ::aten_cat::run_record::INPUT_ADDR;
    }
    return ::aten_cat::assemble_arg::TABLE + (::aten_cat::ASSEMBLE_TABLE_STRIDE * record) +
           ::aten_cat::assemble_record::INPUT_ADDR;
}

}  // namespace ttnn::operations::aten_cat
