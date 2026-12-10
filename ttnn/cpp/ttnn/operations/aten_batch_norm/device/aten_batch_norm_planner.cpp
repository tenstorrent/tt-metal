// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_batch_norm_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/work_split.hpp>

#include "kernels/aten_batch_norm_args.hpp"

namespace ttnn::operations::aten_batch_norm::planner {

namespace {

using tt::constants::FACE_WIDTH;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

// Page counts and record sizes shared with the kernels; the per-core argument slots of the training kernels.
namespace sz = ::aten_batch_norm::sizes;
namespace reader_rt = ::aten_batch_norm::train_reader_rt;
namespace compute_rt = ::aten_batch_norm::train_compute_rt;
namespace writer_rt = ::aten_batch_norm::train_writer_rt;

constexpr uint32_t kXCbDepth = kXCbDepthBlocks;
constexpr uint32_t kOutCbDepth = kOutCbDepthBlocks;

// split_work_to_cores(row_wise=True) semantics: the first (units % parts) parts get one more unit.
std::vector<uint32_t> bn_even_split(uint32_t units, uint32_t parts) {
    const uint32_t q = units / parts;
    const uint32_t r = units % parts;
    std::vector<uint32_t> out(parts);
    for (uint32_t k = 0; k < parts; ++k) {
        out[k] = q + (k < r ? 1u : 0u);
    }
    return out;
}

// Python floor division on signed values.
int64_t bn_floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}

// The Python TrainSplit: core k owns / roots channels [c_lo[k], c_lo[k] + c_count[k]).
struct BnChannelSplit {
    uint32_t C = 0;
    std::vector<uint32_t> c_lo, c_count;

    uint32_t owner(uint32_t c) const {
        const auto it = std::upper_bound(c_lo.begin(), c_lo.end(), c);
        TT_FATAL(it != c_lo.begin(), "aten_batch_norm: channel {} has no owner", c);
        const auto k = static_cast<uint32_t>(std::distance(c_lo.begin(), it) - 1);
        TT_FATAL(c_lo[k] <= c && c < c_lo[k] + c_count[k], "aten_batch_norm: channel {} has no owner", c);
        return k;
    }
    uint32_t owned_first(uint32_t k) const { return tt::div_up(c_lo[k], sz::GROUP_CHANNELS); }
    uint32_t owned_count(uint32_t k) const {
        const int64_t last = bn_floor_div(static_cast<int64_t>(c_lo[k]) + c_count[k] - 1, sz::GROUP_CHANNELS);
        return static_cast<uint32_t>(std::max<int64_t>(0, last - owned_first(k) + 1));
    }
    uint32_t expected_records(uint32_t k) const {
        const uint32_t first = owned_first(k);
        uint32_t sum = 0;
        for (uint32_t g = first; g < first + owned_count(k); ++g) {
            sum += std::min(sz::GROUP_CHANNELS, C - (sz::GROUP_CHANNELS * g));
        }
        return sum;
    }
    uint32_t group_page(uint32_t g) const { return g - owned_first(owner(sz::GROUP_CHANNELS * g)); }
};

BnChannelSplit bn_train_split(uint32_t C, uint32_t num_cores) {
    BnChannelSplit s{.C = C, .c_lo = {}, .c_count = bn_even_split(C, num_cores)};
    s.c_lo.push_back(0);
    for (uint32_t k = 0; k + 1 < num_cores; ++k) {
        s.c_lo.push_back(s.c_lo.back() + s.c_count[k]);
    }
    return s;
}

struct BnPart {
    uint32_t c, i_lo, i_count;
};

uint32_t bn_inbox_bytes(uint32_t records) {
    return tt::div_up(std::max(1u, records) * sz::SPLIT_RECORD_BYTES, kInboxAlignBytes) * kInboxAlignBytes;
}

uint32_t bn_grid_cores(const CoreCoord& grid) { return static_cast<uint32_t>(grid.x * grid.y); }

}  // namespace

uint32_t largest_divisor_at_most(uint32_t n, uint32_t cap) {
    for (uint32_t d = std::max(1u, std::min(n, cap)); d > 0; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

Geometry derive_geometry(const ttnn::Shape& x_logical_shape) {
    const uint32_t rank = x_logical_shape.rank();
    TT_FATAL(rank >= 2, "aten_batch_norm: x must have rank >= 2");
    const uint32_t channels = x_logical_shape[1];
    const uint32_t param_tiles = tt::div_up(channels, TILE_WIDTH);
    Geometry g;
    g.channels = channels;
    g.param_tiles = param_tiles;
    if (rank == 2) {
        const uint32_t n_tiles = tt::div_up(x_logical_shape[0], TILE_HEIGHT);
        g.N = 1;
        g.C = param_tiles;
        g.plane_tiles = n_tiles;
        g.total_tiles = n_tiles * param_tiles;
        g.ht_tiles = 1;
        g.wt_tiles = n_tiles;
        g.h_valid_last = x_logical_shape[0] - (TILE_HEIGHT * (n_tiles - 1));
        g.w_valid_last = channels - (TILE_WIDTH * (param_tiles - 1));
        g.layout = XLayout::LAST;
        return g;
    }
    if (rank == 3) {
        const uint32_t l_tiles = tt::div_up(x_logical_shape[2], TILE_WIDTH);
        g.N = x_logical_shape[0];
        g.C = param_tiles;
        g.plane_tiles = l_tiles;
        g.total_tiles = x_logical_shape[0] * param_tiles * l_tiles;
        g.ht_tiles = 1;
        g.wt_tiles = l_tiles;
        g.h_valid_last = channels - (TILE_HEIGHT * (param_tiles - 1));
        g.w_valid_last = x_logical_shape[2] - (TILE_WIDTH * (l_tiles - 1));
        g.layout = XLayout::SECOND_LAST;
        return g;
    }
    const uint32_t H = x_logical_shape[-2];
    const uint32_t W = x_logical_shape[-1];
    uint32_t D = 1;
    for (int32_t i = 2; i < static_cast<int32_t>(rank) - 2; ++i) {
        D *= x_logical_shape[i];
    }
    g.ht_tiles = tt::div_up(H, TILE_HEIGHT);
    g.wt_tiles = tt::div_up(W, TILE_WIDTH);
    g.N = x_logical_shape[0];
    g.C = channels;
    g.plane_tiles = D * g.ht_tiles * g.wt_tiles;
    g.total_tiles = g.N * g.C * g.plane_tiles;
    g.h_valid_last = H - (TILE_HEIGHT * (g.ht_tiles - 1));
    g.w_valid_last = W - (TILE_WIDTH * (g.wt_tiles - 1));
    g.layout = XLayout::OUTER;
    return g;
}

ParamSlots assign_param_slots(const std::array<bool, 4>& present) {
    ParamSlots p;
    p.present = present;
    uint32_t next = 0;
    for (size_t i = 0; i < present.size(); ++i) {
        p.slots[i] = present[i] ? next : 0u;
        next += present[i] ? 1u : 0u;
    }
    p.num_params = next;
    return p;
}

ParamStaging param_staging(tt::tt_metal::DataType param_dtype, uint32_t table_tiles) {
    ParamStaging st;
    st.dtype = param_dtype;
    st.elem_bytes = param_dtype == tt::tt_metal::DataType::FLOAT32 ? 4u : 2u;
    st.page_bytes = tt::tt_metal::tile_size(param_dtype);
    st.slot_bytes = std::max<uint32_t>(tt::tt_metal::hal::get_dram_alignment(), FACE_WIDTH * st.elem_bytes);
    st.slot_elems = st.slot_bytes / st.elem_bytes;
    st.slots_per_stage_tile = st.page_bytes / st.slot_bytes;
    st.table_tiles = table_tiles;
    st.window_channels_max = table_tiles * st.slots_per_stage_tile * FACE_WIDTH;
    st.window_param_tiles_max = st.window_channels_max / TILE_WIDTH;
    return st;
}

EvalPlan plan_eval(const PlanInputs& in) {
    EvalPlan p;
    p.geo = derive_geometry(in.x_shape);
    const Geometry& geo = p.geo;
    const uint32_t grid_cores = bn_grid_cores(in.grid);
    const uint32_t min_tiles = geo.rowcol() ? kRowcolMinTilesPerCore : kMinTilesPerCore;
    p.num_cores = std::max(1u, std::min(grid_cores, tt::div_up(geo.total_tiles, min_tiles)));
    p.core_tiles = bn_even_split(geo.total_tiles, p.num_cores);
    p.cores = tt::tt_metal::grid_to_cores(
        p.num_cores, static_cast<uint32_t>(in.grid.x), static_cast<uint32_t>(in.grid.y), /*row_wise=*/true);
    p.core_ranges = tt::tt_metal::num_cores_to_corerangeset(p.num_cores, in.grid, true);

    p.pslots = assign_param_slots(in.present);
    p.staging = param_staging(in.param_dtype, geo.rowcol() ? kRowcolTableTilesMax : kTableTilesMax);
    const uint32_t full_table_tiles = tt::div_up(2 * geo.param_tiles, p.staging.slots_per_stage_tile);
    const uint32_t max_core_tiles = p.core_tiles[0];
    p.param_mcast = !geo.rowcol() && p.num_cores > 1 && full_table_tiles <= kParamMcastTableTilesMax &&
                    max_core_tiles <= kParamMcastMaxCoreTiles;
    if (p.param_mcast) {
        p.staging = param_staging(in.param_dtype, full_table_tiles);
    }
    p.rowcol_mcast = geo.rowcol() && p.num_cores > 1 && geo.C <= kRowcolTableTilesMax;

    p.block_tiles = std::max(1u, std::min(kBlockTilesMax, tt::div_up(max_core_tiles, kMinBlocksPerCore)));

    const uint32_t save_cores = std::min(p.num_cores, geo.param_tiles);
    const std::vector<uint32_t> owned = bn_even_split(geo.param_tiles, save_cores);
    p.save_count.assign(p.num_cores, 0u);
    const uint32_t offset = (p.param_mcast || p.rowcol_mcast) ? p.num_cores - save_cores : 0u;
    for (uint32_t i = 0; i < save_cores; ++i) {
        p.save_count[offset + i] = owned[i];
    }

    p.window_units_max = geo.rowcol() ? p.staging.table_tiles : p.staging.window_channels_max;

    p.tile_start.resize(p.num_cores);
    p.save_lo.resize(p.num_cores);
    uint32_t tile_start = 0;
    uint32_t save_lo = 0;
    for (uint32_t k = 0; k < p.num_cores; ++k) {
        p.tile_start[k] = tile_start;
        p.save_lo[k] = save_lo;
        tile_start += p.core_tiles[k];
        save_lo += p.save_count[k];
    }
    return p;
}

TrainPlan plan_train(const PlanInputs& in, tt::tt_metal::IDevice* device) {
    TrainPlan p;
    p.geo = derive_geometry(in.x_shape);
    const Geometry& geo = p.geo;
    p.pslots = assign_param_slots(in.present);
    const bool has_stats = in.present[2];
    p.staging = param_staging(in.param_dtype, geo.rowcol() ? kRowcolTrainTableTiles : kTableTilesMax);

    p.channel_tiles = geo.N * geo.plane_tiles;
    TT_FATAL(geo.channels > 0, "aten_batch_norm: x has no channels");
    uint64_t numel = 1;
    for (uint32_t i = 0; i < in.x_shape.rank(); ++i) {
        numel *= in.x_shape[i];
    }
    p.n_count = static_cast<uint32_t>(numel / geo.channels);
    const uint32_t grid_cores = bn_grid_cores(in.grid);

    const uint32_t total_tiles = geo.C * p.channel_tiles;
    const uint32_t split_cores = std::max(1u, std::min(grid_cores, total_tiles / kTrainSplitMinTiles));
    const uint32_t unit_tiles_max = tt::div_up(total_tiles, split_cores);
    p.split_mode = !geo.rowcol() && geo.C < split_cores &&
                   static_cast<uint64_t>(unit_tiles_max) * in.x_page_bytes <= kTrainSplitResidentBytes &&
                   geo.C <= p.staging.window_channels_max;
    p.resident = p.split_mode || p.channel_tiles <= kTrainResidentTilesMax;

    BnChannelSplit split;
    std::vector<std::vector<BnPart>> parts;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> slices;  // per channel: (core, part index)
    if (p.split_mode) {
        p.num_cores = split_cores;
        const uint32_t ct = p.channel_tiles;
        const std::vector<uint32_t> sizes = bn_even_split(geo.C * ct, p.num_cores);
        split.C = geo.C;
        uint32_t u_lo = 0;
        for (const uint32_t size : sizes) {
            const uint32_t u_hi = u_lo + size;
            std::vector<BnPart> core_parts;
            for (uint32_t c = u_lo / ct; c <= (u_hi - 1) / ct; ++c) {
                const uint32_t lo = std::max(u_lo, c * ct);
                const uint32_t hi = std::min(u_hi, (c + 1) * ct);
                core_parts.push_back(BnPart{c, lo - (c * ct), hi - lo});
            }
            parts.push_back(std::move(core_parts));
            const uint32_t first_root = tt::div_up(u_lo, ct);
            split.c_lo.push_back(first_root);
            split.c_count.push_back(tt::div_up(u_hi, ct) - first_root);
            u_lo = u_hi;
        }
        // channel_slices(c): from the root on, the first part of c on each core, until a core has none.
        slices.resize(geo.C);
        for (uint32_t c = 0; c < geo.C; ++c) {
            for (uint32_t k = split.owner(c); k < p.num_cores; ++k) {
                bool found = false;
                for (uint32_t j = 0; j < parts[k].size(); ++j) {
                    if (parts[k][j].c == c) {
                        slices[c].emplace_back(k, j);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    break;
                }
            }
        }
    } else {
        p.num_cores = std::max(1u, std::min(grid_cores, geo.C));
        split = bn_train_split(geo.C, p.num_cores);
    }
    auto root_slots = [&](uint32_t k) {
        uint32_t sum = 0;
        for (uint32_t c = split.c_lo[k]; c < split.c_lo[k] + split.c_count[k]; ++c) {
            sum += static_cast<uint32_t>(slices[c].size());
        }
        return sum;
    };
    auto root_slot = [&](uint32_t c, uint32_t q) {
        const uint32_t k = split.owner(c);
        uint32_t sum = 0;
        for (uint32_t cc = split.c_lo[k]; cc < c; ++cc) {
            sum += static_cast<uint32_t>(slices[cc].size());
        }
        return sum + q;
    };

    if (p.split_mode) {
        p.block_tiles = std::max(1u, std::min(kBlockTilesMax, tt::div_up(unit_tiles_max, kMinBlocksPerCore)));
    } else if (*std::min_element(split.c_count.begin(), split.c_count.end()) < 2) {
        const uint32_t target = std::max(1u, std::min(kBlockTilesMax, tt::div_up(p.channel_tiles, kMinBlocksPerCore)));
        p.block_tiles = largest_divisor_at_most(p.channel_tiles, target);
    } else {
        p.block_tiles = largest_divisor_at_most(p.channel_tiles, kBlockTilesMax);
    }
    p.cores = tt::tt_metal::grid_to_cores(
        p.num_cores, static_cast<uint32_t>(in.grid.x), static_cast<uint32_t>(in.grid.y), /*row_wise=*/true);
    p.core_ranges = tt::tt_metal::num_cores_to_corerangeset(p.num_cores, in.grid, true);
    std::vector<CoreCoord> noc_cores;
    noc_cores.reserve(p.num_cores);
    for (const CoreCoord& core : p.cores) {
        noc_cores.push_back(device->worker_core_from_logical_core(core));
    }

    p.max_owned_groups = 1;
    if (!geo.rowcol()) {
        for (uint32_t k = 0; k < p.num_cores; ++k) {
            p.max_owned_groups = std::max(p.max_owned_groups, split.owned_count(k));
        }
    }
    p.num_gather_values = has_stats ? 4u : 2u;

    if (p.split_mode) {
        p.x_pages = unit_tiles_max;
    } else if (p.resident) {
        p.x_pages =
            p.channel_tiles * std::max(1u, std::min(split.c_count[0], kTrainResidentTilesMax / p.channel_tiles));
    } else {
        p.x_pages = kXCbDepth * p.block_tiles;
    }
    p.out_pages = kOutCbDepth * p.block_tiles;
    p.max_parts = 1;
    if (p.split_mode) {
        p.max_parts = 0;
        for (const auto& core_parts : parts) {
            p.max_parts = std::max(p.max_parts, static_cast<uint32_t>(core_parts.size()));
        }
    }
    p.read_depth = 1;  // TRAIN_READ_DEPTH = 1: one x block in flight
    if (p.split_mode) {
        uint32_t max_root_slots = 0;
        for (uint32_t k = 0; k < p.num_cores; ++k) {
            max_root_slots = std::max(max_root_slots, root_slots(k));
        }
        p.moments_inbox_bytes = bn_inbox_bytes(max_root_slots);
        p.scalars_inbox_bytes = bn_inbox_bytes(p.max_parts);
    }

    p.reader_core.resize(p.num_cores);
    p.compute_core.resize(p.num_cores);
    p.writer_core.resize(p.num_cores);
    for (uint32_t k = 0; k < p.num_cores; ++k) {
        const uint32_t c_lo = split.c_lo[k];
        const uint32_t c_count = split.c_count[k];
        // TRAIN_READ_GROUPS = 1: no staggered start, the successor is the core itself.
        const CoreCoord& successor = noc_cores[k];
        // split: NUM_PARTS, then (c, i_lo, i_count) per slice (the reader's and the compute's PARTS tail)
        std::vector<uint32_t> part_args;
        if (p.split_mode) {
            part_args.push_back(static_cast<uint32_t>(parts[k].size()));
            for (const BnPart& part : parts[k]) {
                part_args.insert(part_args.end(), {part.c, part.i_lo, part.i_count});
            }
        }
        auto& reader = p.reader_core[k];
        reader.assign(reader_rt::FIXED_COUNT, 0u);
        reader[reader_rt::C_LO] = c_lo;
        reader[reader_rt::C_COUNT] = c_count;
        reader[reader_rt::WAIT_FOR_PREDECESSOR] = 0u;
        reader[reader_rt::SIGNAL_SUCCESSOR] = 0u;
        reader[reader_rt::SUCCESSOR_X] = static_cast<uint32_t>(successor.x);
        reader[reader_rt::SUCCESSOR_Y] = static_cast<uint32_t>(successor.y);
        reader.insert(reader.end(), part_args.begin(), part_args.end());
        auto& compute = p.compute_core[k];
        compute.assign(compute_rt::FIXED_COUNT, 0u);
        compute[compute_rt::C_LO] = c_lo;
        compute[compute_rt::C_COUNT] = c_count;
        compute.insert(compute.end(), part_args.begin(), part_args.end());

        auto& writer = p.writer_core[k];
        writer.assign(writer_rt::TOUCHED, 0u);
        writer[writer_rt::C_LO] = c_lo;
        writer[writer_rt::C_COUNT] = c_count;
        writer[writer_rt::OWNED_FIRST_GROUP] = geo.rowcol() ? 0u : split.owned_first(k);
        writer[writer_rt::OWNED_GROUPS] = geo.rowcol() ? 0u : split.owned_count(k);
        writer[writer_rt::EXPECTED_RECORDS] = geo.rowcol() ? 0u : split.expected_records(k);
        writer[writer_rt::TOUCHED_FIRST_GROUP] = c_lo / sz::GROUP_CHANNELS;
        if (!geo.rowcol() && c_count > 0) {
            for (uint32_t g = c_lo / sz::GROUP_CHANNELS; g <= (c_lo + c_count - 1) / sz::GROUP_CHANNELS; ++g) {
                const CoreCoord& wc = noc_cores[split.owner(sz::GROUP_CHANNELS * g)];
                writer.insert(
                    writer.end(), {static_cast<uint32_t>(wc.x), static_cast<uint32_t>(wc.y), split.group_page(g)});
            }
        }
        if (p.split_mode) {
            writer.push_back(static_cast<uint32_t>(parts[k].size()));
            for (const BnPart& part : parts[k]) {
                uint32_t q = 0;
                for (const auto& [kk, j] : slices[part.c]) {
                    if (kk == k) {
                        break;
                    }
                    ++q;
                }
                TT_FATAL(q < slices[part.c].size(), "aten_batch_norm: slice of channel {} not found", part.c);
                const CoreCoord& root = noc_cores[split.owner(part.c)];
                writer.insert(
                    writer.end(),
                    {part.c,
                     part.i_lo,
                     part.i_count,
                     static_cast<uint32_t>(root.x),
                     static_cast<uint32_t>(root.y),
                     root_slot(part.c, q)});
            }
            writer.push_back(root_slots(k));
            for (uint32_t c = c_lo; c < c_lo + c_count; ++c) {
                writer.push_back(static_cast<uint32_t>(slices[c].size()));
                for (const auto& [kk, j] : slices[c]) {
                    writer.insert(
                        writer.end(),
                        {static_cast<uint32_t>(noc_cores[kk].x), static_cast<uint32_t>(noc_cores[kk].y), j});
                }
            }
        }
    }
    return p;
}

}  // namespace ttnn::operations::aten_batch_norm::planner
