// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "buffer_distribution_spec.hpp"
#include "impl/buffers/compute_page_mapping.hpp"
#include <tt_stl/assert.hpp>

#include <tt-metalium/math.hpp>

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tt::tt_metal {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

struct PageMappingIntermData {
    UncompressedBufferPageMapping* page_mapping = nullptr;

    const size_t num_cores = 0;
    const size_t rank = 0;
    const uint32_t* tensor_shape = nullptr;
    const uint32_t* shard_shape = nullptr;
    const uint64_t shard_volume = 0;
    const uint32_t* shard_grid = nullptr;
    const uint64_t* tensor_strides = nullptr;
    const uint64_t* shard_strides = nullptr;

    uint32_t* actual_shard_size = nullptr;
    size_t core_id = 0;
    size_t shard_id = 0;

    // Shard-contiguous (CONTIGUOUS_1D) placement: adjacent shards fill one core's slots before advancing.
    // When false, the default round-robin placement is used.
    bool shard_contiguous_placement = false;
    size_t shards_per_core = 0;  // only meaningful when shard_contiguous_placement is true
};

void iterate_within_shard(PageMappingIntermData& params, size_t dim, size_t src_offset, size_t dst_offset) {
    if (dim == params.rank) {
        params.page_mapping->core_host_page_indices[params.core_id][dst_offset] = src_offset;
        return;
    }

    for (size_t i = 0; i < params.actual_shard_size[dim]; i++) {
        iterate_within_shard(params, dim + 1, src_offset, dst_offset);
        src_offset += params.tensor_strides[dim];
        dst_offset += params.shard_strides[dim];
    }
}

void iterate_over_shards(PageMappingIntermData& params, size_t dim, size_t src_offset) {
    if (dim == params.rank) {
        size_t dst_offset = 0;
        if (params.shard_contiguous_placement) {
            // Contiguous: shards_per_core consecutive shards fill one core's slots [0..shards_per_core)
            // before advancing to the next core.
            params.core_id = params.shard_id / params.shards_per_core;
            dst_offset = (params.shard_id % params.shards_per_core) * params.shard_volume;
        } else {
            params.core_id = params.shard_id % params.num_cores;
            dst_offset = (params.shard_id / params.num_cores) * params.shard_volume;
        }

        iterate_within_shard(params, 0, src_offset, dst_offset);

        params.shard_id++;
        return;
    }

    size_t shard_size = params.shard_shape[dim];
    params.actual_shard_size[dim] = shard_size;

    for (size_t i = 0; i < params.shard_grid[dim] - 1; i++) {
        iterate_over_shards(params, dim + 1, src_offset + (i * params.shard_shape[dim] * params.tensor_strides[dim]));
    }

    // Last shard may be partial, so we need to handle it separately
    size_t partial_shard_size = params.tensor_shape[dim] % shard_size;
    params.actual_shard_size[dim] = partial_shard_size == 0 ? shard_size : partial_shard_size;
    iterate_over_shards(
        params,
        dim + 1,
        src_offset + ((params.shard_grid[dim] - 1) * params.shard_shape[dim] * params.tensor_strides[dim]));
}

tt::tt_metal::Shape convert_shape_to_pages(tt::tt_metal::Shape shape, const tt::tt_metal::Shape2D& page_shape) {
    if (shape.rank() >= 1) {
        shape[-1] = (shape[-1] + page_shape.width() - 1) / page_shape.width();
    }
    if (shape.rank() >= 2) {
        shape[-2] = (shape[-2] + page_shape.height() - 1) / page_shape.height();
    }
    return shape;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

namespace {
// from_shard_spec's results, memoized: every sharded tensor's creation (TensorLayout::compute_buffer_sharding_args, for
// its size and for its buffer) builds one, and its constructor spends most of its time building CoreRangeSets of the
// cores with data (one CoreRange per core, merged): ~10-40 us per call on a grid of ~100 cores, several sharded
// tensors per ttnn.conv2d call (its input's reshard, the halo's output, the conv's output, the move). The spec is a
// pure function of these inputs; a hit returns a copy of the one built for them.
struct SpecKey {
    std::vector<uint32_t> v;
    bool operator==(const SpecKey& o) const { return v == o.v; }
};
struct SpecKeyHash {
    size_t operator()(const SpecKey& k) const {
        size_t h = 1469598103934665603ull;
        for (uint32_t x : k.v) {
            h = (h ^ x) * 1099511628211ull;
        }
        return h;
    }
};
constexpr size_t kSpecCacheMax = 4096;  // entries (cleared when full)
std::mutex g_spec_mutex;
std::unordered_map<SpecKey, BufferDistributionSpec, SpecKeyHash>& spec_cache() {
    static auto* m = new std::unordered_map<SpecKey, BufferDistributionSpec, SpecKeyHash>();  // (never destroyed)
    return *m;
}
}  // namespace

BufferDistributionSpec BufferDistributionSpec::from_shard_spec(
    tt::tt_metal::Shape tensor_shape,
    tt::tt_metal::Shape shard_shape,
    tt::tt_metal::Shape2D page_shape,
    const CoreRangeSet& core_range_set,
    ShardOrientation shard_orientation,
    ShardDistributionStrategy shard_distribution_strategy) {
    auto tensor_shape_in_pages = CMAKE_UNIQUE_NAMESPACE::convert_shape_to_pages(std::move(tensor_shape), page_shape);
    auto shard_shape_in_pages = CMAKE_UNIQUE_NAMESPACE::convert_shape_to_pages(std::move(shard_shape), page_shape);
    SpecKey key;
    key.v.reserve(8 + tensor_shape_in_pages.rank() + shard_shape_in_pages.rank() + 4 * core_range_set.ranges().size());
    key.v.push_back(static_cast<uint32_t>(tensor_shape_in_pages.rank()));
    for (size_t i = 0; i < tensor_shape_in_pages.rank(); ++i) {
        key.v.push_back(tensor_shape_in_pages[i]);
    }
    key.v.push_back(static_cast<uint32_t>(shard_shape_in_pages.rank()));
    for (size_t i = 0; i < shard_shape_in_pages.rank(); ++i) {
        key.v.push_back(shard_shape_in_pages[i]);
    }
    key.v.push_back(static_cast<uint32_t>(shard_orientation));
    key.v.push_back(static_cast<uint32_t>(shard_distribution_strategy));
    key.v.push_back(static_cast<uint32_t>(core_range_set.ranges().size()));
    for (const auto& r : core_range_set.ranges()) {
        key.v.push_back(static_cast<uint32_t>(r.start_coord.x));
        key.v.push_back(static_cast<uint32_t>(r.start_coord.y));
        key.v.push_back(static_cast<uint32_t>(r.end_coord.x));
        key.v.push_back(static_cast<uint32_t>(r.end_coord.y));
    }
    {
        std::lock_guard<std::mutex> lock(g_spec_mutex);
        auto it = spec_cache().find(key);
        if (it != spec_cache().end()) {
            return it->second;
        }
    }
    BufferDistributionSpec spec(
        tensor_shape_in_pages, shard_shape_in_pages, core_range_set, shard_orientation, shard_distribution_strategy);
    std::lock_guard<std::mutex> lock(g_spec_mutex);
    if (spec_cache().size() >= kSpecCacheMax) {
        spec_cache().clear();
    }
    spec_cache().emplace(std::move(key), spec);
    return spec;
}

BufferDistributionSpec::BufferDistributionSpec(
    const tt::tt_metal::Shape& tensor_shape_in_pages,
    const tt::tt_metal::Shape& shard_shape_in_pages,
    const CoreRangeSet& core_range_set,
    ShardOrientation shard_orientation,
    ShardDistributionStrategy shard_distribution_strategy) :
    shard_distribution_strategy_(shard_distribution_strategy) {
    TT_FATAL(tensor_shape_in_pages.rank() >= 1, "Tensor rank must be at least 1!");
    TT_FATAL(shard_shape_in_pages.rank() >= 1, "Shard rank must be at least 1!");
    TT_FATAL(shard_shape_in_pages.volume() != 0, "Shard shape must have non zero volume!");
    cores_ = compute_core_list(
        tensor_shape_in_pages, shard_shape_in_pages, core_range_set, shard_orientation, shard_distribution_strategy);
    std::tie(tensor_shape_in_pages_, shard_shape_in_pages_) =
        detail::squeeze_shape_ranks(tensor_shape_in_pages, shard_shape_in_pages);

    if (tensor_shape_in_pages_.volume() != 0) {
        TT_FATAL(!cores_.empty(), "Can't distribute non zero volume tensor over an empty set of cores");
    }

    init_precomputed_data();
}

BufferDistributionSpec::BufferDistributionSpec(
    const Shape& tensor_shape_in_pages, const Shape& shard_shape_in_pages, std::vector<CoreCoord> cores) :
    cores_(std::move(cores)) {
    TT_FATAL(tensor_shape_in_pages.rank() >= 1, "Tensor rank must be at least 1!");
    TT_FATAL(shard_shape_in_pages.rank() >= 1, "Shard rank must be at least 1!");
    TT_FATAL(shard_shape_in_pages.volume() != 0, "Shard shape must have non zero volume!");
    if (tensor_shape_in_pages_.volume() != 0) {
        TT_FATAL(!cores_.empty(), "Can't distribute non zero volume tensor over an empty set of cores");
    }

    std::tie(tensor_shape_in_pages_, shard_shape_in_pages_) =
        detail::squeeze_shape_ranks(tensor_shape_in_pages, shard_shape_in_pages);

    init_precomputed_data();
}

std::vector<CoreCoord> BufferDistributionSpec::compute_core_list(
    const Shape& tensor_shape_in_pages,
    const Shape& shard_shape_in_pages,
    const CoreRangeSet& core_range_set,
    ShardOrientation shard_orientation,
    ShardDistributionStrategy shard_distribution_strategy) {
    if (shard_distribution_strategy == ShardDistributionStrategy::ROUND_ROBIN_1D ||
        shard_distribution_strategy == ShardDistributionStrategy::CONTIGUOUS_1D) {
        // Both 1D strategies linearize the core grid identically; they differ only in how shards
        // are assigned to that list (round-robin vs. shard-contiguous), which is handled in iterate_over_shards.
        return corerange_to_cores(
            core_range_set, core_range_set.num_cores(), shard_orientation == ShardOrientation::ROW_MAJOR);
    }

    TT_FATAL(shard_shape_in_pages.rank() <= 2, "2D grid distribution is only supported for 2D sharding!");
    TT_FATAL(
        core_range_set.ranges().size() == 1, "2D grid distribution is only supported for one contiguous core grid!");
    auto core_grid = core_range_set.ranges()[0];

    uint32_t num_shards_along_width = std::max(div_up(tensor_shape_in_pages[-1], shard_shape_in_pages[-1]), 1u);
    uint64_t tensor_volume = tensor_shape_in_pages.volume();
    uint32_t tensor_height = tensor_volume == 0 ? 0 : tensor_volume / tensor_shape_in_pages[-1];
    uint32_t num_shards_along_height = std::max(div_up(tensor_height, shard_shape_in_pages[-2]), 1u);
    if (shard_orientation != ShardOrientation::ROW_MAJOR) {
        std::swap(num_shards_along_width, num_shards_along_height);
    }
    TT_FATAL(
        num_shards_along_width <= core_grid.grid_size().x,
        "Number of shards along width must not exceed core grid width!");
    TT_FATAL(
        num_shards_along_height <= core_grid.grid_size().y,
        "Number of shards along height must not exceed core grid height!");

    CoreRange trimmed_core_grid = CoreRange(
        core_grid.start_coord,
        {core_grid.start_coord.x + num_shards_along_width - 1, core_grid.start_coord.y + num_shards_along_height - 1});

    return corerange_to_cores(
        trimmed_core_grid, trimmed_core_grid.size(), shard_orientation == ShardOrientation::ROW_MAJOR);
}

size_t BufferDistributionSpec::num_shards() const { return num_shards_; }

size_t BufferDistributionSpec::num_cores_with_data() const { return std::min(num_cores(), num_shards()); }

size_t BufferDistributionSpec::max_num_shards_per_core() const {
    if (cores_.empty()) {
        return 0;
    }
    return (num_shards() + cores_.size() - 1) / cores_.size();
}

size_t BufferDistributionSpec::max_num_dev_pages_per_core() const { return max_num_shards_per_core() * shard_volume_; }

size_t BufferDistributionSpec::num_shards_per_core(size_t core_idx) const {
    return (num_shards() / num_cores()) + (core_idx < num_shards() % num_cores() ? 1 : 0);
}

size_t BufferDistributionSpec::num_dev_pages_per_core(size_t core_idx) const {
    return num_shards_per_core(core_idx) * shard_volume_;
}

std::tuple<uint32_t, CoreRangeSet, CoreRangeSet, CoreRangeSet, uint32_t, uint32_t>
BufferDistributionSpec::core_groups_tuple() const {
    return {
        core_groups_.cores_with_data.num_cores(),
        core_groups_.cores_with_data,
        core_groups_.cores_in_group_1,
        core_groups_.cores_in_group_2,
        core_groups_.num_shards_per_core_in_group_1,
        core_groups_.num_shards_per_core_in_group_2,
    };
}

void BufferDistributionSpec::init_precomputed_data() {
    shard_volume_ = shard_shape_in_pages_.volume();
    if (tensor_shape_in_pages_.volume() != 0) {
        num_shards_ = 1;
        for (size_t i = 0; i < tensor_shape_in_pages_.size(); i++) {
            num_shards_ *= (tensor_shape_in_pages_[i] + shard_shape_in_pages_[i] - 1) / shard_shape_in_pages_[i];
        }
    }

    cores_with_data_ = std::vector<CoreCoord>(cores_.begin(), cores_.begin() + num_cores_with_data());

    if (num_shards() != 0) {
        auto cores_with_data = CoreRangeSet(cores_with_data_);

        auto num_cores_with_more_shards = num_shards() % num_cores();
        if (num_cores_with_more_shards == 0) {
            core_groups_ = CoreGroups{
                .cores_with_data = cores_with_data,
                .cores_in_group_1 = std::move(cores_with_data),
                .num_shards_per_core_in_group_1 = num_shards() / num_cores(),
            };
        } else {
            std::vector<CoreCoord> cores_with_more_shards(cores_.begin(), cores_.begin() + num_cores_with_more_shards);
            std::vector<CoreCoord> cores_with_less_shards;
            if (num_shards() / num_cores() != 0) {
                cores_with_less_shards =
                    std::vector<CoreCoord>(cores_.begin() + num_cores_with_more_shards, cores_.end());
            }
            core_groups_ = CoreGroups{
                .cores_with_data = std::move(cores_with_data),
                .cores_in_group_1 = CoreRangeSet(cores_with_more_shards),
                .cores_in_group_2 = CoreRangeSet(cores_with_less_shards),
                .num_shards_per_core_in_group_1 = (num_shards() / num_cores()) + 1,
                .num_shards_per_core_in_group_2 = num_shards() / num_cores(),
            };
        }
    }
}

UncompressedBufferPageMapping BufferDistributionSpec::compute_page_mapping() const {
    return detail::compute_page_mapping(
        tensor_shape_in_pages_, shard_shape_in_pages_, cores_, shard_distribution_strategy_);
}

namespace detail {
UncompressedBufferPageMapping compute_page_mapping(
    const Shape& tensor_shape,
    const Shape& shard_shape,
    const std::vector<CoreCoord>& cores,
    ShardDistributionStrategy shard_distribution_strategy) {
    UncompressedBufferPageMapping page_mapping;
    page_mapping.all_cores = cores;

    if (tensor_shape.volume() == 0) {
        return page_mapping;
    }

    size_t num_shards = 1;
    for (size_t i = 0; i < tensor_shape.rank(); i++) {
        num_shards *= (tensor_shape[i] + shard_shape[i] - 1) / shard_shape[i];
    }

    size_t num_shards_per_core = (num_shards + cores.size() - 1) / cores.size();
    size_t shard_pages = shard_shape.volume();

    const bool shard_contiguous_placement = shard_distribution_strategy == ShardDistributionStrategy::CONTIGUOUS_1D;
    TT_FATAL(
        !shard_contiguous_placement || num_shards % cores.size() == 0,
        "CONTIGUOUS_1D distribution requires a uniform shards-per-core: num_shards ({}) must be divisible by "
        "num_cores ({}).",
        num_shards,
        cores.size());

    page_mapping.core_host_page_indices.resize(cores.size());
    for (size_t i = 0; i < cores.size(); i++) {
        page_mapping.core_host_page_indices[i].resize(
            num_shards_per_core * shard_pages, UncompressedBufferPageMapping::PADDING);
    }

    ttsl::SmallVector<uint32_t> shard_grid(tensor_shape.rank());
    for (size_t i = 0; i < tensor_shape.rank(); i++) {
        shard_grid[i] = (tensor_shape[i] + shard_shape[i] - 1) / shard_shape[i];
    }

    ttsl::SmallVector<uint64_t> tensor_strides = tt::tt_metal::compute_strides(tensor_shape);
    ttsl::SmallVector<uint64_t> shard_strides = tt::tt_metal::compute_strides(shard_shape);
    ttsl::SmallVector<uint32_t> actual_shard_size(tensor_shape.rank());

    CMAKE_UNIQUE_NAMESPACE::PageMappingIntermData params{
        .page_mapping = &page_mapping,
        .num_cores = cores.size(),
        .rank = tensor_shape.rank(),
        .tensor_shape = tensor_shape.view().data(),
        .shard_shape = shard_shape.view().data(),
        .shard_volume = shard_pages,
        .shard_grid = shard_grid.data(),
        .tensor_strides = tensor_strides.data(),
        .shard_strides = shard_strides.data(),
        .actual_shard_size = actual_shard_size.data(),
        .core_id = 0,
        .shard_id = 0,
        .shard_contiguous_placement = shard_contiguous_placement,
        .shards_per_core = num_shards_per_core,
    };
    CMAKE_UNIQUE_NAMESPACE::iterate_over_shards(params, 0, 0);

    return page_mapping;
}

std::pair<Shape, Shape> squeeze_shape_ranks(const Shape& tensor_shape, const Shape& shard_shape) {
    TT_FATAL(
        tensor_shape.rank() >= shard_shape.rank(),
        "Tensor shape rank ({}) can't be less than shard shape rank ({})!",
        tensor_shape.rank(),
        shard_shape.rank());

    uint64_t tensor_volume = tensor_shape.volume();
    uint64_t shard_volume = shard_shape.volume();
    ttsl::SmallVector<uint32_t> new_tensor_shape;
    ttsl::SmallVector<uint32_t> new_shard_shape;

    bool matching_dims_sequence = false;
    bool last_dim_divisible = false;
    uint64_t cur_tensor_volume = 1;
    uint64_t cur_shard_volume = 1;
    for (int dim = -1; dim >= -static_cast<int>(shard_shape.rank()); dim--) {
        auto tensor_size = tensor_shape[dim];
        auto shard_size = shard_shape[dim];

        bool should_merge_dims = false;
        if (dim < -1) {
            should_merge_dims = matching_dims_sequence || (shard_size == 1 && last_dim_divisible);
        }

        if (should_merge_dims) {
            new_tensor_shape.back() *= tensor_size;
            new_shard_shape.back() *= shard_size;
        } else {
            new_tensor_shape.push_back(tensor_size);
            new_shard_shape.push_back(shard_size);
            matching_dims_sequence = true;
        }
        matching_dims_sequence &= tensor_size == shard_size;
        last_dim_divisible = tensor_size % shard_size == 0;

        cur_tensor_volume *= tensor_size;
        cur_shard_volume *= shard_size;
        if (cur_tensor_volume == tensor_volume && cur_shard_volume == shard_volume) {
            break;
        }
    }

    for (int dim = -static_cast<int>(shard_shape.rank()) - 1; dim >= -static_cast<int>(tensor_shape.rank()); dim--) {
        new_tensor_shape.back() *= tensor_shape[dim];
    }

    std::reverse(new_tensor_shape.begin(), new_tensor_shape.end());
    std::reverse(new_shard_shape.begin(), new_shard_shape.end());
    return {Shape(std::move(new_tensor_shape)), Shape(std::move(new_shard_shape))};
}

}  // namespace detail

}  // namespace tt::tt_metal
