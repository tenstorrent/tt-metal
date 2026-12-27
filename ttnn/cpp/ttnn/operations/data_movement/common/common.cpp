// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/common/common.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>
#include <utility>
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/data_movement/squeeze/squeeze.hpp"
#include "ttnn/operations/data_movement/reshape_on_device/reshape.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <bit>
#include <numeric>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>

namespace ttnn::operations::data_movement {

bool is_nd_sharded_memory_config(const tt::tt_metal::MemoryConfig& mem_config) {
    return mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::ND_SHARDED ||
           (mem_config.nd_shard_spec().has_value() && !mem_config.shard_spec().has_value());
}

bool is_functionally_same_memory_config(
    const tt::tt_metal::MemoryConfig& config_a, const tt::tt_metal::MemoryConfig& config_b) {
    if (config_a == config_b) {
        return true;  // same provenance, or interleaved: operator== is already exact
    }
    if (config_a.memory_layout() != config_b.memory_layout() || config_a.buffer_type() != config_b.buffer_type()) {
        return false;
    }
    // The allocation flags change allocator semantics, so they are part of a layout's identity.
    namespace per_core_allocation = tt::tt_metal::experimental::per_core_allocation;
    namespace range_lockstep_allocation = tt::tt_metal::experimental::range_lockstep_allocation;
    if (per_core_allocation::is_per_core_allocation(config_a) !=
            per_core_allocation::is_per_core_allocation(config_b) ||
        range_lockstep_allocation::is_range_lockstep_allocation(config_a) !=
            range_lockstep_allocation::is_range_lockstep_allocation(config_b)) {
        return false;
    }
    // A genuinely ND layout is only described by its nd_shard_spec, which operator== already
    // compared, so there is nothing left to relax. operator== (top of this function) already accepts an
    // ND-sharded request against an ND-created tensor whose layout normalized to 2D. Not relaxed: such a request
    // against a tensor created from a 2D spec, which differs by memory_layout() above and so still
    // reshards even though the distribution matches.
    if (is_nd_sharded_memory_config(config_a) || is_nd_sharded_memory_config(config_b)) {
        return false;
    }
    // Buffer creation follows the nd spec, so disagreeing nd specs allocate differently even when
    // the 2D specs match. Only the one-sided case (no shadow spec yet) is relaxed.
    if (config_a.nd_shard_spec().has_value() && config_b.nd_shard_spec().has_value() &&
        config_a.nd_shard_spec() != config_b.nd_shard_spec()) {
        return false;
    }
    // Layout-only sharded configs (no shard_spec) are deliberately not equal: reshape leaves those
    // to its auto-derive path rather than treating them as a no-op.
    return config_a.shard_spec().has_value() && config_a.shard_spec() == config_b.shard_spec();
}

tt::tt_metal::MemoryConfig drop_normalized_nd_shard_spec(const tt::tt_metal::MemoryConfig& mem_config) {
    if (!mem_config.shard_spec().has_value() || !mem_config.nd_shard_spec().has_value()) {
        return mem_config;
    }
    namespace per_core_allocation = tt::tt_metal::experimental::per_core_allocation;
    namespace range_lockstep_allocation = tt::tt_metal::experimental::range_lockstep_allocation;
    const bool per_core = per_core_allocation::is_per_core_allocation(mem_config);
    const bool range_lockstep = range_lockstep_allocation::is_range_lockstep_allocation(mem_config);
    tt::tt_metal::MemoryConfig stripped{mem_config.memory_layout(), mem_config.buffer_type(), mem_config.shard_spec()};
    // Mutually exclusive by construction, so at most one of these runs. Both require an L1 sharded
    // config, which `stripped` still is.
    if (per_core) {
        per_core_allocation::set_per_core_allocation(stripped, true);
    } else if (range_lockstep) {
        range_lockstep_allocation::set_range_lockstep_allocation(stripped, true);
    }
    return stripped;
}

tt::tt_metal::MemoryConfig derive_nd_shard_spec_for_reshaped_output(
    const tt::tt_metal::MemoryConfig& src_cfg,
    const ttnn::Shape& src_padded_shape,
    const ttnn::Shape& out_padded_shape,
    bool is_tiled) {
    const auto& src_nd = src_cfg.nd_shard_spec().value();
    const uint32_t rank = out_padded_shape.rank();
    // A shard spec's rank may legally be lower than its tensor's (BufferDistributionSpec only
    // requires shard rank <= tensor rank), so align the shard shape to the source tensor rank
    // first, then adapt both the shard and the padded shape to the output rank. Bailing on a rank
    // mismatch instead would carry a stale-rank shard spec onto the output and re-trip the rank
    // abort this path exists to avoid.
    const ttnn::Shape src_shard_at_src_rank =
        squeeze_or_unsqueeze_shape_to_ND(src_nd.shard_shape, src_padded_shape.rank());
    const ttnn::Shape src_shard = squeeze_or_unsqueeze_shape_to_ND(src_shard_at_src_rank, rank);
    const ttnn::Shape src_padded = squeeze_or_unsqueeze_shape_to_ND(src_padded_shape, rank);
    ttsl::SmallVector<uint32_t> new_shard(rank);
    for (uint32_t d = 0; d < rank; ++d) {
        const uint32_t src_dim = src_padded[d] == 0 ? 1 : src_padded[d];
        const uint32_t shard_d = src_shard[d] == 0 ? 1 : src_shard[d];
        const uint32_t num_shards = (src_dim + shard_d - 1) / shard_d;  // per-dim shard count on the source
        const uint32_t out_dim = out_padded_shape[d] == 0 ? 1 : out_padded_shape[d];
        new_shard[d] = (out_dim + num_shards - 1) / num_shards;  // ceil-divide the output dim across those shards
    }
    if (is_tiled && rank >= 2) {
        // Tiled shard shapes must be tile multiples on the inner two dims: round up, then clamp to
        // the padded dim. A dim too small for that many tile-aligned shards (e.g. 64 fits two
        // 32-tall shards, not four) lands on fewer cores; that is inherent, not a bug.
        const uint32_t th = tt::constants::TILE_HEIGHT;
        const uint32_t tw = tt::constants::TILE_WIDTH;
        new_shard[rank - 1] = std::min(((new_shard[rank - 1] + tw - 1) / tw) * tw, out_padded_shape[rank - 1]);
        new_shard[rank - 2] = std::min(((new_shard[rank - 2] + th - 1) / th) * th, out_padded_shape[rank - 2]);
    }
    return tt::tt_metal::MemoryConfig{src_cfg.buffer_type(), src_nd.with_shard_shape(ttnn::Shape(new_shard))};
}

ttnn::Shape squeeze_shape_to_ND(const ttnn::Shape& shape, const uint32_t n) {
    if (shape.rank() <= n) {
        return shape;
    }
    ttsl::SmallVector<uint32_t> shape_nd(n);
    std::copy(shape.view().rbegin(), shape.view().rbegin() + n, shape_nd.rbegin());
    const auto rank_diff_end = shape.rank() - n + 1;
    shape_nd[0] = std::accumulate(shape.cbegin(), shape.cbegin() + rank_diff_end, 1, std::multiplies<uint32_t>());

    return ttnn::Shape(shape_nd);
}

ttnn::Shape squeeze_shape_to_4D(const ttnn::Shape& shape) { return squeeze_shape_to_ND(shape, 4); }
ttnn::Shape squeeze_shape_to_3D(const ttnn::Shape& shape) { return squeeze_shape_to_ND(shape, 3); }

ttnn::Tensor squeeze_from_ND_to_4D(const ttnn::Tensor& tensor, const std::optional<CoreRangeSet>& sub_core_grids) {
    auto shape = tensor.logical_shape();
    auto rank = shape.rank();
    TT_FATAL(shape.rank() >= 4, "Tensor has to be of rank larger than 4! Instead is {}", shape.rank());
    if (rank == 4) {
        return tensor;
    }
    int i = 0;
    // This is a workaround for now, it will be fixed in another PR
    if (shape[i] == 1) {
        auto squeezed = tensor;
        while (rank > 4 && shape[i] == 1) {
            squeezed = ttnn::squeeze(squeezed, 0);
            rank = squeezed.logical_shape().rank();
            i++;
        }
        if (rank <= 4) {
            return squeezed;
        }
        return ttnn::reshape(
            squeezed,
            squeeze_shape_to_4D(shape),
            std::nullopt,
            std::nullopt,
            TileReshapeMapMode::CACHE,
            sub_core_grids);
    }
    return ttnn::reshape(
        tensor, squeeze_shape_to_4D(shape), std::nullopt, std::nullopt, TileReshapeMapMode::CACHE, sub_core_grids);
}

ttnn::Shape unsqueeze_shape_to_ND(const ttnn::Shape& shape, const uint32_t n) {
    ttsl::SmallVector<uint32_t> shape_vector(n, 1);
    std::copy(shape.view().rbegin(), shape.view().rend(), shape_vector.rbegin());
    return ttnn::Shape(shape_vector);
}

ttnn::Shape unsqueeze_shape_to_3D(const ttnn::Shape& shape) { return unsqueeze_shape_to_ND(shape, 3); };
ttnn::Shape unsqueeze_shape_to_4D(const ttnn::Shape& shape) { return unsqueeze_shape_to_ND(shape, 4); };

ttnn::Shape squeeze_or_unsqueeze_shape_to_ND(const ttnn::Shape& shape, const uint32_t n) {
    const auto input_rank = shape.rank();
    if (input_rank == n) {
        return shape;
    }
    if (input_rank < n) {
        return unsqueeze_shape_to_ND(shape, n);
    }
    return squeeze_shape_to_ND(shape, n);
}

namespace {  // anonymous namespace for internal helpers for NOC bandwidth modeling

enum DatumIndex { WormholeIndex = 0, BlackholeIndex = 1 };

// Measured NOC bandwidth maps: transaction_size -> {Wormhole GB/s, Blackhole GB/s}.
// Used by common_tm_bw_model and CCL roofline models via get_cycles_for_transaction_size.
const std::map<uint32_t, std::array<float, 2>> noc_dram_bw = {
    {16, {0.436, 0.387}},
    {32, {0.868, 0.772}},
    {64, {1.736, 1.545}},
    {128, {3.489, 3.088}},
    {256, {6.975, 6.176}},
    {512, {13.889, 12.361}},
    {1024, {27.891, 24.71}},
    {2048, {28.411, 49.164}},
    {4096, {28.227, 50.238}},
    {8192, {28.537, 50.393}},
    {16384, {27.831, 50.636}},
    {32768, {27.758, 50.695}},
    {65536, {28.694, 50.626}}};

const std::map<uint32_t, std::array<float, 2>> noc_l1_read_bw = {
    {16, {0.868, 0.671}},
    {32, {1.724, 1.336}},
    {64, {3.477, 2.673}},
    {128, {6.885, 5.354}},
    {256, {13.794, 10.691}},
    {512, {27.143, 21.382}},
    {1024, {28.976, 42.771}},
    {2048, {29.742, 47.977}},
    {4096, {29.544, 49.34}},
    {8192, {28.728, 49.961}},
    {16384, {28.7, 50.287}},
    {32768, {28.618, 50.335}},
    {65536, {28.7, 50.403}}};

const std::map<uint32_t, std::array<float, 2>> noc_l1_write_bw = {
    {16, {0.681, 0.511}},
    {32, {1.254, 1.018}},
    {64, {2.709, 2.036}},
    {128, {5.417, 4.072}},
    {256, {10.823, 8.143}},
    {512, {21.668, 16.284}},
    {1024, {27.837, 32.593}},
    {2048, {27.811, 48.644}},
    {4096, {27.811, 49.828}},
    {8192, {27.808, 50.219}},
    {16384, {27.808, 50.578}},
    {32768, {27.811, 50.412}},
    {65536, {28.808, 50.383}}};

const std::map<uint32_t, std::array<float, 2>> noc_l1_local_bw = {
    {16, {0.868, 0.671}},
    {32, {1.724, 1.337}},
    {64, {3.477, 2.675}},
    {128, {6.899, 5.354}},
    {256, {13.791, 10.708}},
    {512, {27.594, 21.413}},
    {1024, {27.696, 42.792}},
    {2048, {27.911, 46.455}},
    {4096, {27.811, 48.5}},
    {8192, {27.808, 49.639}},
    {16384, {27.814, 50.171}},
    {32768, {27.805, 50.123}},
    {65536, {27.84, 50.21}}};

// Busy AICLK that OpPerformanceModelGeneral divides by:
// tt::umd::wormhole::AICLK_BUSY_VAL (1000 MHz), tt::umd::blackhole::AICLK_BUSY_VAL (1350 MHz).
struct NocBwArchParams {
    int table_index;
    float clock_hz;
    float l1_peak_gbps;
    uint32_t dram_latency;
    uint32_t local_latency;
    uint32_t write_latency;
    uint32_t read_latency;
};

constexpr NocBwArchParams kWormholeNocBw{
    .table_index = WormholeIndex,
    .clock_hz = 1.0e9f,
    .l1_peak_gbps = 32.0f,
    .dram_latency = 358,
    .local_latency = 56,
    .write_latency = 256,
    .read_latency = 259,
};

constexpr NocBwArchParams kBlackholeNocBw{
    .table_index = BlackholeIndex,
    .clock_hz = 1.35e9f,
    .l1_peak_gbps = 50.0f,
    .dram_latency = 529,
    .local_latency = 88,
    .write_latency = 404,
    .read_latency = 403,
};

NocBwArchParams noc_bw_arch_params(tt::ARCH arch) {
    switch (arch) {
        case tt::ARCH::WORMHOLE_B0: return kWormholeNocBw;
        case tt::ARCH::BLACKHOLE: return kBlackholeNocBw;
        default: TT_THROW("Unsupported architecture for NOC bandwidth model: {}", arch);
    }
}

uint32_t noc_latency_cycles(const NocBwArchParams& params, bool is_dram, bool is_local, bool is_write) {
    if (is_dram) {
        return params.dram_latency;
    }
    if (is_local) {
        return params.local_latency;
    }
    if (is_write) {
        return params.write_latency;
    }
    return params.read_latency;
}

float get_transaction_noc_bw(uint32_t transaction_size, bool is_dram, bool is_local, bool is_read, int table_index) {
    const auto& dict = is_dram ? noc_dram_bw : is_local ? noc_l1_local_bw : is_read ? noc_l1_read_bw : noc_l1_write_bw;

    uint32_t lower_pow2 = std::pow(2, std::floor(std::log2(transaction_size)));

    uint32_t upper_pow2 = std::pow(2, std::ceil(std::log2(transaction_size)));

    auto lower_it = dict.lower_bound(lower_pow2);
    auto upper_it = dict.lower_bound(upper_pow2);

    // If lower bound not found, use first entry
    if (lower_it == dict.end()) {
        lower_it = dict.begin();
    }

    // If upper bound not found, use last entry
    if (upper_it == dict.end()) {
        upper_it = std::prev(dict.end());
    }
    float lower_bw = lower_it->second[table_index];
    float upper_bw = upper_it->second[table_index];

    if (transaction_size - lower_pow2 < upper_pow2 - transaction_size) {
        return lower_bw;
    }
    return upper_bw;
}

uint32_t get_effective_l1_cores(
    uint32_t transaction_size, tt::ARCH arch, bool is_write, uint32_t num_nocs, uint32_t num_cores) {
    const auto params = noc_bw_arch_params(arch);
    auto aggregate_bw = params.l1_peak_gbps * num_nocs;
    float achieved_l1_bw = get_transaction_noc_bw(
        transaction_size, /*is_dram=*/false, /*is_local=*/false, /*is_read=*/!is_write, params.table_index);
    uint32_t effective_cores = std::ceil((float)aggregate_bw / (float)achieved_l1_bw);
    effective_cores = std::min(effective_cores, num_cores);  // Limit to available cores
    return effective_cores;
}

uint32_t get_effective_dram_cores(uint32_t transaction_size, tt::ARCH arch, bool single_noc, uint32_t num_cores) {
    const auto params = noc_bw_arch_params(arch);
    auto aggregate_bw = single_noc == 1 ? 190 : 265;
    float achieved_dram_bw = get_transaction_noc_bw(
        transaction_size, /*is_dram=*/true, /*is_local=*/false, /*is_read=*/true, params.table_index);
    uint32_t effective_cores = std::ceil((float)aggregate_bw / (float)achieved_dram_bw);
    effective_cores = std::min(effective_cores, num_cores);  // Limit to available cores
    return effective_cores;
}

}  // anonymous namespace

std::pair<uint32_t, uint32_t> get_cycles_for_transaction_size(
    uint32_t transaction_size, bool is_dram, bool is_local, uint32_t num_transactions, tt::ARCH arch, bool is_read) {
    const bool is_write = !is_read;
    const auto params = noc_bw_arch_params(arch);
    const uint32_t latency_cycles = noc_latency_cycles(params, is_dram, is_local, is_write);

    transaction_size = std::max(transaction_size, 16u);
    const auto transaction_bw =
        get_transaction_noc_bw(transaction_size, is_dram, is_local, is_read, params.table_index);
    const float device_frequency_hz = params.clock_hz;
    const uint32_t cycles = static_cast<uint32_t>(std::ceil(
        static_cast<float>(num_transactions * transaction_size * device_frequency_hz) /
        static_cast<float>(transaction_bw * 1e9)));
    return {cycles, latency_cycles};
}

int common_tm_bw_model(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    bool output_only,
    int compute_cycles,
    bool per_faceline,
    bool split_op,
    bool bcast_local,
    bool concat_op) {
    const auto& input_shape = concat_op ? output_tensor.padded_shape() : input_tensor.padded_shape();
    auto element_size_bytes = input_tensor.element_size();
    bool input_is_2d_sharded =
        input_tensor.memory_config().is_sharded() && input_tensor.memory_config().shard_spec().has_value();
    bool input_is_dram = input_tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM;
    bool input_is_tiled = input_tensor.layout() == Layout::TILE;
    uint32_t input_size_bytes = input_shape.volume() * element_size_bytes;

    uint32_t device_rows = input_tensor.device()->compute_with_storage_grid_size().x;
    uint32_t device_cols = input_tensor.device()->compute_with_storage_grid_size().y;
    uint32_t num_nocs = device_rows + device_cols;

    auto arch = input_tensor.device()->arch();
    noc_bw_arch_params(arch);  // Throw for an unsupported arch before the roofline math.
    uint32_t num_cores = device_rows * device_cols;

    uint32_t total_num_cores = num_cores;

    uint32_t tile_width = input_tensor.tensor_spec().tile().get_width();
    uint32_t tile_height = input_tensor.tensor_spec().tile().get_height();
    uint32_t single_tile_size = tile_width * tile_height * element_size_bytes;
    uint32_t input_transaction_size = input_is_tiled ? single_tile_size : input_shape[-1] * element_size_bytes;
    const uint32_t max_transaction_size = 2048u;  // size with highest bw

    if (input_is_2d_sharded) {
        const auto& input_shard_shape = input_tensor.memory_config().shard_spec().value().shape;
        input_transaction_size = input_is_tiled ? single_tile_size : input_shard_shape[1] * element_size_bytes;
        // can increase transaction size for height-sharded tensors
        if (!input_is_tiled && !input_is_dram &&
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
            uint32_t row_size = input_shard_shape[1] * element_size_bytes;
            uint32_t multi_row_size = input_shard_shape[0] * row_size;
            input_transaction_size = std::min(multi_row_size, max_transaction_size);
        }
    }

    uint32_t num_read_transactions = std::ceil((float)input_size_bytes / (float)input_transaction_size);

    bool output_is_dram = output_tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM;
    bool output_is_tiled = output_tensor.layout() == Layout::TILE;
    bool output_2d_is_sharded =
        output_tensor.memory_config().is_sharded() && output_tensor.memory_config().shard_spec().has_value();

    const auto& output_shape =
        split_op ? input_shape
                 : output_tensor
                       .padded_shape();  // for split op, we need to write all the splits (equivalent to input shape)
    uint32_t output_size_bytes = output_shape.volume() * element_size_bytes;

    uint32_t output_transaction_size = output_is_tiled ? single_tile_size : output_shape[-1] * element_size_bytes;

    if (output_2d_is_sharded) {
        const auto& output_shard_shape = output_tensor.memory_config().shard_spec().value().shape;
        output_transaction_size = output_is_tiled ? single_tile_size : output_shard_shape[1] * element_size_bytes;
        if (!output_is_tiled && !output_is_dram &&
            output_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
            uint32_t out_row_size = output_shard_shape[1] * element_size_bytes;
            uint32_t out_multi_row_size = output_shard_shape[0] * out_row_size;
            output_transaction_size = std::min(out_multi_row_size, max_transaction_size);
        }
    }
    // for permute/transpose op, we need to write per faceline instead of tile in row invariant case to avoid
    // overestimations
    bool row_invariant = input_shape[-1] == output_shape[-1] && input_shape[-2] != output_shape[-2];
    bool process_per_faceline = per_faceline && output_is_tiled && row_invariant;
    output_transaction_size = process_per_faceline ? tile_width / 2 * element_size_bytes : output_transaction_size;

    if (process_per_faceline) {
        const auto& output_logical_shape = output_tensor.logical_shape();
        auto output_volume = output_logical_shape.volume();
        output_size_bytes = output_volume * element_size_bytes;
    }
    uint32_t num_write_transactions = std::ceil((float)output_size_bytes / (float)output_transaction_size);
    auto updated_input_transactions = num_read_transactions;
    auto updated_output_transactions = num_write_transactions;
    // limit number of cores to max aggregate bw to avoid congestion
    if (input_is_dram && output_is_dram) {
        uint32_t input_effective_cores = get_effective_dram_cores(input_transaction_size, arch, false, total_num_cores);
        uint32_t output_effective_cores =
            get_effective_dram_cores(output_transaction_size, arch, false, total_num_cores);
        auto actual_read_cores = std::min(input_effective_cores, num_read_transactions);
        auto actual_write_cores = std::min(output_effective_cores, num_write_transactions);
        updated_input_transactions = std::ceil((float)num_read_transactions / (float)actual_read_cores);
        updated_output_transactions = std::ceil((float)num_write_transactions / (float)actual_write_cores);
        num_cores = actual_read_cores;
        if (updated_input_transactions < updated_output_transactions) {
            num_cores = actual_write_cores;
        }

    } else if (input_is_dram) {
        num_cores = get_effective_dram_cores(input_transaction_size, arch, false, total_num_cores);
        updated_input_transactions = std::ceil((float)num_read_transactions / (float)num_cores);
    } else if (output_is_dram) {
        num_cores = get_effective_dram_cores(output_transaction_size, arch, false, total_num_cores);
        updated_output_transactions = std::ceil((float)num_write_transactions / (float)num_cores);
    }
    // local noc transactions for l1 sharded tensors
    bool is_local = input_is_2d_sharded && !input_is_dram && output_2d_is_sharded && !output_is_dram &&
                    (output_tensor.memory_config().shard_spec().value().grid ==
                     input_tensor.memory_config().shard_spec().value().grid);

    is_local = is_local || bcast_local;
    if (!input_is_dram && !output_is_dram) {
        uint32_t input_effective_cores =
            get_effective_l1_cores(input_transaction_size, arch, false, num_nocs, total_num_cores);
        uint32_t output_effective_cores =
            get_effective_l1_cores(output_transaction_size, arch, true, num_nocs, total_num_cores);
        auto actual_read_cores = std::min(input_effective_cores, num_read_transactions);
        auto actual_write_cores = std::min(output_effective_cores, num_write_transactions);
        auto updated_input_transactions = std::ceil((float)num_read_transactions / (float)actual_read_cores);
        auto updated_output_transactions = std::ceil((float)num_write_transactions / (float)actual_write_cores);
        num_cores = actual_read_cores;
        if (updated_input_transactions < updated_output_transactions) {
            num_cores = actual_write_cores;
        }
    } else if (!input_is_dram) {
        auto num_cores_ = get_effective_l1_cores(input_transaction_size, arch, false, num_nocs, total_num_cores);
        if (updated_output_transactions < (num_read_transactions / num_cores_)) {
            num_cores = num_cores_;
        }
    } else if (!output_is_dram) {
        auto num_cores_ = get_effective_l1_cores(output_transaction_size, arch, true, num_nocs, total_num_cores);
        if (updated_input_transactions < (num_write_transactions / num_cores_)) {
            num_cores = num_cores_;
        }
    }
    uint32_t total_read_cycles_not_local = 0x7FFFFFFF;
    uint32_t total_write_cycles_not_local = 0x7FFFFFFF;
    if (is_local) {
        // sometimes more cores (even if not local) is better
        // computes both and takes the minimum value between the two
        if (num_cores > output_tensor.memory_config().shard_spec().value().grid.num_cores()) {
            auto [read_bw_not_local, read_latency_not_local] = get_cycles_for_transaction_size(
                input_transaction_size,
                input_is_dram,
                false,
                std::ceil((float)num_read_transactions / (float)num_cores),
                arch,
                true);

            auto [write_bw_not_local, write_latency_not_local] = get_cycles_for_transaction_size(
                output_transaction_size,
                output_is_dram,
                false,
                std::ceil((float)num_write_transactions / (float)num_cores),
                arch,
                false);
            total_read_cycles_not_local = read_bw_not_local + read_latency_not_local;
            total_write_cycles_not_local = write_bw_not_local + write_latency_not_local;
        }
    }
    num_cores = is_local ? output_tensor.memory_config().shard_spec().value().grid.num_cores() : num_cores;
    uint32_t compute_cores = std::max(num_read_transactions, num_write_transactions);
    // parallelize work over cores
    // assume distribution of work is balanced between cores
    num_read_transactions = std::ceil((float)num_read_transactions / (float)num_cores);
    num_write_transactions = std::ceil((float)num_write_transactions / (float)num_cores);

    auto [read_bw, read_latency] = get_cycles_for_transaction_size(
        input_transaction_size, input_is_dram, is_local, num_read_transactions, arch, true);

    auto [write_bw, write_latency] = get_cycles_for_transaction_size(
        output_transaction_size, output_is_dram, is_local, num_write_transactions, arch, false);
    uint32_t total_read_cycles = read_bw + read_latency;
    uint32_t total_write_cycles = write_bw + write_latency;

    int ideal_dev_clock_cycles = 1;
    if ((input_is_dram && output_is_dram) || bcast_local) {
        ideal_dev_clock_cycles =
            output_only ? total_write_cycles : (int)std::ceil((float)(total_read_cycles + write_bw));
    } else {
        auto ideal_dev_clock_cycles_not_local =
            output_only ? total_write_cycles_not_local
                        : std::max(total_read_cycles_not_local, total_write_cycles_not_local);
        ideal_dev_clock_cycles = output_only ? total_write_cycles : std::max(total_read_cycles, total_write_cycles);
        ideal_dev_clock_cycles = std::min<unsigned int>(ideal_dev_clock_cycles_not_local, ideal_dev_clock_cycles);
    }
    // latency for llk compute kernels
    int total_compute_cycles = 0;
    if (compute_cycles > 0) {
        total_compute_cycles = std::ceil((float)compute_cycles / (float)(std::min(total_num_cores, compute_cores)));
    }
    return std::max(ideal_dev_clock_cycles, total_compute_cycles);
}

uint32_t get_estimated_size_of_cbs(
    const Tensor& /*input_tensor_a*/,
    const uint32_t input_single_tile_size,
    const uint32_t output_single_tile_size,
    const uint32_t num_tiles_per_row,
    const uint32_t staging_bytes_per_tile,
    const uint32_t fixed_staging_bytes) {
    uint32_t cb_src0_size = input_single_tile_size * num_tiles_per_row;
    uint32_t cb_output_size = output_single_tile_size * num_tiles_per_row;
    uint32_t cb_staging_size = staging_bytes_per_tile * num_tiles_per_row + fixed_staging_bytes;
    return cb_src0_size + cb_output_size + cb_staging_size;
}

uint32_t get_max_l1_space(const Tensor& input_tensor_a) {
    return static_cast<uint32_t>(ttnn::operations::core::available_program_l1_capacity(input_tensor_a.device()));
}

uint32_t get_static_l1_space(const Tensor& input_tensor_a) {
    auto* device = input_tensor_a.device();
    const uint32_t base = device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint32_t ceiling = device->l1_size_per_core();
    return ceiling > base ? ceiling - base : 0;
}

uint32_t get_pending_l1_output_reservation(
    const Tensor& input_tensor_a,
    const ttnn::Shape& output_padded_shape,
    const MemoryConfig& output_memory_config,
    DataType output_dtype,
    Layout output_layout,
    bool require_constructible) {
    if (output_memory_config.buffer_type() != tt::tt_metal::BufferType::L1) {
        return 0;
    }

    // Sharded outputs already place exactly one shard per core, and their ops bind CBs to
    // those buffers rather than allocating a separate static region, so no reservation is
    // needed (and shard shapes are validated elsewhere).
    if (output_memory_config.is_sharded()) {
        return 0;
    }

    const uint32_t num_banks = input_tensor_a.device()->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
    if (num_banks == 0) {
        return 0;
    }

    size_t total_bytes = 0;
    size_t page_bytes = 0;
    try {
        const tt::tt_metal::TensorSpec output_spec(
            output_padded_shape,
            tt::tt_metal::TensorLayout(output_dtype, tt::tt_metal::PageConfig(output_layout), output_memory_config));
        total_bytes = output_spec.compute_packed_buffer_size_bytes();
        page_bytes = output_spec.compute_page_size_bytes();
    } catch (...) {
        if (require_constructible) {
            throw;
        }
        // If the spec cannot be constructed (unsupported dtype/layout combination), fall back
        // to reserving nothing.
        return 0;
    }
    if (page_bytes == 0) {
        return static_cast<uint32_t>(tt::div_up(static_cast<uint64_t>(total_bytes), static_cast<uint64_t>(num_banks)));
    }

    // Interleaved pages are distributed round-robin as whole, alignment-padded pages, so the
    // busiest bank holds ceil(num_pages / num_banks) of them. Reserving the average
    // (total_bytes / num_banks) underestimates whenever num_pages is not a multiple of
    // num_banks, which can still leave the CBs overlapping the output on the fullest bank.
    const auto& allocator = *input_tensor_a.device()->allocator();
    const uint64_t page_alignment = allocator.get_alignment(tt::tt_metal::BufferType::L1);
    const uint64_t aligned_page_bytes = tt::align(static_cast<uint64_t>(page_bytes), page_alignment);
    const uint64_t num_pages = tt::div_up(static_cast<uint64_t>(total_bytes), static_cast<uint64_t>(page_bytes));
    const uint64_t pages_on_fullest_bank = tt::div_up(num_pages, static_cast<uint64_t>(num_banks));
    const uint64_t bytes_on_fullest_bank = pages_on_fullest_bank * aligned_page_bytes;

    // That per-bank size is what the bank manager asks its free list for, but the L1 free lists are
    // built with the DRAM alignment as both their block alignment and their minimum allocation
    // (BankManager::init_allocators is handed dram_alignment_bytes so L1<->DRAM transfers stay
    // aligned), so the allocation that actually lowers lowest_occupied_compute_l1_address is that
    // size rounded up once more. Reserve what the allocator will take, not what the pages add up
    // to, or a decision made within that last granule of the budget is more permissive than the
    // program factory it predicts. (Under the opt-in HYBRID allocator mode the per-page rounding is
    // also the DRAM alignment; tile pages and tile-width row-major pages are multiples of it, so
    // that mode is not accounted for separately here.)
    const uint64_t allocation_granule = allocator.get_alignment(tt::tt_metal::BufferType::DRAM);
    return static_cast<uint32_t>(tt::align(std::max(bytes_on_fullest_bank, allocation_granule), allocation_granule));
}

bool is_enough_space(
    const Tensor& input_tensor_a,
    const uint32_t input_single_tile_size,
    const uint32_t output_single_tile_size,
    const uint32_t num_tiles_per_row,
    const uint32_t staging_bytes_per_tile,
    const uint32_t fixed_staging_bytes,
    const uint32_t reserved_l1_bytes_per_core) {
    uint32_t max_l1_space = get_max_l1_space(input_tensor_a);
    max_l1_space = max_l1_space > reserved_l1_bytes_per_core ? max_l1_space - reserved_l1_bytes_per_core : 0;
    uint32_t estimated_size_of_cbs = get_estimated_size_of_cbs(
        input_tensor_a,
        input_single_tile_size,
        output_single_tile_size,
        num_tiles_per_row,
        staging_bytes_per_tile,
        fixed_staging_bytes);
    return max_l1_space > estimated_size_of_cbs;
}

ttnn::Tensor pad_to_tile_vol(
    const ttnn::Tensor& tensor,
    const float value,
    const bool use_multicore,
    const std::optional<MemoryConfig>& memory_config) {
    const auto& logical_shape = tensor.logical_shape();
    auto padded_shape = tensor.padded_shape();
    auto rank = logical_shape.rank();
    if (padded_shape[-1] % tt::constants::TILE_WIDTH != 0 || padded_shape[-2] % tt::constants::TILE_HEIGHT != 0) {
        TT_FATAL(rank >= 2, "rank of tensor to pad to tile must be at least 2 but is {}", rank);

        auto padded_height = tt::round_up(padded_shape[-2], tt::constants::TILE_HEIGHT);
        auto padded_width = tt::round_up(padded_shape[-1], tt::constants::TILE_WIDTH);
        uint32_t num_non_hw_dims = rank - 2u;
        auto padding_vec = ttsl::SmallVector<std::array<uint32_t, 2>>(num_non_hw_dims, {0, 0});
        padding_vec.reserve(rank);
        padding_vec.emplace_back(0, padded_height - padded_shape[-2]);
        padding_vec.emplace_back(0, padded_width - padded_shape[-1]);

        auto padded_output = ttnn::pad(tensor, padding_vec, value, use_multicore, memory_config);
        TT_FATAL(
            padded_output.padded_shape()[-1] % tt::constants::TILE_WIDTH == 0 &&
                padded_output.padded_shape()[-2] % tt::constants::TILE_HEIGHT == 0,
            "pad_to_tile_vol: output tensor must be divisible by tile size");
        return padded_output;
    }
    return tensor;
}
uint32_t wrap_index(int index, int size) { return index < 0 ? size + index : index; }

namespace {
// Rounds to nearest and clamps to Int's range; NaN gives 0.
template <typename Int>
Int saturating_float_to_int(float f) {
    if (std::isnan(f)) {
        return 0;
    }
    if (f >= static_cast<float>(std::numeric_limits<Int>::max())) {
        return std::numeric_limits<Int>::max();
    }
    if (f <= static_cast<float>(std::numeric_limits<Int>::min())) {
        return std::numeric_limits<Int>::min();
    }
    return static_cast<Int>(std::round(f));
}
}  // namespace

uint16_t float_to_uint16(float f) { return saturating_float_to_int<uint16_t>(f); }

// based off pack_two_bfloat16_into_uint32
uint32_t pack_two_uint16_into_uint32(std::pair<uint16_t, uint16_t> two_uint16s) {
    // first -> lower 16
    // second -> upper 16
    return (uint32_t)two_uint16s.first | ((uint32_t)two_uint16s.second << 16);
}

namespace {
ttnn::Shape default_tile_padded_shape(const ttnn::Tensor& tensor) {
    return tt::tt_metal::TensorSpec(
               tensor.logical_shape(),
               tt::tt_metal::TensorLayout(tensor.dtype(), tensor.tensor_spec().page_config(), MemoryConfig{}))
        .padded_shape();
}
}  // namespace

bool has_non_default_tile_padding(const ttnn::Tensor& tensor) {
    // Only 32x32 tiles count: the rebuild that removes the padding (an untilize and a tilize) takes no other tile.
    const auto& tile = tensor.tensor_spec().tile();
    if (tensor.layout() != Layout::TILE || tensor.is_sharded() || tile.get_height() != tt::constants::TILE_HEIGHT ||
        tile.get_width() != tt::constants::TILE_WIDTH) {
        return false;
    }
    // The usual case, decided without building a TensorSpec: no outer padding, and less than a tile of it in H and W.
    const auto& logical = tensor.logical_shape();
    const auto& padded = tensor.padded_shape();
    const int rank = static_cast<int>(logical.rank());
    if (rank >= 2 && padded.rank() == logical.rank() && padded[-1] - logical[-1] < tile.get_width() &&
        padded[-2] - logical[-2] < tile.get_height() &&
        std::equal(padded.cbegin(), padded.cend() - 2, logical.cbegin())) {
        return false;
    }
    return padded != default_tile_padded_shape(tensor);
}

bool padding_tiles_precede_data(const ttnn::Tensor& tensor) {
    if (!has_non_default_tile_padding(tensor)) {
        return false;
    }
    const auto& padded = tensor.padded_shape();
    const auto default_padded = default_tile_padded_shape(tensor);
    const auto& tile = tensor.tensor_spec().tile();
    const int rank = static_cast<int>(padded.rank());
    // Both shapes in tiles, in page order: the outer dims, then tile rows, then tile columns.
    const auto tiles = [&](const ttnn::Shape& shape, int dim) {
        if (dim == rank - 1) {
            return shape[dim] / tile.get_width();
        }
        return dim == rank - 2 ? shape[dim] / tile.get_height() : shape[dim];
    };
    // A default page lands at the same index among the padded pages only if every dim inside one that holds more than
    // one default tile is unpadded; dims of a single default tile can be padded, since their padding comes after it.
    int outer = 0;
    while (outer < rank && tiles(default_padded, outer) == 1) {
        ++outer;
    }
    for (int dim = outer + 1; dim < rank; ++dim) {
        if (tiles(padded, dim) != tiles(default_padded, dim)) {
            return true;
        }
    }
    return false;
}

ttnn::Tensor with_default_tile_padding(
    const ttnn::Tensor& tensor, const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    if (!has_non_default_tile_padding(tensor)) {
        return tensor;
    }
    return ttnn::reshape(
        tensor,
        tensor.logical_shape(),
        /*memory_config=*/std::nullopt,
        /*pad_value=*/std::nullopt,
        TileReshapeMapMode::CACHE,
        sub_core_grids);
}

namespace {

// Appends whole zero tiles to a TILE tensor with the default padding until its padded shape is `padded_shape`. Tiles
// are copied as they are, so every value keeps its bits.
ttnn::Tensor with_whole_padding_tiles(const ttnn::Tensor& tensor, const ttnn::Shape& padded_shape) {
    const auto& current = tensor.padded_shape();
    if (current == padded_shape) {
        return tensor;
    }
    TT_FATAL(
        current.rank() == padded_shape.rank(), "Cannot pad shape {} to {}: the ranks differ", current, padded_shape);
    ttsl::SmallVector<std::array<uint32_t, 2>> padding;
    for (size_t i = 0; i < current.rank(); ++i) {
        TT_FATAL(padded_shape[i] >= current[i], "Cannot pad shape {} to the smaller {}", current, padded_shape);
        padding.push_back({0, padded_shape[i] - current[i]});
    }
    // Viewed with its padding as data, the tensor is tile aligned and pad only moves tiles.
    const auto padded = ttnn::pad(ttnn::experimental::view(tensor, current, current), padding, 0.0f);
    return ttnn::experimental::view(padded, tensor.logical_shape(), padded_shape);
}

// The dtype to move tiles of `dtype` in with pad: `dtype` itself, or for one that pad does not take, a wider one that
// holds all of its values.
DataType pad_dtype(const DataType dtype) {
    switch (dtype) {
        case DataType::BFLOAT4_B: return DataType::BFLOAT8_B;
        case DataType::UINT8: return DataType::UINT16;
        case DataType::INT8: return DataType::INT32;
        default: return dtype;
    }
}

}  // namespace

ttnn::Tensor allocate_with_default_padding(const ttnn::Tensor& output) {
    return ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            output.logical_shape(),
            tt::tt_metal::TensorLayout(output.dtype(), output.tensor_spec().page_config(), output.memory_config())),
        output.device(),
        output.tensor_topology());
}

void copy_into_padded_output(const ttnn::Tensor& result, const ttnn::Tensor& output) {
    const DataType dtype = pad_dtype(result.dtype());
    if (dtype == result.dtype()) {
        ttnn::copy(with_whole_padding_tiles(result, output.padded_shape()), output);
        return;
    }
    ttnn::typecast(
        with_whole_padding_tiles(ttnn::typecast(result, dtype), output.padded_shape()),
        output.dtype(),
        output.memory_config(),
        output);
}

uint32_t pack_scalar_into_uint32(DataType dtype, float value) {
    // No default, so -Wswitch rejects a new DataType without a case here.
    switch (dtype) {
        case DataType::FLOAT32: return std::bit_cast<uint32_t>(value);
        case DataType::BFLOAT16: return pack_two_bfloat16_into_uint32({bfloat16(value), bfloat16(value)});
        case DataType::UINT16: {
            const uint16_t v = float_to_uint16(value);
            return pack_two_uint16_into_uint32({v, v});
        }
        // 32-bit integers truncate, matching fill_pad and the single-core tile pad.
        case DataType::INT32: return std::bit_cast<uint32_t>(saturating_float_to_int<int32_t>(std::trunc(value)));
        case DataType::UINT32: return saturating_float_to_int<uint32_t>(std::trunc(value));
        // UINT8 truncates like the 32-bit integers and fills all four bytes.
        case DataType::UINT8: return saturating_float_to_int<uint8_t>(std::trunc(value)) * 0x01010101u;
        case DataType::BFLOAT8_B:
        case DataType::BFLOAT4_B:
        case DataType::FP8_E4M3:
        case DataType::INT8:
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2:
        case DataType::INVALID: break;
    }
    TT_THROW("Cannot pack a scalar value for dtype {}", dtype);
}

float numeric_pad_value_to_op_pad_value(DataType dtype, float value) {
    return dtype == DataType::INT32 ? std::bit_cast<float>(pack_scalar_into_uint32(DataType::INT32, value)) : value;
}

ttnn::Shape compute_padded_shape(
    ttnn::Shape logical_shape, const uint32_t /*tile_height*/, const uint32_t /*tile_width*/) {
    // Special case: if input tensor is 1D row-major, after tiling output tensor will have
    // 1D logical shape but 2D padded shape
    if (logical_shape.rank() == 1) {
        logical_shape = ttnn::Shape({1, logical_shape[0]});
    }

    ttsl::SmallVector<uint32_t> output_shape_vec(logical_shape.rank());
    std::copy(logical_shape.cbegin(), logical_shape.cend(), output_shape_vec.begin());

    const std::array<uint32_t, 2> tile_shape = {tt::constants::TILE_WIDTH, tt::constants::TILE_HEIGHT};
    auto shapeit = tile_shape.rbegin();

    std::for_each(output_shape_vec.rbegin(), output_shape_vec.rbegin() + 2, [&shapeit](auto& x) {
        x = tt::round_up(x, *(shapeit++));
    });

    return ttnn::Shape(output_shape_vec);
}

ttnn::Shape pad_to_tile_shape(const ttnn::Shape& unpadded_shape) {
    using namespace tt::constants;
    auto rank = unpadded_shape.rank();
    TT_FATAL(rank >= 1, "rank of shape to pad to tile shape must be at least 1 but is {}", rank);
    ttsl::SmallVector<uint32_t> padded_shape_vec(rank);

    for (auto i = 0; i < rank; ++i) {
        padded_shape_vec[i] = unpadded_shape[i];
    }
    if (rank >= 1) {
        auto w = tt::round_up(unpadded_shape[rank - 1], TILE_WIDTH);
        padded_shape_vec[rank - 1] = w;
    }
    if (rank >= 2) {
        auto h = tt::round_up(unpadded_shape[rank - 2], TILE_HEIGHT);
        padded_shape_vec[rank - 2] = h;
    }
    return Shape(padded_shape_vec);
}

std::array<uint32_t, 2> compute_block_sharded_shard_shape(
    const std::array<uint32_t, 2>& squeezed_tensor_hw,
    const tt::tt_metal::Layout& layout,
    const tt::tt_metal::CoreCoord& grid_size,
    const tt::tt_metal::ShardOrientation& orientation,
    const uint32_t total_num_cores) {
    TT_FATAL(
        grid_size.y * grid_size.x == total_num_cores,
        "compute_block_sharded_shard_shape received a core grid shape that does not match the total number of cores");
    auto adjusted_grid_size = grid_size;
    if (orientation == tt::tt_metal::ShardOrientation::COL_MAJOR) {
        // for col major, we partition the width of the tensor along the height of the core grid
        std::swap(adjusted_grid_size.x, adjusted_grid_size.y);
    }

    auto [tensor_height, tensor_width] = squeezed_tensor_hw;
    auto tensor_height_padded_to_tile =
        layout == tt::tt_metal::Layout::TILE
            ? tt::round_up(tensor_height, adjusted_grid_size.y * tt::constants::TILE_HEIGHT)
            : tensor_height;
    std::array<uint32_t, 2> shard_shape = {
        tt::div_up(tensor_height_padded_to_tile, adjusted_grid_size.y), tt::div_up(tensor_width, adjusted_grid_size.x)};

    return shard_shape;
}

std::array<uint32_t, 2> compute_width_sharded_shard_shape(
    const std::array<uint32_t, 2>& squeezed_tensor_hw, const uint32_t total_num_cores) {
    return {squeezed_tensor_hw[0], tt::div_up(squeezed_tensor_hw[1], total_num_cores)};
}

std::array<uint32_t, 2> compute_height_sharded_shard_shape(
    const std::array<uint32_t, 2>& squeezed_tensor_hw,
    const tt::tt_metal::Layout& layout,
    const uint32_t total_num_cores) {
    auto [tensor_height, tensor_width] = squeezed_tensor_hw;
    auto squeezed_height_padded_to_tile =
        layout == tt::tt_metal::Layout::TILE ? tt::round_up(tensor_height, total_num_cores * tt::constants::TILE_HEIGHT)
                                             : tensor_height;
    return {tt::div_up(squeezed_height_padded_to_tile, total_num_cores), tensor_width};
}

ttnn::MemoryConfig create_sharded_memory_config(
    const ttnn::Shape& logical_shape,
    const tt::tt_metal::CoreRangeSet& core_grid,
    const ShardStrategy& strategy,
    const tt::tt_metal::ShardOrientation& orientation,
    std::optional<std::array<uint32_t, 2>> shard_shape,
    const tt::tt_metal::Layout& layout) {
    auto rank = logical_shape.rank();
    TT_FATAL(rank >= 2, "rank of tensor to shard must be at least 2.");

    tt::tt_metal::TensorMemoryLayout tensor_memory_layout{};
    if (strategy == ShardStrategy::BLOCK) {
        tensor_memory_layout = tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED;
    } else if (strategy == ShardStrategy::WIDTH) {
        tensor_memory_layout = tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED;
    } else if (strategy == ShardStrategy::HEIGHT) {
        tensor_memory_layout = tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED;
    }

    auto height = logical_shape[-2];
    auto width = logical_shape[-1];
    std::array<uint32_t, 2> computed_shard_shape{};

    if (shard_shape.has_value()) {
        computed_shard_shape = shard_shape.value();
    } else {
        uint32_t batch_size = 1;
        for (int i = 0; i < rank - 2; i++) {
            batch_size *= logical_shape[i];
        }

        auto tensor_height = batch_size * height;
        auto tensor_width = width;
        std::array<uint32_t, 2> squeezed_tensor_hw{tensor_height, tensor_width};
        auto total_num_cores = core_grid.num_cores();
        CoreCoord grid_size = core_grid.bounding_box().grid_size();

        switch (strategy) {
            case ShardStrategy::BLOCK:
                computed_shard_shape = compute_block_sharded_shard_shape(
                    squeezed_tensor_hw, layout, grid_size, orientation, total_num_cores);
                break;
            case ShardStrategy::WIDTH:
                computed_shard_shape = compute_width_sharded_shard_shape(squeezed_tensor_hw, total_num_cores);
                break;
            case ShardStrategy::HEIGHT: {
                // A tiled tensor pads each batch's height to a whole tile, so shards must cover the padded rows.
                const uint32_t physical_height = layout == tt::tt_metal::Layout::TILE
                                                     ? batch_size * tt::round_up(height, tt::constants::TILE_HEIGHT)
                                                     : tensor_height;
                computed_shard_shape =
                    compute_height_sharded_shard_shape({physical_height, tensor_width}, layout, total_num_cores);
                break;
            }
            default: TT_ASSERT(false, "Invalid shard strategy");
        }
    }

    if (layout == tt::tt_metal::Layout::TILE) {
        auto [shard_height, shard_width] = computed_shard_shape;
        auto tile_divides_shard_height = shard_height % tt::constants::TILE_HEIGHT == 0;
        auto tile_divides_shard_width = shard_width % tt::constants::TILE_WIDTH == 0;
        TT_FATAL(
            tile_divides_shard_width && tile_divides_shard_height,
            "For sharding tiled tensors, the shard shape must fit neatly into tiles but "
            "create_sharded_memory_config got shard width {} and shard height {} while "
            "on this architecture we have tile width {} and tile height {}",
            computed_shard_shape[0],
            computed_shard_shape[1],
            tt::constants::TILE_WIDTH,
            tt::constants::TILE_HEIGHT);
    }

    auto shard_spec = tt::tt_metal::ShardSpec(core_grid, computed_shard_shape, orientation);
    return ttnn::MemoryConfig(tensor_memory_layout, ttnn::BufferType::L1, shard_spec);
}

std::pair<uint32_t, std::array<uint32_t, 2>> tensor_coord_to_height_sharded_coord(
    const std::span<const uint32_t>& tensor_shape,
    const std::span<const uint32_t>& shard_shape,
    const std::span<const uint32_t>& tensor_coord) {
    std::array<uint32_t, 2> tensor_shape_2d{0, 0};
    for (size_t i = 0; i < tensor_shape.size(); i++) {
        if (i == tensor_shape.size() - 1) {
            // width dimension, goes unmodified
            tensor_shape_2d[1] = tensor_shape[i];
        } else {
            // height dimension, squeeze into 2D shape
            if (tensor_shape_2d[0] == 0) {
                // first time we've seen this dimension
                tensor_shape_2d[0] = tensor_shape[i];
            } else {
                tensor_shape_2d[0] *= tensor_shape[i];
            }
        }
    }

    std::array<uint32_t, 2> tensor_coord_2d{0, tensor_coord.back()};
    uint32_t height_2d = 0;
    for (size_t i = 0; i < tensor_coord.size() - 1; i++) {
        std::vector<uint32_t> page_shapes(tensor_shape.begin() + i + 1, tensor_shape.end() - 1);
        auto component_sum =
            tensor_coord[i] * std::accumulate(page_shapes.begin(), page_shapes.end(), 1, std::multiplies<uint32_t>());
        height_2d += component_sum;
    }
    tensor_coord_2d[0] = height_2d;

    uint32_t shard_height = shard_shape[0];
    uint32_t w_in_shard = tensor_coord_2d[1];
    uint32_t h_in_shard = height_2d % shard_height;
    uint32_t which_shard = height_2d / shard_height;

    std::array<uint32_t, 2> shard_coord{h_in_shard, w_in_shard};
    return std::make_pair(which_shard, shard_coord);
}

uint32_t get_num_pages(const ttnn::Tensor& tensor) {
    if (tensor.layout() == ttnn::ROW_MAJOR_LAYOUT) {
        return tt::div_up(tensor.padded_shape().volume(), tensor.padded_shape()[-1]);
    }
    const auto& tile_shape = tensor.tensor_spec().tile().get_tile_shape();
    return tt::div_up(tensor.padded_shape().volume(), tile_shape[0] * tile_shape[1]);
}

uint32_t per_shard_page_size_bytes(const ttnn::Tensor& t, uint32_t row_bytes) {
    const auto& mc = t.memory_config();
    if (mc.is_sharded() && (mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED ||
                            mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED)) {
        const auto& spec = mc.shard_spec().value();
        return spec.shape[1] * t.element_size();
    }
    if (mc.is_sharded()) {
        return static_cast<uint32_t>(t.mesh_buffer().aligned_page_size());
    }
    return row_bytes;
}

bool has_subaligned_shard_row(
    const tt::tt_metal::distributed::MeshDevice& device,
    const tt::tt_metal::MemoryConfig& memory_config,
    uint32_t element_size) {
    if (!memory_config.shard_spec().has_value()) {
        return false;
    }
    const auto layout = memory_config.memory_layout();
    if (layout != tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED &&
        layout != tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED) {
        return false;
    }
    const uint32_t alignment =
        tt::tt_metal::experimental::get_device_properties(device).alignment(memory_config.buffer_type());
    return (memory_config.shard_spec()->shape[1] * element_size) % alignment != 0;
}

bool has_subaligned_shard_row(
    const ttnn::Tensor& tensor, const tt::tt_metal::MemoryConfig& memory_config, uint32_t element_size) {
    const auto* device = tensor.device();
    return device != nullptr && has_subaligned_shard_row(*device, memory_config, element_size);
}

namespace detail {

bool may_split_rows(const tt::tt_metal::MemoryConfig& memory_config) {
    return memory_config.is_sharded() &&
           (memory_config.memory_layout() != tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED ||
            memory_config.created_with_nd_shard_spec());
}

}  // namespace detail

bool has_subaligned_split_row(
    const tt::tt_metal::distributed::MeshDevice& device, const tt::tt_metal::TensorSpec& spec) {
    const auto& memory_config = spec.memory_config();
    if (spec.layout() != tt::tt_metal::Layout::ROW_MAJOR || !detail::may_split_rows(memory_config)) {
        return false;
    }
    // The row-major page is one shard row; the same precedence as the page shape (page_config.cpp).
    uint32_t shard_width = 0;
    if (memory_config.shard_spec().has_value()) {
        shard_width = memory_config.shard_spec()->shape[1];
    } else if (memory_config.nd_shard_spec().has_value()) {
        shard_width = memory_config.nd_shard_spec()->shard_shape[-1];
    } else {
        return false;
    }
    if (shard_width >= spec.padded_shape()[-1]) {
        return false;
    }
    const uint32_t alignment =
        tt::tt_metal::experimental::get_device_properties(device).alignment(memory_config.buffer_type());
    return spec.compute_page_size_bytes() % alignment != 0;
}

bool has_folded_split_row(const tt::tt_metal::TensorSpec& spec) {
    const auto& memory_config = spec.memory_config();
    if (spec.layout() != tt::tt_metal::Layout::ROW_MAJOR || !detail::may_split_rows(memory_config)) {
        return false;
    }
    uint32_t shard_width = 0;
    if (memory_config.shard_spec().has_value()) {
        shard_width = memory_config.shard_spec()->shape[1];
    } else if (memory_config.nd_shard_spec().has_value()) {
        shard_width = memory_config.nd_shard_spec()->shard_shape[-1];
    } else {
        return false;
    }
    const uint32_t row_width = spec.padded_shape()[-1];
    if (shard_width == 0) {
        return false;
    }
    // The page grid the buffer builds (TensorLayout::compute_buffer_sharding_args): from the ND shard spec when the
    // config has one, with ROW_MAJOR pages one row high and one shard wide.
    tt::tt_metal::Shape tensor_pages = spec.padded_shape();
    if (tensor_pages.rank() < 2) {
        tensor_pages = tt::tt_metal::Shape({1, row_width});
    }
    tt::tt_metal::Shape shard_pages = memory_config.nd_shard_spec().has_value()
                                          ? memory_config.nd_shard_spec()->shard_shape
                                          : tt::tt_metal::Shape(memory_config.shard_spec()->shape);
    if (shard_pages.rank() > tensor_pages.rank()) {
        return false;
    }
    const uint32_t pages_per_row = tt::div_up(row_width, shard_width);
    tensor_pages[-1] = pages_per_row;
    shard_pages[-1] = tt::div_up(shard_pages[-1], shard_width);
    // The buffer squeezes its page grid; when a one-page-high shard dim is merged into the row's pages, the
    // innermost dim no longer holds one row's pages and the kernels can't recover the row-to-page stride.
    const auto squeezed = tt::tt_metal::detail::squeeze_shape_ranks(tensor_pages, shard_pages);
    if (shard_width >= row_width) {
        // One page per row, but when the rows' shard dim doesn't divide the tensor's, the squeeze leaves the row count
        // as the innermost dim and the kernels derive pages-per-row from it. A rank-1 result is read as one page per
        // row.
        return squeezed.first.rank() > 1 && tt::div_up(squeezed.first[-1], squeezed.second[-1]) != 1;
    }
    return squeezed.first[-1] != pages_per_row;
}

bool needs_interleaved_row_staging(
    const tt::tt_metal::distributed::MeshDevice& device, const tt::tt_metal::TensorSpec& spec) {
    return has_subaligned_split_row(device, spec) || has_folded_split_row(spec);
}

namespace detail {

Tensor launch_through_interleaved(
    const Tensor& input,
    const tt::tt_metal::TensorSpec& output_spec,
    const std::optional<Tensor>& preallocated_output,
    const ShardRowLaunch& launch,
    bool stage_input,
    bool stage_output) {
    const auto interleaved = [](const tt::tt_metal::MemoryConfig& memory_config) {
        return tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, memory_config.buffer_type());
    };
    const Tensor moved_input = stage_input ? ttnn::to_memory_config(input, interleaved(input.memory_config())) : input;
    const auto& output_memory_config = output_spec.memory_config();
    if (!stage_output && preallocated_output.has_value()) {
        // Only the input needed staging: write straight into the preallocated output.
        return launch(moved_input, std::nullopt);
    }
    if (!stage_output) {
        // The output config was derived from the input before it moved; the moved input would derive another.
        Tensor output = launch(moved_input, output_memory_config);
        if (is_functionally_same_memory_config(output.memory_config(), output_memory_config)) {
            return output;
        }
        return ttnn::to_memory_config(output, output_memory_config);
    }
    const Tensor staged = launch(moved_input, interleaved(output_memory_config));
    return ttnn::to_memory_config(staged, output_memory_config, std::nullopt, preallocated_output);
}

}  // namespace detail

void push_buffer_set(
    tt::tt_metal::ProgramDescriptor& desc,
    const BlockBufferSet& set,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    tt::DataFormat input_cb_data_format,
    tt::DataFormat output_cb_data_format,
    uint32_t dram_alignment,
    uint32_t tile_height,
    const std::optional<tt::tt_metal::TileDescriptor>& tile) {
    // The staging buffer is used by the reader when the DRAM source row and the L1 destination have
    // different alignment offsets: the reader rounds the source address down to a dram_alignment
    // boundary, issues one noc_async_read of (row_bytes + dram_alignment) into this buffer, then
    // copies the correctly-offset slice into the input buffer.
    //   row_bytes  = tile_width * elt_size * block_tiles  (one row of a block)
    //              = input_single_tile_size / tile_height * block_tiles
    //   + dram_alignment    : tail bytes from rounding the DRAM read down to alignment
    //   + dram_alignment    : headroom for aligning the L1 write pointer up to dram_alignment
    //                         (get_write_ptr only guarantees L1 alignment, not DRAM alignment)
    //
    // Only the tilize direction has such a reader; an untilize set leaves staging_index unset.
    if (set.staging_index.has_value()) {
        const uint32_t input_row_bytes = input_single_tile_size / tile_height;
        const uint32_t temp_cb_size = input_row_bytes * set.block_tiles + 2 * dram_alignment;

        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = temp_cb_size,
            .core_ranges = set.core_ranges,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = *set.staging_index,
                .data_format = input_cb_data_format,
                .page_size = temp_cb_size,
            }}},
        });
    }
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = set.block_tiles * input_single_tile_size,
        .core_ranges = set.core_ranges,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = set.input_index,
            .data_format = input_cb_data_format,
            .page_size = input_single_tile_size,
            .tile = tile,
        }}},
    });
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = set.block_tiles * output_single_tile_size,
        .core_ranges = set.core_ranges,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = set.output_index,
            .data_format = output_cb_data_format,
            .page_size = output_single_tile_size,
            .tile = tile,
        }}},
    });
}

namespace {

// What make_block_plan splits: the grid, the tiled shape, and the block-size limit (what the L1 free
// right now allows, capped by max_block_tiles). block_l1_fit reads the same inputs, so the plan and
// its cache key cannot disagree.
struct BlockSplitInputs {
    tt::tt_metal::CoreCoord grid_size;
    tt::tt_metal::CoreRangeSet available_grid;
    uint32_t num_tiles_per_col = 0;
    uint32_t num_tiles_per_row = 0;
    uint32_t num_blocks = 0;
    uint32_t cb_block_size_limit = 0;
};

BlockSplitInputs block_split_inputs(
    BlockDirection direction,
    BlockCoreOrder core_order,
    const Tensor& input_tensor,
    const ttnn::Shape& output_padded_shape,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t tile_height,
    uint32_t tile_width,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    std::optional<uint32_t> max_block_tiles) {
    const bool has_staging = (direction == BlockDirection::Tilize);

    TT_FATAL(
        core_order == BlockCoreOrder::ColumnMajor || !sub_core_grids.has_value(),
        "RowMajor core order splits over the whole grid and cannot honour sub_core_grids");

    BlockSplitInputs in;
    in.grid_size = input_tensor.device()->compute_with_storage_grid_size();
    in.available_grid =
        sub_core_grids.has_value()
            ? sub_core_grids.value()
            : tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {in.grid_size.x - 1, in.grid_size.y - 1}));

    // Tilize splits over the output (tiled) shape; untilize over the input (tiled) shape. They only
    // coincide when nothing is padded away -- see BlockDirection.
    const auto& padded = (direction == BlockDirection::Tilize) ? output_padded_shape : input_tensor.padded_shape();
    in.num_tiles_per_col = padded[-2] / tile_height;
    in.num_tiles_per_row = padded[-1] / tile_width;
    in.num_blocks = (padded[-1] * padded[-2]) / (tile_height * tile_width);

    // Fold the staging buffer (bytes/tile + fixed) into the limit or the region overruns L1. Only
    // the tilize direction has one, so untilize budgets the input/output pair alone.
    const uint32_t max_l1_size = get_max_l1_space(input_tensor);
    const uint32_t dram_alignment =
        tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).dram_alignment();
    const uint32_t staging_bytes_per_tile = has_staging ? (input_single_tile_size / tile_height) : 0;
    const uint32_t fixed_staging_bytes = has_staging ? (2 * dram_alignment) : 0;
    const uint32_t budget_for_tiles = (max_l1_size > fixed_staging_bytes) ? (max_l1_size - fixed_staging_bytes) : 0;
    const uint32_t bytes_per_tile_pair = input_single_tile_size + output_single_tile_size + staging_bytes_per_tile;
    const uint32_t l1_block_size_limit = (bytes_per_tile_pair == 0) ? 0 : budget_for_tiles / bytes_per_tile_pair;
    in.cb_block_size_limit =
        max_block_tiles.has_value() ? std::min(l1_block_size_limit, *max_block_tiles) : l1_block_size_limit;
    return in;
}

}  // namespace

BlockL1Fit block_l1_fit(
    BlockDirection direction,
    BlockCoreOrder core_order,
    const Tensor& input_tensor,
    const ttnn::Shape& output_padded_shape,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t tile_height,
    uint32_t tile_width,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    std::optional<uint32_t> max_block_tiles) {
    const BlockSplitInputs in = block_split_inputs(
        direction,
        core_order,
        input_tensor,
        output_padded_shape,
        input_single_tile_size,
        output_single_tile_size,
        tile_height,
        tile_width,
        sub_core_grids,
        max_block_tiles);
    const size_t grid_area = (core_order == BlockCoreOrder::RowMajor)
                                 ? static_cast<size_t>(in.grid_size.x) * in.grid_size.y
                                 : in.available_grid.num_cores();

    // The fit is a pure function of these five values, but the fallback search behind it costs about
    // 30 us for a wide row on a few cores, too much for every dispatch. Cache hits repeat the same
    // shape at the same free L1, so a few recent answers per thread cover them.
    using FitKey = std::tuple<size_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    const FitKey key{grid_area, in.num_blocks, in.num_tiles_per_row, in.num_tiles_per_col, in.cb_block_size_limit};
    constexpr size_t kRecentFits = 8;
    thread_local std::array<std::optional<std::pair<FitKey, BlockL1Fit>>, kRecentFits> recent_fits;
    thread_local size_t next_slot = 0;
    for (const auto& recent : recent_fits) {
        if (recent.has_value() && recent->first == key) {
            return recent->second;
        }
    }

    // split_blocks_for_tilize_wh only falls back to smaller blocks when the unconstrained block is
    // larger than the limit (free L1, capped by max_block_tiles); otherwise neither enters the split.
    BlockL1Fit fit;
    const auto unconstrained =
        ttnn::compute_ncores_wh(grid_area, in.num_blocks, in.num_tiles_per_row, in.num_tiles_per_col);
    if (unconstrained.single_block_size > in.cb_block_size_limit) {
        fit = BlockL1Fit{
            .limited = true,
            .sizes = ttnn::try_compute_ncores_wh_sb(
                grid_area, in.num_blocks, in.num_tiles_per_row, in.num_tiles_per_col, in.cb_block_size_limit),
        };
    }
    recent_fits[next_slot] = std::make_pair(key, fit);
    next_slot = (next_slot + 1) % kRecentFits;
    return fit;
}

BlockPlan make_block_plan(
    BlockDirection direction,
    BlockCoreOrder core_order,
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t tile_height,
    uint32_t tile_width,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    std::optional<uint32_t> max_block_tiles) {
    const bool has_staging = (direction == BlockDirection::Tilize);
    BlockSplitInputs in = block_split_inputs(
        direction,
        core_order,
        input_tensor,
        output_tensor.padded_shape(),
        input_single_tile_size,
        output_single_tile_size,
        tile_height,
        tile_width,
        sub_core_grids,
        max_block_tiles);

    BlockPlan plan;
    plan.split =
        (core_order == BlockCoreOrder::RowMajor)
            ? ttnn::split_blocks_for_tilize_wh(
                  in.grid_size, in.num_blocks, in.num_tiles_per_row, in.num_tiles_per_col, in.cb_block_size_limit)
            : ttnn::split_blocks_for_tilize_wh(
                  in.available_grid, in.num_blocks, in.num_tiles_per_row, in.num_tiles_per_col, in.cb_block_size_limit);

    // The work split hands out exactly two block widths, so there are exactly two buffer sets:
    //
    //   full     - `single_sub_block_size` tiles wide: the full-block cores, plus the cliff-*column*
    //              cores (a short column still processes full-width blocks).
    //   cliffrow - `single_block_size_cliff_row` tiles wide: the cores holding the narrow block at
    //              the end of a row, plus the corner core that is both cliff-row and cliff-column.
    //
    // Each set gets its own indices and its own sizes, so no index is ever re-used at two different
    // sizes. Either set may be empty for a given shape.
    plan.full = BlockBufferSet{
        .staging_index = has_staging ? std::optional<uint8_t>{static_cast<uint8_t>(tt::CBIndex::c_1)} : std::nullopt,
        .input_index = static_cast<uint8_t>(tt::CBIndex::c_0),
        .output_index = static_cast<uint8_t>(tt::CBIndex::c_16),
        .block_tiles = plan.split.single_sub_block_size,
        .core_ranges = plan.split.core_range.merge(
            plan.split.has_cliff_col ? plan.split.cliff_col_core_range : tt::tt_metal::CoreRangeSet{}),
    };
    plan.cliffrow = BlockBufferSet{
        .staging_index = has_staging ? std::optional<uint8_t>{static_cast<uint8_t>(tt::CBIndex::c_3)} : std::nullopt,
        .input_index = static_cast<uint8_t>(tt::CBIndex::c_2),
        .output_index = static_cast<uint8_t>(tt::CBIndex::c_17),
        .block_tiles = plan.split.single_block_size_cliff_row,
        .core_ranges = plan.split.has_cliff_row ? plan.split.cliff_row_core_range.merge(
                                                      plan.split.has_cliff_col ? plan.split.cliff_col_row_core_range
                                                                               : tt::tt_metal::CoreRangeSet{})
                                                : tt::tt_metal::CoreRangeSet{},
    };
    return plan;
}

const BlockBufferSet& buffer_set_for_core(const BlockPlan& plan, const tt::tt_metal::CoreCoord& core) {
    const bool in_full = !plan.full.empty() && plan.full.core_ranges.contains(core);
    const bool in_cliffrow = !plan.cliffrow.empty() && plan.cliffrow.core_ranges.contains(core);
    TT_FATAL(
        in_full != in_cliffrow,
        "Core {} is covered by {} buffer sets; the work split must place every core in exactly one",
        core.str(),
        (in_full && in_cliffrow) ? "both" : "neither");
    return in_cliffrow ? plan.cliffrow : plan.full;
}

void validate_sub_core_grids_not_empty(const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    TT_FATAL(
        !sub_core_grids.has_value() || sub_core_grids->num_cores() > 0,
        "sub_core_grids must contain at least one core");
}

void validate_default_tile(const ttnn::Tensor& tensor, std::string_view op_name, std::string_view tensor_label) {
    if (tensor.layout() != tt::tt_metal::Layout::TILE) {
        return;
    }
    const auto tile_shape = tensor.tensor_spec().tile().get_tile_shape();
    TT_FATAL(
        tile_shape[0] == tt::constants::TILE_HEIGHT && tile_shape[1] == tt::constants::TILE_WIDTH,
        "{} supports only {}x{} tiles, but {} has a {}x{} tile",
        op_name,
        tt::constants::TILE_HEIGHT,
        tt::constants::TILE_WIDTH,
        tensor_label,
        tile_shape[0],
        tile_shape[1]);
}

bool codegen_supported_on_arch(const ttnn::Tensor& input) {
    const auto* device = input.device();
    if (device == nullptr) {
        return false;
    }
    const auto arch = device->arch();
    return arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE;
}

}  // namespace ttnn::operations::data_movement
