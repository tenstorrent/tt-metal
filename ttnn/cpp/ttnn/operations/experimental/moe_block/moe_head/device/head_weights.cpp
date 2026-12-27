// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The head's weights in their device layouts (prepare_head_weights): the shared expert's per-bank W stream, the
// router's weight, bias and expert index tensors.
#include "head_chip_program.hpp"

#include <algorithm>

namespace ttnn::operations::experimental::moe_block::moe_head {

tt::tt_metal::TensorSpec HeadModel::weight_spec() const {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::Layout;
    using tt::tt_metal::TensorMemoryLayout;
    const uint32_t banks = weight_banks, host_columns = banks * 32;
    const uint32_t host_rows = weight_bank_pages * 32;
    const tt::tt_metal::MemoryConfig memory_config{
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        tt::tt_metal::ShardSpec(
            CoreRangeSet(CoreRange({0, 0}, {banks - 1, 0})),
            {host_rows, 32},
            tt::tt_metal::ShardOrientation::ROW_MAJOR)};
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, host_rows, host_columns}),
        tt::tt_metal::TensorLayout(config.w_dtype, tt::tt_metal::PageConfig(Layout::TILE), memory_config));
}

HeadDeviceWeights prepare_head_weights(
    const HeadModel& model,
    const std::vector<float>& gate,
    const std::vector<float>& up,
    const std::vector<float>& down,
    const std::vector<float>& latent_down,
    const std::vector<float>& router_w,
    const std::vector<float>& router_b,
    const std::vector<uint32_t>& router_to_expert) {
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    const auto& sizing = *model.sizing;
    const auto& shape = model.config.shape;
    const uint32_t hidden_dim = shape.hidden_dim, intermediate = shape.shared_expert_dim * model.tp_size,
                   intermediate_per_chip = shape.shared_expert_dim, tp_size = model.tp_size;
    TT_FATAL(
        up.size() == size_t(intermediate) * hidden_dim && (shape.nongated || up.size() == gate.size()),
        "moe_head: gate / up must be [Is {}, H {}]",
        intermediate,
        hidden_dim);
    TT_FATAL(
        down.size() == size_t(hidden_dim) * intermediate,
        "moe_head: down must be [H {}, Is {}]",
        hidden_dim,
        intermediate);
    const uint32_t projections = shape.nongated ? 1 : 2;
    const uint32_t latent = shape.latent.value_or(0);
    TT_FATAL(
        latent_down.size() == size_t(latent) * hidden_dim,
        "moe_head: latent_down must be [Hr {}, H {}]",
        latent,
        hidden_dim);
    const uint32_t router_candidates = shape.router_candidates;
    const uint32_t experts = router_candidates / shape.fold;
    TT_FATAL(
        router_to_expert.size() == (shape.remap_experts ? experts : 0),
        "moe_head: expected {} router_to_expert entries, got {}",
        shape.remap_experts ? experts : 0,
        router_to_expert.size());
    if (shape.remap_experts) {
        std::vector<bool> seen(experts);
        for (uint32_t id : router_to_expert) {
            TT_FATAL(id < experts && !seen[id], "moe_head: router_to_expert is not a permutation, invalid slot {}", id);
            seen[id] = true;
        }
    }
    TT_FATAL(
        router_w.size() == size_t(router_candidates) * hidden_dim && router_b.size() == router_candidates,
        "moe_head: the router must be [E {}, H {}]",
        router_candidates,
        hidden_dim);
    auto& mesh = *model.mesh;
    const uint32_t banks = model.weight_banks, bank_pages = model.weight_bank_pages;
    const uint32_t host_columns = banks * 32;
    const auto spec = model.weight_spec();
    const uint32_t hidden_per_chip = hidden_dim / tp_size;
    const tt::tt_metal::TensorSpec router_w_spec(
        ttnn::Shape({router_candidates, hidden_per_chip}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    const tt::tt_metal::TensorSpec bias_spec(
        ttnn::Shape({router_candidates, 32}),
        tt::tt_metal::TensorLayout(
            DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    const uint32_t index_rows = router_candidates + (shape.remap_experts ? 32 : 0);
    const tt::tt_metal::TensorSpec index_spec(
        ttnn::Shape({index_rows, 32}),
        tt::tt_metal::TensorLayout(DataType::UINT16, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    std::vector<Tensor> shards;
    for (uint32_t chip_index = 0; chip_index < model.num_chips; ++chip_index) {
        const uint32_t mesh_column = chip_index % model.mesh_columns;
        if (chip_index >= model.mesh_columns) {  // (the stream depends on the mesh column only)
            shards.push_back(shards[mesh_column]);
            continue;
        }
        // A tile of W^T [K, W columns]: its column c is the 32 consecutive values at first + c * stride.
        struct TileSource {
            const float* first;
            size_t stride;
        };
        // (the chip's gate / up as glu_weight's [H, 2 Ic]: tile column 2 i gate i, 2 i + 1 up i; down [Ic, H]; latent
        // [H, latent / TP] - its position's rows of the latent down, transposed)
        auto gate_up_tile = [&](uint32_t k_tile, uint32_t w_tile) -> TileSource {
            const size_t row = size_t(mesh_column) * intermediate_per_chip + size_t(w_tile / projections) * 32;
            const auto& source = shape.nongated || w_tile % 2 ? up : gate;
            return {source.data() + row * hidden_dim + size_t(k_tile) * 32, hidden_dim};
        };
        auto down_tile = [&](uint32_t k_tile, uint32_t w_tile) -> TileSource {
            return {
                down.data() + size_t(w_tile) * 32 * intermediate + size_t(mesh_column) * intermediate_per_chip +
                    size_t(k_tile) * 32,
                intermediate};
        };
        auto latent_tile = [&](uint32_t k_tile, uint32_t w_tile) -> TileSource {
            const size_t row = size_t(mesh_column) * latent / tp_size + size_t(w_tile) * 32;
            return {latent_down.data() + row * hidden_dim + size_t(k_tile) * 32, hidden_dim};
        };
        std::vector<float> host(size_t(bank_pages) * 32 * host_columns);
        // Blocks in each column are dealt round-robin to the rows. Write each block directly
        // to its region, continuing the same row and page sequence across all three projections.
        auto pages = model.weight_region_offsets;
        for (uint32_t x = 0; x < sizing.engine_columns; ++x) {
            uint32_t block = 0;
            auto pack_pass = [&](const auto& source_tile,
                                 uint32_t steps,
                                 uint32_t k_tiles,
                                 uint32_t first,
                                 uint32_t width,
                                 uint32_t latent_first = 0,
                                 uint32_t latent_width = 0) {
                for (uint32_t step = 0; step < steps; ++step, ++block) {
                    const uint32_t region = x * sizing.engine_rows + block % sizing.engine_rows;
                    const uint32_t bank = region % banks;
                    auto& page = pages[region];
                    for (uint32_t k = 0; k < k_tiles; ++k) {
                        for (uint32_t w = 0; w < width + latent_width; ++w, ++page) {
                            const bool is_latent = w >= width;
                            const uint32_t k_tile = step * k_tiles + k;
                            const auto [values, stride] = is_latent ? latent_tile(k_tile, latent_first + (w - width))
                                                                    : source_tile(k_tile, first + w);
                            float* dst = host.data() + size_t(page) * 32 * host_columns + bank * 32;
                            for (uint32_t c = 0; c < 32; ++c) {
                                const float* column = values + c * stride;
                                for (uint32_t r = 0; r < 32; ++r) {
                                    dst[size_t(r) * host_columns + c] = column[r];
                                }
                            }
                        }
                    }
                }
            };

            const uint32_t first_pair = projections * sizing.column_first_pair[x];
            const uint32_t end_pair = first_pair + projections * sizing.column_pairs[x];
            uint32_t pair_column = first_pair;
            uint32_t latent_column = sizing.latent_column_first_tile.empty() ? 0 : sizing.latent_column_first_tile[x];
            for (size_t pass = 0; pass < sizing.gate_up_pass_widths[x].size(); ++pass) {
                const uint32_t latent_width = sizing.gate_up_pass_latent[x][pass];
                const uint32_t pair_width = sizing.gate_up_pass_widths[x][pass] - latent_width;
                // A padding pass repeats the first pair. Latent tiles always follow the live pairs.
                const bool padding = pair_column + pair_width > end_pair;
                pack_pass(
                    gate_up_tile,
                    sizing.num_k_steps,
                    sizing.k_step_tiles,
                    padding ? first_pair : pair_column,
                    pair_width,
                    latent_column,
                    latent_width);
                if (!padding) {
                    pair_column += pair_width;
                }
                latent_column += latent_width;
            }
            for (const auto& pass : model.reduce_scatter->column_passes(mesh_column, x)) {
                pack_pass(down_tile, sizing.down_k_steps, sizing.down_k_step_tiles, pass.first_column, pass.width);
            }
        }
        shards.push_back(Tensor::from_vector(std::move(host), spec));
    }
    HeadDeviceWeights out;
    out.w = ttnn::distributed::from_host_shards(to_mesh_order(std::move(shards), model.topology()), mesh.shape())
                .to_device(&mesh, spec.memory_config());
    // the router: W_r [E, H / TP] (the chip's H slice) bf16, the bias and the expert index as [E, 32] tiles
    std::vector<Tensor> router_shards;
    for (uint32_t chip_index = 0; chip_index < model.num_chips; ++chip_index) {
        const uint32_t mesh_column = chip_index % model.mesh_columns;
        if (chip_index >= model.mesh_columns) {  // (the same H slice in every mesh row)
            router_shards.push_back(router_shards[mesh_column]);
            continue;
        }
        std::vector<float> router_values(size_t(router_candidates) * hidden_per_chip);
        for (uint32_t expert = 0; expert < router_candidates; ++expert) {
            std::copy_n(
                router_w.begin() + size_t(expert) * hidden_dim + mesh_column * hidden_per_chip,
                hidden_per_chip,
                router_values.begin() + size_t(expert) * hidden_per_chip);
        }
        router_shards.push_back(Tensor::from_vector(std::move(router_values), router_w_spec));
    }
    out.router_w =
        ttnn::distributed::from_host_shards(to_mesh_order(std::move(router_shards), model.topology()), mesh.shape())
            .to_device(&mesh, ttnn::DRAM_MEMORY_CONFIG);
    std::vector<float> bias(size_t(router_candidates) * 32);
    // One additional tile per layer holds the permutation. The top-K keys still carry their original ids.
    std::vector<uint16_t> expert_index(size_t(index_rows) * 32);
    std::copy(router_to_expert.begin(), router_to_expert.end(), expert_index.begin() + size_t(router_candidates) * 32);
    for (uint32_t expert = 0; expert < router_candidates; ++expert) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
            bias[size_t(expert) * 32 + lane] = router_b[expert];
            expert_index[size_t(expert) * 32 + lane] = static_cast<uint16_t>(expert);
        }
    }
    std::vector<Tensor> bias_shards(model.num_chips, Tensor::from_vector(bias, bias_spec)),
        index_shards(model.num_chips, Tensor::from_vector(expert_index, index_spec));
    out.router_bias =
        ttnn::distributed::from_host_shards(bias_shards, mesh.shape()).to_device(&mesh, ttnn::DRAM_MEMORY_CONFIG);
    out.router_index =
        ttnn::distributed::from_host_shards(index_shards, mesh.shape()).to_device(&mesh, ttnn::DRAM_MEMORY_CONFIG);
    return out;
}

}  // namespace ttnn::operations::experimental::moe_block::moe_head
