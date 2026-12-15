// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The head's weights in their device layouts (prepare_head_weights): the shared expert's per-bank W stream, the
// router's weight, bias and expert index tensors.
#include "head_chip_program.hpp"

namespace ttnn::operations::experimental::moe_block::moe_head {

tt::tt_metal::TensorSpec HeadModel::weight_spec(uint32_t pages) const {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::Layout;
    using tt::tt_metal::TensorMemoryLayout;
    const uint32_t banks = weight_banks, host_columns = banks * 32;
    const uint32_t host_rows = pages * 32;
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

MoEHeadWeights prepare_head_weights(
    const HeadModel& model,
    const std::vector<float>& gate,
    const std::vector<float>& up,
    const std::vector<float>& down,
    const std::vector<float>& latent_down,
    const std::vector<float>& router_w,
    const std::vector<float>& router_b,
    const std::optional<MoEHeadWeights>& shared) {
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    const auto& sizing = *model.sizing;
    const auto& shape = model.config.shape;
    const uint32_t hidden_dim = shape.hidden_dim, intermediate = shape.shared_expert_dim * model.tp_size,
                   intermediate_per_chip = shape.shared_expert_dim, tp_size = model.tp_size;
    TT_FATAL(
        gate.size() == size_t(intermediate) * hidden_dim && up.size() == gate.size(),
        "moe_head: gate / up must be [Is {}, H {}]",
        intermediate,
        hidden_dim);
    TT_FATAL(
        down.size() == size_t(hidden_dim) * intermediate,
        "moe_head: down must be [H {}, Is {}]",
        hidden_dim,
        intermediate);
    const uint32_t latent = shape.latent.value_or(0);
    TT_FATAL(
        latent_down.size() == size_t(latent) * hidden_dim,
        "moe_head: latent_down must be [Hr {}, H {}]",
        latent,
        hidden_dim);
    const uint32_t router_candidates = shape.router_candidates;
    TT_FATAL(
        router_w.size() == size_t(router_candidates) * hidden_dim && router_b.size() == router_candidates,
        "moe_head: the router must be [E {}, H {}]",
        router_candidates,
        hidden_dim);
    auto& mesh = *model.mesh;
    const uint32_t banks = model.weight_banks, bank_pages = model.weight_bank_pages();
    const auto& layout = model.config.layout;
    const uint32_t host_columns = banks * 32;
    const auto spec = model.weight_spec(bank_pages);
    const auto down_spec = layout.separate_down ? model.weight_spec(model.down_bank_pages) : spec;
    std::vector<Tensor> shards, down_shards;
    if (shared) {
        TT_FATAL(
            layout.separate_down && shared->down && shared->w.device() == &mesh && shared->w.tensor_spec() == spec,
            "moe_head: incompatible shared gate/up weights");
    }
    for (uint32_t chip_index = 0; chip_index < model.num_chips; ++chip_index) {
        const uint32_t mesh_row = chip_index / model.mesh_columns, mesh_column = chip_index % model.mesh_columns;
        const uint32_t ring_position = model.chips.at({mesh_row, mesh_column}).gather_ring.position;
        // (the chip's gate / up as glu_weight's [H, 2 Ic]: tile column 2 i gate i, 2 i + 1 up i; down [Ic, H]; latent
        // [H, latent / TP] - its position's rows of the latent down, transposed)
        // Pack gate/up pairs in the order in which the producer columns
        // finish them. Both down schedules restore the original K positions.
        auto gate_up_value = [&](uint32_t k_row, uint32_t w_column) {
            const uint32_t pair_index = layout.separate_down ? owner::pairs.by_column[w_column / 64] : w_column / 64,
                           odd = (w_column / 32) % 2, lane = w_column % 32;
            const uint32_t row = mesh_column * intermediate_per_chip + pair_index * 32 + lane;
            return (odd ? up : gate)[size_t(row) * hidden_dim + k_row];
        };
        auto down_value = [&](uint32_t k_row, uint32_t w_column) {
            return down[size_t(w_column) * intermediate + mesh_column * intermediate_per_chip + k_row];
        };
        auto latent_value = [&](uint32_t k_row, uint32_t w_column) {
            return latent_down[size_t(ring_position * latent / tp_size + w_column) * hidden_dim + k_row];
        };
        std::vector<float> host(shared ? 0 : size_t(bank_pages) * 32 * host_columns);
        std::vector<float> down_host(size_t(model.down_bank_pages) * 32 * host_columns);
        for (uint32_t core_x = 0; core_x < sizing.engine_columns; ++core_x) {
            // the column's blocks in stream order: a block = [K tiles][width tiles] of 32 x 32
            std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>
                blocks;  // (source, first K row tile, K tiles, first column) + width
            std::vector<uint32_t> widths;
            // (a block's last latent tiles: the latent's columns from the given one; the rest from the source)
            std::vector<std::pair<uint32_t, uint32_t>> block_latent;  // (latent tiles, first latent column)
            const uint32_t gate_up_first_column = 2 * sizing.column_first_pair[core_x];
            uint32_t pair_column = gate_up_first_column, latent_column = sizing.latent_column_first_tile.empty()
                                                                             ? 0
                                                                             : sizing.latent_column_first_tile[core_x];
            for (uint32_t gate_up_pass = 0; gate_up_pass < sizing.gate_up_pass_widths[core_x].size(); ++gate_up_pass) {
                const uint32_t pass_width = sizing.gate_up_pass_widths[core_x][gate_up_pass];
                const uint32_t latent_width = sizing.gate_up_pass_latent[core_x][gate_up_pass];
                const uint32_t pair_width = pass_width - latent_width;
                uint32_t first_column = pair_column;
                if (pair_width && first_column + pair_width >
                                      2 * (sizing.column_first_pair[core_x] +
                                           sizing.column_pairs[core_x])) {  // (a dummy pass: the first pair again)
                    first_column = gate_up_first_column;
                } else {
                    pair_column += pair_width;
                }
                for (uint32_t j = 0; j < sizing.num_k_steps; ++j) {
                    // (a latent-only pass: this column's slice of the chip's latent columns)
                    blocks.emplace_back(
                        pair_width ? 0 : 2,
                        j * sizing.k_step_tiles,
                        sizing.k_step_tiles,
                        pair_width ? first_column : latent_column);
                    widths.push_back(pass_width);
                    block_latent.emplace_back(pair_width ? latent_width : 0, latent_column);
                }
                latent_column += latent_width;
            }
            if (!model.config.layout.owner_down) {
                for (const auto& pass : model.reduce_scatter->column_passes(ring_position, core_x)) {
                    const uint32_t pass_width = pass.width;
                    const uint32_t first_column = pass.first_column;
                    for (uint32_t i = 0; i < sizing.down_k_steps; ++i) {
                        blocks.emplace_back(1, i * sizing.down_k_step_tiles, sizing.down_k_step_tiles, first_column);
                        widths.push_back(pass_width);
                        block_latent.emplace_back(0, 0);
                    }
                }
            }
            for (uint32_t core_y = 0; core_y < sizing.engine_rows; ++core_y) {
                const uint32_t region = core_x * sizing.engine_rows + core_y, bank = region % banks;
                uint32_t tile = model.weight_region_offsets[region];
                uint32_t down_tile = layout.separate_down ? model.down_region_offsets[region] : 0;
                for (size_t block_index = core_y; block_index < blocks.size(); block_index += sizing.engine_rows) {
                    const auto [block_source, first_k_tile, k_tiles, block_first_column] = blocks[block_index];
                    const bool separate = layout.separate_down && block_source == 1;
                    if (shared && !separate) {
                        continue;
                    }
                    auto& buffer = separate ? down_host : host;
                    auto& page = separate ? down_tile : tile;
                    for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                        const auto [latent_width, latent_first_column] = block_latent[block_index];
                        const uint32_t source_width = widths[block_index] - latent_width;
                        for (uint32_t w_tile = 0; w_tile < widths[block_index]; ++w_tile, ++page) {
                            const bool latent_tile = w_tile >= source_width;
                            const uint32_t source = latent_tile ? 2 : block_source;
                            const uint32_t column_tile =
                                latent_tile ? latent_first_column + w_tile - source_width : block_first_column + w_tile;
                            for (uint32_t tile_row = 0; tile_row < 32; ++tile_row) {
                                const size_t row = size_t(page) * 32 + tile_row;
                                for (uint32_t tile_column = 0; tile_column < 32; ++tile_column) {
                                    const uint32_t k_row = (first_k_tile + k_tile) * 32 + tile_row,
                                                   w_column = column_tile * 32 + tile_column;
                                    buffer[row * host_columns + bank * 32 + tile_column] =
                                        source == 0 ? gate_up_value(k_row, w_column)
                                                    : (source == 1 ? down_value(k_row, w_column)
                                                                   : latent_value(k_row, w_column));
                                }
                            }
                        }
                    }
                }
            }
        }
        if (model.config.layout.owner_down) {
            TT_FATAL(
                ring_position == mesh_column && banks == owner::banks, "Unexpected output-owner ring or DRAM grid");
            for (uint32_t x = 0; x < owner::columns; ++x) {
                const uint32_t width = owner::width(x);
                for (uint32_t visit = 0; visit < owner::visits; ++visit) {
                    const uint32_t input =
                        owner::source(mesh_column, visit) * owner::input_tiles + owner::group(visit) * owner::k_step;
                    const uint32_t output = mesh_column * owner::output_tiles + owner::first_column(x);
                    for (uint32_t k = 0; k < owner::k_step; ++k) {
                        const uint32_t bank = owner::bank(x, visit, k / owner::stripe_rows);
                        for (uint32_t i = 0; i < width; ++i) {
                            const uint32_t page = owner::page(x, visit) + (k % owner::stripe_rows) * width + i;
                            for (uint32_t r = 0; r < 32; ++r) {
                                for (uint32_t l = 0; l < 32; ++l) {
                                    const uint32_t col = (output + i) * 32 + l, row = (input + k) * 32 + r;
                                    down_host[(size_t(page) * 32 + r) * host_columns + bank * 32 + l] =
                                        down[size_t(col) * intermediate + row];
                                }
                            }
                        }
                    }
                }
            }
        }
        if (model.pack_paired_down()) {
            // One contiguous read per panel. Rotate the panel's bank across
            // columns, ordering the input ranks as local, neighbors, opposite.
            for (uint32_t x = 0; x < sizing.engine_columns; ++x) {
                const auto first = pair::first_column(ring_position, x);
                const auto width = pair::width(ring_position, x);
                for (uint32_t panel = 0; panel < pair::panels; ++panel) {
                    const auto bank = (x + panel) % banks;
                    const auto start = model.pair_weight_start + first * pair::panel;
                    const auto src = (ring_position + pair::rank_order[panel / 2]) % pair::ranks;
                    for (uint32_t k = 0; k < pair::panel; ++k) {
                        for (uint32_t col = 0; col < width; ++col) {
                            const uint32_t page = start + k * width + col;
                            for (uint32_t r = 0; r < 32; ++r) {
                                const size_t row = size_t(page) * 32 + r;
                                const auto input =
                                    src * intermediate_per_chip + ((panel % 2) * pair::panel + k) * 32 + r;
                                const auto output = ((ring_position % 2) * pair::half_columns + first + col) * 32;
                                for (uint32_t lane = 0; lane < 32; ++lane) {
                                    host[row * host_columns + bank * 32 + lane] =
                                        down[size_t(output + lane) * intermediate + input];
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!shared) {
            shards.push_back(Tensor::from_vector(std::move(host), spec));
        }
        if (layout.separate_down) {
            down_shards.push_back(Tensor::from_vector(std::move(down_host), down_spec));
        }
    }
    const auto upload = [&](std::vector<Tensor>& parts, const tt::tt_metal::TensorSpec& tensor_spec) {
        return ttnn::distributed::from_host_shards(to_mesh_order(std::move(parts), model.topology()), mesh.shape())
            .to_device(&mesh, tensor_spec.memory_config());
    };
    MoEHeadWeights out = shared ? *shared : MoEHeadWeights();
    if (layout.separate_down) {
        out.down = upload(down_shards, down_spec);
    }
    if (shared) {
        return out;
    }
    out.w = upload(shards, spec);
    // the router: W_r [E, H / TP] (the chip's H slice) bf16, the bias and the expert index as [E, 32] tiles
    const uint32_t hidden_per_chip = hidden_dim / tp_size;
    const tt::tt_metal::TensorSpec router_w_spec(
        ttnn::Shape({router_candidates, hidden_per_chip}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    std::vector<Tensor> router_shards;
    for (uint32_t chip_index = 0; chip_index < model.num_chips; ++chip_index) {
        const uint32_t mesh_column = chip_index % model.mesh_columns;
        std::vector<float> router_values(size_t(router_candidates) * hidden_per_chip);
        for (uint32_t expert = 0; expert < router_candidates; ++expert) {
            std::copy_n(
                router_w.begin() + size_t(expert) * hidden_dim + mesh_column * hidden_per_chip,
                hidden_per_chip,
                router_values.begin() + size_t(expert) * hidden_per_chip);
        }
        router_shards.push_back(Tensor::from_vector(std::move(router_values), router_w_spec));
    }
    out.w_router =
        ttnn::distributed::from_host_shards(to_mesh_order(std::move(router_shards), model.topology()), mesh.shape())
            .to_device(&mesh, ttnn::DRAM_MEMORY_CONFIG);
    std::vector<float> bias(size_t(router_candidates) * 32);
    std::vector<uint16_t> expert_index(size_t(router_candidates) * 32);
    for (uint32_t expert = 0; expert < router_candidates; ++expert) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
            bias[size_t(expert) * 32 + lane] = router_b[expert];
            expert_index[size_t(expert) * 32 + lane] = static_cast<uint16_t>(expert);
        }
    }
    const tt::tt_metal::TensorSpec bias_spec(
        ttnn::Shape({router_candidates, 32}),
        tt::tt_metal::TensorLayout(
            DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    const tt::tt_metal::TensorSpec index_spec(
        ttnn::Shape({router_candidates, 32}),
        tt::tt_metal::TensorLayout(DataType::UINT16, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    std::vector<Tensor> bias_shards(model.num_chips, Tensor::from_vector(bias, bias_spec)),
        index_shards(model.num_chips, Tensor::from_vector(expert_index, index_spec));
    out.router_bias =
        ttnn::distributed::from_host_shards(bias_shards, mesh.shape()).to_device(&mesh, ttnn::DRAM_MEMORY_CONFIG);
    out.router_index =
        ttnn::distributed::from_host_shards(index_shards, mesh.shape()).to_device(&mesh, ttnn::DRAM_MEMORY_CONFIG);
    return out;
}

}  // namespace ttnn::operations::experimental::moe_block::moe_head
