// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_getitem.hpp"

#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"

namespace ttnn {

Tensor moreh_getitem(
    const std::optional<const Tensor>& input,
    const std::vector<Tensor>& index_tensors,
    const ttsl::SmallVector<uint32_t>& index_dims,
    const std::optional<Tensor>& output,
    const std::optional<MemoryConfig>& memory_config) {
    if (!input.has_value()) {
        // FIXME: This is a hack to work around limitations in the decorator
        // infra which requires either an input tensor or a vector of input
        // tensors but not both; wrapping the input tensor in an optional allows
        // us to work around this without rewriting half of the runtime.
        TT_THROW("Input tensor is required for moreh_getitem operation.");
    }
    // prim defaults a null memory_config to input.memory_config(), so a sharded input alone yields a
    // sharded output; fold that default in here too, not just the explicit output/memory_config.
    const auto requested_mem = output.has_value()
                                   ? std::optional<MemoryConfig>(output->memory_config())
                                   : std::optional<MemoryConfig>(memory_config.value_or(input->memory_config()));
    // The prim reader/writer move a whole row per page, valid only for interleaved or height-sharded tensors.
    // A width/block-sharded input is read as sub-row pages, so interleave it on every path, not just the detour.
    const auto& in = input.value();
    const auto prim_in =
        (in.memory_config().is_sharded() && in.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED)
            ? ttnn::to_memory_config(
                  in, MemoryConfig(TensorMemoryLayout::INTERLEAVED, in.memory_config().buffer_type()))
            : in;
    // A width/block-sharded output pages by sub-row too; compute interleaved, then reshard.
    if (requested_mem.has_value() && requested_mem->is_sharded() &&
        requested_mem->memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        const auto interleaved = ttnn::prim::moreh_getitem(
            prim_in,
            index_tensors,
            index_dims,
            std::nullopt,
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, requested_mem->buffer_type()));
        if (output.has_value()) {
            return ttnn::interleaved_to_sharded(interleaved, *requested_mem, std::nullopt, std::nullopt, output);
        }
        return ttnn::to_memory_config(interleaved, *requested_mem, std::nullopt);
    }
    return ttnn::prim::moreh_getitem(prim_in, index_tensors, index_dims, output, memory_config);
}

}  // namespace ttnn
