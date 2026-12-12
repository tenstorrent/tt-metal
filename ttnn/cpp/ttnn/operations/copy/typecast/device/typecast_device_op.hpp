// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt_stl/reflection.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "typecast_program_factory.hpp"
#include "typecast_sharded_program_factory.hpp"
#include "typecast_rm_chunked_program_factory.hpp"
#include "typecast_layout_change_program_factory.hpp"
#include "typecast_device_op_types.hpp"

namespace ttnn::prim {

struct TypecastDeviceOperation {
    using operation_attributes_t = TypecastParams;
    using tensor_args_t = TypecastInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    using program_factory_t = std::variant<
        TypecastProgramFactory,
        TypecastShardedProgramFactory,
        TypecastSubgridProgramFactory,
        TypecastRowMajorChunkedProgramFactory,
        TypecastLayoutChangeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);

    static bool skip_launch(const operation_attributes_t&, const tensor_args_t&, const tensor_return_value_t&);
};

// Row-major pages are copied one-to-one, so both sides must hold the same number of elements per page.
bool row_major_page_elements_match(
    const tt::tt_metal::TensorSpec& input_spec, const tt::tt_metal::TensorSpec& output_spec);

Tensor typecast(
    const Tensor& input,
    DataType output_dtype,
    const MemoryConfig& output_memory_config,
    bool fp32_dest_acc_en,
    bool preserve_fp32_precision,
    bool bfp8_pack_precise,
    const std::optional<Tensor>& preallocated_output,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<Layout>& output_layout = std::nullopt);
}  // namespace ttnn::prim
