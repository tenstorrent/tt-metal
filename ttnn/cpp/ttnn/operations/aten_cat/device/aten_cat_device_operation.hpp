// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_cat_device_operation_types.hpp"
#include "aten_cat_program_factory.hpp"

namespace ttnn::operations::aten_cat {

// torch.cat over the kept inputs. Call order: create_output_tensors, compute_program_hash, then on a hit
// validate_on_program_cache_miss (cheap: the output checks only) and the factory's override_runtime_arguments, on a
// miss the same validation and create_descriptor.
struct AtenCatDeviceOperation {
    using operation_attributes_t = AtenCatParams;
    using tensor_args_t = AtenCatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenCatProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The preallocated output: its spec, and no buffer shared with an input. Runs on hits too (default).
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    // What builds the program (aten_cat_planner.hpp AtenCatPlan's structural part, the dtype, the placements and the
    // number of inputs); dim and every size are left out, the hit rewrites the common args that follow from them.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// Steps 2 and 3 of aten_cat.py _check_contract (an input with elements, one dtype over every input) as
// std::invalid_argument. Returns the kept inputs' rank, the range dim is checked against.
uint32_t check_inputs_fit(const std::vector<Tensor>& tensors);

// The contract of aten_cat.py validate(): ValueError checks as std::invalid_argument, then SUPPORTED and the
// shared-buffer-type cap as UnsupportedAxisValue. Returns dim canonicalized against the kept inputs' rank.
uint32_t check_support(
    const std::vector<Tensor>& tensors, int64_t dim, const std::optional<tt::tt_metal::MemoryConfig>& memory_config);

}  // namespace ttnn::operations::aten_cat

namespace ttnn::prim {

Tensor aten_cat(
    std::vector<Tensor> kept,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_cat::AtenCatParams& params);

}  // namespace ttnn::prim
