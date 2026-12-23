// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#pragma once

#include "ttnn/operations/ccl/ccl_common.hpp"

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"

namespace ttnn {
namespace operations::ccl {

struct ReduceToRootOp {
    struct operation_attributes_t {
        const MeshCoordinate root_coord;
        const float scale_fp32;
        const tt::tt_fabric::Topology topology;
        const std::optional<std::vector<ttnn::CoreCoord>> input_mux_cores;

        const std::vector<tt::tt_metal::TensorSpec> _input_tensor_spec;

        static constexpr auto attribute_names =
            std::forward_as_tuple("root_coord", "scale_fp32", "topology", "input_mux_cores");
        auto attribute_values() const {
            return std::forward_as_tuple(root_coord, scale_fp32, topology, input_mux_cores);
        };
    };

    struct tensor_args_t {
        const Tensor input_tensor_l;
        const Tensor input_tensor_s;
        const Tensor input_tensor_m;
        const std::optional<Tensor> optional_output_tensor_l;
        const std::optional<Tensor> optional_output_tensor_s;
        const std::optional<Tensor> optional_output_tensor_m;
        const std::optional<Tensor> optional_intermediate_tensor;
    };

    using spec_return_value_t = std::array<std::vector<tt::tt_metal::TensorSpec>, 2>;
    using tensor_return_value_t = std::array<std::vector<ttnn::Tensor>, 2>;

    struct ReduceToRoot {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    using program_factory_t = std::variant<ReduceToRoot>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
        validate(operation_attributes, tensor_args);
    };

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

private:
    static void validate(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace operations::ccl

namespace prim {
ttnn::operations::ccl::ReduceToRootOp::tensor_return_value_t reduce_to_root(
    const Tensor& input_tensor_l,
    const Tensor& input_tensor_s,
    const Tensor& input_tensor_m,
    const tt::tt_fabric::Topology& topology,
    const MeshCoordinate& root_coord,
    float scale_fp32,
    const std::optional<Tensor>& optional_output_tensor_l = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor_s = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor_m = std::nullopt,
    const std::optional<Tensor>& optional_intermediate_tensor = std::nullopt,
    const std::optional<std::vector<ttnn::CoreCoord>>& input_mux_cores = std::nullopt);
}  // namespace prim
}  // namespace ttnn
