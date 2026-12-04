// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ladder_copy_op.hpp"

#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/assert.hpp>

#include "tests/tt_metal/tt_metal/api/metal2_host_api/test_helpers.hpp"

#include "ttnn/command_list.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/device_operation_detail.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace command_list_ladder {

namespace metal = tt::tt_metal;

namespace {

constexpr metal::NodeCoord kNode{0, 0};

uint32_t num_pages_of(const metal::TensorSpec& spec) {
    return static_cast<uint32_t>(spec.compute_packed_buffer_size_bytes() / spec.compute_page_size_bytes());
}

}  // namespace

// output_tensor = input_tensor, a page at a time on kNode: reader -> DFB -> writer, the Metal rung M1 without its
// compute kernel. Modelled on FanOutDeviceOperation in tests/ttnn/unit_tests/gtests/test_command_list.cpp. The output
// is preallocated and passed in tensor_args, so a recording can bind it before the op runs.
struct LadderCopyOperation {
    struct operation_attributes_t {
        // Set from the tensors by ladder_copy(). The kernels take it as a runtime argument a cache hit does not
        // refresh, so it is part of the cache key.
        uint32_t num_pages;
    };
    struct tensor_args_t {
        const ttnn::Tensor& input_tensor;
        const ttnn::Tensor& output_tensor;
    };
    using spec_return_value_t = metal::TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;

    struct Factory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& attributes, const tensor_args_t& tensor_args, ttnn::Tensor& /*output*/) {
            // The tensor-accessor loopback kernels call their DFB input_dfb and their tensors input_tensor and
            // output_tensor, and take the number of pages as their one runtime vararg.
            auto reader = metal::test_helpers::MakeMinimalGen1DMKernel("reader", metal::DataMovementProcessor::RISCV_0);
            reader.source = "tests/tt_metal/tt_metal/test_kernels/dataflow/tensor_accessor_loopback_producer.cpp";
            reader.advanced_options.num_runtime_varargs = 1;
            auto writer = metal::test_helpers::MakeMinimalGen1DMKernel("writer", metal::DataMovementProcessor::RISCV_1);
            writer.source = "tests/tt_metal/tt_metal/test_kernels/dataflow/tensor_accessor_loopback_consumer.cpp";
            writer.advanced_options.num_runtime_varargs = 1;

            const metal::TensorSpec& input_spec = tensor_args.input_tensor.tensor_spec();
            const metal::TensorSpec& output_spec = tensor_args.output_tensor.tensor_spec();
            const auto page_bytes = static_cast<uint32_t>(input_spec.compute_page_size_bytes());
            auto pages = metal::test_helpers::MakeMinimalDFB("pages", page_bytes, /*num_entries=*/2);
            pages.data_format_metadata = metal::datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());

            reader.dfb_bindings.push_back(metal::ProducerOf(metal::DFBSpecName{"pages"}, "input_dfb"));
            writer.dfb_bindings.push_back(metal::ConsumerOf(metal::DFBSpecName{"pages"}, "input_dfb"));
            metal::test_helpers::BindTensorParameterToKernel(reader, "input_tensor", "input_tensor");
            metal::test_helpers::BindTensorParameterToKernel(writer, "output_tensor", "output_tensor");

            metal::ProgramSpec spec{
                .name = "ladder_copy",
                .kernels = {reader, writer},
                .dataflow_buffers = {pages},
                .tensor_parameters =
                    {
                        metal::TensorParameter{.unique_id = metal::TensorParamName{"input_tensor"}, .spec = input_spec},
                        metal::TensorParameter{
                            .unique_id = metal::TensorParamName{"output_tensor"}, .spec = output_spec},
                    },
                .work_units = {metal::test_helpers::MakeMinimalWorkUnit("main", kNode, {"reader", "writer"})},
            };

            metal::ProgramRunArgs run_params;
            run_params.kernel_run_args = {
                metal::ProgramRunArgs::KernelRunArgs{
                    .kernel = metal::KernelSpecName{"reader"},
                    .advanced_options =
                        metal::experimental::AdvancedKernelRunArgs{
                            .runtime_varargs = {{kNode, {attributes.num_pages}}}},
                },
                metal::ProgramRunArgs::KernelRunArgs{
                    .kernel = metal::KernelSpecName{"writer"},
                    .advanced_options =
                        metal::experimental::AdvancedKernelRunArgs{
                            .runtime_varargs = {{kNode, {attributes.num_pages}}}},
                },
            };
            // The adapter matches these to tensor_args by address of the MeshTensor, so they must be the tensors
            // tensor_args holds, not copies.
            run_params.tensor_args = {
                {metal::TensorParamName{"input_tensor"},
                 metal::ProgramRunArgs::TensorArgument{tensor_args.input_tensor.mesh_tensor()}},
                {metal::TensorParamName{"output_tensor"},
                 metal::ProgramRunArgs::TensorArgument{tensor_args.output_tensor.mesh_tensor()}},
            };
            return {.spec = std::move(spec), .run_params = std::move(run_params)};
        }

        static ttnn::command_list::CmdListBindings map_cmd_list_parameters(
            const operation_attributes_t& /*attributes*/,
            const tensor_args_t& /*tensor_args*/,
            const metal::ProgramSpec& spec,
            const metal::ProgramRunArgs& run_params) {
            ttnn::command_list::CmdListBinder binder{spec, run_params};
            binder.tensor("input_tensor", metal::TensorParamName{"input_tensor"});
            binder.tensor("output_tensor", metal::TensorParamName{"output_tensor"});
            return binder.finish();
        }
    };
    using program_factory_t = std::variant<Factory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return Factory{};
    }

    static void validate_on_program_cache_miss(
        const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
        const ttnn::Tensor& input = tensor_args.input_tensor;
        const ttnn::Tensor& output = tensor_args.output_tensor;
        TT_FATAL(
            input.is_allocated() && output.is_allocated() && input.device() != nullptr &&
                input.device() == output.device(),
            "ladder_copy needs two allocated tensors on one device");
        TT_FATAL(
            input.tensor_spec().compute_page_size_bytes() == output.tensor_spec().compute_page_size_bytes() &&
                num_pages_of(input.tensor_spec()) == num_pages_of(output.tensor_spec()) &&
                attributes.num_pages == num_pages_of(input.tensor_spec()),
            "ladder_copy needs tensors with the same page size and number of pages");
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& tensor_args) {
        return tensor_args.output_tensor.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t&, const tensor_args_t& tensor_args) {
        return tensor_args.output_tensor;
    }
};

void ladder_copy(
    const ttnn::Tensor& source,
    const ttnn::Tensor& destination,
    const std::string& source_name,
    const std::string& destination_name) {
    const LadderCopyOperation::operation_attributes_t attributes{.num_pages = num_pages_of(source.tensor_spec())};
    const LadderCopyOperation::tensor_args_t tensor_args{.input_tensor = source, .output_tensor = destination};

    if (!ttnn::device_operation::detail::is_recording_command_list()) {
        (void)ttnn::device_operation::launch<LadderCopyOperation>(attributes, tensor_args);
        return;
    }

    // The keywords are the ones map_cmd_list_parameters maps. Each bind must hold the very tensor the op is given.
    std::vector<ttnn::command_list::CmdListBind> binds;
    if (!source_name.empty()) {
        binds.push_back(
            ttnn::command_list::CmdListBind{.name = source_name, .invoke_name = "input_tensor", .value = source});
    }
    if (!destination_name.empty()) {
        binds.push_back(
            ttnn::command_list::CmdListBind{
                .name = destination_name, .invoke_name = "output_tensor", .value = destination});
    }
    ttnn::command_list::CmdListBindScope scope("ladder_copy", std::move(binds));
    (void)ttnn::device_operation::launch<LadderCopyOperation>(attributes, tensor_args);
    // Warns if a bind reached no recorded program.
    scope.finish();
}

ttnn::Tensor ingress(const std::string& name, const ttnn::Tensor& source) {
    return ingress(name, source, source.tensor_spec());
}

ttnn::Tensor ingress(const std::string& name, const ttnn::Tensor& source, const metal::TensorSpec& staged_spec) {
    ttnn::Tensor staged = ttnn::create_device_tensor(staged_spec, source.device());
    ladder_copy(source, staged, /*source_name=*/name);
    return staged;
}

void egress(const std::string& name, const ttnn::Tensor& value, const ttnn::Tensor& destination) {
    ladder_copy(value, destination, /*source_name=*/"", /*destination_name=*/name);
}

}  // namespace command_list_ladder
