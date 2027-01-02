// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "send_async_d2h_op_program_factory.hpp"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/metal2_host_api/host_device_socket_parameter.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

namespace {

namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::TensorParamName;
using tt::tt_metal::distributed::D2HSocket;
using tt::tt_metal::experimental::HostDeviceSocketParamName;

const TensorParamName INPUT{"input"};
const HostDeviceSocketParamName SOCKET{"socket"};

// The run args that change between two calls with the same program hash.
tt::tt_metal::ProgramRunArgs rebind_run_args(const D2HSocket& d2h_socket, const Tensor& input_tensor) {
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.advanced_options.host_device_socket_args.emplace(SOCKET, std::cref(d2h_socket));
    return run_args;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts SendAsyncD2HProgramFactory::create_mesh_workload_artifacts(
    const SendAsyncD2HParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& /*tensor_coords*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::KernelSpecName;
    using tt::tt_metal::ScratchpadBinding;
    using tt::tt_metal::ScratchpadSpec;
    using tt::tt_metal::ScratchpadSpecName;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::WorkUnitSpec;
    using tt::tt_metal::experimental::HostDeviceSocketParameter;

    const auto& d2h_socket = *operation_attributes.d2h_socket;
    const auto& input_tensor = tensor_args;
    // Validation requires exactly one active core, on a device that the input tensor lives on.
    const auto active_core = d2h_socket.get_active_cores().front();
    const KernelSpecName READER{"reader"};
    const ScratchpadSpecName SCRATCH{"scratch"};

    const uint32_t input_page_size = input_tensor.mesh_buffer().aligned_page_size();
    const uint32_t num_pages = input_tensor.mesh_buffer().num_pages();

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/send_async_d2h/device/kernels/"
            "d2h_sender_reader.cpp",
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = SCRATCH, .accessor_name = "scratch"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args = {{"page_size", input_page_size}, {"num_pages", num_pages}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    reader.advanced_options.host_device_socket_bindings.push_back(
        {.host_device_socket_parameter_name = SOCKET, .accessor_name = "to_host"});

    tt::tt_metal::ProgramSpec spec{
        .name = "send_async_d2h",
        .kernels = {std::move(reader)},
        // Stages one page between the read from the tensor and the PCIe write to host memory.
        .scratchpads = {ScratchpadSpec{.unique_id = SCRATCH, .size_per_node = input_page_size}},
        .tensor_parameters = {TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()}},
        .work_units = {WorkUnitSpec{.name = "sender", .kernels = {READER}, .target_nodes = active_core.core_coord}},
    };
    spec.advanced_options.host_device_socket_parameters.push_back(
        {.unique_id = SOCKET, .type = HostDeviceSocketParameter::D2H{}});

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    artifacts.programs.push_back({
        .range = ttnn::MeshCoordinateRange(active_core.device_coord),
        .spec = std::move(spec),
        .run_params = rebind_run_args(d2h_socket, input_tensor),
    });
    return artifacts;
}

tt::tt_metal::ProgramRunArgs SendAsyncD2HProgramFactory::override_runtime_arguments(
    const SendAsyncD2HParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return CMAKE_UNIQUE_NAMESPACE::rebind_run_args(*operation_attributes.d2h_socket, tensor_args);
}

}  // namespace ttnn::experimental::prim
