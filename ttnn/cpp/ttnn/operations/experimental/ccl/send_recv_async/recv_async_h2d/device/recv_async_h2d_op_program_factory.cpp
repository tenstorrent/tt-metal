// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "recv_async_h2d_op_program_factory.hpp"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/metal2_host_api/host_device_socket_parameter.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

namespace {

namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::TensorParamName;
using tt::tt_metal::distributed::H2DSocket;
using tt::tt_metal::experimental::HostDeviceSocketParamName;

const TensorParamName OUTPUT{"output"};
const HostDeviceSocketParamName SOCKET{"socket"};

// The run args that change between two calls with the same program hash.
tt::tt_metal::ProgramRunArgs rebind_run_args(const H2DSocket& h2d_socket, const Tensor& output_tensor) {
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    run_args.advanced_options.host_device_socket_args.emplace(SOCKET, std::cref(h2d_socket));
    return run_args;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts RecvAsyncH2DProgramFactory::create_mesh_workload_artifacts(
    const RecvAsyncH2DParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& /*tensor_coords*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::KernelSpecName;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::WorkUnitSpec;
    using tt::tt_metal::experimental::HostDeviceSocketParameter;

    const auto& h2d_socket = *operation_attributes.h2d_socket;
    const auto& output_tensor = tensor_args;
    // Validation requires exactly one active core, on a device that the output tensor lives on.
    const auto active_core = h2d_socket.get_active_cores().front();
    const KernelSpecName WRITER{"writer"};

    const uint32_t output_page_size = output_tensor.mesh_buffer().aligned_page_size();
    const uint32_t num_pages = output_tensor.mesh_buffer().num_pages();

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/recv_async_h2d/device/kernels/"
            "h2d_receiver_writer.cpp",
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {{"page_size", output_page_size},
             {"num_pages", num_pages},
             {"pull_from_host",
              static_cast<uint32_t>(h2d_socket.get_h2d_mode() == tt::tt_metal::distributed::H2DMode::DEVICE_PULL)}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer.advanced_options.host_device_socket_bindings.push_back(
        {.host_device_socket_parameter_name = SOCKET, .accessor_name = "from_host"});

    tt::tt_metal::ProgramSpec spec{
        .name = "recv_async_h2d",
        .kernels = {std::move(writer)},
        .tensor_parameters = {TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()}},
        .work_units = {WorkUnitSpec{.name = "receiver", .kernels = {WRITER}, .target_nodes = active_core.core_coord}},
    };
    spec.advanced_options.host_device_socket_parameters.push_back(
        {.unique_id = SOCKET, .type = HostDeviceSocketParameter::H2D{h2d_socket.get_h2d_mode()}});

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    artifacts.programs.push_back({
        .range = ttnn::MeshCoordinateRange(active_core.device_coord),
        .spec = std::move(spec),
        .run_params = rebind_run_args(h2d_socket, output_tensor),
    });
    return artifacts;
}

tt::tt_metal::ProgramRunArgs RecvAsyncH2DProgramFactory::override_runtime_arguments(
    const RecvAsyncH2DParams& operation_attributes,
    const Tensor& tensor_args,
    std::vector<Tensor>& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return CMAKE_UNIQUE_NAMESPACE::rebind_run_args(*operation_attributes.h2d_socket, tensor_args);
}

}  // namespace ttnn::experimental::prim
