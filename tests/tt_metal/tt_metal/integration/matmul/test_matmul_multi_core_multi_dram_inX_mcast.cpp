// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <sys/types.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "mesh_dispatch_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-logger/tt-logger.hpp>
#include "matmul_test_utils.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/deprecated/tensor.hpp"

namespace tt::tt_metal {

using std::vector;
using namespace tt;

namespace unit_tests_common::matmul::test_matmul_multi_core_multi_dram_inX_mcast {

using namespace matmul_multi_core;

const KernelSpecName READER_SENDER{"reader_sender"};
const KernelSpecName READER_RECEIVER{"reader_receiver"};
const KernelSpecName WRITER{"writer"};
const SemaphoreSpecName MCAST_SENDER_SEMAPHORE{"mcast_sender_semaphore"};
const SemaphoreSpecName MCAST_RECEIVER_SEMAPHORE{"mcast_receiver_semaphore"};

// in1_or_in0 == 0: the first column reads in0 and multicasts it along its row; every core reads its own in1.
// in1_or_in0 == 1: the first row reads in1 and multicasts it down its column; every core reads its own in0.
bool matmul_multi_core_multi_dram_inX_mcast(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    int in1_or_in0) {
    bool pass = true;
    const auto arch = mesh_device->arch();
    int start_core_x = 0;
    int start_core_y = 0;
    int num_cores_r = mesh_device->compute_with_storage_grid_size().y;
    int num_cores_c = mesh_device->compute_with_storage_grid_size().x;
    // Per core: 8x4 output tiles, so two 4x2 output subblocks each way. K is at least N, so the identity weights
    // give every core a non-zero result.
    uint32_t M = 8 * num_cores_r;
    uint32_t N = 4 * num_cores_c;
    uint32_t K = std::max<uint32_t>(16, N);
    int out_subblock_h = 4;
    int out_subblock_w = 2;
    int in0_block_w = 2;
    int per_core_M = M / num_cores_r;
    int per_core_N = N / num_cores_c;

    log_info(LogTest, "M = {}, N = {}, K = {}", M, N, K);
    log_info(LogTest, "Activation = {}x{}", M * 32, K * 32);
    log_info(LogTest, "Weights = {}x{}", K * 32, N * 32);
    log_info(
        LogTest,
        "Activation block = {}x{}, #blocks = {}, #sub-blocks = {}",
        per_core_M,
        in0_block_w,
        K / in0_block_w,
        per_core_M / out_subblock_h);
    log_info(
        LogTest,
        "Weights block = {}x{}, #blocks = {}, #sub-blocks = {}",
        in0_block_w,
        per_core_N,
        K / in0_block_w,
        per_core_N / out_subblock_w);
    SHAPE shape = {1, 1, M * 32, K * 32};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);  // bfloat16 identity
    auto golden = tt_metal::select_columns(tensor.get_values(), M, K, N);

    const PerCoreMatmul mm{
        .per_core_M = per_core_M,
        .per_core_N = per_core_N,
        .K = (int)K,
        .in0_block_w = in0_block_w,
        .out_subblock_h = out_subblock_h,
        .out_subblock_w = out_subblock_w};

    // Activation, weights and output tensors: one tile per page, interleaved over all DRAM banks.
    auto activation_tensor = make_tile_tensor(mesh_device, M * K);
    auto weight_tensor = make_tile_tensor(mesh_device, K * N);
    auto out_tensor = make_tile_tensor(mesh_device, M * N);

    int mcast_xy_offset = in1_or_in0;
    int mcast_yx_offset = 1 - in1_or_in0;

    CoreRange all_cores(
        {(std::size_t)start_core_x, (std::size_t)start_core_y},
        {(std::size_t)start_core_x + num_cores_c - 1, (std::size_t)start_core_y + num_cores_r - 1});

    CoreRange mcast_senders(
        {(std::size_t)start_core_x, (std::size_t)start_core_y},
        {(std::size_t)start_core_x + (mcast_xy_offset * (num_cores_c - 1)),
         (std::size_t)start_core_y + (mcast_yx_offset * (num_cores_r - 1))});
    CoreRange mcast_receivers(
        {(std::size_t)start_core_x + mcast_yx_offset, (std::size_t)start_core_y + mcast_xy_offset},
        {(std::size_t)start_core_x + num_cores_c - 1, (std::size_t)start_core_y + num_cores_r - 1});

    // "in0" or "in1": the input that is multicast. It names the kernel files and prefixes their multicast args and
    // semaphore accessors.
    const std::string mcast_in = "in" + std::to_string(in1_or_in0);
    std::string kernel_sender =
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_tile_layout_" + mcast_in + "_mcast_sender.cpp";
    std::string kernel_receiver =
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_tile_layout_" + mcast_in + "_mcast_receiver.cpp";

    // Both readers run on RISCV_1 with its default NOC.
    const auto reader_processor = tt_metal::DataMovementProcessor::RISCV_1;
    const auto reader_noc = tt_metal::NOC::RISCV_1_default;

    auto sender_mcast_args = [&](const McastRect& rect, uint32_t num_dests) -> NamedArgs {
        return {
            {mcast_in + "_mcast_dest_noc_start_x", (uint32_t)rect.start.x},
            {mcast_in + "_mcast_dest_noc_start_y", (uint32_t)rect.start.y},
            {mcast_in + "_mcast_dest_noc_end_x", (uint32_t)rect.end.x},
            {mcast_in + "_mcast_dest_noc_end_y", (uint32_t)rect.end.y},
            {mcast_in + "_mcast_num_dests", num_dests},
        };
    };
    auto receiver_mcast_args = [&](const CoreCoord& sender) -> NamedArgs {
        return {
            {mcast_in + "_mcast_sender_noc_x", (uint32_t)sender.x},
            {mcast_in + "_mcast_sender_noc_y", (uint32_t)sender.y},
        };
    };
    auto concat = [](NamedArgs a, const NamedArgs& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };

    const NamedArgs reader_arg_template = tile_layout_reader_args(mm, N, 0, 0);
    const NamedArgs writer_arg_template = tile_layout_writer_args(mm, N, 0, 0);

    const Group<SemaphoreBinding> semaphore_bindings = {
        {.semaphore_spec_name = MCAST_SENDER_SEMAPHORE, .accessor_name = mcast_in + "_mcast_sender"},
        {.semaphore_spec_name = MCAST_RECEIVER_SEMAPHORE, .accessor_name = mcast_in + "_mcast_receiver"}};

    // The sender reads both tensors; a receiver reads only the one that is not multicast to it.
    KernelSpec reader_sender_spec{
        .unique_id = READER_SENDER,
        .source = kernel_sender,
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
        .semaphore_bindings = semaphore_bindings,
        .tensor_bindings =
            {{.tensor_parameter_name = IN0_TENSOR, .accessor_name = "in0_tensor"},
             {.tensor_parameter_name = IN1_TENSOR, .accessor_name = "in1_tensor"}},
        .runtime_arg_schema =
            {.runtime_arg_names = arg_names(concat(reader_arg_template, sender_mcast_args(McastRect{}, 0)))},
        .hw_config = make_dm_config(arch, reader_processor, reader_noc),
    };

    KernelSpec reader_receiver_spec{
        .unique_id = READER_RECEIVER,
        .source = kernel_receiver,
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
        .semaphore_bindings = semaphore_bindings,
        .tensor_bindings =
            {in1_or_in0 ? TensorBinding{.tensor_parameter_name = IN0_TENSOR, .accessor_name = "in0_tensor"}
                        : TensorBinding{.tensor_parameter_name = IN1_TENSOR, .accessor_name = "in1_tensor"}},
        .runtime_arg_schema =
            {.runtime_arg_names = arg_names(concat(reader_arg_template, receiver_mcast_args(CoreCoord{})))},
        .hw_config = make_dm_config(arch, reader_processor, reader_noc),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_matmul_tile_layout.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = arg_names(writer_arg_template)},
        .hw_config = make_dm_config(arch, tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::RISCV_0_default),
    };

    ProgramSpec spec{
        .name = "matmul_multi_core_multi_dram_" + mcast_in + "_mcast",
        .kernels = {reader_sender_spec, reader_receiver_spec, writer_spec, make_compute_spec(mm)},
        .dataflow_buffers = make_dfb_specs(arch, mm),
        .semaphores =
            {SemaphoreSpec{.unique_id = MCAST_SENDER_SEMAPHORE, .target_nodes = all_cores},
             SemaphoreSpec{.unique_id = MCAST_RECEIVER_SEMAPHORE, .target_nodes = all_cores}},
        .tensor_parameters =
            {{.unique_id = IN0_TENSOR, .spec = activation_tensor.tensor.tensor_spec()},
             {.unique_id = IN1_TENSOR, .spec = weight_tensor.tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor.tensor_spec()}},
        .work_units =
            {WorkUnitSpec{
                 .name = "mcast_senders", .kernels = {READER_SENDER, WRITER, COMPUTE}, .target_nodes = mcast_senders},
             WorkUnitSpec{
                 .name = "mcast_receivers",
                 .kernels = {READER_RECEIVER, WRITER, COMPUTE},
                 .target_nodes = mcast_receivers}},
    };
    Program program(*mesh_device, spec);

    log_debug(LogTest, "Writing kernel runtime args to device");
    KernelRunArgs reader_sender_run_args{.kernel = READER_SENDER};
    KernelRunArgs reader_receiver_run_args{.kernel = READER_RECEIVER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (int core_idx_y = 0; core_idx_y < num_cores_r; core_idx_y++) {
        for (int core_idx_x = 0; core_idx_x < num_cores_c; core_idx_x++) {
            CoreCoord core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            int core_x = in1_or_in0 ? core.x : start_core_x;
            int core_y = in1_or_in0 ? start_core_y : core.y;
            // The sender of this core's row (in0) or column (in1), and the receivers next to it up to the far edge.
            CoreCoord mcast_sender = {(std::size_t)core_x, (std::size_t)core_y};
            CoreCoord core_start = {(std::size_t)(core_x + (1 - in1_or_in0)), (std::size_t)(core_y + in1_or_in0)};
            CoreCoord core_end = {
                (std::size_t)(core_x + ((1 - in1_or_in0) * (num_cores_c - 1))),
                (std::size_t)(core_y + (in1_or_in0 * (num_cores_r - 1)))};
            auto mcast_sender_physical = mesh_device->worker_core_from_logical_core(mcast_sender);
            auto core_start_physical = mesh_device->worker_core_from_logical_core(core_start);
            auto core_end_physical = mesh_device->worker_core_from_logical_core(core_end);

            const NamedArgs reader_args = tile_layout_reader_args(mm, N, core_idx_x, core_idx_y);
            int core_idx = in1_or_in0 ? core_idx_y : core_idx_x;
            if (core_idx == 0) {
                const McastRect rect = make_mcast_rect(arch, reader_noc, core_start_physical, core_end_physical);
                const uint32_t num_dests = in1_or_in0 ? num_cores_r - 1 : num_cores_c - 1;
                set_args_for_node(
                    reader_sender_run_args, core, concat(reader_args, sender_mcast_args(rect, num_dests)));
            } else {
                set_args_for_node(
                    reader_receiver_run_args, core, concat(reader_args, receiver_mcast_args(mcast_sender_physical)));
            }
            set_args_for_node(writer_run_args, core, tile_layout_writer_args(mm, N, core_idx_x, core_idx_y));
        }
    }
    ProgramRunArgs params;
    params.kernel_run_args = {
        reader_sender_run_args, reader_receiver_run_args, writer_run_args, KernelRunArgs{.kernel = COMPUTE}};
    params.tensor_args = {
        {IN0_TENSOR, ProgramRunArgs::TensorArgument{activation_tensor.tensor}},
        {IN1_TENSOR, ProgramRunArgs::TensorArgument{weight_tensor.tensor}},
        {OUT_TENSOR, ProgramRunArgs::TensorArgument{out_tensor.tensor}}};
    program.set_program_run_args(params);
    log_debug(LogTest, "Writing kernel runtime args to device complete");

    log_debug(LogTest, "Scattering inputs (activation & weights) to dram channels using tiled layout");
    auto activations_tilized = tilize_swizzled(tensor.get_values(), M * 32, K * 32);
    auto activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
    auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
    pass &= move_tiles_to_dram(mesh_device, activations, M, K, activation_tensor.io);

    auto identity_tilized = tilize_swizzled(identity, K * 32, N * 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    pass &= move_tiles_to_dram(mesh_device, weights, K, N, weight_tensor.io);
    log_debug(LogTest, "Copying inputs to dram complete");

    log_debug(LogTest, "Running Matmul {} core test", num_cores_r * num_cores_c);

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, std::move(program));
    fixture->RunProgram(mesh_device, workload);
    log_debug(LogTest, "Matmul test done");

    log_debug(LogTest, "Gathering data back from dram and checking against golden");
    vector<uint32_t> result;
    fixture->ReadBuffer(mesh_device, out_tensor.io, result);
    pass &= tile_layout_output_matches_golden(result, golden, M, N);
    log_debug(LogTest, "Golden check complete");
    return pass;
}
}  // namespace unit_tests_common::matmul::test_matmul_multi_core_multi_dram_inX_mcast

TEST_F(MeshDispatchFixture, TensixMatmulMultiCoreMultiDRAMIn0MCast) {
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "This test is only supported in slow dispatch mode";
    }
    const CoreCoord grid = devices_.at(0)->compute_with_storage_grid_size();
    if (grid.x < 2) {
        GTEST_SKIP() << "Needs a compute grid with at least 2 columns: in0 is multicast from column 0 along each row; "
                        "this device has "
                     << grid.x << "x" << grid.y;
    }

    for (const auto& device : devices_) {
        ASSERT_TRUE(unit_tests_common::matmul::test_matmul_multi_core_multi_dram_inX_mcast::
                        matmul_multi_core_multi_dram_inX_mcast(this, device, 0));
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulMultiCoreMultiDRAMIn1MCast) {
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "This test is only supported in slow dispatch mode";
    }
    const CoreCoord grid = devices_.at(0)->compute_with_storage_grid_size();
    if (grid.y < 2) {
        GTEST_SKIP() << "Needs a compute grid with at least 2 rows: in1 is multicast from row 0 down each column; "
                        "this device has "
                     << grid.x << "x" << grid.y;
    }

    for (const auto& device : devices_) {
        ASSERT_TRUE(unit_tests_common::matmul::test_matmul_multi_core_multi_dram_inX_mcast::
                        matmul_multi_core_multi_dram_inX_mcast(this, device, 1));
    }
}

}  // namespace tt::tt_metal
