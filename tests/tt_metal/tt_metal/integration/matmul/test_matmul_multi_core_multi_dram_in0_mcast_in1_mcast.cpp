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

namespace unit_tests_common::matmul::test_matmul_multi_core_multi_dram_in0_mcast_in1_mcast {

using namespace matmul_multi_core;

const KernelSpecName READER_IN0_SENDER_IN1_SENDER{"reader_in0_sender_in1_sender"};
const KernelSpecName READER_IN0_SENDER_IN1_RECEIVER{"reader_in0_sender_in1_receiver"};
const KernelSpecName READER_IN0_RECEIVER_IN1_SENDER{"reader_in0_receiver_in1_sender"};
const KernelSpecName READER_IN0_RECEIVER_IN1_RECEIVER{"reader_in0_receiver_in1_receiver"};
const KernelSpecName WRITER_NOC0{"writer_noc0"};
const KernelSpecName WRITER_NOC1{"writer_noc1"};
const SemaphoreSpecName IN0_MCAST_SENDER_SEMAPHORE{"in0_mcast_sender_semaphore"};
const SemaphoreSpecName IN0_MCAST_RECEIVER_SEMAPHORE{"in0_mcast_receiver_semaphore"};
const SemaphoreSpecName IN1_MCAST_SENDER_SEMAPHORE{"in1_mcast_sender_semaphore"};
const SemaphoreSpecName IN1_MCAST_RECEIVER_SEMAPHORE{"in1_mcast_receiver_semaphore"};

NamedArgs sender_mcast_args(const std::string& mcast_in, const McastRect& rect, uint32_t num_dests) {
    return {
        {mcast_in + "_mcast_dest_noc_start_x", (uint32_t)rect.start.x},
        {mcast_in + "_mcast_dest_noc_start_y", (uint32_t)rect.start.y},
        {mcast_in + "_mcast_dest_noc_end_x", (uint32_t)rect.end.x},
        {mcast_in + "_mcast_dest_noc_end_y", (uint32_t)rect.end.y},
        {mcast_in + "_mcast_num_dests", num_dests},
    };
}

NamedArgs receiver_mcast_args(const std::string& mcast_in, const CoreCoord& sender) {
    return {
        {mcast_in + "_mcast_sender_noc_x", (uint32_t)sender.x},
        {mcast_in + "_mcast_sender_noc_y", (uint32_t)sender.y},
    };
}

NamedArgs concat(NamedArgs a, const NamedArgs& b, const NamedArgs& c) {
    a.insert(a.end(), b.begin(), b.end());
    a.insert(a.end(), c.begin(), c.end());
    return a;
}

// The first column reads in0 and multicasts it along its row; the first row reads in1 and multicasts it down its
// column. That gives four reader roles: the corner core sends both, the rest of the first column sends in0 and
// receives in1, the rest of the first row receives in0 and sends in1, and every other core receives both.
bool matmul_multi_core_multi_dram_in0_mcast_in1_mcast(
    tt_metal::MeshDispatchFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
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

    log_info(LogTest, "Grid size = {}x{}", num_cores_r, num_cores_c);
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

    CoreRange all_cores(
        {(std::size_t)start_core_x, (std::size_t)start_core_y},
        {(std::size_t)start_core_x + num_cores_c - 1, (std::size_t)start_core_y + num_cores_r - 1});

    CoreRange in0_sender_in1_sender(
        {(std::size_t)start_core_x, (std::size_t)start_core_y}, {(std::size_t)start_core_x, (std::size_t)start_core_y});

    CoreRange in0_sender_in1_receiver(
        {(std::size_t)start_core_x, (std::size_t)start_core_y + 1},
        {(std::size_t)start_core_x, (std::size_t)start_core_y + num_cores_r - 1});

    CoreRange in0_receiver_in1_sender(
        {(std::size_t)start_core_x + 1, (std::size_t)start_core_y},
        {(std::size_t)start_core_x + num_cores_c - 1, (std::size_t)start_core_y});

    CoreRange in0_receiver_in1_receiver(
        {(std::size_t)start_core_x + 1, (std::size_t)start_core_y + 1},
        {(std::size_t)start_core_x + num_cores_c - 1, (std::size_t)start_core_y + num_cores_r - 1});

    // Every reader runs on RISCV_1. The first column (the in0 senders) uses NOC 0 for the reader and NOC 1 for the
    // writer; every other column uses NOC 1 for the reader and NOC 0 for the writer. The one writer source therefore
    // appears as two KernelSpecs.
    const auto reader_processor = tt_metal::DataMovementProcessor::RISCV_1;
    const auto in0_sender_noc = tt_metal::NOC::RISCV_0_default;
    const auto in0_receiver_noc = tt_metal::NOC::RISCV_1_default;

    const NamedArgs reader_arg_template = tile_layout_reader_args(mm, N, 0, 0);
    const NamedArgs writer_arg_template = tile_layout_writer_args(mm, N, 0, 0);
    const NamedArgs in0_sender_template = sender_mcast_args("in0", McastRect{}, 0);
    const NamedArgs in0_receiver_template = receiver_mcast_args("in0", CoreCoord{});
    const NamedArgs in1_sender_template = sender_mcast_args("in1", McastRect{}, 0);
    const NamedArgs in1_receiver_template = receiver_mcast_args("in1", CoreCoord{});

    const Group<SemaphoreBinding> semaphore_bindings = {
        {.semaphore_spec_name = IN0_MCAST_SENDER_SEMAPHORE, .accessor_name = "in0_mcast_sender"},
        {.semaphore_spec_name = IN0_MCAST_RECEIVER_SEMAPHORE, .accessor_name = "in0_mcast_receiver"},
        {.semaphore_spec_name = IN1_MCAST_SENDER_SEMAPHORE, .accessor_name = "in1_mcast_sender"},
        {.semaphore_spec_name = IN1_MCAST_RECEIVER_SEMAPHORE, .accessor_name = "in1_mcast_receiver"}};
    const TensorBinding in0_tensor_binding{.tensor_parameter_name = IN0_TENSOR, .accessor_name = "in0_tensor"};
    const TensorBinding in1_tensor_binding{.tensor_parameter_name = IN1_TENSOR, .accessor_name = "in1_tensor"};

    // A reader binds only the tensors it reads from DRAM: the ones it sends.
    auto make_reader_spec = [&](const KernelSpecName& name,
                                const std::string& role,
                                NOC noc,
                                const Group<TensorBinding>& tensor_bindings,
                                const NamedArgs& in0_mcast_template,
                                const NamedArgs& in1_mcast_template) {
        return KernelSpec{
            .unique_id = name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_tile_layout_" + role + ".cpp",
            .num_threads = 1,
            .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
            .semaphore_bindings = semaphore_bindings,
            .tensor_bindings = tensor_bindings,
            .runtime_arg_schema =
                {.runtime_arg_names = arg_names(concat(reader_arg_template, in0_mcast_template, in1_mcast_template))},
            .hw_config = make_dm_config(arch, reader_processor, noc),
        };
    };
    auto make_writer_spec = [&](const KernelSpecName& name, NOC noc) {
        return KernelSpec{
            .unique_id = name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_matmul_tile_layout.cpp",
            .num_threads = 1,
            .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
            .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out_tensor"}},
            .runtime_arg_schema = {.runtime_arg_names = arg_names(writer_arg_template)},
            .hw_config = make_dm_config(arch, tt_metal::DataMovementProcessor::RISCV_0, noc),
        };
    };

    auto make_semaphore_spec = [&](const SemaphoreSpecName& name) {
        return SemaphoreSpec{.unique_id = name, .target_nodes = all_cores};
    };

    ProgramSpec spec{
        .name = "matmul_multi_core_multi_dram_in0_mcast_in1_mcast",
        .kernels =
            {make_reader_spec(
                 READER_IN0_SENDER_IN1_SENDER,
                 "in0_sender_in1_sender",
                 in0_sender_noc,
                 {in0_tensor_binding, in1_tensor_binding},
                 in0_sender_template,
                 in1_sender_template),
             make_reader_spec(
                 READER_IN0_SENDER_IN1_RECEIVER,
                 "in0_sender_in1_receiver",
                 in0_sender_noc,
                 {in0_tensor_binding},
                 in0_sender_template,
                 in1_receiver_template),
             make_reader_spec(
                 READER_IN0_RECEIVER_IN1_SENDER,
                 "in0_receiver_in1_sender",
                 in0_receiver_noc,
                 {in1_tensor_binding},
                 in0_receiver_template,
                 in1_sender_template),
             make_reader_spec(
                 READER_IN0_RECEIVER_IN1_RECEIVER,
                 "in0_receiver_in1_receiver",
                 in0_receiver_noc,
                 {},
                 in0_receiver_template,
                 in1_receiver_template),
             make_writer_spec(WRITER_NOC0, tt_metal::NOC::RISCV_0_default),
             make_writer_spec(WRITER_NOC1, tt_metal::NOC::RISCV_1_default),
             make_compute_spec(mm)},
        .dataflow_buffers = make_dfb_specs(arch, mm),
        .semaphores =
            {make_semaphore_spec(IN0_MCAST_SENDER_SEMAPHORE),
             make_semaphore_spec(IN0_MCAST_RECEIVER_SEMAPHORE),
             make_semaphore_spec(IN1_MCAST_SENDER_SEMAPHORE),
             make_semaphore_spec(IN1_MCAST_RECEIVER_SEMAPHORE)},
        .tensor_parameters =
            {{.unique_id = IN0_TENSOR, .spec = activation_tensor.tensor.tensor_spec()},
             {.unique_id = IN1_TENSOR, .spec = weight_tensor.tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor.tensor_spec()}},
        .work_units =
            {WorkUnitSpec{
                 .name = "in0_sender_in1_sender",
                 .kernels = {READER_IN0_SENDER_IN1_SENDER, WRITER_NOC1, COMPUTE},
                 .target_nodes = in0_sender_in1_sender},
             WorkUnitSpec{
                 .name = "in0_sender_in1_receiver",
                 .kernels = {READER_IN0_SENDER_IN1_RECEIVER, WRITER_NOC1, COMPUTE},
                 .target_nodes = in0_sender_in1_receiver},
             WorkUnitSpec{
                 .name = "in0_receiver_in1_sender",
                 .kernels = {READER_IN0_RECEIVER_IN1_SENDER, WRITER_NOC0, COMPUTE},
                 .target_nodes = in0_receiver_in1_sender},
             WorkUnitSpec{
                 .name = "in0_receiver_in1_receiver",
                 .kernels = {READER_IN0_RECEIVER_IN1_RECEIVER, WRITER_NOC0, COMPUTE},
                 .target_nodes = in0_receiver_in1_receiver}},
    };
    Program program(*mesh_device, spec);

    log_debug(LogTest, "Writing kernel runtime args to device");
    KernelRunArgs reader_ss_run_args{.kernel = READER_IN0_SENDER_IN1_SENDER};
    KernelRunArgs reader_sr_run_args{.kernel = READER_IN0_SENDER_IN1_RECEIVER};
    KernelRunArgs reader_rs_run_args{.kernel = READER_IN0_RECEIVER_IN1_SENDER};
    KernelRunArgs reader_rr_run_args{.kernel = READER_IN0_RECEIVER_IN1_RECEIVER};
    KernelRunArgs writer_noc0_run_args{.kernel = WRITER_NOC0};
    KernelRunArgs writer_noc1_run_args{.kernel = WRITER_NOC1};
    for (int core_idx_y = 0; core_idx_y < num_cores_r; core_idx_y++) {
        for (int core_idx_x = 0; core_idx_x < num_cores_c; core_idx_x++) {
            CoreCoord core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};

            CoreCoord left_core = {(std::size_t)start_core_x, (std::size_t)core.y};
            CoreCoord left_core_plus_one = {(std::size_t)start_core_x + 1, (std::size_t)core.y};
            CoreCoord right_core = {(std::size_t)start_core_x + num_cores_c - 1, (std::size_t)core.y};
            CoreCoord top_core = {(std::size_t)core.x, (std::size_t)start_core_y};
            CoreCoord top_core_plus_one = {(std::size_t)core.x, (std::size_t)start_core_y + 1};
            CoreCoord bottom_core = {(std::size_t)core.x, (std::size_t)start_core_y + num_cores_r - 1};

            auto left_core_physical = mesh_device->worker_core_from_logical_core(left_core);
            auto left_core_plus_one_physical = mesh_device->worker_core_from_logical_core(left_core_plus_one);
            auto right_core_physical = mesh_device->worker_core_from_logical_core(right_core);
            auto top_core_physical = mesh_device->worker_core_from_logical_core(top_core);
            auto top_core_plus_one_physical = mesh_device->worker_core_from_logical_core(top_core_plus_one);
            auto bottom_core_physical = mesh_device->worker_core_from_logical_core(bottom_core);

            const bool in0_sender = core_idx_x == 0;
            const bool in1_sender = core_idx_y == 0;
            // The NOC this core's reader multicasts on.
            const NOC reader_noc = in0_sender ? in0_sender_noc : in0_receiver_noc;

            // in0 goes from the first column to the rest of the row, in1 from the first row to the rest of the column.
            const NamedArgs in0_mcast_args =
                in0_sender ? sender_mcast_args(
                                 "in0",
                                 make_mcast_rect(arch, reader_noc, left_core_plus_one_physical, right_core_physical),
                                 num_cores_c - 1)
                           : receiver_mcast_args("in0", left_core_physical);
            const NamedArgs in1_mcast_args =
                in1_sender ? sender_mcast_args(
                                 "in1",
                                 make_mcast_rect(arch, reader_noc, top_core_plus_one_physical, bottom_core_physical),
                                 num_cores_r - 1)
                           : receiver_mcast_args("in1", top_core_physical);
            const NamedArgs reader_args =
                concat(tile_layout_reader_args(mm, N, core_idx_x, core_idx_y), in0_mcast_args, in1_mcast_args);
            const NamedArgs writer_args = tile_layout_writer_args(mm, N, core_idx_x, core_idx_y);

            if (in0_sender && in1_sender) {
                set_args_for_node(reader_ss_run_args, core, reader_args);
            } else if (in0_sender) {
                set_args_for_node(reader_sr_run_args, core, reader_args);
            } else if (in1_sender) {
                set_args_for_node(reader_rs_run_args, core, reader_args);
            } else {
                set_args_for_node(reader_rr_run_args, core, reader_args);
            }
            set_args_for_node(in0_sender ? writer_noc1_run_args : writer_noc0_run_args, core, writer_args);
        }
    }
    ProgramRunArgs params;
    params.kernel_run_args = {
        reader_ss_run_args,
        reader_sr_run_args,
        reader_rs_run_args,
        reader_rr_run_args,
        writer_noc0_run_args,
        writer_noc1_run_args,
        KernelRunArgs{.kernel = COMPUTE}};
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

}  // namespace unit_tests_common::matmul::test_matmul_multi_core_multi_dram_in0_mcast_in1_mcast

TEST_F(MeshDispatchFixture, TensixMatmulMultiCoreMultiDRAMIn0MCastIn1MCast) {
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "This test is only supported in slow dispatch mode";
    }
    const CoreCoord grid = devices_.at(0)->compute_with_storage_grid_size();
    if (grid.x < 2 || grid.y < 2) {
        GTEST_SKIP() << "Needs a compute grid of at least 2x2 (in0 is multicast along rows and in1 down columns, with "
                        "all four sender/receiver reader roles); this device has "
                     << grid.x << "x" << grid.y;
    }
    for (const auto& device : devices_) {
        ASSERT_TRUE(unit_tests_common::matmul::test_matmul_multi_core_multi_dram_in0_mcast_in1_mcast::
                        matmul_multi_core_multi_dram_in0_mcast_in1_mcast(this, device));
    }
}

}  // namespace tt::tt_metal
