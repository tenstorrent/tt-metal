// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <map>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <string>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-umd/types/core_coordinates.hpp>

using namespace tt::tt_metal;

namespace test_circular_buffer_non_blocking_ns {

constexpr CoreCoord worker_core = {0, 0};
constexpr size_t cb_n_pages = 32;
constexpr size_t cb_page_size = 16;
constexpr size_t n_cbs = 32;
constexpr size_t data_buffer_size = cb_n_pages * cb_n_pages;

std::vector<std::shared_ptr<distributed::MeshBuffer>> create_output_buffers(
    distributed::MeshWorkload& /*workload*/, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    std::vector<std::shared_ptr<distributed::MeshBuffer>> output_buffers;
    output_buffers.reserve(n_cbs);
    for (size_t i = 0; i < n_cbs; i++) {
        // Bootleg way to put a single buffer on a single core
        output_buffers.push_back(distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = data_buffer_size},
            {.page_size = data_buffer_size,
             .buffer_type = BufferType::L1,
             .sharding_args = BufferShardingArgs(
                 ShardSpecBuffer(
                     CoreRangeSet(CoreRange(worker_core)),
                     {cb_n_pages, cb_n_pages},
                     ShardOrientation::ROW_MAJOR,
                     {cb_n_pages, cb_n_pages},
                     {1, 1}),
                 TensorMemoryLayout::WIDTH_SHARDED)},
            mesh_device.get()));
    }
    return output_buffers;
}

std::vector<uint32_t> generate_rt_args(const std::vector<std::shared_ptr<distributed::MeshBuffer>>& data_buffers) {
    std::vector<uint32_t> rt_args;
    rt_args.reserve(n_cbs);
    std::transform(data_buffers.begin(), data_buffers.end(), std::back_inserter(rt_args), [](const auto& buffer) {
        return buffer->address();
    });
    return rt_args;
}

// The non-blocking DataflowBuffer calls pages_reservable_at_back / pages_available_at_front (the Metal 2.0
// counterparts of cb_pages_reservable_at_back / cb_pages_available_at_front), checked on n_cbs DFBs between two
// data-movement kernels that step each other with two semaphores.
TEST_F(MeshDeviceFixture, TensixTestCircularBufferNonBlockingAPIs) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: DataflowBuffer::pages_reservable_at_back and pages_available_at_front "
                        "exist only for Wormhole/Blackhole (declared under #ifndef ARCH_QUASAR in "
                        "api/dataflow/dataflow_buffer.h, defined in internal/tt-1xx/dataflow_buffer.inl), so the "
                        "kernels of this test cannot be built for Quasar.";
    }
    for (const auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;

        const NodeCoord node{worker_core.x, worker_core.y};
        const KernelSpecName MASTER{"master"};
        const KernelSpecName SUBORDINATE{"subordinate"};
        const SemaphoreSpecName MASTER_SEM{"master_sem"};
        const SemaphoreSpecName SUBORDINATE_SEM{"subordinate_sem"};

        // n_cbs DFBs of cb_n_pages entries, each produced by the master kernel and consumed by the subordinate
        // kernel. Both kernels bind DFB i as "d<i>".
        std::vector<DataflowBufferSpec> dfb_specs;
        std::vector<KernelSpec::DFBBinding> master_dfb_bindings;
        std::vector<KernelSpec::DFBBinding> subordinate_dfb_bindings;
        for (size_t i = 0; i < n_cbs; i++) {
            const DFBSpecName dfb_name{"dfb_" + std::to_string(i)};
            dfb_specs.push_back(DataflowBufferSpec{
                .unique_id = dfb_name,
                .entry_size = cb_page_size,
                .num_entries = cb_n_pages,
                .data_format_metadata = tt::DataFormat::Float16_b,
            });
            master_dfb_bindings.push_back(ProducerOf(dfb_name, "d" + std::to_string(i)));
            subordinate_dfb_bindings.push_back(ConsumerOf(dfb_name, "d" + std::to_string(i)));
        }

        auto make_kernel_spec = [&](const KernelSpecName& name,
                                    const std::string& source,
                                    const std::vector<KernelSpec::DFBBinding>& dfb_bindings,
                                    DataMovementProcessor processor,
                                    NOC noc) {
            KernelSpec kernel_spec{
                .unique_id = name,
                .source = source,
                .num_threads = 1,
                .dfb_bindings = dfb_bindings,
                .semaphore_bindings =
                    {{.semaphore_spec_name = MASTER_SEM, .accessor_name = "master_sem"},
                     {.semaphore_spec_name = SUBORDINATE_SEM, .accessor_name = "subordinate_sem"}},
                .compile_time_args =
                    {{"n_dfbs", static_cast<uint32_t>(n_cbs)}, {"n_pages", static_cast<uint32_t>(cb_n_pages)}},
                .hw_config =
                    DataMovementHardwareConfig{
                        .config_1xx =
                            DataMovementHardwareConfig::DataMovement1XXConfig{
                                .processor = processor,
                                .noc = noc,
                            },
                    },
            };
            // One positional runtime arg per DFB: the address of its output buffer.
            kernel_spec.advanced_options.num_runtime_varargs = n_cbs;
            return kernel_spec;
        };

        ProgramSpec spec{
            .name = "dfb_non_blocking_apis",
            .kernels =
                {make_kernel_spec(
                     MASTER,
                     "tests/tt_metal/tt_metal/test_kernels/misc/circular_buffer/"
                     "cb_non_blocking_master_test_kernel.cpp",
                     master_dfb_bindings,
                     DataMovementProcessor::RISCV_1,
                     NOC::RISCV_1_default),
                 make_kernel_spec(
                     SUBORDINATE,
                     "tests/tt_metal/tt_metal/test_kernels/misc/circular_buffer/"
                     "cb_non_blocking_subordinate_test_kernel.cpp",
                     subordinate_dfb_bindings,
                     DataMovementProcessor::RISCV_0,
                     NOC::RISCV_0_default)},
            .dataflow_buffers = dfb_specs,
            .semaphores =
                {SemaphoreSpec{.unique_id = MASTER_SEM, .target_nodes = node},
                 SemaphoreSpec{.unique_id = SUBORDINATE_SEM, .target_nodes = node}},
            .work_units = {WorkUnitSpec{
                .name = "main", .kernels = {MASTER, SUBORDINATE}, .target_nodes = node}},
        };
        Program program = Program(*mesh_device, spec);

        auto master_data_buffers = create_output_buffers(workload, mesh_device);
        const auto& subordinate_data_buffers = create_output_buffers(workload, mesh_device);

        ProgramRunArgs run_args;
        ProgramRunArgs::KernelRunArgs master_run_args{.kernel = MASTER};
        master_run_args.advanced_options.runtime_varargs[node] = generate_rt_args(master_data_buffers);
        ProgramRunArgs::KernelRunArgs subordinate_run_args{.kernel = SUBORDINATE};
        subordinate_run_args.advanced_options.runtime_varargs[node] = generate_rt_args(subordinate_data_buffers);
        run_args.kernel_run_args = {master_run_args, subordinate_run_args};
        program.set_program_run_args(run_args);

        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        std::vector<uint32_t> out_buf;
        for (size_t i = 0; i < n_cbs; i++) {
            distributed::EnqueueReadMeshBuffer(cq, out_buf, master_data_buffers[i], true);

            const uint8_t* raw_data = reinterpret_cast<uint8_t*>(out_buf.data());
            for (size_t pages_pushed = 0; pages_pushed < cb_n_pages; pages_pushed++) {
                for (size_t requested_pages_free = 0; requested_pages_free < cb_n_pages; requested_pages_free++) {
                    ASSERT_EQ(
                        static_cast<bool>(raw_data[pages_pushed * cb_n_pages + requested_pages_free]),
                        requested_pages_free <= (cb_n_pages - pages_pushed));
                }
            }
        }
    }
}

}  // namespace test_circular_buffer_non_blocking_ns
