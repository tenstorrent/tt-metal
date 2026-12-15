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
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include "quasar_skip.hpp"

using namespace tt::tt_metal;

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

std::vector<uint32_t> generate_rt_args(
    uint32_t master_semaphore,
    uint32_t subordinate_semaphore,
    const std::vector<std::shared_ptr<distributed::MeshBuffer>>& data_buffers) {
    std::vector<uint32_t> rt_args;
    rt_args.reserve(2 + n_cbs);
    rt_args.push_back(master_semaphore);
    rt_args.push_back(subordinate_semaphore);
    std::transform(data_buffers.begin(), data_buffers.end(), std::back_inserter(rt_args), [](const auto& buffer) {
        return buffer->address();
    });
    return rt_args;
}

TEST_F(MeshDeviceFixture, TensixTestCircularBufferNonBlockingAPIs) {
    SKIP_ON_QUASAR("circular buffers are not supported on Quasar.");
    for (const auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        Program program = CreateProgram(*mesh_device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);

        const auto master_semaphore = CreateSemaphore(program_, worker_core, 0);
        const auto subordinate_semaphore = CreateSemaphore(program_, worker_core, 0);

        std::vector<CBHandle> cbs;
        cbs.reserve(n_cbs);
        for (size_t i = 0; i < n_cbs; i++) {
            CircularBufferConfig cb_config =
                CircularBufferConfig(cb_n_pages * cb_page_size, {{i, tt::DataFormat::Float16_b}})
                    .set_page_size(i, cb_page_size);
            cbs.push_back(CreateCircularBuffer(program_, worker_core, cb_config));
        }

        auto master_data_buffers = create_output_buffers(workload, mesh_device);
        const auto& subordinate_data_buffers = create_output_buffers(workload, mesh_device);

        const std::vector<uint32_t>& kernel_ct_args{n_cbs, cb_n_pages};

        const auto master_kernel_id = tt::tt_metal::CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/misc/circular_buffer/cb_non_blocking_master_test_kernel.cpp",
            worker_core,
            tt::tt_metal::ReaderDataMovementConfig{kernel_ct_args});
        const auto subordinate_kernel_id = tt::tt_metal::CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/misc/circular_buffer/cb_non_blocking_subordinate_test_kernel.cpp",
            worker_core,
            tt::tt_metal::WriterDataMovementConfig{kernel_ct_args});

        const auto& master_rt_args = generate_rt_args(master_semaphore, subordinate_semaphore, master_data_buffers);
        const auto& subordinate_rt_args =
            generate_rt_args(master_semaphore, subordinate_semaphore, subordinate_data_buffers);

        tt::tt_metal::SetRuntimeArgs(program_, master_kernel_id, worker_core, master_rt_args);
        tt::tt_metal::SetRuntimeArgs(program_, subordinate_kernel_id, worker_core, subordinate_rt_args);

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
