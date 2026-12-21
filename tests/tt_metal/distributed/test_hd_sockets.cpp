// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <internal/cluster_noc_helpers.hpp>
#include "tests/tt_metal/tt_metal/common/host_transfer_stats_scope.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <unistd.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include "gmock/gmock.h"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/hw/inc/hostdev/socket.h"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/distributed/mesh_socket_utils.hpp"
#include "tt_metal/distributed/mesh_socket_serialization.hpp"
#include "tt_metal/impl/buffers/d2h_socket_internal.hpp"
#include "tt_metal/impl/buffers/h2d_socket_internal.hpp"
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/sockets/hd_socket_descriptor.hpp>
#include <tt-metalium/experimental/operation_timeout.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <cstring>
#include <tt-metalium/utils/math.hpp>
#include <internal/mesh_device.hpp>
#include <internal/service/service_core_manager.hpp>
#include "tt_metal/llrt/tt_cluster.hpp"
#include <tt-umd/io_window/io_window.hpp>
#include "tt_metal/distributed/fd_mesh_command_queue.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include <tt-metalium/experimental/device.hpp>
#include "impl/kernels/kernel.hpp"

namespace tt::tt_metal::distributed {

// Drains the socket into L1 on its receiver core, recv_core, and checks each iteration's data there.
void drive_h2d_socket(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    H2DSocket& input_socket,
    std::size_t page_size,
    std::size_t data_size,
    uint32_t num_iterations,
    const MeshCoreCoord& recv_core) {
    input_socket.set_page_size(page_size);

    TT_FATAL(data_size % page_size == 0, "Data size must be a multiple of page size");

    // Create recv data buffer to drain data into
    const ReplicatedBufferConfig buffer_config{.size = data_size};
    auto recv_data_shard_params =
        ShardSpecBuffer(CoreRangeSet(recv_core.core_coord), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});

    const DeviceLocalBufferConfig recv_device_local_config{
        .page_size = data_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(recv_data_shard_params, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };
    auto recv_data_buffer = MeshBuffer::create(buffer_config, recv_device_local_config, mesh_device.get());
    // Create Recv MeshWorkload
    auto recv_program = CreateProgram(*mesh_device);
    CreateKernel(
        recv_program,
        input_socket.get_h2d_mode() == H2DMode::DEVICE_PULL
            ? "tests/tt_metal/tt_metal/test_kernels/misc/socket/pcie_socket_receiver.cpp"
            : "tests/tt_metal/tt_metal/test_kernels/misc/socket/receiver_worker.cpp",
        recv_core.core_coord,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = {
                static_cast<uint32_t>(input_socket.get_config_buffer_address()),
                static_cast<uint32_t>(recv_data_buffer->address()),
                static_cast<uint32_t>(page_size),
                static_cast<uint32_t>(data_size),
                static_cast<uint32_t>(num_iterations),
            }});

    auto mesh_workload = MeshWorkload();
    MeshCoordinateRange devices = MeshCoordinateRange(recv_core.device_coord);
    mesh_workload.add_program(devices, std::move(recv_program));
    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload, false);

    uint32_t num_writes = data_size / page_size;
    std::vector<uint32_t> src_vec(data_size / sizeof(uint32_t));

    auto recv_core_virtual = mesh_device->worker_core_from_logical_core(recv_core.core_coord);
    uint32_t page_size_words = page_size / sizeof(uint32_t);

    // Write a single page at a time
    const auto& cluster = MetalContext::instance().get_cluster();
    for (int i = 0; i < num_iterations; i++) {
        std::iota(src_vec.begin(), src_vec.end(), i);
        for (uint32_t j = 0; j < num_writes; j++) {
            input_socket.write(src_vec.data() + (j * page_size_words), 1);
        }
        input_socket.barrier();
        std::vector<uint32_t> recv_data_readback(data_size / sizeof(uint32_t));
        cluster.read_core(
            recv_data_readback.data(),
            data_size,
            tt_cxy_pair(internal::get_device(*mesh_device, recv_core.device_coord)->id(), recv_core_virtual),
            recv_data_buffer->address());
        EXPECT_EQ(src_vec, recv_data_readback);
    }
}

void test_h2d_socket(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    std::size_t socket_fifo_size,
    std::size_t page_size,
    std::size_t data_size,
    H2DMode h2d_mode,
    uint32_t num_iterations = 10,
    const MeshCoreCoord& recv_core = {MeshCoordinate(0, 0), CoreCoord(0, 0)}) {
    auto input_socket = H2DSocket(mesh_device, recv_core, BufferType::L1, socket_fifo_size, h2d_mode);
    drive_h2d_socket(mesh_device, input_socket, page_size, data_size, num_iterations, recv_core);
}

// A one-core L1 buffer of size bytes on core of every device, allocated but never written, for sockets to live in.
std::shared_ptr<MeshBuffer> reserve_l1(
    const std::shared_ptr<MeshDevice>& mesh_device, const CoreCoord& core, uint32_t size) {
    const DeviceLocalBufferConfig local_config{
        .page_size = size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(
            ShardSpecBuffer(CoreRangeSet(core), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };
    return MeshBuffer::create(ReplicatedBufferConfig{.size = size}, local_config, mesh_device.get());
}

// An H2D socket at l1_offset of an L1 buffer the test allocated: it must sit there, export it, and carry the data.
void test_h2d_socket_external_l1(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    uint32_t socket_fifo_size,
    std::size_t page_size,
    std::size_t data_size,
    H2DMode h2d_mode,
    uint32_t num_iterations,
    const MeshCoreCoord& recv_core,
    uint32_t l1_offset = 0) {
    const uint32_t size = H2DSocket::required_l1_size(*mesh_device, socket_fifo_size, h2d_mode);
    const auto buffer = reserve_l1(mesh_device, recv_core.core_coord, l1_offset + size);
    auto input_socket = H2DSocket(*mesh_device, recv_core, socket_fifo_size, *buffer, l1_offset, h2d_mode);
    const uint32_t region = static_cast<uint32_t>(buffer->address()) + l1_offset;
    EXPECT_EQ(input_socket.get_config_buffer_address(), region);
    const HDSocketDescriptor desc = input_socket.populate_descriptor();
    EXPECT_EQ(desc.config_buffer_address, region);
    if (h2d_mode == H2DMode::HOST_PUSH) {
        // The FIFO follows the config buffer, PCIe-aligned, inside the region.
        EXPECT_EQ(desc.aligned_data_buf_start % MetalContext::instance().hal().get_alignment(HalMemType::HOST), 0u);
        EXPECT_GT(desc.aligned_data_buf_start, region);
        EXPECT_LE(desc.aligned_data_buf_start + socket_fifo_size, region + size);
    } else {
        EXPECT_EQ(desc.aligned_data_buf_start, 0u);
    }
    drive_h2d_socket(mesh_device, input_socket, page_size, data_size, num_iterations, recv_core);
}

// Read: consume the stream with read() and verify the data. Discard: drop pages with
// discard_pending_pages() without touching the data.
enum class D2HConsumeMode { Read, Discard };

void test_d2h_socket(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    std::size_t socket_fifo_size,
    std::size_t page_size,
    std::size_t data_size,
    const MeshCoreCoord& sender_core = {MeshCoordinate(0, 0), CoreCoord(0, 0)},
    uint32_t pages_per_read = 1,
    D2HConsumeMode consume_mode = D2HConsumeMode::Read) {
    auto output_socket = D2HSocket(mesh_device, sender_core, socket_fifo_size);
    output_socket.set_page_size(page_size);

    TT_FATAL(data_size % page_size == 0, "Data size must be a multiple of page size");

    const ReplicatedBufferConfig buffer_config{.size = data_size};
    auto sender_data_shard_params =
        ShardSpecBuffer(CoreRangeSet(sender_core.core_coord), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});

    const DeviceLocalBufferConfig sender_device_local_config{
        .page_size = data_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(sender_data_shard_params, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };
    auto sender_data_buffer = MeshBuffer::create(buffer_config, sender_device_local_config, mesh_device.get());

    auto send_program = CreateProgram(*mesh_device);
    CreateKernel(
        send_program,
        "tests/tt_metal/tt_metal/test_kernels/misc/socket/pcie_socket_sender.cpp",
        sender_core.core_coord,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = {
                static_cast<uint32_t>(output_socket.get_config_buffer_address()),
                static_cast<uint32_t>(sender_data_buffer->address()),
                static_cast<uint32_t>(page_size),
                static_cast<uint32_t>(data_size),
            }});

    uint32_t num_pages = data_size / page_size;
    std::vector<uint32_t> src_vec(data_size / sizeof(uint32_t));
    std::vector<uint32_t> dst_vec(data_size / sizeof(uint32_t));
    std::iota(src_vec.begin(), src_vec.end(), 0);
    WriteShard(mesh_device->mesh_command_queue(0), sender_data_buffer, src_vec, sender_core.device_coord);

    auto mesh_workload = MeshWorkload();
    MeshCoordinateRange devices = MeshCoordinateRange(sender_core.device_coord);
    mesh_workload.add_program(devices, std::move(send_program));

    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload, false);

    if (consume_mode == D2HConsumeMode::Discard) {
        // Drop every page without reading the data region. discard_pending_pages() must
        // advance bytes_acked exactly as read()/pop_bytes does, including the FIFO wrap
        // gap, otherwise host bytes_acked never reconciles with device bytes_sent and the
        // barrier deadlocks.
        uint32_t discarded = 0;
        while (discarded < num_pages) {
            discarded += output_socket.discard_pending_pages();
        }
        output_socket.barrier(/*timeout_ms=*/5000);
        return;
    }

    uint32_t page_size_words = page_size / sizeof(uint32_t);
    for (uint32_t page = 0; page < num_pages; page += pages_per_read) {
        uint32_t pages = std::min<uint32_t>(pages_per_read, num_pages - page);
        output_socket.read(dst_vec.data() + (page * page_size_words), pages);
    }
    output_socket.barrier();
    EXPECT_EQ(src_vec, dst_vec);
}

// Adds a loopback kernel; returned scratch must outlive it.
std::shared_ptr<MeshBuffer> add_loopback_kernel(
    Program& program,
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    const CoreCoord& core,
    const H2DSocket& input_socket,
    const D2HSocket& output_socket,
    std::size_t page_size,
    std::size_t data_size,
    uint32_t num_iterations,
    H2DMode h2d_mode,
    CoreType core_type = CoreType::WORKER) {
    TT_FATAL(
        core_type == CoreType::WORKER || h2d_mode == H2DMode::HOST_PUSH,
        "An idle Ethernet loopback reads a HOST_PUSH socket");
    // DEVICE_PULL landing slot (CT arg 6): the H2D FIFO lives in pinned host memory, so the
    // loopback kernel needs a page of local L1 to pull into before writing back to the D2H socket.
    std::shared_ptr<MeshBuffer> scratch_buffer;
    if (core_type == CoreType::WORKER) {
        const ReplicatedBufferConfig scratch_buffer_config{.size = page_size};
        auto scratch_shard_params =
            ShardSpecBuffer(CoreRangeSet(core), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
        const DeviceLocalBufferConfig scratch_device_local_config{
            .page_size = page_size,
            .buffer_type = BufferType::L1,
            .sharding_args = BufferShardingArgs(scratch_shard_params, TensorMemoryLayout::HEIGHT_SHARDED),
            .bottom_up = false,
        };
        scratch_buffer = MeshBuffer::create(scratch_buffer_config, scratch_device_local_config, mesh_device.get());
    }

    const std::string kernel_path = "tests/tt_metal/tt_metal/test_kernels/misc/socket/pcie_socket_loopback.cpp";
    const std::vector<uint32_t> compile_args = {
        static_cast<uint32_t>(input_socket.get_config_buffer_address()),
        static_cast<uint32_t>(output_socket.get_config_buffer_address()),
        static_cast<uint32_t>(page_size),
        static_cast<uint32_t>(data_size),
        static_cast<uint32_t>(num_iterations),
        h2d_mode == H2DMode::DEVICE_PULL,
        scratch_buffer ? static_cast<uint32_t>(scratch_buffer->address()) : 0,
    };
    if (core_type == CoreType::ETH) {
        CreateKernel(
            program,
            kernel_path,
            core,
            EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .compile_args = compile_args});
    } else {
        CreateKernel(
            program,
            kernel_path,
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .compile_args = compile_args});
    }
    return scratch_buffer;
}

// Loops data from input_socket back to output_socket through a kernel on socket_core, their shared core, and checks it.
void drive_hd_socket_loopback(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    H2DSocket& input_socket,
    D2HSocket& output_socket,
    std::size_t page_size,
    std::size_t data_size,
    uint32_t num_iterations,
    const MeshCoreCoord& socket_core) {
    const H2DMode h2d_mode = input_socket.get_h2d_mode();
    input_socket.set_page_size(page_size);
    output_socket.set_page_size(page_size);

    TT_FATAL(data_size % page_size == 0, "Data size must be a multiple of page size");

    auto send_program = CreateProgram(*mesh_device);
    const std::shared_ptr<MeshBuffer> scratch_buffer = add_loopback_kernel(
        send_program,
        mesh_device,
        socket_core.core_coord,
        input_socket,
        output_socket,
        page_size,
        data_size,
        num_iterations,
        h2d_mode,
        socket_core.core_type);

    const uint32_t num_txns = data_size / page_size;
    std::vector<uint32_t> src_vec(data_size / sizeof(uint32_t));
    std::vector<uint32_t> dst_vec(data_size / sizeof(uint32_t));

    auto mesh_workload = MeshWorkload();
    MeshCoordinateRange devices = MeshCoordinateRange(socket_core.device_coord);
    mesh_workload.add_program(devices, std::move(send_program));

    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload, false);

    uint32_t page_size_words = page_size / sizeof(uint32_t);
    for (uint32_t i = 0; i < num_iterations; i++) {
        std::iota(src_vec.begin(), src_vec.end(), i);
        for (uint32_t j = 0; j < num_txns; j++) {
            input_socket.write(src_vec.data() + (j * page_size_words), 1);
            output_socket.read(dst_vec.data() + (j * page_size_words), 1);
        }
    }
    input_socket.barrier();
    output_socket.barrier();
    EXPECT_EQ(src_vec, dst_vec);
}

void test_hd_socket_loopback(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    std::size_t socket_fifo_size,
    std::size_t page_size,
    std::size_t data_size,
    H2DMode h2d_mode,
    uint32_t num_iterations = 10,
    const MeshCoreCoord& socket_core = {MeshCoordinate(0, 0), CoreCoord(0, 0)}) {
    auto input_socket = H2DSocket(mesh_device, socket_core, BufferType::L1, socket_fifo_size, h2d_mode);
    auto output_socket = D2HSocket(mesh_device, socket_core, socket_fifo_size);
    drive_hd_socket_loopback(
        mesh_device, input_socket, output_socket, page_size, data_size, num_iterations, socket_core);
}

// HOST_PUSH loopback of num_pages pages, each checked as it comes back. Page p carries pattern p % kNumPatterns,
// and kNumPatterns is larger than the FIFO depth in pages, so a bytes_sent update that lands before its page does
// (the kernel then sends the slot's previous contents) reads back as a different pattern.
void test_h2d_host_push_ordering_stress(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    std::size_t socket_fifo_size,
    std::size_t page_size,
    uint32_t num_pages,
    const MeshCoreCoord& socket_core) {
    constexpr uint32_t kNumPatterns = 61;
    constexpr uint32_t kPagesPerIteration = 1000;
    TT_FATAL(num_pages % kPagesPerIteration == 0, "num_pages must be a multiple of {}", kPagesPerIteration);
    TT_FATAL(
        socket_fifo_size / page_size < kNumPatterns,
        "FIFO depth {} pages must be below {} patterns, or a stale slot can match its new page",
        socket_fifo_size / page_size,
        kNumPatterns);

    auto input_socket = H2DSocket(mesh_device, socket_core, BufferType::L1, socket_fifo_size, H2DMode::HOST_PUSH);
    auto output_socket = D2HSocket(mesh_device, socket_core, socket_fifo_size);
    input_socket.set_page_size(page_size);
    output_socket.set_page_size(page_size);
    ASSERT_TRUE(experimental::detail::writes_through_window(input_socket))
        << "H2D socket fell back to cluster.write_core; the posted window is not under test";

    auto program = CreateProgram(*mesh_device);
    const std::shared_ptr<MeshBuffer> scratch_buffer = add_loopback_kernel(
        program,
        mesh_device,
        socket_core.core_coord,
        input_socket,
        output_socket,
        page_size,
        kPagesPerIteration * page_size,
        num_pages / kPagesPerIteration,
        H2DMode::HOST_PUSH);
    auto mesh_workload = MeshWorkload();
    mesh_workload.add_program(MeshCoordinateRange(socket_core.device_coord), std::move(program));
    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload, false);

    const uint32_t page_size_words = page_size / sizeof(uint32_t);
    std::vector<uint32_t> patterns(kNumPatterns * page_size_words);
    std::mt19937 rng(64622);
    std::generate(patterns.begin(), patterns.end(), rng);

    // A run takes seconds even with strict writes, so a socket that stops moving for this long has stalled. The
    // timeout restarts on every page, and the clock is read only while a page waits, so the timed loop stays tight.
    constexpr auto kStallTimeout = std::chrono::seconds(10);
    auto retry_until_stalled = [&](auto&& operation, const char* timeout_message, uint32_t completed_pages) {
        if (operation()) {
            return;
        }
        const auto deadline = std::chrono::steady_clock::now() + kStallTimeout;
        while (!operation()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error(
                    std::string(timeout_message) + " after " + std::to_string(completed_pages) + "/" +
                    std::to_string(num_pages) + " pages");
            }
            std::this_thread::yield();
        }
    };

    std::exception_ptr write_error;
    std::chrono::steady_clock::duration write_time{};
    std::thread write_thread([&]() {
        try {
            const auto start = std::chrono::steady_clock::now();
            for (uint32_t p = 0; p < num_pages; p++) {
                retry_until_stalled(
                    [&]() {
                        return experimental::detail::try_write(
                            input_socket, patterns.data() + ((p % kNumPatterns) * page_size_words), /*num_pages=*/1);
                    },
                    "Timed out waiting for space in the H2D socket",
                    p);
            }
            write_time = std::chrono::steady_clock::now() - start;
        } catch (...) {
            write_error = std::current_exception();
        }
    });

    std::exception_ptr read_error;
    std::vector<uint32_t> page(page_size_words);
    uint32_t num_bad_pages = 0;
    std::optional<uint32_t> first_bad_page;
    try {
        for (uint32_t p = 0; p < num_pages; p++) {
            retry_until_stalled(
                [&]() { return experimental::detail::try_read(output_socket, page.data(), /*num_pages=*/1); },
                "Timed out waiting for data in the D2H socket",
                p);
            if (!std::equal(page.begin(), page.end(), patterns.begin() + ((p % kNumPatterns) * page_size_words))) {
                num_bad_pages++;
                first_bad_page = first_bad_page.value_or(p);
            }
        }
    } catch (...) {
        read_error = std::current_exception();
    }
    // A failed read leaves the writer waiting for space, which it gives up on after kStallTimeout.
    write_thread.join();
    if (write_error || read_error) {
        // The loopback kernel still waits for pages that will never come, and teardown waits for the kernel. An
        // operation timeout makes closing the device fail instead of hang; a shorter one already set is kept. It
        // belongs to the MetalEnv, so it stays set for the rest of the process.
        const auto current_timeout = experimental::GetOperationTimeout(*mesh_device);
        if (current_timeout.count() == 0 || current_timeout > kStallTimeout) {
            experimental::SetOperationTimeout(*mesh_device, kStallTimeout);
        }
        std::rethrow_exception(write_error ? write_error : read_error);
    }
    input_socket.barrier(10000);
    output_socket.barrier(10000);

    const double us_per_page = std::chrono::duration<double, std::micro>(write_time).count() / num_pages;
    log_info(
        tt::LogTest,
        "H2D HOST_PUSH loopback: {} pages of {} B, {:.2f} us per page, {:.2f} GB/s",
        num_pages,
        page_size,
        us_per_page,
        page_size / us_per_page / 1e3);
    EXPECT_EQ(num_bad_pages, 0u) << "first bad page: " << first_bad_page.value_or(0);
}

void test_hd_socket_multithreaded_loopback(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    std::size_t socket_fifo_size,
    std::size_t page_size,
    std::size_t data_size,
    H2DMode h2d_mode,
    uint32_t num_iterations = 10,
    const MeshCoreCoord& socket_core = {MeshCoordinate(0, 0), CoreCoord(0, 0)}) {
    auto input_socket = H2DSocket(mesh_device, socket_core, BufferType::L1, socket_fifo_size, h2d_mode);
    auto output_socket = D2HSocket(mesh_device, socket_core, socket_fifo_size);

    TT_FATAL(data_size % page_size == 0, "Data size must be a multiple of page size");

    auto send_program = CreateProgram(*mesh_device);
    const std::shared_ptr<MeshBuffer> scratch_buffer = add_loopback_kernel(
        send_program,
        mesh_device,
        socket_core.core_coord,
        input_socket,
        output_socket,
        page_size,
        data_size,
        num_iterations,
        h2d_mode);

    uint32_t num_txns = data_size / page_size;
    std::vector<uint32_t> src_vec(data_size * num_iterations / sizeof(uint32_t));
    std::vector<uint32_t> dst_vec(data_size * num_iterations / sizeof(uint32_t));
    std::iota(src_vec.begin(), src_vec.end(), 0);

    auto mesh_workload = MeshWorkload();
    MeshCoordinateRange devices = MeshCoordinateRange(socket_core.device_coord);
    mesh_workload.add_program(devices, std::move(send_program));

    // Launch Loopback Kernel on device (copies data from H2D to D2H socket).
    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload, false);

    // Set Required Page Size for Socket.
    input_socket.set_page_size(page_size);
    output_socket.set_page_size(page_size);

    const uint32_t page_size_words = page_size / sizeof(uint32_t);
    const uint32_t data_size_words = data_size / sizeof(uint32_t);
    const uint32_t total_pages = num_iterations * num_txns;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);

    auto retry_until_deadline =
        [deadline](auto&& operation, const char* timeout_message, uint32_t completed_pages, uint32_t total_pages) {
            while (!operation()) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    throw std::runtime_error(
                        std::string(timeout_message) + " after " + std::to_string(completed_pages) + "/" +
                        std::to_string(total_pages) + " pages completed");
                }
                std::this_thread::yield();
            }
        };

    std::exception_ptr write_error;
    std::exception_ptr read_error;

    // Socket read/write are done on different threads, with each socket confined to one host thread.
    std::thread write_thread([&]() {
        try {
            for (uint32_t i = 0; i < num_iterations; i++) {
                for (uint32_t j = 0; j < num_txns; j++) {
                    retry_until_deadline(
                        [&]() {
                            return experimental::detail::try_write(
                                input_socket,
                                src_vec.data() + (i * data_size_words) + (j * page_size_words),
                                /*num_pages=*/1);
                        },
                        "Timed out waiting for space in the H2D socket",
                        i * num_txns + j,
                        total_pages);
                }
            }
        } catch (...) {
            write_error = std::current_exception();
        }
    });

    std::thread read_thread([&]() {
        try {
            for (uint32_t i = 0; i < num_iterations; i++) {
                for (uint32_t j = 0; j < num_txns; j++) {
                    retry_until_deadline(
                        [&]() {
                            return experimental::detail::try_read(
                                output_socket,
                                dst_vec.data() + (i * data_size_words) + (j * page_size_words),
                                /*num_pages=*/1);
                        },
                        "Timed out waiting for data in the D2H socket",
                        i * num_txns + j,
                        total_pages);
                }
            }
        } catch (...) {
            read_error = std::current_exception();
        }
    });

    write_thread.join();
    read_thread.join();

    if (write_error) {
        std::rethrow_exception(write_error);
    }
    if (read_error) {
        std::rethrow_exception(read_error);
    }

    input_socket.barrier(10000);
    output_socket.barrier(10000);
    EXPECT_EQ(src_vec, dst_vec);
}

// Sends pages to a loopback socket on each of `socket_cores` through try_stage / publish_staged, publishing every
// socket's pages from a pass together. Each page is passed by its own pointer, and consecutive pages are not adjacent
// in memory. Checks that a staged page does not reach its receiver before it is published, that a call into an empty
// FIFO stages as many pages as the FIFO holds, and that every socket's pages come back in order.
void test_hd_socket_staged_loopback(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
    std::size_t socket_fifo_size,
    std::size_t page_size,
    std::size_t data_size,
    H2DMode h2d_mode,
    uint32_t num_iterations,
    const MeshCoordinate& device_coord,
    const std::vector<CoreCoord>& socket_cores) {
    // Not a power of two, so runs of staged pages straddle the FIFO's wrap at varying points.
    constexpr uint32_t kPagesPerStage = 5;
    TT_FATAL(data_size % page_size == 0, "Data size must be a multiple of page size");
    const uint32_t total_pages = data_size / page_size * num_iterations;
    const uint32_t fifo_pages = socket_fifo_size / page_size;
    const std::size_t page_words = page_size / sizeof(uint32_t);

    struct Loopback {
        std::unique_ptr<H2DSocket> input;
        std::unique_ptr<D2HSocket> output;
        std::shared_ptr<MeshBuffer> scratch_buffer;
        // Page p is at pages[p]; `src` holds the pages last to first.
        std::vector<uint32_t> src;
        std::vector<const uint8_t*> pages;
        std::vector<uint32_t> expected;
        std::vector<uint32_t> dst;
        uint32_t num_staged = 0;
        uint32_t num_received = 0;
    };
    std::vector<Loopback> loopbacks(socket_cores.size());
    auto program = CreateProgram(*mesh_device);
    for (std::size_t s = 0; s < socket_cores.size(); ++s) {
        Loopback& loopback = loopbacks[s];
        const MeshCoreCoord socket_core(device_coord, socket_cores[s]);
        loopback.input =
            std::make_unique<H2DSocket>(mesh_device, socket_core, BufferType::L1, socket_fifo_size, h2d_mode);
        loopback.output = std::make_unique<D2HSocket>(mesh_device, socket_core, socket_fifo_size);
        loopback.input->set_page_size(page_size);
        loopback.output->set_page_size(page_size);
        loopback.scratch_buffer = add_loopback_kernel(
            program,
            mesh_device,
            socket_cores[s],
            *loopback.input,
            *loopback.output,
            page_size,
            data_size,
            num_iterations,
            h2d_mode);

        loopback.src.resize(total_pages * page_words);
        std::iota(loopback.src.begin(), loopback.src.end(), static_cast<uint32_t>(s * loopback.src.size()));
        for (uint32_t p = 0; p < total_pages; ++p) {
            const uint32_t* page = loopback.src.data() + (total_pages - 1 - p) * page_words;
            loopback.pages.push_back(reinterpret_cast<const uint8_t*>(page));
            loopback.expected.insert(loopback.expected.end(), page, page + page_words);
        }
        loopback.dst.resize(loopback.src.size());
    }
    auto mesh_workload = MeshWorkload();
    mesh_workload.add_program(MeshCoordinateRange(device_coord), std::move(program));
    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload, false);

    // The receiver would copy a page back as soon as it saw it counted; a staged page it can read is one that went
    // out unpublished.
    Loopback& first = loopbacks.front();
    first.num_staged = experimental::detail::try_stage(
        *first.input, ttsl::Span<const uint8_t* const>(first.pages.data(), kPagesPerStage));
    EXPECT_EQ(first.num_staged, std::min(kPagesPerStage, fifo_pages));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (experimental::detail::try_read(*first.output, first.dst.data(), 1)) {
        ADD_FAILURE() << "A staged page reached its receiver before publish_staged";
        first.num_received = 1;
    }
    std::vector<H2DSocket*> staged_sockets{first.input.get()};

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!std::ranges::all_of(
        loopbacks, [&](const Loopback& loopback) { return loopback.num_received == total_pages; })) {
        experimental::detail::publish_staged(staged_sockets);
        staged_sockets.clear();
        ASSERT_TRUE(std::chrono::steady_clock::now() < deadline) << "Timed out waiting for staged pages to loop back";
        for (Loopback& loopback : loopbacks) {
            while (loopback.num_received < loopback.num_staged &&
                   experimental::detail::try_read(
                       *loopback.output, loopback.dst.data() + loopback.num_received * page_words, 1)) {
                ++loopback.num_received;
            }
            const uint32_t num_pages = std::min(kPagesPerStage, total_pages - loopback.num_staged);
            if (num_pages == 0) {
                continue;
            }
            const uint32_t num_staged = experimental::detail::try_stage(
                *loopback.input,
                ttsl::Span<const uint8_t* const>(loopback.pages.data() + loopback.num_staged, num_pages));
            EXPECT_LE(num_staged, num_pages);
            if (num_staged > 0) {
                loopback.num_staged += num_staged;
                staged_sockets.push_back(loopback.input.get());
            }
        }
    }

    for (Loopback& loopback : loopbacks) {
        loopback.input->barrier(10000);
        loopback.output->barrier(10000);
        EXPECT_EQ(loopback.dst, loopback.expected);
    }
}

bool is_device_coord_mmio_mapped(
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device, const MeshCoordinate& device_coord) {
    const auto& cluster = MetalContext::instance().get_cluster();
    auto device_id = internal::get_device(*mesh_device, device_coord)->id();
    return cluster.get_associated_mmio_device(device_id) == device_id;
}

using HDSocketFixture = MeshDevice1x2Fixture;
TEST_F(HDSocketFixture, H2DSocket) {
    // Skip if mapping to NOC isn't supported on this system
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    for (auto h2d_mode : {H2DMode::HOST_PUSH, H2DMode::DEVICE_PULL}) {
        for (const auto& recv_coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!is_device_coord_mmio_mapped(mesh_device_, recv_coord)) {
                continue;
            }
            // No wrap
            test_h2d_socket(mesh_device_, 1024, 64, 1024, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(0, 0)));
            // Even wrap
            test_h2d_socket(mesh_device_, 1024, 64, 32768, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(1, 1)));
            // Uneven wrap
            test_h2d_socket(mesh_device_, 4096, 1088, 78336, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(0, 1)));
            // Uneven wrap with multiple pages on host allocated.
            // On most hosts, page size is 4K, so this should lead to 5 pages being allocated on the host.
            test_h2d_socket(
                mesh_device_, 16512, 1088, 156672, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(0, 1)));
        }
    }
}

// Idle Ethernet cores run kernels only under slow dispatch.
class IdleEthernetHDSocketTest : public SlowDispatchMeshDeviceFixture {
protected:
    IdleEthernetHDSocketTest() :
        SlowDispatchMeshDeviceFixture(Config{.mesh_shape = MeshShape{1, 2}, .arch = tt::ARCH::BLACKHOLE}) {}
};

TEST_F(IdleEthernetHDSocketTest, Loopback) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    bool ran = false;
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        if (!is_device_coord_mmio_mapped(mesh_device_, coord)) {
            continue;
        }
        const auto eth_cores = experimental::Device::get_available_idle_ethernet_cores(*mesh_device_, coord);
        if (eth_cores.empty()) {
            continue;
        }
        const MeshCoreCoord socket_core(coord, eth_cores.front(), CoreType::ETH);
        // Plain, then wrapping with large pages.
        test_hd_socket_loopback(mesh_device_, 1024, 64, 1024, H2DMode::HOST_PUSH, 50, socket_core);
        test_hd_socket_loopback(mesh_device_, 4096, 1088, 78336, H2DMode::HOST_PUSH, 10, socket_core);
        ran = true;
    }
    if (!ran) {
        GTEST_SKIP() << "No MMIO device has an idle Ethernet core";
    }
}

// A descriptor file carries its endpoint's core type to the connector.
TEST(HDSocketDescriptorTest, CarriesCoreType) {
    const auto path = std::filesystem::temp_directory_path() / fmt::format("tt_hd_desc_{}.bin", ::getpid());
    for (const CoreType core_type : {CoreType::WORKER, CoreType::ETH}) {
        HDSocketDescriptor desc;
        desc.socket_type = "h2d";
        desc.core_y = 3;
        desc.core_type = core_type;
        desc.write_to_file(path.string());
        const HDSocketDescriptor read = HDSocketDescriptor::read_from_file(path.string());
        EXPECT_EQ(read.core_type, core_type);
        EXPECT_EQ(read.core_y, desc.core_y);
    }
    std::filesystem::remove(path);
}

TEST_F(HDSocketFixture, H2DSocketExternalL1) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    for (auto h2d_mode : {H2DMode::HOST_PUSH, H2DMode::DEVICE_PULL}) {
        for (const auto& recv_coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!is_device_coord_mmio_mapped(mesh_device_, recv_coord)) {
                continue;
            }
            test_h2d_socket_external_l1(
                mesh_device_, 1024, 64, 1024, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(0, 0)));
            test_h2d_socket_external_l1(
                mesh_device_, 1024, 64, 32768, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(1, 1)));
            test_h2d_socket_external_l1(
                mesh_device_, 4096, 1088, 78336, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(0, 1)));
            test_h2d_socket_external_l1(
                mesh_device_, 16512, 1088, 156672, h2d_mode, 50, MeshCoreCoord(recv_coord, CoreCoord(0, 1)));
            // Past an L1-aligned offset the FIFO starts after padding to the next PCIe boundary.
            test_h2d_socket_external_l1(
                mesh_device_,
                1024,
                64,
                32768,
                h2d_mode,
                50,
                MeshCoreCoord(recv_coord, CoreCoord(1, 0)),
                MetalContext::instance().hal().get_alignment(HalMemType::L1));
        }
    }
}

// Every chip's H2D and D2H sockets in one L1 buffer, as a data-parallel caller lays them out: the D2H config
// buffer at offset 0 and the H2D region after it, at the buffer's address on each chip. All sockets live at
// once.
TEST_F(HDSocketFixture, HostSocketsShareL1Buffer) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    const uint32_t fifo_size = 1024;
    const CoreCoord core(0, 0);
    const uint32_t h2d_offset =
        D2HSocket::required_config_buffer_size(MetalContext::instance().hal().get_alignment(HalMemType::L1));
    for (auto h2d_mode : {H2DMode::HOST_PUSH, H2DMode::DEVICE_PULL}) {
        const auto buffer = reserve_l1(
            mesh_device_, core, h2d_offset + H2DSocket::required_l1_size(*mesh_device_, fifo_size, h2d_mode));
        std::vector<MeshCoreCoord> socket_cores;
        std::vector<std::unique_ptr<D2HSocket>> output_sockets;
        std::vector<std::unique_ptr<H2DSocket>> input_sockets;
        for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!is_device_coord_mmio_mapped(mesh_device_, coord)) {
                continue;
            }
            const MeshCoreCoord socket_core(coord, core);
            socket_cores.push_back(socket_core);
            output_sockets.push_back(std::make_unique<D2HSocket>(*mesh_device_, socket_core, fifo_size, *buffer));
            input_sockets.push_back(
                std::make_unique<H2DSocket>(*mesh_device_, socket_core, fifo_size, *buffer, h2d_offset, h2d_mode));
            EXPECT_EQ(output_sockets.back()->get_config_buffer_address(), buffer->address());
            EXPECT_EQ(input_sockets.back()->get_config_buffer_address(), buffer->address() + h2d_offset);
        }
        for (size_t i = 0; i < socket_cores.size(); ++i) {
            drive_hd_socket_loopback(
                mesh_device_, *input_sockets[i], *output_sockets[i], 64, 1024, 10, socket_cores[i]);
        }
    }
}

namespace {

// At namespace scope: GCC 12 rejects a function-local constant in a lambda's default argument.
constexpr uint32_t kExternalL1FifoSize = 4096;

// An L1 or DRAM buffer of size bytes on every device, interleaved: the kinds of buffer no host socket may sit in.
std::shared_ptr<MeshBuffer> reserve_interleaved(
    const std::shared_ptr<MeshDevice>& mesh_device, BufferType buffer_type, uint32_t size) {
    const DeviceLocalBufferConfig local_config{.page_size = size, .buffer_type = buffer_type, .bottom_up = false};
    return MeshBuffer::create(ReplicatedBufferConfig{.size = size}, local_config, mesh_device.get());
}

}  // namespace

TEST_F(HDSocketFixture, H2DSocketExternalL1RejectsInvalidBuffers) {
    const MeshCoreCoord recv_core(MeshCoordinate(0, 0), CoreCoord(0, 0));
    const uint32_t l1_alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
    const uint32_t size = H2DSocket::required_l1_size(*mesh_device_, kExternalL1FifoSize, H2DMode::HOST_PUSH);
    const auto good = reserve_l1(mesh_device_, recv_core.core_coord, size);
    auto make = [&](const MeshBuffer& buffer, uint32_t l1_offset = 0, uint32_t fifo_size = kExternalL1FifoSize) {
        return H2DSocket(*mesh_device_, recv_core, fifo_size, buffer, l1_offset, H2DMode::HOST_PUSH);
    };
    // A zero or unaligned FIFO breaks the ring arithmetic.
    EXPECT_ANY_THROW(make(*good, 0, /*fifo_size=*/0));
    EXPECT_ANY_THROW(make(*good, 0, kExternalL1FifoSize + 1));
    // A FIFO whose region would wrap past 32 bits to a size the buffer holds.
    const uint32_t pcie_alignment = MetalContext::instance().hal().get_alignment(HalMemType::HOST);
    const uint32_t wrapping_fifo_size = std::numeric_limits<uint32_t>::max() / pcie_alignment * pcie_alignment;
    EXPECT_ANY_THROW((void)H2DSocket::required_l1_size(*mesh_device_, wrapping_fifo_size, H2DMode::HOST_PUSH));
    EXPECT_ANY_THROW(make(*good, 0, wrapping_fifo_size));
    // Too small for the config buffer and the FIFO, by its size or by the offset.
    EXPECT_ANY_THROW(make(*reserve_l1(mesh_device_, recv_core.core_coord, size - l1_alignment)));
    EXPECT_ANY_THROW(make(*good, l1_alignment));
    // An unaligned offset would misalign the config buffer.
    EXPECT_ANY_THROW(make(*reserve_l1(mesh_device_, recv_core.core_coord, size + l1_alignment), l1_alignment / 2));
    // No shard on the receiver core.
    EXPECT_ANY_THROW(make(*reserve_l1(mesh_device_, CoreCoord(1, 1), size)));
    // Not a sharded L1 buffer.
    EXPECT_ANY_THROW(make(*reserve_interleaved(mesh_device_, BufferType::DRAM, size)));
    EXPECT_ANY_THROW(make(*reserve_interleaved(mesh_device_, BufferType::L1, size)));
}

TEST_F(HDSocketFixture, D2HSocketExternalL1RejectsInvalidBuffers) {
    const MeshCoreCoord sender_core(MeshCoordinate(0, 0), CoreCoord(0, 0));
    const uint32_t l1_alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
    const uint32_t size = D2HSocket::required_config_buffer_size(l1_alignment);
    const auto good = reserve_l1(mesh_device_, sender_core.core_coord, size);
    auto make = [&](const MeshBuffer& buffer, uint32_t l1_offset = 0) {
        return D2HSocket(
            *mesh_device_, sender_core, kExternalL1FifoSize, buffer, l1_offset, D2HSocket::ProcessScope::InProcess);
    };
    EXPECT_ANY_THROW(make(*reserve_l1(mesh_device_, sender_core.core_coord, size - l1_alignment)));
    EXPECT_ANY_THROW(make(*good, l1_alignment));
    EXPECT_ANY_THROW(make(*reserve_l1(mesh_device_, sender_core.core_coord, size + l1_alignment), l1_alignment / 2));
    EXPECT_ANY_THROW(make(*reserve_l1(mesh_device_, CoreCoord(1, 1), size)));
    EXPECT_ANY_THROW(make(*reserve_interleaved(mesh_device_, BufferType::DRAM, size)));
    EXPECT_ANY_THROW(make(*reserve_interleaved(mesh_device_, BufferType::L1, size)));
}

TEST_F(HDSocketFixture, H2DSocketExternalL1RejectsServiceCore) {
    const auto& cluster = MetalContext::instance().get_cluster();
    if (cluster.get_target_device_type() != tt::TargetDevice::Silicon ||
        (!cluster.is_ubb_galaxy() && cluster.arch() != tt::ARCH::BLACKHOLE)) {
        GTEST_SKIP() << "Service cores need Blackhole or UBB Galaxy silicon";
    }
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const MeshCoordinate coord(0, 0);
    IDevice* device = internal::get_device(*mesh_device_, coord);
    auto& svc = mesh_device_->impl().metal_context().get_service_core_manager();
    const CoreCoord service_core = svc.get_claimable_cores(device).front();
    svc.claim(device, {service_core});
    {
        // The worker allocator has no bank on a service core, so a buffer there sits at an address the service-core
        // allocator hands out, as the allocating constructors place theirs. Only the claim can refuse it.
        const uint32_t size = H2DSocket::required_l1_size(*mesh_device_, kExternalL1FifoSize, H2DMode::HOST_PUSH);
        const DeviceLocalBufferConfig local_config{
            .page_size = size,
            .buffer_type = BufferType::L1,
            .sharding_args = BufferShardingArgs(
                ShardSpecBuffer(CoreRangeSet(service_core), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1}),
                TensorMemoryLayout::HEIGHT_SHARDED),
            .bottom_up = false,
        };
        const auto buffer = MeshBuffer::create(
            ReplicatedBufferConfig{.size = size},
            local_config,
            mesh_device_.get(),
            svc.allocate_l1(device, service_core, size));
        EXPECT_THAT(
            [&] { H2DSocket(*mesh_device_, MeshCoreCoord(coord, service_core), kExternalL1FifoSize, *buffer); },
            ThrowsMessage<std::runtime_error>(HasSubstr("is a claimed service core")));
    }
    svc.release(device, {service_core});
}

using H2DSocketStatsFixture = MeshDevice1x1Fixture;
TEST_F(H2DSocketStatsFixture, H2DSocketHostTransferStats) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    const MeshCoordinate recv_coord(0, 0);
    if (!is_device_coord_mmio_mapped(mesh_device_, recv_coord)) {
        GTEST_SKIP() << "Device at (0, 0) is not MMIO mapped";
    }
    constexpr std::size_t page_size = 64;
    constexpr std::size_t data_size = 1024;
    constexpr uint32_t num_iterations = 4;

    for (auto h2d_mode : {H2DMode::HOST_PUSH, H2DMode::DEVICE_PULL}) {
        tt::tt_metal::test::HostTransferStatsScope transfer_stats(mesh_device_->impl().get_context_id());
        test_h2d_socket(
            mesh_device_,
            1024,
            page_size,
            data_size,
            h2d_mode,
            num_iterations,
            MeshCoreCoord(recv_coord, CoreCoord(0, 0)));

        const auto pushed = transfer_stats.totals(HostTransferCategory::SocketPush);
        const auto staged = transfer_stats.totals(HostTransferCategory::SocketPull);
        const auto& recorded = h2d_mode == H2DMode::HOST_PUSH ? pushed : staged;
        const auto& unused = h2d_mode == H2DMode::HOST_PUSH ? staged : pushed;
        EXPECT_EQ(recorded.bytes, data_size * num_iterations);
        EXPECT_EQ(recorded.transfers, data_size / page_size * num_iterations);
        EXPECT_EQ(unused.transfers, 0u);
        if (h2d_mode == H2DMode::HOST_PUSH) {
            EXPECT_GT(pushed.busy, HostTransferStats::Clock::duration::zero());
        } else {
            // The device pulls staged pages on its own schedule, so there is no host-side time to report.
            EXPECT_EQ(staged.busy, HostTransferStats::Clock::duration::zero());
        }
    }
}

TEST_F(HDSocketFixture, D2HSocket) {
    // Skip if mapping to NOC isn't supported on this system
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    for (const auto& sender_coord : MeshCoordinateRange(mesh_device_->shape())) {
        if (!is_device_coord_mmio_mapped(mesh_device_, sender_coord)) {
            continue;
        }
        // No wrap
        test_d2h_socket(mesh_device_, 1024, 64, 1024, MeshCoreCoord(sender_coord, CoreCoord(0, 0)));
        // Even wrap
        test_d2h_socket(mesh_device_, 1024, 64, 32768, MeshCoreCoord(sender_coord, CoreCoord(1, 1)));
        // Uneven wrap
        test_d2h_socket(mesh_device_, 4096, 1088, 78336, MeshCoreCoord(sender_coord, CoreCoord(0, 1)));
        // Uneven wrap with multiple pages on host allocated.
        // On most hosts, page size is 4K, so this should lead to 5 pages being allocated on the host.
        test_d2h_socket(mesh_device_, 16512, 1088, 156672, MeshCoreCoord(sender_coord, CoreCoord(0, 1)));
        // Multi-page read whose span straddles the FIFO wrap boundary, exercising the head/tail split.
        test_d2h_socket(mesh_device_, 4096, 1088, 79424, MeshCoreCoord(sender_coord, CoreCoord(0, 1)), 2);
        // Drain a wrapping stream via discard_pending_pages() instead of reading. 4 pages
        // through a 3-page FIFO forces one wrap; the discard path must credit the wrap gap
        // or the closing barrier never reconciles with the device.
        test_d2h_socket(
            mesh_device_, 4096, 1088, 4352, MeshCoreCoord(sender_coord, CoreCoord(0, 1)), 1, D2HConsumeMode::Discard);
    }
}

TEST_F(HDSocketFixture, H2DSocketLoopback) {
    // Skip if mapping to NOC isn't supported on this system
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    for (auto h2d_mode : {H2DMode::DEVICE_PULL, H2DMode::HOST_PUSH}) {
        for (const auto& socket_coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!is_device_coord_mmio_mapped(mesh_device_, socket_coord)) {
                continue;
            }
            // No wrap
            test_hd_socket_loopback(
                mesh_device_, 1024, 64, 1024, h2d_mode, 50, MeshCoreCoord(socket_coord, CoreCoord(0, 0)));
            // Even wrap
            test_hd_socket_loopback(
                mesh_device_, 1024, 64, 32768, h2d_mode, 50, MeshCoreCoord(socket_coord, CoreCoord(1, 1)));
            // Uneven wrap
            test_hd_socket_loopback(
                mesh_device_, 4096, 1088, 78336, h2d_mode, 50, MeshCoreCoord(socket_coord, CoreCoord(0, 1)));
            // Uneven wrap with multiple pages on host allocated.
            // On most hosts, page size is 4K, so this should lead to 5 pages being allocated on the host.
            test_hd_socket_loopback(
                mesh_device_, 16512, 1088, 156672, h2d_mode, 50, MeshCoreCoord(socket_coord, CoreCoord(0, 1)));
            // Uneven wrap with pages larger than one NOC burst (8 KiB on Wormhole, 16 KiB on Blackhole), which the
            // kernel moves in several bursts and a shorter last one.
            test_hd_socket_loopback(
                mesh_device_, 65536, 19456, 155648, h2d_mode, 50, MeshCoreCoord(socket_coord, CoreCoord(1, 0)));
        }
    }
}

// Blackhole writes HOST_PUSH pages through a posted window, so nothing but the NOC VC orders a page against
// the bytes_sent update that publishes it.
TEST_F(H2DSocketStatsFixture, H2DSocketHostPushOrderingStress) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    if (mesh_device_->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Only Blackhole writes HOST_PUSH pages through a posted window";
    }
    const MeshCoreCoord socket_core(MeshCoordinate(0, 0), CoreCoord(0, 0));
    // A tt-blaze grammar mask page and a token page.
    test_h2d_host_push_ordering_stress(mesh_device_, 4 * 19456, 19456, 100000, socket_core);
    test_h2d_host_push_ordering_stress(mesh_device_, 16 * 384, 384, 100000, socket_core);
}

// DEVICE_PULL keeps its FIFO in host memory and writes only bytes_sent into the receiver's L1, so a FIFO larger than a
// 2 MiB TLB window still leaves the socket a window of its own.
TEST_F(H2DSocketStatsFixture, H2DSocketDevicePullLargeFifoWritesThroughWindow) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    if (mesh_device_->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Only Blackhole gives an H2D socket a window of its own";
    }
    const MeshCoreCoord recv_core(MeshCoordinate(0, 0), CoreCoord(0, 0));
    constexpr uint32_t fifo_size = 4 * 1024 * 1024;
    auto input_socket = H2DSocket(mesh_device_, recv_core, BufferType::L1, fifo_size, H2DMode::DEVICE_PULL);
    EXPECT_TRUE(experimental::detail::writes_through_window(input_socket));
    // 30 x 144 pages of 1088 B wrap the FIFO once, which holds no whole number of them.
    drive_h2d_socket(mesh_device_, input_socket, 1088, 144 * 1088, 30, recv_core);
}

TEST_F(HDSocketFixture, H2DSocketLoopbackMultiThreadedStress) {
    // Skip if mapping to NOC isn't supported on this system
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    for (auto h2d_mode : {H2DMode::DEVICE_PULL, H2DMode::HOST_PUSH}) {
        for (const auto& socket_coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!is_device_coord_mmio_mapped(mesh_device_, socket_coord)) {
                continue;
            }
            // No wrap
            test_hd_socket_multithreaded_loopback(
                mesh_device_, 1024, 64, 1024, h2d_mode, 100, MeshCoreCoord(socket_coord, CoreCoord(0, 0)));
            // Even wrap
            test_hd_socket_multithreaded_loopback(
                mesh_device_, 1024, 64, 32768, h2d_mode, 100, MeshCoreCoord(socket_coord, CoreCoord(1, 1)));
            // Uneven wrap
            test_hd_socket_multithreaded_loopback(
                mesh_device_, 4096, 1088, 78336, h2d_mode, 100, MeshCoreCoord(socket_coord, CoreCoord(0, 1)));
            // Uneven wrap with multiple pages on host allocated.
            // On most hosts, page size is 4K, so this should lead to 5 pages being allocated on the host.
            test_hd_socket_multithreaded_loopback(
                mesh_device_, 16512, 1088, 156672, h2d_mode, 100, MeshCoreCoord(socket_coord, CoreCoord(0, 1)));
        }
    }
}

TEST_F(HDSocketFixture, H2DSocketStagedLoopback) {
    // Skip if mapping to NOC isn't supported on this system
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    const std::vector<CoreCoord> socket_cores = {CoreCoord(0, 0), CoreCoord(1, 1)};
    for (auto h2d_mode : {H2DMode::DEVICE_PULL, H2DMode::HOST_PUSH}) {
        for (const auto& socket_coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!is_device_coord_mmio_mapped(mesh_device_, socket_coord)) {
                continue;
            }
            // 16-page FIFO: runs of staged pages split at the wrap.
            test_hd_socket_staged_loopback(mesh_device_, 1024, 64, 32768, h2d_mode, 4, socket_coord, socket_cores);
            // 3-page FIFO that the page size does not divide: a stage asks for more pages than fit.
            test_hd_socket_staged_loopback(mesh_device_, 4096, 1088, 78336, h2d_mode, 4, socket_coord, socket_cores);
        }
    }
}

// L2CPU socket support: the DRAM bank table, the L2CPU static-TLB registration, and
// the L2CPU constructors' argument validation. These do not complete construction of
// an L2CPU socket, which would write to LIM; a partial-line write to LIM whose ECC has
// not been initialised can fault, and initialising it requires running code on the
// L2CPU itself. A single device is sufficient throughout.
using L2CpuSocketFixture = MeshDevice1x1Fixture;

namespace {

// TRANSLATED NOC coords of the unharvested L2CPU tiles on this device, or
// empty when the architecture has none.
std::vector<tt::umd::CoreCoord> get_l2cpu_cores(ChipId device_id) {
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(device_id);
    return soc_desc.get_cores(tt::CoreType::L2CPU, tt::CoordSystem::TRANSLATED);
}

bool is_blackhole() { return MetalContext::instance().hal().get_arch() == tt::ARCH::BLACKHOLE; }

}  // namespace

// Assert the bank table against the same allocator and soc-descriptor sources that
// RiscFirmwareInitializer programs BRISC from.
TEST_F(L2CpuSocketFixture, DramBankTableMatchesAllocatorAndSocDescriptor) {
    auto* device = internal::get_device(*mesh_device_, MeshCoordinate(0, 0));
    const ChipId device_id = device->id();

    const auto table = internal::get_dram_bank_table(device_id);

    const auto& allocator = *device->allocator();
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(device_id);
    const uint32_t num_banks = allocator.get_num_banks(BufferType::DRAM);

    ASSERT_EQ(table.size(), num_banks) << "one entry per logical DRAM bank";

    for (uint32_t bank_id = 0; bank_id < num_banks; ++bank_id) {
        const auto& entry = table[bank_id];
        EXPECT_EQ(entry.bank_id, bank_id) << "table must be indexed by bank_id";
        EXPECT_EQ(
            entry.base_addr,
            static_cast<uint64_t>(static_cast<int64_t>(allocator.get_bank_offset(BufferType::DRAM, bank_id))))
            << "bank " << bank_id << " base_addr must equal the allocator's bank offset";
        EXPECT_EQ(entry.bank_size, soc_desc.dram_view_size) << "bank " << bank_id;

        // On virtualized-DRAM architectures the table reports the TRANSLATED coord
        // verbatim, so it must equal the soc descriptor's DRAM view exactly. Other
        // architectures route through hal.noc_coordinate().
        const CoreCoord preferred =
            soc_desc.get_preferred_worker_core_for_dram_view(static_cast<int>(bank_id), /*noc=*/0);
        if (is_blackhole()) {
            EXPECT_EQ(entry.noc_x, static_cast<uint32_t>(preferred.x))
                << "bank " << bank_id << " noc_x: table says " << entry.noc_x << ", DRAM view is at " << preferred.x;
            EXPECT_EQ(entry.noc_y, static_cast<uint32_t>(preferred.y))
                << "bank " << bank_id << " noc_y: table says " << entry.noc_y << ", DRAM view is at " << preferred.y;
        }
    }
}

// H2D/D2H socket setup maps an L2CPU tile with a window anchored at the LIM base. Every tile must
// be mappable that way, and the window must cover the LIM aperture the sockets address through it.
TEST_F(L2CpuSocketFixture, L2CpuIoWindowsAnchoredAtLimBase) {
    if (!is_blackhole()) {
        GTEST_SKIP() << "L2CPU tiles only exist on Blackhole";
    }
    auto* device = internal::get_device(*mesh_device_, MeshCoordinate(0, 0));
    const ChipId device_id = device->id();

    const auto l2cpu_cores = get_l2cpu_cores(device_id);
    if (l2cpu_cores.empty()) {
        GTEST_SKIP() << "No unharvested L2CPU tiles on this device";
    }

    // Spelled out here rather than taken from ll_api so the test checks the aperture the sockets
    // are built around, not just that it agrees with itself.
    constexpr uint64_t kL2CpuLimBase = 0x08000000ULL;
    constexpr uint64_t kL2CpuLimSize = 2ULL * 1024 * 1024;
    auto& cluster = MetalContext::instance().get_cluster();

    for (const auto& core : l2cpu_cores) {
        std::unique_ptr<tt::umd::IoWindow> window =
            cluster.get_driver()->create_io_window(device_id, core, kL2CpuLimBase, {.size = kL2CpuLimSize});
        ASSERT_NE(window, nullptr) << "L2CPU (" << core.x << ", " << core.y
                                   << ") cannot be mapped; H2D/D2H socket setup would throw";
        EXPECT_EQ(window->get_target_config().addr, kL2CpuLimBase)
            << "L2CPU (" << core.x << ", " << core.y << ") window must be anchored at the LIM base";
        // The config buffer and (in HOST_PUSH) the data FIFO are addressed through this window, so
        // the whole LIM aperture has to be reachable from the anchor.
        EXPECT_GE(window->get_size(), kL2CpuLimSize);
    }
}

// The L2CPU constructors take caller-reserved LIM addresses, so argument validation is
// the only guard against a mis-placed socket. All of these throw before any pinned
// memory is allocated or any LIM byte is written.
TEST_F(L2CpuSocketFixture, L2CpuSocketRejectsInvalidLimAddresses) {
    if (!is_blackhole()) {
        GTEST_SKIP() << "L2CPU sockets are Blackhole-only";
    }
    const auto l2cpu_cores = get_l2cpu_cores(internal::get_device(*mesh_device_, MeshCoordinate(0, 0))->id());
    if (l2cpu_cores.empty()) {
        GTEST_SKIP() << "No unharvested L2CPU tiles on this device";
    }

    const MeshCoreCoord l2cpu(MeshCoordinate(0, 0), CoreCoord(l2cpu_cores.front().x, l2cpu_cores.front().y));
    const uint32_t pcie_alignment = MetalContext::instance().hal().get_alignment(HalMemType::HOST);
    constexpr uint32_t kLimBase = 0x08000000;
    constexpr uint32_t kFifoSize = 4096;
    const uint32_t config_addr = kLimBase;
    const uint32_t data_addr = kLimBase + 0x10000;

    // Zero addresses are never valid -- 0 is not in LIM at all.
    EXPECT_ANY_THROW(
        H2DSocket(*mesh_device_, l2cpu, kFifoSize, /*config_buffer_address=*/0, data_addr, H2DMode::HOST_PUSH));
    EXPECT_ANY_THROW(
        H2DSocket(*mesh_device_, l2cpu, kFifoSize, config_addr, /*data_fifo_address=*/0, H2DMode::HOST_PUSH));
    EXPECT_ANY_THROW(D2HSocket(*mesh_device_, l2cpu, kFifoSize, /*config_buffer_address=*/0));

    // Misaligned addresses would corrupt the wire structs.
    EXPECT_ANY_THROW(H2DSocket(*mesh_device_, l2cpu, kFifoSize, config_addr + 1, data_addr, H2DMode::HOST_PUSH));
    EXPECT_ANY_THROW(H2DSocket(*mesh_device_, l2cpu, kFifoSize, config_addr, data_addr + 1, H2DMode::HOST_PUSH));

    // A non-PCIe-aligned or zero FIFO breaks the ring arithmetic.
    EXPECT_ANY_THROW(H2DSocket(*mesh_device_, l2cpu, /*fifo_size=*/0, config_addr, data_addr, H2DMode::HOST_PUSH));
    EXPECT_ANY_THROW(H2DSocket(*mesh_device_, l2cpu, pcie_alignment + 1, config_addr, data_addr, H2DMode::HOST_PUSH));

    // In HOST_PUSH the ring lives in LIM and is reached through the IoWindow,
    // so a ring running past the window end must be rejected at construction.
    EXPECT_ANY_THROW(H2DSocket(
        *mesh_device_,
        l2cpu,
        /*fifo_size=*/0x200000,
        /*config_buffer_address=*/kLimBase + 0x100000,
        kLimBase + 0x180000,
        H2DMode::HOST_PUSH));
    // A ring below the LIM window entirely is also invalid in HOST_PUSH.
    EXPECT_ANY_THROW(
        H2DSocket(*mesh_device_, l2cpu, kFifoSize, config_addr, /*data_fifo_address=*/0x1000, H2DMode::HOST_PUSH));
}

}  // namespace tt::tt_metal::distributed
