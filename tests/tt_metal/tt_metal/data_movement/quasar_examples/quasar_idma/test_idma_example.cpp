// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "device_fixture.hpp"
#include "dm_common.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using namespace tt::test_utils;

namespace unit_tests::dm::quasar_idma {

bool should_skip_test() { return tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) != tt::ARCH::QUASAR; }

constexpr auto kIdmaBasic =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_idma/kernels/idma_basic_example.cpp";
constexpr auto kIdma1DStrided =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_idma/kernels/idma_1d_strided_example.cpp";

// The kernel runs `num_threads` threads; only thread `target_thread` (on DM2 + target_thread) copies, and it writes
// its DM index to `marker_addr`.
void run_kernel(
    distributed::MeshDevice& mesh_device,
    const std::string& kernel_path,
    KernelSpec::CompileTimeArgs compile_time_args,
    uint32_t marker_addr,
    uint32_t num_threads,
    uint32_t target_thread) {
    const KernelSpecName DM_KERNEL{"idma"};
    const NodeCoord node{0, 0};
    std::vector<uint32_t> marker_init = {0xFFFFFFFF};
    slow_dispatch::WriteToL1(mesh_device, node, marker_addr, marker_init);

    KernelSpec dm_kernel_spec{
        .unique_id = DM_KERNEL,
        .source = kernel_path,
        .num_threads = num_threads,
        .compile_time_args = std::move(compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = {"target_thread_id", "marker_addr"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = {DM_KERNEL},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "idma",
        .kernels = {dm_kernel_spec},
        .work_units = {main_wu},
    };
    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DM_KERNEL,
        .runtime_arg_values =
            MakeRuntimeArgsForSingleNode(node, {{"target_thread_id", target_thread}, {"marker_addr", marker_addr}}),
    }};
    program.set_program_run_args(params);

    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range(mesh_device.shape());
    workload.add_program(device_range, std::move(program));
    distributed::MeshCommandQueue& cq = mesh_device.mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, true);
    expect_kernel_ran_on_dm(mesh_device, node, marker_addr, kFirstUserDm + target_thread);
}

// Allocates a pair of same-sized replicated L1 buffers on the mesh for use as IDMA src/dst,
// plus one word for the DM marker.
// Buffers are returned (not just their addresses) so the caller keeps them alive for the
// lifetime of the test; letting the MeshBuffers be destroyed would free the allocation.
struct IdmaSrcDstBuffers {
    std::shared_ptr<distributed::MeshBuffer> src;
    std::shared_ptr<distributed::MeshBuffer> dst;
    std::shared_ptr<distributed::MeshBuffer> marker;
};

IdmaSrcDstBuffers make_idma_src_dst_buffers(distributed::MeshDevice& mesh_device, uint32_t total_bytes) {
    distributed::DeviceLocalBufferConfig local_buffer_config = {
        .page_size = total_bytes, .buffer_type = tt::tt_metal::BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config = {.size = total_bytes};
    distributed::DeviceLocalBufferConfig marker_local_config = {
        .page_size = sizeof(uint32_t), .buffer_type = tt::tt_metal::BufferType::L1};
    distributed::ReplicatedBufferConfig marker_config = {.size = sizeof(uint32_t)};
    return {
        .src = distributed::MeshBuffer::create(buffer_config, local_buffer_config, &mesh_device),
        .dst = distributed::MeshBuffer::create(buffer_config, local_buffer_config, &mesh_device),
        .marker = distributed::MeshBuffer::create(marker_config, marker_local_config, &mesh_device),
    };
}

// Basic: 16 elements * 8 B = 128 B linear copy from src to dst
// `buffers` are allocated on the first call; later calls reuse them, so the kernel's address CTAs do not change.
bool run_idma_basic_test(
    distributed::MeshDevice& mesh_device,
    IdmaSrcDstBuffers& buffers,
    uint32_t num_threads = 1,
    uint32_t target_thread = 0) {
    constexpr CoreCoord core = {0, 0};
    constexpr uint32_t num_elements = 16;
    constexpr uint32_t elem_size = 8;
    constexpr uint32_t total_bytes = num_elements * elem_size;
    constexpr uint32_t num_words = total_bytes / sizeof(uint32_t);

    if (!buffers.src) {
        buffers = make_idma_src_dst_buffers(mesh_device, total_bytes);
    }
    const uint32_t src_base = buffers.src->address();
    const uint32_t dst_base = buffers.dst->address();

    std::vector<uint32_t> src_data(num_words);
    for (uint32_t i = 0; i < num_words; i++) {
        src_data[i] = 0xA0000000 + i;
    }
    slow_dispatch::WriteToL1(mesh_device, core, src_base, src_data);
    // A copy that does nothing leaves this sentinel (not the previous run's copy) in dst.
    std::vector<uint32_t> dst_init(num_words, 0xDEADBEEF);
    slow_dispatch::WriteToL1(mesh_device, core, dst_base, dst_init);

    run_kernel(
        mesh_device,
        kIdmaBasic,
        {{"src_addr", src_base}, {"dst_addr", dst_base}},
        buffers.marker->address(),
        num_threads,
        target_thread);

    std::vector<uint32_t> dst_data;
    slow_dispatch::ReadFromL1(mesh_device, core, dst_base, total_bytes, dst_data);

    bool pass = (dst_data == src_data);
    if (!pass) {
        for (uint32_t i = 0; i < num_words; i++) {
            if (dst_data[i] != src_data[i]) {
                log_error(
                    tt::LogTest,
                    "Basic mismatch word {}: expected 0x{:08x}, got 0x{:08x}",
                    i,
                    src_data[i],
                    dst_data[i]);
            }
        }
    }
    return pass;
}

// 1D strided: 10 elements, src_stride=16 B, dst linear.
// dst[i] = src[i * src_stride] (every other 8 B element from src)
// `buffers` are allocated on the first call; later calls reuse them, so the kernel's address CTAs do not change.
bool run_idma_1d_strided_test(
    distributed::MeshDevice& mesh_device,
    IdmaSrcDstBuffers& buffers,
    uint32_t num_threads = 1,
    uint32_t target_thread = 0) {
    constexpr CoreCoord core = {0, 0};
    constexpr uint32_t num_elements = 10;
    constexpr uint32_t elem_size = 8;
    constexpr uint32_t src_stride = 2 * elem_size;  // 16 B
    constexpr uint32_t total_bytes = num_elements * src_stride;
    if (!buffers.src) {
        buffers = make_idma_src_dst_buffers(mesh_device, total_bytes);
    }
    const uint32_t src_base = buffers.src->address();
    const uint32_t dst_base = buffers.dst->address();

    // src region covers num_elements * src_stride = 160 B = 40 words
    constexpr uint32_t src_num_words = (num_elements * src_stride) / sizeof(uint32_t);
    constexpr uint32_t dst_num_words = (num_elements * elem_size) / sizeof(uint32_t);

    std::vector<uint32_t> src_data(src_num_words);
    for (uint32_t i = 0; i < src_num_words; i++) {
        src_data[i] = 0xB0000000 + i;
    }
    slow_dispatch::WriteToL1(mesh_device, core, src_base, src_data);

    // Build expected: for each element i, copy elem_size bytes from src_base + i*src_stride
    constexpr uint32_t words_per_elem = elem_size / sizeof(uint32_t);     // 2
    constexpr uint32_t src_stride_words = src_stride / sizeof(uint32_t);  // 4
    std::vector<uint32_t> expected(dst_num_words);
    for (uint32_t i = 0; i < num_elements; i++) {
        for (uint32_t w = 0; w < words_per_elem; w++) {
            expected[i * words_per_elem + w] = src_data[i * src_stride_words + w];
        }
    }

    // A copy that does nothing leaves this sentinel (not the previous run's copy) in dst.
    std::vector<uint32_t> dst_init(dst_num_words, 0xDEADBEEF);
    slow_dispatch::WriteToL1(mesh_device, core, dst_base, dst_init);

    run_kernel(
        mesh_device,
        kIdma1DStrided,
        {{"src_addr", src_base}, {"dst_addr", dst_base}},
        buffers.marker->address(),
        num_threads,
        target_thread);

    std::vector<uint32_t> dst_data;
    slow_dispatch::ReadFromL1(mesh_device, core, dst_base, num_elements * elem_size, dst_data);

    bool pass = (dst_data == expected);
    if (!pass) {
        for (uint32_t i = 0; i < dst_num_words; i++) {
            if (dst_data[i] != expected[i]) {
                log_error(
                    tt::LogTest,
                    "1D strided mismatch word {}: expected 0x{:08x}, got 0x{:08x}",
                    i,
                    expected[i],
                    dst_data[i]);
            }
        }
    }
    return pass;
}

}  // namespace unit_tests::dm::quasar_idma

// =============================================================================
// Test Suite: Quasar IDMA
// =============================================================================

class QuasarIdmaOps : public QuasarMeshDeviceSingleCardFixture {};

TEST_F(QuasarIdmaOps, IDMA_Basic) {
    if (unit_tests::dm::quasar_idma::should_skip_test()) {
        GTEST_SKIP() << "Test requires Quasar";
    }
    // Host writes pattern to src, kernel copies 16*8=128 B to dst, host verifies dst==src
    unit_tests::dm::quasar_idma::IdmaSrcDstBuffers buffers;
    EXPECT_TRUE(unit_tests::dm::quasar_idma::run_idma_basic_test(this->device(), buffers));
}

TEST_F(QuasarIdmaOps, IDMA_1D_Strided) {
    if (unit_tests::dm::quasar_idma::should_skip_test()) {
        GTEST_SKIP() << "Test requires Quasar";
    }
    // Host writes pattern to src, kernel copies 10 elements with src_stride=16 B to dst linearly
    unit_tests::dm::quasar_idma::IdmaSrcDstBuffers buffers;
    EXPECT_TRUE(unit_tests::dm::quasar_idma::run_idma_1d_strided_test(this->device(), buffers));
}

// Both copies on each user DM in turn, through the same buffers.
TEST_F(QuasarIdmaOps, EveryDm) {
    using namespace unit_tests::dm;
    if (quasar_idma::should_skip_test()) {
        GTEST_SKIP() << "Test requires Quasar";
    }
    quasar_idma::IdmaSrcDstBuffers basic_buffers;
    quasar_idma::IdmaSrcDstBuffers strided_buffers;
    for (uint32_t dm = kFirstUserDm; dm < kFirstUserDm + kNumUserDms; dm++) {
        SCOPED_TRACE("DM" + std::to_string(dm));
        EXPECT_TRUE(quasar_idma::run_idma_basic_test(this->device(), basic_buffers, kNumUserDms, dm - kFirstUserDm));
        EXPECT_TRUE(
            quasar_idma::run_idma_1d_strided_test(this->device(), strided_buffers, kNumUserDms, dm - kFirstUserDm));
    }
}

}  // namespace tt::tt_metal
