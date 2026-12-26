// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar DM-core cache-write performance test (test id 912).

#include <tt-logger/tt-logger.hpp>
#include "device_fixture.hpp"
#include "dm_common.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <cstdint>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using namespace std;
using namespace tt::test_utils;

namespace unit_tests::dm::quasar_cache_perf {

constexpr std::uint32_t QUASAR_CACHE_WRITE_TEST_ID = 912;
// EveryDm reports under its own id, so its runs on six DMs stay out of the 912 numbers
constexpr std::uint32_t QUASAR_CACHE_WRITE_EVERY_DM_TEST_ID = 928;
constexpr std::uint32_t BASE_ADDR = 100 * 1024;
// Repeat the timed write(+flush) region this many times per run and divide the
// zone duration by it, to amortize fixed per-run overhead (April used 100).
constexpr std::uint32_t NUM_ITERATIONS = 100;

// Runs one write pass of `size_bytes` via `write_path` (0=uncached,1=cached+flush)
// on a single DM core, then reads back and verifies the byte pattern landed.
// The kernel runs `num_threads` threads; only thread `target_thread` (on DM2 + target_thread) writes.
bool run_cache_write(
    distributed::MeshDevice& mesh_device,
    std::uint32_t size_bytes,
    std::uint32_t write_path,
    std::uint32_t num_threads = 1,
    std::uint32_t target_thread = 0,
    std::uint32_t test_id = QUASAR_CACHE_WRITE_TEST_ID) {
    constexpr CoreCoord core = {0, 0};
    const NodeCoord node{0, 0};

    // Pre-fill destination with a sentinel so a no-op run fails the read-back.
    std::vector<std::uint32_t> init_data((size_bytes + 3) / 4, 0xA5A5A5A5);
    slow_dispatch::WriteToL1(mesh_device, core, BASE_ADDR, init_data);
    // The running DM writes its index to the first unreserved L1 word, clear of the kernel's own globals.
    const auto marker_addr = static_cast<std::uint32_t>(get_l1_address_and_size(mesh_device).base_address);
    std::vector<std::uint32_t> marker_init = {0xFFFFFFFF};
    slow_dispatch::WriteToL1(mesh_device, core, marker_addr, marker_init);

    const KernelSpecName DM_KERNEL{"cache_write_perf"};
    KernelSpec dm_kernel_spec{
        .unique_id = DM_KERNEL,
        .source = "tests/tt_metal/tt_metal/data_movement/quasar_cache_perf/kernels/cache_write_perf.cpp",
        .num_threads = num_threads,
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"base_addr",
                     "size_bytes",
                     "write_path",
                     "num_iterations",
                     "test_id",
                     "target_thread_id",
                     "marker_addr"},
            },
        .hw_config = DataMovementHardwareConfig{},
    };
    WorkUnitSpec main_wu{.name = "main", .kernels = {DM_KERNEL}, .target_nodes = node};
    ProgramSpec spec{.name = "cache_write_perf", .kernels = {dm_kernel_spec}, .work_units = {main_wu}};
    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DM_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"base_addr", BASE_ADDR},
             {"size_bytes", size_bytes},
             {"write_path", write_path},
             {"num_iterations", NUM_ITERATIONS},
             {"test_id", test_id},
             {"target_thread_id", target_thread},
             {"marker_addr", marker_addr}}),
    }};
    program.set_program_run_args(params);

    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range(mesh_device.shape());
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);
    expect_kernel_ran_on_dm(mesh_device, core, marker_addr, kFirstUserDm + target_thread);

    std::vector<std::uint32_t> out;
    slow_dispatch::ReadFromL1(mesh_device, core, BASE_ADDR, ((size_bytes + 3) / 4) * 4, out);
    const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(out.data());
    for (std::uint32_t i = 0; i < size_bytes; i++) {
        if (bytes[i] != 0x5A) {
            log_error(tt::LogTest, "mode {} size {} mismatch at {}: got 0x{:02x}", write_path, size_bytes, i, bytes[i]);
            return false;
        }
    }
    return true;
}

}  // namespace unit_tests::dm::quasar_cache_perf

class QuasarCacheWrite : public QuasarMeshDeviceSingleCardFixture {};

namespace unit_tests::dm::quasar_cache_perf {
// Sizes are multiples of 8 (kernel does 8-byte stores, no sub-8B tail). 24 = 3x uint64
// stores, the direct comparison point against the April descriptor-write baseline.
static const std::vector<std::uint32_t> kSizesBytes = {8, 16, 24, 32, 64, 128, 256, 512, 1024, 2048};
}  // namespace unit_tests::dm::quasar_cache_perf

TEST_F(QuasarCacheWrite, SizeSweep) {
    bool pass = true;
    // mode: 0=uncached 1B, 1=uncached 8B, 2=cached+range flush (April), 3=cached+fast flush
    for (std::uint32_t mode : {0u, 1u, 2u, 3u}) {
        for (std::uint32_t size_bytes : unit_tests::dm::quasar_cache_perf::kSizesBytes) {
            pass &= unit_tests::dm::quasar_cache_perf::run_cache_write(this->device(), size_bytes, mode);
        }
    }
    EXPECT_TRUE(pass);
}

// Every mode at the smallest and largest size, on each user DM in turn.
TEST_F(QuasarCacheWrite, EveryDm) {
    using namespace unit_tests::dm;
    for (std::uint32_t dm = kFirstUserDm; dm < kFirstUserDm + kNumUserDms; dm++) {
        SCOPED_TRACE("DM" + std::to_string(dm));
        for (std::uint32_t mode : {0u, 1u, 2u, 3u}) {
            for (std::uint32_t size_bytes : {8u, 2048u}) {
                EXPECT_TRUE(quasar_cache_perf::run_cache_write(
                    this->device(),
                    size_bytes,
                    mode,
                    kNumUserDms,
                    dm - kFirstUserDm,
                    quasar_cache_perf::QUASAR_CACHE_WRITE_EVERY_DM_TEST_ID));
            }
        }
    }
}

}  // namespace tt::tt_metal
