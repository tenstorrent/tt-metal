// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <vector>
#include "device_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <optional>
#include <string>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
namespace tt::tt_metal {
namespace test_circular_buffer_wrapping_ns {

/**
 *
 * This test checks that the cb_reserve_back and cb_wait_front will wait correctly when the internal counters of CB
 * overflows at the PACKER core.
 *
 * To dive into a bit more detail, CB is implemented with 2 counters, received and acked, where received counter
 * indicates the amount of pages pushed into CB, and acked counter indicates the amount of pages popped from CB. The
 * calculation of received and acked counter is done in 16 bits. Naturally, the received counter will be bigger than the
 * acked counter, which would be reverted when received counter overflows. Prior to #26536, the calculation for the
 * amount of free pages left in the system does not handle the overflow correctly, resulting in cb_reserve_back
 * returning prematurely.
 *
 * The test is setup with:
 * A writer kernel, and a reader kernel;
 * A CB with 64 pages (1024 bytes with 16 bytes per page)
 *
 * We define a "step" as 32 pages, so the CB holds 2 "steps", all the calls to cb_reserve_back, cb_push_back,
 * cb_wait_front and cb_pop_front will be called with a multiple of "step" pages.
 *
 */

static constexpr CoreCoord WORKER_CORE = {0, 0};

using DataT = std::uint32_t;
static constexpr auto DATA_FORMAT = DataFormat::UInt32;

// CB have 64 pages.
static constexpr std::size_t CB_SIZE = 1024;
static constexpr std::size_t CB_PAGE_SIZE = 16;

// Result buffer is used to beam small (1-4) number of data to the host.
// Buffer is exactly 1 page due to the small amount of data we will be transfering.
static constexpr std::size_t RESULT_BUFFER_PAGE_SIZE = CB_PAGE_SIZE;
static constexpr std::size_t RESULT_BUFFER_SIZE = RESULT_BUFFER_PAGE_SIZE;
static constexpr auto RESULT_BUFFER_TYPE = BufferType::L1;

// Helper function that creates and zero-initializes a result buffer.
std::shared_ptr<distributed::MeshBuffer> create_result_buffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    distributed::DeviceLocalBufferConfig local_config{
        .page_size = RESULT_BUFFER_PAGE_SIZE,
        .buffer_type = RESULT_BUFFER_TYPE,
    };
    distributed::ReplicatedBufferConfig buffer_config{
        .size = RESULT_BUFFER_SIZE,
    };
    auto result_buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
    std::vector<DataT> init_data(RESULT_BUFFER_SIZE / sizeof(DataT), 0);
    distributed::WriteShard(
        mesh_device->mesh_command_queue(), result_buffer, init_data, distributed::MeshCoordinate(0, 0));
    return result_buffer;
}

/**
 * Testing for blocking reserve_back and wait_front:
 *
 * Because we cannot directly test if functions are hanging correctly, we test for data corruption instead. If
 * cb_reserve_back or cb_wait_front does not handle overflow correctly when calculating the amount of free pages left/
 * amount of pages pending, they will return prematurely, resulting in writing data to non-freed pages, which would
 * cause data corruption. If no data corruption is detected, it means that the overflow is handled correctly.
 *
 * Step by step of how the test works:
 * 1. Reader + Writer churns through the received and acked counter till the acked and received counter 2 steps till
 * overflow.
 * 2. Reader enters a spin loop, stop consuming from the CB.
 * 3. Writer fills the CB with 2 steps of data of value A, now the CB should be full of value A.
 * 4. Writer calls cb_reserve_back and attempts to write 1 steps of data B.
 *    If cb_reserve_back handles the overflow correctly, it will hang and wait for reader.
 *    If cb_reserve_back handles the overflow incorrectly, it will be incorrectly overwritten the first step of A with
 *    B.
 * 5. Reader exits spin, reads all pending data (3 steps worth of data)
 *    If cb_reserve_back handles the overflow correctly, it should hang writer till reader exits spin, resulting in BBA.
 *    If cb_reserve_back handles the overflow incorrectly, premature write will happen before reader exists spin,
 *    resulting in ABA (first step of pages is overwritten with A).
 *
 */

// Values we write to the areas that could be overwritten by incorrect reserve calls.
static constexpr DataT WRAP_WRITE_VALUE = 0xAAAA;
// Values used to overwrite the buffer in the last few pages.
static constexpr DataT WRITE_OVER_VALUE = 0xBBBB;
// Expected result of the test.
static const std::vector<DataT> EXPECTED_RESULT = {WRAP_WRITE_VALUE, WRAP_WRITE_VALUE, WRITE_OVER_VALUE};

// What one of the two kernels of a wrapping test is: a compute kernel, or a data-movement kernel on `processor`
// (BRISC for a reader, NCRISC for a writer, as the Gen 1 Writer/ReaderDataMovementConfig of these tests were).
struct WrappingKernel {
    std::string source;
    bool is_compute = false;
    DataMovementProcessor processor = DataMovementProcessor::RISCV_0;
    // If set, the kernel reports to the result buffer: it gets the named runtime arg "result_addr" and, if a
    // success token is given, "success_token".
    bool reports_result = false;
    std::optional<DataT> success_token;
    KernelSpec::CompilerOptions::Defines defines;
};

constexpr const char* kWrappingKernelDir = "tests/tt_metal/tt_metal/test_kernels/misc/circular_buffer/";

// Runs a writer kernel and a reader kernel on WORKER_CORE with one DataflowBuffer of CB_SIZE / CB_PAGE_SIZE pages
// between them (bound as "cb" in both), and returns the result buffer the reporting kernel wrote.
std::vector<DataT> run_wrapping_test(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, WrappingKernel writer, WrappingKernel reader) {
    auto& cq = mesh_device->mesh_command_queue();
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const NodeCoord node{WORKER_CORE.x, WORKER_CORE.y};

    const DFBSpecName DFB{"cb"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName READER{"reader"};

    auto result_buffer = create_result_buffer(mesh_device);

    ProgramRunArgs run_args;
    auto make_kernel_spec = [&](const KernelSpecName& name,
                                const WrappingKernel& kernel,
                                const KernelSpec::DFBBinding& dfb_binding) {
        KernelSpec kernel_spec{
            .unique_id = name,
            .source = kWrappingKernelDir + kernel.source,
            .num_threads = 1,
            .compiler_options = {.defines = kernel.defines},
            .dfb_bindings = {dfb_binding},
        };
        if (kernel.is_compute) {
            kernel_spec.hw_config = ComputeHardwareConfig{};
        } else {
            kernel_spec.hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = kernel.processor,
                        .noc = kernel.processor == DataMovementProcessor::RISCV_0 ? NOC::RISCV_0_default
                                                                                  : NOC::RISCV_1_default,
                    },
            };
        }
        ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = name};
        if (kernel.reports_result) {
            kernel_spec.runtime_arg_schema.runtime_arg_names.push_back("result_addr");
            AddRuntimeArgsForNode(
                kernel_run_args.runtime_arg_values,
                node,
                {{"result_addr", static_cast<uint32_t>(result_buffer->address())}});
            if (kernel.success_token) {
                kernel_spec.runtime_arg_schema.runtime_arg_names.push_back("success_token");
                AddRuntimeArgsForNode(
                    kernel_run_args.runtime_arg_values, node, {{"success_token", *kernel.success_token}});
            }
        }
        run_args.kernel_run_args.push_back(kernel_run_args);
        return kernel_spec;
    };

    ProgramSpec spec{
        .name = "dfb_wrapping",
        .kernels =
            {make_kernel_spec(WRITER, writer, ProducerOf(DFB, "cb")),
             make_kernel_spec(READER, reader, ConsumerOf(DFB, "cb"))},
        .dataflow_buffers = {DataflowBufferSpec{
            .unique_id = DFB,
            .entry_size = CB_PAGE_SIZE,
            .num_entries = CB_SIZE / CB_PAGE_SIZE,
            .data_format_metadata = DATA_FORMAT,
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {WRITER, READER}, .target_nodes = node}},
    };
    Program program = Program(*mesh_device, spec);
    program.set_program_run_args(run_args);

    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, true);

    std::vector<DataT> host_buffer;
    auto expected_result_size = EXPECTED_RESULT.size() * sizeof(DataT);
    slow_dispatch::ReadFromL1(*mesh_device, WORKER_CORE, result_buffer->address(), expected_result_size, host_buffer);
    return host_buffer;
}

// These tests wrap the 16-bit received / acked page counters of the circular buffer interface that backs a
// DataflowBuffer on Wormhole and Blackhole. Their kernels reach those counters, and the raw read / write pointers of
// the buffer, through that interface (get_cb_tiles_acked_ptr, get_cb_tiles_received_ptr,
// get_local_cb_interface().fifo_*_ptr). The counters are NOC stream registers, which the Quasar NOC does not have
// (Hal::has_stream_registers() is false), and a Quasar DataflowBuffer counts its entries in tile counters instead.
// Counter wrap of a Quasar DataflowBuffer is tested by api/dataflow_buffer/test_dataflow_buffer_edge_cases.cpp
// (D1_2_0_LongImplicitSync_PostCounterWrap), for a DM-to-DM DataflowBuffer with implicit sync only: compute-side wrap
// and the non-blocking queries have no Quasar counterpart.
#define SKIP_WRAPPING_TEST_ON_QUASAR()                                                                                \
    do {                                                                                                              \
        if (this->arch_ == tt::ARCH::QUASAR) {                                                                        \
            GTEST_SKIP() << "Skipped on Quasar: this test wraps the 16-bit received / acked page counters of the "    \
                            "circular buffer interface that backs a DataflowBuffer on Wormhole and Blackhole, which " \
                            "its kernels reach through get_cb_tiles_acked_ptr / get_cb_tiles_received_ptr / "         \
                            "get_local_cb_interface(). Those counters are NOC stream registers, which the Quasar "    \
                            "NOC does not have; a Quasar DataflowBuffer counts entries in tile counters, whose wrap " \
                            "is tested by D1_2_0_LongImplicitSync_PostCounterWrap "                                   \
                            "(api/dataflow_buffer/test_dataflow_buffer_edge_cases.cpp; DM-to-DM, implicit sync "      \
                            "only; compute-side wrap and the non-blocking queries have no Quasar counterpart).";      \
        }                                                                                                             \
    } while (0)

/**
 * This tests blocking reserve back and wait front between Packer at Compute Kernel and BRSIC.
 * Here, cb_reserve_back is implemented in compute kernel API while cb_wait_front is implemented in dataflow API.
 */
TEST_F(MeshDeviceFixture, TensixTestCircularBufferWrappingBlockingToWriter) {
    SKIP_WRAPPING_TEST_ON_QUASAR();
    const auto host_buffer = run_wrapping_test(
        devices_.at(0),
        WrappingKernel{.source = "cb_wrapping_test_blocking_writer.cpp", .is_compute = true},
        WrappingKernel{
            .source = "cb_wrapping_test_blocking_reader.cpp",
            .processor = DataMovementProcessor::RISCV_0,
            .reports_result = true,
        });

    EXPECT_EQ(host_buffer, EXPECTED_RESULT) << "Page corruption detected.";
}

/**
 * This tests blocking reserve back and wait_front between BRSIC and Unpacker at Compute Kernel.
 * Here, cb_reserve_back is implemented in dataflow API while cb_wait_front is implemented in Compute Kernel API.
 */
TEST_F(MeshDeviceFixture, TensixTestCircularBufferWrappingBlockingToCompute) {
    SKIP_WRAPPING_TEST_ON_QUASAR();
    const auto host_buffer = run_wrapping_test(
        devices_.at(0),
        WrappingKernel{.source = "cb_wrapping_test_blocking_writer.cpp", .processor = DataMovementProcessor::RISCV_1},
        WrappingKernel{
            .source = "cb_wrapping_test_blocking_reader.cpp",
            .is_compute = true,
            .reports_result = true,
        });

    EXPECT_EQ(host_buffer, EXPECTED_RESULT) << "Page corruption detected.";
}

/**
 * Testing for nonblocking APIs: reservable at back and available at front.
 *
 * We use a similar setup as the blocking test, but test directly if the nonblocking APIs returns correctly.
 */

/**
 * This tests if available at front is working correctly.
 *
 * Here, writer is at Compute Kernel, and reader is at a Dataflow Kernel.
 *
 * The sequence of event is:
 * 1. Writer and Reader churn through the received and acked counter till the acked and received counter 2 steps till
 * overflow.
 * 2. Writer stops writing
 * 3. Reader asks for available pages, should be false.
 */
TEST_F(MeshDeviceFixture, TensixTestCircularBufferWrappingNonBlockingFront) {
    SKIP_WRAPPING_TEST_ON_QUASAR();
    static constexpr DataT SUCCESS_TOKEN = 0xC0FFEE;

    const auto host_buffer = run_wrapping_test(
        devices_.at(0),
        WrappingKernel{.source = "cb_wrapping_test_non_blocking_writer.cpp", .is_compute = true},
        WrappingKernel{
            .source = "cb_wrapping_test_non_blocking_reader.cpp",
            .processor = DataMovementProcessor::RISCV_0,
            .reports_result = true,
            .success_token = SUCCESS_TOKEN,
            .defines = {{"CHECK_FRONT", "1"}},
        });

    ASSERT_FALSE(host_buffer.empty());
    EXPECT_EQ(host_buffer.front(), SUCCESS_TOKEN) << "Reader should have detected that the CB is full.";
}

/**
 * This tests if reservable at back is working correctly.
 *
 * Here, writer is at a Dataflow Kernel, and reader is at Compute Kernel.
 *
 * The sequence of event is:
 * 1. Writer and Reader churn through the received and acked counter till the acked and received counter 2 steps till
 * overflow.
 * 2. Writer writes 2 steps of data, filling the CB.
 * 3. Writer asks if there's any reserable pages, should be false.
 */
TEST_F(MeshDeviceFixture, TensixTestCircularBufferWrappingNonBlockingBack) {
    SKIP_WRAPPING_TEST_ON_QUASAR();
    static constexpr DataT SUCCESS_TOKEN = 0xBABE;

    const auto host_buffer = run_wrapping_test(
        devices_.at(0),
        WrappingKernel{
            .source = "cb_wrapping_test_non_blocking_writer.cpp",
            .processor = DataMovementProcessor::RISCV_1,
            .reports_result = true,
            .success_token = SUCCESS_TOKEN,
            .defines = {{"CHECK_BACK", "1"}},
        },
        WrappingKernel{.source = "cb_wrapping_test_non_blocking_reader.cpp", .is_compute = true});

    ASSERT_FALSE(host_buffer.empty());
    EXPECT_EQ(host_buffer.front(), SUCCESS_TOKEN) << "Writer should have detected that the CB is full.";
}

#undef SKIP_WRAPPING_TEST_ON_QUASAR

}  // namespace test_circular_buffer_wrapping_ns
}  // namespace tt::tt_metal
