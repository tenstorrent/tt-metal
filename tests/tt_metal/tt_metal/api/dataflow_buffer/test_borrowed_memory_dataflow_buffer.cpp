// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>

#include "device_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"

namespace tt::tt_metal {
namespace {

using namespace experimental;
using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalGen2ComputeKernel;
using test_helpers::MakeMinimalGen2DMKernel;
using test_helpers::MakeMinimalWorkUnit;

// Kernel paths shared with the standard DFB tests.
constexpr const char* DFB_PRODUCER_KERNEL =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer.cpp";
constexpr const char* DFB_DM_CONSUMER_KERNEL =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer.cpp";
constexpr const char* DFB_TENSIX_CONSUMER_KERNEL =
    "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_consumer.cpp";

inline TensorSpec make_flat_dram_tensor_spec(uint32_t entry_size, uint32_t total_entries) {
    const uint32_t entry_size_words = entry_size / sizeof(uint32_t);
    auto page_config   = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto tensor_layout = TensorLayout(DataType::UINT32, page_config, memory_config);
    return TensorSpec(Shape{total_entries, entry_size_words}, tensor_layout);
}

inline TensorSpec make_flat_l1_tensor_spec(uint32_t entry_size, uint32_t total_entries) {
    // Use a single page covering the entire allocation so that aligned_size_per_bank()
    // equals the total size.  A multi-page INTERLEAVED buffer distributes pages across
    // distinct L1 banks (cores), leaving only one page's worth of bytes per bank and
    // failing the borrowed-DFB size check in AttachBorrowedDFBBuffers.
    const uint32_t total_words = total_entries * entry_size / sizeof(uint32_t);
    auto page_config   = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1};
    auto tensor_layout = TensorLayout(DataType::UINT32, page_config, memory_config);
    return TensorSpec(Shape{1, total_words}, tensor_layout);
}

struct BorrowedDFBTestConfig {
    uint32_t num_entries      = 16;
    uint32_t entry_size       = 256;   // bytes
    uint32_t num_producers    = 1;
    uint32_t num_consumers    = 1;
    DFBAccessPattern cap      = DFBAccessPattern::STRIDED;  // producer is always STRIDED
    bool tensix_consumer      = false;
    bool verify_data          = false;
    std::optional<uint32_t> num_entries_override = std::nullopt;
    bool expect_attach_fatal = false;
};

// Runs a borrowed-memory DFB program and asserts:
//   1. The DFB ring was allocated at the borrowed MeshTensor's L1 address.
//   2. (Optional) DRAM output == DRAM input.
void run_borrowed_memory_dfb_program(
    distributed::MeshDevice& mesh_device, const NodeCoord& node, const BorrowedDFBTestConfig& cfg) {
    const ARCH arch = mesh_device.arch();
    const bool is_all = (cfg.cap == DFBAccessPattern::ALL);

    constexpr uint32_t implicit_sync = 0;

    const uint32_t entries_per_producer =
        (cfg.num_entries + cfg.num_producers - 1) / cfg.num_producers;
    const uint32_t entries_per_consumer =
        is_all ? cfg.num_entries
               : (cfg.num_entries + cfg.num_consumers - 1) / cfg.num_consumers;

    // For a single-core run: chunk_offset=0, entries_per_core=num_entries.
    const uint32_t entries_per_core = cfg.num_entries;

    // -----------------------------------------------------------------------
    // Build ProgramSpec
    // -----------------------------------------------------------------------
    ProgramSpec spec;
    spec.name = "borrowed_memory_dfb_test";

    // --- Producer kernel (dfb_producer.cpp) ---
    KernelSpec producer_spec = (arch == ARCH::QUASAR)
                                   ? MakeMinimalGen2DMKernel("producer", cfg.num_producers)
                                   : MakeMinimalGen1DMKernel("producer", DataMovementProcessor::RISCV_0);
    producer_spec.source = DFB_PRODUCER_KERNEL;
    producer_spec.compile_time_args = {
        {"num_entries_per_producer", entries_per_producer},
        {"implicit_sync",            implicit_sync},
        {"num_producers",            cfg.num_producers},
    };
    producer_spec.runtime_arg_schema.runtime_arg_names = {"chunk_offset", "entries_per_core"};
    producer_spec.tensor_bindings = {
        {.tensor_parameter_name = TensorParamName{"src_tensor"}, .accessor_name = "src_tensor"},
        // dfb_ring_tensor backs the borrowed DFB; the kernel does not access it directly,
        // but every TensorParameter must be bound to at least one kernel.
        {.tensor_parameter_name = TensorParamName{"dfb_ring_tensor"}, .accessor_name = "dfb_ring"},
    };
    producer_spec.dfb_bindings.push_back(ProducerOf(DFBSpecName{"borrowed_dfb"}, "out"));

    // --- Consumer kernel ---
    KernelSpec consumer_spec;
    if (cfg.tensix_consumer) {
        // dfb_t6_consumer.cpp: drains the DFB, does not write to DRAM.
        consumer_spec = (arch == ARCH::QUASAR) ? MakeMinimalGen2ComputeKernel("consumer", cfg.num_consumers)
                                               : MakeMinimalGen1ComputeKernel("consumer");
        consumer_spec.source = DFB_TENSIX_CONSUMER_KERNEL;
        consumer_spec.compile_time_args = {
            {"num_entries_per_consumer", entries_per_consumer},
        };
    } else {
        // dfb_consumer.cpp: reads DFB and writes to dst_tensor.
        consumer_spec = (arch == ARCH::QUASAR) ? MakeMinimalGen2DMKernel("consumer", cfg.num_consumers)
                                               : MakeMinimalGen1DMKernel("consumer", DataMovementProcessor::RISCV_1);
        consumer_spec.source = DFB_DM_CONSUMER_KERNEL;
        consumer_spec.compile_time_args = {
            {"num_entries_per_consumer", entries_per_consumer},
            {"blocked_consumer",         static_cast<uint32_t>(is_all ? 1u : 0u)},
            {"implicit_sync",            implicit_sync},
            {"num_consumers",            cfg.num_consumers},
        };
        consumer_spec.runtime_arg_schema.runtime_arg_names = {"chunk_offset", "entries_per_core"};
        consumer_spec.tensor_bindings = {{
            .tensor_parameter_name = TensorParamName{"dst_tensor"},
            .accessor_name = "dst_tensor",
        }};
    }
    consumer_spec.dfb_bindings.push_back(DFBBinding{
        .dfb_spec_name = DFBSpecName{"borrowed_dfb"},
        .accessor_name = "in",
        .endpoint_type = DFBEndpointType::CONSUMER,
        .access_pattern = cfg.cap,
    });

    // Disable implicit sync on the borrowed DFB for every DM endpoint (Gen2 only;
    // Gen1 has no ISR-based implicit sync to opt out of).
    if (arch == ARCH::QUASAR) {
        auto& producer_spec_dm = std::get<DataMovementHardwareConfig>(producer_spec.hw_config);
        if (!producer_spec_dm.config_2xx) {
            producer_spec_dm.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{};
        }
        auto& producer_hw_config = *producer_spec_dm.config_2xx;
        producer_hw_config.disable_dfb_implicit_sync_for_all = true;
        if (!cfg.tensix_consumer) {
            auto& consumer_spec_dm = std::get<DataMovementHardwareConfig>(consumer_spec.hw_config);
            if (!consumer_spec_dm.config_2xx) {
                consumer_spec_dm.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{};
            }
            auto& consumer_hw_config = *consumer_spec_dm.config_2xx;
            consumer_hw_config.disable_dfb_implicit_sync_for_all = true;
        }
    }

    // --- Borrowed DFB spec ---
    DataflowBufferSpec dfb_spec{
        .unique_id = DFBSpecName{"borrowed_dfb"},
        .entry_size = cfg.entry_size,
        .num_entries = cfg.num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .borrowed_from = TensorParamName{"dfb_ring_tensor"},
    };

    // --- TensorParameters ---
    const TensorSpec src_spec  = make_flat_dram_tensor_spec(cfg.entry_size, cfg.num_entries);
    const TensorSpec dst_spec  = make_flat_dram_tensor_spec(cfg.entry_size, cfg.num_entries);
    const TensorSpec ring_spec = make_flat_l1_tensor_spec(cfg.entry_size, cfg.num_entries);

    spec.tensor_parameters.push_back({.unique_id = TensorParamName{"src_tensor"}, .spec = src_spec});
    if (!cfg.tensix_consumer) {
        spec.tensor_parameters.push_back({.unique_id = TensorParamName{"dst_tensor"}, .spec = dst_spec});
    }
    spec.tensor_parameters.push_back({.unique_id = TensorParamName{"dfb_ring_tensor"}, .spec = ring_spec});

    spec.kernels          = {producer_spec, consumer_spec};
    spec.dataflow_buffers = {dfb_spec};
    spec.work_units       = {MakeMinimalWorkUnit("work_unit", node, {"producer", "consumer"})};

    // -----------------------------------------------------------------------
    // Create program and allocate tensors
    // -----------------------------------------------------------------------
    auto device_range = distributed::MeshCoordinateRange(mesh_device.shape());
    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(mesh_device, spec));
    Program& program = workload.get_programs().at(device_range);

    MeshTensor src_tensor = MeshTensor::allocate_on_device(mesh_device, src_spec);
    std::optional<MeshTensor> dst_tensor;
    if (!cfg.tensix_consumer) {
        dst_tensor.emplace(MeshTensor::allocate_on_device(mesh_device, dst_spec));
    }
    MeshTensor ring_tensor = MeshTensor::allocate_on_device(mesh_device, ring_spec);

    // -----------------------------------------------------------------------
    // Build and apply run params
    // -----------------------------------------------------------------------
    const KernelRunArgs::RuntimeArgValues dm_rtas =
        MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", entries_per_core}});

    ProgramRunArgs params;
    params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"producer"},
        .runtime_arg_values = dm_rtas,
    });
    if (cfg.tensix_consumer) {
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{.kernel = KernelSpecName{"consumer"}});
    } else {
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{"consumer"},
            .runtime_arg_values = dm_rtas,
        });
    }
    params.tensor_args.emplace(TensorParamName{"src_tensor"}, TensorArgument{src_tensor});
    if (!cfg.tensix_consumer) {
        params.tensor_args.emplace(TensorParamName{"dst_tensor"}, TensorArgument{*dst_tensor});
    }
    params.tensor_args.emplace(TensorParamName{"dfb_ring_tensor"}, TensorArgument{ring_tensor});

    // Issue #45925: optional mutable-size override on the borrowed DFB (applied inside
    // Program::set_program_run_args before the borrowed buffer is attached).
    if (cfg.num_entries_override.has_value()) {
        params.dfb_run_overrides.push_back(
            {.dfb = DFBSpecName{"borrowed_dfb"}, .num_entries = cfg.num_entries_override});
    }
    if (cfg.expect_attach_fatal) {
        // Oversized borrowed resize: rejected by the per-bank fit check in AttachBorrowedDFBBuffers
        // (no launch). This check is unique to borrowed memory.
        EXPECT_THAT(
            [&] { program.set_program_run_args(params); },
            ::testing::ThrowsMessage<std::runtime_error>(
                ::testing::HasSubstr("exceeds the borrowed Buffer's per-bank size")));
        return;
    }
    program.set_program_run_args(params);

    // -----------------------------------------------------------------------
    // Write input, launch, verify
    // -----------------------------------------------------------------------
    std::vector<uint32_t> input(cfg.num_entries * cfg.entry_size / sizeof(uint32_t));
    std::iota(input.begin(), input.end(), 0u);
    slow_dispatch::WriteToBuffer(src_tensor.mesh_buffer(), input);

    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);

    // Assert the borrowed tensor's L1 address was used for the DFB ring. For a borrowed DFB this
    // stays PINNED across a size override (no reallocation).
    EXPECT_EQ(program.impl().dataflow_buffers()[0]->uniform_alloc_addr(), static_cast<uint32_t>(ring_tensor.address()));

    if (cfg.num_entries_override.has_value()) {
        EXPECT_EQ(program.impl().dataflow_buffers()[0]->config.num_entries, *cfg.num_entries_override)
            << "borrowed DFB num_entries override was not applied";
    }

    if (cfg.verify_data && !cfg.tensix_consumer) {
        std::vector<uint32_t> output;
        slow_dispatch::ReadFromBuffer(dst_tensor->mesh_buffer(), output);
        EXPECT_EQ(input, output);
    }
}

// Verifies that Program::update_tensor_args can redirect a borrowed DFB ring to a different
// L1 tensor between runs on the same compiled program.
void run_update_address_test(
    distributed::MeshDevice& mesh_device,
    const NodeCoord& node,
    std::optional<uint32_t> reentry_num_entries_override = std::nullopt,
    bool reject_oversized_resize = false) {
    const ARCH arch = mesh_device.arch();

    constexpr uint32_t num_entries  = 16;
    constexpr uint32_t entry_size   = 256;
    constexpr uint32_t total_words  = num_entries * entry_size / sizeof(uint32_t);
    constexpr uint32_t implicit_sync = 0;

    // -----------------------------------------------------------------------
    // Build ProgramSpec
    // -----------------------------------------------------------------------
    ProgramSpec spec;
    spec.name = "borrowed_dfb_update_address";

    // Gen1: RISCV_0/NOC_0 producer + RISCV_1/NOC_1 consumer (MakeMinimalGen1DMKernel pairs processor→NOC).
    KernelSpec producer_spec = (arch == ARCH::QUASAR)
                                   ? MakeMinimalGen2DMKernel("producer")
                                   : MakeMinimalGen1DMKernel("producer", DataMovementProcessor::RISCV_0);
    producer_spec.source = DFB_PRODUCER_KERNEL;
    producer_spec.compile_time_args = {
        {"num_entries_per_producer", num_entries},
        {"implicit_sync",            implicit_sync},
        {"num_producers",            1u},
    };
    producer_spec.runtime_arg_schema.runtime_arg_names = {"chunk_offset", "entries_per_core"};
    producer_spec.tensor_bindings = {
        {.tensor_parameter_name = TensorParamName{"src_tensor"}, .accessor_name = "src_tensor"},
        {.tensor_parameter_name = TensorParamName{"dfb_ring_tensor"}, .accessor_name = "dfb_ring"},
    };
    producer_spec.dfb_bindings.push_back(ProducerOf(DFBSpecName{"borrowed_dfb"}, "out"));

    KernelSpec consumer_spec = (arch == ARCH::QUASAR)
                                   ? MakeMinimalGen2DMKernel("consumer")
                                   : MakeMinimalGen1DMKernel("consumer", DataMovementProcessor::RISCV_1);
    consumer_spec.source = DFB_DM_CONSUMER_KERNEL;
    consumer_spec.compile_time_args = {
        {"num_entries_per_consumer", num_entries},
        {"blocked_consumer",         0u},
        {"implicit_sync",            implicit_sync},
        {"num_consumers",            1u},
    };
    consumer_spec.runtime_arg_schema.runtime_arg_names = {"chunk_offset", "entries_per_core"};
    consumer_spec.tensor_bindings = {{
        .tensor_parameter_name = TensorParamName{"dst_tensor"},
        .accessor_name = "dst_tensor",
    }};
    consumer_spec.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"borrowed_dfb"}, "in"));

    // Disable implicit sync on the borrowed DFB for both DM endpoints (Gen2 only;
    // Gen1 has no ISR-based implicit sync to opt out of).
    if (arch == ARCH::QUASAR) {
        auto& producer_spec_dm = std::get<DataMovementHardwareConfig>(producer_spec.hw_config);
        if (!producer_spec_dm.config_2xx) {
            producer_spec_dm.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{};
        }
        auto& producer_hw_config = *producer_spec_dm.config_2xx;
        auto& consumer_spec_dm = std::get<DataMovementHardwareConfig>(consumer_spec.hw_config);
        if (!consumer_spec_dm.config_2xx) {
            consumer_spec_dm.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{};
        }
        auto& consumer_hw_config = *consumer_spec_dm.config_2xx;
        producer_hw_config.disable_dfb_implicit_sync_for_all = true;
        consumer_hw_config.disable_dfb_implicit_sync_for_all = true;
    }

    DataflowBufferSpec dfb_spec{
        .unique_id = DFBSpecName{"borrowed_dfb"},
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .borrowed_from = TensorParamName{"dfb_ring_tensor"},
    };

    const TensorSpec src_spec  = make_flat_dram_tensor_spec(entry_size, num_entries);
    const TensorSpec dst_spec  = make_flat_dram_tensor_spec(entry_size, num_entries);
    const TensorSpec ring_spec = make_flat_l1_tensor_spec(entry_size, num_entries);

    spec.tensor_parameters = {
        {.unique_id = TensorParamName{"src_tensor"}, .spec = src_spec},
        {.unique_id = TensorParamName{"dst_tensor"}, .spec = dst_spec},
        {.unique_id = TensorParamName{"dfb_ring_tensor"}, .spec = ring_spec},
    };
    spec.kernels          = {producer_spec, consumer_spec};
    spec.dataflow_buffers = {dfb_spec};
    spec.work_units       = {MakeMinimalWorkUnit("work_unit", node, {"producer", "consumer"})};

    auto device_range = distributed::MeshCoordinateRange(mesh_device.shape());
    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(mesh_device, spec));
    Program& program = workload.get_programs().at(device_range);

    MeshTensor src_tensor = MeshTensor::allocate_on_device(mesh_device, src_spec);
    MeshTensor dst_tensor = MeshTensor::allocate_on_device(mesh_device, dst_spec);

    // Two distinct L1 ring tensors - swapped between runs.
    MeshTensor ring_tensor_a = MeshTensor::allocate_on_device(mesh_device, ring_spec);
    MeshTensor ring_tensor_b = MeshTensor::allocate_on_device(mesh_device, ring_spec);
    ASSERT_NE(ring_tensor_a.address(), ring_tensor_b.address())
        << "Test pre-condition: two separate L1 allocations must have distinct addresses";

    const KernelRunArgs::RuntimeArgValues dm_rtas =
        MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}});

    // --- Run 1: ring at ring_tensor_a ---
    std::vector<uint32_t> input_a(total_words);
    std::iota(input_a.begin(), input_a.end(), 0u);
    slow_dispatch::WriteToBuffer(src_tensor.mesh_buffer(), input_a);

    ProgramRunArgs params1;
    params1.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{"producer"},
            .runtime_arg_values = dm_rtas,
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{"consumer"},
            .runtime_arg_values = dm_rtas,
        },
    };
    params1.tensor_args = {
        {TensorParamName{"src_tensor"}, TensorArgument{src_tensor}},
        {TensorParamName{"dst_tensor"}, TensorArgument{dst_tensor}},
        {TensorParamName{"dfb_ring_tensor"}, TensorArgument{ring_tensor_a}},
    };
    program.set_program_run_args(params1);
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);

    EXPECT_EQ(
        program.impl().dataflow_buffers()[0]->uniform_alloc_addr(), static_cast<uint32_t>(ring_tensor_a.address()));
    {
        std::vector<uint32_t> output;
        slow_dispatch::ReadFromBuffer(dst_tensor.mesh_buffer(), output);
        EXPECT_EQ(input_a, output);
    }

    if (reject_oversized_resize) {
        // A borrowed ring cannot outgrow its backing tensor. Both entry points must reject the resize and leave
        // the DFB at its old size, so that the next launch is unchanged.
        ProgramRunArgs full = params1;
        full.dfb_run_overrides.push_back({.dfb = DFBSpecName{"borrowed_dfb"}, .num_entries = 2 * num_entries});
        ProgramRunArgs partial;
        partial.tensor_args = {{TensorParamName{"dfb_ring_tensor"}, TensorArgument{ring_tensor_a}}};
        partial.dfb_run_overrides.push_back({.dfb = DFBSpecName{"borrowed_dfb"}, .num_entries = 2 * num_entries});
        const auto rejected = ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("exceeds the borrowed Buffer's per-bank size"));
        EXPECT_THAT([&] { program.set_program_run_args(full); }, rejected);
        EXPECT_EQ(program.impl().dataflow_buffers()[0]->config.num_entries, num_entries);
        EXPECT_THAT([&] { program.update_program_run_args(partial); }, rejected);
        EXPECT_EQ(program.impl().dataflow_buffers()[0]->config.num_entries, num_entries);

        slow_dispatch::WriteToBuffer(dst_tensor.mesh_buffer(), std::vector<uint32_t>(total_words, 0u));
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);
        std::vector<uint32_t> output;
        slow_dispatch::ReadFromBuffer(dst_tensor.mesh_buffer(), output);
        EXPECT_EQ(input_a, output);
        return;
    }

    // --- Run 2: ring redirected to ring_tensor_b ---
    // When reentry_num_entries_override is set, Run 2 re-binds the ring to a different tensor AND
    // applies a num_entries override in the same Program::set_program_run_args. When unset, Run 2 uses the
    // Program::update_tensor_args fast-path (address only).
    std::vector<uint32_t> input_b(total_words);
    std::iota(input_b.begin(), input_b.end(), total_words);  // distinct from run 1
    slow_dispatch::WriteToBuffer(src_tensor.mesh_buffer(), input_b);
    // Zero ring B on the node so run 2 can only fill it if the device received the rebound address.
    const uint32_t ring_b_address = static_cast<uint32_t>(ring_tensor_b.address());
    std::vector<uint32_t> ring_zeros(total_words, 0u);
    slow_dispatch::WriteToL1(mesh_device, node, ring_b_address, ring_zeros);

    if (reentry_num_entries_override.has_value()) {
        // Combined re-bind + resize in ONE Program::set_program_run_args: point the borrowed ring at a different
        // L1 tensor AND override num_entries together (the sharded program-cache-hit analog). The
        // per-bank fit check in AttachBorrowedDFBBuffers validates the new size against ring_tensor_b.
        const KernelRunArgs::RuntimeArgValues dm_rtas2 =
            MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}});
        ProgramRunArgs params2;
        params2.kernel_run_args = {
            {.kernel = KernelSpecName{"producer"}, .runtime_arg_values = dm_rtas2},
            {.kernel = KernelSpecName{"consumer"}, .runtime_arg_values = dm_rtas2},
        };
        params2.tensor_args = {
            {TensorParamName{"src_tensor"}, TensorArgument{src_tensor}},
            {TensorParamName{"dst_tensor"}, TensorArgument{dst_tensor}},
            {TensorParamName{"dfb_ring_tensor"}, TensorArgument{ring_tensor_b}},
        };
        params2.dfb_run_overrides.push_back(
            {.dfb = DFBSpecName{"borrowed_dfb"}, .num_entries = reentry_num_entries_override});
        program.set_program_run_args(params2);
    } else {
        program.update_tensor_args(Table<TensorParamName, TensorArgument>{
            {TensorParamName{"src_tensor"}, TensorArgument{src_tensor}},
            {TensorParamName{"dst_tensor"}, TensorArgument{dst_tensor}},
            {TensorParamName{"dfb_ring_tensor"}, TensorArgument{ring_tensor_b}},
        });
    }
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);

    EXPECT_EQ(
        program.impl().dataflow_buffers()[0]->uniform_alloc_addr(), static_cast<uint32_t>(ring_tensor_b.address()));
    if (reentry_num_entries_override.has_value()) {
        EXPECT_EQ(program.impl().dataflow_buffers()[0]->config.num_entries, *reentry_num_entries_override)
            << "combined re-bind + resize: num_entries override was not applied";
    }
    {
        std::vector<uint32_t> output;
        slow_dispatch::ReadFromBuffer(dst_tensor.mesh_buffer(), output);
        EXPECT_EQ(input_b, output);
    }
    // The data check above passes even if the device kept ring A, so check ring B directly: entry i of
    // run 2 lands in ring slot i % ring_entries, and later entries overwrite earlier ones.
    {
        const uint32_t ring_entries = reentry_num_entries_override.value_or(num_entries);
        constexpr uint32_t words_per_entry = entry_size / sizeof(uint32_t);
        std::vector<uint32_t> expected_ring(total_words, 0u);
        for (uint32_t entry = 0; entry < num_entries; entry++) {
            std::copy_n(
                input_b.begin() + entry * words_per_entry,
                words_per_entry,
                expected_ring.begin() + (entry % ring_entries) * words_per_entry);
        }
        std::vector<uint32_t> ring_b;
        slow_dispatch::ReadFromL1(mesh_device, node, ring_b_address, total_words * sizeof(uint32_t), ring_b);
        EXPECT_EQ(expected_ring, ring_b) << "DFB ring was not redirected to ring_tensor_b on the device";
    }
}

}  // anonymous namespace

// =============================================================================
// All-architecture tests (Quasar, Wormhole, Blackhole)
// =============================================================================

TEST_F(UnitMeshFixture, BorrowedMemoryDMDM1Sx1S) {
    run_borrowed_memory_dfb_program(
        this->device(),
        NodeCoord{0, 0},
        {
            .num_entries = 16,
            .entry_size = 256,
            .num_producers = 1,
            .num_consumers = 1,
            .cap = DFBAccessPattern::STRIDED,
            .tensix_consumer = false,
            .verify_data = true,
        });
}

TEST_F(UnitMeshAnyDispatchFixture, BorrowedMemoryDMDM1Sx1S_UpdateAddress) {
    run_update_address_test(this->device(), NodeCoord{0, 0});
}

TEST_F(UnitMeshAnyDispatchFixture, BorrowedMemoryDMDM1Sx1S_UpdateAddressAndSize) {
    run_update_address_test(this->device(), NodeCoord{0, 0}, /*reentry_num_entries_override=*/8);
}

TEST_F(UnitMeshAnyDispatchFixture, BorrowedMemoryDMDM1Sx1S_RejectedOversizedResizeLeavesDfbUnchanged) {
    run_update_address_test(
        this->device(),
        NodeCoord{0, 0},
        /*reentry_num_entries_override=*/std::nullopt,
        /*reject_oversized_resize=*/true);
}

TEST_F(UnitMeshFixture, BorrowedMemoryDMDM1Sx1S_NumEntriesOverride) {
    run_borrowed_memory_dfb_program(
        this->device(),
        NodeCoord{0, 0},
        {
            .num_entries = 16,
            .entry_size = 256,
            .num_producers = 1,
            .num_consumers = 1,
            .cap = DFBAccessPattern::STRIDED,
            .tensix_consumer = false,
            .verify_data = true,
            .num_entries_override = 8,  // 8*256 = 2048 B fits the 16*256 = 4096 B backing tensor
        });
}

TEST_F(UnitMeshFixture, BorrowedMemoryDMDM1Sx1S_SizeOverrideExceedsBackingFails) {
    run_borrowed_memory_dfb_program(
        this->device(),
        NodeCoord{0, 0},
        {
            .num_entries = 16,
            .entry_size = 256,
            .num_producers = 1,
            .num_consumers = 1,
            .cap = DFBAccessPattern::STRIDED,
            .tensix_consumer = false,
            .verify_data = false,
            .num_entries_override = 32,  // 32*256 = 8192 B > 16*256 = 4096 B backing -> FATAL
            .expect_attach_fatal = true,
        });
}

// =============================================================================
// Quasar-only tests (multi-producer / multi-consumer, explicit sync)
// =============================================================================

TEST_F(UnitMeshFixture, BorrowedMemoryDMDM2Sx4S) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Multi-producer DFB requires Quasar";
    }
    run_borrowed_memory_dfb_program(
        this->device(),
        NodeCoord{0, 0},
        {
            .num_entries = 16,
            .entry_size = 256,
            .num_producers = 2,
            .num_consumers = 4,
            .cap = DFBAccessPattern::STRIDED,
            .tensix_consumer = false,
            .verify_data = true,
        });
}

TEST_F(UnitMeshFixture, BorrowedMemoryDMDM4Sx2S) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Multi-producer DFB requires Quasar";
    }
    run_borrowed_memory_dfb_program(
        this->device(),
        NodeCoord{0, 0},
        {
            .num_entries = 16,
            .entry_size = 256,
            .num_producers = 4,
            .num_consumers = 2,
            .cap = DFBAccessPattern::STRIDED,
            .tensix_consumer = false,
            .verify_data = true,
        });
}

TEST_F(UnitMeshFixture, BorrowedMemoryDMTensix2Sx4B) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Multi-producer DFB requires Quasar";
    }
    run_borrowed_memory_dfb_program(
        this->device(),
        NodeCoord{0, 0},
        {
            .num_entries = 16,
            .entry_size = 256,
            .num_producers = 2,
            .num_consumers = 4,
            .cap = DFBAccessPattern::ALL,
            .tensix_consumer = true,
            .verify_data = false,
        });
}

}  // namespace tt::tt_metal
