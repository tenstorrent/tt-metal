// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DFB re-entry / entry-size / num-entries override runtime tests (legacy-only).

#include <gmock/gmock.h>

#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

namespace tt::tt_metal {

// size/num-entries override + re-entry harness
struct DfbSizeOverride {
    std::optional<uint32_t> entry_size = std::nullopt;
    std::optional<uint32_t> num_entries = std::nullopt;
};

static void run_dfb_size_override_test(
    distributed::MeshDevice& mesh_device,
    bool implicit_sync_param,
    uint32_t data_entry_size,   // bound-tensor page size == effective entry_size for every launch
    uint32_t entry_size_spec,   // DFB-declared entry_size
    uint32_t num_entries_spec,  // DFB-declared ring depth
    uint32_t workload,          // entries streamed (CTAs / entries_per_core)
    const std::vector<DfbSizeOverride>& launches,
    uint8_t num_producers = 1,
    uint8_t num_consumers = 1) {
    const bool implicit_sync = (mesh_device.arch() == ARCH::QUASAR) && implicit_sync_param;

    // Per-thread compile-time loop bounds; the strided kernels split `workload` across the threads
    // (ceiling division, with a runtime entries_per_core bound to skip the tail).
    const uint32_t entries_per_producer = (workload + num_producers - 1) / num_producers;
    const uint32_t entries_per_consumer = (workload + num_consumers - 1) / num_consumers;

    const DFBSpecName DFB_NAME{"dfb"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    const auto tensor_spec = make_flat_dram_tensor_spec(data_entry_size, workload);
    MeshTensor in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);
    MeshTensor out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    DataMovementHardwareConfig dm_producer_cfg;
    DataMovementHardwareConfig dm_consumer_cfg;
    if (mesh_device.arch() == ARCH::QUASAR) {
        dm_producer_cfg = DataMovementHardwareConfig{};
        dm_consumer_cfg = DataMovementHardwareConfig{};
    } else {
        dm_producer_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                },
        };
        dm_consumer_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_1,
                    .noc = NOC::NOC_1,
                },
        };
    }

    KernelSpec producer_spec{
        .unique_id = PRODUCER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer.cpp",
        .num_threads = num_producers,
        .dfb_bindings = {ProducerOf(DFB_NAME, "out")},
        .tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}},
        .compile_time_args =
            {{"num_entries_per_producer", entries_per_producer},
             {"implicit_sync", static_cast<uint32_t>(implicit_sync ? 1u : 0u)},
             {"num_producers", static_cast<uint32_t>(num_producers)}},
        .runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}},
        .hw_config = dm_producer_cfg,
    };
    KernelSpec consumer_spec{
        .unique_id = CONSUMER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer.cpp",
        .num_threads = num_consumers,
        .dfb_bindings = {{
            .dfb_spec_name = DFB_NAME,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::CONSUMER,
            .access_pattern = DFBAccessPattern::STRIDED,
        }},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}},
        .compile_time_args =
            {{"num_entries_per_consumer", entries_per_consumer},
             {"blocked_consumer", 0u},
             {"implicit_sync", static_cast<uint32_t>(implicit_sync ? 1u : 0u)},
             {"num_consumers", static_cast<uint32_t>(num_consumers)}},
        .runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}},
        .hw_config = dm_consumer_cfg,
    };
    // Implicit sync is gen2 only
    if (mesh_device.arch() == ARCH::QUASAR && !implicit_sync) {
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

    const CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));
    WorkUnitSpec wu{.name = "main", .kernels = {PRODUCER, CONSUMER}, .target_nodes = core_range_set};

    DataflowBufferSpec dfb_spec{
        .unique_id = DFB_NAME,
        .entry_size = entry_size_spec,
        .num_entries = num_entries_spec,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    ProgramSpec spec{
        .name = "dfb_size_override",
        .kernels = {producer_spec, consumer_spec},
        .dataflow_buffers = {dfb_spec},
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
        .work_units = {wu},
    };

    auto device_range = distributed::MeshCoordinateRange(mesh_device.shape());
    distributed::MeshWorkload mesh_workload;
    mesh_workload.add_program(device_range, Program(mesh_device, spec));
    Program& program = mesh_workload.get_programs().at(device_range);

    const auto input =
        tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 100, workload * data_entry_size / sizeof(uint32_t));

    const NodeCoord node{0, 0};
    uint32_t eff_entry_size = entry_size_spec;
    uint32_t eff_num_entries = num_entries_spec;

    for (const auto& step : launches) {
        if (step.entry_size.has_value()) {
            eff_entry_size = *step.entry_size;
        }
        if (step.num_entries.has_value()) {
            eff_num_entries = *step.num_entries;
        }
        // The bound tensors' page size is fixed, so the effective entry_size must match it each launch.
        ASSERT_EQ(eff_entry_size, data_entry_size)
            << "test setup error: effective entry_size must equal the bound tensor page size";

        ProgramRunArgs run_params;
        ProgramRunArgs::KernelRunArgs producer_params{.kernel = PRODUCER};
        producer_params.runtime_arg_values =
            MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", workload}});
        ProgramRunArgs::KernelRunArgs consumer_params{.kernel = CONSUMER};
        consumer_params.runtime_arg_values =
            MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", workload}});
        run_params.kernel_run_args = {producer_params, consumer_params};
        run_params.tensor_args = {{IN_TENSOR, TensorArgument{in_tensor}}, {OUT_TENSOR, TensorArgument{out_tensor}}};
        // At most one dfb_run_overrides entry per DFB; carry whichever of entry_size/num_entries is set.
        if (step.entry_size.has_value() || step.num_entries.has_value()) {
            run_params.dfb_run_overrides.push_back(
                {.dfb = DFB_NAME, .entry_size = step.entry_size, .num_entries = step.num_entries});
        }
        program.set_program_run_args(run_params);

        // Overrides are reflected in host-side state immediately.
        auto dfb = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle(*DFB_NAME));
        EXPECT_EQ(dfb->config.entry_size, eff_entry_size);
        EXPECT_EQ(dfb->config.num_entries, eff_num_entries);

        slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
        if (mesh_device.arch() == ARCH::QUASAR) {
            // TODO #38042: barrier not yet uplifted for Quasar; wait for the DRAM write to land.
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            std::vector<uint32_t> rdback;
            slow_dispatch::ReadFromBuffer(in_tensor.mesh_buffer(), rdback);
            tt_driver_atomics::mfence();
            ASSERT_EQ(rdback, input);
        }
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), mesh_workload, /*blocking=*/true);

        std::vector<uint32_t> output;
        slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
        EXPECT_EQ(output, input);
    }
}

// Gen1-only override / re-entry runtime tests (no 2.0 twin)
TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB_NumEntriesOverride_ReEntry) {
    run_dfb_size_override_test(
        this->device(),
        GetParam(),
        /*data_entry_size=*/64,
        /*entry_size_spec=*/64,
        /*num_entries_spec=*/8,
        /*workload=*/8,
        {DfbSizeOverride{}, DfbSizeOverride{.num_entries = 4}, DfbSizeOverride{.num_entries = 16}});
}

// entry_size override: the DFB is declared at entry_size=32, but the bound tensors
// use page size 64; the override raises entry_size to 64 (matching the tensors) before launch.
TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB_EntrySizeOverride) {
    run_dfb_size_override_test(
        this->device(),
        GetParam(),
        /*data_entry_size=*/64,
        /*entry_size_spec=*/32,
        /*num_entries_spec=*/8,
        /*workload=*/8,
        {DfbSizeOverride{.entry_size = 64}});
}

// Both parameters at once: entry_size 32->64 (tensors sized to 64) AND ring depth
// 8->4 in a single override, exercising base/limit recompute with simultaneously changed entry_size and
// capacity, plus reallocation for the new total_size.
TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB_BothOverride) {
    run_dfb_size_override_test(
        this->device(),
        GetParam(),
        /*data_entry_size=*/64,
        /*entry_size_spec=*/32,
        /*num_entries_spec=*/8,
        /*workload=*/8,
        {DfbSizeOverride{.entry_size = 64, .num_entries = 4}});
}

// Symmetric 3P/3C: ring 6 -> 12 (1 TC per side).
TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB_NumEntriesOverride_ReEntry_3Sx3S) {
    DFB_SKIP_IF_UNSUPPORTED(3, 3);
    run_dfb_size_override_test(
        this->device(),
        GetParam(),
        /*data_entry_size=*/64,
        /*entry_size_spec=*/64,
        /*num_entries_spec=*/6,
        /*workload=*/6,
        {DfbSizeOverride{}, DfbSizeOverride{.num_entries = 12}},
        /*num_producers=*/3,
        /*num_consumers=*/3);
}

// Asymmetric 1P/4C: ring 8 -> 16.
TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB_NumEntriesOverride_ReEntry_1Sx4S) {
    DFB_SKIP_IF_UNSUPPORTED(1, 4);
    run_dfb_size_override_test(
        this->device(),
        GetParam(),
        /*data_entry_size=*/64,
        /*entry_size_spec=*/64,
        /*num_entries_spec=*/8,
        /*workload=*/8,
        {DfbSizeOverride{}, DfbSizeOverride{.num_entries = 16}},
        /*num_producers=*/1,
        /*num_consumers=*/4);
}

// Asymmetric 4P/1C: ring 8 -> 16.
TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB_NumEntriesOverride_ReEntry_4Sx1S) {
    DFB_SKIP_IF_UNSUPPORTED(4, 1);
    run_dfb_size_override_test(
        this->device(),
        GetParam(),
        /*data_entry_size=*/64,
        /*entry_size_spec=*/64,
        /*num_entries_spec=*/8,
        /*workload=*/8,
        {DfbSizeOverride{}, DfbSizeOverride{.num_entries = 16}},
        /*num_producers=*/4,
        /*num_consumers=*/1);
}

// A DFB size override between two enqueues must reach the device, even when fast dispatch replays cached
// commands. A stale ring still passes data, so probe kernels report the config the device holds.
TEST_F(UnitMeshAnyDispatchFixture, DataflowBufferSizeOverrideReenqueue) {
    constexpr uint32_t extent_record_words = 8;
    constexpr uint32_t extent_record_bytes = extent_record_words * sizeof(uint32_t);
    constexpr uint32_t initial_entry_size = 1024;
    constexpr uint32_t initial_num_entries = 16;
    constexpr uint32_t override_entry_size = 2048;
    constexpr uint32_t override_num_entries = 8;

    distributed::MeshDevice& mesh_device = this->device();
    const NodeCoord node{0, 0};
    const CoreCoord core{0, 0};
    const DFBSpecName DFB_NAME{"dfb"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};

    DataMovementHardwareConfig producer_hw;
    if (mesh_device.arch() == ARCH::QUASAR) {
        producer_hw.config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = {DFB_NAME}};
    } else {
        producer_hw.config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{.processor = DataMovementProcessor::RISCV_0};
    }

    KernelSpec producer_spec{
        .unique_id = PRODUCER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_extent_probe_dm.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(DFB_NAME, "out")},
        .compile_time_args = {{"num_tc_snapshots", 1u}, {"rotate_tc", 0u}, {"credits_to_post", 0u}},
        .runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}},
        .hw_config = producer_hw,
    };
    KernelSpec consumer_spec{
        .unique_id = CONSUMER,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/dfb_extent_probe_compute.cpp",
        .num_threads = 1,
        .dfb_bindings = {{
            .dfb_spec_name = DFB_NAME,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::CONSUMER,
            .access_pattern = DFBAccessPattern::STRIDED,
        }},
        .compile_time_args =
            {{"num_tc_snapshots", 1u},
             {"rotate_tc", 0u},
             {"drain_producer_rotate_credits", 0u},
             {"drain_last_tc_credit", 0u},
             {"num_producers", 1u}},
        .runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}},
        .hw_config = ComputeHardwareConfig{},
    };

    ProgramSpec spec{
        .name = "dfb_size_override_reenqueue",
        .kernels = {producer_spec, consumer_spec},
        .dataflow_buffers = {{
            .unique_id = DFB_NAME,
            .entry_size = initial_entry_size,
            .num_entries = initial_num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,
        }},
        .work_units = {{.name = "main", .kernels = {PRODUCER, CONSUMER}, .target_nodes = node}},
    };

    const distributed::MeshCoordinateRange device_range(mesh_device.shape());
    distributed::MeshWorkload mesh_workload;
    mesh_workload.add_program(device_range, Program(mesh_device, spec));
    Program& program = mesh_workload.get_programs().at(device_range);

    const uint32_t producer_result_l1 = top_of_l1_scratch_addr(mesh_device, 2 * extent_record_bytes);
    const uint32_t consumer_result_l1 = producer_result_l1 + extent_record_bytes;

    ProgramRunArgs run_params;
    run_params.kernel_run_args = {
        {.kernel = PRODUCER,
         .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", producer_result_l1}})},
        {.kernel = CONSUMER,
         .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", consumer_result_l1}})},
    };

    // With one producer and one consumer, every arch reports the whole ring as local, with stride == entry_size:
    // {entry_size, stride_size, total_num_entries, total_size_bytes, local_num_entries, local_size_bytes,
    //  ring_span_bytes, ring_span_num_entries}.
    auto enqueue_and_expect_extent = [&](uint32_t entry_size, uint32_t num_entries) {
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), mesh_workload, /*blocking=*/true);
        const uint32_t total_size_bytes = entry_size * num_entries;
        const std::vector<uint32_t> expected = {
            entry_size,
            entry_size,
            num_entries,
            total_size_bytes,
            num_entries,
            total_size_bytes,
            total_size_bytes,
            num_entries};
        for (const uint32_t result_l1 : {producer_result_l1, consumer_result_l1}) {
            std::vector<uint32_t> record;
            slow_dispatch::ReadFromL1(mesh_device, core, result_l1, extent_record_bytes, record);
            EXPECT_EQ(record, expected) << (result_l1 == producer_result_l1 ? "producer" : "consumer");
        }
    };

    program.set_program_run_args(run_params);
    enqueue_and_expect_extent(initial_entry_size, initial_num_entries);

    run_params.dfb_run_overrides.push_back(
        {.dfb = DFB_NAME, .entry_size = override_entry_size, .num_entries = override_num_entries});
    program.set_program_run_args(run_params);
    enqueue_and_expect_extent(override_entry_size, override_num_entries);
}

// A DFB size override that Metal rejects must leave every DFB as it was, including a DFB that the same call had
// already resized. dfb_b sits right after dfb_a, so a ring that grows without a new layout runs into dfb_b.
TEST_F(UnitMeshAnyDispatchFixture, DataflowBufferRejectedSizeOverrideLeavesDfbUnchanged) {
    constexpr uint32_t extent_record_bytes = 8 * sizeof(uint32_t);
    constexpr uint32_t entry_size = 1024;
    constexpr uint32_t num_entries = 4;
    // A BLOCKED producer with block_size 2 feeding a STRIDED consumer needs an even num_entries.
    constexpr uint32_t rejected_num_entries = 5;

    distributed::MeshDevice& mesh_device = this->device();
    const NodeCoord node{0, 0};
    const CoreCoord core{0, 0};
    const DFBSpecName DFB_A{"dfb_a"};
    const DFBSpecName DFB_B{"dfb_b"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};

    DataMovementHardwareConfig producer_hw;
    if (mesh_device.arch() == ARCH::QUASAR) {
        producer_hw.config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = {DFB_A, DFB_B}};
    } else {
        producer_hw.config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{.processor = DataMovementProcessor::RISCV_0};
    }

    KernelSpec producer_spec{
        .unique_id = PRODUCER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_extent_probe_dm.cpp",
        .num_threads = 1,
        .dfb_bindings = {BlockedProducerOf(DFB_A, "out", /*block_size=*/2), ProducerOf(DFB_B, "b_out")},
        .compile_time_args = {{"num_tc_snapshots", 1u}, {"rotate_tc", 0u}, {"credits_to_post", 0u}},
        .runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}},
        .hw_config = producer_hw,
    };
    KernelSpec consumer_spec{
        .unique_id = CONSUMER,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/dfb_extent_probe_compute.cpp",
        .num_threads = 1,
        .dfb_bindings = {StridedConsumerOf(DFB_A, "in"), ConsumerOf(DFB_B, "b_in")},
        .compile_time_args =
            {{"num_tc_snapshots", 1u},
             {"rotate_tc", 0u},
             {"drain_producer_rotate_credits", 0u},
             {"drain_last_tc_credit", 0u},
             {"num_producers", 1u}},
        .runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}},
        .hw_config = ComputeHardwareConfig{},
    };

    ProgramSpec spec{
        .name = "dfb_rejected_size_override",
        .kernels = {producer_spec, consumer_spec},
        .dataflow_buffers =
            {{.unique_id = DFB_A,
              .entry_size = entry_size,
              .num_entries = num_entries,
              .data_format_metadata = tt::DataFormat::Float16_b},
             {.unique_id = DFB_B,
              .entry_size = entry_size,
              .num_entries = num_entries,
              .data_format_metadata = tt::DataFormat::Float16_b}},
        .work_units = {{.name = "main", .kernels = {PRODUCER, CONSUMER}, .target_nodes = node}},
    };

    const distributed::MeshCoordinateRange device_range(mesh_device.shape());
    distributed::MeshWorkload mesh_workload;
    mesh_workload.add_program(device_range, Program(mesh_device, spec));
    Program& program = mesh_workload.get_programs().at(device_range);

    const uint32_t producer_result_l1 = top_of_l1_scratch_addr(mesh_device, 2 * extent_record_bytes);
    const uint32_t consumer_result_l1 = producer_result_l1 + extent_record_bytes;

    ProgramRunArgs run_params;
    run_params.kernel_run_args = {
        {.kernel = PRODUCER,
         .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", producer_result_l1}})},
        {.kernel = CONSUMER,
         .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", consumer_result_l1}})},
    };
    program.set_program_run_args(run_params);

    // Enqueues the program and returns dfb_a's {total_num_entries, total_size_bytes} as the device sees them.
    auto enqueue_and_read_dfb_a_size = [&]() {
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), mesh_workload, /*blocking=*/true);
        std::vector<uint32_t> record;
        slow_dispatch::ReadFromL1(mesh_device, core, producer_result_l1, extent_record_bytes, record);
        return std::make_pair(record[2], record[3]);
    };
    const auto declared = std::make_pair(num_entries, num_entries * entry_size);
    EXPECT_EQ(enqueue_and_read_dfb_a_size(), declared);

    auto dfb_a = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle(*DFB_A));
    auto dfb_b = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle(*DFB_B));
    const uint32_t dfb_a_addr = dfb_a->uniform_alloc_addr();
    ASSERT_EQ(dfb_b->uniform_alloc_addr(), dfb_a_addr + num_entries * entry_size) << "dfb_b must follow dfb_a";

    auto expect_rejected_and_unchanged = [&](const ProgramRunArgs& rejected) {
        EXPECT_THAT(
            [&] { program.update_program_run_args(rejected); },
            ::testing::ThrowsMessage<std::runtime_error>(
                ::testing::HasSubstr("must be divisible by block_size * num_producers")));
        EXPECT_EQ(dfb_a->config.num_entries, num_entries);
        EXPECT_EQ(dfb_b->config.num_entries, num_entries);
        EXPECT_EQ(enqueue_and_read_dfb_a_size(), declared);
        EXPECT_EQ(dfb_a->uniform_alloc_addr(), dfb_a_addr);
    };

    ProgramRunArgs rejected;
    rejected.dfb_run_overrides.push_back({.dfb = DFB_A, .num_entries = rejected_num_entries});
    expect_rejected_and_unchanged(rejected);

    // The valid override of dfb_b comes first in the same call, so it must be undone too.
    rejected.dfb_run_overrides = {
        {.dfb = DFB_B, .num_entries = 2 * num_entries}, {.dfb = DFB_A, .num_entries = rejected_num_entries}};
    expect_rejected_and_unchanged(rejected);
}

}  // namespace tt::tt_metal
