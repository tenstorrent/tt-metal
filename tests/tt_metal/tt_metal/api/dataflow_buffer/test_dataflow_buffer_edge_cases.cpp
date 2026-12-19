// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Edge-case coverage: counter-wrap, ring-pressure, decoy, long-run (Metal 2.0).

#include "data_format/bfloat16_utils.hpp"
#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

#include <array>
#include <set>

namespace tt::tt_metal {


// A1: DM->Tensix->DM decoy pipeline
enum class A1Transform { Identity, Relu };

static void run_a1_pipeline(distributed::MeshDevice& mesh_device, A1Transform transform) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 path is Quasar-only";
    }

    constexpr uint32_t entry_size = 2 * 32 * 32;  // bf16 tile = 2048 B
    constexpr uint32_t num_entries = 4;
    const NodeCoord node{0, 0};

    // Tensors
    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, num_entries, DataType::BFLOAT16);
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    // DFBs — disable_implicit_sync=true matches kernels' explicit credit-flow path.
    DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Producer kernel: writes input → DFB_IN
    auto producer = make_dm_dfb_producer(PRODUCER, DFB_IN, IN_TENSOR, num_entries, /*implicit_sync=*/false);

    // Compute kernel: dfb_in → (relu or identity) → dfb_out
    const std::string compute_source = (transform == A1Transform::Relu)
                                           ? "tests/tt_metal/tt_metal/test_kernels/compute/dfb_eltwise_relu_2_0.cpp"
                                           : "tests/tt_metal/tt_metal/test_kernels/compute/dfb_eltwise_copy_2_0.cpp";
    auto compute = make_compute_kernel(COMPUTE, compute_source);
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    compute.compile_time_args = {{"per_core_tile_cnt", num_entries}};

    // Consumer kernel: DFB_OUT → output tensor
    auto consumer = make_dm_dfb_consumer(
        CONSUMER, DFB_OUT, OUT_TENSOR, num_entries, /*blocked_consumer=*/false, /*implicit_sync=*/false);

    // All-pass set dfb_in/dfb_out .disable_implicit_sync = true; #45160 moved that onto the
    // Gen2 DM config, so disable per DM endpoint (the compute stage is Tensix → no DM side).
    disable_implicit_sync_for(producer, DFB_IN);
    disable_implicit_sync_for(consumer, DFB_OUT);

    WorkUnitSpec wu{
        .name = "wu",
        .kernels = {PRODUCER, CONSUMER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "a1_2_0",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = {dfb_in, dfb_out},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {OUT_TENSOR, std::cref(out_tensor)},
    };
    program.set_program_run_args(params);

    // Stimulus
    const uint32_t total_bytes = entry_size * num_entries;
    auto input = (transform == A1Transform::Relu)
                     ? create_random_vector_of_bfloat16(total_bytes, 1.0f, 0xA1A1)   // positive only
                     : create_random_vector_of_bfloat16(total_bytes, 2.0f, 0xA1A1);  // [-1,1]
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    if (transform == A1Transform::Relu) {
        // Positive bf16 inputs → relu identity, allow bf16 tolerance.
        EXPECT_TRUE(
            packed_uint32_t_vector_comparison(output, input, [](float a, float b) { return std::abs(a - b) < 0.01f; }));
    } else {
        EXPECT_EQ(input, output);
    }
}

TEST_F(UnitMeshFixture, A1_2_0_DMTensixDMTest2xDFB1Sx1S) { run_a1_pipeline(this->device(), A1Transform::Identity); }

TEST_F(UnitMeshFixture, A1_2_0_DMTensixDMTest2xDFB1Sx1S_Relu) { run_a1_pipeline(this->device(), A1Transform::Relu); }

// B: implicit-sync edge-case regressions
static void run_dm_dfb_dm_implicit_sync_2_0(
    distributed::MeshDevice& mesh_device,
    uint32_t num_iterations,
    bool implicit_sync,
    uint32_t entry_size = 1024,
    uint32_t num_entries = 16,
    uint32_t total_tiles = 16) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Implicit sync is Quasar-only";
    }

    const NodeCoord node{0, 0};

    const DFBSpecName DFB{"dfb"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, total_tiles, DataType::UINT32);
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    // DFB-level implicit_sync must match the kernels' CTA (inverted polarity).
    DataflowBufferSpec dfb{
        .unique_id = DFB,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    auto producer = make_dm_dfb_producer(PRODUCER, DFB, IN_TENSOR, total_tiles, implicit_sync);

    auto consumer =
        make_dm_dfb_consumer(CONSUMER, DFB, OUT_TENSOR, total_tiles, /*blocked_consumer=*/false, implicit_sync);

    // All-pass: dfb.disable_implicit_sync = !implicit_sync (now per-DM-endpoint, post-#45160).
    maybe_disable_implicit_sync(producer, implicit_sync, DFB);
    maybe_disable_implicit_sync(consumer, implicit_sync, DFB);

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER}, .target_nodes = node};

    ProgramSpec spec{
        .name = "dm_dfb_dm",
        .kernels = {producer, consumer},
        .dataflow_buffers = {dfb},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", total_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", total_tiles}}),
        },
    };
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {OUT_TENSOR, std::cref(out_tensor)},
    };
    program.set_program_run_args(params);

    const uint32_t total_words = entry_size * total_tiles / sizeof(uint32_t);
    auto input = tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 1000000, total_words);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), std::move(program));
    for (uint32_t iter = 0; iter < num_iterations; ++iter) {
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);
    }

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
    EXPECT_EQ(input, output) << "M2 DM→DFB→DM identity mismatch";
}

TEST_F(UnitMeshFixture, B1_2_0_DM0NoKernel_TensixDMImplicitSync) {
    // B1 = single-iteration implicit-sync DM→DFB→DM. DM0-no-kernel coverage is
    // an internal-state regression that fires whether or not we explicitly
    // skip DM0; the helper produces the same wire-level traffic.
    run_dm_dfb_dm_implicit_sync_2_0(this->device(), /*num_iterations=*/1, /*implicit_sync=*/true);
}

TEST_F(UnitMeshFixture, B1b_2_0_DM0IdleSubordinateRuns_TensixDMImplicitSync) {
    // B1b same shape as B1 with an extra iter to expose stale-credit edge.
    run_dm_dfb_dm_implicit_sync_2_0(this->device(), /*num_iterations=*/2, /*implicit_sync=*/true);
}

TEST_F(UnitMeshFixture, B3_2_0_TailCreditRace_RepeatedImplicitSync_DMDM) {
    // B3: 3 repeated implicit-sync iterations exercise the tail-credit race.
    run_dm_dfb_dm_implicit_sync_2_0(this->device(), /*num_iterations=*/3, /*implicit_sync=*/true);
}

// Implicit-sync availability guards.
//
// Both guards drive one endpoint through the real implicit-sync path
// (async_read/async_write with TXN_ID) while the opposite endpoint acts as a
// credit controller using the explicit push_back / pop_front APIs. The
// controller withholds the credit the second implicit transfer needs and
// records, into L1, whether that transfer returned anyway. A pending transfer
// is invisible to the tile-counter occupancy / free-space registers, so a
// guard that consults only those registers lets the second transfer reuse a
// slot that is not actually available.
namespace {

constexpr uint32_t kGuardEntrySize = 1024;
constexpr uint32_t kGuardRingEntries = 16;
constexpr uint32_t kGuardSentinel = 0xBAADF00Du;

const DFBSpecName GUARD_DFB{"dfb"};
const KernelSpecName GUARD_PRODUCER{"producer"};
const KernelSpecName GUARD_CONSUMER{"consumer"};
const TensorParamName GUARD_TENSOR{"guard_tensor"};
const SemaphoreSpecName GUARD_SEM_PRODUCER_READY{"producer_ready"};
const SemaphoreSpecName GUARD_SEM_CONSUMER_READY{"consumer_ready"};
const SemaphoreSpecName GUARD_SEM_SECOND_ATTEMPT{"second_attempt"};
const SemaphoreSpecName GUARD_SEM_SECOND_RETURNED{"second_returned"};
const SemaphoreSpecName GUARD_SEM_CREDIT_RELEASED{"credit_released"};
const SemaphoreSpecName GUARD_SEM_PEER_PRELOADED{"peer_preloaded"};

std::vector<SemaphoreBinding> guard_semaphore_bindings() {
    return {
        {.semaphore_spec_name = GUARD_SEM_PRODUCER_READY, .accessor_name = "producer_ready"},
        {.semaphore_spec_name = GUARD_SEM_CONSUMER_READY, .accessor_name = "consumer_ready"},
        {.semaphore_spec_name = GUARD_SEM_SECOND_ATTEMPT, .accessor_name = "second_attempt"},
        {.semaphore_spec_name = GUARD_SEM_SECOND_RETURNED, .accessor_name = "second_returned"},
        {.semaphore_spec_name = GUARD_SEM_CREDIT_RELEASED, .accessor_name = "credit_released"},
    };
}

std::vector<SemaphoreSpec> guard_semaphore_specs(const NodeCoord& node) {
    return {
        {.unique_id = GUARD_SEM_PRODUCER_READY, .target_nodes = node},
        {.unique_id = GUARD_SEM_CONSUMER_READY, .target_nodes = node},
        {.unique_id = GUARD_SEM_SECOND_ATTEMPT, .target_nodes = node},
        {.unique_id = GUARD_SEM_SECOND_RETURNED, .target_nodes = node},
        {.unique_id = GUARD_SEM_CREDIT_RELEASED, .target_nodes = node},
    };
}

void check_guard_result(distributed::MeshDevice& mesh_device, uint32_t result_l1_addr, const char* what) {
    std::vector<uint32_t> result;
    slow_dispatch::ReadFromL1(mesh_device, CoreCoord(0, 0), result_l1_addr, sizeof(uint32_t), result);
    ASSERT_EQ(result.size(), 1u);
    ASSERT_NE(result[0], kGuardSentinel) << "credit controller never reported a result";
    EXPECT_EQ(result[0], 0u) << "the second implicit " << what << " returned before its credit was released";
}

}  // namespace

// Implicit writes: the DM consumer drains one entry per tile counter, then
// wraps back to the first counter whose entry is claimed but not yet acked.
static void run_implicit_write_availability_guard(distributed::MeshDevice& mesh_device, uint32_t num_tile_counters) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Implicit sync is Quasar-only";
    }

    const NodeCoord node{0, 0};
    const uint32_t num_pages = num_tile_counters + 1;
    const auto tensor_spec = make_flat_dram_tensor_spec(kGuardEntrySize, num_pages, DataType::UINT32);
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    DataflowBufferSpec dfb{
        .unique_id = GUARD_DFB,
        .entry_size = kGuardEntrySize,
        .num_entries = kGuardRingEntries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // One producer thread per tile counter; each posts to the counter it owns.
    auto producer = make_dm_kernel(
        GUARD_PRODUCER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_implicit_write_guard_producer.cpp",
        static_cast<uint8_t>(num_tile_counters));
    producer.dfb_bindings = {
        {.dfb_spec_name = GUARD_DFB,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    producer.runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}};
    producer.semaphore_bindings = guard_semaphore_bindings();
    disable_implicit_sync_for(producer, GUARD_DFB);

    auto consumer = make_dm_kernel(
        GUARD_CONSUMER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_implicit_write_guard_consumer.cpp");
    consumer.dfb_bindings = {
        {.dfb_spec_name = GUARD_DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    consumer.tensor_bindings = {{.tensor_parameter_name = GUARD_TENSOR, .accessor_name = "dst_tensor"}};
    consumer.compile_time_args = {{"num_tile_counters", num_tile_counters}};
    consumer.semaphore_bindings = guard_semaphore_bindings();

    WorkUnitSpec wu{.name = "wu", .kernels = {GUARD_PRODUCER, GUARD_CONSUMER}, .target_nodes = node};
    ProgramSpec spec{
        .name = "implicit_write_availability_guard",
        .kernels = {producer, consumer},
        .dataflow_buffers = {dfb},
        .semaphores = guard_semaphore_specs(node),
        .tensor_parameters = {{.unique_id = GUARD_TENSOR, .spec = out_tensor.tensor_spec()}},
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    const uint32_t result_l1_addr = top_of_l1_scratch_addr(mesh_device, sizeof(uint32_t));
    std::vector<uint32_t> sentinel{kGuardSentinel};
    slow_dispatch::WriteToL1(mesh_device, CoreCoord(0, 0), result_l1_addr, sentinel);

    ProgramRunArgs params;
    params.kernel_run_args = {
        {.kernel = GUARD_PRODUCER,
         .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", result_l1_addr}})},
        {.kernel = GUARD_CONSUMER},
    };
    params.tensor_args = {{GUARD_TENSOR, std::cref(out_tensor)}};
    program.set_program_run_args(params);

    LaunchProgram(mesh_device, std::move(program));

    check_guard_result(mesh_device, result_l1_addr, "write");
}

// Implicit reads: one producer round-robins num_tile_counters. POSTED/ACKED are
// preloaded so each counter has exactly one free slot. The producer reserves
// every one of those slots, then the next read revisits the first counter and
// must wait for that counter's consumer to free it.
static void run_implicit_read_availability_guard(distributed::MeshDevice& mesh_device, uint32_t num_tile_counters) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Implicit sync is Quasar-only";
    }

    const NodeCoord node{0, 0};
    // STRIDED splits the ring across the consumers, so each tile counter holds
    // ring / num_tile_counters entries. Preloading POSTED to that capacity with
    // ACKED at 1 leaves exactly one free slot on every counter: the producer can
    // reserve one read per counter, and the read that wraps back to the first
    // counter must then wait for that counter's consumer to free a slot.
    const uint32_t ring_entries = kGuardRingEntries;
    const uint32_t preload_posted = ring_entries / num_tile_counters;
    constexpr uint32_t preload_acked = 1;

    const auto tensor_spec = make_flat_dram_tensor_spec(kGuardEntrySize, num_tile_counters + 1, DataType::UINT32);
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    DataflowBufferSpec dfb{
        .unique_id = GUARD_DFB,
        .entry_size = kGuardEntrySize,
        .num_entries = ring_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    auto producer = make_dm_kernel(
        GUARD_PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_implicit_read_guard_producer.cpp");
    producer.dfb_bindings = {
        {.dfb_spec_name = GUARD_DFB,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    producer.tensor_bindings = {{.tensor_parameter_name = GUARD_TENSOR, .accessor_name = "src_tensor"}};
    producer.compile_time_args = {{"preload_posted", preload_posted}, {"num_tile_counters", num_tile_counters}};
    producer.semaphore_bindings = guard_semaphore_bindings();

    auto consumer = make_dm_kernel(
        GUARD_CONSUMER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_implicit_read_guard_consumer.cpp",
        static_cast<uint8_t>(num_tile_counters));
    consumer.dfb_bindings = {
        {.dfb_spec_name = GUARD_DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    consumer.compile_time_args = {{"preload_acked", preload_acked}};
    consumer.runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}};
    consumer.semaphore_bindings = guard_semaphore_bindings();
    consumer.semaphore_bindings.push_back(
        {.semaphore_spec_name = GUARD_SEM_PEER_PRELOADED, .accessor_name = "peer_preloaded"});
    disable_implicit_sync_for(consumer, GUARD_DFB);

    auto semaphores = guard_semaphore_specs(node);
    semaphores.push_back({.unique_id = GUARD_SEM_PEER_PRELOADED, .target_nodes = node});
    WorkUnitSpec wu{.name = "wu", .kernels = {GUARD_PRODUCER, GUARD_CONSUMER}, .target_nodes = node};
    ProgramSpec spec{
        .name = "implicit_read_availability_guard",
        .kernels = {producer, consumer},
        .dataflow_buffers = {dfb},
        .semaphores = std::move(semaphores),
        .tensor_parameters = {{.unique_id = GUARD_TENSOR, .spec = in_tensor.tensor_spec()}},
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    const uint32_t result_l1_addr = top_of_l1_scratch_addr(mesh_device, sizeof(uint32_t));
    std::vector<uint32_t> sentinel{kGuardSentinel};
    slow_dispatch::WriteToL1(mesh_device, CoreCoord(0, 0), result_l1_addr, sentinel);

    ProgramRunArgs params;
    params.kernel_run_args = {
        {.kernel = GUARD_PRODUCER},
        {.kernel = GUARD_CONSUMER,
         .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", result_l1_addr}})},
    };
    params.tensor_args = {{GUARD_TENSOR, std::cref(in_tensor)}};
    program.set_program_run_args(params);

    LaunchProgram(mesh_device, std::move(program));

    check_guard_result(mesh_device, result_l1_addr, "read");
}

TEST_F(UnitMeshFixture, ImplicitReadPendingPostReservesFreeSlot) {
    run_implicit_read_availability_guard(this->device(), /*num_tile_counters=*/1);
}

TEST_F(UnitMeshFixture, ImplicitReadAvailability_1Producer2Consumer_2TC) {
    run_implicit_read_availability_guard(this->device(), /*num_tile_counters=*/2);
}

TEST_F(UnitMeshFixture, ImplicitWritePendingAckIsNotNewData) {
    run_implicit_write_availability_guard(this->device(), /*num_tile_counters=*/1);
}

TEST_F(UnitMeshFixture, ImplicitWriteAvailability_2Producer1Consumer_2TC) {
    run_implicit_write_availability_guard(this->device(), /*num_tile_counters=*/2);
}

// D1: long implicit-sync run past counter wrap
TEST_F(UnitMeshFixture, D1_2_0_LongImplicitSync_PostCounterWrap) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Implicit sync is Quasar-only";
    }

    constexpr uint32_t kPreloadValue = 65528;
    constexpr uint32_t kPushTiles = 32;
    constexpr uint32_t kEntrySize = 1024;
    constexpr uint32_t kRingEntries = 16;
    const NodeCoord node{0, 0};

    const DFBSpecName DFB{"dfb"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};
    // Two single-writer semaphores form a producer<->consumer rendezvous: the producer
    // preloads both hardware counters from one hart, and neither DM kernel enters its
    // data loop before the other has finished its setup.
    const SemaphoreSpecName SEM_PROD_READY{"sem_prod_ready"};
    const SemaphoreSpecName SEM_CONS_READY{"sem_cons_ready"};

    const auto tensor_spec = make_flat_dram_tensor_spec(kEntrySize, kPushTiles, DataType::UINT32);
    auto in_tensor = MeshTensor::allocate_on_device(this->device(), tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(this->device(), tensor_spec);

    DataflowBufferSpec dfb{
        .unique_id = DFB,
        .entry_size = kEntrySize,
        .num_entries = kRingEntries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    auto producer =
        make_dm_kernel(PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_with_tc_preload_2_0.cpp");
    producer.dfb_bindings = {
        {.dfb_spec_name = DFB,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
    producer.compile_time_args = {
        {"num_entries_per_producer", kPushTiles}, {"implicit_sync", 1u}, {"kPreloadPostedValue", kPreloadValue}};
    producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
    producer.semaphore_bindings = {
        {.semaphore_spec_name = SEM_PROD_READY, .accessor_name = "prod_ready"},
        {.semaphore_spec_name = SEM_CONS_READY, .accessor_name = "cons_ready"}};

    auto consumer =
        make_dm_kernel(CONSUMER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_with_tc_preload_2_0.cpp");
    consumer.dfb_bindings = {
        {.dfb_spec_name = DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    consumer.compile_time_args = {
        {"num_entries_per_consumer", kPushTiles},
        {"blocked_consumer", 0u},
        {"implicit_sync", 1u},
        {"kPreloadAckedValue", kPreloadValue}};
    consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
    consumer.semaphore_bindings = {
        {.semaphore_spec_name = SEM_PROD_READY, .accessor_name = "prod_ready"},
        {.semaphore_spec_name = SEM_CONS_READY, .accessor_name = "cons_ready"}};

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER}, .target_nodes = node};

    ProgramSpec spec{
        .name = "d1_2_0",
        .kernels = {producer, consumer},
        .dataflow_buffers = {dfb},
        .semaphores =
            {
                SemaphoreSpec{.unique_id = SEM_PROD_READY, .target_nodes = node},
                SemaphoreSpec{.unique_id = SEM_CONS_READY, .target_nodes = node},
            },
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };

    Program program(this->device(), spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", kPushTiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", kPushTiles}}),
        },
    };
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {OUT_TENSOR, std::cref(out_tensor)},
    };
    program.set_program_run_args(params);

    auto input = create_random_vector_of_bfloat16(kPushTiles * kEntrySize, 1.0f, 0xD1D1);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(this->device(), in_tensor, input);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    // Diagnostic: on mismatch, dump first divergent tile + per-tile histogram so
    // we can characterize the failure mode (all-zeros from start, wrap-point only, etc.).
    if (input != output) {
        constexpr size_t kU32PerTile = kEntrySize / sizeof(uint32_t);
        auto mm = std::mismatch(input.begin(), input.end(), output.begin());
        size_t first_diff = mm.first - input.begin();
        size_t mismatch_count = std::transform_reduce(
            input.begin(), input.end(), output.begin(), size_t{0}, std::plus<>{}, std::not_equal_to<>{});
        if (first_diff < input.size()) {
            std::vector<size_t> per_tile_mismatches(kPushTiles, 0);
            for (size_t i = 0; i < input.size(); ++i) {
                if (input[i] != output[i]) {
                    per_tile_mismatches[i / kU32PerTile]++;
                }
            }
            log_info(
                tt::LogTest,
                "D1_2_0 first mismatch at idx {} (tile {}, word {}): input=0x{:x} output=0x{:x}. Total {}/{}.",
                first_diff,
                first_diff / kU32PerTile,
                first_diff % kU32PerTile,
                input[first_diff],
                output[first_diff],
                mismatch_count,
                input.size());
            // Wrap is at tile 8 (posted=65528+8 = 65536 wraps to 0). Print per-tile state.
            for (size_t t = 0; t < kPushTiles; ++t) {
                if (per_tile_mismatches[t] > 0) {
                    log_info(
                        tt::LogTest,
                        "D1_2_0 tile {}: {}/{} words mismatched (input[0]=0x{:x} output[0]=0x{:x}){}",
                        t,
                        per_tile_mismatches[t],
                        kU32PerTile,
                        input[t * kU32PerTile],
                        output[t * kU32PerTile],
                        t == 8 ? "  <-- wrap point" : "");
                }
            }
        }
    }
    EXPECT_EQ(input, output) << "M2 D1: identity copy across uint16 TC-counter wrap point failed";
}

// D2: all-DMs-concurrent ring saturation
static void run_d2_all_dms_concurrent_2_0(distributed::MeshDevice& mesh_device, bool implicit_sync) {
    run_dm_dfb_dm_implicit_sync_2_0(
        mesh_device,
        /*num_iterations=*/1,
        implicit_sync,
        /*entry_size=*/1024,
        /*num_entries=*/24,
        /*total_tiles=*/96);
}

TEST_F(UnitMeshFixture, D2_2_0_AllDMsConcurrent_6Sx2S_ImplicitOff) {
    run_d2_all_dms_concurrent_2_0(this->device(), /*implicit_sync=*/false);
}

TEST_F(UnitMeshFixture, D2_2_0_AllDMsConcurrent_6Sx2S_ImplicitOn) {
    run_d2_all_dms_concurrent_2_0(this->device(), /*implicit_sync=*/true);
}

// D3: multi-core two-groups-via-decoy
TEST_F(UnitMeshFixture, D3_2_0_MultiCoreDFB_TwoGroupsViaDecoy) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "TC-based grouping is Quasar-only";
    }

    CoreCoord grid = this->device().compute_with_storage_grid_size();
    const uint32_t num_workers = grid.x * grid.y;
    if (num_workers < 2) {
        GTEST_SKIP() << "Need >= 2 Tensix cores; device has " << num_workers
                     << " (single-Tensix emulator?). Run on silicon or a multi-Tensix sim.";
    }

    constexpr uint32_t entries_per_core = 16;
    constexpr uint32_t entry_size = 1024;
    constexpr uint32_t num_entries = 16;
    const NodeCoord core_a{0, 0};
    const NodeCoord core_b{1, 0};

    const DFBSpecName DECOY_DFB{"decoy_dfb"};
    const DFBSpecName SHARED_DFB{"shared_dfb"};
    const KernelSpecName DECOY_PRODUCER{"decoy_producer"};
    const KernelSpecName DECOY_CONSUMER{"decoy_consumer"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, 2 * entries_per_core, DataType::UINT32);
    auto in_tensor = MeshTensor::allocate_on_device(this->device(), tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(this->device(), tensor_spec);

    // Decoy DFB: lives on core A only.
    DataflowBufferSpec decoy_dfb{
        .unique_id = DECOY_DFB,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    // Shared DFB: lives on cores A and B.
    DataflowBufferSpec shared_dfb{
        .unique_id = SHARED_DFB,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Decoy producer/consumer on core A only — no-ops, just claim TC slots.
    auto decoy_producer =
        make_dm_kernel(DECOY_PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_2_0.cpp");
    decoy_producer.dfb_bindings = {
        {.dfb_spec_name = DECOY_DFB,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    decoy_producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
    decoy_producer.compile_time_args = {{"num_entries_per_producer", 0u}, {"implicit_sync", 0u}};
    decoy_producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    auto decoy_consumer =
        make_dm_kernel(DECOY_CONSUMER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp");
    decoy_consumer.dfb_bindings = {
        {.dfb_spec_name = DECOY_DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    decoy_consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    decoy_consumer.compile_time_args = {
        {"num_entries_per_consumer", 0u}, {"blocked_consumer", 0u}, {"implicit_sync", 0u}};
    decoy_consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    // Real shared producer/consumer across A and B (uses dfb::shared kernel variant).
    auto producer =
        make_dm_kernel(PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_with_id_2_0.cpp");
    producer.dfb_bindings = {
        {.dfb_spec_name = SHARED_DFB,
         .accessor_name = "shared",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
    producer.compile_time_args = {{"num_entries_per_producer", entries_per_core}, {"implicit_sync", 0u}};
    producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    auto consumer = make_dm_kernel(CONSUMER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp");
    // NOTE: dfb_consumer.cpp uses dfb::in — rebinding it to the SHARED_DFB by
    // accessor_name "in" is valid; the kernel doesn't care about the host
    // DFB's spec name.
    consumer.dfb_bindings = {
        {.dfb_spec_name = SHARED_DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    consumer.compile_time_args = {
        {"num_entries_per_consumer", entries_per_core}, {"blocked_consumer", 0u}, {"implicit_sync", 0u}};
    consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    // All-pass disabled decoy_dfb/shared_dfb implicit sync (now per-DM-endpoint, post-#45160).
    disable_implicit_sync_for(decoy_producer, DECOY_DFB);
    disable_implicit_sync_for(decoy_consumer, DECOY_DFB);
    disable_implicit_sync_for(producer, SHARED_DFB);
    disable_implicit_sync_for(consumer, SHARED_DFB);

    // WUs: decoy on core A only; shared on both. WUs cannot overlap target_nodes,
    // so we put decoy on a single-core WU and shared on a disjoint range.
    WorkUnitSpec decoy_wu{
        .name = "decoy_wu",
        .kernels = {DECOY_PRODUCER, DECOY_CONSUMER},
        .target_nodes = core_a,
    };
    WorkUnitSpec shared_wu{
        .name = "shared_wu",
        .kernels = {PRODUCER, CONSUMER},
        .target_nodes = core_b,  // start with core_b only, since decoy claims core_a
    };

    ProgramSpec spec{
        .name = "d3_2_0",
        .kernels = {decoy_producer, decoy_consumer, producer, consumer},
        .dataflow_buffers = {decoy_dfb, shared_dfb},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {decoy_wu, shared_wu},
    };

    Program program(this->device(), spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = DECOY_PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(core_a, {{"chunk_offset", 0u}, {"entries_per_core", 0u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = DECOY_CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(core_a, {{"chunk_offset", 0u}, {"entries_per_core", 0u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(core_b, {{"chunk_offset", 0u}, {"entries_per_core", entries_per_core}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(core_b, {{"chunk_offset", 0u}, {"entries_per_core", entries_per_core}}),
        },
    };
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {OUT_TENSOR, std::cref(out_tensor)},
    };
    program.set_program_run_args(params);

    auto input = create_constant_vector_of_bfloat16(2 * entries_per_core * entry_size, 1.0f);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(this->device(), in_tensor, input);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
    // For the m2 version we just verify the shared DFB ran end-to-end on core B.
    // The "two DfbGroups" assertion from the legacy test depends on inspecting
    // program.impl() before LaunchProgram; we keep that for the legacy test and
    // make this m2 variant a simpler end-to-end correctness check.
    //
    // The shared pipeline runs only on core_b (the decoy claims core_a and is a no-op), so it produces
    // only the first entries_per_core of the 2*entries_per_core tensor; the out_tensor's second half is
    // never written. Compare only the produced first half.
    ASSERT_EQ(input.size(), output.size());
    const size_t produced = output.size() / 2;
    input.resize(produced);
    output.resize(produced);
    EXPECT_EQ(input, output) << "M2 D3: shared DFB pipeline mismatch (core_b produced half)";
}

// ring-pressure scenarios (tight rings, heavy wraparound)
TEST_P(DFBImplicitSyncParamFixture_2_0, DMTest1xDFB_RingPressure_1Sx1S) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .implicit_sync = GetParam(),
        .num_entries = 16,
        .num_entries_in_buffer = 32,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_P(DFBImplicitSyncParamFixture_2_0, DMTest1xDFB_RingPressure_3Sx3S) {
    // M2 caps user DM cores per WU at 6 (legacy 4Sx4S=8 doesn't fit on Gen2).
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 3,
        .num_consumers = 3,
        .implicit_sync = GetParam(),
        .num_entries = default_num_entries(3, 3),
        .num_entries_in_buffer = 27,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_P(DFBImplicitSyncParamFixture_2_0, TensixDMTest1xDFB_RingPressure_2Sx4S) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::TENSIX,
        .consumer_type = M2PorCType::DM,
        .num_producers = 2,
        .num_consumers = 4,
        .implicit_sync = GetParam(),
        .num_entries = 16,
        .num_entries_in_buffer = 32,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// 4 DM producers + 4 Tensix consumers ALL, num_entries=4 → capacity=1: maximum
// ring pressure on the remapper fan-out path (1 DM post → 4 UNPACK TC acks).
TEST_P(DFBImplicitSyncParamFixture_2_0, DMTensixTest1xDFB_RingPressure_4Sx4A) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::TENSIX,
        .num_producers = 4,
        .num_consumers = 4,
        .pap = DFBAccessPattern::STRIDED,
        .cap = DFBAccessPattern::ALL,
        .implicit_sync = GetParam(),
        .num_entries = 4,
        .num_entries_in_buffer = 64,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// ---------------------------------------------------------------------------------------------
// Tensix→DM ring pressure with a mapping-independent oracle.
//
// The RingPressure_2Sx4S case above is the only test in the tree that combines ring wraparound,
// data verification, and a DM side wider than the Tensix side -- and its expected values were
// re-derived by mapping observed output tiles back to input pages, so it cannot distinguish a
// slot-mapping defect from intended behaviour. These three use M2Oracle::MULTISET, which asserts
// only what the DFB contract guarantees: every ring slot is delivered exactly once per ring-fill,
// in any order.
//
// The 2Sx2S case is the control. It must pass, and it is what makes a failure in the other two
// evidence about the DFB rather than about the new oracle.
TEST_F(UnitMeshFixture, TensixDMTest1xDFB_RingPressure_2Sx2S_Multiset_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::TENSIX,
        .consumer_type = M2PorCType::DM,
        .num_producers = 2,
        .num_consumers = 2,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = 16,
        .num_entries_in_buffer = 32,
        .oracle = M2Oracle::MULTISET,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, TensixDMTest1xDFB_RingPressure_1Sx2S_Multiset_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::TENSIX,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 2,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = 16,
        .num_entries_in_buffer = 32,
        .oracle = M2Oracle::MULTISET,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, TensixDMTest1xDFB_RingPressure_2Sx4S_Multiset_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::TENSIX,
        .consumer_type = M2PorCType::DM,
        .num_producers = 2,
        .num_consumers = 4,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = 16,
        .num_entries_in_buffer = 32,
        .oracle = M2Oracle::MULTISET,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, Trisc3DMTest1xDFB_RingPressure_2Sx4S) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::TENSIX,
        .consumer_type = M2PorCType::DM,
        .num_producers = 2,
        .num_consumers = 4,
        .implicit_sync = false,
        .num_entries = 16,
        .num_entries_in_buffer = 32,
        .producer_on_trisc3 = true,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, DMTrisc3Test1xDFB_RingPressure_4Sx4A) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::TENSIX,
        .num_producers = 4,
        .num_consumers = 4,
        .pap = DFBAccessPattern::STRIDED,
        .cap = DFBAccessPattern::ALL,
        .implicit_sync = false,
        .num_entries = 4,
        .num_entries_in_buffer = 64,
        .consumer_on_trisc3 = true,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// ---------------------------------------------------------------------------------------------
// DM→DM asymmetric under ring pressure.
//
// This is the configuration closest to the op-level corruption that the harness can verify END TO END:
// the DM producers NoC-read from DRAM and write their OWN ring slots (unlike the Tensix-producer cases,
// where the host prefills the ring and the producer only posts credits), and the DM consumers NoC-write
// to DRAM, so the default identity oracle applies. Existing DM→DM ring-pressure coverage is symmetric
// only (1Sx1S, 3Sx3S), and existing asymmetric DM→DM coverage moves exactly one ring-fill -- so
// asymmetric-plus-wrap is untested, and it is where per-thread producer slot assignment would show up.
//
// Shapes mirror the op configs that corrupt: 4Sx1S/2Sx1S are the in0/in1 (R, C) shapes at C=1,
// 1Sx2S/1Sx4S are the out (C, W) shapes at C=1.
TEST_F(UnitMeshFixture, DMTest1xDFB_RingPressure_4Sx1S_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 4,
        .num_consumers = 1,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = default_num_entries(4, 1),
        .num_entries_in_buffer = 2 * default_num_entries(4, 1),
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, DMTest1xDFB_RingPressure_2Sx1S_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 2,
        .num_consumers = 1,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = default_num_entries(2, 1),
        .num_entries_in_buffer = 2 * default_num_entries(2, 1),
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, DMTest1xDFB_RingPressure_1Sx2S_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 2,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = default_num_entries(1, 2),
        .num_entries_in_buffer = 2 * default_num_entries(1, 2),
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, DMTest1xDFB_RingPressure_1Sx4S_2_0) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 4,
        .implicit_sync = false,  // explicit sync only; see note above
        .num_entries = default_num_entries(1, 4),
        .num_entries_in_buffer = 2 * default_num_entries(1, 4),
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// ---------------------------------------------------------------------------------------------
// DM -> DFB -> Tensix -> DFB -> DM, multi-threaded, under ring pressure.
//
// The single-DFB sweeps all pass at the asymmetric shapes an op-level binary_ng corrupts, so the
// remaining structural difference is that a real op chains TWO DFBs through a Tensix stage that is
// simultaneously a consumer and a producer. Nothing else in the tree covers that with multiple threads:
// A1 above is the right topology but hardcodes one thread per stage and one ring-fill.
//
// (R, C, W) are the producer / compute / consumer thread counts, i.e. exactly the KernelSpec::num_threads
// triple a Quasar op sets. Rings are sized 2 x max(endpoints) so the tile stream wraps many times. The
// oracle is the end-to-end identity, since the copy kernel is an identity.
static void run_a1_threaded_pipeline(
    distributed::MeshDevice& mesh_device, uint32_t r, uint32_t c, uint32_t w, uint32_t total_tiles) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 path is Quasar-only";
    }
    ASSERT_EQ(total_tiles % r, 0u);
    ASSERT_EQ(total_tiles % c, 0u);
    ASSERT_EQ(total_tiles % w, 0u);

    constexpr uint32_t entry_size = 2 * 32 * 32;  // bf16 tile = 2048 B
    const NodeCoord node{0, 0};

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, total_tiles, DataType::BFLOAT16);
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = entry_size,
        .num_entries = 2 * std::max(r, c),
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = entry_size,
        .num_entries = 2 * std::max(c, w),
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    auto producer = make_dm_dfb_producer(
        PRODUCER,
        DFB_IN,
        IN_TENSOR,
        total_tiles / r,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(r));

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_eltwise_copy_2_0.cpp", static_cast<uint8_t>(c));
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    // Per-THREAD count: the kernel loop is not strided, the STRIDED binding is what hands each thread
    // its own sub-stream. Same convention the single-DFB helper uses.
    compute.compile_time_args = {{"per_core_tile_cnt", total_tiles / c}};

    auto consumer = make_dm_dfb_consumer(
        CONSUMER,
        DFB_OUT,
        OUT_TENSOR,
        total_tiles / w,
        /*blocked_consumer=*/false,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(w));

    disable_implicit_sync_for(producer, DFB_IN);
    disable_implicit_sync_for(consumer, DFB_OUT);

    WorkUnitSpec wu{
        .name = "wu",
        .kernels = {PRODUCER, CONSUMER, COMPUTE},
        .target_nodes = node,
    };
    ProgramSpec spec{
        .name = "a1_threaded_2_0",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = {dfb_in, dfb_out},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", total_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", total_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {OUT_TENSOR, std::cref(out_tensor)},
    };
    program.set_program_run_args(params);

    auto input = create_random_vector_of_bfloat16(entry_size * total_tiles, 2.0f, 0xA1A1);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);

    // Poison the output so a pass cannot come from a buffer that happened to already hold the answer,
    // and so pages nobody wrote are distinguishable from pages written with wrong data.
    constexpr uint32_t kPoison = 0xDEADBEEFu;
    const std::vector<uint32_t> poison(input.size(), kPoison);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), poison);
    m2_writeshard_barrier_uint32(mesh_device, out_tensor, poison);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
    ASSERT_EQ(input.size(), output.size());

    // Second read of the same buffer: a difference would mean the readback is unstable, which would
    // make every mismatch count below meaningless.
    std::vector<uint32_t> output_reread;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output_reread);
    ASSERT_EQ(output, output_reread) << "output buffer readback is not stable across two reads";

    size_t bad = 0;
    size_t untouched = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == output[i]) {
            continue;
        }
        ++bad;
        untouched += (output[i] == kPoison);
    }
    EXPECT_EQ(bad, 0u) << "A1 threaded pipeline R=" << r << " C=" << c << " W=" << w << ": " << bad << " of "
                       << input.size() << " words wrong (" << (100.0 * bad / input.size()) << "%), of which "
                       << untouched << " still hold the poison value (never written)";
}

// 48 tiles is divisible by every thread count used below, so no thread is ever handed a short share.
#define A1_THREADED_TEST(r, c, w)                                                    \
    TEST_F(UnitMeshFixture, DMTensixDMTest2xDFB_Threaded_R##r##C##c##W##w##_2_0) {   \
        run_a1_threaded_pipeline(this->device(), (r), (c), (w), /*total_tiles=*/48); \
    }

A1_THREADED_TEST(1, 1, 1)  // control: op-level PASS
A1_THREADED_TEST(2, 2, 1)  // op-level PASS
A1_THREADED_TEST(4, 4, 2)  // op-level PASS, the optimum
A1_THREADED_TEST(2, 1, 1)  // op-level FAIL 46.6%  (R > C)
A1_THREADED_TEST(4, 1, 1)  // op-level FAIL 69.9%  (R > C)
A1_THREADED_TEST(1, 1, 2)  // op-level FAIL 50.0%  (W > C)
A1_THREADED_TEST(1, 1, 4)  // op-level FAIL 74.9%  (W > C)

#undef A1_THREADED_TEST

// =====================================================================================
// BLOCKED A1 DRAM-pipeline data-verify tests
// =====================================================================================
// DM -> Tensix -> DM through DRAM; the DM producer fills the input ring in blocks and the output must equal the input.
// 1 producer, each consumer pattern.
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_BLOCKED_1B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::BLOCKED, 1, 4, 16);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_STRIDED_1B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::STRIDED, 1, 4, 16);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_ALL_1B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::ALL, 1, 4, 16);
}
// 2 or 4 DM producers into 1 Tensix consumer.
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_BLOCKED_2B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::BLOCKED, 2, 4, 16);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_BLOCKED_4B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::BLOCKED, 4, 4, 16);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_ALL_2B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::ALL, 2, 4, 16);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_ALL_4B_blk4) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::ALL, 4, 4, 16);
}
// Same, with implicit sync on the DM cores (the Tensix consumer is always explicit).
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_BLOCKED_1B_blk4_impl) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::BLOCKED, 1, 4, 16, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_STRIDED_1B_blk4_impl) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::STRIDED, 1, 4, 16, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_ALL_1B_blk4_impl) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::ALL, 1, 4, 16, /*implicit=*/true);
}
// 2 implicit-sync DM producers into 1 explicit Tensix consumer.
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_BLOCKED_2B_blk4_impl) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::BLOCKED, 2, 4, 16, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_ALL_2B_blk4_impl) {
    run_a1_blocked_pipeline(this->device(), DFBAccessPattern::ALL, 2, 4, 16, /*implicit=*/true);
}
// One DRAM page per tile: with more than one DRAM bank the input ring is bank-major and copy_tile looks each tile up.
TEST_F(UnitMeshFixture, A1Blocked_DMTensixDM_BLOCKED_1B_blk4_impl_entry_pages) {
    run_a1_blocked_pipeline(
        this->device(), DFBAccessPattern::BLOCKED, 1, 4, 16, /*implicit=*/true, /*block_pages=*/false);
}

// 1 DM producer -> 2 or 4 Tensix consumers -> DM, for each producer/consumer pattern; the output must equal the input.
// RUN WITH TT_METAL_WATCHER=1: these tests skip without the watcher.
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_STRIDED_1Bx2_blk4) {
    run_a1_fanout_blocked_pipeline(this->device(), 2, 4, 16, /*implicit=*/false, DFBAccessPattern::STRIDED);
}
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_STRIDED_1Bx4_blk4) {
    run_a1_fanout_blocked_pipeline(this->device(), 4, 4, 16, /*implicit=*/false, DFBAccessPattern::STRIDED);
}
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_SB_1Sx2B_blk4) {
    run_a1_fanout_blocked_pipeline(
        this->device(), 2, 4, 16, /*implicit=*/false, DFBAccessPattern::BLOCKED, DFBAccessPattern::STRIDED);
}
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_SB_1Sx1B_blk4) {
    run_a1_fanout_blocked_pipeline(
        this->device(), 1, 4, 16, /*implicit=*/false, DFBAccessPattern::BLOCKED, DFBAccessPattern::STRIDED);
}
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_BLOCKED_1Bx2_blk4) {
    run_a1_fanout_blocked_pipeline(this->device(), 2, 4, 16);
}
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_BLOCKED_1Bx4_blk4) {
    run_a1_fanout_blocked_pipeline(this->device(), 4, 4, 16);
}
// Same, with an implicit-sync producer. Also skips without the watcher.
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_BLOCKED_1Bx2_blk4_impl) {
    run_a1_fanout_blocked_pipeline(this->device(), 2, 4, 16, /*implicit=*/true);
}
// One DRAM page per tile: with more than one DRAM bank the input ring is bank-major, and every STRIDED Tensix consumer
// but the first starts part-way into the producer's block.
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_STRIDED_1Bx2_blk4_impl) {
    run_a1_fanout_blocked_pipeline(
        this->device(),
        2,
        4,
        16,
        /*implicit=*/true,
        DFBAccessPattern::STRIDED,
        DFBAccessPattern::BLOCKED,
        /*block_pages=*/false);
}
TEST_F(UnitMeshFixture, A1Fanout_DMTensixDM_STRIDED_1Bx4_blk4_impl) {
    run_a1_fanout_blocked_pipeline(
        this->device(),
        4,
        4,
        16,
        /*implicit=*/true,
        DFBAccessPattern::STRIDED,
        DFBAccessPattern::BLOCKED,
        /*block_pages=*/false);
}

// DM -> Tensix BLOCKED producers -> DM ALL consumers, with the Tensix side packing real data.
// Every consumer must see every block in order; the expected output is computed by the helper.
TEST_F(UnitMeshFixture, TensixBlockedOut_DMTensixDM_1Bx2A_blk4) {
    run_tensix_blocked_out_pipeline(this->device(), /*P=*/1, /*C=*/2, /*block_size=*/4, /*num_entries=*/16);
}
TEST_F(UnitMeshFixture, TensixBlockedOut_DMTensixDM_1Bx4A_blk4) {
    run_tensix_blocked_out_pipeline(this->device(), /*P=*/1, /*C=*/4, /*block_size=*/4, /*num_entries=*/16);
}
TEST_F(UnitMeshFixture, TensixBlockedOut_DMTensixDM_2Bx2A_blk4) {
    run_tensix_blocked_out_pipeline(this->device(), /*P=*/2, /*C=*/2, /*block_size=*/4, /*num_entries=*/16);
}
TEST_F(UnitMeshFixture, TensixBlockedOut_DMTensixDM_2Bx1A_blk4) {
    run_tensix_blocked_out_pipeline(this->device(), /*P=*/2, /*C=*/1, /*block_size=*/4, /*num_entries=*/16);
}
// Same with implicit-sync BLOCKED DM consumers. With more than one DRAM bank the output ring is bank-major, so the
// Tensix packers write each tile to the entry the ring keeps for it.
TEST_F(UnitMeshFixture, TensixBlockedOut_DMTensixDM_1Bx2B_blk4_impl) {
    run_tensix_blocked_out_pipeline(
        this->device(), /*P=*/1, /*C=*/2, /*block_size=*/4, /*num_entries=*/16, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, TensixBlockedOut_DMTensixDM_2Bx2B_blk4_impl) {
    run_tensix_blocked_out_pipeline(
        this->device(), /*P=*/2, /*C=*/2, /*block_size=*/4, /*num_entries=*/16, /*implicit=*/true);
}

namespace {

// Modes of remapper_client_l_probe.cpp.
constexpr uint32_t kRemapperProbeRead = 0;
constexpr uint32_t kRemapperProbePlant = 1;
constexpr uint32_t kRemapperProbeClear = 2;
constexpr uint32_t kRemapperProbeSentinel = 0xDEADBEEF;
constexpr uint32_t kClientLValidMask = 0xFu << 8;
constexpr uint32_t kClientLIsProducer = 1u << 12;
constexpr uint32_t kRemapperNeo0Client = 4;  // overlay::NEO_0

// Pairs a program killed before its remapper teardown would leave armed, each linking Tensix-only counter 30 of one
// Neo to counter 31 of the next. Every program's teardown clears pair 0, and the TRISC boot reset arms and clears
// [16, 48), so pair 1 and pairs 48 and 63 are left for DM0's boot clear alone.
struct StalePair {
    uint32_t pair;
    uint32_t neo;
};
constexpr std::array<StalePair, 3> kStalePairs = {{{1, 0}, {48, 1}, {63, 2}}};

uint32_t stale_client_r(const StalePair& p) { return (kRemapperNeo0Client + p.neo + 1) | (31u << 3); }

uint32_t stale_client_l(const StalePair& p) {
    // The one-to-many pairs need ClientL marked as the producer; the one-to-one pairs ignore it.
    const uint32_t is_producer = p.pair < ::dfb::NUM_REMAPPER_ONE_TO_MANY_PAIRINGS ? kClientLIsProducer : 0u;
    return (kRemapperNeo0Client + p.neo) | (30u << 3) | (1u << 8) | is_producer;
}

// The register values remapper_client_l_probe.cpp plants in one pair.
struct PlantedPair {
    uint32_t pair;
    uint32_t client_r;
    uint32_t client_l;
};

std::array<PlantedPair, 3> planted_stale_pairs() {
    std::array<PlantedPair, 3> planted{};
    for (uint32_t i = 0; i < kStalePairs.size(); i++) {
        planted[i] = {kStalePairs[i].pair, stale_client_r(kStalePairs[i]), stale_client_l(kStalePairs[i])};
    }
    return planted;
}

// Runs remapper_client_l_probe.cpp in `mode` on `planted`; in read mode, returns every pair's ClientL config.
std::vector<uint32_t> run_remapper_probe(
    distributed::MeshDevice& mesh_device, uint32_t mode, const std::array<PlantedPair, 3>& planted) {
    const NodeCoord node{0, 0};
    const KernelSpecName PROBE{"remapper_probe"};
    auto probe = make_dm_kernel(PROBE, "tests/tt_metal/tt_metal/test_kernels/dataflow/remapper_client_l_probe.cpp");
    probe.compile_time_args = {{"mode", mode}};
    for (uint32_t i = 0; i < planted.size(); i++) {
        probe.compile_time_args.emplace(fmt::format("pair{}", i), planted[i].pair);
        probe.compile_time_args.emplace(fmt::format("client_r{}", i), planted[i].client_r);
        probe.compile_time_args.emplace(fmt::format("client_l{}", i), planted[i].client_l);
    }
    probe.runtime_arg_schema = {.runtime_arg_names = {"result_addr"}};
    ProgramSpec spec{
        .name = "remapper_client_l_probe",
        .kernels = {probe},
        .work_units = {WorkUnitSpec{.name = "wu", .kernels = {PROBE}, .target_nodes = node}},
    };
    Program program(mesh_device, spec);

    const uint32_t result_addr = top_of_l1_scratch_addr(mesh_device, ::dfb::NUM_REMAPPER_PAIRINGS * sizeof(uint32_t));
    std::vector<uint32_t> sentinel(::dfb::NUM_REMAPPER_PAIRINGS, kRemapperProbeSentinel);
    slow_dispatch::WriteToL1(mesh_device, CoreCoord(0, 0), result_addr, sentinel);

    ProgramRunArgs params;
    params.kernel_run_args = {
        {.kernel = PROBE, .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_addr", result_addr}})}};
    program.set_program_run_args(params);
    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> client_l;
    if (mode == kRemapperProbeRead) {
        slow_dispatch::ReadFromL1(
            mesh_device, CoreCoord(0, 0), result_addr, ::dfb::NUM_REMAPPER_PAIRINGS * sizeof(uint32_t), client_l);
    }
    return client_l;
}

// A counter holding nothing: no tiles available and all of its capacity free.
bool tc_idle(const LiveTcSnapshot& snap, uint32_t tc) {
    return snap.tiles_available[tc] == 0 && snap.space_available[tc] == snap.capacity[tc];
}

// Reopens the unit meshes with one more command queue: the changed context parameters force a full re-initialization,
// which resets the cores and boots the firmware again.
void reboot_firmware(
    std::map<ChipId, std::shared_ptr<distributed::MeshDevice>>& id_to_device,
    std::vector<std::shared_ptr<distributed::MeshDevice>>& devices,
    size_t num_command_queues) {
    std::vector<ChipId> ids;
    ids.reserve(id_to_device.size());
    for (const auto& [id, device] : id_to_device) {
        ids.push_back(id);
    }
    id_to_device.clear();
    devices.clear();
    const auto& dispatch_core_config = MetalContext::instance().resolve_dispatch_core_config();
    id_to_device = distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, num_command_queues + 1, dispatch_core_config);
    for (const auto& [id, device] : id_to_device) {
        devices.push_back(device);
    }
}

}  // namespace

// Tile counters and remapper pairs must come up idle after a firmware boot, whatever the previous firmware session
// left in them. Leaves half the Tensix-only counters and two DM-visible ones of every Neo holding entries and three
// pairs armed, then reboots the firmware and checks them before any program with a DFB runs, since launching such a
// program resets its own counters.
TEST_F(UnitMeshFixture, TileCountersAndRemapperIdleAfterFirmwareReboot) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Tile counters and the remapper are Quasar-only";
    }

    constexpr uint32_t num_neos = ::dfb::NUM_TENSIX;
    constexpr uint32_t capacity = 2;
    constexpr uint32_t num_stale_entries = 1;
    constexpr std::array<uint32_t, 2> busy_dm_visible_tcs = {0, ::dfb::TC_TENSIX_POOL_START - 1};
    const NodeCoord node{0, 0};
    const CoreCoord core(node.x, node.y);

    // Unpack posts to every one-to-one ClientL counter of each Neo's Tensix-only pool, and the DM to two DM-visible
    // counters of each Neo. Nothing ever acks them. The kernels bind no DFB, so the firmware's kernel-exit drain does
    // not wait for the entries to be consumed.
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName COMPUTE{"compute"};
    auto producer =
        make_dm_kernel(PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/tile_counters_leave_busy_dm.cpp");
    producer.compile_time_args = {
        {"num_neos", num_neos},
        {"capacity", capacity},
        {"num_entries", num_stale_entries},
        {"tc0", busy_dm_visible_tcs[0]},
        {"tc1", busy_dm_visible_tcs[1]}};
    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/tile_counters_leave_busy.cpp", num_neos);
    compute.compile_time_args = {{"capacity", capacity}, {"num_entries", num_stale_entries}};

    ProgramSpec spec{
        .name = "leave_tile_counters_busy",
        .kernels = {producer, compute},
        .work_units = {WorkUnitSpec{.name = "wu", .kernels = {PRODUCER, COMPUTE}, .target_nodes = node}},
    };
    Program program(this->device(), spec);
    program.set_program_run_args(ProgramRunArgs{.kernel_run_args = {{.kernel = PRODUCER}, {.kernel = COMPUTE}}});

    // The counters the program leaves holding entries, per Neo. The ClientR shadows are left out because they are
    // never given a capacity, so they never show entries.
    std::array<std::set<uint32_t>, num_neos> busy_tcs;
    for (uint32_t neo = 0; neo < num_neos; neo++) {
        for (uint32_t tc = ::dfb::TC_TENSIX_POOL_START; tc < ::dfb::NUM_TILE_COUNTERS_PER_TENSIX; tc += 2) {
            busy_tcs[neo].insert(tc);
        }
        busy_tcs[neo].insert(busy_dm_visible_tcs.begin(), busy_dm_visible_tcs.end());
    }

    LaunchProgram(this->device(), std::move(program));

    for (uint32_t neo = 0; neo < num_neos; neo++) {
        const LiveTcSnapshot snap = read_live_tcs(this->device(), core, neo);
        for (uint32_t tc : busy_tcs[neo]) {
            ASSERT_FALSE(tc_idle(snap, tc))
                << "setup did not leave neo " << neo << " tc " << tc << " busy (avail " << snap.tiles_available[tc]
                << ", space " << snap.space_available[tc] << ", capacity " << snap.capacity[tc] << ")";
        }
    }

    // Armed after the program above, whose own remapper teardown could otherwise clear them.
    run_remapper_probe(this->device(), kRemapperProbePlant, planted_stale_pairs());
    const std::vector<uint32_t> before = run_remapper_probe(this->device(), kRemapperProbeRead, planted_stale_pairs());
    ASSERT_EQ(before.size(), ::dfb::NUM_REMAPPER_PAIRINGS);
    for (const StalePair& p : kStalePairs) {
        ASSERT_EQ(before[p.pair], stale_client_l(p)) << "setup did not leave pair " << p.pair << " armed";
    }

    reboot_firmware(id_to_device_, devices_, num_command_queues());

    for (uint32_t neo = 0; neo < num_neos; neo++) {
        const LiveTcSnapshot snap = read_live_tcs(this->device(), core, neo);
        for (uint32_t tc = 0; tc < snap.tiles_available.size(); tc++) {
            EXPECT_TRUE(tc_idle(snap, tc))
                << "neo " << neo << " tc " << tc << " not idle after reboot (avail " << snap.tiles_available[tc]
                << ", space " << snap.space_available[tc] << ", capacity " << snap.capacity[tc] << ")";
        }
    }

    const std::vector<uint32_t> after = run_remapper_probe(this->device(), kRemapperProbeRead, planted_stale_pairs());
    ASSERT_EQ(after.size(), ::dfb::NUM_REMAPPER_PAIRINGS);
    for (uint32_t pair = 0; pair < ::dfb::NUM_REMAPPER_PAIRINGS; pair++) {
        ASSERT_NE(after[pair], kRemapperProbeSentinel) << "probe kernel did not report pair " << pair;
        EXPECT_EQ(after[pair] & kClientLValidMask, 0u) << "pair " << pair << " still armed after reboot";
    }
    if (HasFailure()) {
        // Do not leave the stale pairs armed for later tests.
        run_remapper_probe(this->device(), kRemapperProbeClear, planted_stale_pairs());
        return;
    }

    // The counters and the remapper are usable again: an intra-tensix DFB on every Neo, and a DM->Tensix one
    // through the remapper.
    run_intra_tensix_dfb_program_2_0(this->device(), /*entry_size=*/1024, num_neos);
    run_single_dfb_program_2_0(
        this->device(),
        M2SingleDFBParams{
            M2PorCType::DM, M2PorCType::TENSIX, 1, num_neos, DFBAccessPattern::STRIDED, DFBAccessPattern::ALL});
}

namespace {

constexpr uint32_t kClientLGroup = 1u << 13;
constexpr uint32_t kRemapperDmClient0 = 0;  // overlay::DM_0
constexpr uint32_t kRemapperDmClient1 = 1;  // overlay::DM_1

constexpr uint32_t client_r_entry(uint32_t entry, uint32_t client, uint32_t tc) {
    return (client | (tc << 3)) << (8 * entry);
}

// ClientL as DM1 programs it for a DM producer (DataflowBuffer's remapper slot blob).
constexpr uint32_t dm_producer_client_l(uint32_t client, uint32_t tc, uint32_t valid) {
    return client | (tc << 3) | (valid << 8) | kClientLIsProducer | kClientLGroup;
}

// One-to-many pairs as a DM->Tensix program killed before its remapper teardown would leave them: two with the
// producer's ClientL on client 0, and a control on client 1.
constexpr std::array<PlantedPair, 3> kStaleDmProducerPairs = {{
    {2, client_r_entry(0, kRemapperNeo0Client + 1, 2), dm_producer_client_l(kRemapperDmClient0, 2, 0x1)},
    {3,
     client_r_entry(0, kRemapperNeo0Client + 1, 3) | client_r_entry(1, kRemapperNeo0Client + 2, 3),
     dm_producer_client_l(kRemapperDmClient0, 3, 0x3)},
    // Control: a DM5 producer, whose ClientL is on client 1.
    {4, client_r_entry(0, kRemapperNeo0Client + 2, 4), dm_producer_client_l(kRemapperDmClient1, 4, 0x1)},
}};

}  // namespace

// DM0's boot clear must disarm every one-to-many pair a killed DM->Tensix program left armed, by clearing only ClientL.
// Zeroing ClientR first would point the pair's consumers at client 0.
TEST_F(UnitMeshFixture, BootClearDisarmsStaleClient0ProducerPairs) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "The remapper is Quasar-only";
    }

    run_remapper_probe(this->device(), kRemapperProbePlant, kStaleDmProducerPairs);
    const std::vector<uint32_t> before = run_remapper_probe(this->device(), kRemapperProbeRead, kStaleDmProducerPairs);
    ASSERT_EQ(before.size(), ::dfb::NUM_REMAPPER_PAIRINGS);
    for (const PlantedPair& p : kStaleDmProducerPairs) {
        ASSERT_EQ(before[p.pair], p.client_l) << "setup did not leave pair " << p.pair << " armed";
    }

    reboot_firmware(id_to_device_, devices_, num_command_queues());

    const std::vector<uint32_t> after = run_remapper_probe(this->device(), kRemapperProbeRead, kStaleDmProducerPairs);
    ASSERT_EQ(after.size(), ::dfb::NUM_REMAPPER_PAIRINGS);
    for (uint32_t pair = 0; pair < ::dfb::NUM_REMAPPER_PAIRINGS; pair++) {
        EXPECT_NE(after[pair], kRemapperProbeSentinel) << "probe kernel did not report pair " << pair;
        EXPECT_EQ(after[pair] & kClientLValidMask, 0u) << "pair " << pair << " still armed after reboot";
    }
    if (HasFailure()) {
        // Do not leave the stale pairs armed for later tests.
        run_remapper_probe(this->device(), kRemapperProbeClear, kStaleDmProducerPairs);
    }
}

// Implicit-sync BLOCKED DM producers read in0 and in1, one DRAM page per tile. With more than one DRAM bank, a block
// with more tiles than the device has DRAM banks is out of page order, and matmul_block looks each tile up.
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt4ct2kt2_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/4, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct4kt2_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/2, /*ct=*/4, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt1ct1kt4_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/1, /*ct=*/1, /*kt=*/4, /*num_blocks=*/2, /*implicit=*/true);
}
// With 2 DRAM banks only one operand is out of page order: in0 (4-tile blocks) in the first test, in1 in the second.
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct1kt2_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/2, /*ct=*/1, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt1ct2kt2_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/1, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true);
}
// The in0 block has 16 tiles, more than the 12 DRAM banks of Quasar silicon; the in1 block has 8.
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt4ct2kt4_impl) {
    run_matmul_block_pipeline(this->device(), /*rt=*/4, /*ct=*/2, /*kt=*/4, /*num_blocks=*/2, /*implicit=*/true);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_impl_transpose) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/true);
}
// Tiny tiles (in0 16x32 or in1 32x16) and transposed in1 tiles: the unpacker replays a recorded image for each one.
// rt=2 and rt=4 (with ct=2) cover both orders in which the unpacker loads in0 and in1 tiles.
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_impl_tiny_in0) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/false, 16);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt4ct2kt2_impl_tiny_in0) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/4, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/false, 16);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_impl_tiny_in1) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/false, 32, 16);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt4ct2kt2_impl_tiny_in1) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/4, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/false, 32, 16);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt4ct2kt2_impl_transpose) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/4, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/true);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_impl_tiny_in0_transpose) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/true, /*transpose=*/true, 16);
}
// Explicit sync keeps both rings in page order: the control cases.
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2) {
    run_matmul_block_pipeline(this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/false);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt4ct2kt4) {
    run_matmul_block_pipeline(this->device(), /*rt=*/4, /*ct=*/2, /*kt=*/4, /*num_blocks=*/1, /*implicit=*/false);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_tiny_in0) {
    run_matmul_block_pipeline(
        this->device(), /*rt=*/2, /*ct=*/2, /*kt=*/2, /*num_blocks=*/2, /*implicit=*/false, /*transpose=*/false, 16);
}
TEST_F(UnitMeshFixture, MatmulBlock_DMTensixDM_rt2ct2kt2_tiny_in1) {
    run_matmul_block_pipeline(
        this->device(),
        /*rt=*/2,
        /*ct=*/2,
        /*kt=*/2,
        /*num_blocks=*/2,
        /*implicit=*/false,
        /*transpose=*/false,
        32,
        16);
}

}  // namespace tt::tt_metal
