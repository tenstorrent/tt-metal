// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// With the program cache disabled, what an op's program factory allocates for its workload stays allocated until the
// device has finished the workload. Each op's kernel waits on a gate, a GlobalSemaphore of the caller's, so the op is
// still running when launch returns. The test measures L1 while the op is held at the gate, opens the gate with a
// direct L1 write (the op's command queue is busy), and checks that the factory's resource is released only then.

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <variant>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <internal/mesh_device.hpp>

#include "tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace uncached_workload_lifetime_test {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::GlobalSemaphore;
using ttnn::Tensor;
namespace m2 = tt::tt_metal;

const CoreCoord kCore{0, 0};
const CoreCoord kOpenerCore{1, 0};
const char kKernel[] = "gated";
const char kGate[] = "gate";
const char kOwned[] = "owned";

// Waits for the gate, then up()s the factory's GlobalSemaphore.
constexpr const char* kGatedSemaphoreSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    GlobalSemaphore gate(global_sem::gate);
    gate.wait_min(1);
    GlobalSemaphore owned(global_sem::owned);
    owned.up();
}
)";
// Waits for the gate. Binds the factory's tensor, which keeps it in the program's run args.
constexpr const char* kGatedTensorSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    [[maybe_unused]] const auto owned = TensorAccessor(tensor::owned);
    GlobalSemaphore gate(global_sem::gate);
    gate.wait_min(1);
}
)";
// Opens the gate on another core: runtime args are the gate's address and that core's NOC coordinates.
constexpr const char* kGateOpenerSource = R"(
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t gate = get_arg_val<uint32_t>(0);
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), gate), 1);
    noc_async_atomic_barrier();
}
)";
// The descriptor form: the gate's and the factory's GlobalSemaphore addresses are runtime args 0 and 1.
constexpr const char* kGatedDescriptorSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
void kernel_main() {
    GlobalSemaphore gate(get_arg_val<uint32_t>(0));
    gate.wait_min(1);
    GlobalSemaphore owned(get_arg_val<uint32_t>(1));
    owned.up();
}
)";

struct Attrs {
    // The gate, bound by position.
    std::vector<GlobalSemaphore> global_semaphores;
};
struct Args {
    Tensor input;
};

// The address of the GlobalSemaphore the last factory call allocated for itself.
tt::tt_metal::DeviceAddr g_owned_semaphore_address = 0;

GlobalSemaphore make_semaphore(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    return ttnn::global_semaphore::create_global_semaphore(mesh_device, CoreRangeSet(CoreRange(kCore)), 0);
}

m2::KernelSpec gated_kernel(const char* source) {
    m2::KernelSpec kernel{
        .unique_id = m2::KernelSpecName{kKernel},
        .source = m2::KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config = m2::DataMovementHardwareConfig{
            .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::NOC_0}}};
    kernel.global_semaphore_bindings.push_back(m2::GlobalSemaphoreBinding{
        .global_semaphore_parameter_name = m2::GlobalSemaphoreParamName{kGate}, .accessor_name = kGate});
    return kernel;
}

m2::ProgramSpec gated_program(m2::KernelSpec kernel) {
    m2::ProgramSpec program{.name = "uncached_workload_lifetime_test"};
    program.global_semaphore_parameters.push_back(
        m2::GlobalSemaphoreParameter{.unique_id = m2::GlobalSemaphoreParamName{kGate}});
    program.kernels.push_back(std::move(kernel));
    program.work_units = {
        m2::WorkUnitSpec{.name = "core", .kernels = {m2::KernelSpecName{kKernel}}, .target_nodes = kCore}};
    return program;
}

m2::ProgramRunArgs gate_run_args(const Attrs& attrs) {
    m2::ProgramRunArgs args;
    args.global_semaphore_args.emplace(m2::GlobalSemaphoreParamName{kGate}, std::cref(attrs.global_semaphores.at(0)));
    return args;
}

// MeshWorkload spec factory: parks one GlobalSemaphore in MeshWorkloadArtifacts::global_semaphores.
struct ParkedSemaphoreFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        ttnn::device_operation::MeshWorkloadArtifacts artifacts;
        artifacts.global_semaphores.push_back(make_semaphore(args.input.device()));
        const GlobalSemaphore& owned = artifacts.global_semaphores.front();
        g_owned_semaphore_address = owned.address();
        for (const auto& range : tensor_coords.ranges()) {
            auto kernel = gated_kernel(kGatedSemaphoreSource);
            kernel.global_semaphore_bindings.push_back(m2::GlobalSemaphoreBinding{
                .global_semaphore_parameter_name = m2::GlobalSemaphoreParamName{kOwned}, .accessor_name = kOwned});
            auto program = gated_program(std::move(kernel));
            program.global_semaphore_parameters.push_back(
                m2::GlobalSemaphoreParameter{.unique_id = m2::GlobalSemaphoreParamName{kOwned}});
            auto run_params = gate_run_args(attrs);
            run_params.global_semaphore_args.emplace(m2::GlobalSemaphoreParamName{kOwned}, std::cref(owned));
            artifacts.programs.push_back(
                {.range = range, .spec = std::move(program), .run_params = std::move(run_params)});
        }
        return artifacts;
    }
};

// SPMD spec factory: allocates one L1 tensor for itself in ProgramArtifacts::op_owned_tensors.
struct OpOwnedTensorFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Attrs& attrs, const Args& args, Tensor& /*output*/) {
        const tt::tt_metal::TensorSpec owned_spec(
            ttnn::Shape({1, 1, 1, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::UINT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
                ttnn::L1_MEMORY_CONFIG));
        Tensor owned = ttnn::create_device_tensor(owned_spec, args.input.device());
        ttnn::device_operation::ProgramArtifacts artifacts;
        artifacts.op_owned_tensors.push_back(owned.device_storage().release_mesh_tensor());
        const auto& owned_mesh_tensor = artifacts.op_owned_tensors.front();

        auto kernel = gated_kernel(kGatedTensorSource);
        kernel.tensor_bindings.push_back(
            m2::TensorBinding{.tensor_parameter_name = m2::TensorParamName{kOwned}, .accessor_name = kOwned});
        artifacts.spec = gated_program(std::move(kernel));
        artifacts.spec.tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = m2::TensorParamName{kOwned}, .spec = owned_mesh_tensor.tensor_spec()});
        artifacts.run_params = gate_run_args(attrs);
        artifacts.run_params.tensor_args.emplace(m2::TensorParamName{kOwned}, owned_mesh_tensor);
        return artifacts;
    }
};

// Descriptor factory: parks one GlobalSemaphore in WorkloadDescriptor::semaphores.
struct DescriptorSemaphoreFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        tt::tt_metal::WorkloadDescriptor workload;
        workload.semaphores.push_back(make_semaphore(args.input.device()));
        g_owned_semaphore_address = workload.semaphores.front().address();
        const std::vector<uint32_t> runtime_args = {
            static_cast<uint32_t>(attrs.global_semaphores.at(0).address()),
            static_cast<uint32_t>(g_owned_semaphore_address)};
        for (const auto& range : tensor_coords.ranges()) {
            tt::tt_metal::ProgramDescriptor desc;
            tt::tt_metal::KernelDescriptor kernel;
            kernel.kernel_source = kGatedDescriptorSource;
            kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::SOURCE_CODE;
            kernel.core_ranges = CoreRangeSet(CoreRange(kCore));
            kernel.runtime_args.emplace_back(kCore, runtime_args);
            kernel.config = tt::tt_metal::ReaderConfigDescriptor{};
            desc.kernels.push_back(std::move(kernel));
            workload.programs.push_back({range, std::move(desc)});
        }
        return workload;
    }
};

// Descriptor factory for an op on kOpenerCore that opens the gate on kCore. Allocates nothing for itself.
struct GateOpenerFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        const CoreCoord gate_core = args.input.device()->worker_core_from_logical_core(kCore);
        const std::vector<uint32_t> runtime_args = {
            static_cast<uint32_t>(attrs.global_semaphores.at(0).address()),
            static_cast<uint32_t>(gate_core.x),
            static_cast<uint32_t>(gate_core.y)};
        tt::tt_metal::WorkloadDescriptor workload;
        for (const auto& range : tensor_coords.ranges()) {
            tt::tt_metal::ProgramDescriptor desc;
            tt::tt_metal::KernelDescriptor kernel;
            kernel.kernel_source = kGateOpenerSource;
            kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::SOURCE_CODE;
            kernel.core_ranges = CoreRangeSet(CoreRange(kOpenerCore));
            kernel.runtime_args.emplace_back(kOpenerCore, runtime_args);
            kernel.config = tt::tt_metal::ReaderConfigDescriptor{};
            desc.kernels.push_back(std::move(kernel));
            workload.programs.push_back({range, std::move(desc)});
        }
        return workload;
    }
};

template <typename Factory>
struct GatedOp {
    using operation_attributes_t = Attrs;
    using tensor_args_t = Args;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<Factory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& tensor_args) {
        return tensor_args.input.tensor_spec();
    }
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input.device());
    }
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&) {
        return ttsl::hash::hash_objects_with_default_seed(0);
    }
};

template <typename Fixture>
class UncachedWorkloadLifetimeTestBase : public Fixture {
protected:
    void SetUp() override {
        Fixture::SetUp();
        if (this->IsSkipped()) {
            return;
        }
        this->mesh_device_->clear_program_cache();
    }

    // Input and output in DRAM, so that L1 holds only the gate and what the factory allocates.
    Args input() const {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, 1, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::UINT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        return {.input = Tensor::from_vector(std::vector<uint32_t>(32, 0), spec, this->mesh_device_.get())};
    }

    size_t l1_allocated() const {
        return this->mesh_device_->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;
    }

    // Writes 1 to the gate on kCore of every device, past the command queue the gated op occupies.
    void open(const GlobalSemaphore& gate) {
        for (const auto& coord : ttnn::MeshCoordinateRange(this->mesh_device_->shape())) {
            std::vector<uint32_t> one = {1};
            tt::tt_metal::detail::WriteToDeviceL1(
                tt::tt_metal::internal::get_device(*this->mesh_device_, coord),
                kCore,
                static_cast<uint32_t>(gate.address()),
                one);
        }
    }

    // The word at `address` on kCore of every device.
    std::vector<uint32_t> values_at(tt::tt_metal::DeviceAddr address) {
        std::vector<uint32_t> out;
        for (const auto& coord : ttnn::MeshCoordinateRange(this->mesh_device_->shape())) {
            std::vector<uint32_t> word;
            tt::tt_metal::detail::ReadFromDeviceL1(
                tt::tt_metal::internal::get_device(*this->mesh_device_, coord),
                kCore,
                static_cast<uint32_t>(address),
                sizeof(uint32_t),
                word);
            out.push_back(word.at(0));
        }
        return out;
    }

    std::vector<uint32_t> all(uint32_t value) const {
        return std::vector<uint32_t>(this->mesh_device_->shape().mesh_size(), value);
    }

    size_t num_pending(uint8_t cq_id = 0) const {
        return tt::tt_metal::internal::num_held_workloads(
            *this->mesh_device_, this->mesh_device_->mesh_command_queue(cq_id));
    }

    // Launches the gated op with the program cache disabled. What its factory allocated must stay allocated while the
    // op waits at the gate, and be released by the Finish after the op has finished.
    template <typename Factory>
    void run_uncached(bool owned_semaphore) {
        this->mesh_device_->disable_and_clear_program_cache();
        const GlobalSemaphore gate = make_semaphore(this->mesh_device_.get());
        const Args args = input();
        g_owned_semaphore_address = 0;

        const Tensor output =
            ttnn::device_operation::launch<GatedOp<Factory>>(Attrs{.global_semaphores = {gate}}, args);
        const tt::tt_metal::distributed::MeshEvent op_finished =
            this->mesh_device_->mesh_command_queue().enqueue_record_event_to_host();
        const size_t held = l1_allocated();
        EXPECT_EQ(num_pending(), 1u) << "The workload should be held while the op waits at the gate";
        open(gate);
        // Waits for the op without releasing the workload, so the factory's GlobalSemaphore is still allocated here.
        tt::tt_metal::distributed::EventSynchronize(op_finished);
        if (owned_semaphore) {
            EXPECT_EQ(values_at(g_owned_semaphore_address), all(1));
        }

        tt::tt_metal::distributed::Finish(this->mesh_device_->mesh_command_queue());
        EXPECT_EQ(num_pending(), 0u) << "Finish should release the workload once the op has finished";
        EXPECT_LT(l1_allocated(), held) << "The factory's allocation should be held until the op has finished";
        EXPECT_EQ(this->mesh_device_->get_program_cache().num_entries(), 0u);
    }
};

class UncachedWorkloadLifetimeTest : public UncachedWorkloadLifetimeTestBase<tt::tt_metal::GenericMeshDeviceFixture> {};

class UncachedWorkloadLifetimeMultiCQTest
    : public UncachedWorkloadLifetimeTestBase<tt::tt_metal::GenericMultiCQMeshDeviceFixture> {};

TEST_F(UncachedWorkloadLifetimeTest, ParkedSemaphoreHeldUntilWorkloadFinishes) {
    run_uncached<ParkedSemaphoreFactory>(/*owned_semaphore=*/true);
}

TEST_F(UncachedWorkloadLifetimeTest, OpOwnedTensorHeldUntilWorkloadFinishes) {
    run_uncached<OpOwnedTensorFactory>(/*owned_semaphore=*/false);
}

TEST_F(UncachedWorkloadLifetimeTest, WorkloadDescriptorSemaphoreHeldUntilWorkloadFinishes) {
    run_uncached<DescriptorSemaphoreFactory>(/*owned_semaphore=*/true);
}

// The next cache miss must not free a workload the device may still be running, which in slow dispatch is one no idle
// wait has covered yet, but a later one frees it once its completion has been recorded and passed.
TEST_F(UncachedWorkloadLifetimeTest, NextMissKeepsRunningWorkloadAndReleasesFinishedOne) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    const auto launch = [&] {
        (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
        return g_owned_semaphore_address;
    };

    const tt::tt_metal::DeviceAddr first = launch();
    // Slow dispatch waits for the first op before it launches the second, so the gate is open by then.
    open(gate);
    const tt::tt_metal::DeviceAddr second = launch();
    EXPECT_NE(second, first) << "The second op's factory got the first's GlobalSemaphore while it was still held";
    EXPECT_EQ(num_pending(), 2u);

    tt::tt_metal::distributed::EventSynchronize(mesh_device_->mesh_command_queue().enqueue_record_event_to_host());
    // The second launch recorded the first op's completion; the third has nothing recorded for the second yet.
    (void)launch();
    EXPECT_EQ(num_pending(), 2u) << "The third launch should release the first op, which has finished";

    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
}

// A held workload must not hold up a workload enqueued after it on another sub-device: here the gated op on kCore
// waits for the op launched after it on kOpenerCore.
TEST_F(UncachedWorkloadLifetimeTest, HeldWorkloadDoesNotBlockOtherSubDevice) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const auto manager = mesh_device_->create_sub_device_manager(
        {tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
         tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})},
        3200);
    mesh_device_->load_sub_device_manager(manager);
    {
        const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
        const Args args = input();
        g_owned_semaphore_address = 0;

        (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
        EXPECT_EQ(num_pending(), 1u);
        // The opener's kernel binary upload is a buffer write, which waits for every sub-device of the stall group, so
        // the gated op must be out of it.
        mesh_device_->set_sub_device_stall_group({{tt::tt_metal::SubDeviceId{1}}});
        (void)ttnn::device_operation::launch<GatedOp<GateOpenerFactory>>(Attrs{.global_semaphores = {gate}}, args);
        // Hangs if holding the gated op stalls the opener's dispatch.
        tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
        EXPECT_EQ(num_pending(), 1u) << "A finish of the opener's sub-device should not release the gated op";

        mesh_device_->reset_sub_device_stall_group();
        tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
        EXPECT_EQ(values_at(g_owned_semaphore_address), all(1));
        EXPECT_EQ(num_pending(), 0u);
    }
    mesh_device_->clear_loaded_sub_device_manager();
    mesh_device_->remove_sub_device_manager(manager);
}

// Quiescing releases the held workloads, including the last one, whose completion has not been recorded yet, but only
// once the device has finished them: here quiesce runs while the op still waits at the gate.
TEST_F(UncachedWorkloadLifetimeTest, QuiesceWaitsForHeldWorkloadsThenReleasesThem) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, input());
    EXPECT_EQ(num_pending(), 1u);
    const size_t held = l1_allocated();

    auto quiesced = std::async(std::launch::async, [&] { mesh_device_->quiesce_devices(); });
    EXPECT_EQ(quiesced.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout)
        << "Quiesce should wait for the op held at the gate";
    EXPECT_EQ(l1_allocated(), held) << "The factory's allocation should be held while the op waits at the gate";
    open(gate);
    quiesced.get();

    EXPECT_EQ(num_pending(), 0u);
    EXPECT_LT(l1_allocated(), held);
}

// A finish on another thread than the one that launched the op waits for the op, then releases its workload.
TEST_F(UncachedWorkloadLifetimeTest, FinishFromAnotherThreadReleasesHeldWorkload) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, input());
    EXPECT_EQ(num_pending(), 1u);
    const size_t held = l1_allocated();

    auto finished =
        std::async(std::launch::async, [&] { tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue()); });
    EXPECT_EQ(finished.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout)
        << "Finish should wait for the op held at the gate";
    EXPECT_EQ(l1_allocated(), held) << "The factory's allocation should be held while the op waits at the gate";
    open(gate);
    finished.get();

    EXPECT_EQ(num_pending(), 0u);
    EXPECT_LT(l1_allocated(), held);
}

// With the program cache enabled, the cache keeps the workload, so nothing is held for it beside the cache.
TEST_F(UncachedWorkloadLifetimeTest, CachedWorkloadIsNotHeld) {
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    open(gate);
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, input());
    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(mesh_device_->get_program_cache().num_entries(), 1u);
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(values_at(g_owned_semaphore_address), all(1));
}

// A workload is held for the command queue it was enqueued to: a miss and a finish on another queue must not release
// it while it still runs. Each queue runs on its own sub-device, as a sub-device belongs to one queue at a time.
TEST_F(UncachedWorkloadLifetimeMultiCQTest, FinishOfOtherQueueKeepsHeldWorkload) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const auto manager = mesh_device_->create_sub_device_manager(
        {tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
         tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})},
        3200);
    mesh_device_->load_sub_device_manager(manager);
    {
        const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
        // What the op on the second queue opens instead of the gate.
        const GlobalSemaphore other_gate = make_semaphore(mesh_device_.get());
        const Args args = input();
        g_owned_semaphore_address = 0;

        (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
        EXPECT_EQ(num_pending(0), 1u);
        const size_t held = l1_allocated();

        // The second op's kernel binary upload is a buffer write, which waits for every sub-device of the stall group,
        // so the gated op must be out of it.
        mesh_device_->set_sub_device_stall_group({{tt::tt_metal::SubDeviceId{1}}});
        ttnn::with_command_queue_id(ttnn::QueueId(1), [&] {
            (void)ttnn::device_operation::launch<GatedOp<GateOpenerFactory>>(
                Attrs{.global_semaphores = {other_gate}}, args);
        });
        EXPECT_EQ(num_pending(1), 1u);
        tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue(1));
        EXPECT_EQ(num_pending(1), 0u);
        EXPECT_EQ(num_pending(0), 1u) << "A miss and a finish on the second queue should not release the gated op";
        EXPECT_EQ(l1_allocated(), held) << "The gated op's factory allocation should still be held";

        mesh_device_->reset_sub_device_stall_group();
        open(gate);
        tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue(0));
        EXPECT_EQ(values_at(g_owned_semaphore_address), all(1));
        EXPECT_EQ(num_pending(0), 0u);
        EXPECT_LT(l1_allocated(), held);
    }
    mesh_device_->clear_loaded_sub_device_manager();
    mesh_device_->remove_sub_device_manager(manager);
}

}  // namespace uncached_workload_lifetime_test
