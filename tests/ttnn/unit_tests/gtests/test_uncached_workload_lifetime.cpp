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
#include <memory>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <internal/dry_run.hpp>
#include <internal/mesh_device.hpp>

#include "tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "ttnn/command_list.hpp"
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
namespace metal = tt::tt_metal;

const CoreCoord kCore{0, 0};
const CoreCoord kOpenerCore{1, 0};
const CoreCoord kThirdCore{0, 1};
const char kKernel[] = "gated";
const char kGate[] = "gate";
const char kOwned[] = "owned";

// Local L1 allocator reservation per sub-device manager: large enough to hold a small sub-device-local allocation.
constexpr metal::DeviceAddr kSubDeviceLocalL1Size = 3200;
// Wait bound used to verify that a blocking Finish/quiesce does not return while the gate is still closed.
constexpr auto kBlockCheckTimeout = std::chrono::milliseconds(500);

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
// Descriptor form: the gate's and the factory's GlobalSemaphore addresses are runtime args 0 and 1.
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
// Descriptor form: waits on the gate (runtime arg 0) without writing a second semaphore.
constexpr const char* kGatedWaitOnlyDescriptorSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
void kernel_main() {
    GlobalSemaphore gate(get_arg_val<uint32_t>(0));
    gate.wait_min(1);
}
)";
// No-op kernel used for committed-binary and multi-CQ ownership tests.
constexpr const char* kNoopSource = R"(
#include "api/dataflow/dataflow_api.h"
void kernel_main() {}
)";

struct Attrs {
    // The gate, bound by position.
    std::vector<GlobalSemaphore> global_semaphores;
};
struct Args {
    Tensor input;
};

// Thread-local sink bound by the test fixture so factory calls can report the address of their owned semaphore
// without sharing mutable global state across tests.
thread_local metal::DeviceAddr* t_owned_semaphore_address = nullptr;

void record_owned_semaphore_address(metal::DeviceAddr addr) {
    if (t_owned_semaphore_address != nullptr) {
        *t_owned_semaphore_address = addr;
    }
}

const GlobalSemaphore& gate_semaphore(const Attrs& attrs) {
    TT_FATAL(!attrs.global_semaphores.empty(), "Attrs must contain a gate GlobalSemaphore");
    return attrs.global_semaphores[0];
}

GlobalSemaphore make_semaphore(metal::distributed::MeshDevice* mesh_device) {
    return ttnn::global_semaphore::create_global_semaphore(mesh_device, CoreRangeSet(CoreRange(kCore)), 0);
}

// Allocates an L1 MeshBuffer with the same sharded layout as GlobalSemaphoreImpl::setup_buffer without issuing a
// blocking device write, so tests can probe semaphore-address reuse while a gated op occupies SD0.
std::shared_ptr<metal::distributed::MeshBuffer> make_competing_semaphore_buffer(
    metal::distributed::MeshDevice* mesh_device) {
    const CoreRangeSet cores{CoreRange(kCore)};
    auto shard_parameters = metal::ShardSpecBuffer(cores, {1, 1}, metal::ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    return metal::distributed::MeshBuffer::create(
        metal::distributed::ReplicatedBufferConfig{.size = sizeof(uint32_t)},
        metal::distributed::DeviceLocalBufferConfig{
            .page_size = sizeof(uint32_t),
            .buffer_type = metal::BufferType::L1,
            .sharding_args =
                metal::BufferShardingArgs(std::move(shard_parameters), metal::TensorMemoryLayout::HEIGHT_SHARDED),
        },
        mesh_device);
}

metal::KernelSpec gated_kernel(const char* source) {
    metal::KernelSpec kernel{
        .unique_id = metal::KernelSpecName{kKernel},
        .source = metal::KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config = metal::DataMovementHardwareConfig{
            .config_1xx = metal::DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = metal::DataMovementProcessor::RISCV_0, .noc = metal::NOC::NOC_0}}};
    kernel.global_semaphore_bindings.push_back(metal::GlobalSemaphoreBinding{
        .global_semaphore_parameter_name = metal::GlobalSemaphoreParamName{kGate}, .accessor_name = kGate});
    return kernel;
}

metal::ProgramSpec gated_program(metal::KernelSpec kernel) {
    metal::ProgramSpec program{.name = "uncached_workload_lifetime_test"};
    program.global_semaphore_parameters.push_back(
        metal::GlobalSemaphoreParameter{.unique_id = metal::GlobalSemaphoreParamName{kGate}});
    program.kernels.push_back(std::move(kernel));
    program.work_units = {
        metal::WorkUnitSpec{.name = "core", .kernels = {metal::KernelSpecName{kKernel}}, .target_nodes = kCore}};
    return program;
}

metal::ProgramRunArgs gate_run_args(const Attrs& attrs) {
    metal::ProgramRunArgs args;
    args.global_semaphore_args.emplace(metal::GlobalSemaphoreParamName{kGate}, std::cref(gate_semaphore(attrs)));
    return args;
}

metal::WorkloadDescriptor make_descriptor_workload(
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const char* kernel_source,
    const CoreCoord& core,
    const std::vector<uint32_t>& runtime_args) {
    metal::WorkloadDescriptor workload;
    for (const auto& range : tensor_coords.ranges()) {
        metal::ProgramDescriptor desc;
        metal::KernelDescriptor kernel;
        kernel.kernel_source = kernel_source;
        kernel.source_type = metal::KernelDescriptor::SourceType::SOURCE_CODE;
        kernel.core_ranges = CoreRangeSet(CoreRange(core));
        if (!runtime_args.empty()) {
            kernel.runtime_args.emplace_back(core, runtime_args);
        }
        kernel.config = metal::ReaderConfigDescriptor{};
        desc.kernels.push_back(std::move(kernel));
        workload.programs.push_back({range, std::move(desc)});
    }
    return workload;
}

// MeshWorkload spec factory: parks one GlobalSemaphore in MeshWorkloadArtifacts::global_semaphores.
struct ParkedSemaphoreFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        ttnn::device_operation::MeshWorkloadArtifacts artifacts;
        artifacts.global_semaphores.push_back(make_semaphore(args.input.device()));
        const GlobalSemaphore& owned = artifacts.global_semaphores.front();
        record_owned_semaphore_address(owned.address());
        for (const auto& range : tensor_coords.ranges()) {
            auto kernel = gated_kernel(kGatedSemaphoreSource);
            kernel.global_semaphore_bindings.push_back(metal::GlobalSemaphoreBinding{
                .global_semaphore_parameter_name = metal::GlobalSemaphoreParamName{kOwned}, .accessor_name = kOwned});
            auto program = gated_program(std::move(kernel));
            program.global_semaphore_parameters.push_back(
                metal::GlobalSemaphoreParameter{.unique_id = metal::GlobalSemaphoreParamName{kOwned}});
            auto run_params = gate_run_args(attrs);
            run_params.global_semaphore_args.emplace(metal::GlobalSemaphoreParamName{kOwned}, std::cref(owned));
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
        const metal::TensorSpec owned_spec(
            ttnn::Shape({1, 1, 1, 32}),
            metal::TensorLayout(
                metal::DataType::UINT32, metal::PageConfig(metal::Layout::ROW_MAJOR), ttnn::L1_MEMORY_CONFIG));
        Tensor owned = ttnn::create_device_tensor(owned_spec, args.input.device());
        ttnn::device_operation::ProgramArtifacts artifacts;
        artifacts.op_owned_tensors.push_back(owned.device_storage().release_mesh_tensor());
        const auto& owned_mesh_tensor = artifacts.op_owned_tensors.front();

        auto kernel = gated_kernel(kGatedTensorSource);
        kernel.tensor_bindings.push_back(
            metal::TensorBinding{.tensor_parameter_name = metal::TensorParamName{kOwned}, .accessor_name = kOwned});
        artifacts.spec = gated_program(std::move(kernel));
        artifacts.spec.tensor_parameters.push_back(metal::TensorParameter{
            .unique_id = metal::TensorParamName{kOwned}, .spec = owned_mesh_tensor.tensor_spec()});
        artifacts.run_params = gate_run_args(attrs);
        artifacts.run_params.tensor_args.emplace(metal::TensorParamName{kOwned}, owned_mesh_tensor);
        return artifacts;
    }
};

// Descriptor factory: parks one GlobalSemaphore in WorkloadDescriptor::semaphores.
struct DescriptorSemaphoreFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        GlobalSemaphore owned = make_semaphore(args.input.device());
        const metal::DeviceAddr owned_addr = owned.address();
        record_owned_semaphore_address(owned_addr);
        const std::vector<uint32_t> runtime_args = {
            static_cast<uint32_t>(gate_semaphore(attrs).address()), static_cast<uint32_t>(owned_addr)};
        auto workload = make_descriptor_workload(tensor_coords, kGatedDescriptorSource, kCore, runtime_args);
        workload.semaphores.push_back(std::move(owned));
        return workload;
    }
};

// Descriptor factory: parks one L1 tensor in WorkloadDescriptor::buffers.
struct DescriptorBufferFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        const metal::TensorSpec owned_spec(
            ttnn::Shape({1, 1, 1, 32}),
            metal::TensorLayout(
                metal::DataType::UINT32, metal::PageConfig(metal::Layout::ROW_MAJOR), ttnn::L1_MEMORY_CONFIG));
        auto owned = std::make_shared<Tensor>(ttnn::create_device_tensor(owned_spec, args.input.device()));
        const std::vector<uint32_t> runtime_args = {static_cast<uint32_t>(gate_semaphore(attrs).address())};
        auto workload = make_descriptor_workload(tensor_coords, kGatedWaitOnlyDescriptorSource, kCore, runtime_args);
        workload.buffers.push_back(metal::WorkloadBuffer{.owner = owned, .buffer = owned->buffer()});
        return workload;
    }
};

// Descriptor factory: parks one sub-device-local L1 buffer in WorkloadDescriptor::buffers so
// SubDeviceManager::has_allocations() remains true until the held workload is destroyed.
struct SubDeviceLocalBufferFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        constexpr uint32_t kPageSize = 64;
        const CoreRangeSet cores{CoreRange(kCore)};
        auto shard_parameters =
            metal::ShardSpecBuffer(cores, {1, 1}, metal::ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
        auto sub_device_buffer = metal::distributed::MeshBuffer::create(
            metal::distributed::ReplicatedBufferConfig{.size = kPageSize},
            metal::distributed::DeviceLocalBufferConfig{
                .page_size = kPageSize,
                .buffer_type = metal::BufferType::L1,
                .sharding_args =
                    metal::BufferShardingArgs(std::move(shard_parameters), metal::TensorMemoryLayout::HEIGHT_SHARDED),
                .bottom_up = false,
                .sub_device_id = metal::SubDeviceId{0},
            },
            args.input.device());
        const std::vector<uint32_t> runtime_args = {static_cast<uint32_t>(gate_semaphore(attrs).address())};
        auto workload = make_descriptor_workload(tensor_coords, kGatedWaitOnlyDescriptorSource, kCore, runtime_args);
        workload.buffers.push_back(metal::WorkloadBuffer{
            .owner = sub_device_buffer,
            .buffer = sub_device_buffer->get_reference_buffer(),
        });
        return workload;
    }
};

// Descriptor factory for an op on kOpenerCore that opens the gate on kCore. Allocates nothing for itself.
struct GateOpenerFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        const CoreCoord gate_core = args.input.device()->worker_core_from_logical_core(kCore);
        const std::vector<uint32_t> runtime_args = {
            static_cast<uint32_t>(gate_semaphore(attrs).address()),
            static_cast<uint32_t>(gate_core.x),
            static_cast<uint32_t>(gate_core.y)};
        return make_descriptor_workload(tensor_coords, kGateOpenerSource, kOpenerCore, runtime_args);
    }
};

// Minimal no-op descriptor factories targeting specific worker cores.
struct NoopFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& /*args*/,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        return make_descriptor_workload(tensor_coords, kNoopSource, kCore, {});
    }
};

struct NoopOpenerCoreFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& /*args*/,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        return make_descriptor_workload(tensor_coords, kNoopSource, kOpenerCore, {});
    }
};

struct NoopThirdCoreFactory {
    static metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& /*args*/,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        return make_descriptor_workload(tensor_coords, kNoopSource, kThirdCore, {});
    }
};

template <typename Factory>
struct GatedOp {
    using operation_attributes_t = Attrs;
    using tensor_args_t = Args;
    using spec_return_value_t = metal::TensorSpec;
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

struct ScopedSubDeviceManager {
    metal::distributed::MeshDevice* device = nullptr;
    metal::SubDeviceManagerId id;

    ScopedSubDeviceManager(
        metal::distributed::MeshDevice* mesh_device,
        ttsl::Span<const metal::SubDevice> sub_devices,
        metal::DeviceAddr local_l1_size) :
        device(mesh_device), id(mesh_device->create_sub_device_manager(sub_devices, local_l1_size)) {
        device->load_sub_device_manager(id);
    }

    ~ScopedSubDeviceManager() {
        if (device != nullptr) {
            device->reset_sub_device_stall_group();
            device->clear_loaded_sub_device_manager();
            device->remove_sub_device_manager(id);
        }
    }

    ScopedSubDeviceManager(const ScopedSubDeviceManager&) = delete;
    ScopedSubDeviceManager& operator=(const ScopedSubDeviceManager&) = delete;
};

enum class OwnedResource {
    Semaphore,
    BufferOrTensor,
};

template <typename Fixture>
class UncachedWorkloadLifetimeTestBase : public Fixture {
protected:
    metal::DeviceAddr owned_semaphore_address_ = 0;

    void SetUp() override {
        Fixture::SetUp();
        if (this->IsSkipped()) {
            return;
        }
        owned_semaphore_address_ = 0;
        t_owned_semaphore_address = &owned_semaphore_address_;
        this->mesh_device_->clear_program_cache();
    }

    void TearDown() override {
        t_owned_semaphore_address = nullptr;
        Fixture::TearDown();
    }

    // Input and output in DRAM, so that L1 holds only the gate and what the factory allocates.
    Args input() const {
        const metal::TensorSpec spec(
            ttnn::Shape({1, 1, 1, 32}),
            metal::TensorLayout(
                metal::DataType::UINT32, metal::PageConfig(metal::Layout::ROW_MAJOR), metal::MemoryConfig{}));
        return {.input = Tensor::from_vector(std::vector<uint32_t>(32, 0), spec, this->mesh_device_.get())};
    }

    size_t l1_allocated() const {
        return this->mesh_device_->allocator()->get_statistics(metal::BufferType::L1).total_allocated_bytes;
    }

    size_t sub_device_l1_allocated(metal::SubDeviceId sub_device_id) const {
        return this->mesh_device_->allocator(sub_device_id)
            ->get_statistics(metal::BufferType::L1)
            .total_allocated_bytes;
    }

    // Writes 1 to the gate on kCore of every device, past the command queue the gated op occupies.
    void open(const GlobalSemaphore& gate) {
        for (const auto& coord : ttnn::MeshCoordinateRange(this->mesh_device_->shape())) {
            std::vector<uint32_t> one = {1};
            metal::detail::WriteToDeviceL1(
                metal::internal::get_device(*this->mesh_device_, coord),
                kCore,
                static_cast<uint32_t>(gate.address()),
                one);
        }
    }

    // The word at `address` on kCore of every device.
    std::vector<uint32_t> values_at(metal::DeviceAddr address) {
        std::vector<uint32_t> out;
        for (const auto& coord : ttnn::MeshCoordinateRange(this->mesh_device_->shape())) {
            std::vector<uint32_t> word;
            metal::detail::ReadFromDeviceL1(
                metal::internal::get_device(*this->mesh_device_, coord),
                kCore,
                static_cast<uint32_t>(address),
                sizeof(uint32_t),
                word);
            TT_FATAL(!word.empty(), "Expected one uint32_t word from ReadFromDeviceL1");
            out.push_back(word[0]);
        }
        return out;
    }

    std::vector<uint32_t> all(uint32_t value) const {
        return std::vector<uint32_t>(this->mesh_device_->shape().mesh_size(), value);
    }

    size_t num_pending(uint8_t cq_id = 0) const {
        return metal::internal::num_held_workloads(*this->mesh_device_, this->mesh_device_->mesh_command_queue(cq_id));
    }

    // Launches the gated op with the program cache disabled. What its factory allocated must stay allocated while the
    // op waits at the gate, and be released by the Finish after the op has finished.
    template <typename Factory>
    void run_uncached(OwnedResource owned_resource) {
        this->mesh_device_->disable_and_clear_program_cache();
        const GlobalSemaphore gate = make_semaphore(this->mesh_device_.get());
        const Args args = input();
        owned_semaphore_address_ = 0;

        const Tensor output =
            ttnn::device_operation::launch<GatedOp<Factory>>(Attrs{.global_semaphores = {gate}}, args);
        const metal::distributed::MeshEvent op_finished =
            this->mesh_device_->mesh_command_queue().enqueue_record_event_to_host();
        const size_t held = l1_allocated();
        EXPECT_EQ(num_pending(), 1u) << "The workload should be held while the op waits at the gate";
        open(gate);
        // Waits for the op without releasing the workload, so the factory's resource is still allocated here.
        metal::distributed::EventSynchronize(op_finished);
        if (owned_resource == OwnedResource::Semaphore) {
            EXPECT_EQ(values_at(owned_semaphore_address_), all(1));
        }

        metal::distributed::Finish(this->mesh_device_->mesh_command_queue());
        EXPECT_EQ(num_pending(), 0u) << "Finish should release the workload once the op has finished";
        EXPECT_LT(l1_allocated(), held) << "The factory's allocation should be held until the op has finished";
        EXPECT_EQ(this->mesh_device_->get_program_cache().num_entries(), 0u);
    }
};

struct ScopedAsyncSlowDispatch {
    metal::distributed::MeshDevice* device = nullptr;

    explicit ScopedAsyncSlowDispatch(metal::distributed::MeshDevice* mesh_device) : device(mesh_device) {
        metal::experimental::DispatchContext::get().enable_asynchronous_slow_dispatch(device);
    }

    ~ScopedAsyncSlowDispatch() {
        if (device != nullptr) {
            metal::experimental::DispatchContext::get().disable_asynchronous_slow_dispatch(device);
        }
    }

    ScopedAsyncSlowDispatch(const ScopedAsyncSlowDispatch&) = delete;
    ScopedAsyncSlowDispatch& operator=(const ScopedAsyncSlowDispatch&) = delete;
};

class SlowDispatchMeshDeviceFixture : public metal::MeshDeviceFixtureBase {
protected:
    SlowDispatchMeshDeviceFixture() : MeshDeviceFixtureBase(Config{.num_cqs = 1, .allow_slow_dispatch = true}) {}
};

class UncachedWorkloadLifetimeTest : public UncachedWorkloadLifetimeTestBase<metal::GenericMeshDeviceFixture> {};

class UncachedWorkloadLifetimeSlowDispatchTest
    : public UncachedWorkloadLifetimeTestBase<SlowDispatchMeshDeviceFixture> {};

class UncachedWorkloadLifetimeMultiCQTest
    : public UncachedWorkloadLifetimeTestBase<metal::GenericMultiCQMeshDeviceFixture> {};

TEST_F(UncachedWorkloadLifetimeTest, ParkedSemaphoreHeldUntilWorkloadFinishes) {
    run_uncached<ParkedSemaphoreFactory>(OwnedResource::Semaphore);
}

TEST_F(UncachedWorkloadLifetimeTest, OpOwnedTensorHeldUntilWorkloadFinishes) {
    run_uncached<OpOwnedTensorFactory>(OwnedResource::BufferOrTensor);
}

TEST_F(UncachedWorkloadLifetimeTest, WorkloadDescriptorSemaphoreHeldUntilWorkloadFinishes) {
    run_uncached<DescriptorSemaphoreFactory>(OwnedResource::Semaphore);
}

TEST_F(UncachedWorkloadLifetimeTest, WorkloadDescriptorBufferHeldUntilWorkloadFinishes) {
    run_uncached<DescriptorBufferFactory>(OwnedResource::BufferOrTensor);
}

// The next cache miss must not free a workload the device may still be running, which in slow dispatch is one no idle
// wait has covered yet, but a later one frees it once its completion has been recorded and passed.
TEST_F(UncachedWorkloadLifetimeTest, NextMissKeepsRunningWorkloadAndReleasesFinishedOne) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    const auto launch = [&] {
        (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
        return owned_semaphore_address_;
    };

    const metal::DeviceAddr first = launch();
    // Slow dispatch waits for the first op before it launches the second, so the gate is open by then.
    open(gate);
    const metal::DeviceAddr second = launch();
    EXPECT_NE(second, first) << "The second op's factory got the first's GlobalSemaphore while it was still held";
    EXPECT_EQ(num_pending(), 2u);

    metal::distributed::EventSynchronize(mesh_device_->mesh_command_queue().enqueue_record_event_to_host());
    // The second launch recorded the first op's completion; the third releases the first and holds the third.
    (void)launch();
    EXPECT_EQ(num_pending(), 2u) << "The third launch should release the first op, which has finished";

    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
}

// Held completion events snapshot the pre-reshape MeshShape. Reshaping an idle mesh without a preceding Finish()
// changes the view's coordinate space, so subsequent uncached reclamation must check local devices directly and
// deallocate pre-reshape factory-owned L1 MeshBuffers (including HYBRID unmirroring) without looking up stale
// coordinates.
TEST_F(UncachedWorkloadLifetimeTest, StampedHeldWorkloadReclaimsAfterReshape) {
    const auto original_shape = mesh_device_->shape();
    const size_t mesh_size = original_shape.mesh_size();
    if (original_shape.dims() != 2 || mesh_size < 2) {
        GTEST_SKIP() << "Mesh reshape requires a 2D mesh with at least 2 devices to change coordinate space";
    }
    const auto num_devices = static_cast<uint32_t>(mesh_size);
    const auto reshaped = original_shape[0] == 1 ? metal::distributed::MeshShape(num_devices, 1)
                                                 : metal::distributed::MeshShape(1, num_devices);

    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    open(gate);
    const Args args = input();

    // Launch 1 holds a factory-owned L1 GlobalSemaphore; launch 2 stamps a completion event on launch 1 with the
    // pre-reshape MeshCoordinateRange.
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const size_t held_l1 = l1_allocated();
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    EXPECT_EQ(num_pending(), 2u);

    // Synchronize the device without calling Finish(), so the stamped workload and its L1 semaphore remain held across
    // reshape().
    metal::distributed::EventSynchronize(mesh_device_->mesh_command_queue().enqueue_record_event_to_host());
    EXPECT_EQ(num_pending(), 2u);

    mesh_device_->reshape(reshaped);

    // Launch 3 triggers release_completed_workloads(), polling launch 1's pre-reshape completion event and reclaiming
    // its pre-reshape L1 MeshBuffer.
    const Args reshaped_args = input();
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, reshaped_args);
    EXPECT_EQ(num_pending(), 2u) << "Launch 1 should be reclaimed after reshape while launches 2 and 3 remain held";
    EXPECT_LT(l1_allocated(), held_l1) << "Launch 1's factory-owned L1 semaphore should be released after reshape";

    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
}

// Fast dispatch: if MeshDevice::reshape() runs while a held-workload completion event is still pending in the
// completion reader thread, the reader must drain that event via its snapshotted local Device* list without racing on
// or querying out-of-bounds coordinates in the reshaped MeshDeviceView.
TEST_F(UncachedWorkloadLifetimeTest, ReshapeWithPendingHeldCompletionEventCompletesCleanly) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Fast-dispatch completion reader test requires fast dispatch";
    }
    const auto original_shape = mesh_device_->shape();
    const size_t mesh_size = original_shape.mesh_size();
    if (original_shape.dims() != 2 || mesh_size < 2) {
        GTEST_SKIP() << "Mesh reshape requires a 2D mesh with at least 2 devices to change coordinate space";
    }
    const auto num_devices = static_cast<uint32_t>(mesh_size);
    const auto reshaped = original_shape[0] == 1 ? metal::distributed::MeshShape(num_devices, 1)
                                                 : metal::distributed::MeshShape(1, num_devices);

    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    owned_semaphore_address_ = 0;

    // Launch 1: gated op on kCore (SD0) holding its factory-owned L1 GlobalSemaphore while gate stays closed.
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const metal::DeviceAddr owned_addr = owned_semaphore_address_;
    const size_t held_l1 = l1_allocated();
    EXPECT_EQ(num_pending(), 1u);

    // Launch 2: second uncached op on kCore (SD0) while gate is closed, stamping launch 1's completion event into the
    // FD completion queue so the completion reader blocks waiting for launch 1 to finish.
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    EXPECT_EQ(num_pending(), 2u);

    // Reshape while launch 1 is still blocked at the gate and its MeshReadEventDescriptor is still unread.
    mesh_device_->reshape(reshaped);

    // Open the gate and drain all commands and completion events.
    open(gate);
    metal::distributed::Finish(mesh_device_->mesh_command_queue());

    EXPECT_EQ(num_pending(), 0u);
    EXPECT_LT(l1_allocated(), held_l1);
    EXPECT_EQ(values_at(owned_addr), all(1));
}

// Fast dispatch: once a second uncached launch on SD0 stamps a completion event on a still-gated first op, a third
// uncached launch must see event_completed() == false and keep the first op (and its L1 semaphore) held until the gate
// opens.
TEST_F(UncachedWorkloadLifetimeTest, StampedRunningWorkloadStaysHeldUntilGateOpens) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Fast-dispatch stamped-event polling requires fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    owned_semaphore_address_ = 0;

    // Launch 1: gated op on kCore (SD0) holding its factory-owned GlobalSemaphore.
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const metal::DeviceAddr first_addr = owned_semaphore_address_;
    const size_t held_l1 = l1_allocated();
    EXPECT_EQ(num_pending(), 1u);

    // Launch 2: uncached op on kCore (SD0) while the gate is still closed; InFlight dispatch stamps completion on op 1.
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    EXPECT_EQ(num_pending(), 2u);

    // Launch 3: release_completed_workloads() polls op 1's stamped event via event_completed(), which must return false
    // while the gate remains closed.
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    EXPECT_EQ(num_pending(), 3u) << "Stamped op 1 must stay held while event_completed() is false";
    EXPECT_GE(l1_allocated(), held_l1);

    {
        auto competing = make_competing_semaphore_buffer(mesh_device_.get());
        EXPECT_NE(competing->address(), first_addr)
            << "Op 1's semaphore address must not be reused while op 1 is still running at the gate";
    }

    open(gate);
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(values_at(first_addr), all(1));
    EXPECT_LT(l1_allocated(), held_l1);
}

// Asynchronous slow dispatch: follow-up uncached launches on disjoint cores stamp completion on the still-gated op on
// kCore without waiting for cores idle, so SDMeshCommandQueue::event_completed() must return false and keep the gated
// op held until Finish().
TEST_F(UncachedWorkloadLifetimeSlowDispatchTest, AsyncSlowDispatchKeepsStampedRunningWorkloadHeld) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr || std::getenv("TT_METAL_EMULE_MODE") != nullptr) {
        GTEST_SKIP() << "Requires hardware slow dispatch mode";
    }
    mesh_device_->disable_and_clear_program_cache();
    ScopedAsyncSlowDispatch async_sd(mesh_device_.get());

    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    owned_semaphore_address_ = 0;

    // Launch 1: gated op on kCore holding its factory-owned GlobalSemaphore.
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const metal::DeviceAddr first_addr = owned_semaphore_address_;
    const size_t held_l1 = l1_allocated();
    EXPECT_EQ(num_pending(), 1u);

    // Launch 2: uncached op on disjoint kOpenerCore stamps completion (id = 1) on op 1 while num_workloads_idle_ == 0.
    (void)ttnn::device_operation::launch<GatedOp<NoopOpenerCoreFactory>>(Attrs{}, args);
    EXPECT_EQ(num_pending(), 2u);

    // Launch 3: uncached op on disjoint kThirdCore avoids intersecting {kCore, kOpenerCore} and invokes
    // release_completed_workloads(), where SDMeshCommandQueue::event_completed() must return false for op 1.
    (void)ttnn::device_operation::launch<GatedOp<NoopThirdCoreFactory>>(Attrs{}, args);
    EXPECT_EQ(num_pending(), 3u) << "Stamped op 1 must stay held while SDMeshCommandQueue::event_completed() is false";
    EXPECT_GE(l1_allocated(), held_l1);

    {
        auto competing = make_competing_semaphore_buffer(mesh_device_.get());
        EXPECT_NE(competing->address(), first_addr)
            << "Op 1's semaphore address must not be reused while op 1 is still running at the gate";
    }

    open(gate);
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(values_at(first_addr), all(1));
    EXPECT_LT(l1_allocated(), held_l1);
}

// A held workload must not hold up a workload enqueued after it on another sub-device: here the gated op on kCore
// waits for the op launched after it on kOpenerCore.
TEST_F(UncachedWorkloadLifetimeTest, HeldWorkloadDoesNotBlockOtherSubDevice) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const std::array sub_devices = {
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})};
    ScopedSubDeviceManager manager(mesh_device_.get(), sub_devices, kSubDeviceLocalL1Size);

    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    owned_semaphore_address_ = 0;

    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    EXPECT_EQ(num_pending(), 1u);
    // The opener's kernel binary upload is a buffer write, which waits for every sub-device of the stall group, so
    // the gated op must be out of it.
    mesh_device_->set_sub_device_stall_group({{metal::SubDeviceId{1}}});
    (void)ttnn::device_operation::launch<GatedOp<GateOpenerFactory>>(Attrs{.global_semaphores = {gate}}, args);
    // Hangs if holding the gated op stalls the opener's dispatch.
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 1u) << "A finish of the opener's sub-device should not release the gated op";

    mesh_device_->reset_sub_device_stall_group();
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(values_at(owned_semaphore_address_), all(1));
    EXPECT_EQ(num_pending(), 0u);
}

// Enqueuing an already-committed workload on the same sub-device as a gated uncached workload must not inject a
// CQ-wide completion-event prefetch stall that blocks subsequent commands on another sub-device.
TEST_F(UncachedWorkloadLifetimeTest, CommittedWorkloadAfterGatedOpDoesNotStallOtherSubDevice) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    const std::array sub_devices = {
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})};
    ScopedSubDeviceManager manager(mesh_device_.get(), sub_devices, kSubDeviceLocalL1Size);

    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();

    // Populate the program cache with NoopFactory so its binaries are Committed on SD0.
    mesh_device_->enable_program_cache();
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    metal::distributed::Finish(mesh_device_->mesh_command_queue());

    // Disable caching (keeping NoopFactory in the cache) and launch a gated uncached op on SD0.
    mesh_device_->get_program_cache().disable();
    owned_semaphore_address_ = 0;
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    EXPECT_EQ(num_pending(), 1u);

    // Re-enable caching and hit NoopFactory on SD0 (ProgramBinaryStatus::Committed). Completion stamping only runs for
    // InFlight binaries, so this must not emit a CQ-wide prefetch stall on dispatch_d ahead of SD1 commands below.
    // (NoopFactory's go signal still waits on SD0 in dispatch_s, so another program on this same CQ cannot launch
    // before SD0 finishes, whereas SD1 Finish/events travel only through prefetch and dispatch_d and must not stall.)
    mesh_device_->enable_program_cache();
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);

    mesh_device_->set_sub_device_stall_group({{metal::SubDeviceId{1}}});
    // Hangs if completion stamping emitted a CQ-wide prefetch stall for the Committed workload above.
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 1u) << "A finish of SD1 should not release the gated op on SD0";

    open(gate);
    mesh_device_->reset_sub_device_stall_group();
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(values_at(owned_semaphore_address_), all(1));
    EXPECT_EQ(num_pending(), 0u);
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
    EXPECT_EQ(quiesced.wait_for(kBlockCheckTimeout), std::future_status::timeout)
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
        std::async(std::launch::async, [&] { metal::distributed::Finish(mesh_device_->mesh_command_queue()); });
    EXPECT_EQ(finished.wait_for(kBlockCheckTimeout), std::future_status::timeout)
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
    EXPECT_EQ(mesh_device_->get_program_cache().num_entries(), 1u);
    EXPECT_EQ(num_pending(), 0u) << "A cached workload must not also be held on the command queue";
    metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(values_at(owned_semaphore_address_), all(1));
}

// Compile-only prepare() does not enqueue work onto the command queue, so it must not park an unexecuted workload.
TEST_F(UncachedWorkloadLifetimeTest, PrepareWithProgramCacheDisabledDoesNotHoldWorkload) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    const size_t baseline_l1 = l1_allocated();

    ttnn::device_operation::prepare<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    EXPECT_EQ(num_pending(), 0u) << "prepare() must not hold a never-dispatched workload";
    EXPECT_EQ(l1_allocated(), baseline_l1) << "prepare() factory allocations should be freed on return";
}

// A dry run on a mock queues the kernel builds and sends nothing to the command queue, so no completion would ever
// release a held workload. On a board a dry run does nothing.
TEST_F(UncachedWorkloadLifetimeTest, DryRunWithProgramCacheDisabledDoesNotHoldWorkload) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    const size_t baseline_l1 = l1_allocated();

    {
        const metal::internal::dry_run::Scope dry_run(metal::internal::dry_run::process_default_env());
        if (!metal::internal::dry_run::active(*mesh_device_)) {
            GTEST_SKIP() << "A dry run applies to mock devices only";
        }
        // A descriptor factory: its workload is constructed in a dry run too, unlike one made from ProgramSpecs.
        (void)ttnn::device_operation::launch<GatedOp<DescriptorSemaphoreFactory>>(
            Attrs{.global_semaphores = {gate}}, args);
    }
    EXPECT_EQ(num_pending(), 0u) << "A dry run must not hold a never-dispatched workload";
    EXPECT_EQ(l1_allocated(), baseline_l1) << "The factory's allocations should be freed when launch returns";
    metal::internal::dry_run::finish_queued_builds(
        metal::internal::dry_run::process_default_env(), /*drop_queued=*/true);
}

// Command-list recording retains factory-allocated resources on the builder and built CommandList rather than
// enqueuing the workload, so it must not park uncached workloads on the command queue.
TEST_F(UncachedWorkloadLifetimeTest, CommandListRecordingWithProgramCacheDisabledDoesNotHoldWorkload) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Command lists require fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    const size_t baseline_l1 = l1_allocated();

    {
        ttnn::command_list::CommandList command_list = [&] {
            ttnn::command_list::CommandListBuilder builder(*mesh_device_);
            {
                auto recording = builder.record_scope();
                (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(
                    Attrs{.global_semaphores = {gate}}, args);
                (void)ttnn::device_operation::launch<GatedOp<OpOwnedTensorFactory>>(
                    Attrs{.global_semaphores = {gate}}, args);
            }
            EXPECT_EQ(num_pending(), 0u) << "Command-list recording must not hold uncached workloads on the queue";
            EXPECT_EQ(mesh_device_->get_program_cache().num_entries(), 0u);
            EXPECT_GT(l1_allocated(), baseline_l1)
                << "CommandListBuilder should retain the recorded factories' L1 allocations";
            return builder.build(ttnn::QueueId{0});
        }();
        EXPECT_EQ(num_pending(), 0u) << "Building a command list must not hold workloads on the queue";
        EXPECT_GT(l1_allocated(), baseline_l1)
            << "Built CommandList should retain the recorded factories' L1 allocations";
    }

    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(l1_allocated(), baseline_l1)
        << "Destroying the CommandList without Finish should release all recorded factory allocations";
}

// Switching sub-device managers without a preceding Finish must wait for held workloads and free their sub-device-local
// L1 allocations before SubDeviceManagerTracker validates !has_allocations().
TEST_F(UncachedWorkloadLifetimeTest, SubDeviceManagerSwitchDrainsAndFreesHeldWorkloads) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const std::array sub_devices = {
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})};
    const metal::SubDeviceManagerId manager_a =
        mesh_device_->create_sub_device_manager(sub_devices, kSubDeviceLocalL1Size);
    const metal::SubDeviceManagerId manager_b =
        mesh_device_->create_sub_device_manager(sub_devices, kSubDeviceLocalL1Size);

    struct Cleanup {
        metal::distributed::MeshDevice* device = nullptr;
        metal::SubDeviceManagerId first;
        metal::SubDeviceManagerId second;

        ~Cleanup() {
            if (device != nullptr) {
                device->reset_sub_device_stall_group();
                device->clear_loaded_sub_device_manager();
                device->remove_sub_device_manager(second);
                device->remove_sub_device_manager(first);
            }
        }
    } cleanup{mesh_device_.get(), manager_a, manager_b};

    const Args args = input();

    // Phase 1: switching between two non-default sub-device managers via load_sub_device_manager().
    mesh_device_->load_sub_device_manager(manager_a);
    {
        const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
        (void)ttnn::device_operation::launch<GatedOp<SubDeviceLocalBufferFactory>>(
            Attrs{.global_semaphores = {gate}}, args);
        EXPECT_EQ(num_pending(), 1u);
        const size_t sd0_held = sub_device_l1_allocated(metal::SubDeviceId{0});
        EXPECT_GT(sd0_held, 0u);

        auto switched = std::async(std::launch::async, [&] { mesh_device_->load_sub_device_manager(manager_b); });
        EXPECT_EQ(switched.wait_for(kBlockCheckTimeout), std::future_status::timeout)
            << "load_sub_device_manager should wait for the op held at the gate";
        EXPECT_EQ(sub_device_l1_allocated(metal::SubDeviceId{0}), sd0_held)
            << "Sub-device-local L1 buffer should stay allocated while the op waits at the gate";
        open(gate);
        switched.get();
    }
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(mesh_device_->get_active_sub_device_manager_id(), manager_b);
    EXPECT_EQ(sub_device_l1_allocated(metal::SubDeviceId{0}), 0u);

    // Phase 2: switching back to the default sub-device manager via clear_loaded_sub_device_manager().
    {
        const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
        (void)ttnn::device_operation::launch<GatedOp<SubDeviceLocalBufferFactory>>(
            Attrs{.global_semaphores = {gate}}, args);
        EXPECT_EQ(num_pending(), 1u);
        const size_t sd0_held = sub_device_l1_allocated(metal::SubDeviceId{0});
        EXPECT_GT(sd0_held, 0u);

        auto cleared = std::async(std::launch::async, [&] { mesh_device_->clear_loaded_sub_device_manager(); });
        EXPECT_EQ(cleared.wait_for(kBlockCheckTimeout), std::future_status::timeout)
            << "clear_loaded_sub_device_manager should wait for the op held at the gate";
        EXPECT_EQ(sub_device_l1_allocated(metal::SubDeviceId{0}), sd0_held)
            << "Sub-device-local L1 buffer should stay allocated while the op waits at the gate";
        open(gate);
        cleared.get();
    }
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(mesh_device_->get_active_sub_device_manager_id(), mesh_device_->get_default_sub_device_manager_id());
}

// A workload is held for the command queue it was enqueued to: a miss, competing allocation, and finish on another
// queue must not release or clobber it while it still runs.
TEST_F(UncachedWorkloadLifetimeMultiCQTest, FinishOfOtherQueueKeepsHeldWorkload) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const std::array sub_devices = {
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})};
    ScopedSubDeviceManager manager(mesh_device_.get(), sub_devices, kSubDeviceLocalL1Size);

    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    // What the op on the second queue opens instead of the gate.
    const GlobalSemaphore other_gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    owned_semaphore_address_ = 0;

    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const metal::DeviceAddr cq0_owned_addr = owned_semaphore_address_;
    EXPECT_EQ(num_pending(0), 1u);
    const size_t held = l1_allocated();

    // The second op's kernel binary upload is a buffer write, which waits for every sub-device of the stall group,
    // so the gated op must be out of it.
    mesh_device_->set_sub_device_stall_group({{metal::SubDeviceId{1}}});
    // Competing L1 allocation while CQ0 is gated must not alias CQ0's held semaphore address.
    const GlobalSemaphore competing = make_semaphore(mesh_device_.get());
    EXPECT_NE(competing.address(), cq0_owned_addr);
    ttnn::with_command_queue_id(ttnn::QueueId(1), [&] {
        (void)ttnn::device_operation::launch<GatedOp<GateOpenerFactory>>(
            Attrs{.global_semaphores = {other_gate}}, args);
    });
    EXPECT_EQ(num_pending(1), 1u);
    metal::distributed::Finish(mesh_device_->mesh_command_queue(1));
    EXPECT_EQ(num_pending(1), 0u);
    EXPECT_EQ(num_pending(0), 1u) << "A miss and a finish on the second queue should not release the gated op";
    EXPECT_GE(l1_allocated(), held) << "The gated op's factory allocation should still be held";

    mesh_device_->reset_sub_device_stall_group();
    open(gate);
    metal::distributed::Finish(mesh_device_->mesh_command_queue(0));
    EXPECT_EQ(values_at(cq0_owned_addr), all(1));
    EXPECT_EQ(num_pending(0), 0u);
}

// Recording an internal held-completion event before a second uncached launch on CQ0 must not set CQOwnerState's
// ownership_event_id_ to that pre-workload event and let CQ1 steal SD0 via a later unrelated event on SD1.
TEST_F(UncachedWorkloadLifetimeMultiCQTest, ConsecutiveUncachedLaunchesPreserveSubDeviceCQOwnership) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const std::array sub_devices = {
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOpenerCore))})};
    ScopedSubDeviceManager manager(mesh_device_.get(), sub_devices, kSubDeviceLocalL1Size);

    const GlobalSemaphore gate = make_semaphore(mesh_device_.get());
    const Args args = input();
    owned_semaphore_address_ = 0;

    // Two consecutive uncached launches on CQ0/SD0: the second stamps a completion event for the first before
    // dispatching the gated op.
    (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    (void)ttnn::device_operation::launch<GatedOp<ParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const metal::DeviceAddr cq0_owned_addr = owned_semaphore_address_;

    // Record an unrelated event on SD1 on CQ0 and wait on it from CQ1. CQ0 must still own SD0 while the gated op runs.
    const auto sd1_event = mesh_device_->mesh_command_queue(0).enqueue_record_event({{metal::SubDeviceId{1}}});
    mesh_device_->mesh_command_queue(1).enqueue_wait_for_event(sd1_event);

    mesh_device_->set_sub_device_stall_group({{metal::SubDeviceId{1}}});
    EXPECT_ANY_THROW(ttnn::with_command_queue_id(ttnn::QueueId(1), [&] {
        (void)ttnn::device_operation::launch<GatedOp<NoopFactory>>(Attrs{}, args);
    })) << "CQ1 must not take ownership of SD0 while CQ0's gated workload is still running";

    mesh_device_->reset_sub_device_stall_group();
    open(gate);
    metal::distributed::Finish(mesh_device_->mesh_command_queue(0));
    EXPECT_EQ(values_at(cq0_owned_addr), all(1));
    EXPECT_EQ(num_pending(0), 0u);
}

}  // namespace uncached_workload_lifetime_test
