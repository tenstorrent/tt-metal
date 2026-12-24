// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Multi-host verification for uncached-workload retention:
// On a mesh spanning multiple hosts (which allocate in lockstep), completed held workloads are reclaimed periodically
// via a fixed-size per-sub-device watermark all_reduce(MIN) outside api_mutex_, while still-running workloads remain
// alive across hosts until their gate opens and completion is agreed upon.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/utils/program_cache.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <internal/mesh_device.hpp>

#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace held_workload_reclaim_test {
namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::GlobalSemaphore;
using ttnn::Tensor;

const CoreCoord kCore{0, 0};
const CoreCoord kOtherCore{1, 0};

// Local L1 allocator reservation per sub-device manager: large enough for a small sub-device-local allocation.
constexpr tt::tt_metal::DeviceAddr kSubDeviceLocalL1Size = 3200;

// Exceeds k_cross_host_reclaim_interval (64) so at least one periodic watermark all_reduce runs during the loop.
constexpr std::size_t kSustainedLoopIterations = 72;

// Thread-local sink bound by the test fixture so gated factory calls can report their owned semaphore address.
thread_local tt::tt_metal::DeviceAddr* t_owned_semaphore_address = nullptr;

constexpr const char* kEmptySource = R"(
#include "api/dataflow/dataflow_api.h"
void kernel_main() {}
)";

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
    std::vector<GlobalSemaphore> global_semaphores;
};
struct Args {
    Tensor input;
};

tt::tt_metal::WorkloadDescriptor make_empty_workload(
    const ttnn::MeshCoordinateRangeSet& tensor_coords, const CoreCoord& core) {
    tt::tt_metal::WorkloadDescriptor workload;
    for (const auto& range : tensor_coords.ranges()) {
        tt::tt_metal::ProgramDescriptor desc;
        tt::tt_metal::KernelDescriptor kernel;
        kernel.kernel_source = kEmptySource;
        kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::SOURCE_CODE;
        kernel.core_ranges = CoreRangeSet(CoreRange(core));
        kernel.config = tt::tt_metal::ReaderConfigDescriptor{};
        desc.kernels.push_back(std::move(kernel));
        workload.programs.push_back({range, std::move(desc)});
    }
    return workload;
}

std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> make_competing_semaphore_buffer(
    tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const CoreRangeSet cores{CoreRange(kCore)};
    auto shard_parameters =
        tt::tt_metal::ShardSpecBuffer(cores, {1, 1}, tt::tt_metal::ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    return tt::tt_metal::distributed::MeshBuffer::create(
        tt::tt_metal::distributed::ReplicatedBufferConfig{.size = sizeof(uint32_t)},
        tt::tt_metal::distributed::DeviceLocalBufferConfig{
            .page_size = sizeof(uint32_t),
            .buffer_type = tt::tt_metal::BufferType::L1,
            .sharding_args = tt::tt_metal::BufferShardingArgs(
                std::move(shard_parameters), tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED),
        },
        mesh_device);
}

struct EmptyNoAllocFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& /*args*/,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        return make_empty_workload(tensor_coords, kCore);
    }
};

struct EmptyOnOtherCoreFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& /*args*/,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        return make_empty_workload(tensor_coords, kOtherCore);
    }
};

struct EmptyParkedSemaphoreFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& args,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        auto workload = make_empty_workload(tensor_coords, kCore);
        workload.semaphores.push_back(
            ttnn::global_semaphore::create_global_semaphore(args.input.device(), CoreRangeSet(CoreRange(kCore)), 0));
        return workload;
    }
};

struct EmptyParkedSemaphoreOnOtherCoreFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& args,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        auto workload = make_empty_workload(tensor_coords, kOtherCore);
        workload.semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(
            args.input.device(), CoreRangeSet(CoreRange(kOtherCore)), 0));
        return workload;
    }
};

struct GatedParkedSemaphoreFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& attrs, const Args& args, Tensor& /*output*/, const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        TT_FATAL(!attrs.global_semaphores.empty(), "Attrs must contain a gate GlobalSemaphore");
        tt::tt_metal::WorkloadDescriptor workload;
        workload.semaphores.push_back(
            ttnn::global_semaphore::create_global_semaphore(args.input.device(), CoreRangeSet(CoreRange(kCore)), 0));
        const auto owned_addr = workload.semaphores.front().address();
        if (t_owned_semaphore_address != nullptr) {
            *t_owned_semaphore_address = owned_addr;
        }
        const std::vector<uint32_t> runtime_args = {
            static_cast<uint32_t>(attrs.global_semaphores[0].address()), static_cast<uint32_t>(owned_addr)};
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

template <typename Factory>
struct TestOp {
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

// Reuses the input tensor as its output so cache hits perform zero device allocations and can run asymmetrically on
// one rank without diverging lockstep mesh allocators.
template <typename Factory>
struct ZeroAllocTestOp {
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
        const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
        return tensor_args.input;
    }
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&) {
        return ttsl::hash::hash_objects_with_default_seed(0);
    }
};

struct ScopedSubDeviceManager {
    tt::tt_metal::distributed::MeshDevice* device = nullptr;
    tt::tt_metal::SubDeviceManagerId id;

    ScopedSubDeviceManager(
        tt::tt_metal::distributed::MeshDevice* mesh_device,
        ttsl::Span<const tt::tt_metal::SubDevice> sub_devices,
        tt::tt_metal::DeviceAddr local_l1_size) :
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

class MultiHostHeldWorkloadReclaimTest : public tt::tt_metal::MeshDevice2x4Fixture {
protected:
    tt::tt_metal::DeviceAddr owned_semaphore_address_ = 0;

    void SetUp() override {
        tt::tt_metal::MeshDevice2x4Fixture::SetUp();
        if (IsSkipped()) {
            return;
        }
        owned_semaphore_address_ = 0;
        t_owned_semaphore_address = &owned_semaphore_address_;
    }

    void TearDown() override {
        t_owned_semaphore_address = nullptr;
        tt::tt_metal::MeshDevice2x4Fixture::TearDown();
    }

    Args input() const {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, 1, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::UINT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        return {.input = Tensor::from_vector(std::vector<uint32_t>(32, 0), spec, mesh_device_.get())};
    }

    size_t l1_allocated() const {
        return mesh_device_->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;
    }

    void open_local_gates(const GlobalSemaphore& gate) {
        for (const auto chip_id : mesh_device_->get_device_ids()) {
            std::vector<uint32_t> one = {1};
            tt::tt_metal::detail::WriteToDeviceL1(
                tt::tt_metal::internal::get_device(*mesh_device_, chip_id),
                kCore,
                static_cast<uint32_t>(gate.address()),
                one);
        }
    }

    std::vector<uint32_t> read_local_words(tt::tt_metal::DeviceAddr address) {
        std::vector<uint32_t> out;
        for (const auto chip_id : mesh_device_->get_device_ids()) {
            std::vector<uint32_t> word;
            tt::tt_metal::detail::ReadFromDeviceL1(
                tt::tt_metal::internal::get_device(*mesh_device_, chip_id),
                kCore,
                static_cast<uint32_t>(address),
                sizeof(uint32_t),
                word);
            TT_FATAL(!word.empty(), "Expected one uint32_t word from ReadFromDeviceL1 for chip {}", chip_id);
            out.push_back(word[0]);
        }
        return out;
    }

    size_t num_pending() const {
        return tt::tt_metal::internal::num_held_workloads(*mesh_device_, mesh_device_->mesh_command_queue());
    }
};

TEST_F(MultiHostHeldWorkloadReclaimTest, SustainedUncachedLoopReclaimsAcrossHosts) {
    mesh_device_->disable_and_clear_program_cache();
    const Args args = input();

    for (std::size_t i = 0; i < kSustainedLoopIterations; ++i) {
        (void)ttnn::device_operation::launch<TestOp<EmptyParkedSemaphoreFactory>>(Attrs{}, args);
    }

    // Periodic watermark all_reduce(MIN) should have reclaimed earlier completed workloads without needing Finish().
    EXPECT_LT(num_pending(), kSustainedLoopIterations)
        << "Completed workloads should be reclaimed across hosts during a sustained uncached loop";

    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
}

TEST_F(MultiHostHeldWorkloadReclaimTest, GatedWorkloadStaysHeldAcrossHostsUntilGateOpens) {
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate =
        ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), CoreRangeSet(CoreRange(kCore)), 0);
    const Args args = input();

    (void)ttnn::device_operation::launch<TestOp<GatedParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const size_t held_l1 = l1_allocated();
    EXPECT_EQ(num_pending(), 1u);

    open_local_gates(gate);
    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_LT(l1_allocated(), held_l1);
}

// The first uncached no-op on SD0 stamps a completion event on the still-gated workload, so the periodic multi-host
// watermark all_reduce(MIN) must see event_completed() == false and keep the workload and its semaphore held.
TEST_F(MultiHostHeldWorkloadReclaimTest, StampedRunningWorkloadStaysHeldAcrossHostsUntilGateOpens) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Fast-dispatch stamped-event polling requires fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const GlobalSemaphore gate =
        ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), CoreRangeSet(CoreRange(kCore)), 0);
    const Args args = input();
    owned_semaphore_address_ = 0;

    (void)ttnn::device_operation::launch<TestOp<GatedParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const auto owned_addr = owned_semaphore_address_;
    const size_t held_l1 = l1_allocated();
    EXPECT_EQ(num_pending(), 1u);

    // The dispatcher stalls on the first stamped event until the gate opens, so every launch below stays queued.
    for (std::size_t i = 0; i < kSustainedLoopIterations; ++i) {
        (void)ttnn::device_operation::launch<TestOp<EmptyOnOtherCoreFactory>>(Attrs{}, args);
    }

    EXPECT_EQ(num_pending(), 1u + kSustainedLoopIterations)
        << "The stamped, still-running gated workload must hold back the SD0 watermark on every host";
    EXPECT_GE(l1_allocated(), held_l1);

    {
        auto competing = make_competing_semaphore_buffer(mesh_device_.get());
        EXPECT_NE(competing->address(), owned_addr)
            << "The gated workload's semaphore address must not be reused while it is still running at the gate";
    }

    open_local_gates(gate);
    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_LT(l1_allocated(), held_l1);
    EXPECT_EQ(read_local_words(owned_addr), std::vector<uint32_t>(mesh_device_->get_device_ids().size(), 1u));
}

// A gated uncached workload on SD0 must stay alive across periodic multi-host watermark all_reduce(MIN) passes, while
// completed uncached workloads on SD1 are reclaimed without being head-of-line blocked by SD0.
TEST_F(MultiHostHeldWorkloadReclaimTest, GatedWorkloadSurvivesPeriodicWatermarkReclaimWhileOtherSubDeviceReclaims) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Sub-device managers need fast dispatch";
    }
    mesh_device_->disable_and_clear_program_cache();
    const std::array sub_devices = {
        tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOtherCore))})};
    ScopedSubDeviceManager manager(mesh_device_.get(), sub_devices, kSubDeviceLocalL1Size);

    const GlobalSemaphore gate =
        ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), CoreRangeSet(CoreRange(kCore)), 0);
    const Args args = input();
    owned_semaphore_address_ = 0;

    (void)ttnn::device_operation::launch<TestOp<GatedParkedSemaphoreFactory>>(Attrs{.global_semaphores = {gate}}, args);
    const auto owned_addr = owned_semaphore_address_;
    const size_t gated_l1 = l1_allocated();
    EXPECT_EQ(num_pending(), 1u);

    // Run more than k_cross_host_reclaim_interval uncached ops on SD1 while SD0 remains gated.
    const std::array sd1{tt::tt_metal::SubDeviceId{1}};
    mesh_device_->set_sub_device_stall_group(sd1);
    for (std::size_t i = 0; i < kSustainedLoopIterations; ++i) {
        (void)ttnn::device_operation::launch<TestOp<EmptyParkedSemaphoreOnOtherCoreFactory>>(Attrs{}, args);
    }

    EXPECT_LT(num_pending(), 1u + kSustainedLoopIterations)
        << "Completed SD1 workloads should be reclaimed across hosts without head-of-line blocking on gated SD0";

    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue(), sd1);
    EXPECT_EQ(num_pending(), 1u) << "Gated SD0 workload must survive periodic watermark reclaim and SD1 Finish()";
    EXPECT_GE(l1_allocated(), gated_l1);

    open_local_gates(gate);
    mesh_device_->reset_sub_device_stall_group();
    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_LT(l1_allocated(), gated_l1);
    EXPECT_EQ(read_local_words(owned_addr), std::vector<uint32_t>(mesh_device_->get_device_ids().size(), 1u));
}

// When no workloads are held, sub-device manager switches and quiesce_devices() must skip the cross-host drain
// barrier; when workloads are held collectively on active ranks, they drain cleanly on every rank.
TEST_F(MultiHostHeldWorkloadReclaimTest, SubDeviceSwitchSkipsBarrierWhenNoWorkloadsHeld) {
    struct DummySharedVars {};
    const auto hold_dummy_collectively = [&] {
        tt::tt_metal::distributed::MeshWorkload empty_workload;
        tt::tt_metal::program_cache::detail::CachedProgramFactory owner(
            tt::tt_metal::program_cache::detail::CachedMeshWorkload<DummySharedVars>(
                tt::tt_metal::distributed::MeshWorkload{}, DummySharedVars{}),
            /*program_factory_index=*/0);
        tt::tt_metal::internal::hold_until_complete(
            *mesh_device_, mesh_device_->mesh_command_queue(), empty_workload, std::move(owner));
        EXPECT_EQ(num_pending(), 1u);
    };

    hold_dummy_collectively();
    mesh_device_->quiesce_devices();
    EXPECT_EQ(num_pending(), 0u);

    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        return;
    }

    const std::array sub_devices = {
        tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kCore))}),
        tt::tt_metal::SubDevice(std::array{CoreRangeSet(CoreRange(kOtherCore))})};
    const auto manager_id = mesh_device_->create_sub_device_manager(sub_devices, kSubDeviceLocalL1Size);

    // With no workloads held, switching on rank 0 alone must not enter a cross-host barrier (which would deadlock).
    const auto& world = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    if (*world->rank() == 0) {
        mesh_device_->load_sub_device_manager(manager_id);
        mesh_device_->clear_loaded_sub_device_manager();
    }
    world->barrier();

    // With workloads held collectively (even if the program cache is enabled), switches still drain across all ranks.
    mesh_device_->enable_program_cache();
    hold_dummy_collectively();
    mesh_device_->load_sub_device_manager(manager_id);
    EXPECT_EQ(num_pending(), 0u);

    hold_dummy_collectively();
    mesh_device_->clear_loaded_sub_device_manager();
    EXPECT_EQ(num_pending(), 0u);

    mesh_device_->remove_sub_device_manager(manager_id);
}

// With the program cache enabled, cached dispatches must not enter cross-host reclamation collectives.
TEST_F(MultiHostHeldWorkloadReclaimTest, CachedHotPathDoesNotRunCrossHostCollective) {
    mesh_device_->enable_program_cache();
    mesh_device_->clear_program_cache();
    const Args args = input();

    // Populate the program cache collectively on both ranks.
    (void)ttnn::device_operation::launch<ZeroAllocTestOp<EmptyNoAllocFactory>>(Attrs{}, args);
    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
    EXPECT_EQ(mesh_device_->get_program_cache().num_entries(), 1u);

    // Dispatch more than k_cross_host_reclaim_interval cached hits on rank 0 only; deadlocks if the cached hot path
    // runs an all_reduce collective.
    const auto& world = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    if (*world->rank() == 0) {
        for (std::size_t i = 0; i < kSustainedLoopIterations; ++i) {
            (void)ttnn::device_operation::launch<ZeroAllocTestOp<EmptyNoAllocFactory>>(Attrs{}, args);
        }
    }

    tt::tt_metal::distributed::Finish(mesh_device_->mesh_command_queue());
    EXPECT_EQ(num_pending(), 0u);
}

// On a submesh where a rank has no local devices (DummyMeshCommandQueue), ttnn::device_operation::launch
// short-circuits on is_remote_only() without holding workloads, while direct release_completed_workloads() and
// EnqueueMeshWorkload() drain workloads held on that inactive queue without requiring Finish().
TEST_F(MultiHostHeldWorkloadReclaimTest, InactiveRankReclaimsUncachedWorkloadsWithoutFinish) {
    auto submesh = mesh_device_->create_submesh(tt::tt_metal::distributed::MeshShape(1, 1));
    ASSERT_NE(submesh, nullptr);
    submesh->disable_and_clear_program_cache();

    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, 1, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::UINT32,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
            tt::tt_metal::MemoryConfig{}));
    const Args args{.input = Tensor::from_vector(std::vector<uint32_t>(32, 0), spec, submesh.get())};

    auto& cq = submesh->mesh_command_queue();
    const auto submesh_pending = [&] { return tt::tt_metal::internal::num_held_workloads(*submesh, cq); };

    for (std::size_t i = 0; i < kSustainedLoopIterations; ++i) {
        (void)ttnn::device_operation::launch<TestOp<EmptyParkedSemaphoreFactory>>(Attrs{}, args);
    }

    if (submesh->get_device_ids().empty()) {
        // launch_operation() returns early on is_remote_only() before launch_operation_with_adapter or
        // hold_until_complete runs, so no workloads are held on the inactive rank after the launch loop.
        EXPECT_EQ(submesh_pending(), 0u);

        struct DummySharedVars {};
        tt::tt_metal::distributed::MeshWorkload empty_workload;
        const auto hold_dummy_workload = [&] {
            tt::tt_metal::program_cache::detail::CachedProgramFactory owner(
                tt::tt_metal::program_cache::detail::CachedMeshWorkload<DummySharedVars>(
                    tt::tt_metal::distributed::MeshWorkload{}, DummySharedVars{}),
                /*program_factory_index=*/0);
            tt::tt_metal::internal::hold_until_complete(*submesh, cq, empty_workload, std::move(owner));
            EXPECT_EQ(submesh_pending(), 1u);
        };

        // Direct release_completed_workloads() must drain held workloads on DummyMeshCommandQueue.
        hold_dummy_workload();
        tt::tt_metal::internal::release_completed_workloads(*submesh, cq);
        EXPECT_EQ(submesh_pending(), 0u);

        // A subsequent distributed::EnqueueMeshWorkload also releases any workload held on the inactive queue without
        // requiring Finish() or release_completed_workloads().
        hold_dummy_workload();
        tt::tt_metal::distributed::EnqueueMeshWorkload(cq, empty_workload, /*blocking=*/false);
        EXPECT_EQ(submesh_pending(), 0u);
    } else {
        EXPECT_LT(submesh_pending(), kSustainedLoopIterations)
            << "Active rank should reclaim completed workloads during a sustained uncached loop";
    }

    tt::tt_metal::distributed::Finish(cq);
    EXPECT_EQ(submesh_pending(), 0u);
}

}  // namespace
}  // namespace held_workload_reclaim_test
