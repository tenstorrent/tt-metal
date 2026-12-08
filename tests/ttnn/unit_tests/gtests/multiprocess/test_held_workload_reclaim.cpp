// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Multi-host verification for uncached-workload retention:
// On a mesh spanning multiple hosts (which allocate in lockstep), completed held workloads are reclaimed periodically
// via a single-uint64 watermark all_reduce(MIN), while still-running workloads remain alive across hosts until their
// gate opens and completion is agreed upon.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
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

// Exceeds k_cross_host_reclaim_interval (64) so at least one periodic watermark all_reduce runs during the loop.
constexpr std::size_t kSustainedLoopIterations = 72;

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

struct EmptyParkedSemaphoreFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const Attrs& /*attrs*/,
        const Args& args,
        Tensor& /*output*/,
        const ttnn::MeshCoordinateRangeSet& tensor_coords) {
        tt::tt_metal::WorkloadDescriptor workload;
        workload.semaphores.push_back(
            ttnn::global_semaphore::create_global_semaphore(args.input.device(), CoreRangeSet(CoreRange(kCore)), 0));
        for (const auto& range : tensor_coords.ranges()) {
            tt::tt_metal::ProgramDescriptor desc;
            tt::tt_metal::KernelDescriptor kernel;
            kernel.kernel_source = kEmptySource;
            kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::SOURCE_CODE;
            kernel.core_ranges = CoreRangeSet(CoreRange(kCore));
            kernel.config = tt::tt_metal::ReaderConfigDescriptor{};
            desc.kernels.push_back(std::move(kernel));
            workload.programs.push_back({range, std::move(desc)});
        }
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
        const std::vector<uint32_t> runtime_args = {
            static_cast<uint32_t>(attrs.global_semaphores[0].address()),
            static_cast<uint32_t>(workload.semaphores.front().address())};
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

class MultiHostHeldWorkloadReclaimTest : public tt::tt_metal::MeshDevice2x4Fixture {
protected:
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

}  // namespace
}  // namespace held_workload_reclaim_test
