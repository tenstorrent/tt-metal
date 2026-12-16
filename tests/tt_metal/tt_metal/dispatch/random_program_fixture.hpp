// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "command_queue_fixture.hpp"
#include "common/env_lib.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <gtest/gtest.h>
#include <tt-metalium/data_formats/data_format.hpp>
#include "impl/buffers/semaphore.hpp"
#include "dispatch_test_utils.hpp"
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace tt::tt_metal {

// DM-visible tile counters per Tensix; must match the accessor ladders in the _2_0 kernels.
constexpr uint32_t k_gen2_max_num_dfbs = 16;

class UnitMeshRandomProgramFixture : virtual public UnitMeshCQSingleCardProgramFixture {
protected:
    static const uint32_t MIN_KERNEL_SIZE_BYTES = 20;
    static const uint32_t MAX_KERNEL_SIZE_BYTES = 4096;

    static const uint32_t MIN_KERNEL_RUNTIME_MICROSECONDS = 100;
    static const uint32_t MAX_KERNEL_RUNTIME_MICROSECONDS = 20000;

    static const uint32_t MIN_NUM_RUNTIME_ARGS = 0;
    static const uint32_t MAX_NUM_RUNTIME_ARGS = kMaxTestRuntimeArgs;
    static constexpr uint32_t UNIQUE_RUNTIME_ARGS_VAL_OFFSET = 50;
    static constexpr uint32_t COMMON_RUNTIME_ARGS_VAL_OFFSET = 100;

    static const uint32_t MIN_NUM_SEMS = 0;
    static const uint32_t MAX_NUM_SEMS = NUM_SEMAPHORES;

    static const uint32_t MIN_NUM_CBS = 0;
    static const uint32_t CB_PAGE_SIZE_ALIGNMENT = 16;
    static const uint32_t MIN_CB_PAGE_SIZE = 16;
    static const uint32_t MAX_CB_PAGE_SIZE = 64;
    static const uint32_t MIN_CB_TOTAL_SIZE = MAX_CB_PAGE_SIZE;
    static const uint32_t MAX_CB_TOTAL_SIZE = 2048;

    struct KernelProperties {
        uint32_t min_kernel_size_bytes;
        uint32_t max_kernel_size_bytes;
        uint32_t min_kernel_runtime_microseconds;
        uint32_t max_kernel_runtime_microseconds;
        uint32_t min_num_rt_args;
        uint32_t max_num_rt_args;
        uint32_t min_num_sems;
        uint32_t max_num_sems;
        uint32_t min_num_cbs;
        uint32_t max_num_cbs{};
        KernelProperties() :
            min_kernel_size_bytes(MIN_KERNEL_SIZE_BYTES),
            max_kernel_size_bytes(MAX_KERNEL_SIZE_BYTES),
            min_kernel_runtime_microseconds(MIN_KERNEL_RUNTIME_MICROSECONDS),
            max_kernel_runtime_microseconds(MAX_KERNEL_RUNTIME_MICROSECONDS),
            min_num_rt_args(MIN_NUM_RUNTIME_ARGS),
            max_num_rt_args(MAX_NUM_RUNTIME_ARGS),
            min_num_sems(MIN_NUM_SEMS),
            max_num_sems(MAX_NUM_SEMS),
            min_num_cbs(MIN_NUM_CBS) {}
    };

    static const uint32_t NUM_WORKLOADS = 75;

    std::shared_ptr<distributed::MeshDevice> device_;

    void SetUp() override {
        UnitMeshCQSingleCardProgramFixture::SetUp();
        if (!::testing::Test::IsSkipped()) {
            // Parent may have skipped
            this->device_ = this->devices_[0];
            this->initialize_seed();
        }
    }

    void initialize_seed() {
        const uint32_t seed = tt::parse_env("TT_METAL_SEED", static_cast<uint32_t>(time(nullptr)));
        log_info(tt::LogTest, "Using seed: {}", seed);
        srand(seed);
    }
    // One random data-movement kernel on every worker core, with random DFBs, semaphores and runtime args.
    // Semaphores are not value checked: Metal 2.0 semaphores always start at zero.
    Program create_program_with_kernel(
        const bool simple_kernel = false, KernelProperties kernel_properties = KernelProperties()) {
        using namespace tt::tt_metal::experimental;

        if (kernel_properties.max_num_cbs == 0) {
            kernel_properties.max_num_cbs = max_dfbs_;
        }
        // Quasar reports 64 CBs, more DFBs than a node has tile counters for.
        kernel_properties.max_num_cbs = std::min(kernel_properties.max_num_cbs, k_gen2_max_num_dfbs);
        kernel_properties.min_num_cbs = std::min(kernel_properties.min_num_cbs, kernel_properties.max_num_cbs);
        const CoreRangeSet cores = this->get_worker_cores();

        std::vector<uint32_t> sem_ids;
        std::vector<uint32_t> entry_sizes;
        std::vector<uint32_t> num_entries;
        std::vector<uint32_t> unique_rt_args;
        std::vector<uint32_t> common_rt_args;
        uint32_t num_unique_rt_args = 0;

        if (!simple_kernel) {
            const uint32_t num_sems =
                this->generate_random_num(kernel_properties.min_num_sems, kernel_properties.max_num_sems);
            for (uint32_t i = 0; i < num_sems; i++) {
                sem_ids.push_back(i);
            }

            const uint32_t num_dfbs =
                this->generate_random_num(kernel_properties.min_num_cbs, kernel_properties.max_num_cbs);
            for (uint32_t i = 0; i < num_dfbs; i++) {
                const uint32_t entry_size =
                    this->generate_random_num(MIN_CB_PAGE_SIZE, MAX_CB_PAGE_SIZE, CB_PAGE_SIZE_ALIGNMENT);
                const uint32_t total_size = this->generate_random_num(MIN_CB_TOTAL_SIZE, MAX_CB_TOTAL_SIZE, entry_size);
                entry_sizes.push_back(entry_size);
                num_entries.push_back(total_size / entry_size);
            }

            std::tie(unique_rt_args, common_rt_args) = this->generate_runtime_args(
                sem_ids, entry_sizes, kernel_properties.min_num_rt_args, kernel_properties.max_num_rt_args);
            num_unique_rt_args = unique_rt_args.size() - sem_ids.size() - entry_sizes.size();
        }

        const uint32_t kernel_size_bytes =
            this->generate_random_num(kernel_properties.min_kernel_size_bytes, kernel_properties.max_kernel_size_bytes);
        const uint32_t kernel_runtime_microseconds = this->generate_random_num(
            kernel_properties.min_kernel_runtime_microseconds, kernel_properties.max_kernel_runtime_microseconds);

        KernelSpec::CompilerOptions::Defines defines;
        defines.emplace("KERNEL_SIZE_BYTES", std::to_string(kernel_size_bytes));
        defines.emplace("KERNEL_RUNTIME_MICROSECONDS", std::to_string(kernel_runtime_microseconds));
        // NUM_DFBS would collide with the firmware's dfb::NUM_DFBS constant.
        defines.emplace("NUM_TEST_DFBS", std::to_string(entry_sizes.size()));
        defines.emplace("NUM_TEST_SEMS", std::to_string(sem_ids.size()));

        // Gen2 rejects a DM kernel bound as both ends of a DFB, so a blank compute kernel consumes.
        Group<DataflowBufferSpec> dataflow_buffers;
        Group<KernelSpec::DFBBinding> producer_bindings;
        Group<KernelSpec::DFBBinding> consumer_bindings;
        for (uint32_t i = 0; i < entry_sizes.size(); i++) {
            const DFBSpecName dfb_name{"dfb_" + std::to_string(i)};
            dataflow_buffers.push_back(DataflowBufferSpec{
                .unique_id = dfb_name,
                .entry_size = entry_sizes[i],
                .num_entries = num_entries[i],
                .data_format_metadata = tt::DataFormat::Float16_b,
            });
            producer_bindings.push_back(KernelSpec::DFBBinding{
                .dfb_spec_name = dfb_name,
                .accessor_name = dfb_name.get(),
                .endpoint_type = KernelSpec::DFBBinding::EndpointType::PRODUCER,
            });
            consumer_bindings.push_back(KernelSpec::DFBBinding{
                .dfb_spec_name = dfb_name,
                .accessor_name = dfb_name.get() + "_in",
                .endpoint_type = KernelSpec::DFBBinding::EndpointType::CONSUMER,
            });
        }

        Group<SemaphoreSpec> semaphores;
        Group<KernelSpec::SemaphoreBinding> semaphore_bindings;
        for (uint32_t sem_id : sem_ids) {
            const SemaphoreSpecName sem_name{"sem_" + std::to_string(sem_id)};
            semaphores.push_back(SemaphoreSpec{
                .unique_id = sem_name,
                .target_nodes = cores,
            });
            semaphore_bindings.push_back(KernelSpec::SemaphoreBinding{
                .semaphore_spec_name = sem_name,
                .accessor_name = sem_name.get(),
            });
        }

        const KernelSpecName name{"dispatcher_kernel_size_and_runtime"};
        KernelSpec kernel_spec{
            .unique_id = name,
            .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/command_queue/"
                                            "dispatcher_kernel_size_and_runtime_2_0.cpp"},
            .num_threads = 1,
            .compiler_options = {.defines = std::move(defines)},
            .dfb_bindings = producer_bindings,
            .semaphore_bindings = semaphore_bindings,
            .compile_time_args =
                {{"num_unique_rt_args", num_unique_rt_args},
                 {"num_common_rt_args", static_cast<uint32_t>(common_rt_args.size())},
                 {"unique_rt_args_vals_offset", UNIQUE_RUNTIME_ARGS_VAL_OFFSET},
                 {"common_rt_args_vals_offset", COMMON_RUNTIME_ARGS_VAL_OFFSET},
                 {"num_sems", static_cast<uint32_t>(sem_ids.size())}},
            // Implicit sync takes a transaction id per DFB from a pool of 24.
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = this->get_processor(),
                            .noc = NOC::RISCV_0_default,
                        },
                    .config_2xx =
                        DataMovementHardwareConfig::DataMovement2XXConfig{
                            .disable_dfb_implicit_sync_for_all = true,
                        },
                },
            .advanced_options =
                KernelAdvancedOptions{
                    .num_runtime_varargs = static_cast<uint32_t>(unique_rt_args.size()),
                    .num_common_runtime_varargs = static_cast<uint32_t>(common_rt_args.size()),
                },
        };

        Group<KernelSpec> kernels{kernel_spec};
        Group<KernelSpecName> work_unit_kernels{name};
        const KernelSpecName consumer_name{"dfb_consumer"};
        if (!consumer_bindings.empty()) {
            kernels.push_back(KernelSpec{
                .unique_id = consumer_name,
                .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp"},
                .num_threads = 1,
                .dfb_bindings = consumer_bindings,
                .hw_config = ComputeHardwareConfig{},
            });
            work_unit_kernels.push_back(consumer_name);
        }

        ProgramSpec spec{
            .name = "random_program",
            .kernels = kernels,
            .dataflow_buffers = dataflow_buffers,
            .semaphores = semaphores,
            .work_units = {WorkUnitSpec{
                .name = "work_unit",
                .kernels = work_unit_kernels,
                .target_nodes = cores,
            }},
        };
        Program program(*device_, spec);

        if (!unique_rt_args.empty() || !common_rt_args.empty()) {
            ProgramRunArgs run_args;
            ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = name};
            for (const CoreRange& core_range : cores.ranges()) {
                for (const CoreCoord& core_coord : core_range) {
                    kernel_run_args.advanced_options.runtime_varargs[core_coord] = unique_rt_args;
                }
            }
            kernel_run_args.advanced_options.common_runtime_varargs = common_rt_args;
            run_args.kernel_run_args.push_back(std::move(kernel_run_args));
            program.set_program_run_args(run_args);
        }
        return program;
    }

    std::pair<std::vector<uint32_t>, std::vector<uint32_t>> generate_runtime_args(
        const std::vector<uint32_t>& sem_ids,
        const std::vector<uint32_t>& cb_page_sizes,
        const uint32_t min = MIN_NUM_RUNTIME_ARGS,
        const uint32_t max = MAX_NUM_RUNTIME_ARGS) {
        const uint32_t num_sems = sem_ids.size();
        const uint32_t num_cbs = cb_page_sizes.size();
        TT_FATAL(
            max >= num_sems + num_cbs,
            "Max number of runtime args to generate must be >= number of semaphores + number of circular buffers "
            "created");

        const uint32_t max_num_unique_rt_args = max - num_sems - num_cbs;
        const uint32_t min_num_unique_rt_args =
            static_cast<uint32_t>(std::max(static_cast<int>(min - num_sems - num_cbs), 0));
        const uint32_t num_unique_rt_args = this->generate_random_num(min_num_unique_rt_args, max_num_unique_rt_args);

        const uint32_t max_num_common_rt_args = max_num_unique_rt_args - num_unique_rt_args;
        const uint32_t num_common_rt_args = this->generate_random_num(0, max_num_common_rt_args);

        auto [unique_rt_args, common_rt_args] = create_runtime_args(
            num_unique_rt_args, num_common_rt_args, UNIQUE_RUNTIME_ARGS_VAL_OFFSET, COMMON_RUNTIME_ARGS_VAL_OFFSET);

        unique_rt_args.insert(unique_rt_args.end(), sem_ids.begin(), sem_ids.end());
        unique_rt_args.insert(unique_rt_args.end(), cb_page_sizes.begin(), cb_page_sizes.end());

        return {unique_rt_args, common_rt_args};
    }

    KernelProperties get_small_kernel_properties() {
        KernelProperties small_kernel_properties;
        small_kernel_properties.min_kernel_size_bytes = MIN_KERNEL_SIZE_BYTES;
        small_kernel_properties.max_kernel_size_bytes = MAX_KERNEL_SIZE_BYTES * (2.0 / 10);
        small_kernel_properties.min_kernel_runtime_microseconds = MIN_KERNEL_RUNTIME_MICROSECONDS;
        small_kernel_properties.max_kernel_runtime_microseconds = MAX_KERNEL_RUNTIME_MICROSECONDS * (2.0 / 10);
        small_kernel_properties.max_num_rt_args = MAX_NUM_RUNTIME_ARGS * (3.0 / 10);
        small_kernel_properties.min_num_sems = MIN_NUM_SEMS;
        small_kernel_properties.max_num_sems = MAX_NUM_SEMS * (3.0 / 10);
        small_kernel_properties.min_num_cbs = MIN_NUM_CBS;
        small_kernel_properties.max_num_cbs = max_dfbs_ * (3.0 / 10);
        small_kernel_properties.min_num_rt_args =
            small_kernel_properties.max_num_sems + small_kernel_properties.max_num_cbs;
        return small_kernel_properties;
    }

    KernelProperties get_large_kernel_properties() {
        KernelProperties large_kernel_properties;
        large_kernel_properties.min_kernel_size_bytes = MAX_KERNEL_SIZE_BYTES * (9.0 / 10);
        large_kernel_properties.max_kernel_size_bytes = MAX_KERNEL_SIZE_BYTES;
        large_kernel_properties.min_kernel_runtime_microseconds = MAX_KERNEL_RUNTIME_MICROSECONDS * (9.0 / 10);
        large_kernel_properties.max_kernel_runtime_microseconds = MAX_KERNEL_RUNTIME_MICROSECONDS;
        large_kernel_properties.min_num_rt_args = MAX_NUM_RUNTIME_ARGS * (9.0 / 10);
        large_kernel_properties.max_num_rt_args = MAX_NUM_RUNTIME_ARGS;
        large_kernel_properties.min_num_sems = MAX_NUM_SEMS * (8.0 / 10);
        large_kernel_properties.max_num_sems = MAX_NUM_SEMS;
        large_kernel_properties.min_num_cbs = max_dfbs_ * (8.0 / 10);
        large_kernel_properties.max_num_cbs = max_dfbs_;
        return large_kernel_properties;
    }

private:
    // Generates a random number within the given bounds (inclusive) that is divisible by divisible_by
    uint32_t generate_random_num(const uint32_t min, const uint32_t max, const uint32_t divisible_by = 1) {
        TT_FATAL(max >= min, "max: {}, min: {} - max must be >= min", max, min);

        const uint32_t adjusted_min = ((min + divisible_by - 1) / divisible_by) * divisible_by;
        const uint32_t adjusted_max = (max / divisible_by) * divisible_by;

        TT_FATAL(
            adjusted_min <= adjusted_max,
            "There are no numbers between {} and {} that are divisible by {}",
            min,
            max,
            divisible_by);

        return adjusted_min + ((rand() % ((adjusted_max - adjusted_min) / divisible_by + 1)) * divisible_by);
    }

    DataMovementProcessor get_processor() {
        return this->generate_random_num(0, 1) == 0 ? DataMovementProcessor::RISCV_0 : DataMovementProcessor::RISCV_1;
    }

    CoreRangeSet get_worker_cores() {
        CoreCoord worker_grid_size = device_->compute_with_storage_grid_size();
        return CoreRangeSet({CoreRange({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1})});
    }
};

class UnitMeshRandomProgramTraceFixture : virtual public UnitMeshRandomProgramFixture,
                                          virtual public UnitMeshCQSingleCardTraceFixture {
protected:
    static const uint32_t NUM_TRACE_ITERATIONS = 50;
    distributed::MeshWorkload workloads[NUM_WORKLOADS];

    void SetUp() override {
        UnitMeshCQSingleCardTraceFixture::SetUp();
        if (!::testing::Test::IsSkipped()) {
            // Parent may have skipped
            this->device_ = this->devices_[0];
            this->initialize_seed();
        }
    }

    distributed::MeshTraceId trace_programs() {
        log_info(tt::LogTest, "Starting trace capture");
        const distributed::MeshTraceId trace_id = this->capture_trace();
        log_info(tt::LogTest, "Trace capture complete, starting trace replay (50 iterations)");
        this->run_trace(trace_id);
        log_info(tt::LogTest, "Trace replay complete");
        return trace_id;
    }

private:
    distributed::MeshTraceId capture_trace() {
        auto& mesh_command_queue = this->device_->mesh_command_queue(0);

        // Create a zero coordinate and range for the device
        distributed::MeshCoordinate zero_coord =
            distributed::MeshCoordinate::zero_coordinate(this->device_->shape().dims());
        distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

        const distributed::MeshTraceId trace_id = this->device_->begin_mesh_trace(mesh_command_queue);
        for (auto& workload : this->workloads) {
            distributed::EnqueueMeshWorkload(mesh_command_queue, workload, false);
        }
        log_info(tt::LogTest, "All workloads enqueued in trace, calling end_mesh_trace");
        this->device_->end_mesh_trace(mesh_command_queue, trace_id);
        log_info(tt::LogTest, "end_mesh_trace complete");
        return trace_id;
    }

    void run_trace(const distributed::MeshTraceId trace_id) {
        auto& mesh_command_queue = this->device_->mesh_command_queue(0);
        for (uint32_t i = 0; i < NUM_TRACE_ITERATIONS; i++) {
            if (i % 10 == 0) {
                log_info(tt::LogTest, "Replaying trace iteration {}", i);
            }
            this->device_->replay_mesh_trace(mesh_command_queue, trace_id, false);
        }
        log_info(tt::LogTest, "All trace iterations enqueued, calling Finish");
    }
};

}  // namespace tt::tt_metal
