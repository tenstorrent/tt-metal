// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::test {

// Bench-only companion to the Tensor prefetcher. Loads a discard-only receiver kernel on each
// receiver core of the supplied PrefetcherPipes; each receiver runs `wait_front(1); pop_front(1);`
// in a loop `num_iters` times.
struct DramPrefetcherConsumerDeviceOperation {
    struct operation_attributes_t {
        uint32_t num_iters;
        // Per-receiver bytes one wait_front/pop_front covers: the entry size the PrefetcherPipe program
        // parameter uses. It must be what the sender pushes per receiver per block.
        uint32_t page_size_bytes;
        std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>> prefetcher_pipes;
        ttnn::MeshDevice* mesh_device;
        // Wall-clock cycles each receiver waits before its first pop, so a test can keep acks
        // outstanding for a known time. 0 drains at once.
        uint32_t hold_cycles = 0;
    };

    struct tensor_args_t {};

    // Side-effect op (no output tensors).
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;

    struct ProgramFactory {
        struct shared_variables_t {};
        using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

        static ttnn::device_operation::CachedProgram<shared_variables_t> create_at(
            const operation_attributes_t& operation_attributes,
            const ttnn::MeshCoordinate& mesh_coordinate,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);

        static void override_runtime_arguments(
            cached_mesh_workload_t& cached_workload,
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

// Public free function (bound as `ttnn.experimental.test_tensor_prefetcher_pipe_consumer`).
// `num_iters` counts entries per receiver, and `page_size_bytes` is the entry size in the consumer
// ProgramSpec. `hold_cycles` delays each receiver's first pop by that many wall-clock
// cycles, which holds back every ack for at least that long.
void test_tensor_prefetcher_pipe_consumer(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    uint32_t num_iters,
    uint32_t page_size_bytes,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    uint32_t hold_cycles = 0);

}  // namespace ttnn::operations::experimental::test
