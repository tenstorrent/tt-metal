// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <tt_stl/reflection.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/global_semaphore.hpp"
#include <tt-metalium/mesh/sub_device.hpp>
#include <cstddef>
#include <optional>
#include <vector>

namespace ttnn::experimental::prim {

struct AllToAllAsyncParams {
    const uint32_t in_dim;
    const uint32_t out_dim;
    const uint32_t num_links;
    const uint32_t ring_size;
    const ttnn::MemoryConfig output_mem_config;
    const ttnn::ccl::Topology topology;
    // The caller's semaphore, bound by position and rebound on every cache hit (not hashed).
    const std::vector<ttnn::GlobalSemaphore> global_semaphores;
    const std::optional<tt::tt_metal::SubDeviceId> sub_device_id;

    AllToAllAsyncParams(
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t num_links,
        uint32_t ring_size,
        ttnn::MemoryConfig output_mem_config,
        ttnn::ccl::Topology topology,
        ttnn::GlobalSemaphore semaphore,
        std::optional<tt::tt_metal::SubDeviceId> sub_device_id) :
        in_dim(in_dim),
        out_dim(out_dim),
        num_links(num_links),
        ring_size(ring_size),
        output_mem_config(std::move(output_mem_config)),
        topology(topology),
        global_semaphores({std::move(semaphore)}),
        sub_device_id(sub_device_id) {}

    auto attributes() const {
        using ttsl::reflection::Attribute;
        // Seven unconditional attributes plus the optional sub_device_id.
        constexpr std::size_t kMaxNumAttributes = 8;
        std::vector<std::tuple<std::string, Attribute>> attrs;
        attrs.reserve(kMaxNumAttributes);
        attrs.emplace_back("in_dim", in_dim);
        attrs.emplace_back("out_dim", out_dim);
        attrs.emplace_back("num_links", num_links);
        attrs.emplace_back("ring_size", ring_size);
        attrs.emplace_back("output_mem_config", output_mem_config);
        attrs.emplace_back("topology", topology);
        attrs.emplace_back("semaphore", global_semaphores.front());
        if (sub_device_id.has_value()) {
            attrs.emplace_back("sub_device_id", sub_device_id.value());
        }
        return attrs;
    }
};

struct AllToAllAsyncInputs {
    Tensor input_tensor;
    Tensor persistent_intermediate_buffer;
    Tensor persistent_output_buffer;
};

}  // namespace ttnn::experimental::prim
