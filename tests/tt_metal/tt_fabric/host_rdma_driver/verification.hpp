// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"

namespace tt::tt_fabric::host_rdma::driver {

// A cross-host plan is produced by one source host. Resolve the entire plan before posting any writes.
inline std::vector<size_t> resolve_sources(const nlohmann::json& plan, const auto& local_index) {
    if (plan.empty()) {
        throw std::runtime_error("cross post: empty plan");
    }
    std::vector<size_t> sources;
    sources.reserve(plan.size());
    for (const auto& write : plan) {
        const auto asic = write.at("src_asic").get<uint64_t>();
        const auto chip = local_index(asic);
        if (!chip) {
            throw std::runtime_error("cross post: no local service for source ASIC " + std::to_string(asic));
        }
        sources.push_back(*chip);
    }
    return sources;
}

inline void write_reference(const std::filesystem::path& path, std::span<const uint32_t> data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size_bytes()));
    out.close();  // Check for buffered write errors reported on close.
    if (!out) {
        throw std::runtime_error("cross post: failed to write reference " + path.string());
    }
}

inline std::vector<uint32_t> read_reference(const std::filesystem::path& path, uint32_t bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || bytes % sizeof(uint32_t) != 0 || in.tellg() != static_cast<std::streamoff>(bytes)) {
        throw std::runtime_error("cross verify: expected " + std::to_string(bytes) + " bytes in " + path.string());
    }
    std::vector<uint32_t> data(bytes / sizeof(uint32_t));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), bytes)) {
        throw std::runtime_error("cross verify: failed to read reference " + path.string());
    }
    return data;
}

struct ExpectedWrites {
    uint32_t before = 0;
    uint32_t count = 0;

    // Counters wrap at 32 bits. Extra completions are failures, even if the payload matches.
    uint32_t landed(uint32_t current) const { return current - before; }
    bool matches(uint32_t current) const { return landed(current) == count; }
};

// A source uses its own completion region for the destination atomic, including on remote chips.
inline bool register_completion_region(
    std::map<DomainId, CompletionRegion>& regions, const ServiceInfo& service, const CompletionRegion& published) {
    if (published != service.completions()) {
        return false;
    }
    const auto it = regions.try_emplace(service.domain, published).first;
    return it->second == published;
}

}  // namespace tt::tt_fabric::host_rdma::driver
