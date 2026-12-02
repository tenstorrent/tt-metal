// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <tt-metalium/workload/program.hpp>
#include <tt_stl/unique_any.hpp>

#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <utility>

namespace tt::tt_metal::program_cache::detail {

template <typename shared_variables_t>
struct CachedProgram {
private:
    std::optional<tt::tt_metal::Program> owned_program;
    std::optional<shared_variables_t> owned_shared_variables;

    // Hidden to avoid misuse of `CachedProgram` as a proxy.
    CachedProgram(tt::tt_metal::Program& program, shared_variables_t& shared_variables) :
        program{program}, shared_variables{shared_variables} {}

public:
    tt::tt_metal::Program& program;

    // Cached program needs to share shared_variables between create and override_runtime_arguments functions
    shared_variables_t& shared_variables;

    CachedProgram(tt::tt_metal::Program&& program, shared_variables_t&& shared_variables) :
        owned_program{std::move(program)},
        owned_shared_variables{std::move(shared_variables)},
        program{*owned_program},
        shared_variables{*owned_shared_variables} {}

    // Move constructor is needed to make `CachedProgram` work with `unique_any`.
    // `CachedProgram` with owned `program` and `shared_variables` are moved; unowned proxies have their references
    // effectively copied.
    CachedProgram(CachedProgram&& other) noexcept :
        owned_program(std::move(other.owned_program)),
        owned_shared_variables(std::move(other.owned_shared_variables)),
        program(owned_program ? *owned_program : other.program),
        shared_variables(owned_shared_variables ? *owned_shared_variables : other.shared_variables) {}

    // Creates a "proxy" `CachedProgram` that references `program` and `shared_variables`.
    // Used for adapting `CachedMeshWorkload` to `CachedProgram`, and interfacing with TTNN Ops in
    // `override_runtime_arguments` methods.
    static CachedProgram proxy(tt::tt_metal::Program& program, shared_variables_t& shared_variables) {
        return CachedProgram{program, shared_variables};
    }

    CachedProgram(const CachedProgram&) = delete;
    CachedProgram& operator=(const CachedProgram&) = delete;
    CachedProgram& operator=(CachedProgram&&) = delete;
};

template <typename shared_variables_t>
struct CachedMeshWorkload {
    tt::tt_metal::distributed::MeshWorkload workload;
    shared_variables_t shared_variables;

    CachedMeshWorkload(tt::tt_metal::distributed::MeshWorkload&& workload, shared_variables_t&& shared_variables) :
        workload{std::move(workload)}, shared_variables{std::move(shared_variables)} {}
};

// Adapted cached mesh workload is used to interpop TT-distributed infra that dispatches MeshWorkloads and program
// factories written for a single device: programs and shared variables are created by single-device program factories,
// then stamped out to the entire mesh.
template <typename shared_variables_t>
struct AdaptedCachedMeshWorkload {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<distributed::MeshCoordinateRange, shared_variables_t> shared_variables;

    AdaptedCachedMeshWorkload(
        tt::tt_metal::distributed::MeshWorkload&& workload,
        std::unordered_map<distributed::MeshCoordinateRange, shared_variables_t>&& shared_variables) :
        workload{std::move(workload)}, shared_variables{std::move(shared_variables)} {}
};

struct CachedProgramFactory {
    static constexpr auto MAX_SIZE = 4096;
    static constexpr auto ALIGNMENT = 32;

    ttsl::unique_any<MAX_SIZE, ALIGNMENT> cached_program;

    // Used to map a runtime value to a program factory type that is being used
    std::size_t program_factory_index = 0;

    template <typename shared_variables_t>
    CachedProgramFactory(CachedProgram<shared_variables_t>&& cached_program, std::size_t program_factory_index) :
        cached_program{std::move(cached_program)}, program_factory_index{program_factory_index} {}

    template <typename shared_variables_t>
    CachedProgramFactory(CachedMeshWorkload<shared_variables_t>&& cached_workload, std::size_t program_factory_index) :
        cached_program{std::move(cached_workload)}, program_factory_index{program_factory_index} {}

    template <typename shared_variables_t>
    CachedProgramFactory(
        AdaptedCachedMeshWorkload<shared_variables_t>&& cached_workload, std::size_t program_factory_index) :
        cached_program{std::move(cached_workload)}, program_factory_index{program_factory_index} {}
};

// Program-cache key: the 64-bit hash PLUS an exact, collision-free canonical encoding of the key
// material (see ttsl::hash::canonical_key). std::unordered_map uses the hash to pick a bucket and
// operator== to confirm the match -- so a 64-bit hash collision lands two distinct keys in the
// same bucket and is resolved by exact comparison instead of producing a wrong cache hit
// (issue #45821). `canonical` always carries at least an op-identity prefix, so distinct ops can
// never alias on a hash collision.
struct ProgramCacheKey {
    uint64_t hash = 0;
    std::string canonical;

    bool operator==(const ProgramCacheKey& other) const {
        return hash == other.hash && canonical == other.canonical;
    }

    // Custom operator<=> for strong ordering in collections that need it; std::unordered_map only needs operator== and
    // the hasher.
    std::strong_ordering operator<=>(const ProgramCacheKey& other) const {
        if (const auto cmp = hash <=> other.hash; cmp != std::strong_ordering::equal) {
            return cmp;
        }
        return canonical <=> other.canonical;
    }
};

// Custom hasher for ProgramCacheKey that uses the precomputed hash value.
// Other member(s) ignored since std::unordered_map will use operator== to resolve collisions within buckets.
struct ProgramCacheKeyHasher {
    std::size_t operator()(const ProgramCacheKey& key) const { return static_cast<std::size_t>(key.hash); }
};

// Generic Program Cache: This data structure is tied to a device handle and can store generic program types from
// TT-Metal and TT-Eager using ttsl::concepts::unique_any.
struct ProgramCache {
    bool contains(const ProgramCacheKey& program_key) const { return this->cache_.contains(program_key); }

    CachedProgramFactory& get(const ProgramCacheKey& program_key) { return this->cache_.at(program_key); }

    void insert(const ProgramCacheKey& program_key, CachedProgramFactory&& program) {
        this->cache_.insert({program_key, std::move(program)});
    }

    void enable() { is_enabled_ = true; }

    void disable() { is_enabled_ = false; }

    bool is_enabled() const { return is_enabled_; }

    void set_cache_misses_allowed(bool allowed) { allow_cache_misses_ = allowed; }
    bool cache_misses_allowed() const { return allow_cache_misses_; }

    void clear() { this->cache_.clear(); }

    std::size_t num_entries() const { return this->cache_.size(); }

    // Workloads enqueued but not cached, e.g. because the cache is disabled. The host must keep everything a workload's
    // program factory allocated for it (GlobalSemaphores, buffers, op-owned tensors, kernel binaries) until the device
    // has finished it, so each is held until `completion`, a host-notify event recorded after its enqueue on the
    // command queue that ran it, completes. clear() does not release them; those still held when the cache is
    // destroyed are released with its entries.

    // Releases the completed held workloads, then holds `workload`. Waits for the oldest if too many are held.
    void hold_until_complete(distributed::MeshEvent completion, CachedProgramFactory&& workload);

    // Releases the held workloads whose events have completed. Does not wait.
    void release_completed();

    std::size_t num_held() const;

private:
    struct HeldWorkload {
        distributed::MeshEvent completion;
        CachedProgramFactory workload;
    };

    bool is_enabled_ = true;
    bool allow_cache_misses_ = true;
    std::unordered_map<ProgramCacheKey, CachedProgramFactory, ProgramCacheKeyHasher> cache_;
    mutable std::mutex held_mutex_;
    std::vector<HeldWorkload> held_;  // in enqueue order
};

}  // namespace tt::tt_metal::program_cache::detail
