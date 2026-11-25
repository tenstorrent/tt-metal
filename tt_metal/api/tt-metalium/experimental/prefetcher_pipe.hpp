// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Experimental: no API-stability guarantee. Everything in this header may change or be removed.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/sender_core_type.hpp>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal {

namespace distributed {
class MeshCommandQueue;
class MeshDevice;
}  // namespace distributed

namespace experimental {

class PrefetcherPipeImpl;
class PrefetcherPipeSpaceImpl;

/**
 * Host object for a durable cross-program remote DFB.
 *
 * A PrefetcherPipe is carved from a PrefetcherPipeSpace (below): the space owns the L1 (data
 * ring + config page) on every core it was reserved over, and a pipe is one sender ->
 * receivers mapping inside that reservation. Every pipe carved from one space shares the space's
 * ring and config addresses, which is what lets one Program slot (or one relay DFB) serve several
 * pipes on disjoint cores.
 *
 * Lifetime: ownership runs one way. The space owns the L1 and a pipe borrows from its space and
 * must not outlive it. A Program bound to a pipe holds no reference to it: it copies the pipe's
 * addresses, geometry and credit lanes, as it copies a tensor's address. Keep the pipe alive for
 * the entire time any Program uses it; destroying it returns its cores to the space (the next
 * carve on those cores rewrites the config pages), and a Program enqueued afterwards, unless it
 * has been rebound to a pipe that replaces it, uses L1 the pipe no longer owns. The runtime does
 * not fence peers; only destroy (or let it go out of scope) after every peer program has Finished.
 *
 * The handle is a movable value. Moving from a pipe empties it, and an empty pipe is only good
 * for destruction or assignment; move-assigning onto a live pipe destroys the pipe that was
 * there.
 *
 * Host programming model (Metal 2.0):
 *   auto space = CreatePrefetcherPipeSpace(mesh_cq, {.sender_cores = ..., .receiver_domain = ...,
 *                                                    .ring_size = R, .max_receivers_per_pipe = N});
 *   PrefetcherPipe pipe = space.create_pipe(sender_core, receiver_cores);
 *   // ProgramSpec declares a PrefetcherPipeParameter with the same receivers / ring size (the
 *   // sender is the pipe's, not the spec's); kernels bind it via
 *   // KernelAdvancedOptions::prefetcher_pipe_bindings; AdvancedProgramRunArgs::prefetcher_pipe_args supplies `pipe`.
 *
 * Device kernel flows (sender / receiver / relay) are documented on the device API:
 *   tt_metal/hw/inc/api/dataflow/prefetcher_pipe.h
 */
// A PrefetcherPipe's process-local identity (see PrefetcherPipe::identity()).
using PrefetcherPipeIdentity = ttsl::StrongType<uint64_t, struct PrefetcherPipeIdentityTag>;

class PrefetcherPipe {
public:
    // Internal (PrefetcherPipeSpace): wrap a carved implementation object.
    explicit PrefetcherPipe(std::unique_ptr<PrefetcherPipeImpl> impl);

    // Movable, not copyable. A handle owns the implementation object that owns the claim on the
    // space; copying would leave two handles releasing one claim.
    PrefetcherPipe(const PrefetcherPipe&) = delete;
    PrefetcherPipe& operator=(const PrefetcherPipe&) = delete;
    PrefetcherPipe(PrefetcherPipe&&) noexcept;
    PrefetcherPipe& operator=(PrefetcherPipe&&) noexcept;
    ~PrefetcherPipe();

    // Base address of the data ring. Every core of the pipe holds its slice at this address.
    uint32_t buffer_address() const;
    // Base address of the config pages. Each core of the pipe holds its own page at this address.
    uint32_t config_address() const;
    uint32_t ring_size() const;
    // Size of a config page (the space's page: sized for max_receivers_per_pipe).
    uint32_t config_page_size() const;
    // The credit counters within a config page, as a byte range relative to config_address(). Zeroing
    // it returns the pipe to its just-created credit state.
    uint32_t credit_reset_offset() const;
    uint32_t credit_reset_size() const;

    CoreCoord sender_core() const;
    const CoreRangeSet& sender_cores() const;
    const CoreRangeSet& receiver_cores() const;
    const CoreRangeSet& all_cores() const;
    const distributed::MeshDevice* get_device() const;
    SenderCoreType sender_core_type() const;

    // Stable process-local identity. Unlike the implementation address, this is never reused
    // after a pipe is destroyed, so a Program can tell a re-carved pipe from the one it bound.
    PrefetcherPipeIdentity identity() const;

    // Initial applied entry size stamped into a DRAM sender's persistent page. Programs and
    // tensor-prefetcher requests may re-grid the pipe to any aligned entry size that fits.
    uint32_t initial_entry_size() const;

    // Credit lanes P the pipe was carved with: the number of data-movement threads that consume it
    // on each receiver core. Fixed for the pipe's lifetime.
    uint32_t num_credit_lanes() const;

    // Reflection follows shared_ptr<PrefetcherPipe> through the pointer for profiler output and
    // cache keys. The key is the pipe's geometry and addresses, not identity(): a pipe re-carved with
    // the same geometry at the same addresses hits the programs built for the one it replaces, and
    // they rebind to it. A hit must be a pipe the cached Program accepts, so these attributes cover
    // every field of ProgramImpl::PrefetcherPipeBindingKey. They also name a DRAM sender's core,
    // which the binding key leaves out (see there) but a factory may read.
    static constexpr bool ttsl_reflect_through_shared_ptr = true;
    static constexpr auto attribute_names = std::forward_as_tuple(
        "sender_core_type",
        "sender_core",
        "receiver_cores",
        "config_address",
        "buffer_address",
        "initial_entry_size",
        "ring_size",
        "num_credit_lanes");
    std::tuple<SenderCoreType, CoreCoord, const CoreRangeSet&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
    attribute_values() const {
        return {
            sender_core_type(),
            sender_core(),
            receiver_cores(),
            config_address(),
            buffer_address(),
            initial_entry_size(),
            ring_size(),
            num_credit_lanes()};
    }

    // Internal (host runtime, tests): the implementation object this pipe owns.
    PrefetcherPipeImpl& impl() { return *pimpl_; }
    const PrefetcherPipeImpl& impl() const { return *pimpl_; }

private:
    std::unique_ptr<PrefetcherPipeImpl> pimpl_;
};

// Which worker L1 a PrefetcherPipeSpace takes its data ring and config pages from.
enum class PrefetcherPipeL1Source : uint8_t {
    // Allocator for a space with DRAM senders, PersistentArena for a worker-only space.
    Default,
    // The persistent arena at the bottom of worker L1, below program-local L1. Takes L1 only on
    // the space's cores, but the space must be created before any Program places program-local
    // L1 (CBs, DFBs) on them. Worker-only spaces.
    PersistentArena,
    // Lockstep L1 buffers from the device's L1 allocator. A space can be created or destroyed at
    // any time; enqueueing a Program whose CBs or DFBs overlap a live space fails. The range is
    // taken on every worker core, not only the space's. Config pages are written through the
    // command queue the space was created on, so they land after the work already enqueued on it.
    Allocator,
};

// The kind of core a PrefetcherPipeSpace's receivers are.
enum class ReceiverCoreType : uint8_t {
    Worker = 0,
    // DRAM cores (Quasar CCEs), named by DRAM-logical coordinate. Each receiver's config page and then
    // its ring sit in one range of the DRISC L1 receiver zone, at one offset on every DRAM core; the host
    // writes the pages directly. Such a space has no worker senders and takes no worker L1, and its pipes
    // come from the DRAM-receiver overload of CreatePrefetcherPipesForTensorPrefetcher.
    Dram = 1,
};

/**
 * Reservation geometry for a PrefetcherPipeSpace.
 *
 * The space pins L1 on `sender_cores ∪ receiver_domain`. `receiver_domain` is NOT the 1:N map: it
 * is every core that MAY later be carved as a receiver (typically the compute/worker grid or a
 * sub-device), because whoever creates the space (the model / a prefetcher) generally does not
 * know the consumer's receiver layout. The consumer carves pipes once it does.
 */
struct PrefetcherPipeSpaceConfig {
    // Worker cores that may act as pipe senders. Never DRAM coordinates.
    CoreRangeSet sender_cores;
    // Capacity for DRAM-sender endpoints (0 = worker-only space). Names no cores; exact DRAM
    // sender cores are selected and reserved by the tensor-prefetcher factory before carving.
    uint32_t num_dram_senders = 0;
    // Cores of `receiver_core_type` that may act as pipe receivers. Non-empty: every pipe has at least one
    // receiver.
    CoreRangeSet receiver_domain;
    ReceiverCoreType receiver_core_type = ReceiverCoreType::Worker;
    // Per-core data ring size in bytes, shared by every pipe carved here. Multiple of L1 alignment.
    uint32_t ring_size = 0;
    // Largest receiver count of any pipe carved here; sizes every core's config page. In
    // [1, receiver_domain.num_cores()].
    uint32_t max_receivers_per_pipe = 0;
    BufferType buffer_type = BufferType::L1;
    // A space with DRAM senders must use PrefetcherPipeL1Source::Allocator (Default resolves to it). A
    // space with DRAM receivers takes no worker L1 and must leave this Default.
    PrefetcherPipeL1Source l1_source = PrefetcherPipeL1Source::Default;
};

/**
 * A reservation of L1 from which PrefetcherPipes are carved.
 *
 * Creating a space takes ONE ring allocation and ONE config-page allocation over every worker
 * core in `sender_cores ∪ receiver_domain`, so every pipe carved from it shares
 * `buffer_address()` / `config_address()` by contract (not by first-fit accident), and a model
 * can re-carve pipes for a different consumer layout with no reallocation. Every domain core is
 * written a zeroed template page at create; carving writes the real pages for that pipe's cores.
 *
 * Cost: every domain core holds `ring_size + config_page_size()` bytes, used or not, and the page
 * is sized for `max_receivers_per_pipe`. Keep `receiver_domain` to the grid the consumer can
 * actually use.
 *
 * Lifetime: the space handle owns the reservation and must outlive every pipe carved from it
 * (pipes point at the space without owning it). Destroying the space releases the L1 (for spaces
 * created together by CreatePrefetcherPipeSpaces, once all of them are destroyed); a pipe that
 * outlives its space is detached and every later use of it throws.
 */
class PrefetcherPipeSpace {
public:
    // Internal (CreatePrefetcherPipeSpace): take ownership of the implementation object.
    explicit PrefetcherPipeSpace(std::unique_ptr<PrefetcherPipeSpaceImpl> impl);

    PrefetcherPipeSpace(const PrefetcherPipeSpace&) = delete;
    PrefetcherPipeSpace& operator=(const PrefetcherPipeSpace&) = delete;
    PrefetcherPipeSpace(PrefetcherPipeSpace&&) noexcept;
    PrefetcherPipeSpace& operator=(PrefetcherPipeSpace&&) noexcept;
    ~PrefetcherPipeSpace();

    // Addresses every pipe carved from this space shares.
    uint32_t buffer_address() const;
    uint32_t config_address() const;
    uint32_t ring_size() const;
    uint32_t config_page_size() const;
    uint32_t max_receivers_per_pipe() const;

    const CoreRangeSet& sender_cores() const;
    uint32_t num_dram_senders() const;
    const CoreRangeSet& receiver_domain() const;
    // sender_cores ∪ receiver_domain: the cores holding this space's L1.
    const CoreRangeSet& reservation_cores() const;
    // Reservation cores not currently claimed by a live pipe.
    CoreRangeSet unclaimed_cores() const;
    const distributed::MeshDevice* get_device() const;
    // Where this space's L1 came from: PersistentArena or Allocator, never Default.
    PrefetcherPipeL1Source l1_source() const;

    /**
     * Carve one pipe. `sender` must be one of `sender_cores` (worker only; DRAM coordinates are
     * rejected), `receivers` a non-empty subset of `receiver_domain` with at most
     * `max_receivers_per_pipe` cores that does not contain `sender`, and none of those cores may
     * be claimed by a live pipe. Writes this pipe's config pages; allocates nothing.
     *
     * `num_credit_lanes` is the number of data-movement threads that will consume the pipe on
     * each receiver core (a relay DFB's num_producers), from 1 to the lanes the space's config
     * pages reserve: PREFETCHER_PIPE_MAX_CREDIT_LANES on Quasar, 1 elsewhere. Every Program that
     * binds the pipe's receivers must consume it with that many threads.
     */
    PrefetcherPipe create_pipe(CoreCoord sender, const CoreRangeSet& receivers, uint32_t num_credit_lanes = 1);

    /**
     * Carve several disjoint pipes in one call, each with `num_credit_lanes` credit lanes.
     * Validated as a whole before anything is claimed (a core claimed twice within the batch is
     * rejected); create_pipe is this with M = 1.
     */
    std::vector<PrefetcherPipe> create_pipes(
        std::span<const std::pair<CoreCoord, CoreRangeSet>> pipes, uint32_t num_credit_lanes = 1);

    // Internal (host runtime, tests): the implementation object this space owns.
    PrefetcherPipeSpaceImpl& impl() { return *pimpl_; }
    const PrefetcherPipeSpaceImpl& impl() const { return *pimpl_; }

private:
    std::unique_ptr<PrefetcherPipeSpaceImpl> pimpl_;
};

/**
 * @brief Reserve L1 for PrefetcherPipes on `config.sender_cores ∪ config.receiver_domain`.
 *
 * With PrefetcherPipeL1Source::PersistentArena, must run before any Program places program-local
 * L1 on those cores (the persistent arena seals a core at that point). Quasar config pages reserve
 * PREFETCHER_PIPE_MAX_CREDIT_LANES credit lanes per receiver slot; each pipe uses the number it
 * is carved with (PrefetcherPipeSpace::create_pipe).
 *
 * The space lives on `mesh_cq`'s device and keeps that queue: with the Allocator source, the config
 * pages written at create and by every later carve, and the fence a DRAM-sender carve takes, go
 * through it. Programs that use the pipes on another queue must order themselves after it.
 */
PrefetcherPipeSpace CreatePrefetcherPipeSpace(
    distributed::MeshCommandQueue& mesh_cq, const PrefetcherPipeSpaceConfig& config);

/**
 * @brief Reserve L1 for several spaces at once, so that they share one buffer_address() and one
 * config_address(), as pipes carved from one space do.
 *
 * Each config is checked as CreatePrefetcherPipeSpace checks it. In addition, the spaces'
 * reservation cores must be pairwise disjoint and every config must resolve to the same
 * PrefetcherPipeL1Source. The shared ring and config page are sized for the largest of them. With
 * the Allocator source this takes one range of every worker core's L1 where creating the spaces
 * one by one would take one range each. The L1 is released once every returned space is destroyed.
 * Every returned space keeps `mesh_cq`, as CreatePrefetcherPipeSpace does.
 */
std::vector<PrefetcherPipeSpace> CreatePrefetcherPipeSpaces(
    distributed::MeshCommandQueue& mesh_cq, std::span<const PrefetcherPipeSpaceConfig> configs);

// Select DRAM senders from `bank_to_receivers` and carve one pipe per selected sender from an
// existing space. Each input pair names a DRAM bank and the complete worker receiver set served
// by that bank; the factory may split that set across sender cores. The space owns the ring
// geometry and all worker and sender-state L1 reservations.
std::vector<PrefetcherPipe> CreatePrefetcherPipesForTensorPrefetcher(
    PrefetcherPipeSpace& space,
    const std::vector<std::pair<uint32_t, CoreRangeSet>>& bank_to_receivers,
    bool support_multi_receiver_shards = false);

// Quasar form, whose receivers are DRAM cores (CCEs) rather than worker cores. `space` must have
// ReceiverCoreType::Dram receivers. Each bank's sender is its DRAM view's CCE;
// `bank_to_dram_receivers` names each bank's receivers as DRAM-logical coords, in the order of that
// sender's receiver table and slab indices. Every receiver must be a different CCE from every other
// receiver and from every sender, counting two logical coords that name one CCE as the same. Each
// receiver gets its config page and ring in its DRISC L1 receiver zone, at one offset on every CCE.
// The CoreRangeSet overload throws on such a space and this one on any other.
std::vector<PrefetcherPipe> CreatePrefetcherPipesForTensorPrefetcher(
    PrefetcherPipeSpace& space, const std::vector<std::pair<uint32_t, std::vector<CoreCoord>>>& bank_to_dram_receivers);

// The part of a weight the Tensor prefetcher delivers to one receiver: for a receiver-contiguous
// weight, the shard it holds at bank-local index `bank_local_shard` of DRAM bank `bank`; for a legacy
// K-row-major weight (one shard per bank), slice `bank_local_shard` of bank `bank`'s shard, the shard
// cut across that bank's receivers in order.
struct TensorPrefetcherReceiverShard {
    CoreCoord receiver;
    uint32_t bank = 0;
    uint32_t bank_local_shard = 0;
};

// One entry per receiver of every pipe, pipes in the caller's list order. Every pipe must come from
// CreatePrefetcherPipesForTensorPrefetcher. The pipes' receiver set alone does not say which receiver
// gets which shard, so a consumer that assigns work by receiver checks its assignment against this.
std::vector<TensorPrefetcherReceiverShard> GetTensorPrefetcherReceiverShards(
    const std::vector<std::reference_wrapper<const PrefetcherPipe>>& pipes);

// A Program uses a pipe through the Metal 2.0 host API only: declare a PrefetcherPipeParameter
// with the pipe's geometry in the ProgramSpec, bind it from data-movement kernels via
// KernelAdvancedOptions::prefetcher_pipe_bindings (optionally aliasing its ring with a relay DFB through
// DFBAdvancedOptions::prefetcher_pipe_relays), then supply the PrefetcherPipe object in
// AdvancedProgramRunArgs::prefetcher_pipe_args. See
// tt-metalium/experimental/metal2_host_api/prefetcher_pipe_parameter.hpp.

// Return one (sender core, its receivers) entry for each pipe, preserving the caller's list order.
std::vector<std::pair<CoreCoord, CoreRangeSet>> GetPrefetcherPipeSenderReceiverMapping(
    const std::vector<std::reference_wrapper<const PrefetcherPipe>>& pipes);
// The union of every pipe's receiver cores.
CoreRangeSet GetPrefetcherPipeReceiverCores(const std::vector<std::reference_wrapper<const PrefetcherPipe>>& pipes);

}  // namespace experimental
}  // namespace tt::tt_metal
