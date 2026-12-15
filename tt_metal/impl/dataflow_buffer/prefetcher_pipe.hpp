// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {

class DriscL1Allocation;
class IDevice;

namespace distributed {
class MeshBuffer;
class MeshCommandQueue;
class MeshDevice;
}  // namespace distributed

namespace experimental {

// Per-core config pages, keyed by logical worker core.
using PrefetcherPipeConfigPages = std::unordered_map<CoreCoord, std::vector<uint32_t>>;

// The data ring and config pages of the spaces one CreatePrefetcherPipeSpaces call made: one
// allocation of each over the union of their reservation cores, so every one of those spaces sees
// the same two addresses. Each of them holds this object, so the L1 is released when the last of
// them is destroyed.
class PrefetcherPipeSpaceL1 {
public:
    // `source` is resolved (never Default). `config_page_size` is the largest page of the spaces.
    PrefetcherPipeSpaceL1(
        distributed::MeshCommandQueue& mesh_cq,
        PrefetcherPipeL1Source source,
        const CoreRangeSet& cores,
        uint32_t ring_size,
        uint32_t config_page_size);

    PrefetcherPipeSpaceL1(const PrefetcherPipeSpaceL1&) = delete;
    PrefetcherPipeSpaceL1& operator=(const PrefetcherPipeSpaceL1&) = delete;
    PrefetcherPipeSpaceL1(PrefetcherPipeSpaceL1&&) = delete;
    PrefetcherPipeSpaceL1& operator=(PrefetcherPipeSpaceL1&&) = delete;
    ~PrefetcherPipeSpaceL1();

    uint32_t data_address() const { return data_address_; }
    uint32_t config_address() const { return config_address_; }
    uint64_t data_allocation_id() const { return data_allocation_id_; }
    uint64_t config_allocation_id() const { return config_allocation_id_; }
    DeviceAddr data_allocation_size() const { return data_allocation_size_; }
    DeviceAddr config_allocation_size() const { return config_allocation_size_; }
    std::optional<size_t> data_buffer_id() const;
    std::optional<size_t> config_buffer_id() const;
    DeviceAddr data_buffer_address() const;
    DeviceAddr config_buffer_address() const;

    // The queue the spaces were created on. Allocator-source config writes and the DRAM-sender fence
    // go through it.
    distributed::MeshCommandQueue& command_queue() const;

    // Allocator source: write config pages at config_address() through command_queue(), as one
    // write of the config buffer limited to `cores`. `pages_on(coord)` holds the page of every core
    // in `cores` for the device at `coord`; devices handed the same pages share one host image.
    void enqueue_config_pages(
        const CoreRangeSet& cores,
        const std::function<const PrefetcherPipeConfigPages&(const distributed::MeshCoordinate&)>& pages_on) const;

private:
    void allocate_from_arena(const CoreRangeSet& cores, uint32_t ring_size, uint32_t config_page_size);
    void allocate_from_allocator(const CoreRangeSet& cores, uint32_t ring_size, uint32_t config_page_size);
    void release() noexcept;

    distributed::MeshDevice* device_ = nullptr;
    uint8_t cq_id_ = 0;
    // PersistentArena source.
    uint64_t data_allocation_id_ = 0;
    uint64_t config_allocation_id_ = 0;
    DeviceAddr data_allocation_size_ = 0;
    DeviceAddr config_allocation_size_ = 0;
    // Allocator source.
    std::shared_ptr<distributed::MeshBuffer> data_buffer_;
    std::shared_ptr<distributed::MeshBuffer> config_buffer_;
    uint32_t data_address_ = 0;
    uint32_t config_address_ = 0;
};

// Byte layout of one config page in a space. Every page in a space is sized for the space's
// max_receivers_per_pipe x credit_lane_capacity; a pipe with fewer receivers writes its real count
// into word[1] and leaves the tail unused (device init reads the block offsets from the page, so a
// max-sized page serves any smaller pipe). See remote_dfb_config_layout.h.
struct PrefetcherPipeConfigPageLayout {
    uint32_t noc_xy_offset = 0;
    uint32_t sent_offset = 0;   // SENT block base: [sent | wr_cursor] slot per (receiver, lane)
    uint32_t acked_offset = 0;  // ACKED block base: [acked] slot per (receiver, lane)
    uint32_t page_size = 0;
};

// Implementation of PrefetcherPipeSpace: the L1 reservation (one ring allocation and one
// config-page allocation over sender_cores ∪ receiver_domain, possibly shared with other spaces
// created in the same batch), the claim table that keeps live pipes on disjoint cores, and the
// page writer. Owned by exactly one PrefetcherPipeSpace handle. Pipes carved from it point back at
// it without owning it: the space must outlive its pipes. If it does not, the destructor detaches
// every live pipe (so a later use of that pipe fails with a clear error rather than dereferencing
// freed memory) and logs the violation.
class PrefetcherPipeSpaceImpl {
public:
    // Validates `config` and resolves its l1_source; the space has no L1 until attach_l1().
    PrefetcherPipeSpaceImpl(const distributed::MeshDevice& device, PrefetcherPipeSpaceConfig config);

    PrefetcherPipeSpaceImpl(const PrefetcherPipeSpaceImpl&) = delete;
    PrefetcherPipeSpaceImpl& operator=(const PrefetcherPipeSpaceImpl&) = delete;
    PrefetcherPipeSpaceImpl(PrefetcherPipeSpaceImpl&&) = delete;
    PrefetcherPipeSpaceImpl& operator=(PrefetcherPipeSpaceImpl&&) = delete;
    ~PrefetcherPipeSpaceImpl();

    // Give the space its L1, which may be shared with the other spaces of a batch, and write the
    // zeroed template page to every reservation core. Called once, before any pipe is carved.
    void attach_l1(std::shared_ptr<PrefetcherPipeSpaceL1> l1);

    uint32_t buffer_address() const { return l1().data_address(); }
    uint32_t config_address() const { return l1().config_address(); }
    PrefetcherPipeL1Source l1_source() const { return config_.l1_source; }
    uint64_t data_allocation_id() const { return l1().data_allocation_id(); }
    uint64_t config_allocation_id() const { return l1().config_allocation_id(); }
    DeviceAddr data_allocation_size() const { return l1().data_allocation_size(); }
    DeviceAddr config_allocation_size() const { return l1().config_allocation_size(); }
    std::optional<size_t> data_buffer_id() const { return l1().data_buffer_id(); }
    std::optional<size_t> config_buffer_id() const { return l1().config_buffer_id(); }
    DeviceAddr data_buffer_address() const { return l1().data_buffer_address(); }
    DeviceAddr config_buffer_address() const { return l1().config_buffer_address(); }
    uint32_t ring_size() const { return config_.ring_size; }
    uint32_t config_page_size() const { return layout_.page_size; }
    uint32_t max_receivers_per_pipe() const { return config_.max_receivers_per_pipe; }
    // Credit lane slots allocated per receiver in every page (Quasar reserves headroom).
    uint32_t credit_lane_capacity() const { return credit_lane_capacity_; }
    const PrefetcherPipeConfigPageLayout& layout() const { return layout_; }

    const CoreRangeSet& sender_cores() const { return config_.sender_cores; }
    uint32_t num_dram_senders() const { return config_.num_dram_senders; }
    const CoreRangeSet& receiver_domain() const { return config_.receiver_domain; }
    const CoreRangeSet& reservation_cores() const { return reservation_cores_; }
    CoreRangeSet unclaimed_cores() const;
    bool is_claimed(const CoreCoord& core) const { return claimed_.contains(core); }
    const distributed::MeshDevice* get_device() const { return device_; }
    // The queue the space was created on (see PrefetcherPipeSpaceL1::command_queue()).
    distributed::MeshCommandQueue& command_queue() const { return l1().command_queue(); }

    PrefetcherPipe create_pipe(CoreCoord sender, const CoreRangeSet& receivers, uint32_t num_credit_lanes);
    std::vector<PrefetcherPipe> create_pipes(
        std::span<const std::pair<CoreCoord, CoreRangeSet>> pipes, uint32_t num_credit_lanes);
    void set_dram_sender_cores(std::span<const CoreCoord> dram_senders);
    void validate_dram_carves(std::span<const std::pair<CoreCoord, CoreRangeSet>> pipes) const;
    PrefetcherPipe create_dram_sender_pipe(
        CoreCoord dram_sender,
        const CoreRangeSet& receivers,
        uint32_t recv_index_base = 0,
        uint64_t tensor_prefetcher_factory_id = 0,
        uint32_t tensor_prefetcher_factory_num_pipes = 0);

    // Used by PrefetcherPipeImpl. `pending` holds cores claimed earlier in the same create_pipes
    // batch (validation runs before any claim is taken).
    void validate_carve(
        CoreCoord sender,
        const CoreRangeSet& receivers,
        uint32_t num_credit_lanes,
        const std::unordered_set<CoreCoord>* pending) const;
    void validate_dram_carve(CoreCoord sender, const CoreRangeSet& receivers) const;
    // `owner` is the pipe taking / releasing the claim; the space tracks it so it can detach the
    // pipe if the space is destroyed first.
    void claim(const CoreRangeSet& cores, PrefetcherPipeImpl& owner);
    void unclaim(const CoreRangeSet& cores, PrefetcherPipeImpl& owner) noexcept;

    // Write per-core pages at config_address() on every device. A PersistentArena space writes
    // them from the host, multicasting identical pages to rectangles. An Allocator space writes
    // them through the command queue, because earlier work may still be using that L1.
    void write_pages(const PrefetcherPipeConfigPages& pages) const;
    // Allocator spaces: write each device's own pages, as write_pages() does.
    void write_device_pages(const std::map<distributed::MeshCoordinate, PrefetcherPipeConfigPages>& pages) const;
    // Call after carving DRAM-sender pipes. Their DRISC senders are not ordered with the command
    // queue, so keep them from writing ring data or credits into receiver L1 before the queue has
    // written the receivers' pages.
    void order_dram_sender_pages() const;

private:
    friend class PrefetcherPipeImpl;
    // Shared by validate_dram_carve and validate_dram_carves: everything a DRAM carve must satisfy
    // except that its sender is reserved, which the two forms check at different points.
    void validate_dram_pipe_geometry(CoreCoord sender, const CoreRangeSet& receivers) const;
    const PrefetcherPipeSpaceL1& l1() const;
    // PersistentArena spaces: write `page` at config_address() on every core in `cores` of every
    // device, one NOC multicast per rectangle and a unicast for single-core rectangles.
    void write_page(const CoreRangeSet& cores, const std::vector<uint32_t>& page) const;

    const distributed::MeshDevice* device_ = nullptr;
    PrefetcherPipeSpaceConfig config_;
    CoreRangeSet reservation_cores_;
    uint32_t credit_lane_capacity_ = 1;
    PrefetcherPipeConfigPageLayout layout_;
    std::shared_ptr<PrefetcherPipeSpaceL1> l1_;
    std::unordered_set<CoreCoord> claimed_;
    std::unordered_set<PrefetcherPipeImpl*> live_pipes_;
    std::unordered_set<CoreCoord> claimed_dram_senders_;
    std::unordered_map<CoreCoord, std::shared_ptr<DriscL1Allocation>> dram_sender_allocations_;
};

// Implementation of the PrefetcherPipe host object declared in
// tt-metalium/experimental/prefetcher_pipe.hpp: one sender -> receivers mapping carved from a
// space. It claims its cores in the space, composes each core's config page and stamps those
// pages onto the device; addresses come from the space. A PrefetcherPipe owns one of these and
// forwards to it. A Program that binds the pipe copies what it needs from this object and keeps no
// reference to it. Destroying the PrefetcherPipe destroys this object and releases the claim.
//
// The space pointer is non-owning (the PrefetcherPipeSpace handle owns the space). Every
// accessor that needs the space goes through space(), which rejects a pipe whose space has
// already been destroyed.
class PrefetcherPipeImpl {
public:
    PrefetcherPipeImpl(
        PrefetcherPipeSpaceImpl& space,
        CoreCoord sender_core,
        const CoreRangeSet& receiver_cores,
        uint32_t num_credit_lanes);
    PrefetcherPipeImpl(
        PrefetcherPipeSpaceImpl& space,
        CoreCoord dram_sender,
        const CoreRangeSet& receiver_cores,
        std::shared_ptr<DriscL1Allocation> drisc_config_page,
        uint32_t recv_index_base,
        uint64_t tensor_prefetcher_factory_id,
        uint32_t tensor_prefetcher_factory_num_pipes);

    PrefetcherPipeImpl(const PrefetcherPipeImpl&) = delete;
    PrefetcherPipeImpl& operator=(const PrefetcherPipeImpl&) = delete;
    PrefetcherPipeImpl(PrefetcherPipeImpl&&) = delete;
    PrefetcherPipeImpl& operator=(PrefetcherPipeImpl&&) = delete;
    ~PrefetcherPipeImpl();

    uint32_t buffer_address() const { return space().buffer_address(); }
    uint32_t config_address() const { return space().config_address(); }
    uint32_t ring_size() const { return space().ring_size(); }
    // Pipe-consumer lanes P, fixed at carve (matches relay num_producers when multi-producer). A
    // bound Program packs it into its kernel-config slot on sender and receiver cores alike;
    // nothing in persistent L1 holds it.
    uint32_t num_credit_lanes() const { return num_credit_lanes_; }
    // Slots allocated in the config page (Quasar may reserve headroom above num_credit_lanes()).
    uint32_t credit_lane_capacity() const { return space().credit_lane_capacity(); }
    // Lane mode (num_credit_lanes() > 1) needs an exact entry ring whose entry count is a multiple
    // of num_credit_lanes(); throws otherwise.
    void validate_lane_geometry(uint32_t entry_size) const;

    uint32_t config_page_size() const { return space().config_page_size(); }
    uint32_t credit_reset_offset() const { return space().layout().sent_offset; }
    uint32_t credit_reset_size() const { return space().config_page_size() - space().layout().sent_offset; }
    const std::vector<uint32_t>& config_page(const CoreCoord& core) const;

    const CoreRangeSet& sender_cores() const { return sender_cores_; }
    const CoreRangeSet& receiver_cores() const { return receiver_cores_; }
    const CoreRangeSet& all_cores() const { return all_cores_; }
    CoreCoord sender_core() const { return sender_core_; }
    const distributed::MeshDevice* get_device() const { return space().get_device(); }
    // The space this pipe was carved from. Throws if that space has been destroyed.
    const PrefetcherPipeSpaceImpl& space() const;
    SenderCoreType sender_core_type() const;
    uint32_t initial_entry_size() const { return initial_entry_size_; }
    PrefetcherPipeIdentity identity() const { return identity_; }
    std::weak_ptr<const PrefetcherPipeIdentity> liveness_token() const { return liveness_; }
    uint64_t tensor_prefetcher_factory_id() const { return tensor_prefetcher_factory_id_; }
    // How many pipes the CreatePrefetcherPipesForTensorPrefetcher call that made this one returned.
    uint32_t tensor_prefetcher_factory_num_pipes() const { return tensor_prefetcher_factory_num_pipes_; }
    uint32_t recv_index_base() const { return recv_index_base_; }
    // The receivers in a DRAM sender's receiver-table order: the sender delivers bank-local shard
    // recv_index_base() + r to entry r.
    std::vector<CoreCoord> dram_sender_receiver_table() const;
    DeviceAddr sender_state_drisc_l1_base() const;
    // The DRISC L1 range that sender_state_drisc_l1_base() lies in. Shared with the space, which keeps
    // it for the sender core after the pipe is gone. Null for a worker-sender pipe.
    const std::shared_ptr<DriscL1Allocation>& sender_state_drisc_l1_allocation() const { return drisc_config_page_; }

private:
    friend class PrefetcherPipeSpaceImpl;

    void build_config_pages();
    void build_dram_sender_config_pages();
    // Called by the space's destructor when it is destroyed while this pipe is still alive.
    void detach_from_space() noexcept;

    PrefetcherPipeSpaceImpl* space_ = nullptr;
    PrefetcherPipeIdentity identity_{0};
    // Dropped when the pipe is destroyed or detached from its space so replay checks can detect a dead pipe
    // without owning it.
    std::shared_ptr<const PrefetcherPipeIdentity> liveness_;
    CoreCoord sender_core_;
    CoreRangeSet sender_cores_;
    CoreRangeSet receiver_cores_;
    CoreRangeSet all_cores_;
    bool claimed_ = false;
    uint32_t num_credit_lanes_ = 1;
    std::unordered_map<CoreCoord, std::vector<uint32_t>> config_pages_;
    SenderCoreType sender_core_type_{};
    uint32_t initial_entry_size_ = 0;
    uint32_t recv_index_base_ = 0;
    uint64_t tensor_prefetcher_factory_id_ = 0;
    uint32_t tensor_prefetcher_factory_num_pipes_ = 0;
    std::shared_ptr<DriscL1Allocation> drisc_config_page_;
};

// Non-owning liveness record for a PrefetcherPipe whose state a command list reads on replay.
struct PrefetcherPipeLivenessRecord {
    PrefetcherPipeIdentity identity{0};
    std::weak_ptr<const PrefetcherPipeIdentity> pipe_liveness;
    PrefetcherPipeL1Source l1_source = PrefetcherPipeL1Source::PersistentArena;
    // PersistentArena source.
    uint64_t data_allocation_id = 0;
    DeviceAddr data_address = 0;
    DeviceAddr data_size = 0;
    uint64_t config_allocation_id = 0;
    DeviceAddr config_address = 0;
    DeviceAddr config_size = 0;
    // Allocator source.
    std::optional<size_t> data_buffer_id;
    DeviceAddr data_buffer_address = 0;
    std::optional<size_t> config_buffer_id;
    DeviceAddr config_buffer_address = 0;
    // DRAM-sender pipes only: non-owning reference to the DRISC L1 sender-state range.
    bool has_drisc_allocation = false;
    DeviceAddr drisc_address = 0;
    std::weak_ptr<const DriscL1Allocation> drisc_allocation;
};

PrefetcherPipeLivenessRecord make_prefetcher_pipe_liveness_record(const PrefetcherPipeImpl& pipe);

}  // namespace experimental
}  // namespace tt::tt_metal
