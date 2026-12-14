// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "seam.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/byte_based_tensor_transfers.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

namespace command_list_ladder {

using namespace tt::tt_metal;

namespace {

// A non-owning tensor over the slot's memory, whether or not anything still owns it.
MeshTensor view_of(distributed::MeshDevice& device, const Slot& slot) {
    auto buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = slot.spec.compute_packed_buffer_size_bytes()},
        distributed::DeviceLocalBufferConfig{
            .page_size = slot.spec.compute_page_size_bytes(),
            .buffer_type = slot.spec.memory_config().buffer_type(),
            .sharding_args = slot.spec.compute_buffer_sharding_args(),
        },
        &device,
        slot.address);
    return MeshTensor::from_buffer(std::move(*buffer), slot.spec);
}

// The addresses a tensor takes in each bank.
struct Range {
    BufferType buffer_type;
    DeviceAddr begin;
    DeviceAddr end;
};

Range range_of(const MeshTensor& tensor) {
    return {
        tensor.memory_config().buffer_type(),
        tensor.address(),
        tensor.address() + tensor.mesh_buffer().aligned_size_per_bank()};
}

class MetalList final : public ReplayList {
public:
    explicit MetalList(CommandList list) : list_(std::move(list)) {}

    distributed::MeshCommandQueue& command_queue() override { return list_.command_queue(); }

    void enqueue(bool blocking) override {
        EnqueueCommandList(list_.command_queue(), list_, blocking, /*check_dram_overlap=*/true);
    }

    void update_tensor(const std::string& name, const MeshTensor& tensor, bool blocking) override {
        list_.update_args(
            CmdListArgPatch{
                .tensor_args = {{CmdListTensorArgName{name}, ProgramRunArgs::TensorArgument{tensor}}},
            },
            blocking);
    }

    void update_runtime_arg(const std::string& name, uint32_t value, bool blocking) override {
        list_.update_args(
            CmdListArgPatch{
                .runtime_args = {{CmdListRuntimeArgName{name}, ArgValue(value)}},
            },
            blocking);
    }

private:
    CommandList list_;
};

// The layout of a device allocation: enough to write to its memory after it has been freed.
struct Allocation {
    distributed::DeviceLocalBufferConfig config;
    DeviceAddr size = 0;
    DeviceAddr address = 0;
    // The addresses it takes in each bank it is in are [address, address + size_per_bank).
    DeviceAddr size_per_bank = 0;
    std::optional<ShardSpecBuffer> shard_spec;
};

Allocation allocation_of(const Buffer& buffer) {
    std::optional<ShardSpecBuffer> shard_spec;
    if (is_sharded(buffer.buffer_layout()) && buffer.has_shard_spec()) {
        shard_spec = buffer.shard_spec();
    }
    return Allocation{
        .config =
            distributed::DeviceLocalBufferConfig{
                .page_size = buffer.page_size(),
                .buffer_type = buffer.buffer_type(),
                .sharding_args =
                    BufferShardingArgs(buffer.buffer_distribution_spec(), shard_spec, buffer.buffer_layout()),
            },
        .size = buffer.size(),
        .address = buffer.address(),
        .size_per_bank = buffer.aligned_size_per_bank(),
        .shard_spec = shard_spec,
    };
}

bool is_swept(BufferType buffer_type) {
    return buffer_type == BufferType::DRAM || buffer_type == BufferType::L1 || buffer_type == BufferType::L1_SMALL;
}

// Whether two allocations take the same memory, laid out the same way. Sharded allocations without a shard spec are
// never taken to be the same.
bool same_memory(const Allocation& a, const Allocation& b) {
    if (a.config.buffer_type != b.config.buffer_type || a.address != b.address || a.size != b.size ||
        a.config.page_size != b.config.page_size ||
        a.config.sharding_args.buffer_layout() != b.config.sharding_args.buffer_layout()) {
        return false;
    }
    if (!is_sharded(a.config.sharding_args.buffer_layout())) {
        return true;
    }
    return a.shard_spec.has_value() && b.shard_spec.has_value() &&
           a.shard_spec->tensor_shard_spec == b.shard_spec->tensor_shard_spec &&
           a.shard_spec->page_shape == b.shard_spec->page_shape &&
           a.shard_spec->tensor2d_shape_in_pages == b.shard_spec->tensor2d_shape_in_pages;
}

}  // namespace

// Listens to the allocator for the AllocationLog of seam.hpp. Not a capture processor: it does not switch the ops
// into graph-capture mode.
struct AllocationLog::Listener final : IGraphProcessor {
    bool is_capture_processor() const override { return false; }

    void track_allocate(const Buffer* buffer) override {
        if (!is_swept(buffer->buffer_type())) {
            return;
        }
        Allocation allocation = allocation_of(*buffer);
        // The runs of a rung allocate the same tensors at the same addresses again and again.
        const bool seen = std::any_of(allocations.begin(), allocations.end(), [&](const Allocation& other) {
            return same_memory(allocation, other);
        });
        if (!seen) {
            allocations.push_back(std::move(allocation));
        }
    }

    std::vector<Allocation> allocations;
};

namespace {

void poison(distributed::MeshCommandQueue& cq, const Allocation& allocation) {
    auto view = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = allocation.size},
        allocation.config,
        cq.device(),
        allocation.address);
    const std::vector<uint32_t> poison((allocation.size + sizeof(uint32_t) - 1) / sizeof(uint32_t), 0xDEADBEEF);
    distributed::EnqueueWriteMeshBuffer(cq, view, poison, /*blocking=*/true);
}

// Destroys the record half's allocations, overwrites the memory they held, and writes back the external tensors.
//
// What is overwritten is found from the allocator, not from the manifest: every allocation that is live before the
// owners are destroyed and gone after. What is written back is only what the manifest lists as external, read just
// before. So a list that reads a tensor that is in the owners and not in manifest.external replays garbage here,
// where Teardown would still find the stale bytes.
//
// The owners are meant to be every device tensor the record half still held when its record scope closed, listed or
// not: on the ResNet rungs all the prepared weights the rung held, not only those the piece is believed to read. The
// record halves enumerate them by hand (Piece::unlisted, record_ops()'s keep_alive, OpsResult::unlisted); nothing
// checks the enumeration against the allocator. The controls that an unlisted tensor in the owners does break the
// replay are M4_UnlistedConstantIsScrubbed, T5a_UnlistedMaskIsScrubbed and T8_LinearUnlistedBiasIsScrubbed. The
// control for the sweep is T5a_FreedMaskIsSwept.
//
// Memory the record half freed before its record scope closed (anything an op uploaded and freed while it ran, the
// intermediates, weights a rung prepared and dropped before recording) is overwritten by the sweep below, with the
// exceptions listed there.
//
// What this does not overwrite: memory the list itself holds, which is kernel binaries, its command buffer, and
// tensors its ops' factories allocated. So a pass shows that the listed external tensors are enough beside what the
// list holds. It does not show that the manifest is enough for a replay from disk.
//
// The sweep. The fixture's AllocationLog holds every DRAM, L1 and L1_SMALL buffer allocated on the test thread from the
// moment the device is open; cross_seam() passes it in as `logged`. Each logged allocation that is free now is
// overwritten through a view with the layout it had. So the bound of the sweep is what the record half really
// allocated, intermediates and uploads inside the record scope included, and not the manifest's highest address.
// What the sweep leaves:
//  - A logged allocation whose address range meets a buffer that is still allocated is skipped whole, although part
//    of it may be free. After owners.clear() the allocated buffers are the list's own.
//  - Free memory that no logged allocation covered, and buffers allocated on another thread.
//  - Padding between a buffer's size and its aligned size.
// How many logged allocations were overwritten and how many skipped is logged on each call.
void scrub_and_restore(distributed::MeshCommandQueue& cq, Recording& recording, const std::vector<Allocation>& logged) {
    auto& device = *cq.device();

    std::vector<Bytes> external;
    for (const Slot& slot : recording.manifest.external) {
        external.push_back(read_slot(cq, slot));
    }

    std::unordered_map<Buffer*, Allocation> freed;
    for (Buffer* buffer : device.allocator()->get_allocated_buffers()) {
        freed.emplace(buffer, allocation_of(*buffer));
    }
    recording.owners.clear();
    std::vector<Allocation> live;
    for (Buffer* buffer : device.allocator()->get_allocated_buffers()) {
        freed.erase(buffer);
        live.push_back(allocation_of(*buffer));
    }

    std::vector<Allocation> poisoned;
    for (const auto& entry : freed) {
        poison(cq, entry.second);
        poisoned.push_back(entry.second);
    }

    // The sweep: what the record half allocated and freed before this function ran.
    size_t swept = 0;
    size_t skipped = 0;
    for (const Allocation& allocation : logged) {
        const bool held = std::any_of(live.begin(), live.end(), [&](const Allocation& other) {
            return allocation.config.buffer_type == other.config.buffer_type &&
                   allocation.address < other.address + other.size_per_bank &&
                   other.address < allocation.address + allocation.size_per_bank;
        });
        const bool done = std::any_of(
            poisoned.begin(), poisoned.end(), [&](const Allocation& other) { return same_memory(allocation, other); });
        if (held) {
            ++skipped;
        } else if (!done) {
            poison(cq, allocation);
            poisoned.push_back(allocation);
            ++swept;
        }
    }
    log_info(
        tt::LogTest,
        "ScrubRestore overwrote {} allocations the owners held and {} more of the {} distinct allocations logged; "
        "{} were skipped because their address range meets a buffer that is still allocated",
        freed.size(),
        swept,
        logged.size(),
        skipped);

    for (size_t i = 0; i < external.size(); ++i) {
        write_slot(cq, recording.manifest.external[i], external[i]);
    }
}

}  // namespace

AllocationLog::AllocationLog() : listener_(std::make_shared<Listener>()) {
    GraphTracker::instance().push_processor(listener_);
}

AllocationLog::~AllocationLog() { stop(); }

void AllocationLog::stop() {
    if (!listener_) {
        return;
    }
    // pop_processor() pops whatever is on top. This runs from a destructor, so it reports and does not throw.
    const auto& processors = GraphTracker::instance().get_processors();
    if (!processors.empty() && processors.back() == listener_) {
        GraphTracker::instance().pop_processor();
    } else {
        log_error(
            tt::LogTest,
            "The allocation log is not on top of the graph processor stack, so it was left there: something pushed "
            "a processor while the log was alive and did not pop it");
    }
    listener_.reset();
}

std::unique_ptr<ReplayList> make_metal_list(CommandList list) { return std::make_unique<MetalList>(std::move(list)); }

Slot slot_of(std::string name, const MeshTensor& tensor) {
    return Slot{std::move(name), tensor.tensor_spec(), tensor.address()};
}

void write_slot(distributed::MeshCommandQueue& cq, const Slot& slot, const Bytes& bytes) {
    TT_FATAL(
        bytes.size() == slot.spec.compute_packed_buffer_size_bytes(),
        "Slot '{}' holds {} bytes, but {} were given",
        slot.name,
        slot.spec.compute_packed_buffer_size_bytes(),
        bytes.size());
    MeshTensor view = view_of(*cq.device(), slot);
    tt::tt_metal::enqueue_write_tensor(cq, bytes.data(), view);
    // The write does not block and does not copy `bytes`.
    distributed::Finish(cq);
}

Bytes read_slot(distributed::MeshCommandQueue& cq, const Slot& slot) {
    Bytes bytes(slot.spec.compute_packed_buffer_size_bytes());
    const MeshTensor view = view_of(*cq.device(), slot);
    tt::tt_metal::enqueue_read_tensor(cq, view, bytes.data());
    return bytes;
}

ReplaySession cross_seam(Recording recording, Transport transport, AllocationLog& log) {
    auto& cq = recording.list->command_queue();
    switch (transport) {
        case Transport::InProcess: break;
        case Transport::Teardown: recording.owners.clear(); break;
        case Transport::ScrubRestore: {
            TT_FATAL(
                log.listener_ != nullptr,
                "This allocation log was already taken by a ScrubRestore crossing, so there is nothing to sweep");
            // Taken and stopped first: nothing scrub_and_restore() allocates is the record half's.
            const std::vector<Allocation> logged = std::move(log.listener_->allocations);
            log.stop();
            scrub_and_restore(cq, recording, logged);
            break;
        }
        case Transport::Disk:
            // Save and load go here: write the list, manifest, cases and the bytes of the external slots to disk,
            // destroy the recording, then load them back and wrap the loaded list in a ReplayList.
            //
            // Not reached today: CommandListLadder::SetUp skips Disk before the device opens. Remove that skip when
            // this is filled in. seam.hpp lists what else save and load need that this function cannot reach.
            TT_THROW("The Disk transport needs the light Metal API to save and load a command list");
    }

    ReplaySession session;
    session.list = std::move(recording.list);
    session.manifest = std::move(recording.manifest);
    session.cases = std::move(recording.cases);
    session.owners = std::move(recording.owners);
    session.features = std::move(recording.features);
    if (!session.manifest.external.empty()) {
        session.features.needs.insert(Feature::ExternalTensors);
    }
    if (!session.manifest.scratch.empty()) {
        session.features.needs.insert(Feature::RecordedAllocation);
    }
    session.live_ = ReplaySession::Live(true);
    return session;
}

const char* to_string(Feature feature) {
    switch (feature) {
        case Feature::ProgramReuse: return "program_reuse";
        case Feature::PerNodeArguments: return "per_node_arguments";
        case Feature::PatchTensor: return "patch_tensor";
        case Feature::PatchKernelArgument: return "patch_kernel_argument";
        case Feature::RepatchQueued: return "repatch_queued";
        case Feature::ExternalTensors: return "external_tensors";
        case Feature::RecordedAllocation: return "recorded_allocation";
        case Feature::AllocationAsTarget: return "allocation_as_target";
        case Feature::RecordedHostWrite: return "recorded_host_write";
    }
    return "unknown";
}

ReplaySession::~ReplaySession() {
    if (!live_.value) {
        return;
    }
    if (replayed_ && !patched_tensor_) {
        features.needs.insert(Feature::AllocationAsTarget);
    }
    const auto joined = [](const std::set<Feature>& tags) {
        std::string out;
        for (const Feature feature : tags) {
            out += (out.empty() ? "" : ",");
            out += to_string(feature);
        }
        return out;
    };
    ::testing::Test::RecordProperty("exercises", joined(features.exercises));
    ::testing::Test::RecordProperty("needs", joined(features.needs));
    ::testing::Test::RecordProperty("writes_at_recorded_addresses", std::to_string(writes_at_recorded_addresses_));
}

Slot ReplaySession::slot(const std::string& name) const {
    for (const auto* slots : {&manifest.inputs, &manifest.outputs, &manifest.external, &manifest.scratch}) {
        for (const Slot& slot : *slots) {
            if (slot.name == name) {
                return slot;
            }
        }
    }
    TT_THROW("The manifest has no slot called '{}'", name);
}

void ReplaySession::write(const Slot& slot, const Bytes& bytes) {
    const bool own = std::any_of(allocated.begin(), allocated.end(), [&](const MeshTensor& tensor) {
        return tensor.address() == slot.address &&
               tensor.memory_config().buffer_type() == slot.spec.memory_config().buffer_type();
    });
    if (!own) {
        ++writes_at_recorded_addresses_;
    }
    write_slot(list->command_queue(), slot, bytes);
}

Bytes ReplaySession::read(const Slot& slot) { return read_slot(list->command_queue(), slot); }

Slot ReplaySession::allocate_like(const Slot& like) {
    TT_FATAL(
        manifest.footprint_known,
        "allocate_like() cannot keep a tensor off memory the list writes: the manifest does not list all of it");
    auto& device = *list->command_queue().device();
    std::vector<Range> taken;
    for (const auto* slots : {&manifest.inputs, &manifest.outputs, &manifest.external, &manifest.scratch}) {
        for (const Slot& slot : *slots) {
            taken.push_back(range_of(view_of(device, slot)));
        }
    }
    // After a teardown nothing owns the manifest's slots, and nothing ever owns its scratch, so the allocator hands
    // their memory out again. A tensor that lands on one stays allocated, which makes the next attempt land elsewhere.
    while (true) {
        allocated.push_back(MeshTensor::allocate_on_device(device, like.spec));
        const Range range = range_of(allocated.back());
        const bool clear = std::none_of(taken.begin(), taken.end(), [&](const Range& other) {
            return range.buffer_type == other.buffer_type && range.begin < other.end && other.begin < range.end;
        });
        if (clear) {
            return slot_of(like.name, allocated.back());
        }
    }
}

void ReplaySession::patch(const std::string& name, const Slot& target, Wait wait) {
    list->update_tensor(name, view_of(*list->command_queue().device(), target), wait == Wait::Yes);
    patched_tensor_ = true;
    features.exercises.insert(Feature::PatchTensor);
    if (wait == Wait::No && replay_pending_) {
        features.exercises.insert(Feature::RepatchQueued);
    }
}

void ReplaySession::patch_argument(const std::string& name, uint32_t value) {
    list->update_runtime_arg(name, value, /*blocking=*/true);
    features.exercises.insert(Feature::PatchKernelArgument);
}

void ReplaySession::enqueue(Wait wait) {
    list->enqueue(wait == Wait::Yes);
    replayed_ = true;
    if (wait == Wait::No) {
        replay_pending_ = true;
    }
}

void ReplaySession::finish() {
    distributed::Finish(list->command_queue());
    replay_pending_ = false;
}

}  // namespace command_list_ladder
