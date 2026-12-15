// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "replay_side.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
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

namespace command_list_symptoms {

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

// Listens to the allocator for the AllocationLog of replay_side.hpp. Not a capture processor: it does not switch the ops
// into graph-capture mode.
struct AllocationLog::Listener final : IGraphProcessor {
    bool is_capture_processor() const override { return false; }

    void track_allocate(const Buffer* buffer) override {
        if (!is_swept(buffer->buffer_type())) {
            return;
        }
        Allocation allocation = allocation_of(*buffer);
        // The runs of a test allocate the same tensors at the same addresses again and again.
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

// Makes the device hold nothing of the record side.
//
// Frees every tensor the record side still holds and overwrites its memory. Then overwrites the memory of every
// buffer the allocation log saw allocated since the device was opened and that is free by now: intermediates, and
// uploads an op freed while recording. Last, writes back what the manifest lists as external, read just before.
//
// What is not overwritten:
//  - Memory the command list itself keeps allocated: kernel binaries, its command buffer, and tensors its ops
//    allocated for their own use.
//  - A logged buffer whose address range meets a buffer that is still allocated.
//  - Free memory the log did not cover, and padding between a buffer's size and its aligned size.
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
        "The fresh-device stand-in overwrote {} allocations the owners held and {} more of the {} distinct allocations logged; "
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

ReplaySession on_fresh_device(Recording recording, AllocationLog& log) {
    auto& cq = recording.list->command_queue();
    TT_FATAL(log.listener_ != nullptr, "This allocation log was already used for a hand-over");
    // Taken and stopped first: nothing scrub_and_restore() allocates is the record side's.
    const std::vector<Allocation> logged = std::move(log.listener_->allocations);
    log.stop();
    scrub_and_restore(cq, recording, logged);

    ReplaySession session;
    session.list = std::move(recording.list);
    session.manifest = std::move(recording.manifest);
    session.cases = std::move(recording.cases);
    return session;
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

void ReplaySession::write(const Slot& slot, const Bytes& bytes) { write_slot(list->command_queue(), slot, bytes); }

Bytes ReplaySession::read(const Slot& slot) { return read_slot(list->command_queue(), slot); }

Slot ReplaySession::allocate(const Slot& like) {
    allocated.push_back(MeshTensor::allocate_on_device(*list->command_queue().device(), like.spec));
    return slot_of(like.name, allocated.back());
}

Slot ReplaySession::allocate_clear_of_recording(const Slot& like) {
    auto& device = *list->command_queue().device();
    std::vector<Range> taken;
    for (const auto* slots : {&manifest.inputs, &manifest.outputs, &manifest.external, &manifest.scratch}) {
        for (const Slot& slot : *slots) {
            taken.push_back(range_of(view_of(device, slot)));
        }
    }
    // Nothing owns the manifest's slots, so the allocator hands their memory out. A tensor that lands on one stays
    // allocated, which makes the next attempt land elsewhere.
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

void ReplaySession::patch(const std::string& name, const Slot& target) {
    list->update_tensor(name, view_of(*list->command_queue().device(), target), /*blocking=*/true);
}

void ReplaySession::replay() { list->enqueue(/*blocking=*/true); }

}  // namespace command_list_symptoms
