// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "seam.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/byte_based_tensor_transfers.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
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

    void enqueue() override {
        EnqueueCommandList(list_.command_queue(), list_, /*blocking=*/true, /*check_dram_overlap=*/true);
    }

    void update_tensor(const std::string& name, const MeshTensor& tensor) override {
        list_.update_args(
            CmdListArgPatch{
                .tensor_args = {{CmdListTensorArgName{name}, ProgramRunArgs::TensorArgument{tensor}}},
            },
            /*blocking=*/true);
    }

private:
    CommandList list_;
};

// The layout of a device allocation: enough to write to its memory after it has been freed.
struct Allocation {
    distributed::DeviceLocalBufferConfig config;
    DeviceAddr size = 0;
    DeviceAddr address = 0;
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
    };
}

// Destroys the record half's allocations, overwrites the memory they held, and writes back the persistent state.
//
// What is overwritten is found from the allocator, not from the manifest: every allocation that is live before the
// owners are destroyed and gone after. What is written back is only what the manifest lists as persistent, read just
// before. So a list that reads a tensor that is in the owners and not in manifest.persistent replays garbage here,
// where Teardown would still find the stale bytes. M4_UnlistedConstantIsScrubbed is the control for that.
//
// What this does not overwrite:
//  - Memory the record half freed before cross_seam(): tensors that died when record_X returned, and anything an op
//    uploaded and freed while it ran. Their stale bytes survive.
//  - Memory the list itself holds: kernel binaries, its command buffer, and tensors its ops' factories allocated.
// The TTNN and ResNet record halves (record_ops, record_piece) put only the manifest's own tensors in the owners, so
// on T1 to T18 the overwritten set is the listed set: those rungs show that the listed weights are needed and
// restored, and cannot show that an unlisted one is missing.
//
// TODO: needs a hardware run, because it can turn passing rungs red. (1) Have the TTNN and ResNet record halves put
// every device tensor they still hold when the record scope closes into Recording::owners (the whole rn::Params,
// the tensors made in front of the piece), keeping manifest.persistent as the subset the list is believed to read.
// (2) Add the control M4 has to a TTNN rung and a ResNet rung. (3) Sweep free memory here: after owners.clear(),
// allocate, poison and free DRAM and L1 up to the highest address the record half ever used in each. That is not
// the highest manifest address: the ResNet weights are prepared first and sit lowest, and the inputs, the
// intermediates and anything an op uploads inside the record scope are allocated above them and above the output. So
// the record half has to measure the bound (the largest end address over allocator()->get_allocated_buffers(),
// sampled after each reference run and when the record scope closes, kept in Recording), or the sweep has to cover
// all of L1 and a DRAM budget well above the model's peak.
void scrub_and_restore(distributed::MeshCommandQueue& cq, Recording& recording) {
    auto& device = *cq.device();

    std::vector<Bytes> persistent;
    for (const Slot& slot : recording.manifest.persistent) {
        persistent.push_back(read_slot(cq, slot));
    }

    std::unordered_map<Buffer*, Allocation> freed;
    for (Buffer* buffer : device.allocator()->get_allocated_buffers()) {
        freed.emplace(buffer, allocation_of(*buffer));
    }
    recording.owners.clear();
    for (Buffer* buffer : device.allocator()->get_allocated_buffers()) {
        freed.erase(buffer);
    }

    for (const auto& entry : freed) {
        const Allocation& allocation = entry.second;
        auto view = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = allocation.size},
            allocation.config,
            &device,
            allocation.address);
        const std::vector<uint32_t> poison((allocation.size + sizeof(uint32_t) - 1) / sizeof(uint32_t), 0xDEADBEEF);
        distributed::EnqueueWriteMeshBuffer(cq, view, poison, /*blocking=*/true);
    }

    for (size_t i = 0; i < persistent.size(); ++i) {
        write_slot(cq, recording.manifest.persistent[i], persistent[i]);
    }
}

}  // namespace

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

ReplaySession cross_seam(Recording recording, Transport transport) {
    auto& cq = recording.list->command_queue();
    switch (transport) {
        case Transport::InProcess: break;
        case Transport::Teardown: recording.owners.clear(); break;
        case Transport::ScrubRestore: scrub_and_restore(cq, recording); break;
        case Transport::Disk:
            // Save and load go here: write the list, manifest, cases and the bytes of the persistent slots to disk,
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
    return session;
}

Slot ReplaySession::slot(const std::string& name) const {
    for (const auto* slots : {&manifest.inputs, &manifest.outputs, &manifest.persistent, &manifest.scratch}) {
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

Slot ReplaySession::allocate_like(const Slot& like) {
    TT_FATAL(
        manifest.footprint_known,
        "allocate_like() cannot keep a tensor off memory the list writes: the manifest does not list all of it");
    auto& device = *list->command_queue().device();
    std::vector<Range> taken;
    for (const auto* slots : {&manifest.inputs, &manifest.outputs, &manifest.persistent, &manifest.scratch}) {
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

void ReplaySession::patch(const std::string& name, const Slot& target) {
    list->update_tensor(name, view_of(*list->command_queue().device(), target));
}

void ReplaySession::enqueue() { list->enqueue(); }

}  // namespace command_list_ladder
