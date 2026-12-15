// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What passes from the record side of a test to its replay side, and the device hand-over between them.
//
// A test is two halves. The record side builds a command list any way it likes. The replay side gets the command
// list and a manifest, and nothing else of the recording: the builder, the programs, the ops and the program cache
// are gone by then. The manifest is what a command list saved to disk would have to carry beside itself today.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

#include "data.hpp"

namespace command_list_symptoms {

// A tensor as the replay side knows it: a spec and a raw device address.
struct Slot {
    // For an input or output the command list can patch, this is also the name to patch it by.
    std::string name;
    tt::tt_metal::TensorSpec spec;
    tt::tt_metal::DeviceAddr address = 0;
};

// The record side's knowledge of the recording. The names and specs of the inputs and outputs are what any replay
// needs. Everything else here is what the Workaround tests lean on, and the AsIntended tests must not use: the
// addresses, the external tensors and the scratch.
struct Manifest {
    std::vector<Slot> inputs;
    std::vector<Slot> outputs;
    // Tensors the command list reads and nothing in it writes, such as weights. The hand-over writes their bytes
    // back to these addresses.
    std::vector<Slot> external;
    // Memory the command list writes before it reads it: its freed intermediates.
    std::vector<Slot> scratch;
};

// One set of input data, and the outputs the same programs or ops gave for it when run normally. Keyed by slot name.
struct Case {
    std::map<std::string, Bytes> inputs;
    std::map<std::string, Bytes> expected;
};

// The replay side's handle to a command list, whichever layer built it.
class ReplayList {
public:
    virtual ~ReplayList() = default;
    virtual tt::tt_metal::distributed::MeshCommandQueue& command_queue() = 0;
    // Replays the command list, with the DRAM overlap check on.
    virtual void enqueue(bool blocking) = 0;
    // Points the command list's tensor parameter `name` at `tensor` for later replays.
    virtual void update_tensor(const std::string& name, const tt::tt_metal::MeshTensor& tensor, bool blocking) = 0;
};

// A command list built by tt::tt_metal::CommandListBuilder.
std::unique_ptr<ReplayList> make_metal_list(tt::tt_metal::CommandList list);

// What a record function returns.
struct Recording {
    std::unique_ptr<ReplayList> list;
    Manifest manifest;
    std::vector<Case> cases;
    // Every device tensor the record side still holds. The hand-over frees them.
    std::vector<std::shared_ptr<void>> owners;
};

// What the replay side works with.
struct ReplaySession {
    std::unique_ptr<ReplayList> list;
    Manifest manifest;
    std::vector<Case> cases;

    // The manifest slot called `name`.
    Slot slot(const std::string& name) const;

    // Allocates a tensor with the spec of `like` the normal way. The session owns it.
    Slot allocate(const Slot& like);

    // Workaround only. Allocates again and again until the tensor is clear of every address in the manifest.
    Slot allocate_clear_of_recording(const Slot& like);

    // Writes to and reads from a slot's address, whether or not anything owns that memory.
    void write(const Slot& slot, const Bytes& bytes);
    Bytes read(const Slot& slot);

    // Points the command list's tensor parameter `name` at `target` for later replays.
    void patch(const std::string& name, const Slot& target);

    // Replays the command list and waits for it.
    void replay();

    // The tensors allocate() and allocate_clear_of_recording() made.
    std::vector<tt::tt_metal::MeshTensor> allocated;
};

// Every DRAM, L1 and L1_SMALL buffer allocated on the constructing thread while the object is alive, with where it
// was. The fixture makes one once the device is open, so it holds what the record side allocated, including what it
// freed again.
class AllocationLog {
public:
    AllocationLog();
    ~AllocationLog();
    AllocationLog(const AllocationLog&) = delete;
    AllocationLog& operator=(const AllocationLog&) = delete;

    // Defined in replay_side.cpp.
    struct Listener;

private:
    friend ReplaySession on_fresh_device(Recording recording, AllocationLog& log);
    // Stops listening. The log is empty afterwards.
    void stop();

    std::shared_ptr<Listener> listener_;
};

// Hands a recording to the replay side on a device that holds nothing of the record side.
//
// A saved command list is replayed on a device that was opened afresh. One process cannot close the device and keep
// the command list, so this stands in for it: every tensor of the record side is freed and its memory overwritten,
// together with everything the record side allocated and freed earlier. Then the manifest's external tensors are
// written back to their recorded addresses, as free memory: that is the Workaround for them, and a recording made
// for an AsIntended test lists none. Memory the command list itself keeps allocated is left alone.
ReplaySession on_fresh_device(Recording recording, AllocationLog& log);

// Helpers of the record side.
Slot slot_of(std::string name, const tt::tt_metal::MeshTensor& tensor);
void write_slot(tt::tt_metal::distributed::MeshCommandQueue& cq, const Slot& slot, const Bytes& bytes);
Bytes read_slot(tt::tt_metal::distributed::MeshCommandQueue& cq, const Slot& slot);

}  // namespace command_list_symptoms
