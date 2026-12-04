// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The seam of the command-list ladder.
//
// Every rung is two functions joined by cross_seam():
//
//     Recording record_X(MeshDevice&);     // the record half: may use anything
//     void replay_X(ReplaySession&);       // the replay half: this header and tt-metalium only
//
// The builder, programs, ops and program cache are gone when record_X returns. What crosses the seam is what a
// serialised command list would have to carry: the list, the manifest (named slots at raw device addresses, and the
// persistent state the list reads) and the test data. The replay half is a library that does not link TTNN.
//
// Replaying a list that was saved to disk and loaded back changes cross_seam(), at Transport::Disk, and nothing else.

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

#include "ladder_data.hpp"

namespace command_list_ladder {

// All the replay half knows about a tensor: enough to build a non-owning view of it.
struct Slot {
    // For an input or output the list can patch, this is also the name to patch it by.
    std::string name;
    tt::tt_metal::TensorSpec spec;
    tt::tt_metal::DeviceAddr address = 0;
};

struct Manifest {
    // Written by the replay half before a replay.
    std::vector<Slot> inputs;
    // Read by the replay half after a replay.
    std::vector<Slot> outputs;
    // Device state the list reads and nothing in it writes, such as weights. The replay side must have the same bytes
    // at the same addresses.
    std::vector<Slot> persistent;
    // Memory the list writes before it reads it: its freed intermediates. Nothing has to be there, but anything that
    // is there is overwritten, and a tensor the list is patched to must not overlap it.
    std::vector<Slot> scratch;
};

// One set of input data, and the outputs the same workload gave for it when run normally. Keyed by slot name.
struct Case {
    std::map<std::string, Bytes> inputs;
    std::map<std::string, Bytes> expected;
};

// The replay half's handle to a command list, whichever layer built it.
class ReplayList {
public:
    virtual ~ReplayList() = default;
    virtual tt::tt_metal::distributed::MeshCommandQueue& command_queue() = 0;
    // Replays the list and waits for it to finish.
    virtual void enqueue() = 0;
    // Points the list's tensor parameter `name` at `tensor` for later replays.
    virtual void update_tensor(const std::string& name, const tt::tt_metal::MeshTensor& tensor) = 0;
};

// A list built by tt::tt_metal::CommandListBuilder. Replays with the DRAM overlap check on.
std::unique_ptr<ReplayList> make_metal_list(tt::tt_metal::CommandList list);

// What record_X returns.
struct Recording {
    std::unique_ptr<ReplayList> list;
    Manifest manifest;
    std::vector<Case> cases;
    // The record half's device allocations: the tensors behind the manifest. Opaque here; a transport keeps them or
    // destroys them.
    std::vector<std::shared_ptr<void>> owners;
};

enum class Transport {
    // The recording is handed over as it is, its allocations still owned.
    InProcess,
    // Everything but the device and the list is destroyed, so the manifest's addresses are free memory.
    Teardown,
    // Teardown, then the memory it freed is overwritten and only the manifest's persistent state is written back.
    ScrubRestore,
    // The list and manifest are saved, destroyed and loaded back. Skipped until the light Metal API can do that.
    Disk,
};

inline const char* to_string(Transport transport) {
    switch (transport) {
        case Transport::InProcess: return "InProcess";
        case Transport::Teardown: return "Teardown";
        case Transport::ScrubRestore: return "ScrubRestore";
        case Transport::Disk: return "Disk";
    }
    return "Unknown";
}

// What replay_X works with.
struct ReplaySession {
    std::unique_ptr<ReplayList> list;
    Manifest manifest;
    std::vector<Case> cases;

    // The manifest slot called `name`.
    Slot slot(const std::string& name) const;

    void write(const Slot& slot, const Bytes& bytes);
    Bytes read(const Slot& slot);

    // Allocates a tensor with the spec of `like`, clear of every manifest slot, scratch included, and returns its
    // slot. The session owns the tensor.
    Slot allocate_like(const Slot& like);

    // Points the list's tensor parameter `name` at `target` for later replays.
    void patch(const std::string& name, const Slot& target);

    void enqueue();

    // Not for the replay half: what the transport left alive, and the tensors allocate_like() made.
    std::vector<std::shared_ptr<void>> owners;
    std::vector<tt::tt_metal::MeshTensor> allocated;
};

// The one place a recording becomes a replay session.
ReplaySession cross_seam(Recording recording, Transport transport);

// Record-half helpers. The session's write() and read() are these on the list's command queue.
Slot slot_of(std::string name, const tt::tt_metal::MeshTensor& tensor);
void write_slot(tt::tt_metal::distributed::MeshCommandQueue& cq, const Slot& slot, const Bytes& bytes);
Bytes read_slot(tt::tt_metal::distributed::MeshCommandQueue& cq, const Slot& slot);

}  // namespace command_list_ladder
