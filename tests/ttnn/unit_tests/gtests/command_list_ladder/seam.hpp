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
// Replaying a list that was saved to disk and loaded back goes in at cross_seam(), under Transport::Disk. That is
// where the work starts, not all of it. What else has to change, as far as can be told without the save API:
//  - CommandListLadder::SetUp (ladder_fixture.hpp) skips Disk before the device opens, so cross_seam() is not reached
//    for it today. That skip has to go.
//  - cross_seam() sees a list only as a ReplayList, which can replay and patch and nothing else. Saving needs a way
//    from there to the Metal list. For the Metal rungs that is MetalList in seam.cpp. For the TTNN rungs it is TtnnList
//    in ttnn_list.cpp, outside the replay library, and ttnn::command_list::CommandList has no accessor for the Metal
//    list it wraps.
//  - A loaded list is a Metal list. The TTNN rungs that patch (T2, T18) do it by TTNN parameter name, through the
//    layout the TTNN list keeps beside its Metal list. Nothing in the manifest carries that mapping.
//  - The manifest does not account for device state the list itself keeps allocated (see Transport below).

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
    // Whether inputs, outputs, persistent and scratch together are everything the list reads or writes. Only the Metal
    // record halves set it: they allocate every tensor themselves. A TTNN recording leaves scratch empty although its
    // ops write many freed intermediates, and its input slots can be free memory that an intermediate or the output
    // reuses. The list knows its footprint (registry.tensor_regions in tt_metal/distributed/command_list.cpp) but has
    // no accessor for it; a serialised list needs one.
    bool footprint_known = false;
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
    // The record half's device allocations: every device tensor it still held when its record scope closed, whether
    // or not the manifest lists it. Opaque here; a transport keeps them or destroys them.
    std::vector<std::shared_ptr<void>> owners;
};

enum class Transport {
    // The recording is handed over as it is, with Recording::owners still alive. On the ResNet rungs T7 to T17 that
    // does not include the input slots, which nothing owns on any transport: the recorded piece freed them.
    InProcess,
    // Everything but the device and the list is destroyed, so the manifest's addresses are free memory.
    Teardown,
    // Teardown, then the record half's memory is overwritten and only the manifest's persistent state is written back.
    // Two things are overwritten. The memory that Recording::owners held, which includes tensors the manifest does
    // not list (weights a rung prepared and its piece is believed not to read). And the memory of every buffer the
    // allocation log below saw allocated since the fixture opened the device and that is free by now: intermediates,
    // host uploads an op freed, weights dropped before recording. A logged buffer whose address range meets one that
    // is still allocated is left alone.
    //
    // So a pass shows that the listed persistent state is restored correctly and that the list reads nothing else
    // that the record half allocated and that is overwritten here. It does not show that the manifest is complete:
    // nothing the list itself keeps allocated is overwritten (op-owned tensors, see test_ladder_ttnn.cpp), nor is
    // free memory the log did not cover. A pass under ScrubRestore is therefore not a statement that the manifest is
    // enough for a replay from disk.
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
    // slot. The session owns the tensor. Refuses a manifest whose footprint_known is false: there it cannot tell
    // which memory the list writes. Such a recording has to bring its own patch targets (T2's spares).
    Slot allocate_like(const Slot& like);

    // Points the list's tensor parameter `name` at `target` for later replays.
    void patch(const std::string& name, const Slot& target);

    void enqueue();

    // Not for the replay half: what the transport left alive, and the tensors allocate_like() made.
    std::vector<std::shared_ptr<void>> owners;
    std::vector<tt::tt_metal::MeshTensor> allocated;
};

// The allocation log: every DRAM, L1 and L1_SMALL buffer allocated on the constructing thread while the object is
// alive, with where it was. The fixture makes one once the device is open, so it holds what the record half
// allocated, including what it freed again, and no record half has to fill it in or can leave an allocation out.
//
// It listens through GraphTracker's processor stack, which is per thread. It must be on top of that stack when it
// stops, so whatever is pushed while it is alive has to be popped again before then.
class AllocationLog {
public:
    AllocationLog();
    ~AllocationLog();
    AllocationLog(const AllocationLog&) = delete;
    AllocationLog& operator=(const AllocationLog&) = delete;

    // Defined in seam.cpp.
    struct Listener;

private:
    friend ReplaySession cross_seam(Recording recording, Transport transport, AllocationLog& log);
    // Stops listening. The log is empty afterwards.
    void stop();

    std::shared_ptr<Listener> listener_;
};

// The one place a recording becomes a replay session. Transport::ScrubRestore takes what the log holds and stops it,
// so a log serves one ScrubRestore crossing; the other transports leave it alone.
ReplaySession cross_seam(Recording recording, Transport transport, AllocationLog& log);

// Helpers of the record half. The session's write() and read() are these on the list's command queue. The hazard
// rungs of the replay half (M3 bystander, M8) also call slot_of(), on tensors they allocate straight from the device.
Slot slot_of(std::string name, const tt::tt_metal::MeshTensor& tensor);
void write_slot(tt::tt_metal::distributed::MeshCommandQueue& cq, const Slot& slot, const Bytes& bytes);
Bytes read_slot(tt::tt_metal::distributed::MeshCommandQueue& cq, const Slot& slot);

}  // namespace command_list_ladder
