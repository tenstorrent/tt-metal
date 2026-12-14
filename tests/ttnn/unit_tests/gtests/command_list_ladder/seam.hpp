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
// external tensors the list reads) and the test data. The replay half is a library that does not link TTNN.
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
//
// The contract a replay from disk should keep, and where this suite breaks it. A replay starts from a saved list and
// a device and knows nothing else about the recording. It uses the normal API: it allocates tensors, writes to
// tensors it allocated, patches the list by name, replays it and reads tensors back. It does not write to raw
// addresses, touch memory it did not allocate, or assume what else is on the device.
//
// The replay half here breaks the last rule: ReplaySession::write() on a manifest slot writes at the address the
// recording had, which after a teardown is free memory. That stands in for features a command list does not have
// yet. Each test reports what it leans on as gtest properties (see Feature below), so the XML of a run says which
// tests need which feature.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

#include "ladder_data.hpp"

namespace command_list_ladder {

// What a command list needs for a replay to keep the contract above. A test either exercises a feature as it exists
// today, or needs one that is missing and gets by on a stand-in.
enum class Feature {
    // One compiled program appears in the list more than once, bound to different tensors each time.
    ProgramReuse,
    // A program on several nodes, each with its own runtime arguments.
    PerNodeArguments,
    // A named tensor of the list is pointed at another tensor after recording.
    PatchTensor,
    // A named kernel argument of the list is given another value after recording.
    PatchKernelArgument,
    // A patch is queued between two replays without waiting: the first uses the old values, the second the new.
    RepatchQueued,
    // The list reports the tensors it reads and did not produce. Missing: the manifest's external slots stand in.
    ExternalTensors,
    // The list allocates and frees the memory it uses, at the addresses it was recorded with. Missing: the list
    // writes to memory nothing has claimed, and the manifest's scratch slots stand in where the footprint is known.
    RecordedAllocation,
    // The list can be placed at other addresses. Missing: a test that never patches replays at the recorded ones.
    AllocationAsTarget,
    // A copy from the host into device memory is a command of the list. Missing: a tensor an op uploads or fills
    // while recording has to reach the replay some other way.
    RecordedHostWrite,
};

const char* to_string(Feature feature);

// Reported by ReplaySession as the gtest properties "exercises" and "needs", each a comma-separated list.
struct FeatureTags {
    std::set<Feature> exercises;
    std::set<Feature> needs;
};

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
    std::vector<Slot> external;
    // Memory the list writes before it reads it: its freed intermediates. Nothing has to be there, but anything that
    // is there is overwritten, and a tensor the list is patched to must not overlap it.
    std::vector<Slot> scratch;
    // Whether inputs, outputs, external and scratch together are everything the list reads or writes. Only the Metal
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
    // Replays the list, with the DRAM overlap check on. Waits for it to finish if `blocking`.
    virtual void enqueue(bool blocking) = 0;
    // Points the list's tensor parameter `name` at `tensor` for later replays.
    virtual void update_tensor(const std::string& name, const tt::tt_metal::MeshTensor& tensor, bool blocking) = 0;
    // Gives the list's runtime parameter `name` the value `value` for later replays.
    virtual void update_runtime_arg(const std::string& name, uint32_t value, bool blocking) = 0;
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
    // What the record half knows the recording exercises or needs. cross_seam() adds what the manifest shows, and
    // the session what the replay half does.
    FeatureTags features;
};

enum class Transport {
    // The recording is handed over as it is, with Recording::owners still alive. On the ResNet rungs T7 to T17 that
    // does not include the input slots, which nothing owns on any transport: the recorded piece freed them.
    InProcess,
    // Everything but the device and the list is destroyed, so the manifest's addresses are free memory.
    Teardown,
    // Teardown, then the record half's memory is overwritten and only the manifest's external tensors are written back.
    // Two things are overwritten. The memory that Recording::owners held, which includes tensors the manifest does
    // not list (weights a rung prepared and its piece is believed not to read). And the memory of every buffer the
    // allocation log below saw allocated since the fixture opened the device and that is free by now: intermediates,
    // host uploads an op freed, weights dropped before recording. A logged buffer whose address range meets one that
    // is still allocated is left alone.
    //
    // So a pass shows that the listed external tensors are restored correctly and that the list reads nothing else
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

// Whether a call waits for the device to finish it.
enum class Wait { Yes, No };

class AllocationLog;

// What replay_X works with. When it ends, inside a test, it reports the test's features as gtest properties:
//  - "exercises" and "needs": the recording's tags, what cross_seam() read off the manifest (external slots need
//    ExternalTensors, scratch slots need RecordedAllocation), and what the replay half did (patch() exercises
//    PatchTensor, and so on). A session that replayed and never patched a tensor needs AllocationAsTarget.
//  - "writes_at_recorded_addresses": how many write() calls went to memory the session did not allocate. Each is a
//    breach of the contract at the top of this file.
struct ReplaySession {
    ReplaySession() = default;
    ReplaySession(ReplaySession&&) = default;
    ReplaySession& operator=(ReplaySession&&) = default;
    ~ReplaySession();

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
    void patch(const std::string& name, const Slot& target, Wait wait = Wait::Yes);

    // Gives the list's runtime parameter `name` the value `value` for later replays.
    void patch_argument(const std::string& name, uint32_t value);

    // Replays the list. With Wait::No it returns at once: call finish() before reading what the replay wrote.
    void enqueue(Wait wait = Wait::Yes);

    // Waits for everything queued so far.
    void finish();

    // Not for the replay half: what the transport left alive, and the tensors allocate_like() made.
    std::vector<std::shared_ptr<void>> owners;
    std::vector<tt::tt_metal::MeshTensor> allocated;
    FeatureTags features;

private:
    // True in the one session that reports. A session that was moved from does not.
    struct Live {
        bool value = false;
        Live() = default;
        explicit Live(bool v) : value(v) {}
        Live(Live&& other) noexcept : value(std::exchange(other.value, false)) {}
        Live& operator=(Live&& other) noexcept {
            value = std::exchange(other.value, false);
            return *this;
        }
    };
    friend ReplaySession cross_seam(Recording recording, Transport transport, AllocationLog& log);

    Live live_;
    bool replayed_ = false;
    bool patched_tensor_ = false;
    // A replay was queued with Wait::No and finish() has not been called since.
    bool replay_pending_ = false;
    size_t writes_at_recorded_addresses_ = 0;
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
