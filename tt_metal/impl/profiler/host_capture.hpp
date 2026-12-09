// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <set>
#include <string_view>
#include <vector>

#include <tt-metalium/vocabulary/device_types.hpp>

#include "perf_counters/host_capture_types.h"

namespace tt::llrt {
class RunTimeOptions;
}

namespace tt::tt_metal {
class IDevice;
class Program;
class MetalContext;
}  // namespace tt::tt_metal

// Plumbing shared by the capture families that measure one slow-dispatch program at a time from the host: the per
// (context, chip) registry, the launch sequence, which program a wait closes, the flags every family shares, the log
// files and the hooks of the dispatch paths. A family only supplies a Family.
namespace tt::tt_metal::host_capture {

namespace hc = llk::perf::host_capture;
using hc::FLAG_NOT_FINISHED;
using hc::FLAG_OVERLAPPED;
using hc::FLAG_SERVICE_ACTIVE;

// Identifies one launch: the address of its Program. Unlike the runtime id, which is 0 outside ttnn, it differs
// between two programs in flight.
using Token = const void*;

struct Launch {
    uint64_t seq = 0;         // unique in the process; every family writes the rows of a launch under it
    uint64_t program_id = 0;  // the program's runtime id, the op identifier the device profiler logs
    uint32_t flags = 0;       // shared flag bits known so far; a family adds its own to its rows
};

enum class Close {
    Waited,      // the host saw the program's cores idle
    Overlapped,  // the next program starts on the device, the window ends at that instant
    NotFinished  // nobody waited, the device is closing
};

// The id that tells contexts apart, which can share chip ids.
int context_id(MetalContext& ctx);

// What a family keeps per (context, chip), typed, so its hooks never cast. The hooks of one device never overlap, so
// only the map needs the mutex, and a reference stays valid until the context is released.
template <typename State>
class StateMap {
public:
    State& of(int context, ChipId chip) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& slot = states_[{context, chip}];
        if (slot == nullptr) {
            slot = std::make_unique<State>();
        }
        return *slot;
    }

    State* find(int context, ChipId chip) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = states_.find({context, chip});
        return it == states_.end() ? nullptr : it->second.get();
    }

    void release(int context) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(states_, [context](const auto& entry) { return entry.first.first == context; });
    }

private:
    std::mutex mutex_;
    std::map<std::pair<int, ChipId>, std::unique_ptr<State>> states_;
};

// Callbacks run with the device's capture lock held, one launch at a time per device. The run hooks are optional: a
// family that also measures from device open to device close sets them.
struct Family {
    const char* option;  // the environment option that enables it
    bool (*enabled)(const tt::llrt::RunTimeOptions&);
    void (*begin)(MetalContext&, ChipId, const Launch&);       // right before the go signal
    void (*end)(MetalContext&, ChipId, const Launch&, Close);  // nothing to do on a chip the family never began on
    void (*release)(int context);                              // the context closes, its states go
    void (*begin_run)(MetalContext&, IDevice&) = nullptr;      // the device is open
    // The fabric and dispatch firmware run; `when` says which call site got here first.
    void (*after_firmware_start)(MetalContext&, IDevice&, std::string_view when) = nullptr;
    void (*end_run)(MetalContext&, IDevice&) = nullptr;  // the launch in flight is closed, the fabric still runs
    const char* fast_dispatch_note = nullptr;            // replaces the generic fast dispatch warning
};

// The launch in flight on one device and the internal programs, with no device access.
class LaunchTracker {
public:
    struct Open {
        Launch launch;
        Token token = nullptr;
        uint64_t internal_launches = 0;  // internal launches seen when it started
    };

    const std::optional<Open>& pending() const { return pending_; }

    // Starts a launch; a launch still in flight is dropped, so callers take() it first.
    void begin(const Launch& launch, Token token);

    // Removes and returns the launch in flight when token is null or is the one that started it.
    std::optional<Open> take(Token token = nullptr);

    void internal_started(Token token);
    void internal_done(Token token);
    bool internal_active() const { return !internal_.empty(); }

    // FLAG_SERVICE_ACTIVE when an internal program ran at any time of the launch's window.
    uint32_t window_flags(const Open& open) const;

private:
    std::optional<Open> pending_;
    std::set<Token> internal_;
    uint64_t internal_launches_ = 0;
};

// Slow dispatch hooks. begin_program runs right before the go signal of a program, end_pending when the cores of the
// launch in flight are idle (only that launch when a token is given), release when the context closes.
void begin_program(MetalContext& ctx, IDevice& device, const Program& program);

// True when any capture family is enabled.
bool enabled(const tt::llrt::RunTimeOptions& rtoptions);

// begin_program of every device of a mesh workload in one pass, called after all of them are staged and before any
// go signal, so no device starts later than another by the time a family needs to open its window and a family's
// first-launch setup never runs next to a device that already runs.
void begin_programs(MetalContext& ctx, const std::vector<IDevice*>& devices, const Program& program);
void end_pending(MetalContext& ctx, ChipId chip, Token token = nullptr);
void release(MetalContext& ctx);

// Run hooks of the families that have them, called by the device when it opens, when its firmware has started and
// before it closes. begin_program also runs after_firmware_start for a device whose firmware start did not go through
// the device manager.
void begin_run(MetalContext& ctx, IDevice& device);
void after_firmware_start(MetalContext& ctx, IDevice& device);
void end_run(MetalContext& ctx, IDevice& device);

// Programs launched with force_slow_dispatch (profiler sync programs, the tensor prefetcher) are never measured. Their
// launch and the wait that ends them go through these, so a window they overlap is flagged and their wait never ends a
// user program's window.
void internal_launched(MetalContext& ctx, ChipId chip, const Program& program);
void program_done(MetalContext& ctx, ChipId chip, const Program& program);

// Logs once per enabled family that fast dispatch programs are not captured.
void note_fast_dispatch(const tt::llrt::RunTimeOptions& rtoptions);

// Calls write with the stream of a file in the profiler log directory. The first call of a process for a name starts
// a fresh file with the header, later calls append. Calls are serialized.
void write_log(std::string_view name, std::string_view header, const std::function<void(std::ostream&)>& write);

}  // namespace tt::tt_metal::host_capture
