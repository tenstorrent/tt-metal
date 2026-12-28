// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace tt::tt_metal {
class MetalEnv;
struct ProgramSpec;
namespace distributed {
class MeshCoordinateRange;
class MeshDevice;
}  // namespace distributed
}  // namespace tt::tt_metal

namespace tt::tt_metal::internal::dry_run {

// Internal, unstable API - read the stability/usage conditions in tt_metal/api/internal/README.md
// before depending on anything here.
//
// A dry run fills the kernel cache from a mock cluster. While one is on for a MetalEnv, a program enqueued or prepared
// on a mock device of that environment is not compiled: its kernel builds are queued instead. Everything else on a
// mock behaves as without a dry run, and on a real device a dry run does nothing.
// A queued build does not start by itself: finish_queued_builds() builds everything that is queued, on all CPUs. The
// queue belongs to the MetalEnv: it outlives the environment's devices and holds nothing of the programs, and builds
// still queued when the environment is destroyed are dropped with a warning. Work that follows the dry run does not
// depend on it: a program that needs a kernel whose build is still queued builds it itself.
// A Program or MeshWorkload constructed from a ProgramSpec is compiled by its constructor in a dry run as anywhere
// else.
//
// Used by the ttnn op adapter and by the mock-warm pytest plugin (tests/plugins/mock_warm.py).

// The environment of the devices that are opened without a MetalEnv, as ttnn opens them. Made here when there is none.
MetalEnv& process_default_env();

// Start a dry run, on all threads, until the matching end(). Dry runs nest; extra calls of end() do nothing.
void begin(MetalEnv& env);
void end(MetalEnv& env);

// A dry run for the lifetime of the object, which `env` must outlive.
class Scope {
public:
    explicit Scope(MetalEnv& env) : env_(env) { begin(env_); }
    ~Scope() { end(env_); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    MetalEnv& env_;
};

// Whether a program for this device has its kernel builds queued instead of compiled: a dry run is on for the device's
// MetalEnv and the device is a mock.
bool active(const distributed::MeshDevice& mesh_device);

// Queues the builds of the kernels that `spec` lowers to on `devices` of `mesh_device`, and returns. The ttnn op
// adapter calls it in place of constructing a MeshWorkload while active(mesh_device): a Program or MeshWorkload made
// from a ProgramSpec is compiled when it is constructed, in a dry run as anywhere else. This entry lowers the spec
// with the constructors' routine (collect, validate, build) and throws what they throw for those rules; the Program
// it lowers never leaves it and is never compiled.
// Its success does not say that construction would succeed. It does not run the compile (a kernel that does not
// compile fails in the queue, and the constructor that needs it builds it again and reports the error), buffer
// allocation with its L1 validation, finalization with the kernel-config window check, or the MeshWorkload
// constructor's own checks. It does validate the kernels' placement and makes the checks of preparing a build.
void queue_kernel_builds(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec);

// What became of queued builds. A failed build threw; a dropped one was not built (the caller asked, its source
// file was gone, or another thread was building the kernel). Both can be queued again.
struct QueuedBuildsReport {
    size_t built = 0;    // queued builds that ran (a binary found up to date on disk is reused, as in any build)
    size_t present = 0;  // queued builds whose kernel this process had built meanwhile
    size_t failed = 0;
    size_t dropped = 0;
    // "<kernel name>/<kernel hash>/: <first line of the error>" for each failed build.
    std::vector<std::string> failures;
};

// Builds what is queued now, or drops it with `drop_queued`, and returns what this call did when the last build has
// ended. It does not throw for a build that fails: the failure is logged as a warning, and the program that needs the
// kernel builds it again when it compiles and reports the error then.
QueuedBuildsReport finish_queued_builds(MetalEnv& env, bool drop_queued);
// What all finish_queued_builds() calls for `env` did so far. Waits for nothing and builds nothing.
QueuedBuildsReport finished_builds(MetalEnv& env);
// How many builds are queued now.
size_t num_queued_builds(MetalEnv& env);

}  // namespace tt::tt_metal::internal::dry_run
