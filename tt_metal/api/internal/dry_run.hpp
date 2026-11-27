// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace tt::tt_metal {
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
// What Metal offers the ttnn op adapter and the up-front precompile plugin (tests/plugins/precompile.py) around a dry
// run (tt-metalium/experimental/dry_run.hpp).

// ---- for the ttnn op adapter ----

// Whether work for this device is not sent to it: a dry run is on, or the device was opened without chip access.
bool active(const distributed::MeshDevice& mesh_device);

// Queues the builds of the kernels that `spec` lowers to on `devices` of `mesh_device`, and returns. For a caller
// that will not launch: the ttnn op adapter calls it in place of constructing a MeshWorkload while active(mesh_device).
//
// A Program or MeshWorkload made from a ProgramSpec is compiled when it is constructed, in a dry run as anywhere else:
// the public constructors do not know about dry runs. This entry lowers the spec with the routine those constructors
// use (collect, validate, build), so it throws what they throw for those rules; the Program it lowers never leaves it
// and is never compiled.
//
// Its success says nothing about whether construction would succeed. It does not run:
//   - the compile: a kernel that does not compile fails later, in the queue, and the constructor that needs it
//     builds it again and reports the error;
//   - circular buffer and dataflow buffer allocation, with the L1 validation that goes with it;
//   - finalization and the kernel-config window check;
//   - the MeshWorkload constructor's own checks (at least one spec, every range inside the mesh).
// Beyond the lowering it does validate the kernels' placement and makes the per-kernel checks of preparing a build.
void queue_kernel_builds(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec);

// ---- for the precompile plugin ----

// Queued kernel builds are listed, never started, until the queue is finished: the plugin lists through its dry pass
// and builds between the passes (experimental::dry_run::finish_queued_builds, or finish_queued_builds below, which
// also says what happened).

// How many kernels queued builds have built in this process so far: one per kernel that a queued build compiled or
// linked, none for a kernel it found up to date on disk. Does not wait for any and builds none.
size_t queued_builds_built();

// What became of queued builds. A failed build is one that threw; the program that needs the kernel builds it again
// and reports the error. A dropped one was not built: the caller asked, its source file was gone, or another thread
// was building the same kernel. Both can be queued again.
struct QueuedBuildsCount {
    size_t built = 0;    // kernels a queued build compiled or linked
    size_t present = 0;  // queued builds that found their kernel built already, on disk or by this process
    size_t failed = 0;
    size_t dropped = 0;
    // "<kernel name>/<kernel hash>/: <first line of the error>" for each failed build.
    std::vector<std::string> failures;
};
struct QueuedBuilds {
    QueuedBuildsCount stage;  // of this call
    QueuedBuildsCount total;  // of the process so far, this call included
};
// experimental::dry_run::finish_queued_builds with the counts. It does not throw for a build that fails.
QueuedBuilds finish_queued_builds(bool drop_queued);
// The process's counts so far. Does not wait for any build and builds none.
QueuedBuildsCount queued_builds();
// How many builds are queued and not built.
size_t queued_builds_listed();

// Devices without chip access. Such a device builds all its host state (allocator, dispatch core layout, build
// environment, kernels to compile) but does not reset, load or launch anything on the chip, and closing it sends
// nothing either. Its Metal context holds that as ChipAccess::None; the full contract is in
// tt_metal/impl/context/chip_access.hpp. Work for such a device is never sent, as in a dry run, and any chip read or
// write that is still attempted throws in the cluster, which counts them: blocked_chip_accesses() is the count of the
// default context's cluster.
//
// request_chip_access(false) asks for such devices from the next initialization of the default Metal context on,
// request_chip_access(true) for normal ones again. It is a request: a context with open devices keeps the access it
// has, and an open that needs the chip (a mock or emulated cluster, the watcher, a profiler, dprint) is a normal open
// whatever was asked: chip_access_fallbacks() counts those opens of the default context by reason, and Metal logs a
// warning for each reason once. Fabric is no such reason: a fabric mesh opened without chip access builds its routers
// and launches nothing. Asking for normal devices while devices without chip access are open is fatal; with none
// open, the context without chip access is torn down in that call. Call it from the thread that opens the devices.
void request_chip_access(bool live);
std::map<std::string, size_t> chip_access_fallbacks();
size_t blocked_chip_accesses();

}  // namespace tt::tt_metal::internal::dry_run
