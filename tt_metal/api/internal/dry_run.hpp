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

// ---- for the precompile plugin ----

// How many kernels queued builds have built in this process so far: one per kernel that a queued build compiled or
// linked, none for a kernel it found up to date on disk. Does not wait for any and builds none.
size_t queued_builds_built();

// What became of queued builds. A failed build threw; a dropped one was not built (the caller asked, its source
// file was gone, or another thread was building the kernel). Both can be queued again.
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

// Devices without chip access (ChipAccess::None; the contract is in tt_metal/impl/context/chip_access.hpp): host
// state only, nothing reset, loaded or launched, no work sent. request_chip_access(false) asks for such devices from
// the next initialization of the default Metal context on, request_chip_access(true) for normal ones again. An open
// that needs the chip stays normal: chip_access_fallbacks() counts those opens of the default context by reason.
// blocked_chip_accesses() counts the chip reads and writes that were attempted on such devices, and thrown.
void request_chip_access(bool live);
std::map<std::string, size_t> chip_access_fallbacks();
size_t blocked_chip_accesses();

}  // namespace tt::tt_metal::internal::dry_run
