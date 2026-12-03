// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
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
// What Metal offers the ttnn op adapter and the mock-warm pytest plugin (tests/plugins/mock_warm.py) around a dry
// run (tt-metalium/experimental/dry_run.hpp).

// ---- for the ttnn op adapter ----

// Whether a program for this device has its kernel builds queued instead of compiled: a dry run is on and the device
// is a mock.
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

// ---- for the mock-warm plugin ----

// What became of queued builds. A failed build threw; a dropped one was not built (the caller asked, its source
// file was gone, or another thread was building the kernel). Both can be queued again.
struct QueuedBuildsCount {
    size_t built = 0;    // queued builds that ran (a binary found up to date on disk is reused, as in any build)
    size_t present = 0;  // queued builds whose kernel this process had built meanwhile
    size_t failed = 0;
    size_t dropped = 0;
    // "<kernel name>/<kernel hash>/: <first line of the error>" for each failed build.
    std::vector<std::string> failures;
};
// experimental::dry_run::finish_queued_builds with the counts of this call. It does not throw for a build that fails.
QueuedBuildsCount finish_queued_builds(bool drop_queued);
// The process's counts so far. Does not wait for any build and builds none.
QueuedBuildsCount queued_builds();
// How many builds are queued and not built.
size_t queued_builds_listed();

}  // namespace tt::tt_metal::internal::dry_run
