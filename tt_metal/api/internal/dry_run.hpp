// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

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
// What Metal offers the ttnn op adapter around a dry run (tt-metalium/experimental/dry_run.hpp).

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

}  // namespace tt::tt_metal::internal::dry_run
