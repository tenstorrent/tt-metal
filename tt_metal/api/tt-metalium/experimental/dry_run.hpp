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

namespace tt::tt_metal::experimental::dry_run {

/**
 * Start a dry run. Until the matching end(), on any thread, command queues send no work to a device: programs are not
 * launched, and buffer writes and reads, events, finishes and trace replays return without touching it. A read
 * leaves its destination unfilled. Opening and closing devices works as usual.
 *
 * A program that would have been launched has its kernel builds queued instead. They run in the background in the
 * order they were queued, outlive the device, and fill the kernel cache. Work that follows the dry run does not have
 * to wait for them: a program that needs a kernel whose build is still queued builds it itself, and one that needs a
 * kernel being built waits for that build. Up-front precompile uses this to run test bodies only for the programs
 * they build. Dry runs nest.
 */
void begin();

/** End the dry run started by the matching begin(). Extra calls do nothing. */
void end();

bool active();

/**
 * No dry run for the lifetime of the object. Opening and closing a device must reach it also when a test does so
 * inside its body: the device's own programs are built and launched for real.
 */
class Suspended {
public:
    Suspended();
    ~Suspended();
    Suspended(const Suspended&) = delete;
    Suspended& operator=(const Suspended&) = delete;

private:
    int depth_;
};

/** A dry run for the lifetime of the object. */
struct Scope {
    Scope() { begin(); }
    ~Scope() { end(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

/**
 * End the queued kernel builds: the running ones are waited for, and the ones that have not started are dropped, or
 * with drop_queued false run and waited for as well. Dropping is for when nothing that follows needs the kernels.
 * Returns how many kernels queued builds have built in this process. A failed build is dropped as well: the program
 * that needs the kernel builds it again when it compiles, and reports the failure then.
 */
size_t finish_queued_builds(bool drop_queued = true);

/** Experiment: while held, queued kernel builds are recorded but not started; releasing the hold starts them all. */
void hold_queued_builds(bool hold);

/** Diagnostic: the kernels ("<name>/<hash>") whose builds dry runs queued for the first time since the last call. */
std::vector<std::string> take_queued_builds();

/**
 * Mark the stretch of a process in which dry runs happen, device opens and closes between them included. It does not
 * choose how devices are opened (request_chip_access does). A fabric
 * mesh opened in a dry pass without a router launch (FabricManagerMode::ENABLED) queues the routers' kernel builds,
 * so the first open that launches the routers finds them built.
 */
void set_pass(bool in_dry_pass);
bool in_pass();

/**
 * Devices without chip access (prototype). A device opened inside a dry pass builds all its host state (allocator,
 * dispatch core layout, build environment, kernels to compile) but does not reset, load or launch anything on the
 * chip, and closing it sends nothing either. Its Metal context holds that as ChipAccess::None. Work for such a device
 * is never sent, fixtures included, as in a dry run, and any chip read or write that is still attempted throws in
 * the cluster, which counts them: blocked_chip_accesses() is the count of the default context's cluster.
 * The first open outside the pass re-initializes the context for real.
 *
 * request_chip_access(false) asks for such devices from the next initialization of the default Metal context on,
 * request_chip_access(true) for normal ones again. It is a request: a context that is initialized keeps what it has,
 * and an open that needs the chip (watcher, profiler, dprint, a fabric router launch, a mock or emulated cluster) is
 * a normal open whatever was asked: chip_access_fallbacks() counts those opens of the default context by reason, and
 * Metal logs a warning for each reason once. Asking for normal devices while devices without chip access are open is
 * fatal.
 */
void request_chip_access(bool live);
std::map<std::string, size_t> chip_access_fallbacks();
size_t blocked_chip_accesses();

/**
 * A Program or MeshWorkload made from a ProgramSpec is compiled when it is constructed, in a dry run as anywhere
 * else: the public constructors do not know about dry runs. A caller that only wants the kernels built ahead asks
 * queues_spec_builds() and, if true, calls queue_spec_builds() in place of constructing: the spec is validated as the
 * constructor would, its kernel builds are queued, and no Program comes out. Internal, for the ttnn op adapter.
 *
 * True in a dry run, on a device without chip access, and - experiment, TT_METAL_DRY_NO_DISPATCH=1 - in a dry pass
 * inside a graph capture that launches no programs.
 */
bool queues_spec_builds(const distributed::MeshDevice& mesh_device);
void queue_spec_builds(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec);

}  // namespace tt::tt_metal::experimental::dry_run
