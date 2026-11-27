// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

// EXPERIMENTAL: this API is experimental and subject to change or removal without notice.

namespace tt::tt_metal::experimental::dry_run {

/**
 * Start a dry run. Until the matching end(), on any thread, command queues send no work to a device: programs are not
 * launched, and buffer writes and reads, events, finishes and trace replays return without touching it. A read
 * leaves its destination unfilled. Opening and closing devices works as usual: while a device is being opened or
 * closed, on any thread, the dry run is off for the whole process, so work another thread enqueues meanwhile is sent.
 *
 * A program that would have been launched has its kernel builds queued instead. They run in the background in the
 * order they were queued, outlive the device, and fill the kernel cache. Work that follows the dry run does not have
 * to wait for them: a program that needs a kernel whose build is still queued builds it itself, and one that needs a
 * kernel being built waits for that build. Dry runs nest.
 *
 * A Program or MeshWorkload constructed from a ProgramSpec is compiled by its constructor in a dry run as anywhere
 * else.
 */
void begin();

/** End the dry run started by the matching begin(). Extra calls do nothing. */
void end();

/** Whether a dry run is on. */
bool active();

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

}  // namespace tt::tt_metal::experimental::dry_run
