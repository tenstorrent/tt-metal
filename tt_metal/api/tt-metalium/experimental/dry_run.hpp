// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

// EXPERIMENTAL: this API is experimental and subject to change or removal without notice.

namespace tt::tt_metal::experimental::dry_run {

/**
 * Start a dry run, for a process on a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH) that fills the kernel cache.
 * Until the matching end(), on any thread, a program enqueued or prepared on a mock device is not compiled: its kernel
 * builds are queued instead. Everything else on a mock behaves as without a dry run. On a real device a dry run does
 * nothing.
 * A queued build does not start by
 * itself: finish_queued_builds(false) builds everything that is queued, on all CPUs, and returns when it is done. The
 * queue outlives the device and holds nothing of the program. Work that follows the dry run does not depend on it: a
 * program that needs a kernel whose build is still queued builds it itself. Dry runs nest.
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
 * End the queued kernel builds: with drop_queued false they are built now, and the call returns when the last one
 * has ended; with drop_queued true they are dropped. Dropping is for when nothing that follows needs the kernels.
 * Returns how many queued builds have run in this process (a build reuses binaries it finds up to date in the kernel
 * cache, as any build does). It does not throw for a build that fails: the
 * failure is logged as a warning, and the program that needs the kernel builds it again when it compiles and reports
 * the error then.
 */
size_t finish_queued_builds(bool drop_queued = true);

}  // namespace tt::tt_metal::experimental::dry_run
