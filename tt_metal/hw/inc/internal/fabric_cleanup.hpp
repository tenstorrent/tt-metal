// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// FabricCleanup(): a hook for the fabric library after the kernel_main() of a data-movement kernel returns. The fabric
// library uses it to do any cleanup that it needs. Currently, with the watcher, it checks that the kernel ended each
// fabric mux client bound to it.
#if defined(FABRIC_MUX_BINDINGS) && defined(WATCHER_ENABLED)

#include "tt_metal/fabric/impl/kernels/fabric_post_kernel_main_cleanup.hpp"

#define FabricCleanup() tt::tt_fabric::runtime_interface::post_kernel_main_check()

#else

#define FabricCleanup()

#endif
