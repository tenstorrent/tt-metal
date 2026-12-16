// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// FabricCleanup(): a hook for the fabric library after the kernel_main() of a data-movement kernel returns. The fabric
// library uses it to do any cleanup that it needs. Currently, it makes sure that the fabric mux clients bound to the
// kernel end correctly.
#if defined(FABRIC_MUX_BINDINGS)

#include "tt_metal/fabric/impl/kernels/fabric_post_kernel_main_cleanup.hpp"

#define FabricCleanup() tt::tt_fabric::runtime_interface::post_kernel_main_cleanup()

#else

#define FabricCleanup()

#endif
