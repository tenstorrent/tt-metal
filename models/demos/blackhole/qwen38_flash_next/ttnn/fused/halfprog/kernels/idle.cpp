// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// halfprog filler: a core with no phase work raises the caster's `ready` flag and exits, so it is part of the program
// when a full-grid multicast reaches it.  Compile-time args: 0 ready semaphore id.  Runtime args: 0-1 caster NoC (x,
// y).

#include "halfprog.h"

void kernel_main() {
    halfprog::Ready::arrive(get_compile_time_arg_val(0), get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
    noc_async_atomic_barrier();
}
