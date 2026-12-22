// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t flag_addr = get_arg(args::flag_addr);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr), 1);
}
