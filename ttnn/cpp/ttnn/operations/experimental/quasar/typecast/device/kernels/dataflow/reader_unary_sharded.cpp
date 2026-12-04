// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const auto num_tiles_per_core = get_arg(args::num_tiles_per_core);

    DataflowBuffer dfb(dfb::in);
    dfb.push_back(num_tiles_per_core);
}
