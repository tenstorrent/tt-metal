// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span, the cores beside its own: this core's run of the weight that the next program starts with (gr_span.h
// Preload). Runtime args: the Preload's.

#include "api/dataflow/dataflow_api.h"
#include "gr_span.h"

void kernel_main() {
    gr_span::Preload(0).start();
    noc_async_read_barrier();
}
