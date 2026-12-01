// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Source side of a host RDMA flow. Has no fabric connection: it fills a ring in its own L1 with the test pattern and
// publishes, per flow, how many requests are ready (wrptr). The host has the host_rdma service send them and
// publishes how many have completed (rdptr), which frees their slots.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {}
