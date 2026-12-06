// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// Host-dispatch probe kernel: does nothing; only the host cost of launching it is measured.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {}
