// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/value_proj_reader.hpp"

void kernel_main() { value_proj_decode::run_reader(0); }
