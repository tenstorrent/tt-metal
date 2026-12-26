// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes main tail, the KV core's compute: the packed tile row [v | k] (16 bf16 tiles) as 32 row-major cache rows.
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "../../qsa_block/kernels/main_tail_cbs.h"

void kernel_main() {
    constexpr uint32_t cb_rows = 29;
    compute_kernel_hw_startup(main_tail::cb_pack, cb_rows);
    compute_kernel_lib::untilize<main_tail::pack_tiles, main_tail::cb_pack, cb_rows>(1);
}
