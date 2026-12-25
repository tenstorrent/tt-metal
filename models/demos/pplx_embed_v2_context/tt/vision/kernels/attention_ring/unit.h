// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The bf16 tile of ones that row_max.h multiplies the scores with

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

inline void fill_unit(uint32_t cb) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t w = 0; w < 512; ++w) {
        p[w] = 0x3F803F80;
    }
    cb_push_back(cb, 1);
}
