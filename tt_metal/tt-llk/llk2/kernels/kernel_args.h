// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What a 2.0 compute kernel reads from its build: formats and sizes as named compile-time args (uniform on every
// TRISC, so every thread builds the same specs), and the Dest mode checked against the program's.
//   LLK2_FORMAT_ARG("in0_format")   a tt-metal DataFormat value (Float32 0, Float16_b 5, Bfp8_b 6, ...)
//   LLK2_CHECK_DEST_MODE()          LLK2_DEST_FP32 (a define) agrees with the program's fp32_dest_acc_en

#include "api/compile_time_args.h"
#include "tensor/tensor.h"

#define LLK2_FORMAT_ARG(name) static_cast<::llk::DataFormat>(get_named_compile_time_arg_val(name))

#define LLK2_CHECK_DEST_MODE() \
    static_assert(::llk::kernel_settings.dest_fp32 == static_cast<bool>(DST_ACCUM_MODE), "LLK2_DEST_FP32 must match fp32_dest_acc_en")
