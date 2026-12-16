// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace wsr {

constexpr uint32_t PAD = 0xFFFFFFFFu;

template <typename T>
FORCE_INLINE volatile tt_l1_ptr T* p(uint32_t a) {
    return reinterpret_cast<volatile tt_l1_ptr T*>(a);
}

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// a tile's element (r, c), 4-byte elements, faces of 16 x 16
FORCE_INLINE uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t NE = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t EPO = get_compile_time_arg_val(3);
constexpr uint32_t NOWN = get_compile_time_arg_val(4);
constexpr uint32_t NC = get_compile_time_arg_val(5);
constexpr uint32_t CAP = get_compile_time_arg_val(6);
constexpr uint32_t RS = get_compile_time_arg_val(7);
constexpr uint32_t wst = get_compile_time_arg_val(8);
constexpr uint32_t rec = get_compile_time_arg_val(9);
constexpr uint32_t srt = get_compile_time_arg_val(10);
constexpr uint32_t cnt_in = get_compile_time_arg_val(11);
constexpr uint32_t off_in = get_compile_time_arg_val(12);
constexpr uint32_t recbuf = get_compile_time_arg_val(13);
constexpr uint32_t la = get_compile_time_arg_val(14);
constexpr uint32_t lb = get_compile_time_arg_val(15);
constexpr uint32_t cnt_all = get_compile_time_arg_val(16);
constexpr uint32_t aux = get_compile_time_arg_val(17);
constexpr auto wargs = TensorAccessorArgs<18>();
constexpr auto iargs = TensorAccessorArgs<wargs.next_compile_time_args_offset()>();
constexpr auto dargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
constexpr auto cargs = TensorAccessorArgs<dargs.next_compile_time_args_offset()>();
constexpr auto fargs = TensorAccessorArgs<cargs.next_compile_time_args_offset()>();
constexpr uint32_t ct_end = fargs.next_compile_time_args_offset();  // (the including kernel's own CT args from here)
static_assert(NOWN < 256);
}  // namespace wsr
