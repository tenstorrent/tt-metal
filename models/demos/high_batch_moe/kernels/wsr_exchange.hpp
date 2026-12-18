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

// Arguments: kernel_args.WSR_EXCHANGE_CT, the including kernel's CT args, first in its list (its own follow at
// ct_end; router.build_router): WX_CT_K, WX_CT_NE, WX_CT_S, WX_CT_EPO, WX_CT_NOWN, WX_CT_NC, WX_CT_CAP, WX_CT_RS,
// then L1 addresses WX_CT_WST .. WX_CT_AUX, then WX_CT_ACCESSORS: TensorAccessorArgs of w, idx, dest, counts, fence.
constexpr uint32_t K = get_compile_time_arg_val(WX_CT_K);
constexpr uint32_t NE = get_compile_time_arg_val(WX_CT_NE);
constexpr uint32_t S = get_compile_time_arg_val(WX_CT_S);
constexpr uint32_t EPO = get_compile_time_arg_val(WX_CT_EPO);
constexpr uint32_t NOWN = get_compile_time_arg_val(WX_CT_NOWN);
constexpr uint32_t NC = get_compile_time_arg_val(WX_CT_NC);
constexpr uint32_t CAP = get_compile_time_arg_val(WX_CT_CAP);
constexpr uint32_t RS = get_compile_time_arg_val(WX_CT_RS);
constexpr uint32_t wst = get_compile_time_arg_val(WX_CT_WST);
constexpr uint32_t rec = get_compile_time_arg_val(WX_CT_REC);
constexpr uint32_t srt = get_compile_time_arg_val(WX_CT_SRT);
constexpr uint32_t cnt_in = get_compile_time_arg_val(WX_CT_CNT_IN);
constexpr uint32_t off_in = get_compile_time_arg_val(WX_CT_OFF_IN);
constexpr uint32_t recbuf = get_compile_time_arg_val(WX_CT_RECBUF);
constexpr uint32_t la = get_compile_time_arg_val(WX_CT_LA);
constexpr uint32_t lb = get_compile_time_arg_val(WX_CT_LB);
constexpr uint32_t cnt_all = get_compile_time_arg_val(WX_CT_CNT_ALL);
constexpr uint32_t aux = get_compile_time_arg_val(WX_CT_AUX);
constexpr auto wargs = TensorAccessorArgs<WX_CT_ACCESSORS>();
constexpr auto iargs = TensorAccessorArgs<wargs.next_compile_time_args_offset()>();
constexpr auto dargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
constexpr auto cargs = TensorAccessorArgs<dargs.next_compile_time_args_offset()>();
constexpr auto fargs = TensorAccessorArgs<cargs.next_compile_time_args_offset()>();
constexpr uint32_t ct_end = fargs.next_compile_time_args_offset();  // (the including kernel's own CT args from here)
static_assert(NOWN < 256);
}  // namespace wsr
