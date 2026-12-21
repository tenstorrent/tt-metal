// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// EP-4 receive-side lists (ep4_layer.build_lists), BRISC (NOC0: the DRAM reads): the stream-position table and this
// core's range of the group's topk rows (grp, 128 B a token) into L1, then semaphore 4 + 1 on this core (e4_lists.cpp
// waits for it). grp: 4-KB pages of 32 tokens.
// Arguments: kernel_args.E4_LISTS_RD_CT / E4_LISTS_RD_RT.
//   CT_TOK_BUF: tok_buf (L1), CT_POS: pos table (L1), CT_EPC, CT_ACCESSORS: TensorAccessorArgs(grp), (pos).
//   RT_FIRST: first group token, RT_TOKENS: tokens, RT_GRP_ADDR: grp addr, RT_POS_ADDR: pos addr.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tok_buf = get_compile_time_arg_val(CT_TOK_BUF);
    constexpr uint32_t pos_l1 = get_compile_time_arg_val(CT_POS);
    constexpr uint32_t EPC = get_compile_time_arg_val(CT_EPC);
    constexpr auto gargs = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto pargs = TensorAccessorArgs<gargs.next_compile_time_args_offset()>();
    const uint32_t a = get_arg_val<uint32_t>(RT_FIRST), nt = get_arg_val<uint32_t>(RT_TOKENS);
    const auto gs = TensorAccessor(gargs, get_arg_val<uint32_t>(RT_GRP_ADDR), 4096);  // (32 tokens a page)
    const auto ps = TensorAccessor(pargs, get_arg_val<uint32_t>(RT_POS_ADDR), EPC * 4);
    noc_async_read(ps.get_noc_addr(0), pos_l1, EPC * 4);
    for (uint32_t i = 0; i < nt; ++i) {
        noc_async_read(gs.get_noc_addr((a + i) / 32, (a + i) % 32 * 128), tok_buf + i * 128, 128);
    }
    noc_async_read_barrier();
    noc_semaphore_inc(get_noc_addr(get_semaphore(4)), 1);
    noc_async_atomic_barrier();
}
