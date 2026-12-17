// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// spec2 Stage B (DSV41_SPEC2_SAMPLED): the drafter's quantized confidences of a flag-on round, one core: element i U +
// u (draft i of user u) = b (the sampled tail's) where user u's draft mode is 1, else a (the stock markov tail's, so
// greedy users' confidences are exactly those of the flag-off round). a / b: uint32 row-major, 5 U elements in pages of
// A_EPP / B_EPP; out: uint32 row-major [1, 5U] (one page).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "s2_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t U = get_compile_time_arg_val(1);
    constexpr uint32_t A_EPP = get_compile_time_arg_val(2);
    constexpr uint32_t B_EPP = get_compile_time_arg_val(3);
    constexpr uint32_t SLOT = get_compile_time_arg_val(4);  // L1 bytes per staged page (64 B multiple)
    constexpr uint32_t PSLOT = get_compile_time_arg_val(5);
    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr uint32_t N = 5 * U;
    constexpr uint32_t AP = (N + A_EPP - 1) / A_EPP, BP = (N + B_EPP - 1) / B_EPP;

    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1));
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2), PSLOT);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(3));
    cb_reserve_back(cb_id, 1);
    const uint32_t A0 = get_write_ptr(cb_id);
    const uint32_t B0 = A0 + AP * SLOT;
    const uint32_t P0 = B0 + BP * SLOT;
    const uint32_t O0 = P0 + U * PSLOT;
    for (uint32_t p = 0; p < AP; ++p) {
        noc_async_read(a_acc.get_noc_addr(p), A0 + p * SLOT, a_acc.get_aligned_page_size());
    }
    for (uint32_t p = 0; p < BP; ++p) {
        noc_async_read(b_acc.get_noc_addr(p), B0 + p * SLOT, b_acc.get_aligned_page_size());
    }
    for (uint32_t u = 0; u < U; ++u) {
        noc_async_read(p_acc.get_noc_addr(u), P0 + u * PSLOT, PSLOT);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(O0);
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t u = i % U;
        const uint32_t dm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(P0 + u * PSLOT)[s2::P_DRAFT];
        o[i] = dm != 0 ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B0 + (i / B_EPP) * SLOT)[i % B_EPP]
                       : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A0 + (i / A_EPP) * SLOT)[i % A_EPP];
    }
    noc_async_write(O0, o_acc.get_noc_addr(0), N * 4);
    noc_async_write_barrier();
}
