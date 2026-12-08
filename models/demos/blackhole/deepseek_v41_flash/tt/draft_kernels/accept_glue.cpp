// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Spec round accept step (DSV41_SPEC_ACCEPT_FUSE), one core: per user u of this mesh row, from the verify tokens a [T,1], the round's input
// tokens x [T,1] and positions p [T] (T = U n rows, user-major):
//   m = number of leading j < n - 1 with a[u n + j] == x[u n + j + 1], then min(m, KEFF), min(m, cap[u]), m = force[u] when force[u] >= 0
//   t = a[u n + m] (0 when m >= n), f = p[u n] + m
// -> idx3 [U,1,1024] uint32 (m on every lane), m / t uint32 [U,1], f int32 [U,1]: the outputs of the stock fp32 accept chain (eq / cumprod /
// sum / minimum / where / one-hot / sum / add and the untilize + typecast + repeat of each). Tokens and positions are below 2^24, so the
// stock fp32 values are exact and the integer arithmetic gives the same results. force / cap hold integer counts (set_force / set_cap):
// force >= 0 (+0 and -0 included, NaN not) replaces m.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t f32_bits_to_u32(uint32_t b) {  // non-negative integral floats below 2^24
    const uint32_t e = (b >> 23) & 0xFF;
    if (e < 127) {
        return 0;
    }
    return ((b & 0x7FFFFFu) | 0x800000u) >> (150 - e);
}

inline bool ge_zero(uint32_t b) {  // b >= 0.0 as a float compare: +0, -0 and positive numbers; NaN never
    if (b == 0x80000000u) {
        return true;
    }
    if (b & 0x80000000u) {
        return false;
    }
    return (b & 0x7FFFFFFFu) <= 0x7F800000u;
}

// element i of a 4-byte row-major tensor whose pages (EPP elements each) were read to `base`, one page per SLOT bytes
inline uint32_t rm_elem(uint32_t base, uint32_t slot, uint32_t epp, uint32_t i) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + (i / epp) * slot)[i % epp];
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t U = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t KEFF = get_compile_time_arg_val(3);  // 0: none
    constexpr uint32_t HAS_CAP = get_compile_time_arg_val(4);
    constexpr uint32_t A_EPP = get_compile_time_arg_val(5);
    constexpr uint32_t X_EPP = get_compile_time_arg_val(6);
    constexpr uint32_t P_EPP = get_compile_time_arg_val(7);
    constexpr uint32_t SLOT = get_compile_time_arg_val(8);  // L1 bytes per staged page (>= every input's aligned page, 64 B multiple)
    constexpr auto a_args = TensorAccessorArgs<9>();
    constexpr auto x_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto fo_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto ca_args = TensorAccessorArgs<fo_args.next_compile_time_args_offset()>();
    constexpr auto i3_args = TensorAccessorArgs<ca_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<i3_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto f_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr uint32_t T = U * N;

    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1));
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2));
    const auto fo_acc = TensorAccessor(fo_args, get_common_arg_val<uint32_t>(3), 4096);
    const auto ca_acc = TensorAccessor(ca_args, get_common_arg_val<uint32_t>(4), 4096);
    const auto i3_acc = TensorAccessor(i3_args, get_common_arg_val<uint32_t>(5));
    const auto m_acc = TensorAccessor(m_args, get_common_arg_val<uint32_t>(6));
    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(7));
    const auto f_acc = TensorAccessor(f_args, get_common_arg_val<uint32_t>(8));

    cb_reserve_back(cb_id, 1);
    // L1: [A pages][X pages][P pages] SLOT bytes each, force rows (1 KB), cap rows (1 KB), outputs (3 x U x 64 B), idx3 row (1 KB)
    const uint32_t A0 = get_write_ptr(cb_id);
    const uint32_t X0 = A0 + T * SLOT;
    const uint32_t P0 = X0 + T * SLOT;
    const uint32_t FO = P0 + T * SLOT;
    const uint32_t CA = FO + 1024;
    const uint32_t OUT = CA + 1024;
    const uint32_t I3 = OUT + 3 * U * 64;

    constexpr uint32_t A_PAGES = (T + A_EPP - 1) / A_EPP;
    constexpr uint32_t X_PAGES = (T + X_EPP - 1) / X_EPP;
    constexpr uint32_t P_PAGES = (T + P_EPP - 1) / P_EPP;
    for (uint32_t p = 0; p < A_PAGES; ++p) {
        noc_async_read(a_acc.get_noc_addr(p), A0 + p * SLOT, a_acc.get_aligned_page_size());
    }
    for (uint32_t p = 0; p < X_PAGES; ++p) {
        noc_async_read(x_acc.get_noc_addr(p), X0 + p * SLOT, x_acc.get_aligned_page_size());
    }
    for (uint32_t p = 0; p < P_PAGES; ++p) {
        noc_async_read(p_acc.get_noc_addr(p), P0 + p * SLOT, p_acc.get_aligned_page_size());
    }
    noc_async_read(fo_acc.get_noc_addr(0), FO, U * 64);  // rows 0 .. U - 1 of face 0: element (u, 0) at word 16 u
    if constexpr (HAS_CAP) {
        noc_async_read(ca_acc.get_noc_addr(0), CA, U * 64);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* fo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FO);
    volatile tt_l1_ptr uint32_t* ca = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CA);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(OUT);
    volatile tt_l1_ptr uint32_t* i3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(I3);
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t m = 0;
        while (m + 1 < N && rm_elem(A0, SLOT, A_EPP, u * N + m) == rm_elem(X0, SLOT, X_EPP, u * N + m + 1)) {
            ++m;
        }
        if constexpr (KEFF != 0) {
            m = m < KEFF ? m : KEFF;
        }
        if constexpr (HAS_CAP) {
            const uint32_t c = f32_bits_to_u32(ca[16 * u]);
            m = m < c ? m : c;
        }
        const uint32_t fb = fo[16 * u];
        if (ge_zero(fb)) {
            m = f32_bits_to_u32(fb);
        }
        out[16 * u] = m;
        out[16 * (U + u)] = m < N ? rm_elem(A0, SLOT, A_EPP, u * N + m) : 0;
        out[16 * (2 * U + u)] = rm_elem(P0, SLOT, P_EPP, u * N) + m;
        for (uint32_t i = 0; i < 256; ++i) {
            i3[i] = m;
        }
        for (uint32_t q = 0; q < 4; ++q) {
            noc_async_write(I3, i3_acc.get_noc_addr(u, q * 1024), 1024);
        }
        noc_async_write(OUT + 64 * u, m_acc.get_noc_addr(u), 4);
        noc_async_write(OUT + 64 * (U + u), t_acc.get_noc_addr(u), 4);
        noc_async_write(OUT + 64 * (2 * U + u), f_acc.get_noc_addr(u), 4);
        noc_async_write_barrier();  // the idx3 row buffer is refilled for the next user
    }
}
