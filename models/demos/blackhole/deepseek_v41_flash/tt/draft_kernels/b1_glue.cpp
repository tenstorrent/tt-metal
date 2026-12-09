// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Split-tail trace B1 glue (DSV41_SPLIT_B1FUSE), one core: the accept step of accept_glue.cpp with its inputs read
// straight from the round's control rows and its outputs written where B1's stock ops put them.
//
// Inputs: x[i] = ctrl[i][0], the round's input token (the stock typecast(slice(ctrl), uint32)), and p[i] = ctrl[i][1],
// its position, for i < T = U n. m, t and f per user u are computed exactly as in accept_glue.cpp.
//
// Outputs: idx3 [U,1,1024] uint32 (m on every lane: the COMMIT_GATHER index); pack1 [1, T + U] uint32 = [a | m] (the
// stock concat(reshape(a), reshape(m))); t_keep [U,1] uint32 = t and f_keep [U,1] int32 = f (the stock ttnn.copy into
// the persistent buffers trace B2 drafts from).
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
    constexpr uint32_t SLOT =
        get_compile_time_arg_val(6);  // L1 bytes per staged a page (>= its aligned page, 64 B multiple)
    constexpr uint32_t CSLOT =
        get_compile_time_arg_val(7);  // L1 bytes per staged ctrl row (>= its aligned page, 64 B multiple)
    constexpr auto a_args = TensorAccessorArgs<8>();
    constexpr auto c_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto fo_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto ca_args = TensorAccessorArgs<fo_args.next_compile_time_args_offset()>();
    constexpr auto i3_args = TensorAccessorArgs<ca_args.next_compile_time_args_offset()>();
    constexpr auto pk_args = TensorAccessorArgs<i3_args.next_compile_time_args_offset()>();
    constexpr auto tk_args = TensorAccessorArgs<pk_args.next_compile_time_args_offset()>();
    constexpr auto fk_args = TensorAccessorArgs<tk_args.next_compile_time_args_offset()>();
    constexpr uint32_t T = U * N;

    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(1));
    const auto fo_acc = TensorAccessor(fo_args, get_common_arg_val<uint32_t>(2), 4096);
    const auto ca_acc = TensorAccessor(ca_args, get_common_arg_val<uint32_t>(3), 4096);
    const auto i3_acc = TensorAccessor(i3_args, get_common_arg_val<uint32_t>(4));
    const auto pk_acc = TensorAccessor(pk_args, get_common_arg_val<uint32_t>(5));
    const auto tk_acc = TensorAccessor(tk_args, get_common_arg_val<uint32_t>(6));
    const auto fk_acc = TensorAccessor(fk_args, get_common_arg_val<uint32_t>(7));

    cb_reserve_back(cb_id, 1);
    // L1: [a pages, SLOT each][ctrl rows, CSLOT each], force rows (1 KB), cap rows (1 KB), t / f staging (2 x U x 64
    // B), pack1 row (256 B), idx3 row (1 KB)
    const uint32_t A0 = get_write_ptr(cb_id);
    const uint32_t C0 = A0 + T * SLOT;
    const uint32_t FO = C0 + T * CSLOT;
    const uint32_t CA = FO + 1024;
    const uint32_t OUT = CA + 1024;
    const uint32_t PK = OUT + 2 * U * 64;
    const uint32_t I3 = PK + 256;

    constexpr uint32_t A_PAGES = (T + A_EPP - 1) / A_EPP;
    for (uint32_t p = 0; p < A_PAGES; ++p) {
        noc_async_read(a_acc.get_noc_addr(p), A0 + p * SLOT, a_acc.get_aligned_page_size());
    }
    for (uint32_t i = 0; i < T; ++i) {
        noc_async_read(c_acc.get_noc_addr(i), C0 + i * CSLOT, c_acc.get_aligned_page_size());
    }
    noc_async_read(fo_acc.get_noc_addr(0), FO, U * 64);  // rows 0 .. U - 1 of face 0: element (u, 0) at word 16 u
    if constexpr (HAS_CAP) {
        noc_async_read(ca_acc.get_noc_addr(0), CA, U * 64);
    }
    noc_async_read_barrier();

    auto ctrl = [&](uint32_t i, uint32_t col) -> uint32_t {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(C0 + i * CSLOT)[col];
    };
    volatile tt_l1_ptr uint32_t* fo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FO);
    volatile tt_l1_ptr uint32_t* ca = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CA);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(OUT);
    volatile tt_l1_ptr uint32_t* pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(PK);
    volatile tt_l1_ptr uint32_t* i3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(I3);
    for (uint32_t i = 0; i < T; ++i) {
        pk[i] = rm_elem(A0, SLOT, A_EPP, i);
    }
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t m = 0;
        while (m + 1 < N && rm_elem(A0, SLOT, A_EPP, u * N + m) == ctrl(u * N + m + 1, 0)) {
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
        pk[T + u] = m;
        out[16 * u] = m < N ? rm_elem(A0, SLOT, A_EPP, u * N + m) : 0;
        out[16 * (U + u)] = ctrl(u * N, 1) + m;
        for (uint32_t i = 0; i < 256; ++i) {
            i3[i] = m;
        }
        for (uint32_t q = 0; q < 4; ++q) {
            noc_async_write(I3, i3_acc.get_noc_addr(u, q * 1024), 1024);
        }
        noc_async_write(OUT + 64 * u, tk_acc.get_noc_addr(u), 4);
        noc_async_write(OUT + 64 * (U + u), fk_acc.get_noc_addr(u), 4);
        noc_async_write_barrier();  // the idx3 row buffer is refilled for the next user
    }
    noc_async_write(PK, pk_acc.get_noc_addr(0), (T + U) * 4);
    noc_async_write_barrier();
}
