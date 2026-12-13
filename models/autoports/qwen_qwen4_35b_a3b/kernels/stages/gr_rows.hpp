// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// gr_rows (tt/mk/gr_rows_stage.py GrRows; M4c): the GR stream r <-> [B, 8192] fp32 rows in DRAM, one program instead of
// the ~7 ttnn ops of MtpFuseDev.rows / .write (sharded_to_interleaved, typecast, to_layout, ttnn.embedding gather ...).
//
// r: [R, 32] fp32 tiles, height-sharded over the NG stream cores (RPC rows each, ROW_MAJOR shard order). Its image read
// row-major as 16-element runs: run k = image row k / 2, columns 16 (k % 2) ..; on its core (local row rho, half h):
// tile rho / 32, face 2 ((rho % 32) / 16) + h, face row rho % 16 (64 B). idx[k] (MtpFuseDev.isc / isc_chain): the
// batch-row run m = row 512 + c16 that run k holds (row-major [B, 8192] in 16-column runs), or PAD (= B 512) for a
// layout padding run. Rows tensor [1, 1, B, 8192] fp32 tile: run m = tile c16 / 2, face 2 (row / 16) + c16 % 2, face
// row row % 16.
// MODE 0 (gather): rows[idx[k]] <- r run k (padding runs skipped). MODE 1 (scatter): r run k <- rows[idx[k]], zeros
// for padding runs. Every stream core moves its own runs (local L1 <-> DRAM, 64 B each).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC)
// C: RPC (r rows per core), NSC (idx entries), PAD, MODE, SCR (scratch CB). CT: accessor args of rows, idx.
// RT: s (the core's shard index), r address, rows address, idx address
template <class C>
FORCE_INLINE void gr_rows() {
    constexpr auto a0 = TensorAccessorArgs<C::CT>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t r = get_arg_val<uint32_t>(C::RT + 1);
    const auto rows = TensorAccessor(a0, get_arg_val<uint32_t>(C::RT + 2), 4096);
    const auto idx = TensorAccessor(a1, get_arg_val<uint32_t>(C::RT + 3), 4 * C::NSC);
    constexpr uint32_t NK = 2 * C::RPC;  // this core's runs
    const uint32_t bI = (get_write_ptr(C::SCR) + 63) & ~63u;
    noc_async_read(idx.get_noc_addr(0, 4 * NK * s), bI, 4 * NK);
    noc_async_read_barrier();
    const volatile uint32_t* ix = reinterpret_cast<const volatile uint32_t*>(bI);
    for (uint32_t kl = 0; kl < NK; ++kl) {
        const uint32_t rho = kl >> 1, h = kl & 1;
        const uint32_t la = r + (rho >> 5) * 4096 + ((((rho & 31) >> 4) << 1) + h) * 1024 + (rho & 15) * 64;
        const uint32_t m = ix[kl];
        if (m >= C::PAD) {
            if constexpr (C::MODE == 1) {
                volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(la);
                for (uint32_t i = 0; i < 16; ++i) {
                    z[i] = 0;
                }
            }
            continue;
        }
        const uint32_t row = m >> 9, c16 = m & 511;
        const uint64_t da =
            rows.get_noc_addr(c16 >> 1, ((((row & 31) >> 4) << 1) + (c16 & 1)) * 1024 + (row & 15) * 64);
        if constexpr (C::MODE == 0) {
            noc_async_write(la, da, 64);
        } else {
            noc_async_read(da, la, 64);
        }
    }
    if constexpr (C::MODE == 0) {
        noc_async_write_barrier();
    } else {
        noc_async_read_barrier();
    }
}
#endif
