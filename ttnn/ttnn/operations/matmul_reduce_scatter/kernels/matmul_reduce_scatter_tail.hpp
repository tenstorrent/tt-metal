// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — output tail: one RISC's rows of the final block (the last step's cb_send block, at L1
// address rd, row stride n_c) written into the output as they are packed. Shared by the matmul writer (BRISC, NoC1,
// after the weight feed and the step bookkeeping) and the matmul reader (NCRISC, NoC0, after the activation feed): the
// reader writes the block rows set in nc_rows (a bit mask, host `_nc_rows`), the writer the others, so the 9.2 MB the
// 110 cores write at the end leave over both NoCs. The compute packs the last block in two parts (rows [0, tail_h)
// first, while rows [tail_h, m_c) still run the trailing K-windows), so a part-1 row is written during part 2's
// matmul; a row is written as soon as its own tiles are in cb_send: avail(n) blocks until the block's first n tiles are.
// Per row: wc main tiles to output pages (m0 + i) out_nt + col0 + j, then the strip tile (rows er0 .. er0+erh-1, block
// column wc) to output column ecol. Raw NoC writes: no kernel_lib helper streams a CB block that another RISC pops.
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#if defined(MRS_STAGE_ZONES)
#define MRS_TAIL_CLK() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define MRS_TAIL_TIMED(acc, stmt)                \
    {                                            \
        const uint32_t mrs_t0_ = MRS_TAIL_CLK(); \
        stmt;                                    \
        acc += MRS_TAIL_CLK() - mrs_t0_;         \
    }
#else
#define MRS_TAIL_TIMED(acc, stmt) stmt
#endif

struct TailGeo {
    uint32_t m0, mr, wc, col0, out_nt, er0, erh, ecol, nc_rows;
};

// The first block row this RISC writes (mr if none).
inline uint32_t tail_first_row(const TailGeo& g, bool on_ncrisc) {
    for (uint32_t i = 0; i < g.mr; ++i) {
        if ((((g.nc_rows >> i) & 1) != 0) == on_ncrisc) {
            return i;
        }
    }
    return g.mr;
}

template <uint32_t n_c, typename Accessor, typename Avail>
FORCE_INLINE void tail_write(
    const Accessor& out,
    uint32_t rd,
    uint32_t tile_bytes,
    const TailGeo& g,
    bool on_ncrisc,
    Avail avail,
    uint32_t& wait_cyc,
    uint32_t& iss_cyc) {
    for (uint32_t i = 0; i < g.mr; ++i) {
        if ((((g.nc_rows >> i) & 1) != 0) != on_ncrisc) {
            continue;
        }
        MRS_TAIL_TIMED(wait_cyc, avail((i + 1) * n_c));
        MRS_TAIL_TIMED(iss_cyc, {
            const uint32_t page = (g.m0 + i) * g.out_nt + g.col0;
#ifndef MRS_ABL_OUT
            for (uint32_t j = 0; j < g.wc; ++j) {
                noc_async_write(rd + (i * n_c + j) * tile_bytes, out.get_noc_addr(page + j), tile_bytes);
            }
            if (i >= g.er0 && i < g.er0 + g.erh) {
                noc_async_write(
                    rd + (i * n_c + g.wc) * tile_bytes, out.get_noc_addr((g.m0 + i) * g.out_nt + g.ecol), tile_bytes);
            }
#endif
        });
    }
}
