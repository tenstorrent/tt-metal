// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine, row-major slabs (pf_combr.hpp): data movement. -DPFC_READER: slab rows + shared tiles; else
// writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_combr.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfcr;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t pb, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * pb);
}
}  // namespace

void kernel_main() {
    const uint32_t ys = pfca::arg(0);
    const uint32_t ysh = pfca::arg(1);
    const uint32_t out = pfca::arg(2);
    const uint32_t spt = pfca::arg(3);
    const uint32_t u0 = pfca::u0(4);
    const uint32_t nu = pfca::n(4);
    for (uint32_t u = u0; u < u0 + nu; u++) {
        const uint32_t i = u / (NT / CG), n0 = (u % (NT / CG)) * CG;
#if defined(PFC_READER)
        for (uint32_t k = 0; k < K; k++) {
            cb_reserve_back(CB_RM, CG);
            const uint32_t l = get_write_ptr(CB_RM);
            const uint32_t row0 = k * spt * 32 + 32 * i;
            for (uint32_t r = 0; r < 32; r++) {
                noc_async_read(page(ys, ROWB, row0 + r) + n0 * 64, l + r * CG * 64, CG * 64);
            }
            noc_async_read_barrier();
            cb_push_back(CB_RM, CG);
        }
#if defined(PFC_SHG)
        cb_reserve_back(CB_SH, 1);  // the gate tile of row tile i
        noc_async_read(page(ysh, TB, i), get_write_ptr(CB_SH), TB);
        noc_async_read_barrier();
        cb_push_back(CB_SH, 1);
#else
        for (uint32_t n = n0; n < n0 + CG; n++) {
            cb_reserve_back(CB_SH, 1);
            noc_async_read(page(ysh, TB, i * NT + n), get_write_ptr(CB_SH), TB);
            noc_async_read_barrier();
            cb_push_back(CB_SH, 1);
        }
#endif
#else
        for (uint32_t n = n0; n < n0 + CG; n++) {
            cb_wait_front(CB_O, 1);
            noc_async_write(get_read_ptr(CB_O), page(out, TB, i * NT + n), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_O, 1);
        }
#endif
    }
#if !defined(PFC_READER)
    // output tiles z0 .. z0 + nz - 1 (row tiles past the planned tokens) as zeros, from one zeroed page of CB 4
#if defined(PF_CARGS)
    const uint32_t zc = pfca::arg(5), zt = pfca::arg(7), zi = pfca::core_index();
    const uint32_t z0 = pfca::arg(6) + (zi < zc ? zi * zt / zc : zt);
    const uint32_t nz = zi < zc ? (zi + 1) * zt / zc - zi * zt / zc : 0;
#else
    const uint32_t z0 = get_arg_val<uint32_t>(6);
    const uint32_t nz = get_arg_val<uint32_t>(7);
#endif
    if (nz) {
        const uint32_t zp = get_write_ptr(4);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zp);
        for (uint32_t w = 0; w < TB / 4; w++) {
            z[w] = 0;
        }
        for (uint32_t q = z0; q < z0 + nz; q++) {
            noc_async_write(zp, page(out, TB, q), TB);
        }
    }
    noc_async_write_barrier();
#endif
}
