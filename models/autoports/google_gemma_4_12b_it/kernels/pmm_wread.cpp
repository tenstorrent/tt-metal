// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, weight reader (16 bank-adjacent cores, NCRISC, NOC0). Reader o owns a contiguous range of the
// columns of one DRAM bank (n = bank + 8 * (j0 + c)) and feeds NRECV compute cores: receiver i gets columns
// c in [i * PN, i * PN + ncols_i). Work unit (group g, receiver i): F K blocks = F * BW rows of ncols_i tiles, one
// contiguous run per row, laid out [F * BW x PN] (the compute kernel's in1 blocks, back to back) in the ring CB_STG.
// Each unit's reads carry their own transaction id, so up to MAX_IF units are in flight and none waits on another's
// requests; units are pushed in order as they land. pmm_wfwd.cpp (BRISC, NOC1) forwards them.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_STG = 6;
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t F = get_named_compile_time_arg_val("f");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t PER_BANK = get_named_compile_time_arg_val("per_bank");
constexpr uint32_t WTB = get_named_compile_time_arg_val("w_tile_bytes");
constexpr uint32_t NSTU = get_named_compile_time_arg_val("stage_units");
constexpr uint32_t MAXR = get_named_compile_time_arg_val("max_recv");
constexpr uint32_t MAX_IF = get_named_compile_time_arg_val("max_inflight");
constexpr uint32_t UT = F * BW * PN;  // tiles per unit
static_assert(BW <= 8 && MAX_IF * F <= 15, "transaction ids");

void kernel_main() {
    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    uint32_t a = 0;
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrecv = get_arg_val<uint32_t>(a++);
    uint32_t rn[MAXR];
    for (uint32_t i = 0; i < nrecv; ++i) {
        a += 2;  // receiver x, y (forwarder's)
        rn[i] = get_arg_val<uint32_t>(a++);
    }
    if (nrecv == 0) {
        return;
    }
    const uint32_t base = get_write_ptr(CB_STG);
    const uint64_t bank_base = get_noc_addr_from_bank_id<true>(bank, 0);
    uint32_t q_trid[MAX_IF];
    uint32_t q_head = 0, q_n = 0, pos = 0, next_trid = 1;
    // a unit's reads use F ids (one per K block of BW <= 8 rows: a _with_trid read stalls past 8 outstanding per id)
    auto pop_oldest = [&]() {
        for (uint32_t f = 0; f < F; ++f) {
            noc_async_read_barrier_with_trid(q_trid[q_head] + f);
        }
        cb_push_back(CB_STG, UT);
        q_head = q_head + 1 == MAX_IF ? 0 : q_head + 1;
        q_n--;
    };
    constexpr uint32_t NG = NKB / F;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
        for (uint32_t gg = 0; gg < NG; ++gg) {
            const uint32_t k0 = gg * F * BW;
            for (uint32_t i = 0; i < nrecv; ++i) {
                if (q_n == MAX_IF) {
                    pop_oldest();
                }
                cb_reserve_back(CB_STG, (q_n + 1) * UT);
                uint32_t dst = base + pos * UT * WTB;
                pos = pos + 1 == NSTU ? 0 : pos + 1;
#ifndef PMM_ABLATE_W
                noc_async_read_one_packet_set_state<true>(bank_base, rn[i] * WTB, 0);
                uint32_t src = w_addr + (k0 * PER_BANK + j0 + i * PN) * WTB;
                for (uint32_t f = 0; f < F; ++f) {
                    noc_async_read_set_trid(next_trid + f);
                    for (uint32_t r = 0; r < BW; ++r) {
                        noc_async_read_one_packet_with_state_with_trid((uint32_t)bank_base, src, dst, next_trid + f);
                        src += PER_BANK * WTB;
                        dst += PN * WTB;
                    }
                }
#endif
                const uint32_t slot = q_head + q_n < MAX_IF ? q_head + q_n : q_head + q_n - MAX_IF;
                q_trid[slot] = next_trid;
                q_n++;
                next_trid = next_trid + 2 * F > 16 ? 1 : next_trid + F;  // ids 1..15
            }
        }
    }
    while (q_n) {
        pop_oldest();
    }
    noc_async_read_barrier();
}
