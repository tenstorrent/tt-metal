// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v epilogue, reader (see pf_qkv_common.hpp). Per unit: cos/sin of the unit's row when a q/k unit starts
// a new row, then the unit's HDT source tiles.
#include "api/dataflow/dataflow_api.h"
#include "pf_qkv_common.hpp"

using namespace pfq;

constexpr uint32_t HDT = get_named_compile_time_arg_val("hdt");
constexpr uint32_t NQ = get_named_compile_time_arg_val("nq");
constexpr uint32_t NKV = get_named_compile_time_arg_val("nkv");
constexpr uint32_t X_TB = get_named_compile_time_arg_val("x_tb");
constexpr uint32_t CS_TB = get_named_compile_time_arg_val("cs_tb");
constexpr uint32_t S = NQ + 2 * NKV;

void kernel_main() {
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t gq_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t gk_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t cos_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t sin_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);

    cb_reserve_back(CB_ONES, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_ONES));
        for (uint32_t i = 0; i < BTB / 4; ++i) {
            p[i] = 0x3F803F80u;  // two bf16 ones
        }
    }
    cb_push_back(CB_ONES, 1);

    const InterleavedAddrGen<true> gqg{.bank_base_address = gq_addr, .page_size = BTB};
    const InterleavedAddrGen<true> gkg{.bank_base_address = gk_addr, .page_size = BTB};
    cb_reserve_back(CB_GQ, HDT);
    cb_reserve_back(CB_GK, HDT);
    for (uint32_t t = 0; t < HDT; ++t) {
        noc_async_read(gqg.get_noc_addr(t), get_write_ptr(CB_GQ) + t * BTB, BTB);
        noc_async_read(gkg.get_noc_addr(t), get_write_ptr(CB_GK) + t * BTB, BTB);
    }
    noc_async_read_barrier();
    cb_push_back(CB_GQ, HDT);
    cb_push_back(CB_GK, HDT);

    const InterleavedAddrGen<true> qg{.bank_base_address = q_addr, .page_size = X_TB};
    const InterleavedAddrGen<true> kg{.bank_base_address = k_addr, .page_size = X_TB};
    const InterleavedAddrGen<true> vg{.bank_base_address = v_addr, .page_size = X_TB};
    const InterleavedAddrGen<true> cg{.bank_base_address = cos_addr, .page_size = CS_TB};
    const InterleavedAddrGen<true> sg{.bank_base_address = sin_addr, .page_size = CS_TB};
    uint32_t cur_row = 0xFFFFFFFFu;
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t r = u / S;
        const Slot sl = slot_of<NQ, NKV>(u % S);
        if (sl.kind != 2 && r != cur_row) {
            cb_reserve_back(CB_COS, HDT);
            cb_reserve_back(CB_SIN, HDT);
            for (uint32_t t = 0; t < HDT; ++t) {
                noc_async_read(cg.get_noc_addr(r * HDT + t), get_write_ptr(CB_COS) + t * CS_TB, CS_TB);
                noc_async_read(sg.get_noc_addr(r * HDT + t), get_write_ptr(CB_SIN) + t * CS_TB, CS_TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_COS, HDT);
            cb_push_back(CB_SIN, HDT);
            cur_row = r;
        }
        const uint32_t w = (sl.kind == 0 ? NQ : NKV) * HDT;
        const uint32_t base = r * w + sl.head * HDT;
        cb_reserve_back(CB_X, HDT);
        const uint32_t l1 = get_write_ptr(CB_X);
        for (uint32_t t = 0; t < HDT; ++t) {
            const uint64_t a = sl.kind == 0   ? qg.get_noc_addr(base + t)
                               : sl.kind == 1 ? kg.get_noc_addr(base + t)
                                              : vg.get_noc_addr(base + t);
            noc_async_read(a, l1 + t * X_TB, X_TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_X, HDT);
    }
}
