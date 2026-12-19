// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v epilogue, writer (see pf_qkv_common.hpp): each unit's HDT output tiles to [1, heads, M, hd].
#include "api/dataflow/dataflow_api.h"
#include "pf_qkv_common.hpp"

using namespace pfq;

constexpr uint32_t HDT = get_named_compile_time_arg_val("hdt");
constexpr uint32_t NQ = get_named_compile_time_arg_val("nq");
constexpr uint32_t NKV = get_named_compile_time_arg_val("nkv");
constexpr uint32_t QO_TB = get_named_compile_time_arg_val("qo_tb");
constexpr uint32_t KO_TB = get_named_compile_time_arg_val("ko_tb");
constexpr uint32_t S = NQ + 2 * NKV;

void kernel_main() {
    const uint32_t qo_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ko_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t vo_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t Mt = get_common_arg_val<uint32_t>(3);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> qo{.bank_base_address = qo_addr, .page_size = QO_TB};
    const InterleavedAddrGen<true> ko{.bank_base_address = ko_addr, .page_size = KO_TB};
    const InterleavedAddrGen<true> vo{.bank_base_address = vo_addr, .page_size = KO_TB};
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t r = u / S;
        const Slot sl = slot_of<NQ, NKV>(u % S);
        const uint32_t base = (sl.head * Mt + r) * HDT;
        const uint32_t tb = sl.kind == 0 ? QO_TB : KO_TB;
        cb_wait_front(CB_OUT, HDT);
        const uint32_t l1 = get_read_ptr(CB_OUT);
        for (uint32_t t = 0; t < HDT; ++t) {
            const uint64_t a = sl.kind == 0   ? qo.get_noc_addr(base + t)
                               : sl.kind == 1 ? ko.get_noc_addr(base + t)
                                              : vo.get_noc_addr(base + t);
            noc_async_write(l1 + t * tb, a, tb);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, HDT);
    }
}
