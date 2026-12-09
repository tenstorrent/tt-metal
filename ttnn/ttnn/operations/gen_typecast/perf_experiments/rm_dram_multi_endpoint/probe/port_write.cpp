// Probe: write page i of an interleaved DRAM buffer through port ((i / nb) % 3) of its bank (translated y re-route),
// payload = [magic, i, acc_x, acc_y, new_x, new_y, noc_index, 0...]. mode 0 = accessor's own address (control).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../kernels/gen_dram_endpoint.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t num_pages = get_compile_time_arg_val(1);
    constexpr uint32_t reroute = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
    const uint32_t addr = get_common_arg_val<uint32_t>(0);
    const auto acc = TensorAccessor(args, addr, 64);
    const uint32_t nb = acc.contiguous_page_stride();
    const uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < num_pages; ++i) {
        const uint64_t a = acc.get_noc_addr(i);
        gen_ep::Selector<3> ep;
        const uint32_t port = (i / nb) % 3;
        ep.tbl = port * 0x5555u;
        const uint64_t b = reroute ? ep.apply(a) : a;
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + i * 64);
        p[0] = 0xC0FFEE00u;
        p[1] = i;
        p[2] = (a >> NOC_ADDR_LOCAL_BITS) & NOC_NODE_ID_MASK;
        p[3] = (a >> (NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS)) & NOC_NODE_ID_MASK;
        p[4] = (b >> NOC_ADDR_LOCAL_BITS) & NOC_NODE_ID_MASK;
        p[5] = (b >> (NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS)) & NOC_NODE_ID_MASK;
        p[6] = noc_index;
        p[7] = static_cast<uint32_t>(a);
        for (uint32_t k = 8; k < 16; ++k) {
            p[k] = 0;
        }
        noc_async_write(l1 + i * 64, b, 64);
    }
    noc_async_write_barrier();
}
