// Probe: read page i of `src` through port ((i / nb) % 3) of its bank (re-route when reroute=1), then write it
// to page i of `dst` through the accessor's own port. Host checks dst == src.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../kernels/gen_dram_endpoint.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t num_pages = get_compile_time_arg_val(1);
    constexpr uint32_t reroute = get_compile_time_arg_val(2);
    constexpr auto sargs = TensorAccessorArgs<3>();
    constexpr auto dargs = TensorAccessorArgs<sargs.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(sargs, get_common_arg_val<uint32_t>(0), 64);
    const auto dst = TensorAccessor(dargs, get_common_arg_val<uint32_t>(1), 64);
    const uint32_t nb = src.contiguous_page_stride();
    const uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < num_pages; ++i) {
        const uint64_t a = src.get_noc_addr(i);
        gen_ep::Selector<3> ep;
        ep.tbl = ((i / nb) % 3) * 0x5555u;
        noc_async_read(reroute ? ep.apply(a) : a, l1 + i * 64, 64);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < num_pages; ++i) {
        noc_async_write(l1 + i * 64, dst.get_noc_addr(i), 64);
    }
    noc_async_write_barrier();
}
