// Probe: write (mode W) or read (mode R) page i through port ((i / nb) % 3) of its channel addressed by PHYSICAL
// coordinates (UMD DRAM_CORES_NOC0), raw (cm=1) or mirrored into NoC1 space (cm=2: x' = 16 - x, y' = 11 - y).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint8_t PX[8] = {0, 0, 0, 0, 9, 9, 9, 9};
constexpr uint8_t PY[8][3] = {
    {0, 1, 11}, {2, 10, 3}, {9, 4, 8}, {5, 7, 6}, {0, 1, 11}, {2, 10, 3}, {9, 4, 8}, {5, 7, 6}};

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t num_pages = get_compile_time_arg_val(1);
    constexpr uint32_t cm = get_compile_time_arg_val(2);
    constexpr uint32_t is_read = get_compile_time_arg_val(3);
    constexpr auto sargs = TensorAccessorArgs<4>();
    constexpr auto dargs = TensorAccessorArgs<sargs.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(sargs, get_common_arg_val<uint32_t>(0), 64);
    const auto dst = TensorAccessor(dargs, get_common_arg_val<uint32_t>(1), 64);
    const uint32_t nb = src.contiguous_page_stride();
    const uint32_t l1 = get_write_ptr(cb);
    auto phys = [&](uint64_t a, uint32_t i) {
        const uint32_t x = (a >> NOC_ADDR_LOCAL_BITS) & NOC_NODE_ID_MASK;
        const uint32_t y = (a >> (NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS)) & NOC_NODE_ID_MASK;
        const uint32_t c = (x - 17) * 4 + (y - 12) / 3;
        const uint32_t p = (i / nb) % 3;
        uint32_t px = PX[c], py = PY[c][p];
        if (cm == 2) {
            px = 16 - px;
            py = 11 - py;
        }
        return NOC_XY_ADDR(px, py, static_cast<uint32_t>(a));
    };
    if constexpr (is_read) {
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_read(phys(src.get_noc_addr(i), i), l1 + i * 64, 64);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_write(l1 + i * 64, dst.get_noc_addr(i), 64);
        }
    } else {
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_read(src.get_noc_addr(i), l1 + i * 64, 64);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_write(l1 + i * 64, phys(dst.get_noc_addr(i), i), 64);
        }
    }
    noc_async_write_barrier();
}
