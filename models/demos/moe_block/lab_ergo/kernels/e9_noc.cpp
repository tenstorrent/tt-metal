// LAB E9: NoC bandwidth between this worker core and a window of another core's L1 at a raw address (a spare
// dispatch-column core, or a worker core as the baseline). n transfers of `chunk` bytes, cycling over `span` bytes
// of the window; mode 0 writes (local L1 -> remote), 1 reads (remote -> local L1). Writes {t0, t1} (the core's wall
// clock) to page `page` of the out tensor. Modes 2 / 3 check data: 2 writes chunk k filled with the word (seed ^ k),
// 3 reads the chunks back and counts the words that differ (word 6 of the out page); seed = arg 9.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t page = get_arg_val<uint32_t>(1);
    const uint32_t tx = get_arg_val<uint32_t>(2);
    const uint32_t ty = get_arg_val<uint32_t>(3);
    const uint32_t taddr = get_arg_val<uint32_t>(4);
    const uint32_t span = get_arg_val<uint32_t>(5);
    const uint32_t chunk = get_arg_val<uint32_t>(6);
    const uint32_t n = get_arg_val<uint32_t>(7);
    const uint32_t mode = get_arg_val<uint32_t>(8);
    const uint32_t local = get_write_ptr(cb);
    const auto out = TensorAccessor(o_args, out_addr);

    if (mode >= 2) {
        const uint32_t seed = get_arg_val<uint32_t>(9);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local);
        uint32_t bad = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const uint64_t a = get_noc_addr(tx, ty, taddr + k * chunk);
            if (mode == 2) {
                for (uint32_t j = 0; j < chunk / 4; ++j) {
                    w[j] = seed ^ k;
                }
                noc_async_write(local, a, chunk);
                noc_async_write_barrier();
            } else {
                noc_async_read(a, local, chunk);
                noc_async_read_barrier();
                for (uint32_t j = 0; j < chunk / 4; ++j) {
                    bad += w[j] != (seed ^ k);
                }
            }
        }
        w[6] = bad;
        noc_async_write_page(page, out, local);
        noc_async_write_barrier();
        return;
    }

    uint32_t off = 0;
    const uint64_t t0 = get_timestamp();
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t a = get_noc_addr(tx, ty, taddr + off);
        if (mode == 0) {
            noc_async_write(local, a, chunk);
        } else {
            noc_async_read(a, local, chunk);
        }
        off += chunk;
        if (off + chunk > span) {
            off = 0;
        }
    }
    if (mode == 0) {
        noc_async_write_barrier();
    } else {
        noc_async_read_barrier();
    }
    const uint64_t t1 = get_timestamp();

    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local);
    p[0] = (uint32_t)t0;
    p[1] = (uint32_t)(t0 >> 32);
    p[2] = (uint32_t)t1;
    p[3] = (uint32_t)(t1 >> 32);
    p[4] = my_x[noc_index];
    p[5] = my_y[noc_index];
    noc_async_write_page(page, out, local);
    noc_async_write_barrier();
}
