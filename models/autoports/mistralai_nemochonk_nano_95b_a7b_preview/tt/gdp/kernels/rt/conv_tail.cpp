// GDP prefill conv-history hand-off (tt/gdp/rtcopy.py ConvTail): writes the last 3 raw rows of
// [old history (3 rows); the n_valid new rows] into conv[slot], each a 4224-wide bf16 ROW_MAJOR page.
// New rows come from proj [1, 1, T, PROJ_W] bf16 TILE (columns 0..4223); old rows from `old` [1, 3, 4224] RM
// (the slot's previous history, or zeros). Every value is a runtime arg: one program for any slot, n_valid, T.
// Common args: proj, proj tiles per row, old, conv, slot, n_valid. Per core: first column tile, column tiles.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROW_B = 4224 * 2, BF16_TILE = 2048;

void kernel_main() {
    const uint32_t proj_addr = get_common_arg_val<uint32_t>(0), pw = get_common_arg_val<uint32_t>(1);
    const uint32_t old_addr = get_common_arg_val<uint32_t>(2), conv_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t slot = get_common_arg_val<uint32_t>(4), n_valid = get_common_arg_val<uint32_t>(5);
    const uint32_t tc0 = get_arg_val<uint32_t>(0), ntc = get_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> proj{proj_addr, BF16_TILE};
    const InterleavedAddrGen<true> old{old_addr, ROW_B};
    const InterleavedAddrGen<true> conv{conv_addr, ROW_B};
    const uint32_t row_b = ntc * 64;           // this core's bytes of one row (32 columns per tile)
    const uint32_t stride = (row_b + 63) & ~63u;
    const uint32_t l1 = (get_write_ptr(0) + 63) & ~63u;  // out rows 0..2, then the 64 B read windows
    const uint32_t win = l1 + 3 * stride;
    for (uint32_t r = 0; r < 3; ++r) {
        const uint32_t out = l1 + r * stride;
        if (n_valid + r < 3) {  // row r of the combined sequence is old row n_valid + r
            noc_async_read(old.get_noc_addr(n_valid + r, tc0 * 64), out, row_b);
            continue;
        }
        const uint32_t s = n_valid + r - 3;  // proj row
        const uint32_t tr = s >> 5, rr = s & 31;
        const uint32_t f = (rr >> 4) * 2, off = f * 512 + (rr & 15) * 32;  // face-row half 0; half 1 at +512
        const uint32_t aoff = off & ~63u, sub = off & 63u;
        for (uint32_t t = 0; t < ntc; ++t) {
            const uint32_t page = tr * pw + tc0 + t;
            noc_async_read(proj.get_noc_addr(page, aoff), win + t * 128, 64);
            noc_async_read(proj.get_noc_addr(page, aoff + 512), win + t * 128 + 64, 64);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < ntc; ++t) {
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + t * 64);
            volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win + t * 128 + sub);
            volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win + t * 128 + 64 + sub);
            for (uint32_t w = 0; w < 8; ++w) {
                d[w] = a[w];
                d[8 + w] = b[w];
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < 3; ++r) {
        noc_async_write(l1 + r * stride, conv.get_noc_addr(slot * 3 + r, tc0 * 64), row_b);
    }
    noc_async_write_barrier();
}
