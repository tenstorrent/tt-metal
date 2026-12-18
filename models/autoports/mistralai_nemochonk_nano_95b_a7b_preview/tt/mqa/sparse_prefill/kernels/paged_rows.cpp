// SPDX-License-Identifier: Apache-2.0
// Shape-stable page moves for the MQA prefill (stable.py): every position-dependent quantity is a runtime argument,
// the core set and batch size are fixed, so one program serves any start position (no recompiles per prompt).
//
// MODE 0 (fill):   contiguous page j < count -> cache page of logical page (logical_start + j), own chip's pages only
//                  (sequence-sharded caches: logical page lu: sub = lu / S, chip = sub % ND, physical page
//                  pt[sub / ND] * S + lu % S)
// MODE 1 (gather): chip-local page j < count (block-major, S pages per block: block b = b0 + j / S, page j % S) <-
//                  cache page pt[b] * S + j % S if its first position is < valid, else zeros (positions no token holds:
//                  stale cache memory could be NaN, and a masked key's NaN still poisons P V)
// MODE 2 (shift):  dst page r < count <- src page r - dlo + slo if dlo <= r < dlo + n, else zeros
// named CT args: MODE, page_bytes, S, ND, PPOS (1: page j % S of a 32-position sub-block is row j % S (K|V rows);
//                0: every page covers the whole sub-block (indexer key tiles)), batch, cb_scratch,
//                cb_pt
// common RT args: src, dst, pt, pt_bytes, count, logical_start | valid | dlo, b0 | slo, n, chip, ncores
// per-core RT args: core index k (pages k * per .. of count)
#include "../../../fused/kernels/fused_common.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t MODE = get_named_compile_time_arg_val("MODE");
    constexpr uint32_t page_bytes = get_named_compile_time_arg_val("page_bytes");
    constexpr uint32_t S = get_named_compile_time_arg_val("S");
    constexpr uint32_t ND = get_named_compile_time_arg_val("ND");
    constexpr uint32_t PPOS = get_named_compile_time_arg_val("PPOS");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
    constexpr uint32_t cb_pt = get_named_compile_time_arg_val("cb_pt");
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pt_bytes = get_common_arg_val<uint32_t>(3);
    const uint32_t count = get_common_arg_val<uint32_t>(4);
    const uint32_t x0 = get_common_arg_val<uint32_t>(5);  // logical_start | valid | dlo
    const uint32_t x1 = get_common_arg_val<uint32_t>(6);  // slo
    const uint32_t x2 = get_common_arg_val<uint32_t>(7);  // n
    const uint32_t chip = get_common_arg_val<uint32_t>(8);
    const uint32_t ncores = get_common_arg_val<uint32_t>(9);
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t per = (count + ncores - 1) / ncores;
    const uint32_t first = k * per < count ? k * per : count;
    const uint32_t last = first + per < count ? first + per : count;
    if (first >= last) {
        return;
    }
    volatile tt_l1_ptr uint32_t* pt = nullptr;
    if constexpr (MODE != 2) {
        const InterleavedAddrGen<true> pt_gen{.bank_base_address = pt_addr, .page_size = pt_bytes};
        const uint32_t pt_l1 = get_write_ptr(cb_pt);
        noc_async_read(pt_gen.get_noc_addr(0), pt_l1, pt_bytes);
        noc_async_read_barrier();
        pt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt_l1);
    }
    const InterleavedAddrGen<true> src_gen{.bank_base_address = src_addr, .page_size = page_bytes};
    const InterleavedAddrGen<true> dst_gen{.bank_base_address = dst_addr, .page_size = page_bytes};
    const uint32_t buf = get_write_ptr(cb_scratch);
    const uint32_t zero = buf + batch * page_bytes;  // one zero page
    if constexpr (MODE != 0) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
        for (uint32_t i = 0; i < page_bytes / 4; ++i) {
            z[i] = 0;
        }
    }
    uint32_t srcp[batch], dstp[batch];
    bool zp[batch];
    uint32_t n = 0;
    auto flush = [&]() {
        for (uint32_t q = 0; q < n; ++q) {
            if (!zp[q]) {
                noc_async_read(src_gen.get_noc_addr(srcp[q]), buf + q * page_bytes, page_bytes);
            }
        }
        noc_async_read_barrier();
        for (uint32_t q = 0; q < n; ++q) {
            noc_async_write(zp[q] ? zero : buf + q * page_bytes, dst_gen.get_noc_addr(dstp[q]), page_bytes);
        }
        noc_async_write_barrier();
        n = 0;
    };
    for (uint32_t j = first; j < last; ++j) {
        if constexpr (MODE == 0) {
            const uint32_t lu = x0 + j;
            const uint32_t sub = lu / S;
            if (ND > 1 && sub % ND != chip) {
                continue;
            }
            srcp[n] = j;
            dstp[n] = pt[sub / ND] * S + lu % S;
            zp[n] = false;
        } else if constexpr (MODE == 1) {
            const uint32_t blk = j / S + x1;  // x1: first block
            const uint32_t pos = (blk * ND + chip) * 32 + (j % S) * PPOS;
            srcp[n] = pt[blk] * S + j % S;
            dstp[n] = j;
            zp[n] = pos >= x0;
        } else {
            const bool in = j >= x0 && j < x0 + x2;
            srcp[n] = in ? j - x0 + x1 : 0;
            dstp[n] = j;
            zp[n] = !in;
        }
        if (++n == batch) {
            flush();
        }
    }
    if (n) {
        flush();
    }
#endif
}
