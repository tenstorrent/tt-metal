// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// nan_scan_two_riscs micro-benchmark (one core, BRISC or NCRISC): cycles of RISC loads from L1 and of the
// bfp8 NaN scan on 5 real c29s tiles, with the L1 data cache off / on. Results (uint32 cycles) go to the
// output tensor's page 0.
//   compile args: tile window CB, scratch CB, n_tiles, then the input / output TensorAccessorArgs.

#include "api/dataflow/dataflow_api.h"
#include "../cand/kernels/g6_to_layout_block_walk.hpp"
#include "../cand/kernels/g6_to_layout_bfp8_nan_marks.hpp"

using namespace g6_to_layout;

namespace {
FORCE_INLINE uint32_t now() { return reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); }

FORCE_INLINE void cache_on() { asm volatile("li t1, 0x8\n csrrc zero, 0x7c0, t1\n fence\n" ::: "t1", "memory"); }
FORCE_INLINE void cache_off() {
    asm volatile("fence\n li t1, 0x8\n csrrs zero, 0x7c0, t1\n fence\n" ::: "t1", "memory");
}

__attribute__((noinline)) uint32_t load_chain(uint32_t addr, uint32_t n) {
    // dependent loads would add the latency; independent loads in groups of 4 show issue overlap.
    auto p = reinterpret_cast<const tt_l1_ptr uint32_t*>(addr);
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n; i += 4) {
        acc ^= p[i] + p[i + 1] + p[i + 2] + p[i + 3];
    }
    return acc;
}

__attribute__((noinline)) uint32_t load_dep(uint32_t addr, uint32_t n) {
    // pointer chase: word i holds the address of the next word.
    uint32_t a = addr;
    for (uint32_t i = 0; i < n; ++i) {
        a = *reinterpret_cast<const tt_l1_ptr uint32_t*>(a);
    }
    return a;
}

uint32_t local_list[BRISC_NAN_LIST_CAP];
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(Geometry::next_ct_arg + 2);
    constexpr auto in_args = TensorAccessorArgs<Geometry::next_ct_arg + 3>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_tile = get_arg_val<uint32_t>(2);
    const auto in = TensorAccessor(in_args, in_addr, BFP8_TILE_BYTES);
    const auto out = TensorAccessor(out_args, out_addr, 1024);

    const uint32_t tiles = get_write_ptr(cb_tiles);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        noc_async_read(in.get_noc_addr(first_tile + t), tiles + t * BFP8_TILE_BYTES, BFP8_TILE_BYTES);
    }
    noc_async_read_barrier();

    const uint32_t res = get_write_ptr(cb_scratch);
    auto r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res);
    // pointer-chase chain in the scratch page after the results (word k -> word k + 4: 16 B stride).
    const uint32_t chain = res + 256;
    for (uint32_t k = 0; k < 64; ++k) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chain)[4 * k] = chain + 16 * ((k + 1) % 64);
    }
    l1_fence();

    uint32_t sink = 0;
    uint32_t t0;
    uint32_t i = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            cache_on();
        }
        t0 = now();
        sink ^= load_chain(tiles, 256);
        r[i++] = now() - t0;  // 256 independent loads (groups of 4)
        t0 = now();
        sink ^= load_dep(chain, 256);
        r[i++] = now() - t0;  // 256 dependent loads
        t0 = now();
        {
            LocalNanList list{local_list};
            scan_tile_row_nans(tiles, 0, n_tiles, list);
            sink ^= list.count;
            r[i++] = now() - t0;  // scan of n_tiles tiles
            r[i++] = list.count;
        }
        t0 = now();
        {
            volatile tt_l1_ptr uint32_t* entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res + 2048);
            NanList list{entries, 200};
            scan_tile_row_nans(tiles, 0, n_tiles, list);
            r[i++] = now() - t0;  // scan into an L1 list
        }
        // exponent-only pass (the fast test on every word, no group work)
        t0 = now();
        {
            uint32_t acc = 0;
            for (uint32_t j = 0; j < n_tiles; ++j) {
                auto e = reinterpret_cast<const tt_l1_ptr uint32_t*>(tiles + j * BFP8_TILE_BYTES);
                for (uint32_t w = 0; w < 16; ++w) {
                    const uint32_t x = e[w];
                    acc |= ((x & 0x7F7F7F7Fu) + 0x01010101u) & x & 0x80808080u;
                }
            }
            sink ^= acc;
            r[i++] = now() - t0;
        }
        if (pass == 1) {
            cache_off();
        }
    }
    r[i++] = sink;
    l1_fence();
    noc_async_write(res, out.get_noc_addr(0), 1024);
    noc_async_write_barrier();
}
