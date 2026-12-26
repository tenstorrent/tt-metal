// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core i of KV head x, NCRISC (NoC1): puts the verified rows into the blocks it holds, in L1 and in DRAM; masks; then per layer the
// queries in and the partial sums out. Args: x, i, [5] tensor addresses, (x, y) of the 4 prep cores.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0), i = get_arg_val<uint32_t>(1), n = d::launch();
    d::await_inputs(n);
    uint32_t nb = 0, group[d::PIECES * d::MAXB], block[d::PIECES * d::MAXB];
    for (uint32_t g = 0; g < ROWS; ++g) {
        const int32_t j = d::is_leader(g) ? d::block_on(d::context(g), g, i) : -1;
        if (j >= 0) {
            group[nb] = g;
            block[nb++] = j;
        }
    }
    if (!nb) {
        d::take(d::T_KV, 5);
        return;
    }
    if constexpr (STAGE_B) {  // mask b: row r x token of block b: r in the group, token in [max(from, own - 2047), anchor)
        for (uint32_t b = 0; b < nb; ++b) {
            const d::Ctx c = d::context(group[b]);
            const uint32_t w = d::addrp(d::S_MASK + 4 * b), first = block[b] * d::BLOCK;
            for (uint32_t k = 0; k < 4 * d::TP16 / 4; ++k) {
                d::at(w)[k] = 0;
            }
            for (uint32_t r = group[b]; r < ROWS && d::leader(r) == group[b]; ++r) {
                const uint32_t own = c.to + r - group[b], low = own > d::WINDOW - 1 ? own - (d::WINDOW - 1) : 0;
                uint32_t lo = low > c.from ? low : c.from, hi = c.to;
                lo = lo > first ? lo - first : 0;
                hi = hi - first < d::BLOCK ? hi - first : d::BLOCK;
                for (uint32_t t = lo; t < hi; ++t) {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w + t / 32 * d::TP16 + t % 32 / 16 * d::T * 32)[16 * (r % d::T) + t % 16] = 0x3F80;
                }
            }
        }
    }
    const uint32_t kv = get_write_ptr(d::KV);
    const auto complete = [&](uint32_t l) {  // the verified rows into layer l's blocks, here and in DRAM
        d::take(d::T_KV);
        for (uint32_t b = 0; STAGE_A && b < nb; ++b) {
            const uint32_t blk = kv + d::slot(l, b) * d::KVB, p = *d::word(d::F_PAGE + b);
            const uint64_t dram = get_noc_addr_from_bank_id<true>(p % 8, get_arg_val<uint32_t>(2 + l) + p / 8 * d::KVB);
            bool waited = false;
            uint32_t touched = 0;
            for (uint32_t r = group[b]; r < ROWS && d::leader(r) == group[b]; ++r) {
                if (!d::stored(r) || static_cast<uint32_t>(d::vpos(r)) / d::BLOCK != block[b]) {
                    continue;
                }
                if (!waited) {
                    d::wait_ge(d::F_CTX + 2 * l, n);
                    d::wait_ge(d::F_CTX + 2 * l + 1, n);
                    waited = true;
                }
                const uint32_t s = d::vpos(r) % d::BLOCK, row = s % 32, jt = s / 32, rec = d::addrp(d::S_CTX) + 2 * l * 4 * d::P8B;
                for (uint32_t t = 0; t < 8; ++t) {
                    const uint32_t tile = t < 4 ? 4 * t + jt : 16 + 4 * jt + t - 4, to = blk + tile * 1088, src = rec + t * d::P8B;
                    touched |= 1u << tile;
                    for (uint32_t f = 0; f < 2; ++f) {
                        const uint32_t face = row / 16 * 2 + f;
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(to)[face * 16 + row % 16] = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src)[d::cell(r, f, 1) / 16];
                        for (uint32_t w = 0; w < 4; ++w) {
                            d::at(to + 64 + face * 256 + row % 16 * 16)[w] = d::at(src + 2 * ROWS + d::cell(r, f, 1))[w];
                        }
                    }
                }
            }
            for (uint32_t tile = 0; tile < 32; ++tile) {
                if (touched >> tile & 1) {
                    noc_async_write(blk + tile * 1088, dram + tile * 1088, 1088);
                }
            }
        }
        d::push(d::T_EV);
        if (!STAGE_B || l >= LAYERS) {
            noc_async_writes_flushed();
            d::push(d::T_FREE);
        }
    };
    complete(0);  // the later layers' while the queries of the layer before them are on their way: layer 0 must not wait for five
    d::mark(0);
    if constexpr (STAGE_B) {
        const uint32_t i5 = 5 * d::PIECES * d::TP16;
        uint32_t it = (n - 1) * LAYERS;
        for (uint32_t l = 0; l < LAYERS; ++l) {
            ++it;
            d::wait_ge(d::F_QALL, it);
            d::push(d::T_EV, 4);
            for (uint32_t o = 0; o < 4; ++o) {
                d::take(d::T_OUT);
                const uint32_t px = get_arg_val<uint32_t>(7 + 2 * o), py = get_arg_val<uint32_t>(8 + 2 * o);
                noc_async_write(d::addrp(d::S_OUT + 5 * d::PIECES * o), get_noc_addr(px, py, d::addrp(d::P_SLOT + 5 * d::PIECES * i)), i5);
                d::flag(px, py, d::F_R + i, it);
            }
            d::push(d::T_FREE);  // the compute kernel has read layer l's blocks, and flag() has seen the rows' writes leave
            d::mark(1 + l);
            if (l + 1 < 5) {
                complete(l + 1);
            }
        }
    }
    for (uint32_t l = STAGE_B ? LAYERS + 1 : 1; l < 5; ++l) {  // layers this program does not draft with
        complete(l);
    }
    noc_async_full_barrier();
}
