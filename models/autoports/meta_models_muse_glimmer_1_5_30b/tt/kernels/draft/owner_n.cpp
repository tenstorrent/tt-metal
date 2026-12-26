// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Owner of row r (32 rows: of r and r + 1), NCRISC (NoC1): the row's 16 best candidates (tile maxima as the head's blocks finish, then the 16 best tiles' values, then
// the four chips' lists), the selector's operands, and for each of the 16 candidates of the row before the best candidate of this one.
// A leader's row gets no draft, its candidates are not looked for. Args: r, hub 0 (x, y), walk core (x, y), next owner (x, y), codebook addresses (predecessor, successor), streams (x, y, tiles).
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/sampler/core.hpp"
void kernel_main() {
    using sampler::Best;
    using sampler::Cand;
    constexpr uint32_t TOP = 16, VOCAB_CHIP = 51200;
    const uint32_t r0 = get_arg_val<uint32_t>(0), n = d::launch(), arena = d::addr(0);
    const uint32_t hub_x = get_arg_val<uint32_t>(1), hub_y = get_arg_val<uint32_t>(2), walk_x = get_arg_val<uint32_t>(3), walk_y = get_arg_val<uint32_t>(4);
    auto sx = [](uint32_t s) { return get_arg_val<uint32_t>(9 + 3 * s); };
    auto sy = [](uint32_t s) { return get_arg_val<uint32_t>(10 + 3 * s); };
    if (r0 >= ROWS) {  // counts the launches of the programs with fewer rows
        return;
    }
    d::await_inputs(n);
    uint32_t mine[2] = {}, rows = 0;
    for (uint32_t r = r0; r < r0 + (d::TWO ? 2 : 1); ++r) {
        if (!d::is_leader(r)) {
            mine[rows++] = r;
        } else {
            d::flag(hub_x, hub_y, d::F_LIST + r, n);
        }
    }

    Best best[2] = {Best(TOP), Best(TOP)};  // of the tiles, by their maximum; id = stream << 8 | tile
    uint32_t seen[d::STREAMS] = {}, left = d::STREAMS;
    while (left) {
        invalidate_l1_cache();
        for (uint32_t s = 0; s < d::STREAMS; ++s) {
            const uint32_t blocks = s < 24 ? 8 : 4;
            if (seen[s] == blocks) {
                continue;
            }
            const uint32_t have = *d::word(d::F_MX + s) - (n - 1) * blocks, valid = get_arg_val<uint32_t>(11 + 3 * s);
            if (static_cast<int32_t>(have) <= static_cast<int32_t>(seen[s])) {
                continue;
            }
            for (uint32_t q = 0; q < rows; ++q) {
                for (uint32_t c = seen[s]; c < have; ++c) {
                    volatile tt_l1_ptr int32_t* m = reinterpret_cast<volatile tt_l1_ptr int32_t*>(arena + d::own(mine[q]) + d::OWN_MX + (c * d::STREAMS + s) * 64);
                    for (uint32_t i = 0; i < 8 && 8 * c + i < valid; ++i) {
                        const int32_t k = sampler::key_of(m[2 * i]);
                        if (k > best[q].floor()) {
                            best[q].add({k, s << 8 | (8 * c + i)});
                        }
                    }
                }
            }
            seen[s] = have;
            left -= have == blocks;
        }
    }
    d::mark(0);
    for (uint32_t q = 0; q < rows; ++q) {
        const uint32_t r = mine[q], base = arena + d::own(r), val = base + d::OWN_VAL, logits = d::addr(d::LOGITS);
        Best& b = best[q];
        b.sort();
        for (uint32_t j = 0; j < TOP; ++j) {
            const uint32_t s = b.h[j].id >> 8, at = logits + (b.h[j].id & 255) * d::TB32;
            noc_async_read(get_noc_addr(sx(s), sy(s), at + d::cell(r, 0, 4)), val + 128 * j, 64);
            noc_async_read(get_noc_addr(sx(s), sy(s), at + d::cell(r, 1, 4)), val + 128 * j + 64, 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        Best top(TOP);
        for (uint32_t j = 0; j < TOP && b.h[j].key >= top.floor(); ++j) {  // from the best tile down, until none can still enter
            const uint32_t s = b.h[j].id >> 8, first = CHIP * VOCAB_CHIP + 32 * ((s < 24 ? 64 * s : 1536 + 32 * (s - 24)) + (b.h[j].id & 255));
            volatile tt_l1_ptr int32_t* v = reinterpret_cast<volatile tt_l1_ptr int32_t*>(val + 128 * j);
            for (uint32_t i = 0; i < 32; ++i) {
                const int32_t k = sampler::key_of(v[i]);
                if (k >= top.floor()) {
                    top.add({k, first + i});
                }
            }
        }
        top.sort();
        const uint32_t list = base + d::OWN_LIST;
        for (uint32_t j = 0; j < TOP; ++j) {
            d::at(list)[2 * j] = top.h[j].key;
            d::at(list)[2 * j + 1] = top.h[j].id;
        }
        noc_async_write(list, get_noc_addr(hub_x, hub_y, arena + (CHIP * ROWS + r) * d::LIST_B), d::LIST_B);
        d::flag(hub_x, hub_y, d::F_LIST + r, n);
    }
    d::mark(1);
    d::wait_ge(d::F_LIST, n);
    d::mark(2);

    int32_t unary[2][TOP];
    for (uint32_t q = 0; q < rows; ++q) {
        const uint32_t r = mine[q], base = arena + d::own(r), out = base + d::OWN_OUT;
        uint32_t at[4] = {};
        for (uint32_t j = 0; j < TOP; ++j) {
            Cand b{sampler::LOWEST, 0};
            uint32_t from = 0;
            for (uint32_t c = 0; c < 4; ++c) {
                if (at[c] < TOP) {
                    volatile tt_l1_ptr uint32_t* e = d::at(base + d::OWN_LISTS + c * d::LIST_B + 8 * at[c]);
                    const Cand k{static_cast<int32_t>(e[0]), e[1]};
                    if (sampler::worse(b, k)) {
                        b = k;
                        from = c;
                    }
                }
            }
            ++at[from];
            unary[q][j] = sampler::key_of(b.key);
            d::at(out)[j] = b.id;
        }
        if (r + 1 < ROWS && !d::is_leader(r + 1)) {
            const bool here = d::TWO && r % 2 == 0;  // the next row is mine too
            const uint32_t x = here ? my_x[noc_index] : get_arg_val<uint32_t>(5), y = here ? my_y[noc_index] : get_arg_val<uint32_t>(6);
            noc_async_write(out, get_noc_addr(x, y, arena + d::own(r + 1) + d::OWN_PREV), 64);
            d::flag(x, y, d::F_LIST + 1 + (d::TWO ? (r + 1) % 2 : 0), n);
        }
    }
    const auto pred = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(7), 512);
    const auto succ = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(8), 512);
    for (uint32_t q = 0; q < rows; ++q) {
        const uint32_t r = mine[q], base = arena + d::own(r), out = base + d::OWN_OUT;
        const uint32_t rows = base + d::OWN_ROWS, t = base + d::OWN_T, u = base + d::OWN_U;
        for (uint32_t j = 0; j < TOP; ++j) {
            noc_async_read(succ.get_noc_addr(d::at(out)[j]), rows + 512 * (16 + j), 512);
            d::at(u + 1024)[j] = unary[q][j];
        }
        const bool first = d::leader(r) == r - 1;  // the token before the first draft is the anchor
        if (!first) {
            d::wait_ge(d::F_LIST + 1 + (d::TWO ? r % 2 : 0), n);
        }
        for (uint32_t j = 0; j < TOP; ++j) {
            noc_async_read(pred.get_noc_addr(first ? d::token_of(r - 1) : d::at(base + d::OWN_PREV)[j]), rows + 512 * j, 512);
        }
        noc_async_read_barrier();
        noc_async_read_one_packet_set_state(get_noc_addr(0), 32);
        for (uint32_t k = 0; k < 32; ++k) {
            for (uint32_t i = 0; i < 16; ++i) {
                noc_async_read_one_packet_with_state(rows + 512 * k + 32 * i, t + i / 2 * 2048 + (k / 16 * 2 + i % 2) * 512 + 32 * (k % 16));
            }
        }
        for (uint32_t i = 0; i < 8; ++i) {
            d::wait_ge(d::F_GP + i, n);
        }
        noc_async_read_barrier();
        d::mark(3);
        d::push(d::T_EV);
        d::take(d::T_OUT);
        invalidate_l1_cache();
        for (uint32_t a = 0; a < TOP; ++a) {
            volatile tt_l1_ptr int32_t* s = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base + d::OWN_S + 1024 + 64 * a);
            int32_t m = sampler::LOWEST;
            uint32_t b = 0;
            for (uint32_t j = 0; j < TOP; ++j) {
                const int32_t k = sampler::key_of(s[j]);
                if (k > m) {
                    m = k;
                    b = j;
                }
            }
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(out + 64)[a] = b;
        }
        noc_async_write(out, get_noc_addr(walk_x, walk_y, arena + 80 * r), 80);
        d::flag(walk_x, walk_y, d::F_NEXT + r, n);
    }
    noc_async_full_barrier();
    d::mark(4);
}
