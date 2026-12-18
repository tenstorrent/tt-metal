// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef INK_PACK_PROMPTS
#include "../wide/segments.hpp"
#endif
#ifdef COMPILE_FOR_TRISC
#include "../kernels/residual.hpp"
#endif

namespace ink::wide {
struct Window {
    float taps[4][32];
    float prior[3][32];
    uint32_t pages[48];
    uint32_t control[16];
};
struct Result {
    float raw[32][32];
    float sum[32][32];
};
static_assert(sizeof(Window) <= 4096 && sizeof(Result) == 8192);

#ifdef COMPILE_FOR_TRISC
inline void convolve(uint32_t block) {
#ifdef INK_SUM_VECTOR
    DataflowBuffer tile(16), other(2);
    other.wait_front(1);
    [[maybe_unused]] const auto second = other.get_tile_address(0);
#else
    DataflowBuffer tile(17);
#endif
    DataflowBuffer inputs(19), meta(20), result(21);
    tile.wait_front(1);
    inputs.wait_front(1);
    if (block == 0) {
        meta.wait_front(1);
    }
    result.reserve_back(2);
    [[maybe_unused]] auto src = tile.get_tile_address(0);
    [[maybe_unused]] auto aux = meta.get_tile_address(0);
    [[maybe_unused]] auto residual = inputs.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    using namespace rv;
    const bool add_base = get_arg_val<uint32_t>(4);
    auto* a = reinterpret_cast<Window*>(aux);
    const uint32_t start = a->control[14], valid = a->control[15];
    auto* y = reinterpret_cast<Result*>(result.get_write_ptr() << 4);
    const auto* raw = reinterpret_cast<const float*>(src);
#ifdef INK_SUM_VECTOR
    const auto* peer = reinterpret_cast<const float*>(second);
    const auto* left = get_arg_val<uint32_t>(0) < 2 ? raw : peer;
    const auto* right = get_arg_val<uint32_t>(0) < 2 ? peer : raw;
#endif
#ifdef INK_PACK_PROMPTS
    const unsigned base_pos = segments::base(a->control[12], block * 32);
#else
    constexpr unsigned base_pos = 0;
#endif
    const auto* base = reinterpret_cast<const float*>(residual);
    for (uint32_t j = 0; j < 32; j += 16) {
        auto p1 = read(a->prior[0] + j);
        auto p2 = read(a->prior[1] + j);
        auto p3 = read(a->prior[2] + j);
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t token = block * 32 + i;
            if (token >= valid) {
                save(y->sum[i] + j, splat(0));
                continue;
            }
            const uint32_t pos = start + token - base_pos;
            const auto face = (i / 16) * 512 + (i % 16) * 16 + j * 16;
#ifdef INK_SUM_VECTOR
            auto v = add(read(left + face), read(right + face));
#else
            auto v = read(raw + face);
#endif
            auto c = mul(v, read(a->taps[0] + j));
            if (pos >= 1) {
                c = madd(p1, read(a->taps[1] + j), c);
            }
            if (pos >= 2) {
                c = madd(p2, read(a->taps[2] + j), c);
            }
            if (pos >= 3) {
                c = madd(p3, read(a->taps[3] + j), c);
            }
            c = mul(add(c, v), splat(0.44721359549995794f));
            if (add_base) {
                c = add(c, read(base + i * 32 + j));
            }
            save(y->sum[i] + j, c);
            save(y->raw[i] + j, v);
            p3 = p2;
            p2 = p1;
            p1 = v;
        }
        save(a->prior[0] + j, p1);
        save(a->prior[1] + j, p2);
        save(a->prior[2] + j, p3);
    }
#endif
    result.push_back(2);
    tile.pop_front(1);
#ifdef INK_SUM_VECTOR
    other.pop_front(1);
#endif
    inputs.pop_front(1);
}
#else
template <typename Out>
inline void write_rows(const Out& out, uint32_t worker, uint32_t blocks) {
    constexpr auto b = TensorAccessorArgs<TensorAccessorArgs<0>().next_compile_time_args_offset()>();
    constexpr auto h = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto t = TensorAccessorArgs<h.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<t.next_compile_time_args_offset()>();
    const auto base = TensorAccessor(b, get_arg_val<uint32_t>(3));
    const auto history = TensorAccessor(h, get_arg_val<uint32_t>(4));
    const auto taps = TensorAccessor(t, get_arg_val<uint32_t>(5));
    const auto pages = TensorAccessor(g, get_arg_val<uint32_t>(6));
    const uint32_t table_size = get_arg_val<uint32_t>(10);
    const bool add_base = get_arg_val<uint32_t>(9);
    const uint32_t stripe = worker * 128;
    const Noc noc;
    DataflowBuffer inputs(19), meta(20), result(21);
    meta.reserve_back(1);
    auto* window = reinterpret_cast<volatile tt_l1_ptr Window*>(meta.get_write_ptr());
    if (table_size) {
        // The trailing aligned group is independent of the active page range.
        noc.async_read(pages, meta, 64, {.page_id = 0, .offset_bytes = (table_size - 16) * 4}, {.offset_bytes = 1088});
        noc.async_read_barrier();
    } else {
        window->control[12] = 0;
        window->control[14] = get_arg_val<uint32_t>(7);
        window->control[15] = get_arg_val<uint32_t>(8);
    }
    const uint32_t start = window->control[14], valid = window->control[15];
    // For a Blackhole DRAM read the source and L1 destination offsets must
    // agree modulo 64. Start at an aligned group of 16 page IDs. The 2048
    // new tokens and three prior ones can span up to three such groups.
    const uint32_t first = ((start > 3 ? start - 3 : 0) / 128) & ~15u;
    const uint32_t end = ((start + valid - 1) / 128 + 8) & ~7u;
    noc.async_read(taps, meta, 512, {.page_id = worker}, {});
    noc.async_read(pages, meta, (end - first) * 4, {.page_id = 0, .offset_bytes = first * 4}, {.offset_bytes = 896});
    noc.async_read_barrier();
    auto slot = [&](uint32_t pos) { return window->pages[pos / 128 - first] * 3 + (pos % 128) % 3; };
    for (uint32_t d = 1; d <= 3; ++d) {
        if (d <= start) {
            noc.async_read(
                history,
                meta,
                128,
                {.page_id = slot(start - d), .offset_bytes = stripe},
                {.offset_bytes = 384 + d * 128});
        } else {
            noc.async_write_zeros(meta, 128, {.offset_bytes = 384 + d * 128});
        }
    }
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
    meta.push_back(1);
    auto fetch_base = [&](uint32_t block) {
        inputs.reserve_back(1);
        if (add_base) {
            for (uint32_t i = 0; i < 32; ++i) {
                noc.async_read(
                    base, inputs, 128, {.page_id = block * 32 + i, .offset_bytes = stripe}, {.offset_bytes = i * 128});
            }
            noc.async_read_barrier();
        }
        inputs.push_back(1);
    };
    fetch_base(0);
    if (blocks > 1) {
        fetch_base(1);
    }
    for (uint32_t block = 0; block < blocks; ++block) {
        // The pack RISC publishes CB21 only after its last RVV read of
        // this CB19 slot. Never refill it on the unpack RISC's pop alone.
        result.wait_front(2);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t token = block * 32 + i;
            const uint32_t pos = start + token;
            uint32_t limit = valid;
#ifdef INK_PACK_PROMPTS
            if (window->control[12]) {
                limit = segments::page_end(window->control + 8, token);
            }
#endif
            if (token < limit && (token + 3 >= limit || pos % 128 >= 125)) {
                noc.async_write(
                    result, history, 128, {.offset_bytes = i * 128}, {.page_id = slot(pos), .offset_bytes = stripe});
            }
            noc.async_write(
                result, out, 128, {.offset_bytes = 4096 + i * 128}, {.page_id = token, .offset_bytes = stripe});
        }
        if (block + 2 < blocks) {
            fetch_base(block + 2);
        }
        noc.async_write_barrier();
        result.pop_front(2);
    }
}
#endif
}  // namespace ink::wide
