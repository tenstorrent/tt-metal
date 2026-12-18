// SPDX-License-Identifier: Apache-2.0
#include "noc.hpp"
#include "cache_io.hpp"

void kernel_main() {
    using namespace dsa;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(2), table_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t stride = get_compile_time_arg_val(4);
    constexpr auto pa = TensorAccessorArgs<5>();
    constexpr auto ta = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ka = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(73), pos_bytes);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(74), table_bytes);
    const auto cache = TensorAccessor(ka, get_arg_val<uint32_t>(75), packed_kv::bytes);
    const auto keys = TensorAccessor(ia, get_arg_val<uint32_t>(76), 256);
    const auto id = get_arg_val<uint32_t>(0);
    const auto bx = get_arg_val<uint32_t>(1);
#ifdef BFP8_CACHE
    cb_reserve_back(48, 1);
#endif
    cb_reserve_back(SCRATCH, 1);
    const auto scratch = get_write_ptr(SCRATCH);
    noc_async_read(pos.get_noc_addr(0), scratch, pos_bytes);
    // Fixed coefficient tiles can be prepared while the projections run.
    if (id < 4) {
        cb_reserve_back(ONES, 1);
        zero(get_write_ptr(ONES), 2048);
    }
    if (4 <= id && id < 12) {
        cb_reserve_back(COMBINE, 1);
        zero(get_write_ptr(COMBINE), 2048);
    }
    noc_async_read_barrier();
    if (id < 4) {
        auto p = words(get_write_ptr(ONES));
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t c = 0; c < 8; ++c) {
                p[f * 128 + c] = 0x3f803f80;
            }
        }
        cb_push_back(ONES, 1);
    }
    if (4 <= id && id < 12) {
        // [I4 I4 ... I4] @ stacked rows. Accumulate eight such products.
        auto p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(COMBINE));
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t c = h; c < 32; c += 4) {
                p[(c / 16) * 256 + h * 16 + c % 16] = 0x3f80;
            }
        }
        cb_push_back(COMBINE, 1);
    }

    for (uint32_t b = 0; b < batch; ++b) {
        invalidate_l1_cache();
        const auto absolute = words(scratch)[b];
        const bool active = static_cast<int32_t>(absolute) >= 0;
        const uint32_t count = active ? absolute + 1 : 0;
        const auto pt = scratch + 2048;
        const auto needed = ((absolute / block + 1) * 4 + 63) & ~63u;
        if (active) {
            noc_async_read(table.get_noc_addr(b), pt, needed < table_bytes ? needed : table_bytes);
        }
        cb_reserve_back(Q_RM, 8);
        const auto query = get_write_ptr(Q_RM);
        zero(query + 2048, 7 * 2048);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto physical = [&](uint32_t token) { return words(pt)[token / block] * block + token % block; };
        const auto begin = stripe_start(count, id);
        const auto end = stripe_start(count, id + 1);
        uint32_t next = begin;
#ifdef PACKED_INDEX
        static_assert(NUM_DRAM_BANKS == 8 && block % 32 == 0);
        auto load_index_page = [&](uint32_t token, uint32_t dst) {
            const auto index = physical(token);
            for (uint32_t j = 0; j < 8; ++j) {
                const auto bank = (id + j) & 7;
                noc_async_read(keys.get_noc_addr(index + bank), dst + bank * 1024, 1024);
            }
        };
#endif
#ifdef PREFETCH_INDEX
        static_assert(batch == 1);
        // One 128 KiB ring holds sixteen complete 32-row index-key pages.
        // Never include the page containing the row being inserted.
        if (count > TOPK) {
            const auto stop = end < absolute ? end : absolute;
            const auto pages = (stop - begin) / 32;
            const auto pending = pages < 16 ? pages : 16;
            if (pending) {
                cb_reserve_back(IK_RM, 4 * pending);
                const auto dst = get_write_ptr(IK_RM);
                for (uint32_t i = 0; i < pending; ++i) {
                    load_index_page(next, dst + i * 8192);
                    next += 32;
                }
                noc_async_read_barrier();
                cb_push_back(IK_RM, 4 * pending);
            }
        }
#endif
        if (id == 0) {
            wait_for(3, 1 + 8 * b);
            if (active) {
                const uint32_t tmp = scratch + 256;
                noc_async_read(at(bx, get_arg_val<uint32_t>(68) + b * stride), tmp, 512);
                noc_async_read(at(bx, get_arg_val<uint32_t>(69) + b * stride), tmp + 512, 512);
                noc_async_read(at(bx, get_arg_val<uint32_t>(71) + b * stride), tmp + 1024, 256);
                noc_async_read_barrier();
                const auto slot = physical(absolute);
#ifdef BFP8_CACHE
                packed_kv::store(cache, slot, tmp);
#else
                noc_async_write(tmp, cache.get_noc_addr(slot), 1024);
#endif
                noc_async_write(tmp + 1024, keys.get_noc_addr(slot), 256);
                noc_async_write_barrier();
            }
#ifdef BFP8_CACHE
            if (!active) {
                packed_kv::store(cache, 0, 0, false);
            }
#endif
            for (uint32_t worker = 1; worker < N; ++worker) {
                signal(peer(worker), 4);
            }
            noc_async_atomic_barrier();
        } else {
            wait_for(4, b + 1);
        }
        if (active) {
            noc_async_read(at(bx, get_arg_val<uint32_t>(67) + b * stride), query, 2048);
        } else {
            zero(query, 2048);
        }
        cb_reserve_back(INFO, 1);
        const auto info = get_write_ptr(INFO);
        words(info)[0] = count;
        if (count > TOPK) {
            cb_reserve_back(IQ_RM, 4);
            const auto iq = get_write_ptr(IQ_RM);
            zero(iq, 8192);
            noc_async_read(at(bx, get_arg_val<uint32_t>(72) + b * stride), info + 64, 32);
            noc_async_read_barrier();
            cb_push_back(INFO, 1);
            // Head h goes to tile row 4*h. Four SFPU registers can then read
            // all four dots for the same 16 keys, without permuting lanes.
            for (uint32_t h = 0; h < 4; ++h) {
                noc_async_read(at(bx, get_arg_val<uint32_t>(70) + b * stride + h * 256), iq + h * 1024, 256);
            }
            noc_async_read_barrier();
            cb_push_back(IQ_RM, 4);
#ifdef PREFETCH_INDEX
            // After the first full ring, groups of four fit without wrapping.
            while (next + 128 <= end && next + 128 <= count) {
                cb_reserve_back(IK_RM, 16);
                const auto dst = get_write_ptr(IK_RM);
                for (uint32_t i = 0; i < 4; ++i) {
                    load_index_page(next, dst + i * 8192);
                    next += 32;
                }
                noc_async_read_barrier();
                cb_push_back(IK_RM, 16);
            }
#endif
            for (uint32_t i = next; i < end; i += 32) {
                cb_reserve_back(IK_RM, 4);
                const auto dst = get_write_ptr(IK_RM);
                const auto n = i + 32 <= count ? 32 : count - i;
#ifdef PACKED_INDEX
                if (n == 32) {
                    load_index_page(i, dst);
                } else
#endif
                {
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_read(keys.get_noc_addr(physical(i + j)), dst + j * 256, 256);
                    }
                }
                zero(dst + n * 256, (32 - n) * 256);
                noc_async_read_barrier();
                cb_push_back(IK_RM, 4);
            }
            cb_wait_front(SELECTED, 1);
            invalidate_l1_cache();
            if (const auto addr = get_arg_val<uint32_t>(77)) {
                // Optional device-check trace. Same interleaved layout as pos.
                const auto debug = TensorAccessor(pa, addr, 8192);
                noc_async_write(get_read_ptr(SELECTED), debug.get_noc_addr(b) + id * 128, 128);
                noc_async_write_barrier();
            }
        } else {
            cb_push_back(INFO, 1);
        }
        const uint32_t start = id * 32;
        const uint32_t valid = count <= start ? 0 : (count >= start + 32 ? 32 : count - start);
        auto selected_slot = [&](uint32_t i) {
            const auto token = count > TOPK ? words(get_read_ptr(SELECTED))[i] : start + i;
            return physical(token);
        };
#ifdef BFP8_CACHE
        packed_kv::gather<512>(cache, selected_slot, valid);
#else
        cb_reserve_back(KV_RM, 16);
        const auto base = get_write_ptr(KV_RM);
        for (uint32_t i = 0; i < valid; ++i) {
            noc_async_read(cache.get_noc_addr(selected_slot(i)), base + i * 1024, 1024);
        }
        zero(base + valid * 1024, (32 - valid) * 1024);
        noc_async_read_barrier();
        cb_push_back(KV_RM, 16);
#endif
        cb_push_back(Q_RM, 8);
        if (count > TOPK) {
            cb_pop_front(SELECTED, 1);
        }
    }
}
