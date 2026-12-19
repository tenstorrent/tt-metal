// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/fabric_worker.h"
#include "../controller/dm.hpp"
#include "../attention/sdpa_dm.hpp"
#include "../moe/reader.hpp"
#include "args.hpp"
#ifdef INK_STRIPE_ROWS
#include "../stripe/partition.hpp"
#endif

namespace ink::decoder {
inline void read_mark(unsigned index) {
#if defined(INK_STRIPE_PROFILE) && defined(INK_PROFILE)
    // CB42 words 672..703 hold the stripe writer marks.
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_read_ptr());
    words[704 + index] = get_timestamp_32b();
#endif
}

#ifdef INK_CTRL_BALANCE
#if !defined(INK_RESIDENT) || !defined(INK_STRIPE) || defined(INK_CTRL_PRIORITY)
#error "Balanced readers need the 48-tile controller bank and a single read schedule"
#endif
// All 24 readers fetch 12 down tiles and their 12 up tiles. Chunks 1
// and 2 go to the corresponding down owner in the first eight workers.
// Each reader fills one 48-page bank and consumers retire it in full.
template <typename Tensor>
inline void balanced(const Plan& p, const Tensor& ctrl) {
    const unsigned local = p.worker % 24;
    const unsigned owner = local % 8;
    const unsigned chunk = local / 8;
    const unsigned base = (p.worker / 24) * 576;
    DataflowBuffer weights(15);
    weights.reserve_back(48);
    auto down = weights.get_write_ptr() + chunk * 12 * 2048;
    auto up = weights.get_write_ptr() + 36 * 2048;
    for (unsigned k = 0; k < 12; ++k) {
        noc_async_read<2048>(ctrl.get_noc_addr(base + owner * 36 + chunk * 12 + k), down + k * 2048, 2048);
    }
    for (unsigned k = 0; k < 12; ++k) {
        noc_async_read<2048>(ctrl.get_noc_addr(base + 288 + local * 12 + k), up + k * 2048, 2048);
    }
    noc_async_read_barrier();
    read_mark(1);
    // Only the down owners receive signals. Each clears semaphore 2
    // before the front can release QKV and start the attention epochs.
    control::Group group{peers + p.worker - local};
    if (chunk) {
        auto xy = group.coord(owner);
        noc_async_write(down, get_noc_addr(xy & 255, xy >> 8, down), 12 * 2048);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
    } else {
        group.await(2, 2);
    }
    weights.push_back(48);
}
#endif
}  // namespace ink::decoder

void kernel_main() {
    using namespace ink;
    using namespace ink::decoder;
    const Plan p;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(a, get_arg_val<uint32_t>(args));
    const auto qkv = TensorAccessor(a, get_arg_val<uint32_t>(args + 1));
    const auto coeff = TensorAccessor(b, get_arg_val<uint32_t>(args + 2));
    const auto raw = TensorAccessor(c, get_arg_val<uint32_t>(args + 3));
    const auto pos = TensorAccessor(d, get_arg_val<uint32_t>(args + 4));
    const auto pages = TensorAccessor(e, get_arg_val<uint32_t>(args + 5));
    const auto kv = TensorAccessor(f, get_arg_val<uint32_t>(args + 6));
    const auto profiles = TensorAccessor(a, get_arg_val<uint32_t>(args + 7));
    const auto o = TensorAccessor(a, get_arg_val<uint32_t>(args + 8));
    read_mark(0);
#ifdef INK_CTRL_BALANCE
    if (p.control && p.rows == 1) {
        balanced(p, ctrl);
    } else
#endif
        if (p.control) {
#ifdef INK_CTRL_STAGE
#ifndef INK_RESIDENT
#error "A full controller read requires the 48-tile controller bank"
#endif
        // Read the latency-sensitive down block ahead of the longer
        // concurrent QKV streams. At B1 the six short reads can leave
        // the last block waiting behind QKV on the same banks.
        unsigned local = p.worker % 24;
        unsigned base = (p.worker / 24) * 576;
        if (local < 8) {
            stream<15, 36, 36>(ctrl, base + local * 36);
            read_mark(1);
#ifdef INK_CTRL_PRIORITY
            if (p.rows == 1) {
                // Release the other readers after these 36 tiles arrive.
                // Each receiver clears its own attention semaphore before
                // entering the QKV weight stream.
                for (unsigned offset : {8u, 16u}) {
                    auto xy = get_arg_val<uint32_t>(peers + p.worker + offset);
                    noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(2)), 1);
                }
                noc_async_atomic_barrier();
            }
        } else if (p.rows == 1) {
            Semaphore<> released(2);
            released.wait(1);
            released.set(0);
#endif
        }
        stream<15, 12, 12>(ctrl, base + 288 + local * 12);
#else
        control::reader(p.worker % 24, p.worker / 24, ctrl);
#endif
    }
    read_mark(2);
    if (p.worker < 70) {
#ifdef INK_RESIDENT
        // CB48 is idle until the first expert down projection.
#ifdef INK_QKV_PLANES
        stream<48, 72 * INK_QKV_PLANES, 24>(qkv, p.worker * 72 * INK_QKV_PLANES);
#else
        stream<48, 72, 24>(qkv, p.worker * 72);
#endif
#else
        stream<1, 72, 8>(qkv, p.worker * 72);
#endif
        read_mark(3);
        attn::Grid grid{p.worker, peers, 0, 2};
        attn::prologue_read(grid, p.rows, p.full, coeff, raw, pos, pages, p.chunk);
        attn::sdpa_read(grid, p.rows, p.full, pos, pages, kv, profiles, p.chunk);
    }
#ifdef INK_WO_PLANES
    stream<1, 24 * INK_WO_PLANES, 8>(o, p.worker * 24 * INK_WO_PLANES);
#else
    stream<1, 24, 8>(o, p.worker * 24);
#endif
#ifndef INK_CTRL_AHEAD
    fabric_reader(link, 0);
#endif
#ifdef INK_STRIPE_ROWS
    if (p.control && (p.worker < 24 || Partition(p, true).split)) {
#ifdef INK_CTRL_AHEAD
#ifndef INK_RESIDENT
#error "Early controller reads require one full 48-tile bank"
#endif
        // CB1 holds 16 WO tiles. Publishing the last eight of 24
        // requires the first eight to have been consumed. UNPACK
        // must therefore have retired all keys from CB21 (alias of
        // CB15) before this worker reuses the controller bank.
        const auto local = p.worker % 24;
        if (local < 8) {
            stream<15, 36, 36>(ctrl, 3 * 576 + local * 36);
        }
        stream<15, 12, 12>(ctrl, 3 * 576 + 288 + local * 12);
#else
        control::reader(p.worker % 24, 3, ctrl);
#endif
#else
    if (p.control && p.worker < 24) {
        control::reader(p.worker, 3, ctrl);
#endif
    }
#ifdef INK_CTRL_AHEAD
    fabric_reader(link, 0);
#endif
    auto router = TensorAccessor(a, get_arg_val<uint32_t>(args + 9));
    auto bias = TensorAccessor(g, get_arg_val<uint32_t>(args + 10));
#if defined(INK_GROUP_AHEAD)
#if !defined(INK_MOE_GROUP) || !defined(INK_MOE_BLOCK) || INK_ROUTE_PLANES != 8
#error "Early grouped reads require two classes and three 24-tile blocks per class"
#endif
    // The first 72 tiles fill the idle down weight bank. The next
    // reserve waits for UNPACK to retire 24 tiles. Neither UNPACK nor
    // the writer needs this reader to consume CB35 to form the inputs.
    moe::read_router(p.worker, router, bias);
    constexpr bool preloaded = true;
#elif defined(INK_ROUTER_AHEAD)
#if !defined(INK_MOE_BLOCK) || defined(INK_ROUTE_PLANES)
#error "Early router reads require one complete 72-tile matrix per owner in CB48"
#endif
    // CB48 was last consumed by QKV. Keep all 72 router tiles there
    // while computing the normalized MLP input. The first W2 load
    // still waits for the sorted assignment schedule.
    moe::read_router(p.worker, router, bias);
    constexpr bool preloaded = true;
#else
    constexpr bool preloaded = false;
#endif
    DataflowBuffer ready(35);
    ready.wait_front(1);
    ready.pop_front(1);
#ifdef INK_PROFILE
    constexpr bool profile_moe = true;
#else
    constexpr bool profile_moe = false;
#endif
    moe::reader<profile_moe, preloaded>(
        p.worker,
        router,
        bias,
        TensorAccessor(a, get_arg_val<uint32_t>(args + 11)),
#ifdef INK_MOE_OUTER
        TensorAccessor(a, get_arg_val<uint32_t>(args + 12)),
        TensorAccessor(g, get_arg_val<uint32_t>(args + 13)));
#else
        TensorAccessor(a, get_arg_val<uint32_t>(args + 12)));
#endif
    fabric_reader(link, 1);
}
