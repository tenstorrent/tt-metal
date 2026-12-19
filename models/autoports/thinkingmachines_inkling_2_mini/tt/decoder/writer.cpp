// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/fabric_worker.h"
#include "../kernels/front_io.hpp"
#include "../controller/dm.hpp"
#include "../attention/sdpa_dm.hpp"
#include "../moe/writer.hpp"
#include "../conv/dm.hpp"
#include "args.hpp"
#ifdef INK_STRIPE_ROWS
#include "../stripe/partition.hpp"
#endif
#ifdef INK_STRIPE
#define INK_NARROW_WRITER
#include "../stripe/dm.hpp"
#ifdef INK_STRIPE_QUERY_CAST
#include "../stripe/query_dm.hpp"
#endif
#endif

namespace ink::decoder {
#if defined(INK_PROFILE)
constexpr bool profile = true;
#else
constexpr bool profile = false;
#endif
#ifdef INK_MOE_DUAL
constexpr unsigned pair_arg = args + 27 + profile;
constexpr unsigned routes = pair_arg + 1;
#else
constexpr unsigned routes = args + 27 + profile;
#endif
inline void mark(unsigned index) {
    if constexpr (profile) {
        auto records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_write_ptr());
        records[640 + index] = get_timestamp_32b();
    }
}
struct Rows {
    unsigned offset;
    void read(unsigned b, unsigned row, unsigned addr, unsigned start = 0, unsigned length = 9216) const {
        constexpr auto a = TensorAccessorArgs<0>();
        auto src = TensorAccessor(a, get_arg_val<uint32_t>(offset + b));
        noc_async_read(src.get_noc_addr(row, start), addr, length);
    }
};

#ifdef INK_FACECAST
// Send each live tile face directly to the matmul inputs. All workers
// reserve 72 tiles even when only part of each face is written.
inline void scatter_faces(unsigned index, unsigned src, unsigned dst, unsigned rows, bool split) {
    unsigned count = get_arg_val<uint32_t>(index);
    for (unsigned rect = 0; rect < count; ++rect) {
        auto bounds = get_arg_val<uint32_t>(index + 1 + rect);
        unsigned l = bounds & 255, t = bounds >> 8 & 255, r = bounds >> 16 & 255, b = bounds >> 24;
        unsigned n = (r - l + 1) * (b - t + 1);
        bool self = my_x[0] >= l && my_x[0] <= r && my_y[0] >= t && my_y[0] <= b;
        constexpr bool reverse = noc_index != 0;
        auto addr = get_noc_multicast_addr(reverse ? r : l, reverse ? b : t, reverse ? l : r, reverse ? t : b, dst);
        const auto send = [&](unsigned off, unsigned bytes) {
            if (n == 1) {
                noc_async_write(src + off, get_noc_addr(l, t, dst + off), bytes);
            } else if (self) {
                noc_async_write_multicast_loopback_src(src + off, addr + off, bytes, n);
            } else {
                noc_async_write_multicast<2048>(src + off, addr + off, bytes, n);
            }
        };
        for (unsigned j = 0; j < 3; ++j) {
            if (rows == 16) {
                send(j * 2048, split ? 2048 : 1024);
            } else {
                for (unsigned face = 0; face < (split ? 4u : 2u); ++face) {
                    send(j * 2048 + face * 512, rows * 32);
                }
            }
        }
    }
}
#endif

#ifdef INK_STRIPE_ROWS
static __attribute__((noinline)) void share_rows(
    const Partition& part, unsigned local, DataflowBuffer& result, bool split_input) {
    // All three senders write disjoint 32-byte rows. Signal only after
    // both writes have completed. Semaphore 1 is clear before grid.finish
    // because all 72 workers must enter that barrier to release it.
    const auto base = result.get_read_ptr() + part.first * 32;
    control::Group all{peers};
    const unsigned left = local + ((part.group + 1) % 3) * 24;
    const unsigned right = local + ((part.group + 2) % 3) * 24;
    for (unsigned j = 0; j < 3; ++j) {
        for (unsigned f = 0; f < (split_input ? 4u : 2u); ++f) {
            auto off = j * 2048 + f * 512;
            for (unsigned peer : {left, right}) {
                auto xy = all.coord(peer);
                noc_async_write<512>(base + off, get_noc_addr(xy & 255, xy >> 8, base + off), part.count * 32);
            }
        }
    }
    noc_async_write_barrier();
    for (unsigned peer : {left, right}) {
        auto xy = all.coord(peer);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    all.await(1, 2);
}
#endif

#ifdef INK_STRIPE_MIRROR
#if !defined(INK_STRIPE) || !defined(INK_RESIDENT) || !defined(INK_DIRECT)
#error "Mirrored stripes need the narrow decoder's full 12 KiB CB7 and tiled delivery"
#endif
static __attribute__((noinline)) void mirror_queries(unsigned branch, unsigned local, unsigned src, unsigned dst) {
    // Each K/V producer uses the second half of CB7 for the matching Q
    // stripe. This changes the 52/9/11 fan-outs into 24/24/24, plus the
    // two initial Q copies. The global release waits on all 72 senders.
    control::Group all{peers};
    constexpr unsigned stripe = 3 * 2048;
    auto mirror = src + stripe;
    auto send = [&](unsigned from, unsigned peer, unsigned to) {
        auto xy = all.coord(peer);
        noc_async_write<stripe>(from, get_noc_addr(xy & 255, xy >> 8, to), stripe);
    };
    auto scatter = [&](unsigned from, unsigned start, unsigned span) {
        unsigned peer = start + local % span;
        for (unsigned i = 0; i < span; ++i) {
            send(from, peer, dst + local * stripe);
            if (++peer == start + span) {
                peer = start;
            }
        }
    };
    if (!branch) {
        send(src, 24 + local, mirror);
        send(src, 48 + local, mirror);
        noc_async_write_barrier();
        for (unsigned base : {24u, 48u}) {
            auto xy = all.coord(base + local);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(1)), 1);
        }
        noc_async_atomic_barrier();
        scatter(src, 0, 24);
    } else {
        scatter(src, branch == 1 ? 52 : 61, branch == 1 ? 9 : 11);
        all.await(1, 1);
        scatter(mirror, branch == 1 ? 24 : 39, branch == 1 ? 15 : 13);
    }
}
#endif

#ifdef INK_STRIPE_ROTATE
#if !defined(INK_STRIPE_MIRROR) || !defined(INK_STRIPE_ROWS)
#error "Rotating full stripes require the mirror bank and row groups"
#endif
static __attribute__((noinline)) void rotate_stripes(
    unsigned worker, bool separate, Group grid, DataflowBuffer& result, DataflowBuffer& landing) {
    // CB7 holds two complete 96-channel stripes at B16 with corrections.
    // The three QKV groups own 24Q, 15Q+9K and 13Q+11V readers respectively.
    // At a shared front each group already has complete tiles from share_rows.
    constexpr unsigned bytes = 3 * 2048;
    unsigned source = worker / 24;
    unsigned first = worker % 24;
    unsigned src = result.get_read_ptr();
    if (separate) {
        if (worker < 24) {
            const control::Group all{peers};
            for (unsigned base : {24u, 48u}) {
                auto xy = all.coord(base + worker);
                noc_async_write<bytes>(src, get_noc_addr(xy & 255, xy >> 8, src + bytes), bytes);
            }
        } else if (worker < 52) {
            src += bytes;
            source = worker < 39 ? 1 : 2;
            first = worker - (worker < 39 ? 24 : 39);
        } else {
            source = worker < 61 ? 1 : 2;
            first = worker < 61 ? worker - 52 + 15 : worker - 61 + 13;
        }
    }
    stripe::stamp(13);
    grid.finish(worker, true, 72);
    stripe::stamp(14);
    const control::Group senders{peers + source * 24};
    const auto dst = landing.get_write_ptr();
#ifdef INK_STRIPE_SPLIT_READS
    constexpr unsigned packet = 2048;
#else
    constexpr unsigned packet = bytes;
#endif
    // In each round every sender serves exactly one consumer. The
    // offset within the result is always the producer's local index.
    for (unsigned offset = 0; offset < bytes; offset += packet) {
        unsigned peer = first;
        for (unsigned i = 0; i < 24; ++i) {
            const auto xy = senders.coord(peer);
            noc_async_read<packet>(get_noc_addr(xy & 255, xy >> 8, src + offset), dst + peer * bytes + offset, packet);
#ifdef INK_STRIPE_REVERSE
            peer = peer ? peer - 1 : 23;
#else
            peer = peer == 23 ? 0 : peer + 1;
#endif
        }
    }
    noc_async_read_barrier();
    // Retire both halves of CB7 only after the last remote read.
    grid.finish(worker, true, 72);
    result.pop_front(3);
    stripe::stamp(15);
    landing.push_back(72);
}
#endif

#ifdef INK_STRIPE_COLUMNS
#ifndef INK_STRIPE_ROWS
#error "Column relay requires the shared stripe row partition"
#endif
static __attribute__((noinline)) void column_stripes(
    unsigned worker, Group grid, DataflowBuffer& result, DataflowBuffer& landing) {
    // In row-major order, column x contains (x+9*y)%24 for y=0..7.
    // These are the eight distinct stripes of residue x%3. Populate that
    // third of the landing bank before forwarding to the next two columns.
    constexpr unsigned bytes = 6144;
    const control::Group all{peers};
    const unsigned col = worker % 9;
    const unsigned row = worker / 9;
    const auto src = result.get_read_ptr();
    const auto base = landing.get_write_ptr();
    const auto dst = base + (worker % 24) * bytes;
    const unsigned step = noc_index ? 8 : 1;
    stripe::stamp(13);
#ifdef INK_STRIPE_COLUMN_CAST
    const auto top = all.coord(col);
    bool contiguous = true;
    for (unsigned i = 1; i < 8; ++i) {
        contiguous &= all.coord(col + 9 * i) == top + (i << 8);
    }
    if (contiguous) {
        const auto x = top & 255;
        const auto y = top >> 8;
        const auto route = get_noc_multicast_addr(x, y + (noc_index ? 7 : 0), x, y + (noc_index ? 0 : 7), dst);
        noc_async_write_multicast_loopback_src(src, route, bytes, 8);
    } else
#endif
    {
        for (unsigned i = 0; i < 8; ++i) {
            auto xy = all.coord(col + 9 * ((i + row) % 8));
            noc_async_write<bytes>(src, get_noc_addr(xy & 255, xy >> 8, dst), bytes);
        }
    }
    grid.finish(worker, true, 72);
    result.pop_front(3);
    stripe::stamp(14);
    const auto left = all.coord(row * 9 + (col + step) % 9);
    const auto right = all.coord(row * 9 + (col + 2 * step) % 9);
    const auto a = get_noc_addr(left & 255, left >> 8, 0);
    const auto b = get_noc_addr(right & 255, right >> 8, 0);
#ifdef INK_STRIPE_COLUMN_FAN
    const bool pair = noc_index ? left == right + 1 : right == left + 1;
    const auto route2 = pair ? get_noc_multicast_addr(left & 255, left >> 8, right & 255, right >> 8, 0) : 0;
#endif
    for (unsigned i = 0; i < 8; ++i) {
        auto start = base + ((col + 9 * i) % 24) * bytes;
#ifdef INK_STRIPE_COLUMN_FAN
        if (pair) {
            noc_async_write_multicast<bytes>(start, route2 + start, bytes, 2);
            continue;
        }
#endif
        noc_async_write<bytes>(start, a + start, bytes);
        noc_async_write<bytes>(start, b + start, bytes);
    }
    grid.finish(worker, true, 72);
    stripe::stamp(15);
    landing.push_back(72);
}
#endif

static __attribute__((noinline)) void prepare(const Plan& p, bool mlp) {
    unsigned n = p.blocks + (mlp && p.save);
    auto params = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(args + 17 + mlp));
    Rows states{args + (mlp ? 7u : 0u)};
#ifdef INK_STRIPE
    const unsigned groups = mlp ? 1 : p.groups();
    const unsigned local = p.worker % 24;
    const unsigned branch = p.worker / 24;
    Group grid(routes);
#ifdef INK_STRIPE_PROFILE
    auto marks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_write_ptr());
    marks[671] = 672 + 16 * mlp;
#endif
#ifdef INK_DIRECT
#ifdef INK_BATCH_STRIPES
    DataflowBuffer landing(2), result(7);
#elif defined(INK_HALF_FACES) || defined(INK_FACECAST)
    DataflowBuffer landing(0), result(7);
#else
    DataflowBuffer landing(p.rows == 16 ? 0 : 2), result(7);
#endif
#else
    DataflowBuffer landing(2), result(7);
#endif
    landing.reserve_back(72);
#ifdef INK_STRIPE_ROWS
    const Partition part(p, mlp);
    const unsigned producers = part.split ? 3 : groups;
    const auto count = part.count;
    const auto first = part.first;
#else
    const unsigned producers = groups;
    const auto count = p.rows;
    constexpr unsigned first = 0;
#endif
    if (branch < producers) {
        stripe::writer<true>(
            local,
            n,
            p.control,
            mlp && p.control ? 3u
            : groups == 1    ? 0
                             : branch,
            {peers + p.worker - local},
            states,
            params,
            count,
            mlp,
            first);
        result.wait_front(3);
#ifdef INK_STRIPE_PROFILE
        stripe::stamp(12);
#endif
#ifdef INK_STRIPE_ROWS
        if (part.split) {
            share_rows(part, local, result, split_input(mlp));
        }
#endif
#ifdef INK_STRIPE_QUERY_CAST
        if (groups == 3 && p.rows == 16 && split_input(mlp)) {
            query_stripes(p.worker, grid, result, landing);
            return;
        }
#endif
#ifdef INK_STRIPE_COLUMNS
        if (part.split && p.rows == 16 && split_input(mlp)) {
            column_stripes(p.worker, grid, result, landing);
            return;
        }
#endif
#ifdef INK_STRIPE_ROTATE
        if (p.rows == 16 && split_input(mlp)) {
            rotate_stripes(p.worker, groups == 3, grid, result, landing);
            return;
        }
#endif
#ifndef INK_BATCH_READ
#ifdef INK_PULL_STRIPES
        if (p.rows != 1) {
#endif
#ifdef INK_DIRECT
#ifdef INK_FACECAST
            const unsigned group = groups == 1 ? 0 : branch + 1;
            scatter_faces(
                grid.first + get_arg_val<uint32_t>(grid.first + group),
                result.get_read_ptr(),
                landing.get_write_ptr() + local * 6144,
                p.rows,
                split_input(mlp));
#else
#ifdef INK_STRIPE_MIRROR
            if (groups == 3 && p.rows >= 8 && split_input(mlp)) {
                mirror_queries(branch, local, result.get_read_ptr(), landing.get_write_ptr());
            } else {
#endif
                unsigned begin = groups == 1 || !branch ? 0 : branch == 1 ? 52 : 61;
                unsigned end = groups == 1 || branch == 2 ? 72 : branch == 1 ? 61 : 52;
#ifdef INK_STRIPE_ROWS
                if (part.split) {
                    begin = branch * 24;
                    end = begin + 24;
                }
#endif
                control::Group all{peers};
                unsigned peer = begin + local % (end - begin);
                for (unsigned i = begin; i < end; ++i) {
#ifdef INK_BATCH_STRIPES
                    constexpr unsigned bytes = INK_COMPACT_ROWS * 384;
                    all.send(result, 0, peer, landing.get_write_ptr() + local * bytes, bytes);
#else
                    if (p.rows == 1) {
                        all.send(result, 0, peer, landing.get_write_ptr() + local * 192, 192);
#if defined(INK_MOE_LOW_X) || defined(INK_LOW_QKV)
                        if (split_input(mlp)) {
                            all.send(result, 192, peer, landing.get_write_ptr() + 4608 + local * 192, 192);
                        }
#endif
                    } else {
                        for (unsigned t = 0; t < 3; ++t) {
#if defined(INK_MOE_LOW_X) || defined(INK_LOW_QKV)
                            const unsigned bytes = split_input(mlp) ? 2048 : 1024;
#else
                        constexpr unsigned bytes = 1024;
#endif
                            all.send(result, t * 2048, peer, landing.get_write_ptr() + (local * 3 + t) * 2048, bytes);
                        }
                    }
#endif
                    if (++peer == end) {
                        peer = begin;
                    }
                }
#ifdef INK_STRIPE_MIRROR
            }
#endif
#endif
#else
        for (unsigned r = 0; r < p.rows; ++r) {
            grid.send(result.get_read_ptr() + r * 192, r, groups == 1 ? 0 : branch + 1, local * 192, 192);
        }
#endif
#ifdef INK_PULL_STRIPES
        }
#endif
#endif
    }
#ifdef INK_STRIPE_PROFILE
    stripe::stamp(13);
#endif
    grid.finish(p.worker, branch < producers, producers * 24);
#ifdef INK_STRIPE_PROFILE
    stripe::stamp(14);
#endif
#if defined(INK_PULL_STRIPES) || defined(INK_BATCH_READ)
#ifdef INK_BATCH_READ
    {
#else
    if (p.rows == 1) {
#endif
        // All 24 partial activations for this projection are now in L1.
        // Rotate the source order to distribute the simultaneous requests.
        const unsigned source = groups == 1 || p.worker < 52 ? 0 : p.worker < 61 ? 24 : 48;
        const control::Group senders{peers + source};
        auto src = result.get_read_ptr() + stripe_offset(p.rows, mlp);
#ifdef INK_MASK_QKV_FACES
        if (!mlp) {
            src += 2048;
        }
#endif
        const auto dst = landing.get_write_ptr();
        unsigned block = local;
        for (unsigned j = 0; j < 24; ++j) {
            const unsigned xy = senders.coord(block);
            const auto base = get_noc_addr(xy & 255, xy >> 8, src);
#if defined(INK_BATCH_READ) || defined(INK_STRIPE_LINEAR)
#ifdef INK_BATCH_READ
            constexpr unsigned bytes = INK_COMPACT_ROWS * 384;
            constexpr unsigned max_bytes = bytes;
#else
            const auto bytes = split_input(mlp) ? 384u : 192u;
            constexpr unsigned max_bytes = 384;
#endif
            unsigned offset = block * bytes;
#ifdef INK_QKV_PIPE
            // Independent CB2 regions for the three 24-tile products.
            // MLP input still consumes one contiguous list of stripes.
            if (!mlp) {
                offset = (block / 8) * (24 * 2048) + (block % 8) * bytes;
            }
#endif
            noc_async_read<max_bytes>(base, dst + offset, bytes);
#else
            noc_async_read<192>(base, dst + block * 192, 192);
            if (split_input(mlp)) {
                noc_async_read<192>(base + 192, dst + 4608 + block * 192, 192);
            }
#endif
            if (++block == 24) {
                block = 0;
            }
        }
        noc_async_read_barrier();
    }
#endif
    if (branch < producers) {
        result.pop_front(3);
    }
#ifdef INK_STRIPE_PROFILE
    stripe::stamp(15);
#endif
    landing.push_back(72);
#else
    if (!p.control) {
        deliver<true>(states, params, p.worker, p.rows, n, mlp ? 1 : p.groups(), routes);
        return;
    }
    Group grid(routes);
    const unsigned local = p.worker % 24;
    DataflowBuffer landing(2), result(7);
    landing.reserve_back(72);
    bool send = local < p.rows && (!mlp || p.worker < 24);
    if (!mlp || p.worker < 24) {
        unsigned branch = mlp ? 3 : p.worker / 24;
        control::writer<true>(local, p.rows, n, branch, {peers + p.worker - local}, states, params);
        if (send) {
            result.wait_front(3);
            grid.send(result.get_read_ptr(), local, mlp ? 0 : branch + 1);
        }
    }
    grid.finish(p.worker, send, mlp ? p.rows : 3 * p.rows);
    if (send) {
        result.pop_front(3);
    }
    landing.push_back(72);
#endif
}

// All channel stripes must retire their writes before the MLP token owners can read a complete row.
inline void sync(const attn::Grid& grid) {
    Semaphore<> ready(0);
    auto addr = get_semaphore(0);
    noc_semaphore_inc(grid.remote(0, addr), 1);
    if (!grid.worker) {
        ready.wait(72);
        ready.set(0);
        for (unsigned j = 1; j < 72; ++j) {
            noc_semaphore_inc(grid.remote(j, addr), 1);
        }
    } else {
        ready.wait(1);
        ready.set(0);
    }
}
}  // namespace ink::decoder

void kernel_main() {
    using namespace ink;
    using namespace ink::decoder;
    mark(0);
    const Plan p;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    auto state = [&](unsigned i) { return TensorAccessor(a, get_arg_val<uint32_t>(args + i)); };
    const auto raw = TensorAccessor(b, get_arg_val<uint32_t>(args + 19));
    const auto kv = TensorAccessor(c, get_arg_val<uint32_t>(args + 20));
    const auto pos = TensorAccessor(d, get_arg_val<uint32_t>(args + 21));
    const auto pages = TensorAccessor(e, get_arg_val<uint32_t>(args + 22));
    attn::Grid grid{p.worker, peers, 0, 2};
#ifdef INK_MULTICAST
    grid.rectangles = routes + 6;
#endif
    prepare(p, false);
    mark(1);
    if constexpr (profile) {
        if (p.worker < 70) {
            DataflowBuffer(16).wait_front(1);
        }
        mark(2);
    }
#if defined(INK_PROFILE) && defined(INK_QKV_WORDS)
    // The upper half of this probe's 8 KiB stats page is independent
    // of CB42. At CB16 publication, CB17 has retired but cannot be
    // overwritten until attention completes. Both are single pages.
    constexpr auto words_args = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    const auto words = TensorAccessor(words_args, get_arg_val<uint32_t>(args + 27));
    const auto snapshot = words.get_noc_addr(p.worker, 4096);
    if (p.worker < 24 * p.groups()) {
        noc_async_write<384>(DataflowBuffer(7).get_read_ptr(), snapshot, 384);
    }
    if (p.worker < 70) {
        for (unsigned j = 0; j < 2; ++j) {
            noc_async_write<64>(DataflowBuffer(16).get_read_ptr() + j * 1024, snapshot + 384 + j * 64, 64);
        }
        for (unsigned j = 0; j < 4; ++j) {
            noc_async_write<256>(DataflowBuffer(17).get_read_ptr() + j * 1024, snapshot + 512 + j * 256, 256);
        }
    }
    noc_async_write_barrier();
#endif
    attn::prologue_write(grid, p.rows, raw, kv, p.chunk);
    mark(3);
#ifdef INKLING_DUAL_KV
    attn::sdpa_values(grid, p.rows, p.full, kv);
#endif
#ifdef INKLING_TEAM_REDUCE
    attn::sdpa_write(grid, p.rows, p.full);
#else
    attn::sdpa_write(grid);
#endif
    mark(4);
    if constexpr (profile) {
        DataflowBuffer(16).wait_front(1);
    }
#if defined(INK_PROFILE) && defined(INK_QKV_WORDS)
    // Sample one copy of every multicast context tile. Include both
    // corrected terms and each rank's local WO row before TP reduction.
    if (p.worker < 24) {
        const auto context = DataflowBuffer(3).get_read_ptr() + p.worker * 2048;
        for (unsigned j = 0; j < 4; ++j) {
            noc_async_write<32>(context + j * 512, snapshot + 1536 + j * 64, 32);
        }
    }
    for (unsigned j = 0; j < 2; ++j) {
        noc_async_write<64>(DataflowBuffer(16).get_read_ptr() + j * 1024, snapshot + 1792 + j * 64, 64);
    }
    noc_async_write_barrier();
#endif
    mark(5);
    fabric_writer(link);
    mark(6);
    conv::convolve(
        p.worker,
        p.rows,
        p.chunk,
        !p.save,
        state(14),
        state(15),
        state(23),
        TensorAccessor(f, get_arg_val<uint32_t>(args + 25)),
        pos,
        pages);
    mark(7);
#ifdef INK_LOCAL_SYNC
#ifndef INK_STRIPE
#error "Local synchronization requires 96-channel MLP stripes"
#endif
#ifdef INK_STRIPE_ROWS
    if (Partition(p, true).split) {
        // The three groups read different rows from each writer.
        sync(grid);
    } else {
#endif
        // Each MLP reader consumes only these three 32-channel writers.
        // Semaphore 1 was cleared before QKV. The next Group::finish
        // cannot publish it until all 24 MLP producers have read their inputs.
        noc_semaphore_inc(grid.remote(p.worker / 3, get_semaphore(1)), 1);
        if (p.worker < 24) {
            Semaphore<> arrived(1);
            arrived.wait(3);
            arrived.set(0);
        }
#ifdef INK_STRIPE_ROWS
    }
#endif
#else
    sync(grid);
#endif
    mark(8);
    prepare(p, true);
    mark(9);
    DataflowBuffer signal(34), ready(35);
    signal.wait_front(1);
    signal.pop_front(1);
    ready.reserve_back(1);
    ready.push_back(1);
    mark(10);
#ifdef INK_MOE_DUAL
    // KV and W13 use the same interleaved BF16 tile addressing.
    moe::writer<profile>(p.worker, p.rows, TensorAccessor(c, get_arg_val<uint32_t>(pair_arg)));
#else
    moe::writer<profile>(p.worker, p.rows);
#endif
    mark(11);
    if constexpr (profile) {
        DataflowBuffer(16).wait_front(1);
    }
    mark(12);
    fabric_writer(link, 1);
    conv::convolve(
        p.worker,
        p.rows,
        p.chunk,
        true,
        state(15),
        state(16),
        state(24),
        TensorAccessor(f, get_arg_val<uint32_t>(args + 26)),
        pos,
        pages,
        1);
    mark(13);
#ifdef INK_PROFILE
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    auto stats = TensorAccessor(g, get_arg_val<uint32_t>(args + 27));
    noc_async_write(DataflowBuffer(42).get_read_ptr(), stats.get_noc_addr(p.worker), 4096);
    noc_async_write_barrier();
#endif
}
