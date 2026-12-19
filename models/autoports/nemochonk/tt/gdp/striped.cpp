// SPDX-License-Identifier: Apache-2.0
// As in batch/dense_writer.cpp, fetch a stripe and share packed tiny tiles.
// GDP's second projection instead gathers 12 tiles from the mixer leader.
#include "api/dataflow/dataflow_api.h"
#include "markers.hpp"

namespace {
uint64_t remote(uint32_t arg, uint32_t addr) {
    uint32_t xy = get_arg_val<uint32_t>(arg);
    return get_noc_addr(xy >> 16, xy & 65535, addr);
}
}  // namespace

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    constexpr uint32_t up = get_compile_time_arg_val(0), down = get_compile_time_arg_val(1);
    constexpr uint32_t dk = get_compile_time_arg_val(2), rows = get_compile_time_arg_val(3);
    constexpr uint32_t users = get_compile_time_arg_val(4), width = get_compile_time_arg_val(5);
    constexpr uint32_t peers = 96 / down, groups = users / rows, first = 7 + users;
#ifdef NEMO_LOCAL_INPUT
    static_assert(users == 16 && width == 6 * 784);
    constexpr uint32_t recipients = first + peers;
    [[maybe_unused]] constexpr uint32_t gate_args = recipients + 48;
#else
    [[maybe_unused]] constexpr uint32_t gate_args = first + peers;
#endif
    const uint32_t slot = get_arg_val<uint32_t>(0);
#ifdef NEMO_REBALANCE
    static_assert(up == 5 && width == 6 * 784);
    // The count and target map follow the early gate recipients.
    const uint32_t map = gate_args + 2 + get_arg_val<uint32_t>(gate_args + 1);
    const uint32_t active = get_arg_val<uint32_t>(map);
#else
    constexpr uint32_t active = up;
#endif
#ifdef NEMO_DEFER_STATE
    auto release_state = [&]() {
        // Each gate owner releases the eight pairs it serves.
        for (uint32_t i = 0; i < get_arg_val<uint32_t>(gate_args + 1); ++i) {
            noc_semaphore_inc(remote(gate_args + 2 + i, get_semaphore(7)), 1);
        }
        noc_async_atomic_barrier();
    };
#endif
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t x = pass ? 2 : 0, y = pass ? 17 : 16;
        const uint32_t kt = pass ? dk : 96, cols = pass ? down : active;
        const uint32_t src = get_arg_val<uint32_t>(1 + pass * 2);
        const uint32_t dst = get_arg_val<uint32_t>(2 + pass * 2);
        const uint32_t count = pass ? 1 : down;
#if defined(NEMO_GDP_INPUT) && defined(NEMO_GDP_WIDE_GATE)
        constexpr uint32_t face_row = 64;
#elif defined(NEMO_GDP_INPUT)
        const uint32_t face_row = pass ? 32 : 64;
#elif defined(NEMO_GDP_WIDE_GATE)
        const uint32_t face_row = pass ? 64 : 32;
#else
        constexpr uint32_t face_row = 32;
#endif
        const uint32_t tile_row = face_row * 2;
        const uint32_t part = count * tile_row;
        cb_reserve_back(x, kt * groups);
#ifdef NEMO_PREFIX_TILES
        static_assert(users == 16 && rows == 8 && peers == 32 && down == 3 && NEMO_PAIRED_STRIPES == 32);
        // Stripe i is owned by bank i%8 and reader i/8 on that bank.
        const uint32_t stripe = pass ? slot : (slot % 4) * 8 + slot / 4;
        const uint32_t x_base = get_write_ptr(x);
        uint32_t published = 0;
#else
        [[maybe_unused]] const uint32_t stripe = slot;
#endif
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
#if defined(NEMO_TILED_READOUT) && !defined(NEMO_SCATTER_READOUT)
        if (!pass) {
            noc_semaphore_wait(ready, 1);
        }
#else
        noc_semaphore_wait(ready, 1 + pass);
#endif
        if (!pass) {
            stamps.mark(12);
        }
#ifdef NEMO_PULL_READOUT
        if (pass) {
            // All 48 state workers acknowledge their collector writes
            // before the existing second release from the boundary.
            static_assert(dk == 12 && rows == 8 && groups == 2);
            noc_semaphore_wait(ready, 2);
            for (uint32_t i = 0; i < dk; ++i) {
                const uint32_t tile = (i + slot) % dk;
                for (uint32_t g = 0; g < groups; ++g) {
                    const uint32_t p = get_write_ptr(x) + (g * dk + tile) * rows * tile_row;
                    noc_async_read_one_packet(
                        remote(first + tile, get_write_ptr(57) + g * rows * tile_row), p, rows * tile_row);
                }
            }
            noc_async_read_barrier();
        }
#endif
#if defined(NEMO_SCATTER_READOUT) || defined(NEMO_PULL_READOUT)
        if (!pass) {
#else
        if (!pass || slot < dk) {
#endif
#ifdef NEMO_TILED_READOUT
            if (pass) {
                static_assert(users == 16 && dk == 12 && rows == NEMO_TILED_READOUT);
                // Eight independent pairs of rows have delivered this tile.
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)), 8);
            } else
#endif
            {
#ifdef NEMO_GATHER_FACES
                // Read each 16-channel face directly into the tiled destination.
                // Offset the users to spread concurrent requests over all rows.
                for (uint32_t j = 0; j < users; ++j) {
                    const uint32_t u = (j + slot) % users;
                    const auto addr =
                        pass ? remote(7, src + (u * dk + slot) * tile_row) : remote(7 + u, src + slot * part);
                    const uint32_t off = (u / rows * kt + slot * count) * rows * tile_row;
                    const uint32_t p = get_write_ptr(x) + off + (u % rows) * face_row;
                    for (uint32_t f = 0; f < count * 2; ++f) {
                        noc_async_read_one_packet(addr + f * face_row, p + f * rows * face_row, face_row);
                    }
                }
                noc_async_read_barrier();
#else
                const uint32_t local = get_write_ptr(18);
                for (uint32_t u = 0; u < users; ++u) {
                    const auto addr =
                        pass ? remote(7, src + (u * dk + slot) * tile_row) : remote(7 + u, src + stripe * part);
                    noc_async_read(addr, local + u * part, part);
                }
                noc_async_read_barrier();
                for (uint32_t u = 0; u < users; ++u) {
#ifdef NEMO_PREFIX_TILES
                    const uint32_t page =
                        pass ? u / rows * kt + slot : stripe / 4 * 24 + u / rows * 12 + stripe % 4 * down;
                    const uint32_t off = page * rows * tile_row;
#else
                    const uint32_t off = (u / rows * kt + slot * count) * rows * tile_row;
#endif
                    const uint32_t p = get_write_ptr(x) + off + (u % rows) * face_row;
                    for (uint32_t f = 0; f < count * 2; ++f) {
                        noc_async_write(
                            local + u * part + f * face_row, get_noc_addr(p + f * rows * face_row), face_row);
                    }
                }
                noc_async_write_barrier();
#endif
            }
            if (!pass) {
                stamps.mark(13);
            }
#ifdef NEMO_PAIRED_STRIPES
            if (!pass) {
                static_assert(users == 16 && peers == 32 && down == 3);
                const uint32_t sem = get_semaphore(2);
                auto arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
                constexpr uint32_t cluster = NEMO_PAIRED_STRIPES;
#ifdef NEMO_GDP_INPUT
                constexpr uint32_t w1_row = 128;
#else
                constexpr uint32_t w1_row = 64;
#endif
                static_assert(cluster == 2 || cluster == 4 || cluster == 8 || cluster == peers);
                for (uint32_t n = 1; n < cluster; n *= 2) {
                    // Each worker owns n adjacent stripes in their final
                    // positions. Exchange the whole interval with its peer.
                    const uint32_t begin = (stripe & ~(n - 1)) * down;
#ifdef NEMO_PREFIX_TILES
                    const uint32_t other = stripe ^ n;
                    const uint32_t peer = first + (other % 8) * 4 + other / 8;
                    if (n >= 4) {
                        // The whole transmitted interval contains adjacent
                        // K panels for both user groups.
                        const uint32_t p = x_base + begin * groups * rows * w1_row;
                        noc_async_write(p, remote(peer, p), n * down * groups * rows * w1_row);
                    } else {
                        for (uint32_t g = 0; g < groups; ++g) {
                            const uint32_t p = x_base + (begin / 12 * 24 + g * 12 + begin % 12) * rows * w1_row;
                            noc_async_write(p, remote(peer, p), n * down * rows * w1_row);
                        }
                    }
#else
                    const uint32_t peer = first + (slot ^ n);
                    for (uint32_t g = 0; g < groups; ++g) {
                        const uint32_t p = get_write_ptr(x) + (g * 96 + begin) * rows * w1_row;
                        noc_async_write(p, remote(peer, p), n * down * rows * w1_row);
                    }
#endif
                    noc_async_write_barrier();
                    // Weights 17,8,4,2,1 sum to the usual 32 releases.
                    // Later rounds arriving early cannot satisfy this wait.
                    noc_semaphore_inc(remote(peer, sem), n == 1 ? 17 : 16 / n);
                    noc_semaphore_wait_min(arrived, 33 - 16 / n);
#if defined(NEMO_PREFIX_TILES) && NEMO_PREFIX_TILES
                    if (n >= 2 && n < 16 && stripe < 2 * n) {
                        // This worker now holds a contiguous K prefix. Only
                        // append pages, retaining all of CB0 for later sends.
                        const uint32_t pages = 2 * n * down * groups;
                        cb_push_back(x, pages - published);
                        published = pages;
                    }
#endif
                }
                if constexpr (cluster < peers) {
                    // Each group now has a complete block of adjacent stripes.
                    // Send it to the same lane of each remaining group. The
                    // arrival count plus peers/cluster-1 completes 32 credits.
                    const uint32_t begin = (slot & ~(cluster - 1)) * down;
                    for (uint32_t d = cluster; d < peers; d += cluster) {
                        const uint32_t peer = first + (slot + d) % peers;
                        for (uint32_t g = 0; g < groups; ++g) {
                            const uint32_t p = get_write_ptr(x) + (g * 96 + begin) * rows * w1_row;
                            noc_async_write(p, remote(peer, p), cluster * down * rows * w1_row);
                        }
                    }
                    noc_async_write_barrier();
                    for (uint32_t d = cluster; d < peers; d += cluster) {
                        noc_semaphore_inc(remote(first + (slot + d) % peers, sem), 1);
                    }
                }
                noc_async_atomic_barrier();
                stamps.mark(15);
            } else
#endif
            {
                auto destination = [=](uint32_t i) {
#ifdef NEMO_ROTATE_STRIPES
                    return (slot + i) % peers;
#else
                    return i;
#endif
                };
                for (uint32_t g = 0; g < groups; ++g) {
                    uint32_t p = get_write_ptr(x) + (g * kt + slot * count) * rows * tile_row;
                    for (uint32_t i = 0; i < peers; ++i) {
                        const uint32_t dest = destination(i);
#ifdef NEMO_TILED_READOUT
                        if (pass) {
                            // Include a local copy into CB2 alongside peer writes.
                            noc_async_write(
                                get_write_ptr(57) + g * rows * tile_row, remote(first + dest, p), part * rows);
                            continue;
                        }
#endif
                        if (dest != slot) {
                            noc_async_write(p, remote(first + dest, p), part * rows);
                        }
                    }
                }
                noc_async_write_barrier();
                if (!pass) {
                    stamps.mark(15);
                }
                for (uint32_t i = 0; i < peers; ++i) {
                    noc_semaphore_inc(remote(first + destination(i), get_semaphore(2)), 1);
                }
                noc_async_atomic_barrier();
            }
        }
        auto complete = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
#if defined(NEMO_SCATTER_READOUT) || defined(NEMO_PULL_READOUT)
        // The leader's second release follows all 48 write barriers.
        if (!pass) {
            noc_semaphore_wait_min(complete, peers);
        }
#else
        noc_semaphore_wait_min(complete, peers + pass * dk);
#endif
#ifdef NEMO_PREFIX_TILES
        cb_push_back(x, kt * groups - published);
#else
        cb_push_back(x, kt * groups);
#endif
#if defined(NEMO_DEFER_STATE) && !defined(NEMO_TAIL_STATE)
        if (pass) {
            release_state();
        }
#endif
#if defined(NEMO_TILED_READOUT) && !defined(NEMO_SCATTER_READOUT) && !defined(NEMO_PULL_READOUT)
        // Preserve the boundary handshake, overlapping it with W2 startup.
        if (pass) {
            noc_semaphore_wait(ready, 2);
        }
#endif
        stamps.mark(1 + 7 * pass);
#ifdef NEMO_FLUSH_COLS
        // Count the columns cumulatively to keep all in-flight source
        // tiles resident until the final NoC write barrier.
        for (uint32_t c = 0; c < cols; ++c) {
            cb_wait_front(y, (c + 1) * groups);
            stamps.mark(2 + 7 * pass + c);
#ifdef NEMO_EARLY_GATE
            constexpr uint32_t args = gate_args;
            const uint32_t column = pass ? c : (c + get_arg_val<uint32_t>(args)) % up;
#else
            const uint32_t column = c;
#endif
#ifdef NEMO_REBALANCE
            const uint32_t target = pass ? slot * down + c : get_arg_val<uint32_t>(map + 1 + column);
#else
            uint32_t target = slot * cols + column;
#endif
#ifdef NEMO_HEAD_WAVES
            static_assert(users == 16 && up == 5 && peers == 32);
            if (!pass) {
                if (slot >= 16 && c < 2) {
                    target = (slot - 16) * up + c + 3;
                } else if (slot < 16 && c >= 3) {
                    target = (slot + 16) * up + c - 3;
                }
            }
#endif
            if (!pass && target * 32 >= width) {
                continue;
            }
            for (uint32_t u = 0; u < users; ++u) {
                const uint32_t tile = get_read_ptr(y) + c * users * 64 + (u / rows) * rows * 64 + (u % rows) * 32;
#ifdef NEMO_LOCAL_INPUT
                if (!pass) {
                    // Each 784-wide head spans 49 half-faces. A single
                    // output tile can supply two different recipients.
                    for (uint32_t f = 0; f < 2; ++f) {
                        const uint32_t h = (2 * target + f) / 49, pos = (2 * target + f) % 49;
#ifdef NEMO_HEAD_WAVES
                        const uint32_t worker = 3 * u + h % 3, wave = h / 3;
#else
                        const uint32_t worker = 6 * (u / 2) + h, wave = u % 2;
#endif
                        const uint32_t p = get_write_ptr(56) + 2048 * wave + 32 * pos;
                        noc_async_write(tile + f * 32 * rows, remote(recipients + worker, p), 32);
                    }
                    continue;
                }
#endif
#ifdef NEMO_GDP_PUSH
                if (pass) {
                    static_assert(users == 16 && down == 3 && peers == 32 && width == 4704);
                    // The senders' first static CB (19) and the projections'
                    // first static CB (57) begin at the same local address.
                    // Each source owns a disjoint 32-channel slice per row.
                    const uint32_t stage = get_write_ptr(57) + (u / 2) * 6144 + target * 64;
                    const uint64_t peer = remote(7 + (u & 1), stage);
                    noc_async_write_one_packet(tile, peer, 32);
                    noc_async_write_one_packet(tile + 32 * rows, peer + 32, 32);
                    if constexpr (NEMO_GDP_PUSH == 4) {
                        continue;
                    }
                }
#endif
                const uint32_t off = dst + target * 64;
                const uint64_t base = pass ? remote(7 + u, off) : remote(7, off + 2 * u * width);
                noc_async_write(tile, base, 32);
                noc_async_write(tile + 32 * rows, base + 32, 32);
            }
#ifdef NEMO_HEAD_WAVES
            if (!pass && c == (slot < 16 ? 2 : 1)) {
                // The first three heads occupy columns 0..73 of each row.
                // Publish these before the other half of W1 has arrived.
                noc_async_write_barrier();
                for (uint32_t i = 0; i < get_arg_val<uint32_t>(gate_args); ++i) {
                    noc_semaphore_inc(remote(gate_args + 1 + i, get_semaphore(5)), 1);
                }
                noc_async_atomic_barrier();
            }
#endif
#ifdef NEMO_EARLY_GATE
            if (!pass && c == 0 && get_arg_val<uint32_t>(args + 1)) {
                // One completion per local head group after the scalar
                // column has reached the shared projection workspace.
                noc_async_write_barrier();
                for (uint32_t i = 0; i < get_arg_val<uint32_t>(args + 1); ++i) {
                    noc_semaphore_inc(remote(args + 2 + i, get_semaphore(5)), 1);
                }
                noc_async_atomic_barrier();
            }
#endif
        }
#else
        cb_wait_front(y, cols * groups);
        for (uint32_t u = 0; u < users; ++u) {
            const uint32_t tile = get_read_ptr(y) + (u / rows) * rows * 64 + (u % rows) * 32;
            const uint64_t base =
                pass ? remote(7 + u, dst + slot * cols * 64) : remote(7, dst + 2 * u * width + slot * cols * 64);
            for (uint32_t c = 0; c < cols; ++c) {
                if (!pass && (slot * cols + c) * 32 >= width) {
                    break;
                }
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(tile + c * 64 * users + f * 32 * rows, base + c * 64 + f * 32, 32);
                }
            }
        }
#endif
#ifdef NEMO_REBALANCE
        // Avoid stale timing data for an omitted fifth column.
        if (!pass && cols < up) {
            stamps.mark(1 + up);
        }
#endif
        noc_async_write_barrier();
        cb_pop_front(y, cols * groups);
        stamps.mark(7 + 7 * pass);
        noc_semaphore_inc(remote(7, get_semaphore(pass ? 0 : 2)), 1);
        noc_async_atomic_barrier();
    }
#ifdef NEMO_TAIL_STATE
    release_state();
#endif
#ifdef NEMO_PROFILE
    stamps.write(TensorAccessorArgs<6>(), slot);
#endif
}
