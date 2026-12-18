// SPDX-License-Identifier: Apache-2.0
// One parser per source, one list builder per expert. Bounded storage with a per-worker overflow report.
// Arguments: kernel_args.LISTS_CT / LISTS_RT. CT_T, CT_TX, CT_SP, CT_M, CT_SCRATCH (B, L1), CT_ACCESSORS: the
// TensorAccessorArgs of the RT tensors in order. RT_GRP .. RT_GATES, RT_META, RT_LOOKUP, RT_STATUS: tensor addresses,
// RT_ME, RT_CHIP, RT_CORES + k: core k's NoC x | y << 8 (PAR + N cores; the later fields are + PAR + N).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(CT_T), TX = get_compile_time_arg_val(CT_TX);
    constexpr uint32_t SP = get_compile_time_arg_val(CT_SP), M = get_compile_time_arg_val(CT_M);
    constexpr uint32_t B = get_compile_time_arg_val(CT_SCRATCH), R = 7680, E = 20, K = 12, N = 32;
    constexpr uint32_t CAP = TX / 4 + 16, STR = CAP * 8 + 64;
    constexpr auto a = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    constexpr auto h = TensorAccessorArgs<g.next_compile_time_args_offset()>();
    const auto grp = TensorAccessor(a, get_arg_val<uint32_t>(RT_GRP), 4096);
    const auto x = TensorAccessor(b, get_arg_val<uint32_t>(RT_X), R);
    const auto xb = TensorAccessor(c, get_arg_val<uint32_t>(RT_XB), R);
    const auto ids = TensorAccessor(d, get_arg_val<uint32_t>(RT_IDS), M * 4);
    const auto dst = TensorAccessor(e, get_arg_val<uint32_t>(RT_DST), M * 4);
    const auto cnt = TensorAccessor(f, get_arg_val<uint32_t>(RT_CNT), E * 4);
    const auto back = TensorAccessor(g, get_arg_val<uint32_t>(RT_BACK), (TX + 16) * 4);
    const auto gates = TensorAccessor(h, get_arg_val<uint32_t>(RT_GATES), 64);
    const uint32_t me = get_arg_val<uint32_t>(RT_ME), chip = get_arg_val<uint32_t>(RT_CHIP);
    auto ptr = [](uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); };
    auto remote = [](uint32_t who, uint32_t addr) {
        const uint32_t xy = get_arg_val<uint32_t>(RT_CORES + who);
        return get_noc_addr(xy & 255, xy >> 8, addr);
    };
    auto row = [](uint32_t src, uint32_t t) { return (t / SP * N + src) * SP + t % SP; };
    const uint32_t ready = get_semaphore(0), done = get_semaphore(1);

    // Additional helpers run beside the original expert list builders.
    // Each source parser emits one 24-byte entry per participating token to
    // the assembler for its outgoing link. A slot holds up to eight BF16 gates.
    constexpr uint32_t NS = N + E, NP = 8, PAR = NS + NP;
    constexpr uint32_t W = (T - 1) / TREE_BLOCK + 8;
    constexpr uint32_t segment = 64 + TX / 2 * 24;
    // On long sequences reserve only reachable source slots. A minimum
    // span has at most two X edges or six Y edges in either direction.
    constexpr uint32_t segments = TX > 2432 ? 24 : N;
    auto source_slot = [chip](uint32_t port, uint32_t src) {
        if constexpr (TX <= 2432) {
            return src == chip ? N : src;
        }
        const bool vertical = port >= 4;
        const uint32_t distance = vertical ? src / 4 - chip / 4 : src - chip;
        const uint32_t steps = ((port & 2) ? -distance : distance) & (vertical ? 7 : 3);
        if (!steps || steps > (vertical ? 6u : 2u)) {
            return N;
        }
        return vertical ? (steps - 1) * 4 + src % 4 : (steps - 1) * 8 + src / 4;
    };
    constexpr auto ma = TensorAccessorArgs<h.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    const auto lists = TensorAccessor(ma, get_arg_val<uint32_t>(RT_META + PAR + N), 4096);
    const auto lut = TensorAccessor(la, get_arg_val<uint32_t>(RT_LOOKUP + PAR + N), 4096);
    constexpr auto sa = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const auto status = TensorAccessor(sa, get_arg_val<uint32_t>(RT_STATUS + PAR + N), 64);
    // Fail closed on the host after replay. Finish the collective even when
    // a route does not fit, so other chips never wait on a missing peer.
    auto report = [&](uint32_t error) {
        *ptr(B) = error;
        noc_async_write(B, status.get_noc_addr(me), 64);
        noc_async_write_barrier();
    };
    if (me >= PAR) {
        const uint32_t src = me - PAR;
        constexpr uint32_t lut_base = B + TX * 128, packets = lut_base + 4096;
        const uint32_t row_shift = (chip >> 2) * 4, col_shift = chip & 3;
        const bool same_row = chip / 4 == src / 4, same_col = (chip & 3) == (src & 3);
        noc_async_read(lut.get_noc_addr(src), lut_base, 4096);
        for (uint32_t i = 0; i < TX / 32; ++i) {
            noc_async_read(grp.get_noc_addr(src * (TX / 32) + i), B + i * 4096, 4096);
            if (i % 16 == 15) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t used[NP] = {}, n = 0;
        auto* span = ptr(lut_base);
        for (uint32_t t = 0; t < T; ++t) {
            auto top = ptr(B + t * 128);
            const uint32_t mask = top[28];
            const bool yf = top[29] & 1;
            const uint32_t tie = (((t % SP) * 2654435761u) >> 30) & 1;
            uint32_t xm, ym;
            if (yf) {
                const uint32_t two = mask | (mask >> 2);
                ym = two | (two >> 1);
                xm = (mask >> row_shift) & 15;
            } else {
                const uint32_t half = mask | (mask >> 16);
                const uint32_t both = half | (half >> 8);
                xm = (both | (both >> 4)) & 15;
                ym = mask >> col_shift;
            }
            ym &= 0x11111111u;
            ym = (ym | (ym >> 3)) & 0x03030303u;
            ym = (ym | (ym >> 6)) & 0x000f000fu;
            ym = (ym | (ym >> 12)) & 255;
            const uint32_t x = span[512 + tie * 16 + xm], y = span[tie * 256 + ym];
            if ((!same_row && !(y & 15)) || (!same_col && !(x & 15))) {
                continue;
            }
            const uint32_t dep = (x & 15) + (y & 15);
            const uint32_t path = (yf ? !same_col : same_row) ? x : y;
            const uint32_t kids = ((yf ? same_col : same_row) ? x | y : path) >> 8;
            if (src == chip) {
                // Incoming branches occupy slots 0..3, local assignments follow.
                auto scratch = ptr(packets + t * 64);
                uint32_t m = 4;
                for (uint32_t k = 0; k < 4; ++k) {
                    scratch[k] = kids & (1u << k) ? 0x3f800000 : 0;
                }
#pragma GCC unroll 12
                for (uint32_t k = 0; k < K; ++k) {
                    if (top[16 + k] - chip * E < E && m < K) {
                        scratch[m++] = top[k];
                    }
                }
                for (; m < 16; ++m) {
                    scratch[m] = 0;
                }
                noc_async_write(packets + t * 64, gates.get_noc_addr(t), 64);
                continue;
            }
            const uint32_t link = ((path >> 4) & 3) * 2 + (t & 1);
            auto p = ptr(packets + link * segment + 64 + 24 * used[link]++);
            p[1] = 0;
            // At the last secondary-axis hop the receiver turns back
            // onto the primary axis. Otherwise the row continues straight.
            const uint32_t secondary = yf ? x : y;
            const uint32_t primary = yf ? y : x;
            if ((secondary & 15) == 1 && dep > 1) {
                p[1] |= (1 + ((primary >> 4) & 1)) << 28;
            }
            uint32_t m = 0;
            auto* wt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p + 2);
#pragma GCC unroll 12
            for (uint32_t k = 0; k < K; ++k) {
                if (top[16 + k] - chip * E < E && m < 8) {
                    const uint32_t z = top[k];
                    wt[m++] = (z + 0x7fffu + ((z >> 16) & 1)) >> 16;
                }
            }
            p[1] = (p[1] & 0xf0000000u) | (src * TX + (n + m <= TX ? n : 0));
            n += m;
            p[0] = t | ((t / TREE_BLOCK + 8 - dep) << 16) | (kids << 24) | (m << 28);
        }
        // The home parser has no outgoing packets. Avoid making every
        // assembler wait for all the home gate writes to DRAM.
        if (src == chip) {
            noc_async_write_barrier();
            return;
        }
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t slot = source_slot(i, src);
            if (slot == N) {
                continue;
            }
            const uint32_t start = packets + i * segment;
            *ptr(start) = used[i];
            const uint32_t bytes = 64 + ((used[i] * 24 + 63) & ~63u);
            for (uint32_t offset = 0; offset < bytes; offset += 8192) {
                const uint32_t part = bytes - offset;
                noc_async_write(start + offset, remote(NS + i, B + slot * segment + offset), part < 8192 ? part : 8192);
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < NP; ++i) {
            if (source_slot(i, src) != N) {
                noc_semaphore_inc(remote(NS + i, ready), 1);
            }
        }
        noc_async_atomic_barrier();
        return;
    }
    if (me >= NS) {
        const uint32_t port = me - NS, dir = port / 2;
        constexpr uint32_t output = B + segments * segment;
        auto dest = ptr(output);
        noc_semaphore_wait(ptr(ready), TX <= 2432 ? N - 1 : (port < 4 ? 16 : 24));
        invalidate_l1_cache();
        uint32_t cursors[W] = {};
        for (uint32_t src = 0; src < N; ++src) {
            const uint32_t slot = source_slot(port, src);
            if (slot == N) {
                continue;
            }
            auto* p = ptr(B + slot * segment);
            const uint32_t count = p[0];
            for (uint32_t j = 0; j < count; ++j) {
                ++cursors[(p[16 + j * 6] >> 16) & 255];
            }
        }
        uint32_t total = 0;
        dest[0] = W;
        for (uint32_t k = 0; k < W; ++k) {
            const uint32_t n = cursors[k];
            cursors[k] = 1 + W + 2 * total;
            total += n;
            dest[1 + k] = total;
        }
        // An outgoing port can send straight or turn either way at its
        // neighbor. Both ends visit each such subset in (source, t) order.
        uint32_t sent[3 * W], received[4 * W];
        auto transit = [](uint32_t d, uint32_t kind, uint32_t lane, uint32_t rank) {
            const uint32_t straight = d < 2 ? TREE_X : TREE_Y;
            const uint32_t turn = d < 2 ? TREE_XTURN : TREE_YTURN;
            const uint32_t start = kind == 0 ? 0 : straight + (kind - 1) * turn;
            return 0x40000000u | ((rank + start) * 8 + d * 2 + lane);
        };
        // Each cursor already contains its link, starting slot and transit flag.
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t first = transit(dir, i, port & 1, 0);
            for (uint32_t k = 0; k < W; ++k) {
                sent[i * W + k] = first;
            }
        }
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t first = transit(i, i == dir ? 0 : 1 + (dir & 1), port & 1, 0);
            for (uint32_t k = 0; k < W; ++k) {
                received[i * W + k] = first;
            }
        }
        uint32_t error = 0;
        auto reserve = [&](uint32_t& cursor, uint32_t d, uint32_t kind) {
            const uint32_t straight = d < 2 ? TREE_X : TREE_Y;
            const uint32_t turn = d < 2 ? TREE_XTURN : TREE_YTURN;
            if ((cursor & 0x3fffffffu) / 8 >= straight + kind * turn) {
                error |= 1;
                return transit(d, kind, port & 1, 0);
            }
            uint32_t slot = cursor;
            cursor += 8;
            return slot;
        };
        uint32_t off = 1 + W + 2 * total;
        constexpr uint32_t limit = TREE_PAGES * 1024;
        if (off > limit) {
            error |= 2;
        }
        for (uint32_t src = 0; src < N && !error; ++src) {
            const uint32_t slot = source_slot(port, src);
            if (slot == N) {
                continue;
            }
            auto* p = ptr(B + slot * segment);
            const uint32_t count = p[0];
            for (uint32_t j = 0; j < count; ++j) {
                auto q = p + 16 + j * 6;
                const uint32_t v = q[0], t = v & 65535, wave = (v >> 16) & 255;
                const uint32_t rec = cursors[wave], begin = off;
                cursors[wave] += 2;
                if (off + 2 * ((v >> 28) + 4) > limit) {
                    error |= 2;
                    break;
                }
                const uint32_t kind = q[1] >> 28;
                const uint32_t addr = q[1] & 0xfffffff;
                dest[rec] = wave == t / TREE_BLOCK + 7 ? t * K + dir : reserve(sent[kind * W + wave], dir, kind);
                auto* wt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(q + 2);
                for (uint32_t i = 0; i < v >> 28; ++i) {
                    dest[off++] = addr + i;
                    dest[off++] = uint32_t(wt[i]) << 16;
                }
                for (uint32_t mask = (v >> 24) & 15; mask; mask &= mask - 1) {
                    const uint32_t d = __builtin_ctz(mask);
                    dest[off++] = reserve(received[d * W + wave], d, d == dir ? 0 : 1 + (dir & 1));
                    dest[off++] = 0x3f800000;
                }
                dest[rec + 1] = begin | ((off - begin) << 23);
            }
        }
        if (error) {
            // No packets on this port. Wave acknowledgements still run.
            for (uint32_t k = 0; k < W; ++k) {
                dest[1 + k] = 0;
            }
        }
        for (uint32_t i = 0; i < TREE_PAGES; ++i) {
            noc_async_write(output + i * 4096, lists.get_noc_addr(port * TREE_PAGES + i), 4096);
        }
        noc_async_write_barrier();
        report(error);
        return;
    }

    if (me < N) {
        constexpr uint32_t buf = B + TX * 128, meta = buf + E * STR, tmp = meta + (TX + 16) * 4;
        for (uint32_t i = 0; i < TX / 32; ++i) {
            noc_async_read(grp.get_noc_addr(me * (TX / 32) + i), B + i * 4096, 4096);
            if (i % 16 == 15) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < E; ++j) {
            ptr(buf + j * STR)[0] = 0;
        }
        uint32_t n = 0, overflow = 0;
        for (uint32_t t = 0; t < T; ++t) {
            auto top = ptr(B + t * 128);
            uint32_t home_slot = 4;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t expert = top[16 + k], j = expert - chip * E;
                if (j >= E) {
                    continue;
                }
                auto p = ptr(buf + j * STR);
                uint32_t q = p[0];
                if (n >= TX || q >= CAP || home_slot >= K) {
                    overflow = 1;
                    continue;
                }
                p[0] = q + 1;
                p[16 + 2 * q] = row(me, t);
                p[17 + 2 * q] = me * TX + n;
                ptr(meta)[n++] = t * K + home_slot++;
            }
        }
        {
            ptr(meta)[TX] = n;
            ptr(meta)[TX + 1] = overflow;
            noc_async_write(meta, back.get_noc_addr(me), (TX + 16) * 4);
        }
        for (uint32_t j = 0; j < E; ++j) {
            auto p = ptr(buf + j * STR);
            p[1] = overflow;
            noc_async_write(buf + j * STR, remote(N + j, B + me * STR), 64 + ((p[0] + 7) / 8) * 64);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < E; ++j) {
            noc_semaphore_inc(remote(N + j, ready), 1);
        }
        noc_async_atomic_barrier();
        report(overflow);
        // Refresh home slots every invocation, including trace replay.
        for (uint32_t t = me; t < TX; t += N) {
            noc_async_read(x.get_noc_addr(t), tmp, R);
            noc_async_read_barrier();
            noc_async_write(tmp, xb.get_noc_addr(row(chip, t)), R);
            noc_async_write_barrier();
        }
    } else {
        uint32_t j = me - N, n = 0, bad = 0;
        constexpr uint32_t li = B + N * STR, ld = li + 4 * M, counts = ld + 4 * M;
        noc_semaphore_wait(ptr(ready), N);
        for (uint32_t src = 0; src < N; ++src) {
            auto p = ptr(B + src * STR);
            bad |= p[1];
            uint32_t m = p[0];
            for (uint32_t q = 0; q < m; ++q) {
                if (n == M) {
                    bad = 1;
                    break;
                }
                ptr(li)[n] = p[16 + 2 * q];
                ptr(ld)[n] = p[17 + 2 * q];
                ++n;
            }
        }
        for (uint32_t q = n; q % 32; ++q) {
            ptr(li)[q] = row(chip, T);
            ptr(ld)[q] = N * TX;
        }
        uint32_t bytes = ((n + 31) / 32) * 128;
        if (bytes) {
            noc_async_write(li, ids.get_noc_addr(j), bytes);
            noc_async_write(ld, dst.get_noc_addr(j), bytes);
        }
        noc_inline_dw_write(remote(N, counts + j * 4), bad ? 0 : n);
        noc_async_write_barrier();
        noc_semaphore_inc(remote(N, done), 1);
        noc_async_atomic_barrier();
        report(bad);
        if (j == 0) {
            noc_semaphore_wait(ptr(done), E);
            noc_async_write(counts, cnt.get_noc_addr(0), E * 4);
            noc_async_write_barrier();
        }
    }
}
