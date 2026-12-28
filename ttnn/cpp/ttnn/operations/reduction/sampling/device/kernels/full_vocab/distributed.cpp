// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>

#include "math.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

using namespace radix;

// Each launch compiles one stage. Each worker reads one slice of a row and
// writes a summary to DRAM. The next stage reads all workers' summaries.
//   Short (0, 5, 6): merge local top-k lists, draw, then publish the token.
//   General (0 through 6): count scores, find the top-k cutoff, sum weights,
//   resolve top-p, then find and publish the selected token.
// A page groups scores with the same high byte of their ordered BF16 key.
// Workers keep token IDs linked by score so a draw can resolve ties without
// moving the full vocabulary across the mesh.
//
// Stable order is chip, then worker within each row. Each worker owns a
// contiguous tile range. All replicas see the same gathered summaries.
constexpr u32 stage = get_compile_time_arg_val(0);
constexpr u32 width = get_compile_time_arg_val(1);
constexpr u32 vocab = get_compile_time_arg_val(2);
constexpr u32 workers = get_compile_time_arg_val(3);
constexpr u32 chips = get_compile_time_arg_val(4);
constexpr u32 in_words = get_compile_time_arg_val(5);
constexpr u32 out_words = get_compile_time_arg_val(6);
constexpr u32 parts = workers * chips;
constexpr u32 meta = 256;
// Each BF16 pattern has one packed count and last-token index in L1.
constexpr u32 histogram_bytes = (1u << 16) * sizeof(u32);
// DRAM totals store 256 64-bit page masses and one aligned bitmap block.
constexpr u32 mass_words = 256 * 2;
constexpr u32 totals_words = mass_words + 16;
constexpr u32 totals_bytes = totals_words * sizeof(u32);
using Words = LOCAL u32*;

inline u64 load64(Words p) { return p[0] | (static_cast<u64>(p[1]) << 32); }
inline void store64(Words p, u64 x) {
    p[0] = x;
    p[1] = x >> 32;
}
// Within one negative page, larger low bytes represent smaller scores.
// Fine words contain the count in bits 0..15 and last local ID in 16..31.
constexpr u32 max_span = ((width / 32 + workers - 1) / workers) * 32;
constexpr u32 link_pages = (max_span + 511) / 512;
static_assert(max_span <= 65535);
inline u32 suffix(u32 h, u32 low) { return h < 128 ? 255 - low : low; }
inline u32 count(Words src, u32 bin) {
    u32 n = 0;
    for (u32 j = 0; j < parts; ++j) {
        n += src[j * in_words + bin] & 0xffffu;
    }
    return n;
}
inline void record(u32 raw, u32 i, Words fine, Words coarse, LOCAL u16* links) {
    if (raw == 0x8000) {
        raw = 0;
    }
    const u32 word = fine[raw];
    links[i] = word >> 16;
    fine[raw] = (i << 16) + ((word & 65535) + 1);
    coarse[raw >> 8] = coarse[raw >> 8] + 1;
}

inline u64 mass(Words src, u32 hi) {
    u64 sum = 0;
    for (u32 j = 0; j < parts; ++j) {
        sum += load64(src + j * in_words + 2 * hi);
    }
    return sum;
}

#include "shortlist.hpp"
constexpr bool short_mode = get_compile_time_arg_val(8);

// lowbias32, as in the Gumbel kernel. The same seed and draw counter
// must give every worker and mesh replica the same uniform draw.
inline u32 draw_bits(u32 seed, u32 counter) {
    u32 x = seed + counter * 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<9>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<u32>(0), 2048);
    const auto cfg_t = TensorAccessor(b, get_arg_val<u32>(1), 64);
    const auto hist = TensorAccessor(c, get_arg_val<u32>(2), 1024);
    const auto src_t = TensorAccessor(d, get_arg_val<u32>(3), 4 * in_words);
    const auto dst_t = TensorAccessor(e, get_arg_val<u32>(4), 4 * out_words);
    const auto totals = TensorAccessor(f, get_arg_val<u32>(5), totals_bytes);
    const u32 unit = get_arg_val<u32>(6);
    const u32 rank = get_arg_val<u32>(7);
    const u32 r = unit / workers;
    const u32 lane = unit % workers;
    const u32 part = rank * workers + lane;
    const u32 first = width / 32 * lane / workers;
    const u32 end = width / 32 * (lane + 1) / workers;
    const u32 base = rank * width + 32 * first;
    const u32 size = base >= vocab ? 0 : std::min(vocab - base, 32u * (end - first));
    const Noc noc;
    // One reserved page backs all local workspaces for the lifetime of this stage.
    CircularBuffer cb(get_compile_time_arg_val(7));
    cb.reserve_back(1);
    const u32 addr = (cb.get_write_ptr() + 63) & ~63u;
    const u32 dst_addr = addr + control::workspace_bytes;
    const u32 src_addr = dst_addr + 4 * out_words;
    const u32 scratch = src_addr + (stage == 0 ? 1024 : 4 * parts * in_words);
    const u32 start = scratch + histogram_bytes + (r % 2) * 32;
    Words cfg = reinterpret_cast<Words>(addr);
    Words dst = reinterpret_cast<Words>(dst_addr);
    Words src = reinterpret_cast<Words>(src_addr);
    Words fine = reinterpret_cast<Words>(scratch);
    const u32 link_addr = scratch + histogram_bytes + max_span * 4 + 64;
    const u32 link_page = (short_mode ? 0 : workers * 32 * 256) + unit * link_pages;
    auto* links = reinterpret_cast<LOCAL u16*>(link_addr);
    auto* row = reinterpret_cast<LOCAL u16*>(start);

    const CoreLocalMem<u32> cfg_mem(addr), dst_mem(dst_addr), src_mem(src_addr), fine_mem(scratch);
    const CoreLocalMem<u16> row_mem(start), link_mem(link_addr);
    noc.async_read(cfg_t, cfg_mem, 64, {.page_id = r}, {});
    if constexpr (stage == 2 || stage == 4 || stage == 5) {
        for (u32 j = 0; j < 32; ++j) {
            noc.async_read(cfg_t, cfg_mem, 64, {.page_id = 32 + j}, {.offset_bytes = 64 + 64 * j});
        }
    }
    if constexpr (stage != 0) {
        for (u32 j = 0; j < chips; ++j) {
            for (u32 w = 0; w < workers; ++w) {
                const u32 page = (j * 32 + r) * workers + w;
                noc.async_read(
                    src_t,
                    src_mem,
                    4 * in_words,
                    {.page_id = page},
                    {.offset_bytes = (j * workers + w) * 4 * in_words});
            }
        }
    }
    noc.async_read_barrier();
    const bool greedy = cfg[control::inverse_temperature] == 0 || cfg[control::top_k] == 1;
    const u32 k = !short_mode && cfg[control::top_k] >= vocab ? 0 : cfg[control::top_k];
    const u32 p_bits = cfg[control::top_p_bits];
    const u32 u = draw_bits(cfg[control::seed], cfg[control::counter]);
    for (u32 i = 0; i < out_words; ++i) {
        dst[i] = 0;
    }

    // 0: count BF16 keys. Only initialized fine pages are written to local
    // DRAM. Unoccupied pages must never be consumed on subsequent replays.
    if constexpr (stage == 0) {
        u32 best = 0, id = invalid, bad = cfg[control::inactive];
        if (!bad) {
            if (!greedy) {
                // Zero local counters by DMA, without scalar stores per bin.
                noc.async_write_zeros(fine_mem, histogram_bytes);
            }
            const u32 offset = (r / 16) * 1024 + (r % 16) * 32;
            for (u32 t = first; t < end; ++t) {
                const u32 row_offset = (t - first) * 128;
                noc.async_read(x, row_mem, 32, {.page_id = t, .offset_bytes = offset}, {.offset_bytes = row_offset});
                noc.async_read(
                    x, row_mem, 32, {.page_id = t, .offset_bytes = offset + 512}, {.offset_bytes = row_offset + 64});
                if ((t & 127) == 127) {
                    noc.async_read_barrier();
                }
            }
            noc.async_read_barrier();
            if (!greedy) {
                noc.write_zeros_l1_barrier();
            }
            if (greedy) {
                for (u32 offset = 0; offset < size; offset += 16) {
                    if (below_cut(row, offset, size, best)) {
                        continue;
                    }
                    for (u32 i = offset; i < offset + 16 && i < size; ++i) {
                        const u32 bval = row[offset + i];
                        if (bval == 0xff80) {
                            continue;
                        }
                        if ((bval & 0x7f80) == 0x7f80) {
                            bad = 1;
                            break;
                        }
                        const u32 s = key(bval);
                        if (s > best) {
                            best = s;
                            id = base + i;
                        }
                    }
                }
            } else if constexpr (short_mode) {
                if (!k || k > 64) {
                    bad = 1;
                } else {
                    shortlist(row, size, k, src, fine, links, dst);
                    bad = dst[0];
                }
            } else {
                // Score bits index local counts directly. Apply the radix
                // transformation only to the 256 page totals, once per page.
                Words raw_counts = src;
                for (u32 j = 0; j < 256; ++j) {
                    raw_counts[j] = 0;
                }
                u32 i = 0;
                for (; i + 16 <= size; i += 16) {
                    auto* face = row + i * 2;
#pragma GCC unroll 16
                    for (u32 j = 0; j < 16; ++j) {
                        record(face[j], i + j, fine, raw_counts, links);
                    }
                }
                for (; i < size; ++i) {
                    record(at(row, i), i, fine, raw_counts, links);
                }
                for (u32 j = 0x7f80; j <= 0x7fff; ++j) {
                    bad |= fine[j];
                }
                for (u32 j = 0xff81; j <= 0xffff; ++j) {
                    bad |= fine[j];
                }
                raw_counts[255] = raw_counts[255] - (fine[0xff80] & 65535);
                fine[0xff80] = 0;
                for (u32 h = 0; h < 256; ++h) {
                    const u32 raw_h = h < 128 ? 255 - h : h - 128;
                    if (!raw_counts[raw_h]) {
                        continue;
                    }
                    dst[h] = raw_counts[raw_h];
                    noc.async_write(fine_mem, hist, 1024, {.offset_bytes = raw_h * 1024}, {.page_id = unit * 256 + h});
                    best = h * 256;
                }
                const u32 h = best >> 8;
                if (dst[h]) {
                    const u32 raw_h = h < 128 ? 255 - h : h - 128;
                    for (int j = 255; j >= 0; --j) {
                        if (fine[raw_h * 256 + suffix(h, j)]) {
                            best += j;
                            break;
                        }
                    }
                }
            }
            if (!greedy && !bad) {
                for (u32 j = 0; j < (size + 511) / 512; ++j) {
                    noc.async_write(link_mem, hist, 1024, {.offset_bytes = j * 1024}, {.page_id = link_page + j});
                }
            }
        }
        if constexpr (short_mode) {
            dst[0] = bad;
            if (greedy) {
                dst[2] = best;
                dst[3] = id;
            }
        } else {
            dst[meta] = best;
            dst[meta + 1] = id;
            dst[meta + 2] = bad;
        }
    }

    // 1: reduce maxima in token order, select the high byte of kth score.
    // Forward local counts of that byte and the occupied-page bitmap.
    if constexpr (stage == 1) {
        u32 best = 0, id = invalid, bad = 0;
        for (u32 j = 0; j < parts; ++j) {
            Words v = src + j * in_words + meta;
            if (v[0] > best) {
                best = v[0];
                id = v[1];
            }
            bad |= v[2];
        }
        dst[meta] = best;
        dst[meta + 1] = bad ? invalid : id;
        dst[meta + 2] = bad || !best;
        if (!greedy && best && !bad) {
            for (u32 h = 0; h < 256; ++h) {
                if (src[part * in_words + h]) {
                    dst[meta + 8 + h / 32] = dst[meta + 8 + h / 32] | (1u << (h % 32));
                }
            }
            if (k) {
                u32 left = k;
                for (int h = best >> 8; h >= 0; --h) {
                    u32 n = count(src, h);
                    if (n < left) {
                        left -= n;
                        continue;
                    }
                    dst[meta + 3] = h;
                    dst[meta + 4] = left;
                    if (src[part * in_words + h]) {
                        noc.async_read(hist, dst_mem, 1024, {.page_id = unit * 256 + h}, {});
                        noc.async_read_barrier();
                    }
                    break;
                }
            }
        }
    }

    // 2: include all ties at the kth score and compute per-page weights.
    // Each worker reads only occupied pages at or above the cutoff.
    if constexpr (stage == 2) {
        const u32 best = src[meta];
        dst[mass_words] = best;
        dst[mass_words + 1] = src[meta + 1];
        dst[mass_words + 2] = src[meta + 2];
        if (!greedy && !src[meta + 2]) {
            u32 lo = 0, left = src[meta + 4];
            if (left) {
                for (int b0 = 255; b0 >= 0; --b0) {
                    u32 n = count(src, suffix(src[meta + 3], b0));
                    if (n >= left) {
                        lo = src[meta + 3] * 256 + b0;
                        break;
                    }
                    left -= n;
                }
            }
            dst[mass_words + 3] = lo;
            Words bits = src + part * in_words + meta + 8;
            for (u32 h = lo >> 8; h <= (best >> 8); ++h) {
                if (bits[h / 32] & (1u << (h % 32))) {
                    noc.async_read(hist, fine_mem, 1024, {.page_id = unit * 256 + h}, {.offset_bytes = h * 1024});
                }
            }
            noc.async_read_barrier();
            for (u32 h = lo >> 8; h <= (best >> 8); ++h) {
                if (!(bits[h / 32] & (1u << (h % 32)))) {
                    continue;
                }
                u64 sum = 0;
                for (u32 s = (h * 256 > lo ? h * 256 : lo); s < (h + 1) * 256 && s <= best; ++s) {
                    u32 n = fine[s ^ (h < 128 ? 255u : 0u)] & 65535;
                    if (n) {
                        sum += n * adjusted(s, best, cfg);
                    }
                }
                store64(dst + 2 * h, sum);
            }
        }
    }
    // 3: combine page masses. Carry local counts only for the top-p page.
    if constexpr (stage == 3) {
        const u32 best = src[mass_words], lo = src[mass_words + 3];
        dst[meta] = best;
        dst[meta + 1] = src[mass_words + 1];
        dst[meta + 2] = src[mass_words + 2];
        dst[meta + 3] = lo;
        if (!greedy && !src[mass_words + 2]) {
            u64 total = 0;
            for (u32 h = 0; h < 256; ++h) {
                const u64 m = mass(src, h);
                store64(fine + 2 * h, m);
                total += m;
            }
            for (u32 i = mass_words; i < totals_words; ++i) {
                fine[i] = 0;
            }
            for (u32 h = 0; h < 256; ++h) {
                if (load64(src + part * in_words + 2 * h)) {
                    fine[mass_words + h / 32] = fine[mass_words + h / 32] | (1u << (h % 32));
                }
            }
            noc.async_write(fine_mem, totals, totals_bytes, {}, {.page_id = unit});
            store64(dst + meta + 4, total);
            if (p_bits && total) {
                u64 target = nucleus_index(total, p_bits);
                for (int h = best >> 8; h >= 0; --h) {
                    u64 m = load64(fine + 2 * h);
                    if (target >= m) {
                        target -= m;
                        continue;
                    }
                    dst[meta + 6] = h;
                    store64(dst + meta + 8, target);
                    if (load64(src + part * in_words + 2 * h)) {
                        noc.async_read(hist, dst_mem, 1024, {.page_id = unit * 256 + h}, {});
                        noc.async_read_barrier();
                    }
                    break;
                }
            }
        }
    }

    // 4: resolve the top-p boundary, including the minimum number of
    // equal scores needed. Select a page using the shared uniform.
    if constexpr (stage == 4) {
        const u32 best = src[meta], lo = src[meta + 3];
        for (u32 i = 0; i < 4; ++i) {
            dst[meta + i] = src[meta + i];
        }
        if (!greedy && !src[meta + 2]) {
            noc.async_read(totals, fine_mem, totals_bytes, {.page_id = unit}, {});
            u64 total = load64(src + meta + 4), keep = total;
            if (p_bits && total) {
                const u32 h = src[meta + 6];
                u64 target = load64(src + meta + 8);
                for (int b0 = 255; b0 >= 0; --b0) {
                    u32 s = 256 * h + b0;
                    if (s < lo) {
                        break;
                    }
                    const u32 n = count(src, suffix(h, b0));
                    if (!n) {
                        continue;
                    }
                    const u64 w = adjusted(s, best, cfg);
                    if (target >= w * n) {
                        target -= w * n;
                        continue;
                    }
                    keep = nucleus_index(total, p_bits) - target + w * (copies(target, w, n) + 1);
                    break;
                }
            }
            noc.async_read_barrier();
            u64 draw = fraction(keep, u);
            if (!keep) {
                dst[meta + 2] = 1;
            }
            for (int h = best >> 8; h >= 0; --h) {
                u64 m = load64(fine + 2 * h);
                if (draw >= m) {
                    draw -= m;
                    continue;
                }
                dst[meta + 6] = h;
                store64(dst + meta + 8, draw);
                if (fine[mass_words + h / 32] & (1u << (h % 32))) {
                    noc.async_read(hist, dst_mem, 1024, {.page_id = unit * 256 + h}, {});
                    noc.async_read_barrier();
                }
                break;
            }
        }
    }

    // 5: only the partition containing the requested occurrence follows
    // links. A unique score or the last tied ID needs no extra reads.
    if constexpr (stage == 5) {
        dst[0] = invalid;
        u32 selected = 0, ordinal = 0;
        if constexpr (short_mode) {
            if (greedy) {
                u32 best = 0, bad = 0;
                for (u32 j = 0; j < parts; ++j) {
                    Words v = src + j * in_words;
                    bad |= v[0];
                    if (v[2] > best) {
                        best = v[2];
                        dst[0] = v[3];
                    }
                }
                if (bad) {
                    dst[0] = invalid;
                }
            } else if (k && k <= 64) {
                selected = merge_lists(src, fine, cfg, part, k, p_bits, u, ordinal);
            }
        } else if (greedy) {
            dst[0] = src[meta + 1];
        } else if (!src[meta + 2]) {
            const u32 best = src[meta], lo = src[meta + 3], h = src[meta + 6];
            u64 draw = load64(src + meta + 8);
            for (int b0 = 255; b0 >= 0; --b0) {
                const u32 s = 256 * h + b0;
                if (s < lo) {
                    break;
                }
                const u32 n = count(src, suffix(h, b0));
                if (!n) {
                    continue;
                }
                const u64 w = adjusted(s, best, cfg);
                if (draw >= w * n) {
                    draw -= w * n;
                    continue;
                }
                ordinal = copies(draw, w, n);
                u32 preceding = 0;
                const u32 low = suffix(h, b0);
                for (u32 j = 0; j < part; ++j) {
                    preceding += src[j * in_words + low] & 65535;
                }
                const u32 word = src[part * in_words + low], local_n = word & 65535;
                if (ordinal >= preceding && ordinal - preceding < local_n) {
                    ordinal -= preceding;
                    selected = word;
                }
                break;
            }
        }
        if (selected) {
            const u32 word = selected, local_n = word & 65535;
            u32 idx = word >> 16;
            if (local_n == size) {
                idx = ordinal;
            } else if (ordinal + 1 < local_n) {
                for (u32 j = 0; j < (size + 511) / 512; ++j) {
                    noc.async_read(hist, fine_mem, 1024, {.page_id = link_page + j}, {.offset_bytes = j * 1024});
                }
                noc.async_read_barrier();
                auto* prev = reinterpret_cast<LOCAL u16*>(scratch);
                for (u32 j = local_n - 1; j > ordinal; --j) {
                    idx = prev[idx];
                }
            }
            dst[0] = base + idx;
        }
    }
    // 6: replicate the ID and advance only the successful random rows.
    if constexpr (stage == 6) {
        u32 id = invalid;
        for (u32 j = 0; j < parts; ++j) {
            if (src[j * in_words] < id) {
                id = src[j * in_words];
            }
        }
        // Feedback goes straight to the embedding lookup. Never publish an
        // out-of-vocabulary address, even for an invalid or inactive row.
        const bool valid = !cfg[control::inactive] && id < vocab;
        cfg[control::invalid_score] = !cfg[control::inactive] && !valid;
        if (!greedy && valid) {
            cfg[control::counter] = cfg[control::counter] + 1;
        }
        noc.async_write(cfg_mem, cfg_t, 64, {}, {.page_id = r});
        dst[r] = valid ? id : 0;
        noc.async_write(dst_mem, dst_t, 4, {.offset_bytes = 4 * r}, {.page_id = 0, .offset_bytes = 4 * r});
    } else {
        noc.async_write(dst_mem, dst_t, 4 * out_words, {}, {.page_id = unit});
    }
    noc.async_write_barrier();
}
