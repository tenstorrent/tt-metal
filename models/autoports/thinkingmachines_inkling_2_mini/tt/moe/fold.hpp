// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef INK_MOE_FOLD_PUSH
#if !defined(INK_MOE_PUSH) || defined(INK_MOE_FOLD_ACT) || !defined(INK_MOE_EARLY)
#error "Folded push requires the early one-row compact exchange"
#endif
#include "overlap.hpp"
#endif

// Three selected tokens, each with eight high K-lanes and one
// unmasked low term. A single 32x32 matmul forms all 27 partials.
namespace ink::moe::fold {
// CB61 holds local WO weights in a decoder visit. Reuse the
// retired router score storage via a distinct PACK-to-UNPACK CB.
// Prefill uses CB53 for the timing records.
#ifdef INK_MOE_RESIDENT
constexpr unsigned products = 61;
#else
constexpr unsigned products = 53;
#endif
#ifdef INK_MOE_FOLD_OVERLAP
// The last W13 activation frees both product rings. Each W2 packet
// occupies one complete ring so a new reservation acknowledges the
// last pair before the vector unit reads it. The second ring holds
// the current result while PACK accumulates its predecessor.
struct ProductQueue {
#ifdef INK_MOE_FOLD_COLUMNS
    static constexpr unsigned pages = 4;
#else
    static constexpr unsigned pages = 2;
#endif
    static constexpr unsigned ready = 62;
    unsigned next = products;
    unsigned other() const { return products + ready - next; }
    void begin() const {
        pack_reconfig_data_format(products);
        DataflowBuffer(products).reserve_back(pages);
        DataflowBuffer(ready).reserve_back(pages);
    }
    void submit() const {
        tile_regs_commit();
        tile_regs_wait();
        if (next == products) {
            pack_tile(0, products);
            pack_tile(1, products);
        } else {
            pack_tile(0, ready);
            pack_tile(1, ready);
        }
        tile_regs_release();
        DataflowBuffer(next).push_back(pages);
    }
    uint32_t prior() const {
        DataflowBuffer previous(other());
        previous.wait_front(pages);
        previous.pop_front(pages);
        previous.reserve_back(pages);
        return previous.get_write_ptr() << 4;
    }
    void advance() { next = other(); }
    void finish() const {
        for (unsigned i = 0; i < 2; ++i) {
            DataflowBuffer free_ring(i ? ready : products);
            free_ring.push_back(pages);
            free_ring.wait_front(pages);
            free_ring.pop_front(pages);
        }
    }
};
#endif

inline unsigned length(unsigned code) {
#ifdef INK_MOE_QUADS
    if (code >> 15) {
        return 4;
    }
#endif
    return code >> 10 ? 3 : code >> 5 ? 2 : 1;
}
inline unsigned row(unsigned code, unsigned i) { return ((code >> (5 * i)) & 31) - 1; }

#ifdef TRISC_PACK
// A 32-bit word contains two adjacent BF16 coefficients. Keep one
// coefficient from each K octave in the corresponding matrix row.
template <bool Compact>
__attribute__((noinline)) void expand(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, unsigned code, unsigned tiles) {
    constexpr unsigned vl = 8;
#ifndef INK_MOE_FOLD_SPARSE
    const auto zeros = __riscv_vmv_v_x_u32m2(0, vl);
    const auto cols = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        auto keep = __riscv_vmseq_vx_u32m2_b16(cols, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(zeros, p % 2 ? 0xffff0000u : 0xffffu, keep, vl);
    };
    const auto m0 = mask(0), m1 = mask(1), m2 = mask(2), m3 = mask(3);
    const auto m4 = mask(4), m5 = mask(5), m6 = mask(6), m7 = mask(7);
#endif
    for (unsigned t = 0; t < length(code); ++t) {
        const unsigned input = Compact ? t : row(code, t);
        const unsigned base = (t >> 1) * 256 + (t & 1) * 64;
        for (unsigned off = 0; off < tiles * 512; off += 512) {
            for (unsigned f = 0; f < 256; f += 128) {
#ifdef INK_MOE_FOLD_LINE
                // Compact rows use contiguous face lines. Row exchange
                // also places its nine compact stripes consecutively.
#if defined(INK_MOE_ROWSEND) || defined(INK_MOE_FOLD_FAN)
                const unsigned stripe = Compact ? off / 16 * INK_MOE_LINE_ROWS : off;
#else
                const unsigned stripe = off;
#endif
                const unsigned face = Compact ? f / 16 * INK_MOE_LINE_ROWS : f;
                const uint32_t* p = src + stripe + face + 8 * input;
                constexpr unsigned low_offset = Compact ? 16 * INK_MOE_LINE_ROWS : 256;
#elif defined(INK_MOE_FOLD_COOP)
#if !defined(INK_MOE_FOLD_GRID) || !defined(INK_MOE_FOLD_LOCAL) || INK_MOE_FOLD_COOP < 1 || INK_MOE_FOLD_COOP > 3
#error "Local row-major expansion needs a private input and a separate down projection"
#endif
                // Each face starts eight words after its predecessor.
                // An unexpanded row is 1,152 words in the private cache.
                const uint32_t* p = src + off / 32 + f / 16 + 1152 * input;
                constexpr unsigned low_offset = 16 * 1152;
#else
                const uint32_t* p = src + off + f + 8 * input;
                constexpr unsigned low_offset = 256;
#endif
                uint32_t* q = dst + off + f;
#ifndef INK_MOE_FOLD_SPARSE
                const auto v = __riscv_vle32_v_u32m2(p, vl);
#ifndef INK_MOE_QUADS
                const auto lo = __riscv_vle32_v_u32m2(p + low_offset, vl);
#endif
                auto put = [&](unsigned k, vuint32m2_t m) {
                    __riscv_vse32_v_u32m2(q + base + 8 * k, __riscv_vand_vv_u32m2(v, m, vl), vl);
                };
                put(0, m0);
                put(1, m1);
                put(2, m2);
                put(3, m3);
                put(4, m4);
                put(5, m5);
                put(6, m6);
                put(7, m7);
#else
                // A nonzero moves one output row and one BF16 column
                // for every input coefficient. The second group of
                // eight goes to the same rows, eight columns later.
                const auto* a = reinterpret_cast<const uint16_t*>(p);
                auto* b = reinterpret_cast<uint16_t*>(q + base);
#ifdef INK_MOE_QUADS
                // The last octet can still hold three dense low rows.
                if (t == 3) {
                    __riscv_vse32_v_u32m8(q + base, __riscv_vmv_v_x_u32m8(0, 24), 24);
                }
#endif
                __riscv_vsse16_v_u16m1(b, 34, __riscv_vle16_v_u16m1(a, 8), 8);
                __riscv_vsse16_v_u16m1(b + 8, 34, __riscv_vle16_v_u16m1(a + 8, 8), 8);
#ifndef INK_MOE_QUADS
                const auto lo = __riscv_vle32_v_u32m2(p + low_offset, vl);
#endif
#endif
#ifdef INK_MOE_QUADS
                if (length(code) == 4) {
                    continue;
                }
                const auto lo = __riscv_vle32_v_u32m2(p + low_offset, vl);
#endif
#ifdef INK_MOE_FOLD_ONE
                // One W2 token leaves room for its dense low term
                // just beneath the eight high rows in each upper face.
                // W13 retains its ordinary, full-tile gate layout.
                if constexpr (Compact) {
                    __riscv_vse32_v_u32m2(q + 64, lo, vl);
                } else
#endif
                {
                    __riscv_vse32_v_u32m2(q + 320 + 8 * t, lo, vl);
                }
            }
        }
    }
}

inline vfloat32m4_t add(vfloat32m4_t a, vfloat32m4_t b) { return __riscv_vfadd_vv_f32m4(a, b, 16); }
inline vfloat32m4_t load(const float* p) { return __riscv_vle32_v_f32m4(p, 16); }
inline vfloat32m4_t reduce(const float* p) {
    auto a = add(load(p), load(p + 16));
    auto b = add(load(p + 32), load(p + 48));
    auto c = add(load(p + 64), load(p + 80));
    auto d = add(load(p + 96), load(p + 112));
    return add(add(a, b), add(c, d));
}
__attribute__((noinline)) void gate(
    const float* __restrict__ src, float* __restrict__ dest, unsigned code, unsigned first) {
    for (unsigned ch = 0; ch < 2; ++ch) {
        for (unsigned t = 0; t < length(code); ++t) {
            const unsigned base = (t >> 1) * 512 + (t & 1) * 128;
            for (unsigned f = 0; f < 512; f += 256) {
                const float* p = src + ch * 1024 + f;
                float* q = dest + ch * 1024 + f + 16 * (first + t);
                auto v = reduce(p + base);
                auto lo = load(p + 640 + 16 * t);
                __riscv_vse32_v_f32m4(q, v, 16);
#ifdef INK_MOE_QUADS
                if (length(code) == 4) {
                    continue;
                }
#endif
                __riscv_vse32_v_f32m4(q + 512, lo, 16);
            }
        }
    }
}
__attribute__((noinline)) void accumulate(
    const float* __restrict__ src, float* __restrict__ dest, unsigned offset, unsigned t) {
    const unsigned base = (t >> 1) * 512 + (t & 1) * 128;
    for (unsigned f = 0; f < 512; f += 256) {
        auto v = reduce(src + base + f);
#ifdef INK_MOE_FOLD_ONE
        auto lo = load(src + 128 + f);
#else
        auto lo = load(src + 640 + f + 16 * t);
#endif
        float* q = dest + offset + f;
        auto sum = add(load(q), add(v, lo));
        __riscv_vse32_v_f32m4(q, sum, 16);
    }
}
#ifdef INK_MOE_QUADS
__attribute__((noinline)) void accumulate_dense(
    const float* __restrict__ src, float* __restrict__ dest, unsigned offset, unsigned t, const float* low) {
    const unsigned base = (t >> 1) * 512 + (t & 1) * 128;
    for (unsigned f = 0; f < 512; f += 256) {
        auto v = reduce(src + base + f);
        auto lo = load(low + f + 16 * t);
        float* q = dest + offset + f;
        __riscv_vse32_v_f32m4(q, add(load(q), add(v, lo)), 16);
    }
}
#endif
inline void clear(float* out, unsigned words) {
    const auto zero = __riscv_vfmv_v_f_f32m4(0, 16);
    for (unsigned i = 0; i < words; i += 16) {
        __riscv_vse32_v_f32m4(out + i, zero, 16);
    }
}
#endif

template <bool Compact, unsigned Group, unsigned Columns, unsigned W>
inline void product(
    uint32_t addr,
    unsigned code,
    unsigned weight,
    unsigned dst
#ifdef INK_MOE_FOLD_LINE
    ,
    unsigned pages = Group
#endif
) {
#ifndef INK_MOE_FOLD_LINE
    constexpr unsigned pages = Group;
#endif
    DataflowBuffer x(60);
    x.reserve_back(pages);
#ifdef TRISC_PACK
    expand<Compact>(
        reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(x.get_write_ptr() << 4), code, Group);
#else
    (void)addr;
    (void)code;
#endif
    x.push_back(pages);
    x.wait_front(pages);
    matmul_block_k<true>(60, W, 0, weight, dst, 0, Columns, 1, Group, Group, Columns);
    x.pop_front(pages);
}

#ifdef INK_MOE_FOLD_STREAM
#if !defined(INK_MOE_RESIDENT) || defined(INK_MOE_QUADS)
#error "Pipelined capture requires the full two-page resident product ring"
#endif
// The prefill ring has exactly two pages. Keeping one reservation
// across reductions lets MATH advance without receiving an address
// through the UNPACK mailbox. The producer still waits for a full
// acknowledgement before reading a newly packed tile.
inline void start_products() { DataflowBuffer(products).reserve_back(2); }
inline void end_products() {
    DataflowBuffer tmp(products);
    tmp.push_back(2);
    tmp.wait_front(2);
    tmp.pop_front(2);
}
#endif

// Wait for the actual L1 write, then hand the tile address to PACK.
// The caller retires the scratch after the RVV reads.
template <unsigned Pages>
inline uint32_t capture() {
    DataflowBuffer tmp(products);
    tile_regs_commit();
#ifndef INK_MOE_FOLD_STREAM
    tmp.reserve_back(Pages);
#endif
    tile_regs_wait();
#ifndef INK_MOE_FOLD_STREAM
    pack_reconfig_data_format(products);
#endif
    for (unsigned i = 0; i < Pages; ++i) {
        pack_tile(i, products);
    }
    tile_regs_release();
    tmp.push_back(Pages);
    tmp.wait_front(Pages);
#ifdef INK_MOE_FOLD_STREAM
    static_assert(Pages == 2);
    tmp.pop_front(Pages);
    tmp.reserve_back(Pages);
    return tmp.get_write_ptr() << 4;
#else
    return tmp.get_tile_address(0);
#endif
}
inline void gate_ready(unsigned code, unsigned first) {
    [[maybe_unused]] uint32_t addr = capture<2>();
#ifdef TRISC_PACK
    gate(
        reinterpret_cast<const float*>(addr),
        reinterpret_cast<float*>(DataflowBuffer(62).get_write_ptr() << 4),
        code,
        first);
#else
    (void)code;
    (void)first;
#endif
#ifndef INK_MOE_FOLD_STREAM
    DataflowBuffer(products).pop_front(2);
#endif
}
inline void restore() {
    DataflowBuffer ready(62);
    ready.push_back(2);
    ready.wait_front(2);
    tile_regs_acquire();
    reconfig_data_format_srca(62);
    copy_init(62);
    copy_tile(62, 0, 0);
    copy_tile(62, 1, 1);
    ready.pop_front(2);
}

#ifndef INK_MOE_RESIDENT
#ifdef INK_MOE_FOLD_BOTH
inline void narrow_both(unsigned code, unsigned worker) {
    DataflowBuffer(62).reserve_back(2);
    const auto addr = DataflowBuffer(0).get_tile_address(0);
    DataflowBuffer left(51), right(48);
    reconfig_data_format<SrcOrder::Reverse>(60, 51);
    matmul_block_init<true>(60, 51, 0, 2, 1, 4);
    tile_regs_acquire();
    for (unsigned k = 0; k < 72; k += 4) {
#ifdef INK_MOE_FOLD_BLEND
        const bool shared = worker >= 9 * INK_MOE_WRITER_ROWS;
#else
        constexpr bool shared = true;
#endif
        if (shared && ((worker ^ k / 4) & 1)) {
            right.wait_front(8);
            product<false, 4, 2, 48>(addr + 2048 * k, code, 0, 0);
            right.pop_front(8);
        } else {
            left.wait_front(8);
            product<false, 4, 2, 51>(addr + 2048 * k, code, 0, 0);
            left.pop_front(8);
        }
    }
    gate_ready(code, 0);
    restore();
}
#endif
template <unsigned W>
inline void narrow_gate(unsigned code, [[maybe_unused]] unsigned role) {
    DataflowBuffer(62).reserve_back(2);
    const auto addr = DataflowBuffer(0).get_tile_address(0);
#ifdef INK_MOE_FOLD_BURST
    constexpr unsigned src = W == 1 ? 56 : 57;
    constexpr unsigned step = 8;
#else
    constexpr unsigned src = W;
    [[maybe_unused]] constexpr unsigned step = 4;
#endif
    DataflowBuffer weights(src);
    reconfig_data_format<SrcOrder::Reverse>(60, src);
#ifdef INK_MOE_FOLD_PAIR
    matmul_block_init<true>(60, src, 0, 2, 1, step);
    tile_regs_acquire();
    for (unsigned k = 0; k < 72; k += step) {
#ifdef INK_MOE_FOLD_MATES
        // Roles one and two fetch the even and odd groups locally.
        // Keep K increasing, regardless of the arrival order.
        if (role && ((k / step) & 1) != (role - 1)) {
            DataflowBuffer peer(56);
            peer.wait_front(8);
            product<false, 4, 2, 56>(addr + 2048 * k, code, 0, 0);
            peer.pop_front(8);
        } else
#endif
        {
            weights.wait_front(step * 2);
            product<false, step, 2, src>(addr + 2048 * k, code, 0, 0);
            weights.pop_front(step * 2);
        }
    }
#else
    matmul_block_init<true>(60, W, 0, 1, 1, 8);
    tile_regs_acquire();
    for (unsigned half = 0; half < 2; ++half) {
        for (unsigned k = 0; k < 72; k += 8) {
            weights.wait_front(8);
            product<false, 8, 1, W>(addr + 2048 * k, code, 0, half);
            weights.pop_front(8);
        }
    }
#endif
    gate_ready(code, 0);
    restore();
}
#ifdef INK_MOE_FOLD_ACT
// Expand the common activation once at its source. Peer workers
// consume the same tile directly through their W2 matmuls.
inline void emit_activation([[maybe_unused]] unsigned code) {
    DataflowBuffer scratch(60), out(46);
    // Use the first tile of one complete eight-page slot. Keeping the
    // reservation size fixed preserves the W13 alignment on later waves.
    tile_regs_commit();
    scratch.reserve_back(8);
    tile_regs_wait();
    pack_reconfig_data_format(60);
    pack_tile(0, 60);
    tile_regs_release();
    scratch.push_back(8);
    scratch.wait_front(8);
    [[maybe_unused]] unsigned addr = scratch.get_tile_address(0);
    out.reserve_back(1);
#ifdef TRISC_PACK
    expand<true>(
        reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(out.get_write_ptr() << 4), code, 1);
#endif
    out.push_back(1);
    scratch.pop_front(8);
}
#endif
#ifdef INK_MOE_FOLD_JOIN
inline void apply_pair(
    [[maybe_unused]] const volatile uint32_t* codes,
    [[maybe_unused]] DataflowBuffer& out,
    [[maybe_unused]] unsigned slot,
    [[maybe_unused]] unsigned n,
    [[maybe_unused]] uint32_t src) {
#ifdef TRISC_PACK
    auto* dest = reinterpret_cast<float*>(out.get_write_ptr() << 4);
    for (unsigned i = 0; i < n; ++i) {
        const auto code = codes[slot + i];
        const auto* values = reinterpret_cast<const float*>(src + 4096 * i);
        for (unsigned t = 0; t < length(code); ++t) {
            accumulate(values, dest, 16 * row(code, t), t);
        }
    }
#endif
}
#endif
inline void narrow_down(unsigned wave, unsigned waves, unsigned live) {
    DataflowBuffer meta(50), wt(48), out(16);
#ifndef INK_MOE_FOLD_ACT
#ifdef INK_MOE_FOLD_FAN
    const auto addr = DataflowBuffer(47).get_tile_address(0) + (wave % 2) * 36 * 2048;
#else
    const auto addr = DataflowBuffer(47).get_tile_address(0);
#endif
#endif
    if (!wave) {
        out.reserve_back(1);
#ifdef TRISC_PACK
        clear(reinterpret_cast<float*>(out.get_write_ptr() << 4), 1024);
#endif
    }
#ifdef INK_MOE_FOLD_ACT
    reconfig_data_format<SrcOrder::Reverse>(47, 48);
    matmul_block_init<true>(47, 48, 0, 1, 1, 9);
#else
    reconfig_data_format<SrcOrder::Reverse>(60, 48);
#ifdef INK_MOE_FOLD_SLOT
    matmul_block_init<true>(60, 48, 0, 1, 1, 9);
#else
    matmul_block_init<true>(60, 48, 0, 1, 1, 3);
#endif
#endif
#ifdef INK_MOE_FOLD_OVERLAP
#ifndef INK_MOE_FOLD_JOIN
#error "Delayed W2 capture requires two output slots"
#endif
    ProductQueue queue;
    queue.begin();
#endif
#ifdef INK_MOE_FOLD_KEEP
    const unsigned keep = meta.read_tile_value<uint32_t>(0, 35 + wave);
#endif
#ifdef INK_MOE_FOLD_JOIN
    // Obtain the row-code table once on all three TRISCs. PACK may
    // inspect entries again when retiring the preceding pair.
    const auto* codes = reinterpret_cast<const volatile uint32_t*>(meta.get_tile_address(0)) + 64 + 8 * wave;
#endif
    for (unsigned slot = 0; slot < live; ++slot) {
#ifdef INK_MOE_FOLD_JOIN
        [[maybe_unused]] const unsigned code = codes[slot];
#else
        [[maybe_unused]] const unsigned code = meta.read_tile_value<uint32_t>(0, 64 + 8 * wave + slot);
#endif
#ifdef INK_MOE_FOLD_PUSH
        // The first ordered stripes came from direct writes. W2 can
        // consume them while the writer fetches the remaining rows.
        if constexpr (prefix > pushed) {
            if (slot * 9 == pushed) {
                DataflowBuffer(47).wait_front(prefix);
            }
        }
        if (slot * 9 == prefix) {
            DataflowBuffer(47).wait_front(72);
        }
#endif
        wt.wait_front(9);
#ifdef INK_MOE_FOLD_JOIN
        const unsigned dst = slot & 1;
        if (!dst) {
            tile_regs_acquire();
        }
#else
        constexpr unsigned dst = 0;
        tile_regs_acquire();
#endif
#ifdef INK_MOE_FOLD_ACT
        matmul_block_k<true>(47, 48, slot * 9, 0, dst, 0, 1, 1, 9, 9, 1);
#else
#if defined(INK_MOE_FOLD_LINE) && (defined(INK_MOE_ROWSEND) || defined(INK_MOE_FOLD_FAN))
        constexpr unsigned stride = 128 * INK_MOE_LINE_ROWS;
#else
            constexpr unsigned stride = 2048;
#endif
#ifdef INK_MOE_FOLD_SLOT
        // Each projection occupies one half of CB60. Use the whole
        // ring for the final projection of a wave with an odd tail.
        const unsigned pages = (slot + 1 == live && live % 2) ? 24 : 12;
        product<true, 9, 1, 48>(addr + stride * 9 * slot, code, 0, dst, pages);
#else
            for (unsigned k = 0; k < 9; k += 3) {
#ifdef INK_MOE_FOLD_LINE
                const unsigned pages = (slot + 1 == live && live % 2) ? 8 : 4;
                product<true, 3, 1, 48>(addr + stride * (9 * slot + k), code, k, dst, pages);
#else
                product<true, 3, 1, 48>(addr + stride * (9 * slot + k), code, k, dst);
#endif
            }
#endif
#endif
#ifdef INK_MOE_FOLD_KEEP
        if (!(keep & (1u << slot))) {
            wt.pop_front(9);
        }
#else
        wt.pop_front(9);
#endif
#ifdef INK_MOE_FOLD_JOIN
        if (dst || slot + 1 == live) {
            const unsigned first = slot - dst;
#ifdef INK_MOE_FOLD_OVERLAP
            queue.submit();
            if (first) {
                apply_pair(codes, out, first - 2, 2, queue.prior());
            }
            queue.advance();
#else
            apply_pair(codes, out, first, dst + 1, capture<2>());
            DataflowBuffer(products).pop_front(2);
#endif
        }
#else
        [[maybe_unused]] uint32_t src = capture<1>();
#ifdef TRISC_PACK
        for (unsigned t = 0; t < length(code); ++t) {
            accumulate(
                reinterpret_cast<const float*>(src),
                reinterpret_cast<float*>(out.get_write_ptr() << 4),
                16 * row(code, t),
                t);
        }
#endif
        DataflowBuffer(products).pop_front(1);
#endif
    }
#ifdef INK_MOE_FOLD_OVERLAP
    const unsigned last = (live - 1) & ~1u;
    apply_pair(codes, out, last, live - last, queue.prior());
    queue.finish();
#endif
    if (wave + 1 == waves) {
        out.push_back(1);
    }
}
#endif
}  // namespace ink::moe::fold
