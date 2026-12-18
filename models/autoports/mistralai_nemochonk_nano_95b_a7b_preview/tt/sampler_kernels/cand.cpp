// SPDX-License-Identifier: Apache-2.0
// Sampler candidate stage (sampler_fast.CandidateStage): one program replacing TTSampling's global-index ops
// (typecast, add device offsets, to_memory_config, untilize), _apply_min_p (with the bound watch) and
// _adjust_values_for_tiebreak, on the gathered candidates [32 rows, C = shards x K] of one chip (all chips run the
// same program on their replicated copies).
//
// One worker per row: BRISC and NCRISC of 16 cores. Per row r:
//   max      m = max_c v[c] (bf16, exact)
//   min_p    t = f32(m) + off[r]; v[c] < t -> -inf, counted (n_below); watch: steps[r] += watch[r],
//            hits[r] += watch[r] if n_below <= C - K (fewer than K candidates passed: TTSampling's "may bite" test)
//   tie      greedy rows (greedy[r] = 1): among the candidates equal to m, the lowest global index gets
//            m + (|m| 2^-6 + 1e-30) (bf16 steps as TTSampling), so ttnn.sampling's argmax picks it
//   indices  out_idx[r, c] = idx[r, c] + (c / K) * shard_width (uint32, row major)
// Inputs (DRAM interleaved): vals bf16 TILE [32, C]; idx uint16 or uint32 TILE [32, C]; off, watch, steps, hits fp32
// TILE [32, 1]; greedy bf16 TILE [32, 1]. Outputs: out_vals bf16 TILE [32, C]; out_idx uint32 ROW_MAJOR [32, C];
// steps / hits updated in place (element (r, 0) only).
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t A = 64;  // DRAM read alignment (Blackhole)

FORCE_INLINE float f32(uint32_t b) {
    union {
        uint32_t u;
        float f;
    } x{b};
    return x.f;
}
FORCE_INLINE uint32_t bits(float f) {
    union {
        float f;
        uint32_t u;
    } x{f};
    return x.u;
}
FORCE_INLINE float bf(uint16_t b) { return f32(uint32_t(b) << 16); }
// float -> bf16, round to nearest even (finite inputs)
FORCE_INLINE uint16_t to_bf(float f) {
    const uint32_t u = bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// order-preserving key of a bf16 (non-NaN): larger value -> larger key; +0 and -0 map to the same key
FORCE_INLINE uint32_t key(uint16_t b) {
    if ((b & 0x7FFFu) == 0) {
        return 0x8000u;
    }
    return (b & 0x8000u) ? (0xFFFFu - b) : (b | 0x8000u);
}

// byte offset of element (r, c) of a 32x32 tile with `eb`-byte elements, and of the 64 B aligned chunk holding it
FORCE_INLINE uint32_t elem_off(uint32_t r, uint32_t c, uint32_t eb) {
    return (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * eb;
}
}  // namespace

void kernel_main() {
    uint32_t i = 0;
    const uint32_t vals_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t ib = get_common_arg_val<uint32_t>(i++);  // index element bytes: 2 or 4
    const uint32_t CT = get_common_arg_val<uint32_t>(i++);  // candidate tiles per row (C / 32)
    const uint32_t off_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t watch_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t steps_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t hits_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t greedy_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t out_vals_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t out_idx_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t shard_width = get_common_arg_val<uint32_t>(i++);
    const uint32_t K = get_common_arg_val<uint32_t>(i++);
    const uint32_t r = get_arg_val<uint32_t>(0);
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(1);
    const uint32_t C = CT * 32;

    const InterleavedAddrGen<true> gv = {.bank_base_address = vals_addr, .page_size = 2048};
    const InterleavedAddrGen<true> gi = {.bank_base_address = idx_addr, .page_size = 1024 * ib};
    const InterleavedAddrGen<true> gov = {.bank_base_address = out_vals_addr, .page_size = 2048};
    const InterleavedAddrGen<true> goi = {.bank_base_address = out_idx_addr, .page_size = C * 4};
    const InterleavedAddrGen<true> goff = {.bank_base_address = off_addr, .page_size = 4096};
    const InterleavedAddrGen<true> gw = {.bank_base_address = watch_addr, .page_size = 4096};
    const InterleavedAddrGen<true> gs = {.bank_base_address = steps_addr, .page_size = 4096};
    const InterleavedAddrGen<true> gh = {.bank_base_address = hits_addr, .page_size = 4096};
    const InterleavedAddrGen<true> gg = {.bank_base_address = greedy_addr, .page_size = 2048};

    // scratch layout: [vals chunks CT*2*64][idx chunks CT*2*64][5 x 64 column chunks][out vals CT*2*32][out idx C*4]
    const uint32_t s_vals = scr;
    const uint32_t s_idx = s_vals + CT * 2 * A;
    const uint32_t s_col = s_idx + CT * 2 * A;
    const uint32_t s_ov = s_col + 5 * A;
    const uint32_t s_oi = s_ov + CT * 2 * 32;

    // reads: row r's two 16-element halves of every candidate tile (64 B aligned chunks), and its column entries
    for (uint32_t t = 0; t < CT; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t ov = elem_off(r, 16 * h, 2) & ~(A - 1);
            noc_async_read(gv.get_noc_addr(t, ov), s_vals + (t * 2 + h) * A, A);
            const uint32_t oi = elem_off(r, 16 * h, ib) & ~(A - 1);
            noc_async_read(gi.get_noc_addr(t, oi), s_idx + (t * 2 + h) * A, A);
        }
    }
    const uint32_t of32 = elem_off(r, 0, 4);  // 64 B aligned: (r & 15) * 64
    noc_async_read(goff.get_noc_addr(0, of32), s_col + 0 * A, A);
    noc_async_read(gw.get_noc_addr(0, of32), s_col + 1 * A, A);
    noc_async_read(gs.get_noc_addr(0, of32), s_col + 2 * A, A);
    noc_async_read(gh.get_noc_addr(0, of32), s_col + 3 * A, A);
    const uint32_t ob16 = elem_off(r, 0, 2) & ~(A - 1);
    noc_async_read(gg.get_noc_addr(0, ob16), s_col + 4 * A, A);
    noc_async_read_barrier();

    // candidate c's value / index in the scratch chunks
    auto vptr = [&](uint32_t c) -> volatile tt_l1_ptr uint16_t* {
        const uint32_t t = c >> 5, cc = c & 31, h = cc >> 4;
        const uint32_t o = elem_off(r, cc, 2);
        return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_vals + (t * 2 + h) * A + (o & (A - 1)));
    };
    auto idx_of = [&](uint32_t c) -> uint32_t {
        const uint32_t t = c >> 5, cc = c & 31, h = cc >> 4;
        const uint32_t o = elem_off(r, cc, ib);
        const uint32_t a = s_idx + (t * 2 + h) * A + (o & (A - 1));
        const uint32_t local = ib == 2 ? uint32_t(*reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a))
                                       : *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
        return local + (c / K) * shard_width;
    };

    // max
    uint32_t mk = 0;
    uint16_t m = 0xFF80u;
    for (uint32_t c = 0; c < C; ++c) {
        const uint16_t v = *vptr(c);
        const uint32_t k = key(v);
        if (k > mk) {
            mk = k;
            m = v;
        }
    }

    // min_p (fp32: v < f32(m) + off  <=>  v - (f32(m) + off) < 0, the TTSampling test) and the bound watch
    volatile tt_l1_ptr uint32_t* col_off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_col + 0 * A);
    volatile tt_l1_ptr uint32_t* col_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_col + 1 * A);
    volatile tt_l1_ptr uint32_t* col_s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_col + 2 * A);
    volatile tt_l1_ptr uint32_t* col_h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_col + 3 * A);
    const float thr = bf(m) + f32(col_off[0]);
    uint32_t n_below = 0;
    for (uint32_t c = 0; c < C; ++c) {
        volatile tt_l1_ptr uint16_t* p = vptr(c);
        if (bf(*p) < thr) {
            *p = 0xFF80u;
            ++n_below;
        }
    }
    const float w = f32(col_w[0]);
    col_s[0] = bits(f32(col_s[0]) + w);
    if (n_below <= C - K) {
        col_h[0] = bits(f32(col_h[0]) + w);
    }

    // greedy tie-break: the lowest global index among the maxima gets m + delta (bf16 steps)
    const uint16_t g = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_col + 4 * A + (elem_off(r, 0, 2) & (A - 1)));
    if (g == 0x3F80u) {
        uint32_t best = 0xFFFFFFFFu, bc = 0;
        for (uint32_t c = 0; c < C; ++c) {
            if (key(*vptr(c)) == mk) {
                const uint32_t gidx = idx_of(c);
                if (gidx < best) {
                    best = gidx;
                    bc = c;
                }
            }
        }
        const float mf = bf(m);
        const float ds = bf(to_bf((mf < 0 ? -mf : mf) * 0.015625f));
        const float d = bf(to_bf(ds + 1e-30f));
        *vptr(bc) = to_bf(mf + d);
    }

    // outputs: the row's value halves into the candidate tiles, its global indices as one row-major page
    for (uint32_t t = 0; t < CT; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o = elem_off(r, 16 * h, 2);
            const uint32_t src = s_ov + (t * 2 + h) * 32;
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            volatile tt_l1_ptr uint32_t* s =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_vals + (t * 2 + h) * A + (o & (A - 1)));
            for (uint32_t q = 0; q < 8; ++q) {
                d[q] = s[q];
            }
            noc_async_write(src, gov.get_noc_addr(t, o), 32);
        }
    }
    volatile tt_l1_ptr uint32_t* oi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_oi);
    for (uint32_t c = 0; c < C; ++c) {
        oi[c] = idx_of(c);
    }
    noc_async_write(s_oi, goi.get_noc_addr(r), C * 4);
    noc_async_write(s_col + 2 * A, gs.get_noc_addr(0, of32), 16);
    noc_async_write(s_col + 3 * A, gh.get_noc_addr(0, of32), 16);
    noc_async_write_barrier();
}
