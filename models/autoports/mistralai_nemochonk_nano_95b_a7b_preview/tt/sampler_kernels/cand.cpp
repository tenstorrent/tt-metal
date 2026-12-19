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
//
// Draw mode (compiled with CAND_DRAW; sampler_fast.CandidateStage.draw; replaces manual_seed + ttnn.sampling): no
// candidate outputs; row r draws its token and writes it (uint32) to tokens[r]:
//   top-k    the k[r] best candidates by value (k clamped to [1, min(C, 64)]; equal values: lower c first)
//   weights  w_i = 2^31 * exp((v_i - v_0) / T) in fixed point: values as Q20 integers, y = (v_0 - v_i) * (1/T) *
//            log2(e) in Q24 (1/T is the bf16 temp entry), 2^-y from a 257-entry Q31 table of 2^(-j/256) with linear
//            interpolation (relative error < 1e-6); w = 0 for -inf and for y >= 31
//   top-p    vLLM: keep rank i while the mass above it is < p (sum_{j<i} w_j < p * S over the top-k); rank 0 always
//   draw     U = 24-bit hash of the row's seed (seeds[r]; no row id, so a seeded request draws the same wherever it
//            sits in the batch); the first kept rank with cum_i * 2^24 > U * cum_kept. Every chip computes the same
//            token from its replicated copies.
// CAND_PACKED (sampler_fast NEMOCHONK_SAMPLER_AG=one): vals is LocalTopK's packed output gathered once, bf16 TILE
// [32, 2C]: tile 2t holds shard t's values, tile 2t + 1 its uint16 indices (bits); idx is unused, ib = 2.
// Params (DRAM interleaved, row major, one page each): k uint32 [32], p bf16 [32], 1/T bf16 [32], seeds uint32 [32];
// tokens uint32 [32] (one page).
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

#ifdef CAND_DRAW
constexpr uint32_t MAXK = 64;
// round(2^31 * 2^(-j/256)), j = 0..256
constexpr uint32_t EXP2[257] = {
    0x80000000u, 0x7FA765ADu, 0x7F4F08AEu, 0x7EF6E8DAu, 0x7E9F0606u, 0x7E476009u, 0x7DEFF6B6u, 0x7D98C9E6u,
    0x7D41D96Eu, 0x7CEB2523u, 0x7C94ACDEu, 0x7C3E7073u, 0x7BE86FBAu, 0x7B92AA88u, 0x7B3D20B6u, 0x7AE7D21Au,
    0x7A92BE8Bu, 0x7A3DE5DFu, 0x79E947EFu, 0x7994E492u, 0x7940BB9Eu, 0x78ECCCECu, 0x78991854u, 0x78459DACu,
    0x77F25CCEu, 0x779F5590u, 0x774C87CCu, 0x76F9F359u, 0x76A7980Fu, 0x765575C8u, 0x76038C5Bu, 0x75B1DBA2u,
    0x75606374u, 0x750F23ABu, 0x74BE1C20u, 0x746D4CACu, 0x741CB528u, 0x73CC556Du, 0x737C2D55u, 0x732C3CBAu,
    0x72DC8374u, 0x728D015Du, 0x723DB650u, 0x71EEA226u, 0x719FC4B9u, 0x71511DE4u, 0x7102AD80u, 0x70B47368u,
    0x70666F76u, 0x7018A185u, 0x6FCB096Fu, 0x6F7DA710u, 0x6F307A41u, 0x6EE382DEu, 0x6E96C0C3u, 0x6E4A33C9u,
    0x6DFDDBCCu, 0x6DB1B8A8u, 0x6D65CA38u, 0x6D1A1057u, 0x6CCE8AE1u, 0x6C8339B2u, 0x6C381CA6u, 0x6BED3399u,
    0x6BA27E65u, 0x6B57FCE9u, 0x6B0DAEFFu, 0x6AC39485u, 0x6A79AD56u, 0x6A2FF94Fu, 0x69E6784Du, 0x699D2A2Cu,
    0x69540EC9u, 0x690B2601u, 0x68C26FB1u, 0x6879EBB6u, 0x683199EDu, 0x67E97A34u, 0x67A18C68u, 0x6759D065u,
    0x6712460Bu, 0x66CAED35u, 0x6683C5C3u, 0x663CCF92u, 0x65F60A7Fu, 0x65AF766Au, 0x6569132Fu, 0x6522E0ADu,
    0x64DCDEC3u, 0x64970D4Fu, 0x64516C2Eu, 0x640BFB41u, 0x63C6BA64u, 0x6381A978u, 0x633CC85Bu, 0x62F816EBu,
    0x62B39509u, 0x626F4292u, 0x622B1F66u, 0x61E72B65u, 0x61A3666Du, 0x615FD05Eu, 0x611C6919u, 0x60D9307Bu,
    0x60962665u, 0x60534AB7u, 0x60109D51u, 0x5FCE1E12u, 0x5F8BCCDBu, 0x5F49A98Cu, 0x5F07B405u, 0x5EC5EC26u,
    0x5E8451D0u, 0x5E42E4E3u, 0x5E01A53Fu, 0x5DC092C7u, 0x5D7FAD59u, 0x5D3EF4D7u, 0x5CFE6923u, 0x5CBE0A1Cu,
    0x5C7DD7A4u, 0x5C3DD19Cu, 0x5BFDF7E5u, 0x5BBE4A61u, 0x5B7EC8F2u, 0x5B3F7377u, 0x5B0049D4u, 0x5AC14BEAu,
    0x5A82799Au, 0x5A43D2C6u, 0x5A055751u, 0x59C7071Cu, 0x5988E209u, 0x594AE7FBu, 0x590D18D3u, 0x58CF7474u,
    0x5891FAC1u, 0x5854AB9Bu, 0x581786E6u, 0x57DA8C83u, 0x579DBC57u, 0x57611642u, 0x57249A29u, 0x56E847EFu,
    0x56AC1F75u, 0x567020A0u, 0x56344B52u, 0x55F89F70u, 0x55BD1CDBu, 0x5581C378u, 0x55469329u, 0x550B8BD4u,
    0x54D0AD5Au, 0x5495F7A1u, 0x545B6A8Bu, 0x542105FDu, 0x53E6C9DAu, 0x53ACB607u, 0x5372CA68u, 0x533906E0u,
    0x52FF6B55u, 0x52C5F7AAu, 0x528CABC3u, 0x52538786u, 0x521A8AD7u, 0x51E1B59Au, 0x51A907B4u, 0x5170810Bu,
    0x51382182u, 0x50FFE8FEu, 0x50C7D765u, 0x508FEC9Cu, 0x50582888u, 0x50208B0Eu, 0x4FE91413u, 0x4FB1C37Cu,
    0x4F7A9930u, 0x4F439514u, 0x4F0CB70Cu, 0x4ED5FF00u, 0x4E9F6CD4u, 0x4E69006Eu, 0x4E32B9B4u, 0x4DFC988Cu,
    0x4DC69CDDu, 0x4D90C68Bu, 0x4D5B157Eu, 0x4D25899Cu, 0x4CF022CAu, 0x4CBAE0EFu, 0x4C85C3F1u, 0x4C50CBB8u,
    0x4C1BF829u, 0x4BE7492Bu, 0x4BB2BEA5u, 0x4B7E587Eu, 0x4B4A169Cu, 0x4B15F8E6u, 0x4AE1FF43u, 0x4AAE299Bu,
    0x4A7A77D4u, 0x4A46E9D6u, 0x4A137F88u, 0x49E038D0u, 0x49AD1598u, 0x497A15C4u, 0x4947393Fu, 0x49147FEEu,
    0x48E1E9BAu, 0x48AF768Au, 0x487D2646u, 0x484AF8D6u, 0x4818EE22u, 0x47E70611u, 0x47B5408Cu, 0x47839D7Bu,
    0x47521CC6u, 0x4720BE55u, 0x46EF8210u, 0x46BE67E0u, 0x468D6FAEu, 0x465C9961u, 0x462BE4E2u, 0x45FB521Au,
    0x45CAE0F2u, 0x459A9152u, 0x456A6323u, 0x453A564Du, 0x450A6ABBu, 0x44DAA054u, 0x44AAF702u, 0x447B6EADu,
    0x444C0740u, 0x441CC0A3u, 0x43ED9AC0u, 0x43BE957Fu, 0x438FB0CBu, 0x4360EC8Du, 0x433248AEu, 0x4303C518u,
    0x42D561B4u, 0x42A71E6Cu, 0x4278FB2Bu, 0x424AF7DAu, 0x421D1462u, 0x41EF50AEu, 0x41C1ACA7u, 0x41942839u,
    0x4166C34Cu, 0x41397DCCu, 0x410C57A2u, 0x40DF50B8u, 0x40B268FAu, 0x4085A051u, 0x4058F6A8u, 0x402C6BE9u,
    0x40000000u
};
// bf16 -> signed Q20 integer (monotone; |v| >= 2^28 saturates; |v| < 2^-13 -> 0)
FORCE_INLINE int64_t q20(uint16_t b) {
    const uint32_t e = (b >> 7) & 0xFFu;
    if (e < 106) {
        return 0;
    }
    const int64_t m = int64_t((b & 0x7Fu) | 0x80u);
    const int64_t f = e >= 114 ? (e - 114 > 40 ? (int64_t(1) << 48) : (m << (e - 114))) : (m >> (114 - e));
    return (b & 0x8000u) ? -f : f;
}
// lowbias32 (C. Wellons): a bijective 32-bit mixer
FORCE_INLINE uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
#endif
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
#ifdef CAND_DRAW
    const uint32_t k_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t t_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t seed_addr = get_common_arg_val<uint32_t>(i++);
    const uint32_t tok_addr = get_common_arg_val<uint32_t>(i++);
#endif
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
#ifdef CAND_PACKED  // one gathered bf16 tensor: tile 2t = values of shard t, tile 2t + 1 = its uint16 indices
            noc_async_read(gv.get_noc_addr(2 * t, ov), s_vals + (t * 2 + h) * A, A);
            const uint32_t oi = elem_off(r, 16 * h, ib) & ~(A - 1);
            noc_async_read(gv.get_noc_addr(2 * t + 1, oi), s_idx + (t * 2 + h) * A, A);
#else
            noc_async_read(gv.get_noc_addr(t, ov), s_vals + (t * 2 + h) * A, A);
            const uint32_t oi = elem_off(r, 16 * h, ib) & ~(A - 1);
            noc_async_read(gi.get_noc_addr(t, oi), s_idx + (t * 2 + h) * A, A);
#endif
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

#ifdef CAND_DRAW
    {
        // ---- fused draw: params, top-k, weights, top-p, token
        const uint32_t s_par = s_oi + ((C * 4 + A - 1) & ~(A - 1));
        const InterleavedAddrGen<true> gk = {.bank_base_address = k_addr, .page_size = 128};
        const InterleavedAddrGen<true> gp = {.bank_base_address = p_addr, .page_size = 64};
        const InterleavedAddrGen<true> gt = {.bank_base_address = t_addr, .page_size = 64};
        const InterleavedAddrGen<true> gsd = {.bank_base_address = seed_addr, .page_size = 128};
        const InterleavedAddrGen<true> gtok = {.bank_base_address = tok_addr, .page_size = 128};
        const uint32_t o4 = r * 4;
        noc_async_read(gk.get_noc_addr(0, o4 & ~(A - 1)), s_par + 0 * A, A);
        noc_async_read(gp.get_noc_addr(0, 0), s_par + 1 * A, A);
        noc_async_read(gt.get_noc_addr(0, 0), s_par + 2 * A, A);
        noc_async_read(gsd.get_noc_addr(0, o4 & ~(A - 1)), s_par + 3 * A, A);
        noc_async_read_barrier();
        uint32_t kk = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_par + 0 * A + (o4 & (A - 1)));
        const uint16_t pb = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_par + 1 * A + r * 2);
        const uint16_t tb = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_par + 2 * A + r * 2);
        const uint32_t seed = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_par + 3 * A + (o4 & (A - 1)));
        const uint32_t kmax = C < MAXK ? C : MAXK;
        kk = kk < 1 ? 1 : (kk > kmax ? kmax : kk);

        // top-kk by key, descending; equal keys keep candidate order
        uint32_t sk[MAXK], sc[MAXK], w[MAXK];
        uint32_t cnt = 0;
        for (uint32_t c = 0; c < C; ++c) {
            const uint32_t k = key(*vptr(c));
            if (cnt == kk && k <= sk[kk - 1]) {
                continue;
            }
            uint32_t j = cnt < kk ? cnt++ : kk - 1;
            while (j > 0 && sk[j - 1] < k) {
                sk[j] = sk[j - 1];
                sc[j] = sc[j - 1];
                --j;
            }
            sk[j] = k;
            sc[j] = c;
        }

        // weights (fixed point), relative to rank 0
        const float ctf = bf(tb) * (1.4426950408889634f * 1048576.0f);  // (1/T) log2(e) in Q20
        const uint64_t ctq = ctf >= 2147483647.0f ? 0x7FFFFFFFull : uint64_t(uint32_t(ctf + 0.5f));
        const int64_t f0 = q20(*vptr(sc[0]));
        uint64_t S = 0;
        for (uint32_t j = 0; j < kk; ++j) {
            const uint16_t b = *vptr(sc[j]);
            uint32_t wj = 0;
            if (b != 0xFF80u) {
                const uint64_t D = uint64_t(f0 - q20(b));
                if (D <= (uint64_t(1) << 33)) {
                    const uint64_t Y = (D * ctq) >> 16;  // Q24
                    const uint32_t n = uint32_t(Y >> 24);
                    if (n < 31) {
                        const uint32_t ti = uint32_t(Y >> 16) & 0xFFu, fr = uint32_t(Y) & 0xFFFFu;
                        const uint32_t t0 = EXP2[ti], t1 = EXP2[ti + 1];
                        wj = (t0 - uint32_t((uint64_t(t0 - t1) * fr) >> 16)) >> n;
                    }
                }
            }
            w[j] = wj;
            S += wj;
        }

        // top-p (vLLM): rank j is kept while sum_{i<j} w_i < p * S
        const uint64_t p16 = uint64_t(uint32_t(bf(pb) * 65536.0f));
        const uint64_t pS = p16 * S;
        uint32_t n = 1;
        uint64_t cum = w[0];
        while (n < kk && (cum << 16) < pS) {
            cum += w[n];
            ++n;
        }

        // draw
        const uint32_t U = mix32(mix32(seed ^ 0x9E3779B9u) + 0x6A09E667u) >> 8;
        const uint64_t lim = uint64_t(U) * cum;
        uint32_t pick = n - 1;
        uint64_t acc = 0;
        for (uint32_t j = 0; j < n; ++j) {
            acc += w[j];
            if ((acc << 24) > lim) {
                pick = j;
                break;
            }
        }
        const uint32_t s_tok = s_par + 4 * A;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_tok + (o4 & (A - 1))) = idx_of(sc[pick]);
        noc_async_write(s_tok + (o4 & (A - 1)), gtok.get_noc_addr(0, o4), 4);
        noc_async_write(s_col + 2 * A, gs.get_noc_addr(0, of32), 16);
        noc_async_write(s_col + 3 * A, gh.get_noc_addr(0, of32), 16);
        noc_async_write_barrier();
        return;
    }
#endif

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
