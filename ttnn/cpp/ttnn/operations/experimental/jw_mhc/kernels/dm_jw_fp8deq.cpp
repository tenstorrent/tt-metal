// jw: exact Engram row dequant on device: fp8 e4m3 codes [S_l, K] + e8m0 scale codes [S_l, K/32] (uint8, row major) ->
// bf16 TILE [S_l, K], bit-identical to the host's bf16(e4m3) * bf16(e8m0). Data movement only (no unpacker, so e4m3
// subnormals and -0 survive): lut[c] = (bf16 bits of code c) | (mask << 16), mask = 0xFFFF for finite nonzero values. A
// power-of-two scale is an add to the exponent field, done two bf16 at a time; the host guarantees every result stays a
// normal bf16 (scale codes in [10, 246]), so no carry or borrow ever leaves a halfword.
// Unit u = tile row tr * NCB + column block cb (CBT tiles = CBT scale blocks of 32 columns).
// rt: codes_addr, sc_addr, lut_addr, out_addr, u0, n
// ct: CB_C, CB_S, CB_L, CB_O, K, NCB, CBT, then TensorAccessorArgs codes, sc, lut, out
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_c = get_arg_val<uint32_t>(0);
    const uint32_t a_s = get_arg_val<uint32_t>(1);
    const uint32_t a_l = get_arg_val<uint32_t>(2);
    const uint32_t a_o = get_arg_val<uint32_t>(3);
    const uint32_t u0 = get_arg_val<uint32_t>(4);
    const uint32_t n = get_arg_val<uint32_t>(5);
    constexpr uint32_t CB_C = get_compile_time_arg_val(0);
    constexpr uint32_t CB_S = get_compile_time_arg_val(1);
    constexpr uint32_t CB_L = get_compile_time_arg_val(2);
    constexpr uint32_t CB_O = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t NCB = get_compile_time_arg_val(5);
    constexpr uint32_t CBT = get_compile_time_arg_val(6);
    constexpr auto c_args = TensorAccessorArgs<7>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto l_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr uint32_t SW = K / 32;  // scale row bytes = tiles per tile row
    constexpr uint32_t SEG = CBT * 32;  // code bytes per row per unit
    if (n == 0) {
        return;
    }
    const auto ac = TensorAccessor(c_args, a_c, K);
    const auto as = TensorAccessor(s_args, a_s, SW);
    const auto al = TensorAccessor(l_args, a_l, 1024);
    const auto ao = TensorAccessor(o_args, a_o, 2048);
    const uint32_t lut_l1 = get_write_ptr(CB_L);
    const uint32_t cbuf = get_write_ptr(CB_C);
    const uint32_t sbuf = get_write_ptr(CB_S);
    const uint32_t obuf = get_write_ptr(CB_O);
    noc_async_read_page(0, al, lut_l1);
    const uint32_t* lut = reinterpret_cast<const uint32_t*>(lut_l1);
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(sbuf);
    uint32_t prev_tr = 0xFFFFFFFF;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t u = u0 + i;
        const uint32_t tr = u / NCB;
        const uint32_t cb = u - tr * NCB;
        if (tr != prev_tr) {
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_read_page(tr * 32 + r, as, sbuf + r * SW);
            }
            prev_tr = tr;
        }
        for (uint32_t r = 0; r < 32; ++r) {
            noc_async_read(ac.get_noc_addr(tr * 32 + r, cb * SEG), cbuf + r * SEG, SEG);
        }
        noc_async_read_barrier();
        noc_async_write_barrier();  // the previous unit's tiles have left obuf
        asm volatile("" ::: "memory");
        for (uint32_t t = 0; t < CBT; ++t) {
            const uint32_t tc = cb * CBT + t;
            uint32_t* ot = reinterpret_cast<uint32_t*>(obuf + t * 2048);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t s = sb[r * SW + tc];
                const uint32_t add = s >= 127 ? ((s - 127) << 7) * 0x10001u : 0u;
                const uint32_t sub = s < 127 ? ((127 - s) << 7) * 0x10001u : 0u;
                const uint32_t* cw = reinterpret_cast<const uint32_t*>(cbuf + r * SEG + t * 32);
                uint32_t* o = ot + (r >> 4) * 256 + (r & 15) * 8;
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    const uint32_t x = cw[w];
                    uint32_t* dst = o + (w >> 2) * 128 + (w & 3) * 2;
                    const uint32_t e0 = lut[x & 0xFF], e1 = lut[(x >> 8) & 0xFF];
                    const uint32_t e2 = lut[(x >> 16) & 0xFF], e3 = lut[x >> 24];
                    const uint32_t v01 = (e0 & 0xFFFFu) | (e1 << 16), m01 = (e0 >> 16) | (e1 & 0xFFFF0000u);
                    const uint32_t v23 = (e2 & 0xFFFFu) | (e3 << 16), m23 = (e2 >> 16) | (e3 & 0xFFFF0000u);
                    dst[0] = v01 + (add & m01) - (sub & m01);
                    dst[1] = v23 + (add & m23) - (sub & m23);
                }
            }
        }
        asm volatile("" ::: "memory");
        for (uint32_t t = 0; t < CBT; ++t) {
            noc_async_write_page(tr * SW + cb * CBT + t, ao, obuf + t * 2048);
        }
    }
    noc_async_write_barrier();
}
