#include <cstdint>
#define FORCE_INLINE inline __attribute__((always_inline))
#define tt_l1_ptr
FORCE_INLINE uint32_t cvt_int(uint32_t h) {
    const uint32_t e = (h >> 7) & 0xff;
    const uint32_t m = (h & 0x7f) | 0x80;
    uint32_t k = e - 127;
    k = k < 15 ? k : 15;
    const uint32_t mag = (m << k) >> 7;
    const uint32_t s = 0u - (h >> 15);
    return (mag ^ s) - s;
}
void lut3(uint32_t base, uint32_t rows, const uint8_t* lut) {
    uint32_t src = base;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t w0 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[0];
        const uint32_t w1 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[1];
        const uint32_t b0 = lut[w0 & 0xffff];
        const uint32_t b1 = lut[w0 >> 16];
        const uint32_t b2 = lut[w1 & 0xffff];
        reinterpret_cast<tt_l1_ptr uint32_t*>(src)[0] = (b0 & 0xff) | ((b1 & 0xff) << 8) | ((b2 & 0xff) << 16);
        src += 64;
    }
}
void int3(uint32_t base, uint32_t rows) {
    uint32_t src = base;
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t w0 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[0];
        const uint32_t w1 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[1];
        const uint32_t b0 = cvt_int(w0 & 0xffff);
        const uint32_t b1 = cvt_int(w0 >> 16);
        const uint32_t b2 = cvt_int(w1 & 0xffff);
        reinterpret_cast<tt_l1_ptr uint32_t*>(src)[0] = (b0 & 0xff) | ((b1 & 0xff) << 8) | ((b2 & 0xff) << 16);
        src += 64;
    }
}
