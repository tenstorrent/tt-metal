// Host packer: bf16 matrices in HF layout [out, in] -> block-float tiles of the ttnn matmul in1 layout [in, out].
// Row encoding is tt-metal's own bfp_simd.hpp (same rounding as ttnn); this file only gathers and orders tiles.
// Build: see wpack.py. No Metal runtime, so it never opens the devices.
#include <cstdint>
#include <cstring>
#include "tt_metal/impl/data_format/bfp_simd.hpp"
using tt::tt_metal::bfp_simd::select_row_packer;

template <int bits>
static void pack(const uint16_t* src, int64_t stride, const int32_t* outs, int ntc, const int32_t* ins, int ntr, int th, uint8_t* dst) {
    const auto row = select_row_packer<bits, bfloat16>();
    const int rows = th * 2, mant = 2 * (bits + 1), tile_bytes = rows + rows * mant;  // 16 values per face row
    alignas(64) uint16_t t[32][32];
    for (int r = 0; r < ntr; ++r) {
        for (int c = 0; c < ntc; ++c, dst += tile_bytes) {
            const int32_t *o = outs + c * 32, *in = ins + r * th;
            for (int j = 0; j < 32; ++j) {
                const uint16_t* s = o[j] < 0 ? nullptr : src + o[j] * stride;
                for (int i = 0; i < th; ++i) t[i][j] = (s && in[i] >= 0) ? s[in[i]] : 0;
            }
            int k = 0;
            for (int fr = 0; fr < th / 16; ++fr)
                for (int fc = 0; fc < 2; ++fc)
                    for (int i = 0; i < 16; ++i, ++k)
                        row(reinterpret_cast<const bfloat16*>(&t[fr * 16 + i][fc * 16]), dst + k, dst + rows + k * mant);
        }
    }
}

static void pack16(const uint16_t* src, int64_t stride, const int32_t* outs, int ntc, const int32_t* ins, int ntr, int th, uint16_t* dst) {
    for (int r = 0; r < ntr; ++r)
        for (int c = 0; c < ntc; ++c)
            for (int f = 0; f < th / 8; ++f)  // faces of 16 x 16, row major
                for (int i = 0; i < 16; ++i)
                    for (int j = 0; j < 16; ++j) {
                        const int32_t o = outs[c * 32 + f % 2 * 16 + j], in = ins[r * th + f / 2 * 16 + i];
                        *dst++ = o < 0 || in < 0 ? 0 : src[o * stride + in];
                    }
}

extern "C" {
// Tiles [ntr x ntc], row major. outs: 32*ntc output indices, ins: th*ntr input indices; -1 = zero padding.
// th: tile height, 32 or 16. bits: 7 (bfp8), 3 (bfp4) or 15 (bf16, as stored). Returns bytes written, or -1 on bad arguments.
int64_t wpack(const uint16_t* src, int64_t stride, const int32_t* outs, int ntc, const int32_t* ins, int ntr, int th, int bits, uint8_t* dst) {
    if ((th != 32 && th != 16) || (bits != 7 && bits != 3 && bits != 15)) return -1;
    if (bits == 15) {
        pack16(src, stride, outs, ntc, ins, ntr, th, reinterpret_cast<uint16_t*>(dst));
        return int64_t(ntr) * ntc * th * 64;
    }
    bits == 7 ? pack<7>(src, stride, outs, ntc, ins, ntr, th, dst) : pack<3>(src, stride, outs, ntc, ins, ntr, th, dst);
    return int64_t(ntr) * ntc * (2 * th + 2 * th * 2 * (bits + 1));
}

// The same for n matrices src + m * mat (elements), each to dst + m * dst_step (bytes), tiles in blocks of ct columns.
int64_t wpack_many(const uint16_t* src, int64_t mat, int n, int64_t stride, const int32_t* outs, int ntc, const int32_t* ins, int ntr,
                   int th, int bits, int ct, uint8_t* dst, int64_t dst_step) {
    int64_t len = 0;
    for (int m = 0; m < n; ++m) {
        len = 0;
        for (int c = 0; c < ntc; c += ct) {
            const int64_t k = wpack(src + m * mat, stride, outs + c * 32, ntc - c < ct ? ntc - c : ct, ins, ntr, th, bits, dst + m * dst_step + len);
            if (k < 0) return k;
            len += k;
        }
    }
    return len;
}
}
