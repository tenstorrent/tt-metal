// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
//===- llvm/ADT/SmallVector.cpp - 'Normally small' vectors ----------------===//
//
// Originally part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// This file is a modified version of llvm/ADT/SmallVector.cpp.
// Modifications were made by Tenstorrent USA, Inc. in 2025 to integrate into internal codebase.
//
//===----------------------------------------------------------------------===//
//
// This file implements the SmallVector class.
//
//===----------------------------------------------------------------------===//
// tt_stl: modified from llvm/ADT/SmallVector.cpp
// Modifications include:
// - Twine dependency removed
// - Removed report_fatal_error(Twine(Reason))
// - Added ttsl::detail:: prefix to LLVM namespace

#include "llvm_small_vector.hpp"

#include "memory_alloc.hpp"
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

using namespace ttsl::detail::llvm;

// Check that no bytes are wasted and everything is well-aligned.
namespace {
// These structures may cause binary compat warnings on AIX. Suppress the
// warning since we are only using these types for the static assertions below.
#if defined(_AIX)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waix-compat"
#endif
struct Struct16B {
    alignas(16) void* X;
};
struct Struct32B {
    alignas(32) void* X;
};
#if defined(_AIX)
#pragma GCC diagnostic pop
#endif
}  // namespace
static_assert(
    sizeof(SmallVector<void*, 0>) == sizeof(unsigned) * 2 + sizeof(void*), "wasted space in SmallVector size 0");
static_assert(alignof(SmallVector<Struct16B, 0>) >= alignof(Struct16B), "wrong alignment for 16-byte aligned T");
static_assert(alignof(SmallVector<Struct32B, 0>) >= alignof(Struct32B), "wrong alignment for 32-byte aligned T");
static_assert(sizeof(SmallVector<Struct16B, 0>) >= alignof(Struct16B), "missing padding for 16-byte aligned T");
static_assert(sizeof(SmallVector<Struct32B, 0>) >= alignof(Struct32B), "missing padding for 32-byte aligned T");
static_assert(
    sizeof(SmallVector<void*, 1>) == sizeof(unsigned) * 2 + sizeof(void*) * 2, "wasted space in SmallVector size 1");

static_assert(
    sizeof(SmallVector<char, 0>) == sizeof(void*) * 2 + sizeof(void*),
    "1 byte elements have word-sized type for size and capacity");

namespace {
/// Report that MinSize doesn't fit into this vector's size type. Throws
/// std::length_error or calls report_fatal_error.
[[noreturn]] void report_size_overflow(size_t MinSize, size_t MaxSize) {
    std::string Reason = "SmallVector unable to grow. Requested capacity (" + std::to_string(MinSize) +
                         ") is larger than maximum value for size type (" + std::to_string(MaxSize) + ")";

    throw std::length_error(Reason);
}

/// Report that this vector is already at maximum capacity. Throws
/// std::length_error or calls report_fatal_error.
[[noreturn]] void report_at_maximum_capacity(size_t MaxSize) {
    std::string Reason = "SmallVector capacity unable to grow. Already at maximum size " + std::to_string(MaxSize);
    throw std::length_error(Reason);
}

// Note: Moving this function into the header may cause performance regression.
template <class Size_T>
size_t getNewCapacity(size_t MinSize, size_t OldCapacity) {
    constexpr size_t MaxSize = std::numeric_limits<Size_T>::max();

    // Ensure we can fit the new capacity.
    // This is only going to be applicable when the capacity is 32 bit.
    if (MinSize > MaxSize) {
        report_size_overflow(MinSize, MaxSize);
    }

    // Ensure we can meet the guarantee of space for at least one more element.
    // The above check alone will not catch the case where grow is called with a
    // default MinSize of 0, but the current capacity cannot be increased.
    // This is only going to be applicable when the capacity is 32 bit.
    if (OldCapacity == MaxSize) {
        report_at_maximum_capacity(MaxSize);
    }

    // In theory 2*capacity can overflow if the capacity is 64 bit, but the
    // original capacity would never be large enough for this to be a problem.
    size_t NewCapacity = (2 * OldCapacity) + 1;  // Always grow.
    return std::clamp(NewCapacity, MinSize, MaxSize);
}

/// If vector was first created with capacity 0, getFirstEl() points to the
/// memory right after, an area unallocated. If a subsequent allocation,
/// that grows the vector, happens to return the same pointer as getFirstEl(),
/// get a new allocation, otherwise isSmall() will falsely return that no
/// allocation was done (true) and the memory will not be freed in the
/// destructor. If a VSize is given (vector size), also copy that many
/// elements to the new allocation - used if realloca fails to increase
/// space, and happens to allocate precisely at BeginX.
/// This is unlikely to be called often, but resolves a memory leak when the
/// situation does occur.
void* replaceAllocation(void* NewElts, size_t TSize, size_t NewCapacity, size_t VSize = 0) {
    void* NewEltsReplace = safe_malloc(NewCapacity * TSize);
    if (VSize) {
        memcpy(NewEltsReplace, NewElts, VSize * TSize);
    }
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
    free(NewElts);
    return NewEltsReplace;
}
}  // namespace

// Note: Moving this function into the header may cause performance regression.
template <class Size_T>
void* SmallVectorBase<Size_T>::mallocForGrow(void* FirstEl, size_t MinSize, size_t TSize, size_t& NewCapacity) {
    NewCapacity = getNewCapacity<Size_T>(MinSize, this->capacity());
    // Even if capacity is not 0 now, if the vector was originally created with
    // capacity 0, it's possible for the malloc to return FirstEl.
    void* NewElts = safe_malloc(NewCapacity * TSize);
    if (NewElts == FirstEl) {
        NewElts = replaceAllocation(NewElts, TSize, NewCapacity);
    }
    return NewElts;
}

// Note: Moving this function into the header may cause performance regression.
template <class Size_T>
void SmallVectorBase<Size_T>::grow_pod(void* FirstEl, size_t MinSize, size_t TSize) {
    size_t NewCapacity = getNewCapacity<Size_T>(MinSize, this->capacity());
    void* NewElts;
    if (BeginX == FirstEl) {
        NewElts = safe_malloc(NewCapacity * TSize);
        if (NewElts == FirstEl) {
            NewElts = replaceAllocation(NewElts, TSize, NewCapacity);
        }

        // Copy the elements over.  No need to run dtors on PODs.
        memcpy(NewElts, this->BeginX, size() * TSize);
    } else {
        // If this wasn't grown from the inline copy, grow the allocated space.
        NewElts = safe_realloc(this->BeginX, NewCapacity * TSize);
        if (NewElts == FirstEl) {
            NewElts = replaceAllocation(NewElts, TSize, NewCapacity, size());
        }
    }

    this->set_allocation_range(NewElts, NewCapacity);
}

template class ttsl::detail::llvm::SmallVectorBase<uint32_t>;

// Disable the uint64_t instantiation for 32-bit builds.
// Both uint32_t and uint64_t instantiations are needed for 64-bit builds.
// This instantiation will never be used in 32-bit builds, and will cause
// warnings when sizeof(Size_T) > sizeof(size_t).
#if SIZE_MAX > UINT32_MAX
template class ttsl::detail::llvm::SmallVectorBase<uint64_t>;

// Assertions to ensure this #if stays in sync with SmallVectorSizeType.
static_assert(
    sizeof(SmallVectorSizeType<char>) == sizeof(uint64_t), "Expected SmallVectorBase<uint64_t> variant to be in use.");
#else
static_assert(
    sizeof(SmallVectorSizeType<char>) == sizeof(uint32_t), "Expected SmallVectorBase<uint32_t> variant to be in use.");
#endif

#if defined(__x86_64__)
namespace {

struct Ct2Rfft512Tables {
    float w1_re[3][4], w1_im[3][4];
    float w2_re[3][16], w2_im[3][16];
    float w3_re[3][64], w3_im[3][64];
    float u_re[128], u_im[128];
    uint8_t bitrev[256];
};

Ct2Rfft512Tables g_ct2_rfft512_tbl;
std::once_flag g_ct2_rfft512_once;

void init_ct2_rfft512_tables() {
    constexpr double kPi2 = 6.283185307179586476925286766559;
    for (int i = 0; i < 256; ++i) {
        const int d0 = (i >> 0) & 3;
        const int d1 = (i >> 2) & 3;
        const int d2 = (i >> 4) & 3;
        const int d3 = (i >> 6) & 3;
        g_ct2_rfft512_tbl.bitrev[i] = static_cast<uint8_t>((d0 << 6) | (d1 << 4) | (d2 << 2) | d3);
    }
    for (int j = 0; j < 4; ++j) {
        for (int t = 0; t < 3; ++t) {
            const double a = -kPi2 * (t + 1) * j / 16.0;
            g_ct2_rfft512_tbl.w1_re[t][j] = static_cast<float>(std::cos(a));
            g_ct2_rfft512_tbl.w1_im[t][j] = static_cast<float>(std::sin(a));
        }
    }
    for (int j = 0; j < 16; ++j) {
        for (int t = 0; t < 3; ++t) {
            const double a = -kPi2 * (t + 1) * j / 64.0;
            g_ct2_rfft512_tbl.w2_re[t][j] = static_cast<float>(std::cos(a));
            g_ct2_rfft512_tbl.w2_im[t][j] = static_cast<float>(std::sin(a));
        }
    }
    for (int j = 0; j < 64; ++j) {
        for (int t = 0; t < 3; ++t) {
            const double a = -kPi2 * (t + 1) * j / 256.0;
            g_ct2_rfft512_tbl.w3_re[t][j] = static_cast<float>(std::cos(a));
            g_ct2_rfft512_tbl.w3_im[t][j] = static_cast<float>(std::sin(a));
        }
    }
    for (int k = 0; k < 128; ++k) {
        const double a = -kPi2 * k / 512.0;
        g_ct2_rfft512_tbl.u_re[k] = static_cast<float>(std::cos(a));
        g_ct2_rfft512_tbl.u_im[k] = static_cast<float>(std::sin(a));
    }
}

__attribute__((target("avx512f,fma"))) inline void ct2_radix4_bf(
    __m512& ar, __m512& ai, __m512& br, __m512& bi, __m512& cr, __m512& ci, __m512& dr, __m512& di) {
    const __m512 t0r = _mm512_add_ps(ar, cr);
    const __m512 t0i = _mm512_add_ps(ai, ci);
    const __m512 t1r = _mm512_sub_ps(ar, cr);
    const __m512 t1i = _mm512_sub_ps(ai, ci);
    const __m512 t2r = _mm512_add_ps(br, dr);
    const __m512 t2i = _mm512_add_ps(bi, di);
    const __m512 t3r = _mm512_sub_ps(br, dr);
    const __m512 t3i = _mm512_sub_ps(bi, di);
    ar = _mm512_add_ps(t0r, t2r);
    ai = _mm512_add_ps(t0i, t2i);
    cr = _mm512_sub_ps(t0r, t2r);
    ci = _mm512_sub_ps(t0i, t2i);
    br = _mm512_add_ps(t1r, t3i);
    bi = _mm512_sub_ps(t1i, t3r);
    dr = _mm512_sub_ps(t1r, t3i);
    di = _mm512_add_ps(t1i, t3r);
}

__attribute__((target("avx512f,fma"))) inline void ct2_cmul_scalar(__m512& xr, __m512& xi, float wr, float wi) {
    const __m512 vwr = _mm512_set1_ps(wr);
    const __m512 vwi = _mm512_set1_ps(wi);
    const __m512 nr = _mm512_fmsub_ps(xr, vwr, _mm512_mul_ps(xi, vwi));
    const __m512 ni = _mm512_fmadd_ps(xr, vwi, _mm512_mul_ps(xi, vwr));
    xr = nr;
    xi = ni;
}

__attribute__((target("avx512f,fma"))) inline __m512 ct2_log_ps_avx512(__m512 x) {
    const __m512i magic_min = _mm512_set1_epi32(0x3f3504f3);
    const __m512i mant_mask = _mm512_set1_epi32(0x007fffff);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i xi = _mm512_castps_si512(x);
    const __m512i tmp = _mm512_sub_epi32(xi, magic_min);
    const __m512 e = _mm512_cvtepi32_ps(_mm512_srai_epi32(tmp, 23));
    const __m512 m = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(tmp, mant_mask), magic_min));
    const __m512 y = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    const __m512 y2 = _mm512_mul_ps(y, y);
    __m512 p = _mm512_set1_ps(0.111111111f);
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(0.142857143f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(0.2f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(0.333333333f));
    p = _mm512_fmadd_ps(p, y2, one);
    const __m512 ln_m = _mm512_mul_ps(_mm512_add_ps(y, y), p);
    return _mm512_fmadd_ps(e, _mm512_set1_ps(0.6931471805599453f), ln_m);
}

__attribute__((target("avx512f,fma"))) inline void ct2_transpose_16x16_store(
    const float* __restrict__ src, float* __restrict__ dst, int64_t dst_stride) {
    __m512 r[16];
    for (int i = 0; i < 16; ++i) {
        r[i] = _mm512_load_ps(src + i * 16);
    }
    __m512 t[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        r[4 * i + 0] =
            _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[4 * i + 0]), _mm512_castps_pd(t[4 * i + 2])));
        r[4 * i + 1] =
            _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[4 * i + 0]), _mm512_castps_pd(t[4 * i + 2])));
        r[4 * i + 2] =
            _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[4 * i + 1]), _mm512_castps_pd(t[4 * i + 3])));
        r[4 * i + 3] =
            _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[4 * i + 1]), _mm512_castps_pd(t[4 * i + 3])));
    }
    for (int i = 0; i < 4; ++i) {
        t[i + 0] = _mm512_shuffle_f32x4(r[i + 0], r[i + 4], 0x88);
        t[i + 4] = _mm512_shuffle_f32x4(r[i + 0], r[i + 4], 0xDD);
        t[i + 8] = _mm512_shuffle_f32x4(r[i + 8], r[i + 12], 0x88);
        t[i + 12] = _mm512_shuffle_f32x4(r[i + 8], r[i + 12], 0xDD);
    }
    for (int i = 0; i < 4; ++i) {
        r[i + 0] = _mm512_shuffle_f32x4(t[i + 0], t[i + 8], 0x88);
        r[i + 4] = _mm512_shuffle_f32x4(t[i + 4], t[i + 12], 0x88);
        r[i + 8] = _mm512_shuffle_f32x4(t[i + 0], t[i + 8], 0xDD);
        r[i + 12] = _mm512_shuffle_f32x4(t[i + 4], t[i + 12], 0xDD);
    }
    for (int i = 0; i < 16; ++i) {
        _mm512_storeu_ps(dst + i * dst_stride, r[i]);
    }
}

}  // namespace

extern "C" __attribute__((visibility("default"), target("avx512f,fma"))) void ct2_stft512_logmel_avx512(
    const float* __restrict__ wav,
    int64_t n_wav,
    const float* __restrict__ win512,
    int64_t win_left,
    int64_t win_right,
    const int32_t* __restrict__ k0,
    const int32_t* __restrict__ k1,
    const int32_t* __restrict__ woff,
    const float* __restrict__ w,
    float log_guard,
    float* __restrict__ out,
    int64_t T,
    int64_t hop,
    int64_t n_mels) {
    std::call_once(g_ct2_rfft512_once, init_ct2_rfft512_tables);
    alignas(64) float re[256][16];
    alignas(64) float im[256][16];
    alignas(64) float mag[257][16];
    alignas(64) float mel_T[128][16];

    const int i_lo = static_cast<int>(win_left >> 1);
    const int i_hi = static_cast<int>((win_right + 1) >> 1);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vguard = _mm512_set1_ps(log_guard);
    const bool do_log = (log_guard > 0.0f);

    for (int64_t t0 = 0; t0 < T; t0 += 16) {
        const int64_t cnt = (t0 + 16 <= T) ? 16 : (T - t0);

        for (int i = 0; i < i_lo; ++i) {
            const uint8_t br = g_ct2_rfft512_tbl.bitrev[i];
            _mm512_store_ps(re[br], vzero);
            _mm512_store_ps(im[br], vzero);
        }
        for (int i = i_hi; i < 256; ++i) {
            const uint8_t br = g_ct2_rfft512_tbl.bitrev[i];
            _mm512_store_ps(re[br], vzero);
            _mm512_store_ps(im[br], vzero);
        }

        const int64_t first_base = t0 * hop - 256;
        const int64_t last_base = (t0 + cnt - 1) * hop - 256;
        if (cnt == 16 && first_base + 2 * i_lo >= 0 && last_base + 2 * i_hi <= n_wav) {
            for (int lane = 0; lane < 16; ++lane) {
                const float* xp = wav + (t0 + lane) * hop - 256;
                for (int i = i_lo; i < i_hi; ++i) {
                    const uint8_t br = g_ct2_rfft512_tbl.bitrev[i];
                    re[br][lane] = xp[2 * i] * win512[2 * i];
                    im[br][lane] = xp[2 * i + 1] * win512[2 * i + 1];
                }
            }
        } else {
            for (int i = i_lo; i < i_hi; ++i) {
                const uint8_t br = g_ct2_rfft512_tbl.bitrev[i];
                _mm512_store_ps(re[br], vzero);
                _mm512_store_ps(im[br], vzero);
            }
            for (int64_t lane = 0; lane < cnt; ++lane) {
                const int64_t base = (t0 + lane) * hop - 256;
                for (int i = i_lo; i < i_hi; ++i) {
                    const uint8_t br = g_ct2_rfft512_tbl.bitrev[i];
                    const int64_t idx0 = base + 2 * i;
                    const int64_t idx1 = idx0 + 1;
                    re[br][lane] = (idx0 >= 0 && idx0 < n_wav) ? (wav[idx0] * win512[2 * i]) : 0.0f;
                    im[br][lane] = (idx1 >= 0 && idx1 < n_wav) ? (wav[idx1] * win512[2 * i + 1]) : 0.0f;
                }
            }
        }

        for (int b = 0; b < 256; b += 4) {
            __m512 ar = _mm512_load_ps(re[b + 0]), ai = _mm512_load_ps(im[b + 0]);
            __m512 br = _mm512_load_ps(re[b + 1]), bi = _mm512_load_ps(im[b + 1]);
            __m512 cr = _mm512_load_ps(re[b + 2]), ci = _mm512_load_ps(im[b + 2]);
            __m512 dr = _mm512_load_ps(re[b + 3]), di = _mm512_load_ps(im[b + 3]);
            ct2_radix4_bf(ar, ai, br, bi, cr, ci, dr, di);
            _mm512_store_ps(re[b + 0], ar);
            _mm512_store_ps(im[b + 0], ai);
            _mm512_store_ps(re[b + 1], br);
            _mm512_store_ps(im[b + 1], bi);
            _mm512_store_ps(re[b + 2], cr);
            _mm512_store_ps(im[b + 2], ci);
            _mm512_store_ps(re[b + 3], dr);
            _mm512_store_ps(im[b + 3], di);
        }
        for (int b = 0; b < 256; b += 16) {
            for (int j = 0; j < 4; ++j) {
                __m512 ar = _mm512_load_ps(re[b + j]), ai = _mm512_load_ps(im[b + j]);
                __m512 br = _mm512_load_ps(re[b + j + 4]), bi = _mm512_load_ps(im[b + j + 4]);
                __m512 cr = _mm512_load_ps(re[b + j + 8]), ci = _mm512_load_ps(im[b + j + 8]);
                __m512 dr = _mm512_load_ps(re[b + j + 12]), di = _mm512_load_ps(im[b + j + 12]);
                if (j > 0) {
                    ct2_cmul_scalar(br, bi, g_ct2_rfft512_tbl.w1_re[0][j], g_ct2_rfft512_tbl.w1_im[0][j]);
                    ct2_cmul_scalar(cr, ci, g_ct2_rfft512_tbl.w1_re[1][j], g_ct2_rfft512_tbl.w1_im[1][j]);
                    ct2_cmul_scalar(dr, di, g_ct2_rfft512_tbl.w1_re[2][j], g_ct2_rfft512_tbl.w1_im[2][j]);
                }
                ct2_radix4_bf(ar, ai, br, bi, cr, ci, dr, di);
                _mm512_store_ps(re[b + j], ar);
                _mm512_store_ps(im[b + j], ai);
                _mm512_store_ps(re[b + j + 4], br);
                _mm512_store_ps(im[b + j + 4], bi);
                _mm512_store_ps(re[b + j + 8], cr);
                _mm512_store_ps(im[b + j + 8], ci);
                _mm512_store_ps(re[b + j + 12], dr);
                _mm512_store_ps(im[b + j + 12], di);
            }
        }
        for (int b = 0; b < 256; b += 64) {
            for (int j = 0; j < 16; ++j) {
                __m512 ar = _mm512_load_ps(re[b + j]), ai = _mm512_load_ps(im[b + j]);
                __m512 br = _mm512_load_ps(re[b + j + 16]), bi = _mm512_load_ps(im[b + j + 16]);
                __m512 cr = _mm512_load_ps(re[b + j + 32]), ci = _mm512_load_ps(im[b + j + 32]);
                __m512 dr = _mm512_load_ps(re[b + j + 48]), di = _mm512_load_ps(im[b + j + 48]);
                if (j > 0) {
                    ct2_cmul_scalar(br, bi, g_ct2_rfft512_tbl.w2_re[0][j], g_ct2_rfft512_tbl.w2_im[0][j]);
                    ct2_cmul_scalar(cr, ci, g_ct2_rfft512_tbl.w2_re[1][j], g_ct2_rfft512_tbl.w2_im[1][j]);
                    ct2_cmul_scalar(dr, di, g_ct2_rfft512_tbl.w2_re[2][j], g_ct2_rfft512_tbl.w2_im[2][j]);
                }
                ct2_radix4_bf(ar, ai, br, bi, cr, ci, dr, di);
                _mm512_store_ps(re[b + j], ar);
                _mm512_store_ps(im[b + j], ai);
                _mm512_store_ps(re[b + j + 16], br);
                _mm512_store_ps(im[b + j + 16], bi);
                _mm512_store_ps(re[b + j + 32], cr);
                _mm512_store_ps(im[b + j + 32], ci);
                _mm512_store_ps(re[b + j + 48], dr);
                _mm512_store_ps(im[b + j + 48], di);
            }
        }
        for (int j = 0; j < 64; ++j) {
            __m512 ar = _mm512_load_ps(re[j]), ai = _mm512_load_ps(im[j]);
            __m512 br = _mm512_load_ps(re[j + 64]), bi = _mm512_load_ps(im[j + 64]);
            __m512 cr = _mm512_load_ps(re[j + 128]), ci = _mm512_load_ps(im[j + 128]);
            __m512 dr = _mm512_load_ps(re[j + 192]), di = _mm512_load_ps(im[j + 192]);
            if (j > 0) {
                ct2_cmul_scalar(br, bi, g_ct2_rfft512_tbl.w3_re[0][j], g_ct2_rfft512_tbl.w3_im[0][j]);
                ct2_cmul_scalar(cr, ci, g_ct2_rfft512_tbl.w3_re[1][j], g_ct2_rfft512_tbl.w3_im[1][j]);
                ct2_cmul_scalar(dr, di, g_ct2_rfft512_tbl.w3_re[2][j], g_ct2_rfft512_tbl.w3_im[2][j]);
            }
            ct2_radix4_bf(ar, ai, br, bi, cr, ci, dr, di);
            _mm512_store_ps(re[j], ar);
            _mm512_store_ps(im[j], ai);
            _mm512_store_ps(re[j + 64], br);
            _mm512_store_ps(im[j + 64], bi);
            _mm512_store_ps(re[j + 128], cr);
            _mm512_store_ps(im[j + 128], ci);
            _mm512_store_ps(re[j + 192], dr);
            _mm512_store_ps(im[j + 192], di);
        }

        {
            const __m512 z0r = _mm512_load_ps(re[0]);
            const __m512 z0i = _mm512_load_ps(im[0]);
            const __m512 x0 = _mm512_add_ps(z0r, z0i);
            const __m512 x256 = _mm512_sub_ps(z0r, z0i);
            _mm512_store_ps(mag[0], _mm512_mul_ps(x0, x0));
            _mm512_store_ps(mag[256], _mm512_mul_ps(x256, x256));
            const __m512 z128r = _mm512_load_ps(re[128]);
            const __m512 z128i = _mm512_load_ps(im[128]);
            _mm512_store_ps(mag[128], _mm512_fmadd_ps(z128r, z128r, _mm512_mul_ps(z128i, z128i)));
        }
        const __m512 half = _mm512_set1_ps(0.5f);
        for (int k = 1; k < 128; ++k) {
            const int mk = 256 - k;
            const __m512 zkr = _mm512_load_ps(re[k]), zki = _mm512_load_ps(im[k]);
            const __m512 zmr = _mm512_load_ps(re[mk]), zmi = _mm512_load_ps(im[mk]);
            const __m512 er = _mm512_mul_ps(half, _mm512_add_ps(zkr, zmr));
            const __m512 ei = _mm512_mul_ps(half, _mm512_sub_ps(zki, zmi));
            const __m512 or_ = _mm512_mul_ps(half, _mm512_add_ps(zki, zmi));
            const __m512 oi_ = _mm512_mul_ps(half, _mm512_sub_ps(zmr, zkr));
            const __m512 wr = _mm512_set1_ps(g_ct2_rfft512_tbl.u_re[k]);
            const __m512 wi = _mm512_set1_ps(g_ct2_rfft512_tbl.u_im[k]);
            const __m512 wor = _mm512_fmsub_ps(or_, wr, _mm512_mul_ps(oi_, wi));
            const __m512 woi = _mm512_fmadd_ps(or_, wi, _mm512_mul_ps(oi_, wr));
            const __m512 xkr = _mm512_add_ps(er, wor);
            const __m512 xki = _mm512_add_ps(ei, woi);
            _mm512_store_ps(mag[k], _mm512_fmadd_ps(xkr, xkr, _mm512_mul_ps(xki, xki)));
            const __m512 xmr = _mm512_sub_ps(er, wor);
            const __m512 xmi = _mm512_sub_ps(ei, woi);
            _mm512_store_ps(mag[mk], _mm512_fmadd_ps(xmr, xmr, _mm512_mul_ps(xmi, xmi)));
        }

        for (int64_t m = 0; m < n_mels; ++m) {
            const int32_t s = k0[m];
            const int32_t e = k1[m];
            const float* wp = w + woff[m];
            __m512 acc = _mm512_setzero_ps();
            for (int32_t k = s; k < e; ++k) {
                acc = _mm512_fmadd_ps(_mm512_load_ps(mag[k]), _mm512_set1_ps(wp[k - s]), acc);
            }
            if (do_log) {
                acc = ct2_log_ps_avx512(_mm512_add_ps(acc, vguard));
            }
            _mm512_store_ps(mel_T[m], acc);
        }

        if (cnt == 16 && (n_mels & 15) == 0) {
            for (int64_t m0 = 0; m0 < n_mels; m0 += 16) {
                ct2_transpose_16x16_store(mel_T[m0], out + t0 * n_mels + m0, n_mels);
            }
        } else {
            for (int64_t lane = 0; lane < cnt; ++lane) {
                float* op = out + (t0 + lane) * n_mels;
                for (int64_t m = 0; m < n_mels; ++m) {
                    op[m] = mel_T[m][lane];
                }
            }
        }
    }
}
#endif
