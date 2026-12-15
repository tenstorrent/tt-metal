#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""High-throughput continuous-batching transcription server for Cohere Transcribe 2 Nano
on one Blackhole processor (1x1 mesh).

Key features:
- Process split: a single-threaded device process (the main process), a forked HTTP gateway process and
  a pool of forked CPU frontend worker processes, so the device loop never contends for the Python GIL.
- Raw non-blocking binary os.pipe IPC (zero pickle, zero feeder threads) + pre-faulted anonymous
  MAP_SHARED mmap rings (wav_mm & mel_mm) for zero-copy WAV ingestion and mel transfer.
- ThreadingHTTPServer with listen backlog 512, serialized wav_slot+read acquisition (eliminating
  100+ thread polling storms), and O(1) RIFF WAV multipart boundary jumping.
- AVX-512 log-mel frontend: a C++ kernel compiled once at startup with the host compiler
  (eager PyTorch if that fails). Hooks for CPU affinity exist (dev_cpu, pin_cpus) but main() leaves
  them unset, so no process is pinned.
- Smart encoder-window CQ1 async pre-staging: wakes immediately on chunk arrival during encoder
  execution windows to stage & DMA-upload the next batch on CQ1 while CQ0 executes.
- Graceful SIGTERM/SIGINT shutdown that cleanly stops gateway/workers, releases traces, and closes the device.
"""
import argparse
from collections import deque
import ctypes
from email.parser import BytesParser
from email.policy import HTTP
import fcntl
import hashlib
import heapq
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mmap
import multiprocessing as mp
import os
import queue
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

# Shared IPC globals inherited across fork() BEFORE opening Blackhole
_MEL_MM = None
_WAV_MM = None
_INFLIGHT_MM = None

# Binary pipe framing tags
_TAG_META = 1      # Gateway -> Device: (1, req_id, prompt_len) + prompt_len * uint32
_TAG_CHUNK = 2     # Gateway -> Device: (2, req_id, chunk_idx, mel_slot, L)
_TAG_CANCEL = 3    # Gateway -> Device: (3, req_id)
_TAG_QUIT = 4      # Gateway -> Device: (4,)

_TAG_FREE_MEL = 1  # Device -> Gateway: (1, mel_slot)
_TAG_DONE = 2      # Device -> Gateway: (2, req_id, chunk_idx, n_toks) + n_toks * uint32

_F_SETPIPE_SZ = 1031


def _set_pipe_size(fd, sz=1048576):
    try:
        fcntl.fcntl(fd, _F_SETPIPE_SZ, sz)
    except OSError:
        pass


def _write_all(fd, data):
    mv = memoryview(data)
    total = len(mv)
    sent = 0
    while sent < total:
        n = os.write(fd, mv[sent:])
        if n <= 0:
            raise BrokenPipeError("pipe closed")
        sent += n


class _MmapSliceReader:
    """Zero-copy file-like reader over a slice of shared mmap for soundfile.read."""
    __slots__ = ("_mv", "_pos", "_len")

    def __init__(self, mm, offset, length):
        self._mv = memoryview(mm)[offset : offset + length]
        self._pos = 0
        self._len = length

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        if whence == 0:
            p = offset
        elif whence == 1:
            p = self._pos + offset
        elif whence == 2:
            p = self._len + offset
        else:
            raise ValueError(f"unsupported whence {whence}")
        if p < 0:
            p = 0
        elif p > self._len:
            p = self._len
        self._pos = p
        return p

    def read(self, size=-1):
        if size is None or size < 0:
            end = self._len
        else:
            end = min(self._len, self._pos + size)
        out = self._mv[self._pos : end].tobytes()
        self._pos = end
        return out

    def readinto(self, b):
        n = min(len(b), self._len - self._pos)
        if n > 0:
            b[:n] = self._mv[self._pos : self._pos + n]
            self._pos += n
        return n

    def close(self):
        self._mv.release()


def _tune_glibc_malloc():
    """Keep large temporary buffers (fe.features STFT/mel, load_audio WAV) on the glibc heap
    instead of calling mmap/munmap and zero-page-faulting fresh pages for every large buffer.
    """
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        # M_MMAP_THRESHOLD=-3, M_TRIM_THRESHOLD=-1, M_TOP_PAD=-2 -> 128 MiB
        libc.mallopt(-3, 134217728)
        libc.mallopt(-1, 134217728)
        libc.mallopt(-2, 134217728)
    except Exception:
        pass


_FE_AVX512_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

static constexpr double PI = 3.1415926535897932384626433832795;

static bool g_inited = false;
static float g_w_r[256], g_w_i[256];
static float g_ur[129], g_ui[129];
static uint8_t g_bitrev4[256];

static void init_fft_tables() {
    if (g_inited) return;
    for (int k = 0; k < 256; ++k) {
        double a = -2.0 * PI * k / 256.0;
        g_w_r[k] = (float)cos(a);
        g_w_i[k] = (float)sin(a);
        int d0 = k & 3, d1 = (k >> 2) & 3, d2 = (k >> 4) & 3, d3 = (k >> 6) & 3;
        g_bitrev4[k] = (uint8_t)((d0 << 6) | (d1 << 4) | (d2 << 2) | d3);
    }
    for (int k = 0; k <= 128; ++k) {
        double a = -2.0 * PI * k / 512.0;
        g_ur[k] = (float)cos(a);
        g_ui[k] = (float)sin(a);
    }
    g_inited = true;
}

static inline __m512 avx512_logf(__m512 x) {
    const __m512i magic = _mm512_set1_epi32(0x3f3504f3);
    __m512i xi = _mm512_castps_si512(x);
    __m512i diff = _mm512_sub_epi32(xi, magic);
    __m512i e_i = _mm512_srai_epi32(diff, 23);
    __m512 e = _mm512_cvtepi32_ps(e_i);
    __m512i m_i = _mm512_add_epi32(_mm512_and_si512(diff, _mm512_set1_epi32(0x007fffff)), magic);
    __m512 m = _mm512_castsi512_ps(m_i);

    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 u = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    __m512 u2 = _mm512_mul_ps(u, u);
    __m512 p = _mm512_set1_ps(1.0f / 11.0f);
    p = _mm512_fmadd_ps(p, u2, _mm512_set1_ps(1.0f / 9.0f));
    p = _mm512_fmadd_ps(p, u2, _mm512_set1_ps(1.0f / 7.0f));
    p = _mm512_fmadd_ps(p, u2, _mm512_set1_ps(1.0f / 5.0f));
    p = _mm512_fmadd_ps(p, u2, _mm512_set1_ps(1.0f / 3.0f));
    p = _mm512_fmadd_ps(p, u2, one);
    __m512 log_m = _mm512_mul_ps(_mm512_add_ps(u, u), p);
    return _mm512_fmadd_ps(e, _mm512_set1_ps(0.6931471805599453f), log_m);
}

static inline void fft256_radix4_16x(__m512* __restrict__ ar, __m512* __restrict__ ai) {
    for (int k = 0; k < 256; k += 4) {
        __m512 r0 = ar[k],     i0 = ai[k];
        __m512 r1 = ar[k + 1], i1 = ai[k + 1];
        __m512 r2 = ar[k + 2], i2 = ai[k + 2];
        __m512 r3 = ar[k + 3], i3 = ai[k + 3];

        __m512 t0r = _mm512_add_ps(r0, r2), t0i = _mm512_add_ps(i0, i2);
        __m512 t1r = _mm512_sub_ps(r0, r2), t1i = _mm512_sub_ps(i0, i2);
        __m512 t2r = _mm512_add_ps(r1, r3), t2i = _mm512_add_ps(i1, i3);
        __m512 t3r = _mm512_sub_ps(r1, r3), t3i = _mm512_sub_ps(i1, i3);

        ar[k]     = _mm512_add_ps(t0r, t2r); ai[k]     = _mm512_add_ps(t0i, t2i);
        ar[k + 2] = _mm512_sub_ps(t0r, t2r); ai[k + 2] = _mm512_sub_ps(t0i, t2i);
        ar[k + 1] = _mm512_add_ps(t1r, t3i); ai[k + 1] = _mm512_sub_ps(t1i, t3r);
        ar[k + 3] = _mm512_sub_ps(t1r, t3i); ai[k + 3] = _mm512_add_ps(t1i, t3r);
    }

    for (int m = 4, step = 16; m < 256; m <<= 2, step <<= 2) {
        const int tw_stride = 256 / step;
        for (int base = 0; base < 256; base += step) {
            {
                int k0 = base, k1 = base + m, k2 = base + 2*m, k3 = base + 3*m;
                __m512 r0 = ar[k0], i0 = ai[k0];
                __m512 r1 = ar[k1], i1 = ai[k1];
                __m512 r2 = ar[k2], i2 = ai[k2];
                __m512 r3 = ar[k3], i3 = ai[k3];
                __m512 t0r = _mm512_add_ps(r0, r2), t0i = _mm512_add_ps(i0, i2);
                __m512 t1r = _mm512_sub_ps(r0, r2), t1i = _mm512_sub_ps(i0, i2);
                __m512 t2r = _mm512_add_ps(r1, r3), t2i = _mm512_add_ps(i1, i3);
                __m512 t3r = _mm512_sub_ps(r1, r3), t3i = _mm512_sub_ps(i1, i3);
                ar[k0] = _mm512_add_ps(t0r, t2r); ai[k0] = _mm512_add_ps(t0i, t2i);
                ar[k2] = _mm512_sub_ps(t0r, t2r); ai[k2] = _mm512_sub_ps(t0i, t2i);
                ar[k1] = _mm512_add_ps(t1r, t3i); ai[k1] = _mm512_sub_ps(t1i, t3r);
                ar[k3] = _mm512_sub_ps(t1r, t3i); ai[k3] = _mm512_add_ps(t1i, t3r);
            }
            for (int j = 1; j < m; ++j) {
                int idx1 = j * tw_stride;
                int idx2 = (idx1 << 1) & 255;
                int idx3 = (idx1 + idx2) & 255;
                __m512 w1r = _mm512_set1_ps(g_w_r[idx1]), w1i = _mm512_set1_ps(g_w_i[idx1]);
                __m512 w2r = _mm512_set1_ps(g_w_r[idx2]), w2i = _mm512_set1_ps(g_w_i[idx2]);
                __m512 w3r = _mm512_set1_ps(g_w_r[idx3]), w3i = _mm512_set1_ps(g_w_i[idx3]);

                int k0 = base + j, k1 = k0 + m, k2 = k1 + m, k3 = k2 + m;
                __m512 r0 = ar[k0], i0 = ai[k0];
                __m512 x1r = ar[k1], x1i = ai[k1];
                __m512 x2r = ar[k2], x2i = ai[k2];
                __m512 x3r = ar[k3], x3i = ai[k3];

                __m512 r1 = _mm512_fnmadd_ps(x1i, w1i, _mm512_mul_ps(x1r, w1r));
                __m512 i1 = _mm512_fmadd_ps(x1r, w1i, _mm512_mul_ps(x1i, w1r));
                __m512 r2 = _mm512_fnmadd_ps(x2i, w2i, _mm512_mul_ps(x2r, w2r));
                __m512 i2 = _mm512_fmadd_ps(x2r, w2i, _mm512_mul_ps(x2i, w2r));
                __m512 r3 = _mm512_fnmadd_ps(x3i, w3i, _mm512_mul_ps(x3r, w3r));
                __m512 i3 = _mm512_fmadd_ps(x3r, w3i, _mm512_mul_ps(x3i, w3r));

                __m512 t0r = _mm512_add_ps(r0, r2), t0i = _mm512_add_ps(i0, i2);
                __m512 t1r = _mm512_sub_ps(r0, r2), t1i = _mm512_sub_ps(i0, i2);
                __m512 t2r = _mm512_add_ps(r1, r3), t2i = _mm512_add_ps(i1, i3);
                __m512 t3r = _mm512_sub_ps(r1, r3), t3i = _mm512_sub_ps(i1, i3);

                ar[k0] = _mm512_add_ps(t0r, t2r); ai[k0] = _mm512_add_ps(t0i, t2i);
                ar[k2] = _mm512_sub_ps(t0r, t2r); ai[k2] = _mm512_sub_ps(t0i, t2i);
                ar[k1] = _mm512_add_ps(t1r, t3i); ai[k1] = _mm512_sub_ps(t1i, t3r);
                ar[k3] = _mm512_sub_ps(t1r, t3i); ai[k3] = _mm512_add_ps(t1i, t3r);
            }
        }
    }
}

extern "C" {

void fused_mel_dither_avx512(
    const float* __restrict__ x_in,
    const float* __restrict__ noise,
    float dither,
    int32_t n,
    float preemph,
    const float* __restrict__ win400,
    int32_t hop,
    int32_t nv,
    int32_t n_mels,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends,
    const float* __restrict__ w_vals,
    const int32_t* __restrict__ w_offs,
    float log_guard,
    float eps,
    float* __restrict__ out_mel
) {
    init_fft_tables();

    alignas(64) float strip[3200];
    alignas(64) __m512 ar[256];
    alignas(64) __m512 ai[256];
    alignas(64) __m512 pwr[257];
    alignas(64) double sum_m[128];
    memset(sum_m, 0, sizeof(sum_m));

    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512 vguard = _mm512_set1_ps(log_guard);
    const __m512 vdith = _mm512_set1_ps(dither);
    const __m512 vpre = _mm512_set1_ps(preemph);
    const __m512i vhop_idx = _mm512_setr_epi32(
        0*hop, 1*hop, 2*hop, 3*hop, 4*hop, 5*hop, 6*hop, 7*hop,
        8*hop, 9*hop, 10*hop, 11*hop, 12*hop, 13*hop, 14*hop, 15*hop
    );

    for (int32_t t0 = 0; t0 < nv; t0 += 16) {
        const int32_t cnt = (nv - t0 >= 16) ? 16 : (nv - t0);
        const int32_t base_s = t0 * hop - 200;
        const int32_t strip_len = (cnt - 1) * hop + 400;

        int32_t s_lo = 0;
        if (base_s < 0) {
            int32_t z = -base_s;
            if (z > strip_len) z = strip_len;
            memset(strip, 0, z * sizeof(float));
            s_lo = z;
        }
        int32_t s_hi = strip_len;
        if (base_s + strip_len > n) {
            s_hi = n - base_s;
            if (s_hi < 0) s_hi = 0;
            if (s_hi < strip_len) memset(strip + s_hi, 0, (strip_len - s_hi) * sizeof(float));
        }
        if (s_lo < s_hi) {
            int32_t i = s_lo;
            if (base_s + i == 0) {
                strip[i] = noise ? (x_in[0] + dither * noise[0]) : x_in[0];
                ++i;
            }
            if (noise) {
                for (; i + 16 <= s_hi; i += 16) {
                    const float* xp = x_in + base_s + i;
                    const float* np = noise + base_s + i;
                    __m512 cur = _mm512_fmadd_ps(vdith, _mm512_loadu_ps(np), _mm512_loadu_ps(xp));
                    __m512 prv = _mm512_fmadd_ps(vdith, _mm512_loadu_ps(np - 1), _mm512_loadu_ps(xp - 1));
                    _mm512_storeu_ps(strip + i, _mm512_fnmadd_ps(vpre, prv, cur));
                }
                for (; i < s_hi; ++i) {
                    int32_t idx = base_s + i;
                    float cur = x_in[idx] + dither * noise[idx];
                    float prv = x_in[idx - 1] + dither * noise[idx - 1];
                    strip[i] = cur - preemph * prv;
                }
            } else if (preemph == 0.0f) {
                memcpy(strip + s_lo, x_in + base_s + s_lo, (s_hi - s_lo) * sizeof(float));
            } else {
                for (; i + 16 <= s_hi; i += 16) {
                    const float* xp = x_in + base_s + i;
                    __m512 cur = _mm512_loadu_ps(xp);
                    __m512 prv = _mm512_loadu_ps(xp - 1);
                    _mm512_storeu_ps(strip + i, _mm512_fnmadd_ps(vpre, prv, cur));
                }
                for (; i < s_hi; ++i) {
                    int32_t idx = base_s + i;
                    strip[i] = x_in[idx] - preemph * x_in[idx - 1];
                }
            }
        }
        const int32_t full_strip_len = 15 * hop + 400;
        if (strip_len < full_strip_len) {
            memset(strip + strip_len, 0, (full_strip_len - strip_len) * sizeof(float));
        }

        const __m512 zero = _mm512_setzero_ps();
        for (int k = 0; k < 28; ++k) {
            uint8_t br = g_bitrev4[k];
            ar[br] = zero; ai[br] = zero;
        }
        for (int k = 28; k < 228; ++k) {
            int w_idx = (k - 28) * 2;
            __m512 w0 = _mm512_set1_ps(win400[w_idx]);
            __m512 w1 = _mm512_set1_ps(win400[w_idx + 1]);
            __m512 s0 = _mm512_i32gather_ps(vhop_idx, strip + w_idx, 4);
            __m512 s1 = _mm512_i32gather_ps(vhop_idx, strip + w_idx + 1, 4);
            uint8_t br = g_bitrev4[k];
            ar[br] = _mm512_mul_ps(s0, w0);
            ai[br] = _mm512_mul_ps(s1, w1);
        }
        for (int k = 228; k < 256; ++k) {
            uint8_t br = g_bitrev4[k];
            ar[br] = zero; ai[br] = zero;
        }

        fft256_radix4_16x(ar, ai);

        {
            __m512 z0r = ar[0], z0i = ai[0];
            __m512 x0 = _mm512_add_ps(z0r, z0i);
            __m512 x256 = _mm512_sub_ps(z0r, z0i);
            pwr[0] = _mm512_mul_ps(x0, x0);
            pwr[256] = _mm512_mul_ps(x256, x256);

            __m512 z128r = ar[128], z128i = ai[128];
            pwr[128] = _mm512_fmadd_ps(z128r, z128r, _mm512_mul_ps(z128i, z128i));
        }
        for (int k = 1; k < 128; ++k) {
            int mk = 256 - k;
            __m512 zkr = ar[k],  zki = ai[k];
            __m512 zmkr = ar[mk], zmki = ai[mk];

            __m512 fer = _mm512_mul_ps(vhalf, _mm512_add_ps(zkr, zmkr));
            __m512 fei = _mm512_mul_ps(vhalf, _mm512_sub_ps(zki, zmki));
            __m512 for_ = _mm512_mul_ps(vhalf, _mm512_add_ps(zki, zmki));
            __m512 foi = _mm512_mul_ps(vhalf, _mm512_sub_ps(zmkr, zkr));

            __m512 ur = _mm512_set1_ps(g_ur[k]), ui = _mm512_set1_ps(g_ui[k]);
            __m512 tr = _mm512_fnmadd_ps(ui, foi, _mm512_mul_ps(ur, for_));
            __m512 ti = _mm512_fmadd_ps(ur, foi, _mm512_mul_ps(ui, for_));

            __m512 xr1 = _mm512_add_ps(fer, tr), xi1 = _mm512_add_ps(fei, ti);
            __m512 xr2 = _mm512_sub_ps(fer, tr), xi2 = _mm512_sub_ps(fei, ti);
            pwr[k]  = _mm512_fmadd_ps(xr1, xr1, _mm512_mul_ps(xi1, xi1));
            pwr[mk] = _mm512_fmadd_ps(xr2, xr2, _mm512_mul_ps(xi2, xi2));
        }

        alignas(64) float blk[128 * 16];
        for (int32_t m = 0; m < n_mels; ++m) {
            const int32_t f0 = starts[m], f1 = ends[m];
            const float* wm = w_vals + w_offs[m];
            __m512 acc = vguard;
            for (int32_t f = f0; f < f1; ++f) {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wm[f - f0]), pwr[f], acc);
            }
            __m512 lv = avx512_logf(acc);
            _mm512_store_ps(blk + m * 16, lv);
            if (cnt == 16) {
                sum_m[m] += (double)_mm512_reduce_add_ps(lv);
            } else {
                const float* bp = blk + m * 16;
                double s = 0.0;
                for (int32_t l = 0; l < cnt; ++l) s += (double)bp[l];
                sum_m[m] += s;
            }
        }
        for (int32_t l = 0; l < cnt; ++l) {
            float* dst = out_mel + (int64_t)(t0 + l) * n_mels;
            for (int32_t m = 0; m < n_mels; ++m) {
                dst[m] = blk[m * 16 + l];
            }
        }
    }

    alignas(64) float mean_m[128];
    alignas(64) double var_m[128];
    const double inv_nv = 1.0 / (double)nv;
    for (int32_t m = 0; m < n_mels; ++m) {
        mean_m[m] = (float)(sum_m[m] * inv_nv);
        var_m[m] = 0.0;
    }
    for (int32_t t = 0; t < nv; ++t) {
        const float* om = out_mel + (int64_t)t * n_mels;
        for (int32_t m = 0; m < n_mels; m += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(om + m), _mm512_load_ps(mean_m + m));
            __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(d));
            __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(d, 1));
            _mm512_store_pd(var_m + m, _mm512_fmadd_pd(d0, d0, _mm512_load_pd(var_m + m)));
            _mm512_store_pd(var_m + m + 8, _mm512_fmadd_pd(d1, d1, _mm512_load_pd(var_m + m + 8)));
        }
    }
    alignas(64) float inv_std_m[128];
    const double inv_nm1 = 1.0 / (double)(nv - 1);
    for (int32_t m = 0; m < n_mels; ++m) {
        float sd = (float)sqrt(var_m[m] * inv_nm1);
        inv_std_m[m] = 1.0f / (sd + eps);
    }
    for (int32_t t = 0; t < nv; ++t) {
        float* om = out_mel + (int64_t)t * n_mels;
        for (int32_t m = 0; m < n_mels; m += 16) {
            __m512 v = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(om + m), _mm512_load_ps(mean_m + m)), _mm512_load_ps(inv_std_m + m));
            _mm512_storeu_ps(om + m, v);
        }
    }
}

}
"""


def _load_fe_avx512_lib():
    """Compile (once into shared cache) and load the 16-frame vertical AVX-512 RFFT+mel+log+norm kernel."""
    h = hashlib.sha256(_FE_AVX512_CPP.encode()).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "ct2_fe_avx512")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"fe_{h}.so")
    if not os.path.exists(so_path):
        src_path = os.path.join(cache_dir, f"fe_{h}.{os.getpid()}.cpp")
        tmp_so = os.path.join(cache_dir, f"fe_{h}.{os.getpid()}.so")
        with open(src_path, "w") as f:
            f.write(_FE_AVX512_CPP)
        last_err = None
        compiled = False
        for cxx in ("clang++-20", "clang++", "g++"):
            try:
                subprocess.check_call(
                    [cxx, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", src_path, "-o", tmp_so],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                compiled = True
                break
            except Exception as err:
                last_err = err
        try:
            os.remove(src_path)
        except OSError:
            pass
        if not compiled:
            try:
                os.remove(tmp_so)
            except OSError:
                pass
            raise RuntimeError(f"failed to compile AVX-512 fe kernel: {last_err}")
        os.replace(tmp_so, so_path)
    return ctypes.CDLL(so_path)


def _make_fe_avx512_mode(lib, fe):
    """Zero-recompile TorchFunctionMode for fe.features fusing STFT+power+sparse_mel+log+norm in AVX-512.
    Replaces torch.compile(fe.features) which hit torch._dynamo guard specialization (`n == <const>`)
    on unseen chunk lengths and fell back to eager torch.stft after cache_size_limit.
    """
    import numpy as np
    import torch
    from torch.overrides import TorchFunctionMode
    from ct2.frontend import EPSILON, LOG_ZERO_GUARD_VALUE

    fn_c = lib.fused_mel_dither_avx512
    fn_c.restype = None
    fn_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int32,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    mf_c = fe.mel_filters.contiguous()
    if mf_c.shape != (128, 257):
        return None
    starts, ends, w_vals, w_offs = [], [], [], []
    for r in range(mf_c.shape[0]):
        nz = torch.nonzero(mf_c[r], as_tuple=False).flatten()
        if nz.numel() == 0:
            return None
        s, e = int(nz[0]), int(nz[-1]) + 1
        if not (mf_c[r, s:e] != 0).all().item():
            return None
        w_offs.append(len(w_vals))
        starts.append(s)
        ends.append(e)
        w_vals.extend(mf_c[r, s:e].tolist())
    sa = np.array(starts, dtype=np.int32)
    ea = np.array(ends, dtype=np.int32)
    wa = np.array(w_vals, dtype=np.float32)
    oa = np.array(w_offs, dtype=np.int32)
    win400 = torch.hann_window(400, periodic=False).contiguous()
    c_zero_p = ctypes.c_void_p(0)
    c_zero_f = ctypes.c_float(0.0)
    c_160 = ctypes.c_int32(160)
    c_128 = ctypes.c_int32(128)
    c_guard = ctypes.c_float(float(LOG_ZERO_GUARD_VALUE))
    c_eps = ctypes.c_float(float(EPSILON))

    class _MelProxy(torch.Tensor):
        @staticmethod
        def __new__(cls, shape, out_mel, nv):
            t = torch.Tensor._make_wrapper_subclass(cls, shape, dtype=torch.float32)
            t._out_mel = out_mel
            t._nv = nv
            return t

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            raise RuntimeError(f"unexpected _MelProxy dispatch: {func}")

    class _FastFeMode(TorchFunctionMode):
        def __init__(self):
            self.scratch = torch.empty((4096, 128), dtype=torch.float32)
            self._keep = (sa, ea, wa, oa, win400)
            self.p_sa = ctypes.c_void_p(sa.ctypes.data)
            self.p_ea = ctypes.c_void_p(ea.ctypes.data)
            self.p_wa = ctypes.c_void_p(wa.ctypes.data)
            self.p_oa = ctypes.c_void_p(oa.ctypes.data)
            self.win400 = win400
            self.p_win = ctypes.c_void_p(win400.data_ptr())

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            if func is torch.hann_window and args == (400,) and kwargs.get("periodic") is False:
                return self.win400
            if func is torch.stft:
                x = args[0]
                n_fft = args[1] if len(args) > 1 else kwargs.get("n_fft")
                hop = kwargs.get("hop_length")
                win_len = kwargs.get("win_length")
                if (
                    x.ndim == 2
                    and x.shape[0] == 1
                    and x.dtype == torch.float32
                    and n_fft == 512
                    and hop == 160
                    and win_len == 400
                    and kwargs.get("return_complex") is True
                    and kwargs.get("pad_mode") == "constant"
                ):
                    n = int(x.shape[1])
                    nv = n // 160
                    if nv >= 2:
                        if nv > self.scratch.shape[0]:
                            self.scratch = torch.empty((nv, 128), dtype=torch.float32)
                        xc = x if x.is_contiguous() else x.contiguous()
                        out_mel = self.scratch[:nv]
                        fn_c(
                            ctypes.c_void_p(xc.data_ptr()),
                            c_zero_p,
                            c_zero_f,
                            ctypes.c_int32(n),
                            c_zero_f,
                            self.p_win,
                            c_160,
                            ctypes.c_int32(nv),
                            c_128,
                            self.p_sa,
                            self.p_ea,
                            self.p_wa,
                            self.p_oa,
                            c_guard,
                            c_eps,
                            ctypes.c_void_p(out_mel.data_ptr()),
                        )
                        return _MelProxy((1, 257, nv + 1), out_mel, nv)
            for a in args:
                if isinstance(a, _MelProxy):
                    if getattr(func, "__name__", "") == "__get__":
                        return func(*args, **kwargs)
                    if func is torch.Tensor.permute:
                        return _MelProxy((1, a._nv + 1, 128), a._out_mel, a._nv)
                    if func is torch.Tensor.__getitem__ or func is torch.Tensor.contiguous:
                        return a._out_mel
                    return a
            return func(*args, **kwargs)

    return _FastFeMode()


def _mp_fe_worker_loop(
    fe,
    fe_mode,
    Hin,
    mel_bins,
    n_mel_slots,
    req_q,
    res_q,
    free_mel_q,
    free_wav_q,
    stop_ev,
):
    import numpy as np
    import torch

    mel_mm = _MEL_MM
    wav_mm = _WAV_MM
    mel_arr = torch.from_numpy(
        np.frombuffer(mel_mm, dtype=np.uint16).reshape(n_mel_slots, Hin, mel_bins)
    ).view(torch.bfloat16)

    res_q.put(("READY",))
    try:
        while not stop_ev.is_set():
            try:
                item = req_q.get(timeout=0.05)
            except queue.Empty:
                continue
            req_id, wav_slot, file_off, file_len, raw_fallback, language, mode = item
            try:
                prompt = fe.prompt_ids(language, mode)
                if wav_slot >= 0:
                    rdr = _MmapSliceReader(wav_mm, file_off, file_len)
                    try:
                        audio = fe.load_audio(rdr)
                    finally:
                        rdr.close()
                    free_wav_q.put(wav_slot)
                    wav_slot = -1
                else:
                    audio = fe.load_audio(raw_fallback)
                    del raw_fallback

                dur = len(audio) / 16000.0
                wav = torch.as_tensor(audio, dtype=torch.float32)
                chunks = fe.split_chunks(wav)
                n_chunks = len(chunks)
                res_q.put(("META", req_id, dur, n_chunks, prompt))

                with torch.no_grad():
                    for idx, ch in enumerate(chunks):
                        if stop_ev.is_set():
                            break
                        n = int(ch.shape[0])
                        if fe_mode is not None and n >= 320:
                            with fe_mode:
                                mel, L = fe.features(ch)
                        else:
                            mel, L = fe.features(ch)
                        mel_slot = None
                        while not stop_ev.is_set():
                            try:
                                mel_slot = free_mel_q.get(timeout=0.05)
                                break
                            except queue.Empty:
                                continue
                        if mel_slot is None:
                            break
                        L_copy = min(int(mel.shape[0]), Hin)
                        dst = mel_arr[mel_slot]
                        dst[:L_copy].copy_(mel[:L_copy])
                        if L_copy < Hin:
                            # Subsampler Stage 0 reads at most 2 rows past L_copy (h_center + 1 <= L_in + 1)
                            dst[L_copy : min(L_copy + 2, Hin)].zero_()
                        res_q.put(("CHUNK", req_id, idx, mel_slot, int(L)))
            except Exception as err:
                if wav_slot >= 0:
                    try:
                        free_wav_q.put(wav_slot)
                    except Exception:
                        pass
                res_q.put(("ERR", req_id, type(err).__name__, str(err)))
    finally:
        del mel_arr
        import gc
        gc.collect()
        for mm in (mel_mm, wav_mm):
            try:
                mm.close()
            except Exception:
                pass


def _mp_fe_worker(
    worker_idx,
    model_dir,
    Hin,
    mel_bins,
    n_mel_slots,
    wav_slot_bytes,
    req_q,
    res_q,
    free_mel_q,
    free_wav_q,
    stop_ev,
    compiled_ev,
    pin_cpus,
):
    """Independent single-threaded forked CPU frontend worker process.
    Worker 0 compiles the AVX-512 log-mel kernel once into the shared cache (eager PyTorch if that fails)
    and signals compiled_ev; sibling workers then load the compiled .so from the cache.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if pin_cpus:
        try:
            os.sched_setaffinity(0, pin_cpus)
        except OSError:
            pass
    _tune_glibc_malloc()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        os.nice(2)
    except OSError:
        pass

    import torch
    from ct2.frontend import FrontEnd

    torch.set_num_threads(1)
    fe = FrontEnd(model_dir)

    fe_mode = None
    try:
        if worker_idx != 0:
            while not compiled_ev.is_set() and not stop_ev.is_set():
                compiled_ev.wait(timeout=0.05)

        t0 = time.perf_counter()
        lib = _load_fe_avx512_lib()
        fe_mode = _make_fe_avx512_mode(lib, fe)
        if fe_mode is not None:
            with torch.no_grad(), fe_mode:
                fe.features(torch.zeros(16000, dtype=torch.float32))
        if worker_idx == 0:
            print(f"fe-worker-0: avx512 mode ready in {time.perf_counter() - t0:.2f}s", flush=True)
    except Exception as e:
        if worker_idx == 0:
            print(f"fe-worker-0: avx512 mode fallback to eager ({e})", flush=True)
        fe_mode = None
    finally:
        if worker_idx == 0:
            compiled_ev.set()

    _mp_fe_worker_loop(
        fe, fe_mode, Hin, mel_bins, n_mel_slots,
        req_q, res_q, free_mel_q, free_wav_q, stop_ev,
    )


def parse_multipart_slice(ctype, buf, base_off, length):
    """Fast zero-copy multipart/form-data parser operating directly on `buf[base_off : base_off + length]`
    (works on both mmap.mmap and bytearray). Uses O(1) RIFF WAV length skip when exact boundary follows,
    falling back to C-level `buf.find` or BytesParser.
    Returns (fields, files) where each files[name] is (abs_start, abs_end) or bytes.
    """
    end_off = base_off + length
    boundary = None
    for part in ctype.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part[9:].strip()
            if len(boundary) >= 2 and boundary[0] == '"' and boundary[-1] == '"':
                boundary = boundary[1:-1]
            break
    if not boundary:
        return _parse_multipart_fallback(ctype, bytes(buf[base_off:end_off]))

    delim = b"--" + boundary.encode("latin-1")
    fields, files = {}, {}
    pos = buf.find(delim, base_off, end_off)
    if pos < 0:
        return _parse_multipart_fallback(ctype, bytes(buf[base_off:end_off]))

    delim_len = len(delim)
    while pos >= 0:
        pos += delim_len
        if pos + 2 <= end_off and buf[pos : pos + 2] == b"--":
            break
        if pos + 2 <= end_off and buf[pos : pos + 2] == b"\r\n":
            pos += 2
        elif pos + 1 <= end_off and buf[pos : pos + 1] == b"\n":
            pos += 1

        hdr_end = buf.find(b"\r\n\r\n", pos, end_off)
        sep_len = 4
        if hdr_end < 0:
            hdr_end = buf.find(b"\n\n", pos, end_off)
            sep_len = 2
            if hdr_end < 0:
                break

        hdr_bytes = bytes(buf[pos:hdr_end])
        data_start = hdr_end + sep_len

        name = None
        filename = None
        for line in hdr_bytes.split(b"\n"):
            line_s = line.strip()
            if line_s.lower().startswith(b"content-disposition:"):
                text = line_s.decode("latin-1", errors="replace")
                for seg in text.split(";"):
                    seg = seg.strip()
                    if seg.startswith("name="):
                        name = seg[5:].strip().strip('"')
                    elif seg.startswith("filename="):
                        filename = seg[9:].strip().strip('"')

        next_pos = -1
        data_end = -1
        # O(1) exact RIFF WAV boundary jump: avoids scanning 40+ MB of PCM audio
        if (filename is not None or name == "file") and data_start + 8 <= end_off:
            if buf[data_start : data_start + 4] == b"RIFF":
                riff_sz = struct.unpack("<I", buf[data_start + 4 : data_start + 8])[0]
                cand = data_start + 8 + riff_sz
                if cand + 2 + delim_len <= end_off and buf[cand : cand + 2] == b"\r\n" and buf[cand + 2 : cand + 2 + delim_len] == delim:
                    data_end = cand
                    next_pos = cand + 2
                elif cand + 1 + delim_len <= end_off and buf[cand : cand + 1] == b"\n" and buf[cand + 1 : cand + 1 + delim_len] == delim:
                    data_end = cand
                    next_pos = cand + 1

        if next_pos < 0:
            next_pos = buf.find(delim, data_start, end_off)
            if next_pos < 0:
                break
            data_end = next_pos
            if data_end >= data_start + 2 and buf[data_end - 2 : data_end] == b"\r\n":
                data_end -= 2
            elif data_end >= data_start + 1 and buf[data_end - 1 : data_end] == b"\n":
                data_end -= 1

        if name is not None:
            if filename is not None or name == "file":
                if data_end > data_start:
                    files[name] = (data_start, data_end)
            else:
                fields[name] = bytes(buf[data_start:data_end]).decode("utf-8", errors="replace").strip()
        pos = next_pos

    return fields, files


def _parse_multipart_fallback(ctype, body):
    body_b = bytes(body) if isinstance(body, bytearray) else body
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body_b)
    if not msg.is_multipart():
        raise ValueError("expected multipart/form-data")
    fields, files = {}, {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name is None:
            continue
        data = part.get_payload(decode=True) or b""
        if part.get_filename() is not None or name == "file":
            files[name] = data
        else:
            fields[name] = data.decode("utf-8", errors="replace").strip()
    return fields, files


class FastThreadingHTTPServer(ThreadingHTTPServer):
    request_queue_size = 512
    allow_reuse_address = True
    daemon_threads = True

    def get_request(self):
        conn, addr = super().get_request()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return conn, addr


class RequestState:
    __slots__ = (
        "req_id", "language", "mode", "stream", "out", "t0", "dur",
        "n_chunks", "texts", "remaining", "failed",
    )

    def __init__(self, req_id, language, mode, stream, out):
        self.req_id = req_id
        self.language = language
        self.mode = mode
        self.stream = stream
        self.out = out
        self.t0 = time.time()
        self.dur = 0.0
        self.n_chunks = 0
        self.texts = None
        self.remaining = 0
        self.failed = False


class GatewayEngine:
    """Runs inside the forked HTTP Gateway process (zero Blackhole device state!).
    Bridges the HTTP handler threads, fe-proc workers, post-decode tokenization,
    and binary os.pipe IPC to the 1-thread Blackhole Device Process.
    """

    def __init__(
        self,
        fe,
        n_workers,
        wav_mm,
        wav_slot_bytes,
        req_q,
        res_q,
        free_mel_q,
        free_wav_q,
        chunk_w_fd,
        done_r_fd,
        inflight_mm,
        ready_ev,
        stop_ev,
    ):
        self.fe = fe
        self.n_workers = n_workers
        self.wav_mm = wav_mm
        self.wav_slot_bytes = wav_slot_bytes
        self.req_q = req_q
        self.res_q = res_q
        self.free_mel_q = free_mel_q
        self.free_wav_q = free_wav_q
        self.chunk_w_fd = chunk_w_fd
        self.done_r_fd = done_r_fd
        self.inflight_mm = inflight_mm
        self.ready_ev = ready_ev
        self.stop_ev = stop_ev

        self.post_q = queue.Queue()
        self._lock = threading.Lock()
        self._next_req_id = 1
        self._reqs = {}
        self._inflight_fe = 0
        self._lpt_heap = []
        self._in_worker_q = 0
        self._set_inflight_shm(0)

        self._res_thr = threading.Thread(target=self._res_reader, name="gw-res-reader", daemon=True)
        self._done_thr = threading.Thread(target=self._done_reader, name="gw-done-reader", daemon=True)
        self._post_thr = threading.Thread(target=self._post_worker, name="gw-post-decode", daemon=True)
        self._res_thr.start()
        self._done_thr.start()
        self._post_thr.start()

    def _set_inflight_shm(self, val):
        struct.pack_into("<i", self.inflight_mm, 0, val if val > 0 else 0)

    def acquire_wav_slot(self):
        while not self.stop_ev.is_set():
            try:
                return self.free_wav_q.get(timeout=0.05)
            except queue.Empty:
                continue
        raise RuntimeError("server shutting down")

    def release_wav_slot(self, wav_slot):
        if wav_slot >= 0:
            self.free_wav_q.put(wav_slot)

    def _dispatch_lpt_locked(self):
        cap = self.n_workers + 2
        while self._in_worker_q < cap and self._lpt_heap:
            _, _, item = heapq.heappop(self._lpt_heap)
            self._in_worker_q += 1
            self.req_q.put(item)

    def submit_slot(self, wav_slot, file_off, file_len, raw_fallback, language, mode, out, stream):
        with self._lock:
            req_id = self._next_req_id
            self._next_req_id += 1
            req = RequestState(req_id, language, mode, stream, out)
            self._reqs[req_id] = req
            self._inflight_fe += 1
            self._set_inflight_shm(self._inflight_fe)
            size_key = file_len if wav_slot >= 0 else (len(raw_fallback) if raw_fallback else 0)
            item = (req_id, wav_slot, file_off, file_len, raw_fallback, language, mode)
            heapq.heappush(self._lpt_heap, (-size_key, req_id, item))
            self._dispatch_lpt_locked()

    def _res_reader(self):
        """Receives META/CHUNK/ERR from fe-proc workers and writes compact binary frames to Device Process."""
        cw = self.chunk_w_fd
        pack_chunk = struct.Struct("<IIIII").pack
        pack_cancel = struct.Struct("<II").pack
        while not self.stop_ev.is_set():
            try:
                msg = self.res_q.get(timeout=0.05)
            except queue.Empty:
                continue
            tag = msg[0]
            if tag == "READY":
                continue
            if tag == "META":
                _, req_id, dur, n_chunks, prompt = msg
                with self._lock:
                    if self._in_worker_q > 0:
                        self._in_worker_q -= 1
                    self._dispatch_lpt_locked()
                    req = self._reqs.get(req_id)
                    if req is None:
                        continue
                    req.dur = dur
                    req.n_chunks = n_chunks
                    req.texts = [""] * n_chunks
                    req.remaining = n_chunks
                    if n_chunks == 0:
                        self._inflight_fe -= 1
                        self._set_inflight_shm(self._inflight_fe)
                        self._reqs.pop(req_id, None)
                    else:
                        self._inflight_fe += n_chunks - 1
                        self._set_inflight_shm(self._inflight_fe)
                if n_chunks == 0:
                    req.out.put(("", req.dur, req.language))
                else:
                    plen = len(prompt)
                    frame = struct.pack(f"<III{plen}I", _TAG_META, req_id, plen, *prompt)
                    try:
                        _write_all(cw, frame)
                    except OSError:
                        break
            elif tag == "CHUNK":
                _, req_id, idx, mel_slot, L = msg
                with self._lock:
                    req = self._reqs.get(req_id)
                    self._inflight_fe -= 1
                    self._set_inflight_shm(self._inflight_fe)
                if req is None or req.failed:
                    self.free_mel_q.put(mel_slot)
                else:
                    try:
                        _write_all(cw, pack_chunk(_TAG_CHUNK, req_id, idx, mel_slot, L))
                    except OSError:
                        self.free_mel_q.put(mel_slot)
                        break
            elif tag == "ERR":
                _, req_id, exc_type, exc_msg = msg
                with self._lock:
                    if self._in_worker_q > 0:
                        self._in_worker_q -= 1
                    self._dispatch_lpt_locked()
                    req = self._reqs.pop(req_id, None)
                    self._inflight_fe -= 1
                    self._set_inflight_shm(self._inflight_fe)
                if req is not None and not req.failed:
                    req.failed = True
                    try:
                        _write_all(cw, pack_cancel(_TAG_CANCEL, req_id))
                    except OSError:
                        pass
                    print(f"frontend failed: {exc_type}: {exc_msg}", file=sys.stderr, flush=True)
                    err = ValueError(exc_msg) if exc_type == "ValueError" else RuntimeError(f"{exc_type}: {exc_msg}")
                    req.out.put(err)

    def _done_reader(self):
        """Reads binary FREE_MEL and DONE frames from Device Process."""
        dr = self.done_r_fd
        buf = bytearray()
        unpack_u32 = struct.Struct("<I").unpack_from
        unpack_free = struct.Struct("<II").unpack_from
        unpack_done_hdr = struct.Struct("<IIII").unpack_from
        while True:
            try:
                data = os.read(dr, 65536)
            except OSError:
                break
            if not data:
                break
            buf.extend(data)
            pos = 0
            blen = len(buf)
            while blen - pos >= 4:
                tag = unpack_u32(buf, pos)[0]
                if tag == _TAG_FREE_MEL:
                    if blen - pos < 8:
                        break
                    _, mel_slot = unpack_free(buf, pos)
                    pos += 8
                    self.free_mel_q.put(mel_slot)
                elif tag == _TAG_DONE:
                    if blen - pos < 16:
                        break
                    _, req_id, cidx, n_toks = unpack_done_hdr(buf, pos)
                    need = 16 + 4 * n_toks
                    if blen - pos < need:
                        break
                    ids = list(struct.unpack_from(f"<{n_toks}I", buf, pos + 16))
                    pos += need
                    self.post_q.put((req_id, cidx, ids))
                else:
                    pos = blen
                    break
            if pos:
                del buf[:pos]

    def _post_worker(self):
        """Decodes finished chunk token IDs and joins transcripts."""
        fe = self.fe
        while not self.stop_ev.is_set():
            try:
                req_id, cidx, ids = self.post_q.get(timeout=0.05)
            except queue.Empty:
                continue
            with self._lock:
                req = self._reqs.get(req_id)
            if req is None or req.failed:
                continue
            text_piece = fe.decode(ids)
            req.texts[cidx] = text_piece
            req.remaining -= 1
            if req.remaining == 0 and not req.failed:
                with self._lock:
                    self._reqs.pop(req_id, None)
                final_text = fe.join(req.texts, req.language)
                elapsed = time.time() - req.t0
                print(
                    f"request: {req.dur:.1f}s audio, lang {req.language}, "
                    f"{req.n_chunks} chunk(s), {elapsed:.2f}s"
                    f"{' stream' if req.stream else ''}",
                    flush=True,
                )
                if req.stream:
                    req.out.put(final_text)
                req.out.put((final_text, req.dur, req.language))


def make_handler(engine):
    http_read_sem = threading.Semaphore(1)
    wav_mm = engine.wav_mm
    slot_bytes = engine.wav_slot_bytes
    ready_ev = engine.ready_ev

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        rbufsize = 65536

        def _send(self, code, payload, ctype="application/json"):
            body = payload if isinstance(payload, bytes) else payload.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _start_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return True

        def _event(self, event):
            try:
                self.wfile.write(b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
            except OSError:
                pass

        def _error(self, code, msg):
            self._send(
                code,
                json.dumps({"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}}),
            )

        def do_GET(self):
            if self.path == "/health":
                ok = ready_ev.is_set()
                self._send(200 if ok else 503, json.dumps({"status": "ok" if ok else "loading"}))
            else:
                self._error(404, "not found")

        def do_POST(self):
            if self.path.split("?")[0] != "/v1/audio/transcriptions":
                self._error(404, "not found")
                return
            wav_slot = -1
            file_off = 0
            file_len = 0
            raw_fallback = None
            try:
                n = int(self.headers.get("Content-Length", "0"))
                ctype = self.headers.get("Content-Type", "")
                if 0 < n <= slot_bytes:
                    # Serialize slot acquisition + socket read so at most 1 thread waits on free_wav_q
                    with http_read_sem:
                        wav_slot = engine.acquire_wav_slot()
                        off = wav_slot * slot_bytes
                        mv = memoryview(wav_mm)[off : off + n]
                        got = 0
                        while got < n:
                            r = self.rfile.readinto(mv[got:])
                            if not r:
                                break
                            got += r
                        mv.release()
                    fields, files = parse_multipart_slice(ctype, wav_mm, off, got)
                    if "file" not in files or not files["file"]:
                        raise ValueError("missing 'file'")
                    fval = files.pop("file")
                    if isinstance(fval, tuple):
                        file_off, file_end = fval
                        file_len = file_end - file_off
                    else:
                        raw_fallback = fval
                        engine.release_wav_slot(wav_slot)
                        wav_slot = -1
                else:
                    with http_read_sem:
                        buf = bytearray(n)
                        mv = memoryview(buf)
                        got = 0
                        while got < n:
                            r = self.rfile.readinto(mv[got:])
                            if not r:
                                break
                            got += r
                        mv.release()
                    if got != n:
                        del buf[got:]
                    fields, files = parse_multipart_slice(ctype, buf, 0, len(buf))
                    if "file" not in files or not files["file"]:
                        raise ValueError("missing 'file'")
                    fval = files.pop("file")
                    if isinstance(fval, tuple):
                        s0, s1 = fval
                        raw_fallback = bytes(buf[s0:s1])
                    else:
                        raw_fallback = fval
                    del buf

                fmt = fields.get("response_format", "json") or "json"
                if fmt not in ("json", "text", "verbose_json"):
                    raise ValueError(f"unsupported response_format {fmt!r}")
                language = fields.get("language") or None
                mode = fields.get("transcript_mode", "verbatim") or "verbatim"
                stream = (fields.get("stream", "") or "").lower() in ("true", "1")
                if stream and fmt != "json":
                    raise ValueError("stream=true needs response_format json")
            except Exception as err:
                if wav_slot >= 0:
                    engine.release_wav_slot(wav_slot)
                self._error(400, str(err))
                return

            out = queue.Queue()
            engine.submit_slot(wav_slot, file_off, file_len, raw_fallback, language, mode, out, stream)
            raw_fallback = None
            res = out.get()
            started = False
            sent = ""
            while isinstance(res, str):
                if len(res) > len(sent) and res.startswith(sent):
                    d, sent = res[len(sent):], res
                    if d:
                        started = started or self._start_stream()
                        self._event({"type": "transcript.text.delta", "delta": d})
                res = out.get()
            if isinstance(res, Exception):
                if started:
                    return
                self._error(400 if isinstance(res, ValueError) else 500, f"{type(res).__name__}: {res}")
                return
            text, dur, lang = res
            if stream:
                started = started or self._start_stream()
                if text.startswith(sent) and len(text) > len(sent):
                    self._event({"type": "transcript.text.delta", "delta": text[len(sent):]})
                self._event({"type": "transcript.text.done", "text": text})
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
                return
            if fmt == "text":
                self._send(200, text + "\n", "text/plain; charset=utf-8")
            elif fmt == "verbose_json":
                self._send(
                    200,
                    json.dumps(
                        {"task": "transcribe", "language": lang, "duration": dur, "text": text, "segments": []},
                        ensure_ascii=False,
                    ),
                )
            else:
                self._send(200, json.dumps({"text": text}, ensure_ascii=False))

        def log_message(self, *args):
            pass

    return Handler


def _gateway_proc_main(
    host,
    port,
    model_dir,
    n_workers,
    n_mel_slots,
    n_wav_slots,
    wav_slot_bytes,
    req_q,
    res_q,
    free_mel_q,
    free_wav_q,
    chunk_w_fd,
    done_r_fd,
    ready_ev,
    gw_bound_ev,
    fe_ready_ev,
    stop_ev,
    pin_cpus,
):
    """Separate HTTP + Frontend-Coordinator + Post-Decode Process (zero Blackhole/ttnn state)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if pin_cpus:
        try:
            os.sched_setaffinity(0, pin_cpus)
        except OSError:
            pass
    _tune_glibc_malloc()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    # Populate free slot queues AFTER fork() so the parent never spawns QueueFeederThreads before fork!
    for i in range(n_mel_slots):
        free_mel_q.put(i)
    for i in range(n_wav_slots):
        free_wav_q.put(i)

    from ct2.frontend import FrontEnd
    fe = FrontEnd(model_dir)

    # Wait for all fe-proc workers to finish loading the frontend kernel BEFORE serving requests
    ready = 0
    while ready < n_workers and not stop_ev.is_set():
        try:
            msg = res_q.get(timeout=0.1)
            if msg[0] == "READY":
                ready += 1
        except queue.Empty:
            continue
    fe_ready_ev.set()

    engine = GatewayEngine(
        fe, n_workers, _WAV_MM, wav_slot_bytes,
        req_q, res_q, free_mel_q, free_wav_q,
        chunk_w_fd, done_r_fd, _INFLIGHT_MM,
        ready_ev, stop_ev,
    )
    server = FastThreadingHTTPServer((host, port), make_handler(engine))
    srv_thr = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thr.start()
    gw_bound_ev.set()

    try:
        while not stop_ev.is_set():
            stop_ev.wait(timeout=0.1)
    finally:
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        for fd in (chunk_w_fd, done_r_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        for mm in (_MEL_MM, _WAV_MM, _INFLIGHT_MM):
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass


def run_device_loop(model, mel_mm, n_mel_slots, Hin, mel_bins, chunk_r_fd, done_w_fd, inflight_mm, stop_ev, dev_cpu=None):
    """100% single-threaded Blackhole device loop (ZERO Python GIL contention!).
    Communicates with Gateway via non-blocking raw binary os.pipe FDs + shared mel_mm.
    """
    if dev_cpu is not None:
        try:
            os.sched_setaffinity(0, {dev_cpu})
        except OSError:
            pass

    import numpy as np

    mel_arr = np.frombuffer(mel_mm, dtype=np.uint16).reshape(n_mel_slots, Hin, mel_bins)

    dec = model.dec
    B = model.dec_batch
    B_enc = model.enc_batch
    Tp = model.Tp
    n_blk = dec.n_cross_blocks
    eos_id = model.cfg.eos_id
    max_len = model.cfg.max_length
    scratch_slot = model.scratch_pool_slot
    use_cq1 = getattr(model, "use_cq1", False)

    free_pool = deque(range(scratch_slot))
    n_dec_cores = min(B, 110)
    bpc_dec = B // n_dec_cores
    core_free = [[c + bi * n_dec_cores for bi in range(bpc_dec - 1, -1, -1)] for c in range(n_dec_cores)]
    load_buckets = [set(range(n_dec_cores))] + [set() for _ in range(bpc_dec)]
    min_load_k = 0
    pending_384 = []         # max-heap (-L, seq, req_id, chunk_idx, mel_slot, L) with L2 <= 384 (L <= 3072)
    pending_416 = []         # max-heap (-L, seq, req_id, chunk_idx, mel_slot, L) with 384 < L2 <= 416 (L <= 3328)
    pending_448 = []         # max-heap (-L, seq, req_id, chunk_idx, mel_slot, L) with L2 > 416  (L > 3328)
    ready_for_dec = deque()  # (req_id, chunk_idx, prompt, pool_slot, T_valid)
    pending_done = []        # deferred (req_id, cidx, ids) flushed while device executes next step
    req_prompts = {}         # req_id -> list[int]
    cancelled_reqs = set()
    L_384_MAX = 384 * 8      # Subsampler.out_len(3072, 3) == 384 exactly!
    L_416_MAX = 416 * 8      # Subsampler.out_len(3328, 3) == 416 exactly!
    chunk_seq = 0
    heappush = heapq.heappush
    heappop = heapq.heappop

    slot_req_id = [0] * B
    slot_cidx = [0] * B
    slot_prompt = [None] * B
    slot_plen_m1 = [0] * B
    slot_pool = [scratch_slot] * B

    # 2D NumPy zero-loop generation buffer (~8us/step vs ~230us/step Python loop!)
    trash_col = max_len + 1
    gen_buf = np.zeros((B, max_len + 2), dtype=np.int32)
    idx_all = np.arange(B, dtype=np.int32)
    slot_pos_np = np.full(B, -1, dtype=np.int32)
    write_col = np.full(B, trash_col, dtype=np.int32)
    slot_gen_mask = np.zeros(B, dtype=np.bool_)
    tmp_b0 = np.zeros(B, dtype=np.bool_)
    tmp_b1 = np.zeros(B, dtype=np.bool_)
    prompt_slots = []
    n_gen = 0
    np_copyto = np.copyto
    np_add = np.add
    np_equal = np.equal
    np_ge = np.greater_equal
    np_or = np.logical_or
    np_and = np.logical_and
    np_flatnonzero = np.flatnonzero

    tokens_np = dec.tokens_np
    self_pos_np = dec.self_pos_np
    enc_pos_np = dec.enc_pos_np
    cross_pt_np = dec.cross_pt_np
    pool_pt_rows = np.arange(model.max_pool_chunks * n_blk, dtype=np.int32).reshape(model.max_pool_chunks, n_blk)
    scratch_row_np = pool_pt_rows[scratch_slot]
    tokens_np.fill(0)
    self_pos_np.fill(-1)
    enc_pos_np.fill(-1)
    cross_pt_np[:] = scratch_row_np
    tokens_mv = memoryview(tokens_np)
    self_pos_mv = memoryview(self_pos_np)
    enc_pos_mv = memoryview(enc_pos_np)
    cross_pt_flat = memoryview(cross_pt_np.ravel())
    pool_pt_mvs = [memoryview(pool_pt_rows[i]) for i in range(model.max_pool_chunks)]
    scratch_mv = pool_pt_mvs[scratch_slot]

    os.set_blocking(chunk_r_fd, False)
    rx_buf = bytearray()
    unpack_u32 = struct.Struct("<I").unpack_from
    unpack_meta_hdr = struct.Struct("<III").unpack_from
    unpack_chunk = struct.Struct("<IIIII").unpack_from
    unpack_cancel = struct.Struct("<II").unpack_from
    unpack_inflight = struct.Struct("<i").unpack_from
    pack_free_mel = struct.Struct("<II").pack

    n_active = 0
    cross_dirty = True
    dec_base_s = 0.00135 if B >= 500 else (0.00125 if B >= 400 else 0.00108)
    dec_full_s = 0.00425 if B >= 500 else (0.00350 if B >= 400 else (0.00282 if B >= 300 else (0.00200 if B >= 200 else 0.00140)))
    dec_slope_s = (dec_full_s - dec_base_s) / float(B)
    t_dev_busy_until = 0.0
    staged_enc = None
    enc_inflight_since_sync = 0
    max_enc_inflight = getattr(model, "_n_stage_bufs", 16) - 2
    inv_enc_cap = 1.0 / (B_enc * Tp)

    def _est_enc_s(tp_b, tvs):
        fill = sum(tvs) * inv_enc_cap
        if tp_b <= 384:
            return 0.0145 + 0.0040 * fill
        if tp_b <= 416:
            return 0.0158 + 0.0042 * fill
        return 0.0170 + 0.0045 * fill

    def send_free_mel(mel_slot):
        try:
            _write_all(done_w_fd, pack_free_mel(_TAG_FREE_MEL, mel_slot))
        except OSError:
            pass

    def send_done_chunk(req_id, cidx, ids):
        n_t = len(ids)
        try:
            _write_all(done_w_fd, struct.pack(f"<IIII{n_t}I", _TAG_DONE, req_id, cidx, n_t, *ids))
        except OSError:
            pass

    def drain_chunk_pipe(block_timeout=0.0):
        if block_timeout > 0.0:
            r, _, _ = select.select([chunk_r_fd], [], [], block_timeout)
            if not r:
                return
        while True:
            try:
                data = os.read(chunk_r_fd, 65536)
            except BlockingIOError:
                break
            except OSError:
                return
            if not data:
                break
            rx_buf.extend(data)
        pos = 0
        blen = len(rx_buf)
        while blen - pos >= 4:
            tag = unpack_u32(rx_buf, pos)[0]
            if tag == _TAG_CHUNK:
                if blen - pos < 20:
                    break
                _, req_id, idx, mel_slot, L = unpack_chunk(rx_buf, pos)
                pos += 20
                if req_id in cancelled_reqs:
                    send_free_mel(mel_slot)
                else:
                    nonlocal chunk_seq
                    chunk_seq += 1
                    item = (-L, chunk_seq, req_id, idx, mel_slot, L)
                    if L <= L_384_MAX:
                        heappush(pending_384, item)
                    elif L <= L_416_MAX:
                        heappush(pending_416, item)
                    else:
                        heappush(pending_448, item)
            elif tag == _TAG_META:
                if blen - pos < 12:
                    break
                _, req_id, plen = unpack_meta_hdr(rx_buf, pos)
                need = 12 + 4 * plen
                if blen - pos < need:
                    break
                req_prompts[req_id] = list(struct.unpack_from(f"<{plen}I", rx_buf, pos + 12))
                pos += need
            elif tag == _TAG_CANCEL:
                if blen - pos < 8:
                    break
                _, req_id = unpack_cancel(rx_buf, pos)
                pos += 8
                cancelled_reqs.add(req_id)
                req_prompts.pop(req_id, None)
            elif tag == _TAG_QUIT:
                pos += 4
                stop_ev.set()
                break
            else:
                pos = blen
                break
        if pos:
            del rx_buf[:pos]

    def get_inflight():
        return unpack_inflight(inflight_mm, 0)[0]

    def bind_ready_slots():
        nonlocal n_active, n_gen, cross_dirty, min_load_k
        while n_active < B and ready_for_dec:
            while not load_buckets[min_load_k]:
                min_load_k += 1
            c = load_buckets[min_load_k].pop()
            load_buckets[min_load_k + 1].add(c)
            s = core_free[c].pop()
            req_id, cidx, prompt, pslot, tv = ready_for_dec.popleft()
            plen = len(prompt)
            slot_req_id[s] = req_id
            slot_cidx[s] = cidx
            slot_prompt[s] = prompt
            slot_plen_m1[s] = plen - 1
            slot_pool[s] = pslot
            gen_buf[s, :plen] = prompt
            slot_pos_np[s] = 0
            tokens_mv[s] = prompt[0]
            self_pos_mv[s] = 0
            enc_pos_mv[s] = tv - 1 if tv > 0 else 0
            off = s * n_blk
            cross_pt_flat[off : off + n_blk] = pool_pt_mvs[pslot]
            if plen > 1:
                slot_gen_mask[s] = False
                write_col[s] = trash_col
                prompt_slots.append(s)
            else:
                slot_gen_mask[s] = True
                write_col[s] = 1
                n_gen += 1
            n_active += 1
            cross_dirty = True

    def _pop_full_bucket():
        # Bounded LPT: drain longest 384s once >40 short chunks are reserved for the tail,
        # otherwise encode 448 -> 416 -> 384 so the shortest 40 chunks always finish last.
        if len(pending_384) >= 40 + B_enc:
            return [heappop(pending_384) for _ in range(B_enc)], 384
        if len(pending_448) >= B_enc:
            return [heappop(pending_448) for _ in range(B_enc)], 448
        if len(pending_416) >= B_enc:
            return [heappop(pending_416) for _ in range(B_enc)], 416
        if len(pending_384) >= B_enc:
            return [heappop(pending_384) for _ in range(B_enc)], 384
        return None, 0

    def try_prestage():
        nonlocal staged_enc
        if staged_enc is not None:
            return True
        if len(free_pool) < B_enc:
            return False
        batch, tp_b = _pop_full_bucket()
        if batch is None:
            return False
        pslots = [free_pool.popleft() for _ in range(B_enc)]
        mels = [mel_arr[it[4]] for it in batch]
        Ls = [it[5] for it in batch]
        staged_pkg, tvs = model.stage_enc_batch(mels, Ls, pslots, Tp=tp_b)
        for it in batch:
            send_free_mel(it[4])
        payload = model.upload_staged_enc_async(staged_pkg) if use_cq1 else staged_pkg
        batch_meta = [(it[2], it[3]) for it in batch]
        staged_enc = (batch_meta, pslots, payload, tvs, tp_b)
        return True

    def _flush_done():
        if pending_done:
            for req_id, cidx, ids in pending_done:
                send_done_chunk(req_id, cidx, ids)
            pending_done.clear()

    try:
        while not stop_ev.is_set():
            if n_active == 0 and staged_enc is None and not pending_384 and not pending_416 and not pending_448 and not ready_for_dec:
                _flush_done()
                drain_chunk_pipe(block_timeout=0.02)
                if not pending_384 and not pending_416 and not pending_448:
                    continue
            else:
                drain_chunk_pipe(block_timeout=0.0)

            enc_ran = 0
            while not stop_ev.is_set() and (staged_enc is not None or ((pending_384 or pending_416 or pending_448) and len(free_pool) >= B_enc)) and (
                n_active < B or len(ready_for_dec) < 2 * B_enc
            ) and enc_inflight_since_sync < max_enc_inflight:
                if staged_enc is not None:
                    batch_meta, pslots, payload, tvs, tp_b = staged_enc
                    staged_enc = None
                    if use_cq1:
                        model.exec_uploaded_enc(payload[0], payload[1], payload[2])
                    else:
                        model.launch_staged_enc(payload, use_trace=True)
                    now = time.perf_counter()
                    enc_inflight_since_sync += 1
                    enc_ran += 1
                    t_dev_busy_until = max(t_dev_busy_until, now) + _est_enc_s(tp_b, tvs)
                    for (req_id, cidx), ps, tv in zip(batch_meta, pslots, tvs):
                        pr = req_prompts.get(req_id)
                        if pr is not None:
                            ready_for_dec.append((req_id, cidx, pr, ps, tv))
                        else:
                            free_pool.append(ps)
                    bind_ready_slots()
                    drain_chunk_pipe(block_timeout=0.0)
                    if n_active == B and len(ready_for_dec) >= 2 * B_enc:
                        break
                    continue

                batch, tp_b = _pop_full_bucket()
                if batch is None:
                    tot_pend = len(pending_384) + len(pending_416) + len(pending_448)
                    if n_active <= B - 6 and tot_pend >= B_enc:
                        batch = []
                        tp_b = 384
                        while len(batch) < B_enc:
                            if pending_448:
                                batch.append(heappop(pending_448))
                                tp_b = 448
                            elif pending_416:
                                batch.append(heappop(pending_416))
                                if tp_b < 416:
                                    tp_b = 416
                            else:
                                batch.append(heappop(pending_384))
                    else:
                        if get_inflight() > 0:
                            if n_active > 0:
                                break
                            drain_chunk_pipe(block_timeout=0.008)
                            if len(pending_384) < B_enc and len(pending_416) < B_enc and len(pending_448) < B_enc and get_inflight() > 0:
                                continue
                        batch, tp_b = _pop_full_bucket()
                        if batch is None:
                            batch = []
                            tp_b = 384
                            while len(batch) < B_enc and pending_448:
                                batch.append(heappop(pending_448))
                                tp_b = 448
                            while len(batch) < B_enc and pending_416:
                                batch.append(heappop(pending_416))
                                if tp_b < 416:
                                    tp_b = 416
                            while len(batch) < B_enc and pending_384:
                                batch.append(heappop(pending_384))
                            if not batch:
                                break
                k = len(batch)
                pslots = [free_pool.popleft() for _ in range(k)]
                mels = [mel_arr[it[4]] for it in batch]
                Ls = [it[5] for it in batch]
                tvs = model.encode_batch_to_pool(mels, Ls, pslots, use_trace=True, Tp=tp_b)
                now = time.perf_counter()
                enc_inflight_since_sync += 1
                enc_ran += 1
                t_dev_busy_until = max(t_dev_busy_until, now) + _est_enc_s(tp_b, tvs)
                for it in batch:
                    send_free_mel(it[4])
                for (_negL, _seq, req_id, cidx, _mslot, _L), ps, tv in zip(batch, pslots, tvs):
                    pr = req_prompts.get(req_id)
                    if pr is not None:
                        ready_for_dec.append((req_id, cidx, pr, ps, tv))
                    else:
                        free_pool.append(ps)
                bind_ready_slots()
                drain_chunk_pipe(block_timeout=0.0)
                if n_active == B and len(ready_for_dec) >= 2 * B_enc:
                    break

            bind_ready_slots()
            if n_active == 0:
                _flush_done()
                continue

            # Queue DEC_TRACE on CQ0 IMMEDIATELY (zero hardware bubble between ENC and DEC!)
            out_t = dec.launch_step_direct(update_cross=cross_dirty)
            cross_dirty = False
            now = time.perf_counter()
            t_dev_busy_until = max(t_dev_busy_until, now) + (dec_base_s + dec_slope_s * n_active)

            # Flush deferred done-chunk notifications while Blackhole executes!
            _flush_done()

            # During encoder windows (~20-25ms), wake immediately on chunk arrival to CQ1-prestage
            # the next encoder batch while Blackhole executes, then sleep remaining window.
            # During pure decode steps, prestage if a full bucket is ready, or sleep while fe-proc
            # still has inflight work so dev_proc yields CPU to fe-proc.
            if enc_ran > 0:
                while staged_enc is None:
                    drain_chunk_pipe(block_timeout=0.0)
                    if try_prestage():
                        break
                    rem = t_dev_busy_until - time.perf_counter() - 0.00060
                    if rem <= 0.0045 or get_inflight() <= 0:
                        break
                    drain_chunk_pipe(block_timeout=min(0.003, rem - 0.004))
                if get_inflight() > 0:
                    rem = t_dev_busy_until - time.perf_counter() - 0.00060
                    if rem > 0.00040:
                        time.sleep(rem)
            elif staged_enc is None and (len(pending_384) >= B_enc or len(pending_416) >= B_enc or len(pending_448) >= B_enc):
                try_prestage()
                if get_inflight() > 0:
                    rem = t_dev_busy_until - time.perf_counter() - 0.00060
                    if rem > 0.00040:
                        time.sleep(rem)
            elif get_inflight() > 0:
                rem = t_dev_busy_until - now - 0.00060
                if rem > 0.00040:
                    time.sleep(rem)

            nt_col = dec.read_step_direct_np(out_t)
            t_dev_busy_until = 0.0
            enc_inflight_since_sync = 0

            # 1. Zero-loop C-speed NumPy update for all generating slots (~8us/step vs ~230us/step!)
            if n_gen > 0:
                gen_buf[idx_all, write_col] = nt_col
                np_copyto(tokens_np, nt_col, where=slot_gen_mask)
                np_add(slot_pos_np, slot_gen_mask, out=slot_pos_np)
                np_add(write_col, slot_gen_mask, out=write_col)
                np_equal(nt_col, eos_id, out=tmp_b0)
                np_ge(write_col, max_len, out=tmp_b1)
                np_or(tmp_b0, tmp_b1, out=tmp_b0)
                np_and(tmp_b0, slot_gen_mask, out=tmp_b0)
                if tmp_b0.any():
                    for s_np in np_flatnonzero(tmp_b0):
                        s = int(s_np)
                        ids = gen_buf[s, : int(write_col[s])].tolist()
                        pending_done.append((slot_req_id[s], slot_cidx[s], ids))
                        free_pool.append(slot_pool[s])
                        c = s % n_dec_cores
                        old_k = bpc_dec - len(core_free[c])
                        load_buckets[old_k].remove(c)
                        new_k = old_k - 1
                        load_buckets[new_k].add(c)
                        if new_k < min_load_k:
                            min_load_k = new_k
                        core_free[c].append(s)
                        slot_req_id[s] = 0
                        slot_prompt[s] = None
                        slot_pool[s] = scratch_slot
                        slot_gen_mask[s] = False
                        slot_pos_np[s] = -1
                        write_col[s] = trash_col
                        off = s * n_blk
                        cross_pt_flat[off : off + n_blk] = scratch_mv
                        enc_pos_mv[s] = -1
                        tokens_mv[s] = 0
                        n_active -= 1
                        n_gen -= 1
                        cross_dirty = True

            # 2. Advance the few slots still stepping through prompt tokens (0..20 slots typically)
            if prompt_slots:
                i_p = 0
                while i_p < len(prompt_slots):
                    s = prompt_slots[i_p]
                    p1 = int(slot_pos_np[s]) + 1
                    slot_pos_np[s] = p1
                    tokens_mv[s] = slot_prompt[s][p1]
                    if p1 >= slot_plen_m1[s]:
                        slot_gen_mask[s] = True
                        write_col[s] = p1 + 1
                        n_gen += 1
                        last_s = prompt_slots.pop()
                        if i_p < len(prompt_slots):
                            prompt_slots[i_p] = last_s
                    else:
                        i_p += 1

            np_copyto(self_pos_np, slot_pos_np)
            bind_ready_slots()
            if n_active == 0:
                _flush_done()
    finally:
        del mel_arr
        import gc
        gc.collect()


def main():
    global _MEL_MM, _WAV_MM, _INFLIGHT_MM
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--weights", default=os.environ.get("MODEL_DIR", ""))
    a = ap.parse_args()
    if not a.weights or not os.path.exists(os.path.join(a.weights, "config.json")):
        print("set MODEL_DIR or --weights to the model directory (with config.json)", file=sys.stderr)
        return 2

    _tune_glibc_malloc()
    dev_cpu = None
    worker_cpus = None
    n_workers = 4

    # Fork Gateway + CPU frontend workers BEFORE importing torch/ttnn or opening Blackhole!
    from ct2.config import ModelCfg
    cfg_meta = ModelCfg.load(a.weights)
    Hin = 448 * (2 ** cfg_meta.enc.n_sub_convs)
    mel_bins = cfg_meta.enc.mel_bins
    n_mel_slots = 384
    n_wav_slots = 24
    wav_slot_bytes = 52 * 1024 * 1024

    mel_mm = mmap.mmap(-1, n_mel_slots * Hin * mel_bins * 2, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    wav_mm = mmap.mmap(-1, n_wav_slots * wav_slot_bytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    inflight_mm = mmap.mmap(-1, 4096, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    # Pre-fault shared ring pages ONCE before fork so requests never page-fault on them
    for mm in (mel_mm, wav_mm, inflight_mm):
        mv = memoryview(mm)
        mv[::4096] = bytes((len(mv) + 4095) // 4096)
        mv.release()

    _MEL_MM = mel_mm
    _WAV_MM = wav_mm
    _INFLIGHT_MM = inflight_mm

    chunk_r_fd, chunk_w_fd = os.pipe()
    done_r_fd, done_w_fd = os.pipe()
    _set_pipe_size(chunk_w_fd)
    _set_pipe_size(done_w_fd)

    ctx = mp.get_context("fork")
    req_q = ctx.Queue()
    res_q = ctx.Queue()
    free_mel_q = ctx.Queue()
    free_wav_q = ctx.Queue()
    stop_ev = ctx.Event()
    ready_ev = ctx.Event()
    compiled_ev = ctx.Event()
    gw_bound_ev = ctx.Event()
    fe_ready_ev = ctx.Event()

    def stop(*_):
        stop_ev.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    fe_procs = []
    for i in range(n_workers):
        p = ctx.Process(
            target=_mp_fe_worker,
            args=(
                i, a.weights, Hin, mel_bins, n_mel_slots, wav_slot_bytes,
                req_q, res_q, free_mel_q, free_wav_q, stop_ev, compiled_ev, worker_cpus,
            ),
            name=f"fe-proc-{i}",
            daemon=True,
        )
        p.start()
        fe_procs.append(p)

    gw_proc = ctx.Process(
        target=_gateway_proc_main,
        args=(
            a.host, a.port, a.weights, n_workers, n_mel_slots, n_wav_slots, wav_slot_bytes,
            req_q, res_q, free_mel_q, free_wav_q,
            chunk_w_fd, done_r_fd, ready_ev, gw_bound_ev, fe_ready_ev, stop_ev, worker_cpus,
        ),
        name="http-gateway",
        daemon=True,
    )
    gw_proc.start()

    # Main process closes the ends owned by Gateway (and drops wav_mm — never touched by Device Process!)
    os.close(chunk_w_fd)
    os.close(done_r_fd)
    _WAV_MM = None
    wav_mm.close()

    os.environ["CT2_DISABLE_RT_PROFILER"] = "1"
    import torch
    torch.set_num_threads(1)
    import ttnn
    from ct2.model import Model

    shape = os.environ.get("CT2_MESH") or "1x1"
    r, c = (int(v) for v in shape.lower().split("x"))
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(r, c),
        l1_small_size=0,
        trace_region_size=128 * 1024 * 1024,
        num_command_queues=2,
    )
    subs = []
    model = None
    try:
        subs = [mesh.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, i)) for i in range(c)] if c > 1 else [mesh]
        model = Model(a.weights, subs, log=lambda s: print(s, flush=True), use_cq1=True)
        ws = model.warmup()
        print(f"warmup done in {ws:.1f}s", flush=True)
        while not (fe_ready_ev.is_set() and gw_bound_ev.is_set()) and not stop_ev.is_set():
            gw_bound_ev.wait(timeout=0.1)
            fe_ready_ev.wait(timeout=0.1)
        if not stop_ev.is_set():
            ready_ev.set()
            print(f"server ready, listening on {a.host}:{a.port}", flush=True)
            run_device_loop(
                model, mel_mm, n_mel_slots, Hin, mel_bins,
                chunk_r_fd, done_w_fd, inflight_mm, stop_ev, dev_cpu=dev_cpu,
            )
    finally:
        ready_ev.clear()
        stop_ev.set()
        for fd in (chunk_r_fd, done_w_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        for p in [gw_proc] + fe_procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=1.0)
        _MEL_MM = None
        _INFLIGHT_MM = None
        for mm in (mel_mm, inflight_mm):
            try:
                mm.close()
            except Exception:
                pass
        if model is not None:
            try:
                model.release()
            except Exception:
                pass
        for s in subs:
            if s is not mesh:
                ttnn.close_mesh_device(s)
        ttnn.close_mesh_device(mesh)
        print("device closed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
