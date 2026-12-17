# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_ENGRAM_NATIVE=1: the Engram n-gram hash, table gather and fp8 dequant of a verify block (``hostopt.FastNgramHash`` /
``hostopt.FastRows``, LUT path) in a small C library.

With DSV41_HOST1_SPLIT_A the hash and layer 1's rows run between enqueueing trace A's first part (embedding + layer 0) and its second;
whatever they take beyond that part leaves the device idle. The numpy versions are dominated by per-call and per-pass overhead: the hash is
~15 numpy calls on a few hundred values, the LUT dequant ~6 passes over the block with a 1 ns-per-element 16-bit take. Here the rows of a
chunk are copied into an L1-sized stage first (independent 64-byte loads with prefetches, so many of the ~100 GB table's row misses are in
flight at once), then each 32-byte scale group goes through the same 16-bit table as ``FastRows`` (index ``scale << 8 | byte``; one
scale's 256 entries are 512 contiguous bytes, read with word permutes): the same table and index, so the same bits. Out-of-range ids are
clipped like ``np.take(mode="clip")``.

The library is built at image-build time and shipped next to this file:

    python -m models.demos.blackhole.deepseek_v41_flash.tt.engram_native --build    (-> tt/libdsv41_engram.so)

It exports the sha1 prefix of the C source; a library from another source is refused. Without a matching library the factories return
the numpy classes (one log line), unless DSV41_ENGRAM_NATIVE_JIT=1 (dev trees, overlays on an image without it) builds one into
``DSV41_ENGRAM_NATIVE_DIR`` / ``$TT_METAL_CACHE`` / tmp with the first compiler found (``DSV41_ENGRAM_CC``, cc, gcc, clang, clang-20).
ctypes releases the GIL for the calls.

    DSV41_ENGRAM_NATIVE=1          use it (default 0: the stock FastRows path)
    DSV41_ENGRAM_NATIVE_SWITCH=f   a file whose first byte switches the flag at run time (in-boot served A/B)
    DSV41_ENGRAM_NATIVE_LIB=path   the library to load instead of the shipped one
    DSV41_ENGRAM_NATIVE_JIT=1      build the library at first use when no matching one is found (default 0)
    DSV41_ENGRAM_NATIVE_THREADS=N  rows split over N threads inside the call (default 1: the round thread only)
    DSV41_ENGRAM_NATIVE_CH=N       rows copied per chunk before their dequant (default 64; 0 = one pass with prefetches)
    DSV41_ENGRAM_NATIVE_SIMD=0     the scalar lookup loop instead of the AVX-512BW one (default 1; scalar anyway without AVX-512BW).
                                   Both read the same table entries: a word permute IS the lookup, nothing is computed
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import hostopt

THREADS = int(os.environ.get("DSV41_ENGRAM_NATIVE_THREADS", "1"))
SIMD = int(os.environ.get("DSV41_ENGRAM_NATIVE_SIMD", "1"))
CH = int(os.environ.get("DSV41_ENGRAM_NATIVE_CH", "64"))

_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <immintrin.h>

#define PF 12

typedef struct {
    const uint8_t *w, *s; int64_t n; const int64_t *ids; int64_t a, z;
    const uint16_t *lut; uint16_t *dst; int64_t nh, tok_stride; int simd; int64_t ch;
} job_t;

/* the 32 bytes of one scale group through that scale's 256-entry slice of the table: four 64-entry word permutes, picked by bits 6, 7 */
__attribute__((target("avx512f,avx512bw"))) static void group_simd(const uint16_t *sub, const uint8_t *b, uint16_t *o) {
    const __m512i idx = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)b));
    const __m512i t0 = _mm512_loadu_si512(sub), t1 = _mm512_loadu_si512(sub + 32), t2 = _mm512_loadu_si512(sub + 64),
                  t3 = _mm512_loadu_si512(sub + 96), t4 = _mm512_loadu_si512(sub + 128), t5 = _mm512_loadu_si512(sub + 160),
                  t6 = _mm512_loadu_si512(sub + 192), t7 = _mm512_loadu_si512(sub + 224);
    const __m512i r0 = _mm512_permutex2var_epi16(t0, idx, t1), r1 = _mm512_permutex2var_epi16(t2, idx, t3),
                  r2 = _mm512_permutex2var_epi16(t4, idx, t5), r3 = _mm512_permutex2var_epi16(t6, idx, t7);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(0x40)), m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(0x80));
    const __m512i lo = _mm512_mask_blend_epi16(m6, r0, r1), hi = _mm512_mask_blend_epi16(m6, r2, r3);
    _mm512_storeu_si512(o, _mm512_mask_blend_epi16(m7, lo, hi));
}

static inline int64_t clip(int64_t v, int64_t n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); }

static inline void deq_row(const job_t *j, const uint8_t *wr, const uint8_t *sr, int64_t r) {
    uint16_t *o = j->dst + (r / j->nh) * j->tok_stride + (r % j->nh) * 256;
    if (j->simd) {
        for (int g = 0; g < 8; g++) group_simd(j->lut + ((uint32_t)sr[g] << 8), wr + g * 32, o + g * 32);
        return;
    }
    for (int g = 0; g < 8; g++) {
        const uint16_t *sub = j->lut + ((uint32_t)sr[g] << 8);
        const uint8_t *b = wr + g * 32;
        uint16_t *og = o + g * 32;
        for (int e = 0; e < 32; e++) og[e] = sub[b[e]];
    }
}

static inline void pf_row(const job_t *j, int64_t r) {
    const int64_t k = clip(j->ids[r], j->n);
    const uint8_t *p = j->w + k * 256;
    __builtin_prefetch(p); __builtin_prefetch(p + 64); __builtin_prefetch(p + 128); __builtin_prefetch(p + 192);
    __builtin_prefetch(j->s + k * 8);
}

#define CHMAX 256
#define PF2 8

__attribute__((target("avx512f"))) static inline void copy_row_simd(uint8_t *d, const uint8_t *p) {
    const __m512i a = _mm512_loadu_si512(p), b = _mm512_loadu_si512(p + 64), c = _mm512_loadu_si512(p + 128), e = _mm512_loadu_si512(p + 192);
    _mm512_store_si512(d, a); _mm512_store_si512(d + 64, b); _mm512_store_si512(d + 128, c); _mm512_store_si512(d + 192, e);
}

static inline void copy_row(uint8_t *d, const uint8_t *p, int simd) {
    if (simd) copy_row_simd(d, p); else memcpy(d, p, 256);
}
static void run(const job_t *j) {
    if (j->ch <= 0) {  /* one pass: dequant each row as it arrives, prefetching PF rows ahead */
        for (int64_t r = j->a; r < j->z && r < j->a + PF; r++) pf_row(j, r);
        for (int64_t r = j->a; r < j->z; r++) {
            if (r + PF < j->z) pf_row(j, r + PF);
            const int64_t k = clip(j->ids[r], j->n);
            deq_row(j, j->w + k * 256, j->s + k * 8, r);
        }
        return;
    }
    /* chunks of ch rows: copy the chunk's rows into a small stage first (independent 64-byte loads, prefetched PF2 rows ahead, so the core
       keeps many row misses in flight), then dequantize from the stage (L1-resident) while the next chunk's first rows are already fetched */
    uint8_t sw[CHMAX * 256] __attribute__((aligned(64))), ss[CHMAX * 8];
    const int64_t ch = j->ch > CHMAX ? CHMAX : j->ch;
    for (int64_t r = j->a; r < j->z && r < j->a + PF2; r++) pf_row(j, r);
    for (int64_t c = j->a; c < j->z; c += ch) {
        const int64_t e = c + ch < j->z ? c + ch : j->z;
        for (int64_t r = c; r < e; r++) {
            if (r + PF2 < e) pf_row(j, r + PF2);
            const int64_t k = clip(j->ids[r], j->n);
            copy_row(sw + (r - c) * 256, j->w + k * 256, j->simd);
            memcpy(ss + (r - c) * 8, j->s + k * 8, 8);
        }
        for (int64_t r = e; r < j->z && r < e + PF2; r++) pf_row(j, r);
        for (int64_t r = c; r < e; r++) deq_row(j, sw + (r - c) * 256, ss + (r - c) * 8, r);
    }
}

static void *thr(void *a) { run((const job_t *)a); return 0; }

#ifndef DSV41_ENGRAM_TAG
#define DSV41_ENGRAM_TAG "?"
#endif
/* the sha1 prefix of this source: the loader refuses a library built from another version */
const char *dsv41_engram_tag(void) { return DSV41_ENGRAM_TAG; }

/* hostopt.FastNgramHash.__call__ without a token mask: the block's token-mapped ids into the history cache, then per position the n-gram
   hashes of every Engram layer: products wrap like int64 numpy, the modulo is numpy's (sign of the divisor). Returns 0, or -1 when an id or
   a position is out of range (the caller then runs the numpy code, which raises as before; nothing has been written). */
int engram_hash(const int64_t *ids, int64_t B, int64_t L, const int64_t *start, const int64_t *crow, int64_t *cache, int64_t crows,
                int64_t cw, const int64_t *tmap, int64_t ntmap, const int64_t *mult, const int64_t *primes, const int64_t *offs, int64_t NL,
                int64_t ng, int64_t H, int64_t pad, int64_t dead, int64_t *out) {
    if (ng < 1 || ng > 16) return -1;
    for (int64_t b = 0; b < B; b++) {
        if (crow[b] < -crows || crow[b] >= crows || start[b] < 0 || start[b] + L > cw) return -1;
        for (int64_t l = 0; l < L; l++)
            if (ids[b * L + l] < -ntmap || ids[b * L + l] >= ntmap) return -1;
    }
    const int64_t C = (ng - 1) * H;
    for (int64_t b = 0; b < B; b++) {
        int64_t *row = cache + (crow[b] < 0 ? crow[b] + crows : crow[b]) * cw;
        for (int64_t l = 0; l < L; l++) {
            int64_t t = ids[b * L + l];
            row[start[b] + l] = tmap[t < 0 ? t + ntmap : t];
        }
    }
    for (int64_t b = 0; b < B; b++) {
        const int64_t *row = cache + (crow[b] < 0 ? crow[b] + crows : crow[b]) * cw;
        for (int64_t l = 0; l < L; l++) {
            const int64_t pos = start[b] + l;
            int64_t toks[16];
            int blocked = 0;
            for (int64_t sh = 0; sh < ng; sh++) {
                const int64_t src = row[pos - sh < 0 ? 0 : pos - sh];
                blocked = blocked || pos < sh || src == dead;
                toks[sh] = blocked ? pad : src;
            }
            int64_t *o = out + (b * L + l) * NL * C;
            for (int64_t li = 0; li < NL; li++) {
                uint64_t roll = (uint64_t)toks[0] * (uint64_t)mult[li * ng];
                for (int64_t i = 1; i < ng; i++) {
                    roll ^= (uint64_t)toks[i] * (uint64_t)mult[li * ng + i];
                    for (int64_t h = 0; h < H; h++) {
                        const int64_t p = primes[(li * (ng - 1) + (i - 1)) * H + h];
                        int64_t r = (int64_t)roll % p;
                        if (r != 0 && ((r < 0) != (p < 0))) r += p;
                        o[li * C + (i - 1) * H + h] = r + offs[li * C + (i - 1) * H + h];
                    }
                }
            }
        }
    }
    return 0;
}

/* rows [0, R) of ids -> dst; row r = (token r / nh, column r % nh) lands at dst + token * tok_stride + column * 256 (uint16 units) */
void engram_rows(const uint8_t *w, const uint8_t *s, int64_t n, const int64_t *ids, int64_t R, const uint16_t *lut,
                 uint16_t *dst, int64_t nh, int64_t tok_stride, int nthreads, int simd, int64_t ch) {
    simd = simd && __builtin_cpu_supports("avx512bw");
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    job_t jobs[32]; pthread_t th[32];
    int64_t T = R / nh;
    for (int i = 0; i < nthreads; i++) {
        job_t j = {w, s, n, ids, nh * (T * i / nthreads), nh * (T * (i + 1) / nthreads), lut, dst, nh, tok_stride, simd, ch};
        jobs[i] = j;
    }
    int started = 0;
    for (int i = 1; i < nthreads; i++)
        if (pthread_create(&th[i], 0, thr, &jobs[i]) == 0) started = i; else { run(&jobs[i]); }
    run(&jobs[0]);
    for (int i = 1; i <= started; i++) pthread_join(th[i], 0);
}
"""

_LIB = {"lib": None, "hash": None, "tried": False}


# shipped next to this file by the image build (``python -m ...tt.engram_native --build``)
LIB_NAME = "libdsv41_engram.so"


def _tag():
    return hashlib.sha1(_SRC.encode()).hexdigest()[:12]


def build(out, cc=None):
    """Compile the C source into ``out`` (atomic rename). Run by the image build; also the dev fallback (DSV41_ENGRAM_NATIVE_JIT=1)."""
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    src = os.path.join(d, f".dsv41_engram_{_tag()}.{os.getpid()}.c")
    with open(src, "w") as f:
        f.write(_SRC)
    cc = cc or os.environ.get("DSV41_ENGRAM_CC")
    ccs = [cc] if cc else ["cc", "gcc", "clang", "clang-20"]
    err = None
    try:
        for c in ccs:
            tmp = f"{out}.{os.getpid()}.tmp"
            # no -march: the AVX-512 code is per-function (target attribute) behind a run-time CPU check
            cmd = [c, "-O2", "-shared", "-fPIC", "-pthread", f'-DDSV41_ENGRAM_TAG="{_tag()}"', "-o", tmp, src]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=120)
            except (OSError, subprocess.TimeoutExpired) as e:
                err = e
                continue
            if r.returncode == 0:
                os.replace(tmp, out)  # (concurrent builders: each file appears whole)
                return out
            err = r.stderr.decode(errors="replace")[-400:]
    finally:
        os.unlink(src)
    raise RuntimeError(f"no compiler built {out}: {err}")


def _find():
    """The library whose tag matches this source: DSV41_ENGRAM_NATIVE_LIB, else the shipped one next to this file, else (only with
    DSV41_ENGRAM_NATIVE_JIT=1, for dev trees and overlays on an image without it) one built into the cache directory."""
    cands = [os.environ["DSV41_ENGRAM_NATIVE_LIB"]] if os.environ.get("DSV41_ENGRAM_NATIVE_LIB") else []
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), LIB_NAME))
    why = []
    for c in cands:
        if not os.path.exists(c):
            why.append(f"{c}: missing")
            continue
        lib = ctypes.CDLL(c)
        got = "?"
        if hasattr(lib, "dsv41_engram_tag"):
            lib.dsv41_engram_tag.restype = ctypes.c_char_p
            got = lib.dsv41_engram_tag().decode()
        if got == _tag():
            return lib
        why.append(f"{c}: built from another source (tag {got}, want {_tag()})")
    if os.environ.get("DSV41_ENGRAM_NATIVE_JIT", "0") == "1":
        d = os.environ.get("DSV41_ENGRAM_NATIVE_DIR") or os.environ.get("TT_METAL_CACHE") or tempfile.gettempdir()
        so = os.path.join(d, f"dsv41_engram_{_tag()}.so")
        return ctypes.CDLL(so if os.path.exists(so) else build(so))
    raise RuntimeError("; ".join(why) + " (DSV41_ENGRAM_NATIVE_JIT=1 builds one)")


def load():
    """The ctypes rows function, or None (logged once) when no matching library is found or built."""
    if not _LIB["tried"]:
        _LIB["tried"] = True
        try:
            lib = _find()
            f = lib.engram_rows
            P = ctypes.c_void_p
            I = ctypes.c_int64
            f.argtypes = [P, P, I, P, I, P, P, I, I, ctypes.c_int, ctypes.c_int, I]
            f.restype = None
            h = lib.engram_hash
            h.argtypes = [P, I, I, P, P, P, I, I, P, I, P, P, P, I, I, I, I, I, P]
            h.restype = ctypes.c_int
            _LIB["lib"], _LIB["hash"] = f, h
            print(f"ENGRAM_NATIVE: {lib._name} (tag {_tag()})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ENGRAM_NATIVE: unavailable ({e!r}); numpy hash / rows path", flush=True)
    return _LIB["lib"]


class NativeRows(hostopt.FastRows):
    """``FastRows`` with the LUT path in C. Same call, same output buffer layout ([T, sum(Kin)] bf16, layer-id order), same bits."""

    def __init__(self, host_rows, layer_ids, threads=None, simd=None, ch=None):
        super().__init__(host_rows, layer_ids)
        self.ch = CH if ch is None else int(ch)
        self.threads = THREADS if threads is None else threads
        self.simd = SIMD if simd is None else int(simd)
        self.fn = load()

    def usable(self):
        return self.fn is not None and super().usable()

    def _ptrs(self, lid):
        tab = self.hr.tables[lid]
        if not hasattr(tab, "w_u8"):
            tab.w_u8, tab.s_u8 = tab.w.view(torch.uint8).numpy(), tab.s.view(torch.uint8).numpy()
        key = ("ptr", lid)
        p = self._bufs.get(key)
        if p is None or p[0] is not tab.w_u8:
            w, s_ = tab.w_u8, tab.s_u8
            assert w.flags.c_contiguous and s_.flags.c_contiguous and w.shape[1] == 256 and s_.shape == (w.shape[0], 8)
            hi = self.hr.engram.mods[lid].layer_hash_index
            p = self._bufs[key] = (w, w.ctypes.data, s_.ctypes.data, w.shape[0], hi)
        return p

    # FastRows.__call__ (kept, so DSV41_ROUND_TL's "rows" timer covers this class too) takes the buffer from _buf and fills it with _fill
    def _buf(self, T, nh):
        b = self._bufs.get(("native", T, nh))
        if b is None:
            out = torch.empty(T, len(self.order) * nh * 256, dtype=torch.bfloat16)
            b = self._bufs[("native", T, nh)] = dict(out=out, lut=True, lut_p=hostopt._lut16().ctypes.data)
        return b

    def _fill(self, bf, hashes, T):
        nh, nl = hashes.shape[-1], len(self.order)
        base = bf["out"].data_ptr()
        for j, lid in enumerate(self.order):
            _, wp, sp, n, hi = self._ptrs(lid)
            flat = np.ascontiguousarray(hashes[:, :, hi, :], dtype=np.int64)
            args = (wp, sp, n, flat.ctypes.data, flat.size, bf["lut_p"], base + 2 * j * nh * 256, nh, nl * nh * 256)
            self.fn(*args, self.threads, self.simd, self.ch)
        return bf["out"].view(T, 1, 1, -1)


class NativeNgramHash(hostopt.FastNgramHash):
    """``FastNgramHash`` with the spec-round call (no token mask) in C: the same cache writes and ids. Anything else, or a block the C code
    refuses (an id or position out of range), runs the numpy code."""

    def __init__(self, state):
        super().__init__(state)
        load()
        self.fn = _LIB["hash"]
        assert self.mult.ndim == 2 and self.primes.ndim == 3 and self.offsets.ndim == 2
        self._mult = np.ascontiguousarray(self.mult, dtype=np.int64)
        self._primes = np.ascontiguousarray(self.primes, dtype=np.int64)
        self._offs = np.ascontiguousarray(self.offsets, dtype=np.int64)
        self._tmap = np.ascontiguousarray(self.tmap, dtype=np.int64)
        self.NL, self.H = self.primes.shape[0], self.primes.shape[2]
        # numpy's modulo by 0 and more than the C code's 16 look-backs stay on the numpy code
        if (self._primes <= 0).any() or self.ng > 16:
            self.fn = None

    def __call__(self, input_ids, start, rows=None, token_mask=None):
        cache = self.cache
        if self.fn is None or token_mask is not None or cache.dtype != np.int64 or not cache.flags.c_contiguous:
            return super().__call__(input_ids, start, rows=rows, token_mask=token_mask)
        ids = input_ids.numpy() if isinstance(input_ids, torch.Tensor) else np.asarray(input_ids)
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        B, L = ids.shape
        st = np.ascontiguousarray(
            (start.numpy() if isinstance(start, torch.Tensor) else np.asarray(start)).reshape(B), dtype=np.int64
        )
        if rows is None:
            crow = np.arange(B, dtype=np.int64)
        else:
            crow = np.ascontiguousarray(
                (rows.numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)).reshape(B), dtype=np.int64
            )
        out = np.empty((B, L, self.NL, self._offs.shape[1]), np.int64)
        rc = self.fn(
            ids.ctypes.data, B, L, st.ctypes.data, crow.ctypes.data, cache.ctypes.data, cache.shape[0], cache.shape[1],
            self._tmap.ctypes.data, self._tmap.shape[0], self._mult.ctypes.data, self._primes.ctypes.data, self._offs.ctypes.data,
            self.NL, self.ng, self.H, self.pad, self.dead, out.ctypes.data,
        )  # fmt: skip
        if rc != 0:
            return super().__call__(input_ids, start, rows=rows, token_mask=token_mask)
        return out


_SW = {"t": 0.0, "v": None}


def on():
    """DSV41_ENGRAM_NATIVE=1, read per call (the round A/B harness switches it between arms of one process). With
    DSV41_ENGRAM_NATIVE_SWITCH=<file> the file's first byte decides ('1' on, else off; re-read at most every 0.5 s; env value while it is
    missing): an in-boot served A/B on one server."""
    sw = os.environ.get("DSV41_ENGRAM_NATIVE_SWITCH")
    if sw:
        import time

        t = time.monotonic()
        if t - _SW["t"] > 0.5:
            _SW["t"] = t
            try:
                with open(sw, "rb") as f:
                    _SW["v"] = f.read(1) == b"1"
            except OSError:
                _SW["v"] = None
        if _SW["v"] is not None:
            return _SW["v"]
    return os.environ.get("DSV41_ENGRAM_NATIVE", "0") == "1"


def ngram_hash(state):
    """The n-gram hash of a runner: ``NativeNgramHash`` with DSV41_ENGRAM_NATIVE=1 when the C code builds, else the stock ``FastNgramHash``."""
    if on() and load() is not None and _LIB["hash"] is not None:
        return NativeNgramHash(state)
    return hostopt.FastNgramHash(state)


def rows(host_rows, layer_ids):
    """The rows object of a runner: ``NativeRows`` with DSV41_ENGRAM_NATIVE=1 when the loop builds, else the stock ``FastRows``."""
    if on() and load() is not None:
        return NativeRows(host_rows, layer_ids)
    return hostopt.FastRows(host_rows, layer_ids)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="build the Engram native library (image build step)")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), LIB_NAME))
    ap.add_argument("--cc", default=None)
    a = ap.parse_args()
    if a.build:
        print(f"built {build(a.out, a.cc)} (tag {_tag()})")
