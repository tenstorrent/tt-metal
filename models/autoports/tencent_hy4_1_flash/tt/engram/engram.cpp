// SPDX-License-Identifier: Apache-2.0
// Host side of the engram layers. C ABI, used through engram.py.
//  Tables: hash ids of a token with its two predecessors, gather of the packed rows (pack.cpp), optional decode with the
//          per-head RMS norm into bf16 tiles.
//  Loop:   a thread that takes each sampled token from pinned host memory (written there by a device kernel) and puts the
//          rows into L1 of all chips. Kernel side: kernels/engram_loop.hpp. Talks to the kernel driver directly (own file
//          descriptors, own TLB windows, own pinned pages), so it needs nothing from tt-metal while a program runs.
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ioctl.h"  // of the installed tenstorrent kernel driver

namespace {
constexpr int L = 4, H = 16, W = 96, ROW = 98, MAXB = 16;
constexpr size_t MB2 = 2u << 20;
thread_local std::string g_err;

int fail(const char* what) {
    g_err = std::string(what) + ": " + strerror(errno);
    return -1;
}
double now_us() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

struct Tables {
    const uint8_t* base[L] = {};
    void* map[L] = {};
    size_t len[L] = {};
    int64_t rows[L], mod[L][H], off[L][H], mul[L][3];
    std::vector<int32_t> lut[L];
    int lut_of[L];  // equal maps are kept once
    int n = 0, pad = 0;
    int fd[L] = {-1, -1, -1, -1};
    alignas(64) float norm[L][H][W];
    std::thread warm;
    std::atomic<bool> stop{false};

    // The tables are not locked in memory, so under pressure the kernel takes the pages it has not seen used: with 65 GB
    // looked up at random that is any of them, and a lookup then waits for the disk (~100 us a page). One read per page
    // and period marks all of them as in use, and brings back what was taken.
    void keep_warm(double period_s) {
        setpriority(PRIO_PROCESS, syscall(SYS_gettid), 19);
        volatile uint8_t sink;
        size_t total = 0;
        for (int l = 0; l < L; l++) total += rows[l] * ROW;
        constexpr size_t STEP = 32u << 20;
        const long us = period_s * 1e6 * STEP / total;
        while (!stop) {
            for (int l = 0; l < L; l++) {
                const size_t sz = rows[l] * ROW;
                for (size_t o = 0; o < sz && !stop; o += STEP) {
                    for (size_t q = o; q < std::min(sz, o + STEP); q += 4096) sink = base[l][q];
                    usleep(us);
                }
            }
        }
        (void)sink;
    }
    ~Tables() {
        stop = true;
        if (warm.joinable()) warm.join();
        for (int f : fd) {
            if (f >= 0) close(f);
        }
        for (int l = 0; l < L; l++) {
            if (map[l]) munmap(map[l], len[l]);
        }
    }
};

// rows of one token for one layer
inline void ids(const Tables& t, int l, int32_t t2, int32_t t1, int32_t t0, int64_t* out) {
    const int32_t* lut = t.lut[t.lut_of[l]].data();
    const uint32_t n = t.n;
    auto m = [&](int32_t tok, int o) { return (int64_t)lut[(uint32_t)tok < n ? tok : t.pad] * t.mul[l][o]; };
    const uint64_t a = m(t0, 0) ^ m(t1, 1), b = a ^ m(t2, 2);
    for (int h = 0; h < H / 2; h++) out[h] = a % (uint64_t)t.mod[l][h] + t.off[l][h];
    for (int h = H / 2; h < H; h++) out[h] = b % (uint64_t)t.mod[l][h] + t.off[l][h];
}
inline void prefetch(const Tables& t, int l, const int64_t* r) {
    for (int h = 0; h < H; h++) {
        const uint8_t* p = t.base[l] + r[h] * ROW;
        _mm_prefetch((const char*)p, _MM_HINT_T0);
        _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
        _mm_prefetch((const char*)p + ROW - 1, _MM_HINT_T0);
    }
}

inline __m512 decode16(const uint8_t* p) {  // e4m3 codes -> fp32 (no NaN codes in the tables)
    const __m512i c = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p));
    const __m512i mag = _mm512_and_si512(c, _mm512_set1_epi32(0x7f));
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(c, _mm512_set1_epi32(0x80)), 24);
    __m512 v = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(mag, 20), _mm512_set1_epi32(120 << 23)));
    const __mmask16 sub = _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(8));
    v = _mm512_mask_mul_ps(v, sub, _mm512_cvtepi32_ps(mag), _mm512_set1_ps(1.0f / 512));
    return _mm512_or_ps(v, _mm512_castsi512_ps(sign));
}
inline float row_scale(const uint8_t* p) {
    uint16_t a;
    memcpy(&a, p + W, 2);
    const uint32_t b = (uint32_t)a << 16;
    float f;
    memcpy(&f, &b, 4);
    return std::max(f, 1e-12f) / 448.0f;
}
// decoded row times its RMS norm and the learned weight, as bf16, 6 groups of 16 values `stride` bytes apart
inline void norm_row(const uint8_t* p, const float* w, uint8_t* out, size_t stride) {
    const __m512 s = _mm512_set1_ps(row_scale(p));
    __m512 v[6], acc = _mm512_setzero_ps();
    for (int i = 0; i < 6; i++) {
        v[i] = _mm512_mul_ps(decode16(p + 16 * i), s);
        acc = _mm512_fmadd_ps(v[i], v[i], acc);
    }
    const __m512 k = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(acc) / W + 1.1920929e-07f));
    for (int i = 0; i < 6; i++) {
        const __m512 y = _mm512_mul_ps(_mm512_mul_ps(v[i], k), _mm512_loadu_ps(w + 16 * i));
        _mm256_storeu_si256((__m256i*)(out + i * stride), (__m256i)_mm512_cvtneps_pbh(y));
    }
}

// fmt 0: raw rows [B][16][98]. fmt 1: normalised bf16 tiles of height B: 48 tiles, 2 faces of [B][16].
inline size_t user_bytes(int fmt) { return fmt ? H * W * 2 : H * ROW; }
inline void emit(const Tables& t, int l, const int64_t* r, int fmt, int B, int b, uint8_t* dst) {
    if (fmt == 0) {
        uint8_t* d = dst + (size_t)b * H * ROW;
        for (int h = 0; h < H; h++) memcpy(d + h * ROW, t.base[l] + r[h] * ROW, ROW);
    } else {
        const size_t stride = 32u * B;
        for (int h = 0; h < H; h++) norm_row(t.base[l] + r[h] * ROW, t.norm[l][h], dst + h * 6 * stride + 32 * b, stride);
    }
}

// ---- token loop
struct Dest {
    int32_t x0, y0, x1, y1;  // receiving cores (NoC0 translated); more than one core: a multicast window
    uint32_t addr;           // L1: 64 B with the flag in word 0, then `slots` slots of layer_bytes
};
struct Window {
    int id = -1;
    uint8_t* va = nullptr;
};
struct Chip {
    int fd = -1;
    uint64_t iova = 0;
    Window win[L];
};
struct Cmd {
    uint64_t seq;
    int32_t bucket;
    int32_t mode[MAXB];  // 0 inactive, 1 take last3, 2 keep the history the device published, 3 take last3, later words b, b + 1, b + 2 of the line
    int32_t last3[MAXB][3];
};
struct Pub {
    std::atomic<uint64_t> seq{0};
    double seen_us = 0;
    int32_t tok[MAXB];
};
constexpr int NCMD = 64, NPUB = 256, NHIST = 4096;

struct Loop {
    const Tables* t;
    int nchips, fmt, pull, slots;
    std::vector<int> cpus;  // one thread each; -1: not bound
    double idle_us;
    Dest dest[L];
    Chip chip[8];
    uint8_t* host = nullptr;  // pinned: line at 0, staging from 4096
    size_t host_len = 0, layer_bytes = 0;
    std::vector<std::thread> th;
    std::atomic<bool> stop{false};
    std::atomic<int> error{0};
    // Several threads watch, one answers: a feed belongs to the thread that moves `claimed` to it, and everything else in
    // here is only touched between that and the store to `served`. A thread that lost its CPU while watching delays nothing.
    std::atomic<uint64_t> served{0}, claimed{0}, cmd_w{0}, cmd_r{0};
    Cmd cmds[NCMD];
    Pub pubs[NPUB];
    int bucket = 0;
    int32_t mode[MAXB] = {}, hist[MAXB][2] = {};
    bool drafts[MAXB] = {};  // the caller's side: the row's last history came in mode 3, so it may hold tokens that were never accepted
    std::atomic<uint32_t> lat_first[NHIST], lat_all[NHIST];  // host service time, 50 ns bins

    void copy_wc(uint8_t* dst, const uint8_t* src, size_t n) {
        for (size_t i = 0; i < n; i += 64) _mm512_stream_si512((__m512i*)(dst + i), _mm512_load_si512(src + i));
    }
    void flag(int l, uint32_t v) {
        _mm_sfence();
        for (int c = 0; c < nchips; c++) *(volatile uint32_t*)(chip[c].win[l].va + dest[l].addr) = v;
        _mm_sfence();
    }
    uint8_t* stage(int l, uint64_t seq) { return host + 4096 + ((seq % slots) * L + l) * layer_bytes; }

    void feed(uint64_t seq, const int32_t (*last3)[3], double t0) {
        int act[MAXB], na = 0;
        int64_t r[L][MAXB][H];
        for (int b = 0; b < bucket; b++) {
            if (mode[b]) act[na++] = b;
        }
        auto look = [&](int l) {
            for (int i = 0; i < na; i++) {
                const int32_t* k = last3[act[i]];
                ids(*t, l, k[0], k[1], k[2], r[l][i]);
                prefetch(*t, l, r[l][i]);
            }
        };
        // few users: all prefetches first. Many: the first layer goes out before the others are looked up
        const bool ahead = na <= 4;
        for (int l = 0; ahead && l < L; l++) look(l);
        const size_t n = (user_bytes(fmt) * bucket + 63) & ~size_t(63);
        for (int l = 0; l < L; l++) {
            uint8_t* s = stage(l, seq);
            if (!ahead) look(l);
            for (int i = 0; i < na; i++) emit(*t, l, r[l][i], fmt, bucket, act[i], s);
            if (!pull) {
                const size_t at = dest[l].addr + 64 + (seq % slots) * layer_bytes;
                for (int c = 0; c < nchips; c++) copy_wc(chip[c].win[l].va + at, s, n);
            }
            flag(l, (uint32_t)seq);
            if (l == 0) lat_first[std::min<int>(NHIST - 1, (now_us() - t0) * 20)].fetch_add(1, std::memory_order_relaxed);
        }
        lat_all[std::min<int>(NHIST - 1, (now_us() - t0) * 20)].fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < na; i++) {
            hist[act[i]][0] = last3[act[i]][1];
            hist[act[i]][1] = last3[act[i]][2];
        }
    }

    bool claim(uint64_t next) {
        uint64_t e = next - 1;
        return claimed.compare_exchange_strong(e, next, std::memory_order_acq_rel);
    }
    void run(int cpu) {
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
        }
        double last = now_us();
        uint64_t last_served = 0;
        uint32_t spins = 0;
        bool idle = false;
        while (!stop.load(std::memory_order_relaxed)) {
            const uint64_t next = served.load(std::memory_order_acquire) + 1;
            if (next != last_served) last_served = next, last = now_us(), idle = false;
            const uint64_t rd = cmd_r.load(std::memory_order_relaxed);
            if (rd != cmd_w.load(std::memory_order_acquire) && cmds[rd % NCMD].seq <= next) {
                if (!claim(next)) continue;
                const Cmd& c = cmds[rd % NCMD];
                const double t0 = now_us();
                if (c.seq != next) {
                    error.store(1);  // the device or the caller has already used this number
                    abort_flags();
                    return;
                }
                int32_t k[MAXB][3];
                bucket = c.bucket;
                for (int b = 0; b < bucket; b++) {
                    if (c.mode[b] == 1 || c.mode[b] == 3) {
                        memcpy(k[b], c.last3[b], 12);
                    } else {  // keep: the pending token was consumed by feed(seq - 1), use the same three
                        k[b][0] = keep0[b], k[b][1] = hist[b][0], k[b][2] = hist[b][1];
                    }
                    mode[b] = c.mode[b];
                }
                cmd_r.store(rd + 1, std::memory_order_release);
                serve(next, k, t0);
                continue;
            }
            const __m512i v = _mm512_load_si512(host);  // one word per row: tag (15 bits) | token (17 bits)
            const __m512i want = _mm512_set1_epi32(next & 0x7fff);
            if (_mm512_cmpeq_epi32_mask(_mm512_srli_epi32(v, 17), want) == 0xffff) {
                if (!claim(next)) continue;
                const double t0 = now_us();
                alignas(64) int32_t tok[MAXB];
                _mm512_store_si512(tok, _mm512_and_si512(v, _mm512_set1_epi32(0x1ffff)));
                int32_t k[MAXB][3];
                for (int b = 0; b < bucket; b++) {
                    if (mode[b] == 3 && b + 2 < MAXB) {  // the rows are one text and its drafts (tt/spec): the line holds it from two tokens before row 0 on
                        memcpy(k[b], tok + b, 12);
                    } else {
                        k[b][0] = hist[b][0], k[b][1] = hist[b][1], k[b][2] = tok[b];
                    }
                }
                Pub& p = pubs[next % NPUB];
                p.seq.store(0, std::memory_order_release);
                memcpy(p.tok, tok, sizeof(tok));
                p.seen_us = t0;
                p.seq.store(next, std::memory_order_release);
                serve(next, k, t0);
                continue;
            }
            if (idle) {
                usleep(20);
            } else {
                _mm_pause();
                if ((++spins & 1023) == 0 && idle_us > 0 && now_us() - last > idle_us) idle = true;
            }
        }
    }
    int32_t keep0[MAXB] = {};
    void serve(uint64_t seq, const int32_t (*k)[3], double t0) {
        for (int b = 0; b < bucket; b++) keep0[b] = k[b][0];
        feed(seq, k, t0);
        served.store(seq, std::memory_order_release);
    }
    void abort_flags() {
        for (int l = 0; l < L; l++) flag(l, 0xffffffffu);
    }
    void join() {
        stop.store(true);
        for (auto& x : th) x.join();
        th.clear();
    }
    ~Loop() {
        join();
        for (int c = 0; c < nchips; c++) {
            Chip& k = chip[c];
            if (k.fd < 0) continue;
            for (auto& w : k.win) {
                if (w.va) munmap(w.va, MB2);
                if (w.id >= 0) {
                    tenstorrent_free_tlb f{};
                    f.in.id = w.id;
                    ioctl(k.fd, TENSTORRENT_IOCTL_FREE_TLB, &f);
                }
            }
            if (k.iova) {
                tenstorrent_unpin_pages u{};
                u.in.virtual_address = (uint64_t)host;
                u.in.size = host_len;
                ioctl(k.fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &u);
            }
            close(k.fd);
        }
        if (host) munmap(host, host_len);
    }
};

int open_window(Chip& c, const Dest& d, int ordering, Window& w) {
    tenstorrent_allocate_tlb a{};
    a.in.size = MB2;
    if (ioctl(c.fd, TENSTORRENT_IOCTL_ALLOCATE_TLB, &a)) return fail("allocate TLB window");
    w.id = a.out.id;
    void* p = mmap(nullptr, MB2, PROT_READ | PROT_WRITE, MAP_SHARED, c.fd, a.out.mmap_offset_wc);
    if (p == MAP_FAILED) return fail("map TLB window");
    w.va = (uint8_t*)p;
    tenstorrent_configure_tlb f{};
    f.in.id = w.id;
    f.in.config.x_end = d.x1, f.in.config.y_end = d.y1;
    if (d.x0 != d.x1 || d.y0 != d.y1) f.in.config.x_start = d.x0, f.in.config.y_start = d.y0, f.in.config.mcast = 1;
    f.in.config.ordering = ordering;
    if (ioctl(c.fd, TENSTORRENT_IOCTL_CONFIGURE_TLB, &f)) return fail("configure TLB window");
    return 0;
}
}  // namespace

extern "C" {
const char* eng_error() { return g_err.c_str(); }

// mode 0: the files mapped (page cache, shared by processes). 1: private memory on 2 MB pages, read around the page
// cache. 2: the same, read through it (faster when the files are cached).
void* eng_open(const char* dir, const int32_t* layers, const int64_t* rows, const int64_t* mod, const int64_t* mul,
               const int32_t* lut, int32_t n, int32_t pad, const float* norms, int mode, int threads) {
    auto* t = new Tables;
    t->n = n, t->pad = pad;
    memcpy(t->norm, norms, sizeof(t->norm));
    for (int l = 0; l < L; l++) {
        t->rows[l] = rows[l];
        t->lut_of[l] = l && !memcmp(lut, lut + (size_t)l * n, 4u * n) ? 0 : l;
        if (t->lut_of[l] == l) t->lut[l].assign(lut + (size_t)l * n, lut + (size_t)(l + 1) * n);
        int64_t o = 0;
        for (int h = 0; h < H; h++) t->mod[l][h] = mod[l * H + h], t->off[l][h] = o, o += t->mod[l][h];
        memcpy(t->mul[l], mul + 3 * l, 24);
        const std::string path = std::string(dir) + "/layer" + std::to_string(layers[l]) + ".e4m3";
        int fd = open(path.c_str(), O_RDONLY | (mode == 1 ? O_DIRECT : 0));
        struct stat st;
        if (fd < 0 || fstat(fd, &st) || (int64_t)st.st_size != rows[l] * ROW || o != rows[l]) {
            fail((path + " (missing, or not the size of the table)").c_str());
            if (fd >= 0) close(fd);
            delete t;
            return nullptr;
        }
        const size_t sz = st.st_size;
        if (mode == 0) {
            void* p = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) {
                fail("mmap"), close(fd), delete t;
                return nullptr;
            }
            madvise(p, sz, MADV_RANDOM);
            t->map[l] = p, t->len[l] = sz, t->base[l] = (uint8_t*)p;
        } else {
            const size_t len = (sz + 64 + 2 * MB2) & ~(MB2 - 1);
            void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p == MAP_FAILED) {
                fail("mmap"), close(fd), delete t;
                return nullptr;
            }
            t->map[l] = p, t->len[l] = len;
            uint8_t* b = (uint8_t*)(((uintptr_t)p + MB2 - 1) & ~(uintptr_t)(MB2 - 1));
            madvise(b, len - (b - (uint8_t*)p), MADV_HUGEPAGE);
            t->base[l] = b;
            std::atomic<size_t> next{0};
            std::atomic<bool> bad{false};
            std::vector<std::thread> th;
            for (int i = 0; i < threads; i++) {
                th.emplace_back([&] {
                    constexpr size_t C = 16u << 20;
                    for (size_t o; (o = next.fetch_add(C)) < sz;) {
                        for (size_t d = 0; o + d < std::min(sz, o + C);) {
                            const ssize_t r = pread(fd, b + o + d, C - d, o + d);
                            if (r <= 0) {
                                bad = true;
                                return;
                            }
                            d += r;
                        }
                    }
                });
            }
            for (auto& x : th) x.join();
            if (bad) {
                fail("read"), close(fd), delete t;
                return nullptr;
            }
            mprotect(p, len, PROT_READ);
        }
        if (mode) close(fd); else t->fd[l] = fd;
    }
    return t;
}
void eng_warm(void* tv, double period_s) {
    auto* t = (Tables*)tv;
    if (!t->warm.joinable()) t->warm = std::thread([t, period_s] { t->keep_warm(period_s); });
}
void eng_close(void* t) { delete (Tables*)t; }

// mode 0: reads the files into the page cache (in large pieces; faults would read page by page), then maps every page
void eng_populate(void* tv, int threads) {
    auto* t = (Tables*)tv;
    for (int l = 0; l < L; l++) {
        const size_t sz = t->rows[l] * ROW, C = 64u << 20;
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int i = 0; i < threads; i++) {
            th.emplace_back([&] {
                std::vector<uint8_t> tmp(4u << 20);
                for (size_t o; (o = next.fetch_add(C)) < sz;) {
                    for (size_t d = o; d < std::min(sz, o + C);) {
                        const ssize_t r = pread(t->fd[l], tmp.data(), tmp.size(), d);
                        if (r <= 0) break;
                        d += r;
                    }
                    madvise((void*)(t->base[l] + o), std::min(C, sz - o), MADV_POPULATE_READ);
                }
            });
        }
        for (auto& x : th) x.join();
    }
}

// tokens: n + 2 ids, those of positions start-2 .. start+n-1 (pad id before position 0). out: [n][4][16] row numbers
void eng_ids(void* tv, const int32_t* tokens, int64_t n, int64_t* out) {
    auto* t = (Tables*)tv;
    for (int64_t i = 0; i < n; i++) {
        for (int l = 0; l < L; l++) ids(*t, l, tokens[i], tokens[i + 1], tokens[i + 2], out + (i * L + l) * H);
    }
}

// The rows of a run of tokens, out: [4][n rounded up to a multiple of tile_h][user bytes]: fmt 0 [n][16][98]; fmt 1 bf16
// tiles of height tile_h (1, 16 or 32; 32: four faces). Rows past n are zero.
int eng_rows(void* tv, const int32_t* tokens, int64_t n, int fmt, int tile_h, uint8_t* out, int threads) {
    auto* t = (Tables*)tv;
    if (fmt == 0) tile_h = 16;
    if (tile_h != 1 && tile_h != 16 && tile_h != 32) {
        errno = EINVAL;
        return fail("tile height");
    }
    const int64_t nb = (n + tile_h - 1) / tile_h, nr = fmt ? nb * tile_h : n;
    std::atomic<int64_t> next{0};
    auto work = [&] {
        for (int64_t k; (k = next.fetch_add(1)) < nb;) {
            const int64_t a = k * tile_h;
            const int m = std::min<int64_t>(tile_h, n - a);
            int64_t r[L][32][H];
            for (int l = 0; l < L; l++) {
                for (int i = 0; i < m; i++) {
                    ids(*t, l, tokens[a + i], tokens[a + i + 1], tokens[a + i + 2], r[l][i]);
                    prefetch(*t, l, r[l][i]);
                }
            }
            for (int l = 0; l < L; l++) {
                uint8_t* d = out + (size_t)l * nr * user_bytes(fmt) + a * user_bytes(fmt);
                if (fmt && m < tile_h) memset(d, 0, tile_h * user_bytes(fmt));
                for (int i = 0; i < m; i++) {
                    if (fmt == 0 || tile_h <= 16) {
                        emit(*t, l, r[l][i], fmt, tile_h, i, d);
                    } else {  // faces in the order top left, top right, bottom left, bottom right
                        for (int h = 0; h < H; h++) {
                            alignas(64) uint8_t v[W * 2];
                            norm_row(t->base[l] + r[l][i][h] * ROW, t->norm[l][h], v, 32);
                            for (int g = 0; g < 6; g++) {
                                const int G = h * 6 + g;
                                memcpy(d + (G / 2) * 2048 + (i / 16) * 1024 + (G % 2) * 512 + (i % 16) * 32, v + 32 * g, 32);
                            }
                        }
                    }
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < threads; i++) th.emplace_back(work);
    work();
    for (auto& x : th) x.join();
    return 0;
}

// ns per call of single-token (or B-user) lookups with random tokens; cold rows. Sorted times go to out[n].
void eng_bench(void* tv, int B, int fmt, int64_t n, float* out) {
    auto* t = (Tables*)tv;
    uint64_t s = 88172645463325252ull ^ __rdtsc();
    std::vector<uint8_t> buf(L * MAXB * 3072 + 64);
    for (int64_t i = 0; i < n; i++) {
        int32_t k[MAXB][3];
        for (int b = 0; b < B; b++) {
            for (int j = 0; j < 3; j++) s ^= s << 13, s ^= s >> 7, s ^= s << 17, k[b][j] = s % 120000;
        }
        const double t0 = now_us();
        int64_t r[L][MAXB][H];
        for (int l = 0; l < L; l++) {
            for (int b = 0; b < B; b++) ids(*t, l, k[b][0], k[b][1], k[b][2], r[l][b]), prefetch(*t, l, r[l][b]);
        }
        for (int l = 0; l < L; l++) {
            for (int b = 0; b < B; b++) emit(*t, l, r[l][b], fmt, B, b, buf.data() + l * MAXB * 3072);
        }
        out[i] = now_us() - t0;
    }
    std::sort(out, out + n);
}

// devices: numbers of /dev/tenstorrent/<n>, in mesh order. dest: [4][5] x0 y0 x1 y1 addr. ordering: TLB mode
// (0 relaxed, 1 strict, 2 posted). The thread starts with the first eng_loop_reload.
void* eng_loop_open(void* tv, const int32_t* devices, int nchips, const uint32_t* dest, int fmt, int pull, int slots,
                    int max_bucket, int ordering, const int32_t* cpus, int nthreads, double idle_us) {
    auto* p = new Loop;
    p->t = (Tables*)tv, p->nchips = nchips, p->fmt = fmt, p->pull = pull, p->slots = slots;
    p->cpus.assign(cpus, cpus + nthreads);
    p->idle_us = idle_us;
    p->layer_bytes = (user_bytes(fmt) * max_bucket + 63) & ~size_t(63);
    for (auto& x : p->lat_first) x = 0;
    for (auto& x : p->lat_all) x = 0;
    p->host_len = (4096 + slots * L * p->layer_bytes + MB2 - 1) & ~(MB2 - 1);
    void* h = mmap(nullptr, p->host_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (h == MAP_FAILED) {
        fail("mmap"), delete p;
        return nullptr;
    }
    madvise(h, p->host_len, MADV_DONTFORK);
    p->host = (uint8_t*)h;
    for (int l = 0; l < L; l++) {
        const uint32_t* d = dest + 5 * l;
        p->dest[l] = Dest{(int)d[0], (int)d[1], (int)d[2], (int)d[3], d[4]};
    }
    for (int c = 0; c < nchips; c++) {
        Chip& k = p->chip[c];
        const std::string dev = "/dev/tenstorrent/" + std::to_string(devices[c]);
        k.fd = open(dev.c_str(), O_RDWR | O_CLOEXEC | O_APPEND);  // O_APPEND: no vote on the board's power state
        if (k.fd < 0) {
            fail(dev.c_str()), delete p;
            return nullptr;
        }
        struct {
            tenstorrent_pin_pages_in in;
            tenstorrent_pin_pages_out out;
        } pin{};
        pin.in.output_size_bytes = sizeof(pin.out);
        pin.in.virtual_address = (uint64_t)p->host;
        pin.in.size = p->host_len;
        if (ioctl(k.fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin)) {
            fail("pin pages"), delete p;
            return nullptr;
        }
        k.iova = pin.out.physical_address;
        for (int l = 0; l < L; l++) {
            if (open_window(k, p->dest[l], ordering, k.win[l])) {
                delete p;
                return nullptr;
            }
        }
    }
    return p;
}
uint64_t eng_loop_iova(void* lp, int chip) { return ((Loop*)lp)->chip[chip].iova; }
uint64_t eng_loop_layer_bytes(void* lp) { return ((Loop*)lp)->layer_bytes; }
// a word into every chip's receive region (word 1 of the flag line): the caller reads it back through ttnn to prove
// that chip c of the mesh is devices[c]
void eng_loop_mark(void* lp, uint32_t v) {
    auto* p = (Loop*)lp;
    for (int l = 0; l < L; l++) {
        for (int c = 0; c < p->nchips; c++) *(volatile uint32_t*)(p->chip[c].win[l].va + p->dest[l].addr + 4) = v + c;
    }
    _mm_sfence();
}
int eng_loop_reload(void* lp, uint64_t seq, int bucket, const int32_t* mode, const int32_t* last3) {
    auto* p = (Loop*)lp;
    const uint64_t w = p->cmd_w.load();
    if (p->error.load() || bucket < 1 || bucket > MAXB || w - p->cmd_r.load() >= NCMD) {
        errno = p->error.load() ? EPIPE : EINVAL;
        return fail("reload");
    }
    // mode 3 stands alone (beside rows not in use), and its history is not one that a row could go on from
    bool line = false, own = false, bad = false;
    for (int b = 0; b < bucket; b++) {
        line |= mode[b] == 3, own |= mode[b] == 1 || mode[b] == 2;
        bad |= mode[b] < 0 || mode[b] > 3 || (mode[b] == 3 && b + 2 >= MAXB) || (mode[b] == 2 && p->drafts[b]);
    }
    if (bad || (line && own)) {
        errno = EINVAL;
        return fail("reload: modes");
    }
    for (int b = 0; b < bucket; b++) p->drafts[b] = mode[b] == 3 || (mode[b] == 0 && p->drafts[b]);
    Cmd& c = p->cmds[w % NCMD];
    c.seq = seq, c.bucket = bucket;
    memcpy(c.mode, mode, 4 * bucket);
    memcpy(c.last3, last3, 12 * bucket);
    p->cmd_w.store(w + 1, std::memory_order_release);
    if (p->th.empty()) {
        p->served.store(seq - 1), p->claimed.store(seq - 1);
        for (int c : p->cpus) p->th.emplace_back([p, c] { p->run(c); });
    }
    return 0;
}
#ifndef ENG_BETWEEN
#define ENG_BETWEEN  // tests/test_engram_gap.py puts a pause here
#endif
// tokens the device published under `seq` (all 16 rows). 0 ok, 1 timeout, -1 gone (older than 256 feeds, or a reload)
int eng_loop_tokens(void* lp, uint64_t seq, int32_t* out, double timeout_us) {
    auto* p = (Loop*)lp;
    Pub& b = p->pubs[seq % NPUB];
    double at = now_us(), left = timeout_us;
    // The caller may lose its CPU between any two lines here. So the clock and `served` are read before the feed's place: a feed is put there
    // before it is served, and one that was served and is not there is really gone. Read the other way round, a feed that arrived in
    // between was taken for one gone (soak of 2026-12-27, one in 17,674 feeds), and the server would have ended.
    for (int i = 0;; i++) {
        const double now = now_us();
        left -= std::min(now - at, 1e5), at = now;  // a stand of the whole process (nobody could answer meanwhile) counts as 0.1 s at most
        const bool late = left < 0;
        const uint64_t served = p->served.load(std::memory_order_acquire);
        ENG_BETWEEN;
        const uint64_t s = b.seq.load(std::memory_order_acquire);
        if (s == seq) {
            memcpy(out, b.tok, sizeof(b.tok));
            std::atomic_thread_fence(std::memory_order_acquire);
            return b.seq.load() == seq ? 0 : -1;
        }
        if (s > seq || served >= seq) return -1;
        if (late) return 1;
        if (i < 100) _mm_pause(); else usleep(20);
    }
}
// for the report of a timeout, out[21]: the 16 words the device wrote last (tag << 17 | token), feeds served, feeds claimed, reloads
// taken, reloads given, error
void eng_loop_look(void* lp, int64_t* out) {
    auto* p = (Loop*)lp;
    for (int i = 0; i < MAXB; i++) out[i] = ((volatile uint32_t*)p->host)[i];
    out[16] = p->served.load(), out[17] = p->claimed.load(), out[18] = p->cmd_r.load(), out[19] = p->cmd_w.load(), out[20] = p->error.load();
}
uint64_t eng_loop_served(void* lp) { return ((Loop*)lp)->served.load(); }
int eng_loop_state(void* lp) { return ((Loop*)lp)->error.load(); }
// host time from seeing the tokens to the first layer's flags written / to the last layer's: 4096 bins of 50 ns; cleared
void eng_loop_hist(void* lp, uint32_t* first, uint32_t* all) {
    auto* p = (Loop*)lp;
    for (int i = 0; i < NHIST; i++) first[i] = p->lat_first[i].exchange(0), all[i] = p->lat_all[i].exchange(0);
}
// lets a kernel that waits for rows go: every later wait returns false. For shutdown when a program may still be waiting.
void eng_loop_abort(void* lp) {
    auto* p = (Loop*)lp;
    p->join();
    p->abort_flags();
}
// Host-only check of the thread logic, for a loop opened with nchips = 0: this thread plays the device. It writes `steps`
// lines `gap_us` apart and waits for each to be served, with a reload in every `every`-th feed. out: us from line to served,
// sorted. Returns the feeds done; fewer than asked for: no answer within 10 s.
int64_t eng_loop_selftest(void* lp, int users, int64_t steps, double gap_us, int every, float* out) {
    auto* p = (Loop*)lp;
    int32_t mode[MAXB], last3[MAXB][3] = {};
    std::fill(mode, mode + MAXB, 1);
    uint64_t x = 88172645463325252ull;
    int64_t i = 0;
    for (; i < steps; i++) {
        const uint64_t seq = i + 1;
        const double t0 = now_us();
        if (i % every == 0) {
            if (eng_loop_reload(lp, seq, users, mode, &last3[0][0])) break;
        } else {
            alignas(64) uint32_t w[MAXB];
            for (auto& v : w) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = (uint32_t)seq << 17 | x % 120000;
            _mm512_stream_si512((__m512i*)p->host, _mm512_load_si512(w));
            _mm_sfence();
        }
        double t = t0;
        while (p->served.load(std::memory_order_acquire) != seq && (t = now_us()) - t0 < 1e7) _mm_pause();
        if (p->served.load() != seq) break;
        out[i] = now_us() - t0;
        while (now_us() - t0 < gap_us) usleep(gap_us > 500 ? 100 : 0);
    }
    std::sort(out, out + i);
    return i;
}
// Host-only, for a loop with nchips = 0: plays the device's line for feed `seq` (tok: 16 words; null: waits for a reload's feed), then copies
// what would go to the chips, out[4][layer_bytes]. 0 ok, 1 not answered within 10 s
int eng_loop_play(void* lp, uint64_t seq, const int32_t* tok, uint8_t* out) {
    auto* p = (Loop*)lp;
    if (tok) {
        alignas(64) uint32_t w[MAXB];
        for (int b = 0; b < MAXB; b++) w[b] = (uint32_t)seq << 17 | ((uint32_t)tok[b] & 0x1ffff);
        _mm512_stream_si512((__m512i*)p->host, _mm512_load_si512(w));
        _mm_sfence();
    }
    const double t0 = now_us();
    while (p->served.load(std::memory_order_acquire) != seq) {
        if (now_us() - t0 > 1e7) return 1;
        _mm_pause();
    }
    for (int l = 0; l < L; l++) memcpy(out + l * p->layer_bytes, p->stage(l, seq), p->layer_bytes);
    return 0;
}
void eng_loop_close(void* lp) { delete (Loop*)lp; }
}
