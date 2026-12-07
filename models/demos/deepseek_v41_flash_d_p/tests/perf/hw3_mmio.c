// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// HW.3 (DS41-536): in-process timing of the host's PCIe MMIO accesses and the command-queue calls around them, by
// patching the callers' GOT entries (no rebuild, reversible). Every hooked call is timed with CLOCK_MONOTONIC (the same
// clock as time.perf_counter()); calls at or above ``thr_ns`` (and every issue-queue push of >= ``push_min`` bytes) go
// into a ring of records, and every call adds to per-kind totals split main thread / other threads.
//
// Hooked (mangled names; each patched in every loaded object whose PLT relocations name it):
//   tt::umd::write32_to_device          K_W32 (a store outside fetch_queue_write)
//   tt::umd::read32_from_device         K_R32
//   tt::umd::memcpy_to_device           K_MTD (b = bytes)
//   tt::umd::memcpy_from_device         K_MFD (b = bytes)
//   SystemMemoryManager::fetch_queue_write        K_FQ  (a = this, b = the store's address, x = the store's ns)
//   SystemMemoryManager::fetch_queue_reserve_back K_FQR (a = this)
//   SystemMemoryManager::issue_queue_reserve      K_IQR (a = this, b = bytes)
//   SystemMemoryManager::issue_queue_push_back    K_IQP (a = this, b = bytes; recorded by size, not time)
// The first fetch_queue_write of every SystemMemoryManager is also kept (this -> the chip's fetch-queue address: the
// analysis maps that address to /dev/tenstorrent/N through /proc/self/maps).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { K_W32 = 1, K_R32, K_MTD, K_MFD, K_FQ, K_FQR, K_IQR, K_IQP, K_N };

typedef struct {
    uint64_t t;    // start, CLOCK_MONOTONIC ns
    uint32_t dur;  // ns
    uint32_t tid;
    uint64_t a;
    uint64_t b;
    uint32_t kind;
    uint32_t x;
} rec_t;

static rec_t* ring;
static size_t cap;
static _Atomic size_t widx;
static _Atomic int enabled;
static uint32_t thr_ns = 20000;
static uint32_t push_min = 16384;
static uint32_t main_tid;
static _Atomic uint64_t tot_n[K_N][2], tot_ns[K_N][2];

#define NSMM 64
static _Atomic uint64_t smm_this[NSMM];
static uint64_t smm_addr[NSMM];

static __thread uint32_t my_tid;
static __thread int in_fq;
static __thread uint64_t fq_addr;
static __thread uint32_t fq_store_ns;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint32_t tid(void) {
    if (!my_tid) {
        my_tid = (uint32_t)syscall(SYS_gettid);
    }
    return my_tid;
}

static inline void put(int kind, uint64_t t, uint64_t d, uint64_t a, uint64_t b, uint32_t x, int force) {
    uint32_t me = tid();
    int m = me == main_tid ? 0 : 1;
    atomic_fetch_add_explicit(&tot_n[kind][m], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&tot_ns[kind][m], d, memory_order_relaxed);
    if (!force && d < thr_ns) {
        return;
    }
    size_t i = atomic_fetch_add_explicit(&widx, 1, memory_order_relaxed);
    if (i >= cap) {
        return;
    }
    rec_t* r = &ring[i];
    r->t = t;
    r->dur = d > 0xffffffffull ? 0xffffffffu : (uint32_t)d;
    r->tid = me;
    r->a = a;
    r->b = b;
    r->kind = (uint32_t)kind;
    r->x = x;
}

// ---------------------------------------------------------------- the hooks
typedef void (*w32_t)(volatile void*, uint32_t, const void*);
typedef uint32_t (*r32_t)(const volatile void*, const void*);
typedef void (*mtd_t)(volatile void*, const void*, size_t, const void*);
typedef void (*mfd_t)(void*, const volatile void*, size_t, const void*);
typedef void (*fq_t)(void*, uint32_t, uint8_t, _Bool);
typedef void (*fqr_t)(void*, uint8_t);
typedef void* (*iqr_t)(void*, uint32_t, uint8_t);  // (returns the reserved issue-queue pointer)
typedef void (*iqp_t)(void*, uint32_t, uint8_t);
static w32_t o_w32;
static r32_t o_r32;
static mtd_t o_mtd;
static mfd_t o_mfd;
static fq_t o_fq;
static fqr_t o_fqr;
static iqr_t o_iqr;
static iqp_t o_iqp;

static void h_w32(volatile void* dest, uint32_t v, const void* cb) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        o_w32(dest, v, cb);
        return;
    }
    uint64_t t = now_ns();
    o_w32(dest, v, cb);
    uint64_t d = now_ns() - t;
    if (in_fq) {
        fq_addr = (uint64_t)(uintptr_t)dest;
        fq_store_ns = (uint32_t)d;
        return;
    }
    put(K_W32, t, d, (uint64_t)(uintptr_t)dest, v, 0, 0);
}

static uint32_t h_r32(const volatile void* src, const void* cb) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        return o_r32(src, cb);
    }
    uint64_t t = now_ns();
    uint32_t v = o_r32(src, cb);
    put(K_R32, t, now_ns() - t, (uint64_t)(uintptr_t)src, 0, in_fq, 0);
    return v;
}

static void h_mtd(volatile void* dest, const void* src, size_t n, const void* cb) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        o_mtd(dest, src, n, cb);
        return;
    }
    uint64_t t = now_ns();
    o_mtd(dest, src, n, cb);
    put(K_MTD, t, now_ns() - t, (uint64_t)(uintptr_t)dest, n, 0, 0);
}

static void h_mfd(void* dest, const volatile void* src, size_t n, const void* cb) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        o_mfd(dest, src, n, cb);
        return;
    }
    uint64_t t = now_ns();
    o_mfd(dest, src, n, cb);
    put(K_MFD, t, now_ns() - t, (uint64_t)(uintptr_t)src, n, 0, 0);
}

static void h_fq(void* self, uint32_t size, uint8_t cq, _Bool stall) {
    int on = atomic_load_explicit(&enabled, memory_order_relaxed);
    uint64_t t = on ? now_ns() : 0;
    in_fq = 1;
    fq_addr = 0;
    fq_store_ns = 0;
    o_fq(self, size, cq, stall);
    in_fq = 0;
    uint64_t s = (uint64_t)(uintptr_t)self;
    for (int i = 0; i < NSMM; i++) {  // (first store of every SystemMemoryManager: this -> chip address)
        uint64_t cur = atomic_load_explicit(&smm_this[i], memory_order_acquire);
        if (cur == s) {
            break;
        }
        if (cur == 0 && fq_addr) {
            uint64_t z = 0;
            if (atomic_compare_exchange_strong(&smm_this[i], &z, s)) {
                smm_addr[i] = fq_addr;
                break;
            }
            if (z == s) {
                break;
            }
        }
    }
    if (on) {
        put(K_FQ, t, now_ns() - t, s, fq_addr, fq_store_ns, 1);  // (every call kept)
    }
}

static void h_fqr(void* self, uint8_t cq) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        o_fqr(self, cq);
        return;
    }
    uint64_t t = now_ns();
    in_fq = 2;  // (its fence reads are K_R32 with x = 2)
    o_fqr(self, cq);
    in_fq = 0;
    put(K_FQR, t, now_ns() - t, (uint64_t)(uintptr_t)self, 0, 0, 0);
}

static void* h_iqr(void* self, uint32_t n, uint8_t cq) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        return o_iqr(self, n, cq);
    }
    uint64_t t = now_ns();
    void* p = o_iqr(self, n, cq);
    put(K_IQR, t, now_ns() - t, (uint64_t)(uintptr_t)self, n, 0, 0);
    return p;
}

static void h_iqp(void* self, uint32_t n, uint8_t cq) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed)) {
        o_iqp(self, n, cq);
        return;
    }
    uint64_t t = now_ns();
    o_iqp(self, n, cq);
    put(K_IQP, t, now_ns() - t, (uint64_t)(uintptr_t)self, n, 0, n >= push_min);
}

// ---------------------------------------------------------------- GOT patching
typedef struct {
    const char* name;
    void* hook;
    void** orig;
} hk_t;

static hk_t HOOKS[] = {
    {"_ZN2tt3umd17write32_to_deviceEPVvjRKSt8functionIFbvEE", (void*)h_w32, (void**)&o_w32},
    {"_ZN2tt3umd18read32_from_deviceEPVKvRKSt8functionIFbvEE", (void*)h_r32, (void**)&o_r32},
    {"_ZN2tt3umd16memcpy_to_deviceEPVvPKvmRKSt8functionIFbvEE", (void*)h_mtd, (void**)&o_mtd},
    {"_ZN2tt3umd18memcpy_from_deviceEPvPVKvmRKSt8functionIFbvEE", (void*)h_mfd, (void**)&o_mfd},
    {"_ZN2tt8tt_metal19SystemMemoryManager17fetch_queue_writeEjhb", (void*)h_fq, (void**)&o_fq},
    {"_ZN2tt8tt_metal19SystemMemoryManager24fetch_queue_reserve_backEh", (void*)h_fqr, (void**)&o_fqr},
    {"_ZN2tt8tt_metal19SystemMemoryManager19issue_queue_reserveEjh", (void*)h_iqr, (void**)&o_iqr},
    {"_ZN2tt8tt_metal19SystemMemoryManager21issue_queue_push_backEjh", (void*)h_iqp, (void**)&o_iqp},
};
#define NH (sizeof(HOOKS) / sizeof(HOOKS[0]))

#define MAXP 256
static void** patched_at[MAXP];
static void* patched_old[MAXP];
static int npatched;
static int nresolved;

static void patch(void** got, void* v) {
    long pg = sysconf(_SC_PAGESIZE);
    uintptr_t p = (uintptr_t)got & ~(uintptr_t)(pg - 1);
    mprotect((void*)p, (size_t)pg, PROT_READ | PROT_WRITE);
    __atomic_store_n(got, v, __ATOMIC_SEQ_CST);
}

static int find_defs(struct dl_phdr_info* info, size_t sz, void* data) {
    (void)sz;
    (void)data;
    if (!info->dlpi_name || !info->dlpi_name[0]) {
        return 0;
    }
    void* h = dlopen(info->dlpi_name, RTLD_NOW | RTLD_NOLOAD);
    if (!h) {
        return 0;
    }
    for (size_t k = 0; k < NH; k++) {
        if (*HOOKS[k].orig) {
            continue;
        }
        Dl_info di;
        void* s = dlsym(h, HOOKS[k].name);
        // the defining object only (dlsym searches the handle's dependencies too)
        if (s && dladdr(s, &di) && di.dli_fname && strcmp(di.dli_fname, info->dlpi_name) == 0) {
            *HOOKS[k].orig = s;
            nresolved++;
        }
    }
    dlclose(h);
    return 0;
}

static int do_patch(struct dl_phdr_info* info, size_t sz, void* data) {
    (void)sz;
    (void)data;
    const ElfW(Dyn)* dyn = NULL;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = (const ElfW(Dyn)*)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
        }
    }
    if (!dyn) {
        return 0;
    }
    const ElfW(Rela)* jmprel = NULL;
    size_t pltsz = 0;
    const ElfW(Sym)* symtab = NULL;
    const char* strtab = NULL;
    for (const ElfW(Dyn)* d = dyn; d->d_tag != DT_NULL; d++) {
        if (d->d_tag == DT_JMPREL) {
            jmprel = (const ElfW(Rela)*)d->d_un.d_ptr;
        }
        if (d->d_tag == DT_PLTRELSZ) {
            pltsz = d->d_un.d_val;
        }
        if (d->d_tag == DT_SYMTAB) {
            symtab = (const ElfW(Sym)*)d->d_un.d_ptr;
        }
        if (d->d_tag == DT_STRTAB) {
            strtab = (const char*)d->d_un.d_ptr;
        }
    }
    if (!jmprel || !symtab || !strtab) {
        return 0;
    }
    if ((uintptr_t)jmprel < info->dlpi_addr) {  // (an unrelocated dynamic section)
        jmprel = (const ElfW(Rela)*)((uintptr_t)jmprel + info->dlpi_addr);
        symtab = (const ElfW(Sym)*)((uintptr_t)symtab + info->dlpi_addr);
        strtab = (const char*)((uintptr_t)strtab + info->dlpi_addr);
    }
    // (glibc relocates these d_ptr values in the link map for regular objects; the vDSO's are not used here)
    for (size_t i = 0; i < pltsz / sizeof(ElfW(Rela)); i++) {
        const ElfW(Rela)* r = &jmprel[i];
        if (ELF64_R_TYPE(r->r_info) != R_X86_64_JUMP_SLOT) {
            continue;
        }
        const char* nm = strtab + symtab[ELF64_R_SYM(r->r_info)].st_name;
        for (size_t k = 0; k < NH; k++) {
            if (!*HOOKS[k].orig || strcmp(nm, HOOKS[k].name) != 0) {
                continue;
            }
            void** got = (void**)(info->dlpi_addr + r->r_offset);
            if (npatched < MAXP) {
                patched_at[npatched] = got;
                patched_old[npatched] = *got;
                npatched++;
                patch(got, HOOKS[k].hook);
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------- API (ctypes)
int hw3_install(size_t capacity, uint32_t threshold_ns, uint32_t min_push, uint32_t main) {
    if (npatched) {
        return npatched;
    }
    ring = (rec_t*)calloc(capacity, sizeof(rec_t));
    if (!ring) {
        return -1;
    }
    cap = capacity;
    thr_ns = threshold_ns;
    push_min = min_push;
    main_tid = main;
    dl_iterate_phdr(find_defs, NULL);
    for (size_t k = 0; k < NH; k++) {
        if (!*HOOKS[k].orig) {
            return -2 - (int)k;  // (every hook needs its original)
        }
    }
    dl_iterate_phdr(do_patch, NULL);
    return npatched;
}

void hw3_uninstall(void) {
    atomic_store(&enabled, 0);
    for (int i = npatched - 1; i >= 0; i--) {
        patch(patched_at[i], patched_old[i]);
    }
    npatched = 0;
}

void hw3_enable(int on) { atomic_store(&enabled, on); }

// copies up to n records into out, resets the ring; returns the number of records (the ring's write count if it
// overflowed: the caller sees > its capacity)
size_t hw3_drain(rec_t* out, size_t n) {
    size_t w = atomic_exchange(&widx, 0);
    size_t m = w < cap ? w : cap;
    if (m > n) {
        m = n;
    }
    memcpy(out, ring, m * sizeof(rec_t));
    return w;
}

// totals[K_N][2][2] = (count, ns) per kind, main / other; reset after
void hw3_totals(uint64_t* out) {
    for (int k = 0; k < K_N; k++) {
        for (int m = 0; m < 2; m++) {
            out[(k * 2 + m) * 2] = atomic_exchange(&tot_n[k][m], 0);
            out[(k * 2 + m) * 2 + 1] = atomic_exchange(&tot_ns[k][m], 0);
        }
    }
}

int hw3_smm(uint64_t* thisp, uint64_t* addr, int n) {
    int k = 0;
    for (int i = 0; i < NSMM && k < n; i++) {
        uint64_t s = atomic_load(&smm_this[i]);
        if (!s) {
            continue;
        }
        thisp[k] = s;
        addr[k] = smm_addr[i];
        k++;
    }
    return k;
}

int hw3_resolved(void) { return nresolved; }
