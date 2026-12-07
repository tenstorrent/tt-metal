// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// HW.2 (DS41-527): an in-process native sampler for the probe (tests/perf/hw2_sampler.py builds and loads it).
// perf_event_open is closed on this box (perf_event_paranoid 4, no root), so a sampler thread sends a real-time
// signal to the threads it watches; the handler records the steady clock, the thread, the interrupted pc and the
// words of the 1.5 KB above the stack pointer that point into an executable mapping (a stack scan: callers, with
// some stale return addresses; symbolized offline). Every sched_every ticks it also reads /proc/self/task/<tid>/
// schedstat (on-CPU ns, runqueue-wait ns, timeslices) of every watched thread. Async-signal-safe: the handler only
// reads its own stack and writes a preallocated ring.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define NF 24
#define SCAN 192
#define MAXT 1024
#define MAXW 512

typedef struct {
    int64_t t;
    int32_t tid;
    int32_t n;
    uint32_t cpu;
    uint32_t pad;
    uint64_t aperf, mperf;  // (RDPRU: this CPU's actual / nominal-rate cycle counters, AMD)
    uint64_t pc[NF];
} samp_t;

typedef struct {
    int64_t t;
    int32_t idx;
    int32_t pad;
    uint64_t run, wait, slices;
} sch_t;

static samp_t* ring;
static size_t ring_cap;
static atomic_size_t ring_n;
static sch_t* sring;
static size_t sring_cap;
static atomic_size_t sring_n;
static uint64_t text_lo[MAXT], text_hi[MAXT];
static int ntext;
static int sig_no;
static pid_t pid_;
static pid_t main_tid;
static pid_t wtid[MAXW];
static int nw;
static int sfd[MAXW + 1];
static int nsfd;
static atomic_int enabled;
static atomic_int stop_;
static long period_ns;
static int wk_every, sch_every;
static pthread_t th;

static int in_text(uint64_t a) {
    int lo = 0, hi = ntext - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (a < text_lo[m]) {
            hi = m - 1;
        } else if (a >= text_hi[m]) {
            lo = m + 1;
        } else {
            return 1;
        }
    }
    return 0;
}

static inline uint64_t rdpru(uint32_t c) {
    uint32_t lo, hi;
    __asm__ volatile(".byte 0x0f,0x01,0xfd" : "=a"(lo), "=d"(hi) : "c"(c));
    return ((uint64_t)hi << 32) | lo;
}

static int use_rdpru;

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void handler(int s, siginfo_t* si, void* uc_) {
    (void)s;
    (void)si;
    int saved = errno;
    ucontext_t* uc = (ucontext_t*)uc_;
    size_t i = atomic_fetch_add(&ring_n, 1);
    if (i < ring_cap) {
        samp_t* p = &ring[i];
        p->t = now_ns();
        p->tid = (int32_t)syscall(SYS_gettid);
        if (use_rdpru) {
            uint64_t aux;
            __asm__ volatile("rdpid %0" : "=r"(aux));
            p->cpu = (uint32_t)aux;
            p->mperf = rdpru(0);
            p->aperf = rdpru(1);
        }
        uint64_t rip = (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
        const uint64_t* sp = (const uint64_t*)uc->uc_mcontext.gregs[REG_RSP];
        int n = 0;
        p->pc[n++] = rip;
        for (int k = 0; k < SCAN && n < NF; k++) {
            uint64_t v = sp[k];
            if (in_text(v)) {
                p->pc[n++] = v;
            }
        }
        p->n = n;
    }
    errno = saved;
}

static void read_sched(int64_t t) {
    char buf[128];
    for (int k = 0; k < nsfd; k++) {
        if (sfd[k] < 0) {
            continue;
        }
        ssize_t r = pread(sfd[k], buf, sizeof(buf) - 1, 0);
        if (r <= 0) {
            continue;
        }
        buf[r] = 0;
        size_t i = atomic_fetch_add(&sring_n, 1);
        if (i >= sring_cap) {
            return;
        }
        sch_t* q = &sring[i];
        q->t = t;
        q->idx = k;
        char* e;
        q->run = strtoull(buf, &e, 10);
        q->wait = strtoull(e, &e, 10);
        q->slices = strtoull(e, &e, 10);
    }
}

static void* loop(void* arg) {
    (void)arg;
    sigset_t m;
    sigemptyset(&m);
    sigaddset(&m, sig_no);
    pthread_sigmask(SIG_BLOCK, &m, NULL);
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    long tick = 0;
    int wi = 0;
    while (!atomic_load(&stop_)) {
        next.tv_nsec += period_ns;
        while (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec++;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        if (!atomic_load(&enabled)) {
            clock_gettime(CLOCK_MONOTONIC, &next);
            continue;
        }
        tick++;
        if (main_tid > 0) {
            syscall(SYS_tgkill, pid_, main_tid, sig_no);
        }
        for (int k = 0; k < wk_every && nw > 0; k++) {  // (wk_every: watched threads signalled a tick)
            syscall(SYS_tgkill, pid_, wtid[wi], sig_no);
            wi = (wi + 1) % nw;
        }
        if (sch_every > 0 && tick % sch_every == 0) {
            read_sched(now_ns());
        }
    }
    return NULL;
}

static void load_text(void) {
    FILE* f = fopen("/proc/self/maps", "r");
    char line[1024];
    ntext = 0;
    while (f && fgets(line, sizeof(line), f) && ntext < MAXT) {
        unsigned long lo, hi;
        char perm[8];
        if (sscanf(line, "%lx-%lx %7s", &lo, &hi, perm) == 3 && perm[2] == 'x') {
            text_lo[ntext] = lo;
            text_hi[ntext] = hi;
            ntext++;
        }
    }
    if (f) {
        fclose(f);
    }
}

// main: the thread signalled every tick; w[0..nwk): threads signalled wk_ev a tick (round robin);
// s[0..ns): threads whose schedstat is read every sch_every ticks.
int hw2_init(
    int main,
    const int* w,
    int nwk,
    const int* s,
    int ns,
    long period_us,
    int wk_ev,
    int sch_ev,
    long cap,
    long scap,
    int rdpru_on) {
    use_rdpru = rdpru_on;
    pid_ = getpid();
    main_tid = main;
    nw = nwk > MAXW ? MAXW : nwk;
    for (int k = 0; k < nw; k++) {
        wtid[k] = w[k];
    }
    nsfd = ns > MAXW ? MAXW : ns;
    for (int k = 0; k < nsfd; k++) {
        char p[64];
        snprintf(p, sizeof(p), "/proc/self/task/%d/schedstat", s[k]);
        sfd[k] = open(p, O_RDONLY);
    }
    period_ns = period_us * 1000L;
    wk_every = wk_ev;
    sch_every = sch_ev;
    ring_cap = (size_t)cap;
    sring_cap = (size_t)scap;
    ring = (samp_t*)calloc(ring_cap, sizeof(samp_t));
    sring = (sch_t*)calloc(sring_cap, sizeof(sch_t));
    if (!ring || !sring) {
        return -1;
    }
    load_text();
    sig_no = SIGRTMIN + 7;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(sig_no, &sa, NULL) != 0) {
        return -2;
    }
    atomic_store(&stop_, 0);
    atomic_store(&enabled, 0);
    return pthread_create(&th, NULL, loop, NULL);
}

void hw2_reload_text(void) { load_text(); }

void hw2_enable(int on) {
    if (on) {
        atomic_store(&ring_n, 0);
        atomic_store(&sring_n, 0);
    }
    atomic_store(&enabled, on);
}

long hw2_count(void) {
    size_t n = atomic_load(&ring_n);
    return (long)(n < ring_cap ? n : ring_cap);
}

long hw2_scount(void) {
    size_t n = atomic_load(&sring_n);
    return (long)(n < sring_cap ? n : sring_cap);
}

void* hw2_ring(void) { return ring; }
void* hw2_sring(void) { return sring; }
long hw2_samp_size(void) { return (long)sizeof(samp_t); }
long hw2_sch_size(void) { return (long)sizeof(sch_t); }

void hw2_stop(void) {
    atomic_store(&enabled, 0);
    atomic_store(&stop_, 1);
    pthread_join(th, NULL);
    for (int k = 0; k < nsfd; k++) {
        if (sfd[k] >= 0) {
            close(sfd[k]);
        }
    }
    signal(sig_no, SIG_IGN);
}
