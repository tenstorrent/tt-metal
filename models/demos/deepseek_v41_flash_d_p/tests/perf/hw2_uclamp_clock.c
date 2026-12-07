// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// HW.2 (DS41-535), host only: the clock a thread gets right after a sleep, with and without uclamp_min (schedutil).
//   gcc -O1 -o /tmp/hw2_uclamp_clock hw2_uclamp_clock.c && /tmp/hw2_uclamp_clock <uclamp_min 0|1024> <sleep ms>
// APERF / MPERF by RDPRU (AMD); MPERF runs at the P0 rate (3.245 GHz on the EPYC 9354P).
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
struct attr {
    uint32_t size, policy;
    uint64_t flags;
    int32_t nice;
    uint32_t prio;
    uint64_t rt, dl, per;
    uint32_t umin, umax;
};
static inline uint64_t rdpru(uint32_t c) {
    uint32_t lo, hi;
    __asm__ volatile(".byte 0x0f,0x01,0xfd" : "=a"(lo), "=d"(hi) : "c"(c));
    return ((uint64_t)hi << 32) | lo;
}
static double now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
int main(int argc, char** argv) {
    int umin = atoi(argv[1]);
    int sleep_ms = atoi(argv[2]);
    struct attr a = {0};
    a.size = sizeof(a);
    a.flags = 0x08 | 0x10 | 0x20;
    a.umin = umin;
    if (syscall(314, 0, &a, 0)) {
        perror("setattr");
    }
    double f1 = 0, f5 = 0;
    int n = 40;
    for (int r = 0; r < n; r++) {
        struct timespec ts = {0, sleep_ms * 1000000L};
        nanosleep(&ts, NULL);
        uint64_t m0 = rdpru(0), a0 = rdpru(1);
        double t0 = now();
        volatile double x = 0;
        while (now() - t0 < 0.001) {
            x += 1;
        }
        uint64_t m1 = rdpru(0), a1 = rdpru(1);
        while (now() - t0 < 0.005) {
            x += 1;
        }
        uint64_t m2 = rdpru(0), a2 = rdpru(1);
        f1 += (double)(a1 - a0) / (m1 - m0) * 3.245;
        f5 += (double)(a2 - a1) / (m2 - m1) * 3.245;
    }
    printf("uclamp_min %4d sleep %d ms: first 1 ms %.2f GHz, next 4 ms %.2f GHz\n", umin, sleep_ms, f1 / n, f5 / n);
}
