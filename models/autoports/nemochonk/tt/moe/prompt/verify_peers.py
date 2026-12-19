# SPDX-License-Identifier: Apache-2.0
"""Exercise the T4096 activation routes and group boundaries on a CPU."""

import os
import random
import subprocess
import tempfile
from collections import Counter, namedtuple
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
DRIVER = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#define tt_l1_ptr
constexpr unsigned get_compile_time_arg_val(unsigned i) { return i == 0 ? K : (i == 1 ? 1776 : 4096); }
constexpr unsigned noc_mode=0, DM_DEDICATED_NOC=0, MEM_L1_BASE=0, MEM_L1_SIZE=1536*1024;
constexpr unsigned MOE_AHEAD=8, MOE_LANES=3, MOE_GROUP=32, MOE_PAYLOAD=1, NEMO_LANE_REUSE=96;
constexpr unsigned NEMO_LANE_PLAN=3, NEMO_PREFER_LANE=4, MOE_ASSEMBLE_UP=0, MOE_PAIRS=0;
constexpr unsigned MOE_LATENT_PUSH=0, MOE_DEFER_SCATTER=0, NEMO_TIMING_MASK=0;
alignas(64) uint32_t plans[2048];
unsigned actor, orders[2], group, mask, seen, granted, tag, pending[2];
unsigned get_write_ptr(unsigned cb) {
    if (cb == 31) return reinterpret_cast<uintptr_t>(plans);
    if (cb == 24) return 0x10000;
    assert(cb == 0);
    return 0x110000 + (group & 1) * K * 2048;
}
void cb_reserve_back(unsigned cb, unsigned n) { assert(!actor && cb == 0 && n == K); }
uint64_t get_noc_addr(unsigned x,unsigned y,unsigned ptr) {
    return (uint64_t(x) << 48) | (uint64_t(y) << 32) | ptr;
}
template<class T> T get_arg_val(unsigned i) {
    assert(!actor);
    if (i == 34) return orders[1];
    assert(4 <= i && i < 12);
    return (i << 16) | (13-i);
}
void noc_semaphore_wait_min(volatile unsigned* addr, unsigned target) {
    auto p = uintptr_t(addr);
    if (0x10000 <= p && p < 0x10080) {
        assert(!granted && target == group + 1 && p % 16 == 0);
        granted = 1u << ((p-0x10000)/16);
    } else {
        assert(*addr >= target);
    }
}
void noc_semaphore_set(volatile unsigned* addr, unsigned n) { *addr=n; }
void noc_async_read_set_trid(unsigned n) { assert(n <= 1); tag=n; }
void noc_async_read_barrier_with_trid(unsigned n) {
    assert(actor && n == tag && n == 1 && pending[1] == mask);
    pending[1]=0;
}
void noc_async_read_one_packet(uint64_t src,unsigned dst,unsigned bytes) {
    assert(granted && !(seen & granted));
    unsigned c=__builtin_ctz(granted);
    assert(bool(mask & granted) == bool(actor));
    assert(bytes == K * 256 && tag == (actor && NEMO_PEER_READS == 2));
    assert(src == get_noc_addr(4+c,9-c,0x70000 + (group % (196608/bytes))*bytes));
    assert(dst == get_write_ptr(0) + c*bytes);
    pending[actor] |= granted;
    seen |= granted;
    granted = 0;
}
struct Stalls { void charge(unsigned) {} };
#include "peer_reads.hpp"
#include "group_batch.hpp"

int main() {
    Stalls waits;
    for (mask=0;mask<256;++mask) {
        orders[0]=orders[1]=1;
        for (unsigned c=8;c--;) {
            auto& v=orders[(mask>>c)&1];
            v=v*8+c;
        }
        std::fill(plans,plans+2048,0xcdcdcdcd);
        actor=0;
        peer_reads::init(0x70000);
        for (group=0;group<592;++group) {
            seen=0;
            peer_reads::reserve(group);
            for (unsigned step=0;step<2;++step) {
                actor=(group+step)&1;
                if (!actor) {
                    peer_reads::issue<false>(orders[0],group,0x70000,get_write_ptr(0));
                    assert(pending[0]==(255u ^ mask));
                    pending[0]=0;
                } else if (mask) {
                    peer_reads::assist(peer_reads::assigned(),group,waits);
                    if (!peer_reads::tagged) {
                        assert(pending[1]==mask);
                        pending[1]=0;
                        noc_semaphore_set(peer_reads::complete(),group+1);
                    }
                }
            }
            actor=0;
            if (mask) noc_semaphore_wait_min(peer_reads::complete(),group+1);
            assert(seen==255 && !tag && !granted && !pending[0] && !pending[1]);
        }
        for (unsigned i=0;i<2016;++i) assert(plans[i]==0xcdcdcdcd);
    }
    for (unsigned n=0;n<=592;++n) {
        unsigned ready=std::min(n,8u), produced=0;
        for (unsigned g=0;g<n;++g) {
            // The slowest legal W1 delays a notification through three
            // following groups, then gathers one extra input before retiring.
            unsigned last=std::min(n,4*(g/4+1));
            assert(ready>=std::min(n,last+1));
            produced+=group_batch::take(g,n);
            assert(produced<=g+1 && g+1-produced<NEMO_GROUP_BATCH);
            ready+=group_batch::take(g+8,n);
            unsigned loaded=std::min(g+9,n);
            assert(ready<=loaded && loaded-ready<NEMO_GROUP_BATCH);
        }
        assert(ready==n && produced==n);
    }
}
"""


def decode(word):
    banks = []
    while word > 1:
        banks.append(word & 7)
        word >>= 3
    assert word == 1
    return banks


def routes():
    order = run_path(str(HERE / "pipeline_cases.py"))["peer_orders"]
    core = namedtuple("Core", "x y")
    grid = [core(x, y) for x in range(11) for y in range(10)]
    rng = random.Random(17)
    for _ in range(64):
        coords = rng.sample(grid, 48)
        for cap in (2, 3, 4):
            for guard in (False, True):
                sends = Counter()
                for i, pair in enumerate(order(coords[:24], coords[24:], cap, guard)):
                    left, right = map(decode, pair)
                    assert len(left) <= cap and sorted(left + right) == list(range(8))
                    for c in left:
                        sends[3 * c + i % 3] += 1
                assert max(sends.values(), default=0) <= cap + 1


def verify():
    routes()
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "verify"
        for width in (24, 32):
            for fence in (1, 2):
                command = [
                    "g++",
                    "-std=c++17",
                    "-O1",
                    "-Wall",
                    "-Werror",
                    "-fno-pie",
                    "-no-pie",
                    "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all",
                    f"-DK={width}",
                    f"-DNEMO_PEER_READS={fence}",
                    f"-DNEMO_GROUP_BATCH={2 * fence}",
                    "-I",
                    str(HERE),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(binary),
                ]
                subprocess.run(command, env=dict(os.environ, TMPDIR=tmp), input=DRIVER, text=True, check=True)
                subprocess.run([binary], check=True)
    print("Both peer readers passed 256 stripe sets, 592 reservations and 593 batch lengths")


if __name__ == "__main__":
    verify()
