# SPDX-License-Identifier: Apache-2.0
"""Check independent weight credits and packet addresses without the device package."""

import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = r"""
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

constexpr int noc_mode = 1, DM_DEDICATED_NOC = 1, noc_index = 0;
constexpr int NOC_CLEAR_OUTSTANDING_REQ_MASK = 0xffff;
constexpr uint32_t slot[] = {0, 128, 96}, tile[] = {0, 576, 320};
constexpr uint32_t base[] = {0, 0x10000, 0x40000};
constexpr uint64_t start = 1ull << 36;
uint64_t expert(uint32_t id) { return start + id * 96 * 896; }
struct State {
    struct Packet { uint32_t plane, group, first, count; };
    std::vector<Packet> queue[3];
    std::vector<uint32_t> ids;
    uint32_t submitted[3]{}, issued[3]{}, used[3]{}, live[3][2]{};
    bool reserved[3]{};
    uint32_t tag = 0, next = 1;

    // Starve the consumer until a credit is required. At that point
    // it must be able to consume in high, low, high, low order.
    void pop() {
        auto g = used[next]++;
        assert(g < submitted[next]);
        assert(live[next][g % 2] == ids[g] + 1);
        next = 3 - next;
    }
} s;
void reset_noc_trid_barrier_counter(int, int) { assert(!s.tag); }
void noc_async_read_set_trid(uint32_t tag) { s.tag = tag; }
void cb_reserve_back(uint32_t p, uint32_t n) {
    assert(slot[p] == n && !s.reserved[p]);
    while (s.submitted[p] == s.used[p] + 2) s.pop();
    s.reserved[p] = true;
}
uint32_t get_write_ptr(uint32_t p) {
    assert(s.reserved[p]);
    return base[p] + (s.submitted[p] % 2) * slot[p] * tile[p];
}
void noc_async_read_one_packet(uint64_t src, uint32_t dst, uint32_t len) {
    auto p = dst >= base[2] ? 2u : 1u;
    auto g = s.submitted[p];
    assert(s.tag == ((NEMO_PLANE_ISSUE & 2) ? p : 0));
    assert(dst == get_write_ptr(p) + s.issued[p] * tile[p]);
    assert(src == expert(s.ids[g]) + (p == 2 ? 96 * 576 : 0) + s.issued[p] * tile[p]);
    assert(len <= 16384 && len % tile[p] == 0);
    s.queue[s.tag].push_back({p, g, s.issued[p], len / tile[p]});
    s.issued[p] += len / tile[p];
    assert(s.issued[p] <= 96);
}
void noc_async_read_barrier_with_trid(uint32_t tag) {
    for (auto pkt : s.queue[tag]) {
        assert(pkt.group == s.submitted[pkt.plane] && s.reserved[pkt.plane]);
        assert(pkt.first + pkt.count <= 96);
        s.live[pkt.plane][pkt.group % 2] = s.ids[pkt.group] + 1;
    }
    s.queue[tag].clear();
}
void noc_async_read_barrier() {
    for (uint32_t tag = 0; tag <= 2; ++tag) noc_async_read_barrier_with_trid(tag);
}
void cb_push_back(uint32_t p, uint32_t n) {
    assert(slot[p] == n && s.reserved[p]);
    for (auto& q : s.queue) for (auto pkt : q) assert(pkt.plane != p);
    auto g = s.submitted[p]++;
    bool hit = g >= 2 && s.ids[g] == s.ids[g - 2];
    assert(s.issued[p] == (hit ? 0u : 96u));
    assert(s.live[p][g % 2] == s.ids[g] + 1);
    s.issued[p] = 0;
    s.reserved[p] = false;
}
struct Stalls { void charge(int) {} };
#include "plane_dma.hpp"

int main() {
    std::mt19937 rng(3);
    Stalls waits;
    for (uint32_t n = 0; n <= 592; ++n) {
        for (auto period : {1, 2, 5, 512}) {
            s = State{};
            plane_dma::start();
            for (uint32_t g = 0; g < n; ++g) {
                auto id = rng() % period;
                s.ids.push_back(id);
                bool fetch = g < 2 || s.ids[g - 2] != id;
                plane_dma::submit(g, expert(id), fetch, waits);
                if (period == 5 && s.submitted[s.next] > s.used[s.next]) s.pop();
            }
            plane_dma::finish(n, waits);
            assert(s.tag == 0 && s.submitted[1] == n && s.submitted[2] == n);
            while (s.used[2] < n) s.pop();
            assert(s.used[1] == n);
        }
    }
}
"""


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "verify"
        for mode in (1, 2, 3):
            flags = [
                "-std=c++17",
                "-O1",
                "-Wall",
                "-Werror",
                "-fno-pie",
                "-no-pie",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-DMOE_PACKET_TILES=4",
                f"-DNEMO_PLANE_ISSUE={mode}",
            ]
            subprocess.run(
                ["g++", *flags, "-I", str(HERE), "-x", "c++", "-", "-o", str(binary)],
                input=DRIVER,
                text=True,
                check=True,
                env=dict(os.environ, TMPDIR=tmp),
            )
            subprocess.run([binary], check=True)
            print(f"Split plane mode {mode} passed all lengths and reuse patterns", flush=True)


if __name__ == "__main__":
    verify()
