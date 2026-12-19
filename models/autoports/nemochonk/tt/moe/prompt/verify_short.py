# SPDX-License-Identifier: Apache-2.0
"""Host checks for T128 projection aliases, dual weight queues and TP arrivals."""

import os
import subprocess
import tempfile
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
DRIVER = r"""
#include <cassert>
#include <cstdint>
#include <vector>
#include "sum_panels.hpp"

constexpr int noc_mode = 1, DM_DEDICATED_NOC = 1, noc_index = 0;
constexpr int NOC_CLEAR_OUTSTANDING_REQ_MASK = 0xffff;
constexpr uint32_t depth = NEMO_SHORT_ROUTE >= 3 ? NEMO_SHORT_ROUTE : 3;
constexpr uint32_t tile[] = {0, 576, 320}, base[] = {0, 0x10000, depth == 3 ? 0x40000u : 0x80000u};
static_assert(depth <= 5 && base[1] + depth * 96 * tile[1] <= base[2]);
static_assert(288 * 576 == 81 * 2048 && 288 * 320 == 45 * 2048);
constexpr unsigned panels = 128 / sum_panels::rows;
static_assert((panels == 4 || panels == 8) && sum_panels::stamp(panels - 1) == 11);
static_assert(sum_panels::mark(128) + panels <= 48 && sum_panels::credit(panels - 1) == 0);
uint64_t expert(uint32_t g) { return (1ull << 36) + (317 * g % 512) * 96 * 896; }

struct State {
    uint32_t used[3]{}, pushed[3]{}, reserved[3]{}, live[3][depth]{}, issued[3][depth]{};
    uint32_t tag = 0, next = 1;
    struct Packet { uint32_t cb, group, offset; };
    std::vector<Packet> pending[5];
    void pop() {
        const auto g = used[next]++;
        assert(g < pushed[next] && live[next][g % depth] == g + 1);
        live[next][g % depth] = 0;
        next = 3 - next;
    }
} s;

void reset_noc_trid_barrier_counter(int, int) { assert(!s.tag); }
void noc_async_read_set_trid(uint32_t tag) { assert(tag <= 4); s.tag = tag; }
void cb_reserve_back(uint32_t cb, uint32_t n) {
    assert(n == 96 * (s.reserved[cb] + 1) && n <= 192);
    while (s.pushed[cb] - s.used[cb] + n / 96 > depth) s.pop();
    s.reserved[cb]++;
}
uint32_t get_write_ptr(uint32_t cb) {
    assert(s.reserved[cb]);
    return base[cb] + (s.pushed[cb] % depth) * 96 * tile[cb];
}
void noc_async_read_one_packet(uint64_t src, uint32_t dst, uint32_t bytes) {
    auto cb = dst >= base[2] ? 2u : 1u;
    assert(s.reserved[cb]);
    auto g = s.pushed[cb] + s.reserved[cb] - 1;
    auto &off = s.issued[cb][g % depth];
    assert(off < 96 && bytes == 8 * tile[cb] && !s.live[cb][g % depth]);
    assert(s.tag == cb + (NEMO_COMPACT_DMA == 2 ? 2 * (g % 2) : 0));
    assert(src == expert(g) + (cb == 2 ? 96 * 576 : 0) + off * tile[cb]);
    assert(dst == base[cb] + (96 * (g % depth) + off) * tile[cb]);
    s.pending[s.tag].push_back({cb, g, off});
    off += 8;
}
void noc_async_read_barrier_with_trid(uint32_t tag) {
    auto &q = s.pending[tag];
    while (!q.empty()) {
        const auto pkt = q.back();
        q.pop_back();
        assert(s.reserved[pkt.cb] && pkt.group == s.pushed[pkt.cb]);
        if (!pkt.offset) s.live[pkt.cb][pkt.group % depth] = pkt.group + 1;
    }
}
void noc_async_read_barrier() {
    for (uint32_t tag = 1; tag <= 4; ++tag) noc_async_read_barrier_with_trid(tag);
}
void cb_push_back(uint32_t cb, uint32_t n) {
    const auto g = s.pushed[cb]++;
    assert(n == 96 && s.reserved[cb] && s.live[cb][g % depth] == g + 1);
    assert(s.issued[cb][g % depth] == 96);
    for (auto& q : s.pending) for (auto pkt : q) assert(pkt.cb != cb || pkt.group != g);
    s.issued[cb][g % depth] = 0;
    --s.reserved[cb];
}
struct Waits { void charge(int) {} };
#include "plane_dma.hpp"

#if NEMO_QUARTER_SUM == 3
#define NEMO_SHORT_LIST 2
#define MOE_PAIRS 0
#define MOE_BALANCE 0
#define MOE_LANES 3
#include "lane_plan.hpp"
#include "assignment.hpp"
void check_lists() {
    using namespace lane_plan;
    static_assert(marks == 1 + rows / sum_panels::rows && capacity == 536);
    for (uint32_t n = 0; n <= capacity; ++n) {
        std::vector<uint16_t> list(lanes * words, 0xffff);
        Cursor cursor;
        for (uint32_t g = 0; g < n; ++g) {
            const auto offset = cursor.take();
            assert(offset == g % lanes * words + (g / lanes + 1) * stride);
            list[offset] = g;
#if NEMO_SHORT_ROUTE >= 3
            list[offset + 1] = 1 + g % 32;
#endif
        }
#if NEMO_SHORT_ROUTE >= 3
        const auto early = n < 10 ? n : 10 + (n - 10) % 31;
        save_prefix(list.data(), early);
#endif
        list[0] = n;
        for (uint32_t p = 1; p < marks; ++p) list[p] = n * p / (marks - 1);
        replicate_header(list.data());
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const auto base = lane * words;
#if NEMO_SHORT_ROUTE >= 3
            const auto used = list[base + preview];
            assert(used == std::min(depth, assignment::size(lane, early)));
            for (uint32_t j = 0; j < used; ++j) {
                assert(list[base + preview + 1 + j] == lane + lanes * j);
                assert(list[base + preview + 1 + j] == list[base + (j + header) * stride]);
            }
            const auto local = assignment::size(lane, n);
            for (uint32_t g = 0; g < local; g += 16) {
                const auto mask = dot_mask(list.data() + base, g, local);
                assert(mask < 65536);
                for (uint32_t j = 0; j < 16; ++j) {
                    const bool active = g + j < local && ((g + j) * lanes + lane) % 32 < 16;
                    assert(bool(mask & (1u << j)) == active);
                }
            }
            for (uint32_t g = 0; g < local; g += 8) {
                const auto mask = pack_mask(list.data() + base, g, local);
                assert(mask < 65536);
                for (uint32_t j = 0; j < 8 && j + g < local; ++j) {
                    const auto rows = 1 + ((g + j) * lanes + lane) % 32;
                    const auto active = 32u >> ((mask >> (2 * j)) & 3);
                    assert(active >= rows && active >= (NEMO_ACTIVE_ROWS == 1 ? 16u : 4u));
                    assert(active / 2 < rows || active == (NEMO_ACTIVE_ROWS == 1 ? 16u : 4u));
                }
            }
#endif
            const auto count = assignment::size(lane, n);
            const auto bytes = bytes_for(count);
            assert(bytes % 64 == 0 && bytes <= 2 * words && bytes >= 2 * (1 + count) * stride);
            for (uint32_t p = 0; p < marks; ++p) {
                const auto mark = list[base + p];
                assert(mark == list[p]);
                const auto done = assignment::size(lane, mark);
                assert(done <= count && assignment::index(lane, done) >= mark);
                if (done) assert(assignment::index(lane, done - 1) < mark);
            }
            for (uint32_t g = 0; g < count; ++g) {
                assert(list[base + (g + 1) * stride] == assignment::index(lane, g));
            }
        }
    }
}
#endif

int main() {
#if NEMO_QUARTER_SUM == 3
    check_lists();
#endif
    Waits waits;
    for (uint32_t n = 0; n <= 179; ++n) {
        for (uint32_t eager = 0; eager <= 2; ++eager) {
            s = {};
            plane_dma::start();
            for (uint32_t g = 0; g < n; ++g) {
                plane_dma::submit(g, expert(g), true, waits);
#if NEMO_SHORT_ROUTE >= 3
                if (g < depth) {
                    // No consumer may be required during the early prefix.
                    assert(!s.used[1] && !s.used[2] && s.pushed[1] == g + 1 && s.pushed[2] == g);
                    continue;
                }
#endif
                for (uint32_t i = 0; i < eager && s.pushed[s.next] > s.used[s.next]; ++i) s.pop();
            }
            plane_dma::finish(n, waits);
            assert(!s.tag && !s.reserved[1] && !s.reserved[2] && s.pushed[1] == n && s.pushed[2] == n);
            while (s.used[2] < n) s.pop();
            assert(s.used[1] == n);
        }
    }
}
"""


def dma():
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "verify")
        for mode, route, act in ((1, 0, 0), (2, 0, 0), (1, 3, 1), (1, 4, 2), (1, 5, 2)):
            flags = [
                "-std=c++17",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-pie",
                "-no-pie",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-DMOE_PACKET_TILES=4",
                "-DNEMO_PLANE_ISSUE=2",
                f"-DNEMO_QUARTER_SUM={3 if route else mode + 1}",
                f"-DNEMO_SHORT_ROUTE={route}",
                *([f"-DNEMO_ACTIVE_ROWS={act}", f"-DNEMO_DOT_ROWS={act}"] if act else []),
                f"-DNEMO_COMPACT_DMA={mode}",
            ]
            subprocess.run(
                ["g++", *flags, "-I", str(HERE), "-x", "c++", "-", "-o", binary],
                input=DRIVER,
                text=True,
                check=True,
                env=dict(os.environ, TMPDIR=tmp),
            )
            subprocess.run([binary], check=True)


def panels(seed):
    rng = Random(seed)
    counts = [0] * 512
    records = []
    latest = {}
    for row in range(128):
        for expert in rng.sample(range((10, 32, 128, 512)[seed % 4]), 10):
            if not counts[expert] % 32:
                records.append([])
                latest[expert] = records[-1]
            latest[expert].append(row)
            counts[expert] += 1
    for end in range(16, 129, 16):
        mark = sum(group[0] < end for group in records)
        assert sum(row < end for group in records[:mark] for row in group) == 10 * end
        assert all(len(group) <= 32 for group in records)
    # Four independent arrival counters per helper. A local row gives
    # one completion and every other rank sends two packets for it.
    for window in (32, 64):
        events = [(r, rank, pkt) for r in range(128) for rank in range(4) for pkt in range(1 if rank == 0 else 2)]
        rng.shuffle(events)
        seen, slots = set(), {}
        for row, rank, pkt in events:
            helper = row % 16
            offset = row // 16 * 32768 + rank * 8192 + pkt * 4096
            for at in range(offset, offset + (4096 if rank else 8192), 4096):
                assert at < 262144 and (helper, at) not in seen
                seen.add((helper, at))
            key = helper, row // window
            slots[key] = slots.get(key, 0) + 1
        assert len(seen) == 16 * 64
        assert slots == {(lane, p): window // 16 * 7 for lane in range(16) for p in range(128 // window)}


def fences():
    # The two full 56-way waves and the 16 helpers share one word.
    for a in range(57):
        for b in range(57):
            for c in range(17):
                seen = (a << 24) + (b << 16) + (c << 8)
                assert (seen >= 56 * 0x01000000) == (a == 56)
                assert (seen >= 56 * 0x01010000) == (a == b == 56)
                assert (seen >= 56 * 0x01010100 - (40 << 8)) == (a == b == 56 and c == 16)
    # W2 -> weighted sum uses four bytes. The eight sum workers
    # release each pull through one of eight independent nibbles.
    for fields, bits, senders in ((4, 8, 24), (8, 4, 8)):
        step = [1 << (bits * i) for i in reversed(range(fields))]
        for last in range(fields):
            threshold = senders * sum(step[: last + 1])
            for late in range(last + 1):
                assert senders * sum(step) - step[late] < threshold
        assert senders * sum(step) < 2**32


if __name__ == "__main__":
    fences()
    dma()
    for seed in range(64):
        panels(seed)
    print("Three-, four- and five-slot queues passed all lengths 0–179 and 64 routing and arrival schedules")
