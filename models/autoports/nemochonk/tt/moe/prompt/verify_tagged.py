# SPDX-License-Identifier: Apache-2.0
"""Exercise every transaction completion order for a four-piece projection input."""

import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>

constexpr int noc_mode = 1, DM_DEDICATED_NOC = 1;
constexpr uint32_t dst = 0x40000, bytes = 6 * 2048;
struct State {
    uint32_t slot, issued[5], current, pending, cursor;
    bool done[5], reserved;
} s;
uint32_t order[] = {1, 2, 3, 4};

void cb_reserve_back(int cb, int count) {
    assert(cb == 27 && count == 96 && !s.reserved && s.cursor == 0);
    s.reserved = true;
}
uint32_t get_write_ptr(int cb) {
    assert(cb == 27 && s.reserved);
    return dst + s.cursor * 2048;
}
void noc_async_read_set_trid(uint32_t id) {
    assert(id <= 4);
    s.current = id;
}
uint64_t source(uint32_t lane) {
    assert(lane < 16);
    return (uint64_t(lane) << 32) + s.slot * bytes;
}
void noc_async_read_one_packet(uint64_t src, uint32_t target, uint32_t size) {
    assert(s.reserved && size == bytes && target >= dst && target + bytes <= dst + 96 * 2048);
    const auto lane = (target - dst) / bytes;
    assert(target == dst + lane * bytes && src == source(lane));
    const auto id = s.current;
    assert(id == 1 + lane / 4 && !s.done[id] && !(s.issued[id] & (1u << lane)));
    s.issued[id] |= 1u << lane;
}
void complete() {
    assert(s.pending < 4);
    const auto id = order[s.pending++];
    assert(s.issued[id] == (15u << (4 * (id - 1))));
    s.done[id] = true;
}
void noc_async_read_barrier_with_trid(uint32_t id) {
    assert(id >= 1 && id <= 4);
    while (!s.done[id]) complete();
}
void noc_async_read_barrier() {
    while (s.pending < 4) complete();
}
void cb_push_back(int cb, int count) {
    assert(cb == 27 && count == 24 && s.cursor < 96 && s.done[1 + s.cursor / 24]);
    s.cursor += count;
}
#include "tagged_input.hpp"

int main() {
    do {
        for (uint32_t worker = 0; worker < 40; ++worker) {
            for (uint32_t block = 0; block < 128; ++block) {
                s = State{};
                s.slot = block % 16;
                tagged_input::collect(worker < 16 ? worker : worker - 16, source);
                assert(s.cursor == 96 && s.pending == 4 && s.current == 0);
            }
        }
    } while (std::next_permutation(order, order + 4));
}
"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "verify"
        flags = [
            "-std=c++17",
            "-O1",
            "-Wall",
            "-Werror",
            "-fno-pie",
            "-no-pie",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
        ]
        subprocess.run(
            ["g++", *flags, "-I", str(HERE), "-x", "c++", "-", "-o", str(binary)],
            input=DRIVER,
            text=True,
            check=True,
            env=dict(os.environ, TMPDIR=tmp),
        )
        subprocess.run([binary], check=True)
        print("Tagged input passed all 24 completion orders on 40 workers and 128 blocks")
