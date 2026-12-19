# SPDX-License-Identifier: Apache-2.0
"""Run directly on the host, without importing the model or device packages."""

import os
import random
import subprocess
import tempfile
from pathlib import Path

from pipeline_cases import lane_order, preferred_lanes

HERE = Path(__file__).resolve().parent

# Give the real C++ implementation exactly the L1 region sizes from partition.py.
DRIVER = r"""
#include <cassert>
#include <cstdint>
#include <iostream>
#include "lane_reuse.hpp"
int main() {
    uint32_t count, lane, window;
    while (std::cin >> count >> lane >> window) {
#ifdef NEMO_PREFER_LANE
        volatile uint16_t lists[lane_plan::words * 3] = {};
        uint32_t marks[32], prior[512] = {};
        for (auto &m : marks) std::cin >> m;
        lane_plan::Affinity cursor;
        for (uint32_t j = 0, p = 0; j < count; ++j) {
            uint32_t expert;
            std::cin >> expert;
            auto off = cursor.take(prior[expert]);
            prior[expert] = off;
            lists[off] = expert;
            lists[off + 1] = j;
            while (p < 32 && marks[p] == j + 1) cursor.mark(lists, ++p);
        }
        cursor.mark(lists, 0);
        auto records = lists + lane * lane_plan::words;
        const uint32_t groups = assignment::size(lane, records[0]);
        assert(groups <= lane_reuse::slots);
        for (uint32_t j = 1; j <= groups; ++j) std::cout << records[j * 34 + 1] << ' ';
#else
        volatile uint16_t records[lane_plan::words];
        const uint32_t groups = assignment::size(lane, count);
        assert(groups <= lane_reuse::slots);
        records[0] = count;
        uint32_t v;
        for (uint32_t j = 1; j <= 32; ++j) {
            std::cin >> v;
            records[j] = v;
        }
        for (uint32_t j = 1; j <= groups; ++j) {
            std::cin >> v;
            records[j * 34] = v;
        }
#endif
        volatile uint32_t order[8192 / sizeof(uint32_t)];
        const uint32_t stored = records[0];
#ifndef NEMO_PREFER_LANE
        assert(stored == count);
#endif
        assert(std::cin.good());
        switch (window) {
            case 64: lane_reuse::plan<64>(lane, groups, records, order); break;
            case 96: lane_reuse::plan<96,DRAIN>(lane, groups, records, order); break;
            case 128: lane_reuse::plan<128>(lane, groups, records, order); break;
            default: assert(false);
        }
        assert(records[0] == stored);
        for (uint32_t j = 1; j <= 32; ++j) std::cout << records[j] << ' ';
        for (uint32_t j = 0; j < groups; ++j) std::cout << order[j] << ' ';
        std::cout << '\n';
    }
}
"""


def verify(cases, bias, skew=0, drain=0):
    requests, expected = [], []
    for groups, marks in cases:
        assert len(groups) <= 1776 and len(marks) == 32 and marks[-1] == len(groups)
        if skew:
            lanes = preferred_lanes(groups, skew)
            assert max(map(len, lanes)) - min(map(len, lanes)) <= skew
            assert sorted(sum(lanes, [])) == list(range(len(groups)))
        else:
            lanes = [[], [], []]
            for i in range(len(groups)):
                lanes[(i % (3 * bias + 1) if bias else i) % 3].append(i)
        for lane, indices in enumerate(lanes):
            experts = [groups[i] for i in indices]
            for window in (64, 96, 128):
                order, hits = lane_order(experts, window, drain if window == 96 else 0)
                assert sorted(order) == list(range(len(experts)))
                assert hits == sum(experts[i] == experts[j] for i, j in zip(order, order[2:]))
                # For each panel find the last iteration that writes any
                # required result, independent of the firmware's cursor.
                steps = range(len(indices)) if skew else indices
                thresholds = [
                    max((steps[j] + 1 for j, k in enumerate(order) if indices[k] < m), default=0) for m in marks
                ]
                requests.append([len(groups), lane, window, *marks, *(groups if skew else experts)])
                expected.append([*(indices if skew else []), *thresholds, *(34 * (j + 1) for j in order)])
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "verify"
        compiler = [
            "g++",
            "-std=c++17",
            "-O1",
            "-Wall",
            "-Werror",
            "-fno-pie",
            "-no-pie",
            "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-DMOE_PAIRS=0",
            f"-DDRAIN={drain}",
            "-DMOE_LANES=3",
            "-DMOE_BALANCE=0",
            "-DNEMO_LANE_PLAN=3",
            "-I",
            str(HERE),
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
        ]
        if bias:
            compiler.append(f"-DNEMO_LANE_BIAS={bias}")
        if skew:
            compiler.append(f"-DNEMO_PREFER_LANE={skew}")
        subprocess.run(compiler, input=DRIVER, text=True, check=True, env=dict(os.environ, TMPDIR=tmp))
        data = "".join(" ".join(map(str, r)) + "\n" for r in requests)
        result = subprocess.run([binary], input=data, text=True, stdout=subprocess.PIPE, check=True)
    output = result.stdout.splitlines()
    assert len(output) == len(expected)
    for row, want, args in zip(output, expected, requests):
        assert list(map(int, row.split())) == want, (bias, skew, args[:3])
    print(f"Bias {bias}, previous lane budget {skew} passed {len(output)} lane schedules", flush=True)


def synthetic():
    rng = random.Random(0)
    for count in (0, 40, 191, 192, 193, 194, 481, 1279, 1280, 1535, 1774, 1775, 1776):
        marks = sorted(rng.randint(min(count, 40), count) for _ in range(31)) + [count]
        for choices in (1, 7, 512):
            yield [rng.randrange(choices) for _ in range(count)], marks


if __name__ == "__main__":
    for bias in (0, *range(7, 17)):
        verify(synthetic(), bias)
    for drain in (4, 5, 6):
        verify(synthetic(), 0, 4, drain)
    for skew in (2, 4, 8):
        verify(synthetic(), 0, skew)
