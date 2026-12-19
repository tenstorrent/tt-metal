# SPDX-License-Identifier: Apache-2.0
"""Check split expansion assignments and counters, including a slow helper or producer."""

import subprocess
import tempfile
from pathlib import Path
from random import Random

DRIVER = r"""
#include <cstdint>
#include <cstdio>
#include "shared_width.hpp"

int main() {
    static_assert(owns_projection(2));
    static_assert(owns_projection(1) == (NEMO_SPLIT_SHARED == 2));
    static_assert(owns_projection(0) == (NEMO_SPLIT_SHARED == 1));
    static_assert(expansion_input == (NEMO_SPLIT_SHARED == 1 ? 25 : 31));
    static_assert(expansion_pages == (NEMO_SPLIT_SHARED == 1 ? 32 : 24));
    for (uint32_t row = 0; row < 4096; row += 32) {
        printf("%d %u\n", expansion::owns_block(row), expansion::producers(row));
    }
}
"""


def plan(split):
    blocks = []
    credits = []
    for side in (1, 2):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            flags = ("-std=c++17", "-Wall", "-Wextra", "-Werror", "-DNEMO_PAIRED_SHARED=1")
            config = (f"-DNEMO_SPLIT_SHARED={side}", f"-DNEMO_SPLIT_EXPAND={split}")
            cmd = ["g++", *flags, *config, "-I", str(Path(__file__).parent), "-x", "c++", "-", "-o", str(binary)]
            subprocess.run(cmd, input=DRIVER, text=True, check=True)
            pairs = subprocess.check_output([binary], text=True).splitlines()
        owned, counts = zip(*(map(int, line.split()) for line in pairs))
        assert len(owned) == 128
        assert not credits or counts == credits
        credits = counts
        blocks.append([i for i, x in enumerate(owned) if x])
    assert sorted(blocks[0] + blocks[1]) == list(range(128))
    assert blocks[1] == list(range(split // 32 + 1, 128, 2))
    return blocks, credits


def check(split, prefix, blocks, credits, slow, short=False):
    # Each helper publishes eight normalized pages, then consumes two
    # expanded halves. A faster producer must never start its next
    # generation while a helper is still reading either half.
    rng = Random(slow)
    actors = list(range(48))
    steps = [0] * 48
    published = [0] * 16
    ready = [0, 0]
    returned = [0, 0]
    stripes = {}
    while min(steps[:16]) < 320:
        rng.shuffle(actors)
        progress = False
        for actor in actors:
            for _ in range(1 if actor == slow else rng.randint(1, 8)):
                if actor < 16:
                    p, step = divmod(steps[actor], 10)
                    if p == 32:
                        break
                    if step < 8:
                        published[actor] += 1
                        if step == 3:
                            ready[0] += 1
                        if step == 7:
                            ready[1] += 1
                    else:
                        half = step - 8
                        target = 16 * (p + 1) if short else credits[p * 4 + half * 2]
                        if returned[half] < target:
                            break
                        assert returned[half] == target, "short count"
                        for block in range(half * 2, half * 2 + 2):
                            for lane in range(16):
                                assert stripes.get((block, lane)) == p, "incomplete half"
                else:
                    team, lane = divmod(actor - 16, 16)
                    if steps[actor] == len(blocks[team]):
                        break
                    group = blocks[team][steps[actor]]
                    p, block = divmod(group, 4)
                    half = block // 2
                    if ready[half if prefix else 1] < 16 * (p + 1):
                        break
                    assert min(published) >= 2 * group + 2 and max(published) <= 8 * (p + 1)
                    assert stripes.get((block, lane), -1) == p - 1
                    stripes[block, lane] = p
                    if group * 32 >= split or block % 2:
                        returned[half] += 1
                steps[actor] += 1
                progress = True
        assert progress
    assert steps == [320] * 16 + [len(blocks[0])] * 16 + [len(blocks[1])] * 16
    assert returned == [16 * (64 - split // 128)] * 2


if __name__ == "__main__":
    for start in (0, 256):
        config = plan(start)
        for early in (False, True):
            for worker in range(48):
                check(start, early, *config, worker)
            try:
                check(start, early, *config, 47, short=True)
            except AssertionError as exc:
                assert str(exc) in ("incomplete half", "short count")
            else:
                raise AssertionError("Missed an induced 16-producer release")
    print("Split expansion passed all 192 slow-worker schedules and detected every short count")
