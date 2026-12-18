# SPDX-License-Identifier: Apache-2.0
"""Check producer, consumer and two DM orders for the split W2 overlap."""
from collections import defaultdict
from graphlib import TopologicalSorter


def exercise(groups, mode):
    depths = (0, 1, 2, 1)
    lag = depths[mode]
    graph = TopologicalSorter()

    def stream(ops):
        prev = None
        for key in ops:
            if prev is not None:
                graph.add(key, prev)
            prev = key

    def weights():
        for i in range(groups):
            if i >= 2:  # two copies of each weight plane
                graph.add(("reserve", i), ("consume", i - 2))
            yield "reserve", i
            if mode < 3 and i >= lag:
                yield "store", i - lag
            yield "publish", i
            if mode == 3 and i:
                yield "store", i - 1
        for i in range(max(0, groups - lag), groups):
            yield "store", i

    def input_and_deadlines():
        for i in range(groups):
            if i:
                graph.add(("input", i), ("consume", i - 1))
            yield "input", i
            if i:
                yield "release", i - 1
        if groups:
            yield "release", groups - 1

    def compute():
        for i in range(groups):
            graph.add(("consume", i), ("input", i), ("publish", i))
            yield "consume", i
            if i:
                graph.add(("pack", i), ("store", i - 1))  # room for one output
            yield "pack", i

    for i in range(groups):
        graph.add(("store", i), ("pack", i))
        graph.add(("release", i), ("store", i))
    stream(weights())
    stream(input_and_deadlines())
    stream(compute())
    count = defaultdict(int)
    for name, i in graph.static_order():
        assert count[name] == i
        count[name] += 1
    assert sum(count.values()) == groups * 7


if __name__ == "__main__":
    # All possible group counts per lane at T4096 including the skewed assignment.
    for n in range(668):
        for mode in (1, 2, 3):
            exercise(n, mode)
    print("2004 W2 store dependency graphs passed")
