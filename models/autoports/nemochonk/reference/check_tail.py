# SPDX-License-Identifier: Apache-2.0
"""Check reuse of the fourth lane and half-window counters under arbitrary interleaving.

Each stream is the externally visible progress of one worker. A remote read
completes at the receiver, before publication of the group it enables. Vector
clocks record the strongest predecessor implied by local and remote fences.
No wall clock estimates or assumptions about relative worker speeds.
"""

from graphlib import TopologicalSorter


class Clocks:
    def __init__(self, streams):
        self.streams = streams
        self.previous = {}
        self.edges = {}
        self.checks = []

    def step(self, owner, event, *dependencies):
        key = owner, *event
        assert key not in self.edges
        local = (self.previous[owner],) if owner in self.previous else ()
        self.edges[key] = local + dependencies
        self.previous[owner] = key

    def require(self, earlier, later):
        self.checks.append((earlier, later))

    def verify(self):
        clocks = {}
        for key in TopologicalSorter(self.edges).static_order():
            before = self.edges[key]
            clock = [0] * self.streams
            for prior in before:
                for i, t in enumerate(clocks[prior]):
                    if t > clock[i]:
                        clock[i] = t
            clock[key[0]] += 1
            clocks[key] = clock
        for earlier, later in self.checks:
            owner = earlier[0]
            assert clocks[earlier][owner] <= clocks[later][owner], (earlier, later)
        return len(self.checks)


def expert(groups, lead, slots):
    graph = Clocks(16)
    up, down = range(8), range(8, 16)
    for j in up:
        for g in range(groups):
            graph.step(j, ("read", g), *((c, "latent", g) for c in down))
            # W1 is packed to the ring before the bank publishes its counter.
            graph.step(j, ("activation", g))
    for j in down:
        for g in range(min(lead, groups)):
            graph.step(j, ("latent", g))
        for g in range(groups):
            graph.step(j, ("read", g), *((c, "activation", g) for c in up))
            if g + lead < groups:
                graph.step(j, ("latent", g + lead))
            graph.step(j, ("scatter", g))
    for g in range(slots, groups):
        for j in up:
            for k in down:
                graph.require((k, "read", g - slots), (j, "activation", g))
                graph.require((j, "read", g - slots), (k, "latent", g))
    return graph.verify()


def windows(rows, release):
    graph = Clocks(32)
    helpers, shared = range(16), range(16, 32)
    # Counts are independent by half and by output stripe. Waiting
    # for 16 arrivals is safe only if a producer cannot send its
    # contribution to the following window before all 16 are done.
    for p in range(rows // 128):
        for j in helpers:
            for h in range(2):
                graph.step(j, ("normalize", p, h))
            for r in range(128 // release):
                graph.step(j, ("combine", p, r), *((c, "expand", p, r) for c in shared))
            graph.step(j, ("credit", p))
        for j in shared:
            for r in range(128 // release):
                h = r * release // 64
                graph.step(j, ("expand", p, r), *((c, "normalize", p, h) for c in helpers))
        if p:
            for j in helpers:
                for k in helpers:
                    for h in range(2):
                        graph.require((k, "normalize", p - 1, h), (j, "normalize", p, h))
                    graph.require((k, "credit", p - 1), (j, "credit", p))
            for j in shared:
                for k in shared:
                    for r in range(128 // release):
                        graph.require((k, "expand", p - 1, r), (j, "expand", p, r))
    return graph.verify()


if __name__ == "__main__":
    # Removing the spare slots must make the test catch an overwrite.
    try:
        expert(16, 4, 3)
    except AssertionError as error:
        assert "read" in str(error), error
    else:
        raise AssertionError("undersized ring passed")
    count = sum(expert(n, 4, 8) for n in (0, 1, 3, 4, 5, 7, 8, 9, 63, 128, 288, 396, 443))
    print("Ordered remote reads before slot reuse", count)
    print("Ordered notifications", sum(windows(n, r) for n in (2048, 4096) for r in (32, 64)))
