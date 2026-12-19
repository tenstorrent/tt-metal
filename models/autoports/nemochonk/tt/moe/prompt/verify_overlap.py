# SPDX-License-Identifier: Apache-2.0
"""Host-only dependencies for the T4096 W2 scatter and TP sender probes."""

from graphlib import TopologicalSorter
from random import Random


def expert(groups, mode, latent=32, hidden=24, outputs=2):
    """Check all orders of the read, compute and release events of an eight-bank lane."""
    graph = {}

    def event(task, worker, group, *deps):
        key = (task, worker, group)
        assert key not in graph
        graph[key] = [dep for dep in deps if dep is not None and dep[-1] >= 0]
        return key

    prime = min(groups, 8)
    for worker in range(8):
        last = None
        for g in range(prime):
            # CB25, tilizer, CB16, notification to all W1 readers.
            last = event("latent", worker, g, last)
            last = event("publish", worker, g, last)

        for g in range(groups):
            # W1 BRISC reads, PACK, and the W1 release. Its next read
            # is needed before the current result can be published.
            event(
                "read_x",
                worker,
                g,
                ("up", worker, g - 2),
                ("notify", worker, g - 2),
                ("read_x", worker, g - 1),
                *(("publish", j, g) for j in range(8)),
            )
            event("up", worker, g, ("read_x", worker, g), ("up", worker, g - 1))
            event("notify", worker, g, ("up", worker, g), ("read_x", worker, min(g + 1, groups - 1)))

        for t in range(groups + 1):
            if t < groups:
                # The W2 reader must see all eight W1 notifications.
                # Its CB0 has two groups. An earlier input is released
                # by math, before the output needs a free CB17 slot.
                last = event(
                    "read_up",
                    worker,
                    t,
                    last,
                    ("math", worker, t - 2),
                    *(("notify", j, t) for j in range(8)),
                )
                if t + 8 < groups:
                    event("latent", worker, t + 8, last, ("pack", worker, t - 1))
                event(
                    "math",
                    worker,
                    t,
                    last,
                    ("pack", worker, t - 1),
                    ("latent", worker, t + 8) if t + 8 < groups else None,
                )
                event("pack", worker, t, ("math", worker, t), ("retire", worker, t - outputs))
            if mode == 2 and 1 < t < groups:
                last = event("retire", worker, t - 2, last)
            if t:
                last = event("scatter", worker, t - 1, last, ("pack", worker, t - 1))
            if t + 8 < groups:
                last = event("publish", worker, t + 8, last, ("latent", worker, t + 8))
            if t and (mode == 1 or t + 1 >= groups):
                last = event("retire", worker, t - 1, last)

    # Propagate the most recent compulsory read of each participant.
    # If an overwrite lacks the old read as an ancestor, the old
    # receiver might still be using the slot, even with fast producers.
    clocks = {}
    for key in TopologicalSorter(graph).static_order():
        task, worker, g = key
        vector = [-1] * 24
        for parent in graph[key]:
            vector = list(map(max, vector, clocks[parent]))
        if task == "read_x":
            vector[worker] = g
        if task == "read_up":
            vector[8 + worker] = g
        if task == "retire":
            vector[16 + worker] = g
        if task == "latent":
            assert min(vector[:8]) >= g - latent
        if task == "up":
            assert min(vector[8:16]) >= g - hidden
        if task == "pack":
            assert vector[16 + worker] >= g - 2
        clocks[key] = vector
    return len(graph)


def fabric(lead, slow, rounds=12):
    """Reorder all remote arrivals including the first global arrivals of the next program."""
    random = Random(32 * slow + lead)
    counters = [[0, 0] for _ in range(4)]
    epoch = [0] * 4
    signal = [0] * 4
    registered = [0] * 4
    packets = []
    resets = stale = 0
    # Epoch parity is the 32-row half of a 128-row panel across two
    # links. Registration precedes the first global announce. In a new
    # program the local semaphore is reinitialized, the global survives.
    while min(epoch) < 64 * rounds:
        moves = [i for i in range(4) if epoch[i] < 64 * rounds]
        if packets:
            moves += [4] * 5
        random.shuffle(moves)
        if slow in moves:
            moves.remove(slow)
            moves.append(slow)
        for rank in moves:
            if rank == 4:
                sender, receiver, index = packets.pop(random.randrange(len(packets)))
                assert receiver != sender and epoch[receiver] <= index <= epoch[receiver] + 1
                if registered[receiver] <= index // 64:
                    assert index % 64 == 0
                    stale += 1
                counters[receiver][index % 2] += 1
                break
            e = epoch[rank]
            if signal[rank] == e:
                if e % 64 == 0:
                    registered[rank] += 1
                    assert counters[rank][1] == 0
                    counters[rank][1] = 0
                # Even broadcasts are at the beginning of the window
                # after all 16 local credits. The odd one can only occur
                # after the even wait and before the 32-row boundary.
                if e % 2:
                    assert min(registered) > e // 64 and 0 < 32 - lead < 32
                for receiver in range(4):
                    if receiver != rank:
                        packets.append((rank, receiver, e))
                signal[rank] += 1
                break
            if counters[rank][e % 2] == (1 + e % 64 // 2) * 3:
                assert min(signal) > e
                if e % 64 >= 62:
                    counters[rank][e % 2] = 0
                    resets += 1
                epoch[rank] += 1
                break
        else:
            raise AssertionError("no runnable sender or heartbeat in flight")
    assert not packets and resets == 8 * rounds and not any(map(any, counters))
    return stale


if __name__ == "__main__":
    nodes = sum(expert(n, m) for n in (0, 1, 2, 3, 7, 8, 9, 10, 23, 24, 25, 31, 32, 33, 511, 592) for m in (1, 2))
    for change in (dict(latent=7), dict(hidden=7), dict(outputs=3)):
        try:
            expert(40, 2, **change)
        except (AssertionError, ValueError):
            continue
        raise AssertionError(change)
    stale = sum(fabric(lead, slow) for lead in (8, 16, 28) for slow in range(4))
    assert stale
    print(f"Checked {nodes} dependency nodes and {stale} early global arrivals")
