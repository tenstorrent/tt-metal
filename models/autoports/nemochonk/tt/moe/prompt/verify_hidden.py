# SPDX-License-Identifier: Apache-2.0
"""Exercise all-to-all handoffs for the 128-row W1 and W2 panel rings."""

from collections import defaultdict, deque
from random import Random

WORKERS = 16
PANELS = 32
ALL = (1 << WORKERS) - 1
READER = "reader"


def schedule(w2, separate):
    if w2 == READER:
        for p in range(PANELS):
            yield "wait", p
            for peer in range(WORKERS):
                yield "read", p, peer
            yield "finish", p
        return
    if w2:
        yield "publish", 0
        yield "publish", 1
    for p in range(PANELS):
        yield "wait", p
        if w2 and p + 2 < PANELS:
            yield "publish", p + 2
        if w2 and separate:
            # Producing the last W2 output requires all the reads of p
            # by the reader on this worker, independent of staging order.
            yield "output", p
            continue
        if not w2:
            # Reserve immediately after the fence, before even the first
            # input read. W1 still publishes only after the final read.
            yield "reserve", p
        for peer in range(WORKERS):
            yield "read", p, peer
        if not w2:
            yield "publish", p


def verify(seed, slow, inputs=2, outputs=3, separate=False):
    rng = Random(seed)
    # A W2 producer publishes tiled input stripes. A W1 producer
    # publishes pairs of activated hidden tiles in the opposite direction.
    roles = (False, True, READER) if separate else (False, True)
    actors = [(role, rank) for role in roles for rank in range(WORKERS)]
    programs = {key: deque(schedule(key[0], separate)) for key in actors}
    states = {}
    credits = defaultdict(int)
    received = defaultdict(int)
    finished = set()
    reads = 0
    while any(programs.values()):
        progress = False
        rng.shuffle(actors)
        for key in actors:
            actor, rank = key
            role = True if actor == READER else actor
            queue = programs[key]
            for _ in range(1 if key == slow else rng.randrange(1, 65)):
                if not queue:
                    break
                action, p, *args = queue[0]
                shift = 8 * (3 - p % 4)
                if action == "wait":
                    value = credits[role, rank, p // 4]
                    if value < (0x10101010 & (~0 << shift)):
                        break
                    assert received[role, rank, p] == ALL
                elif action == "finish":
                    finished.add((rank, p))
                elif action == "output":
                    if (rank, p) not in finished:
                        break
                elif action == "read":
                    peer = (args[0] + rank) % WORKERS
                    loc = (not role, peer, p % (outputs if role else inputs))
                    epoch, mask = states[loc]
                    assert epoch == p and not mask & (1 << rank)
                    states[loc] = (p, mask | (1 << rank))
                    reads += 1
                else:
                    loc = (role, rank, p % (inputs if role else outputs))
                    if role or action == "reserve":
                        assert loc not in states or states[loc][1] == ALL, (key, p, states.get(loc))
                        states[loc] = (p, 0)
                    if action == "publish":
                        assert states[loc] == (p, 0)
                        for dest in range(WORKERS):
                            credits[not role, dest, p // 4] += 1 << shift
                            received[not role, dest, p] |= 1 << rank
                progress = True
                queue.popleft()
        assert progress, "no ready worker"
    assert reads == 2 * WORKERS * WORKERS * PANELS
    assert all(mask == ALL for _, mask in states.values())
    assert all(value == 0x10101010 for value in credits.values())


if __name__ == "__main__":
    for slow in (False, True):
        for rank in range(WORKERS):
            verify(rank, (slow, rank))
    for slow in (False, True, READER):
        for rank in range(WORKERS):
            verify(rank, (slow, rank), separate=True)
    for smaller in (dict(inputs=1), dict(outputs=2)):
        try:
            verify(0, (True, 0), **smaller)
        except AssertionError as failure:
            assert isinstance(failure.args[0], tuple)
        else:
            raise AssertionError(f"missed an overwrite with {smaller}")
    print("W1 and W2 rings drained with each participant as the slow reader")
