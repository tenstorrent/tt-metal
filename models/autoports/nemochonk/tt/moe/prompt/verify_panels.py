# SPDX-License-Identifier: Apache-2.0
"""Check the T4096 helper ring and T128 gate releases with a delayed participant."""

from random import Random


def expansion(slow, capacity=8):
    # Each worker has its own copy of a cumulative arrival counter.
    # Updating all copies at once permits any order of worker progress.
    rng = Random(slow)
    workers = list(range(32))
    # Helpers normalize, then consume a first and second half.
    helper = [0] * 16
    writer = [0] * 16
    normalized = 0
    expanded = [0, 0]
    data = {}
    consumed = [0] * 16
    while min(helper) < 32 * 3:
        rng.shuffle(workers)
        progress = False
        for actor in workers:
            lane = actor % 16
            for _ in range(1 if actor == slow else rng.randrange(1, 5)):
                if actor < 16:
                    panel, phase = divmod(helper[lane], 3)
                    if panel == 32:
                        break
                    if not phase:
                        normalized += 1
                    else:
                        half = phase - 1
                        if expanded[half] < 16 * (panel + 1):
                            break
                        assert expanded[half] == 16 * (panel + 1)
                        for _ in range(4):
                            seq = consumed[lane]
                            for column in range(16):
                                assert data[lane, seq % capacity, column] == seq
                            consumed[lane] += 1
                    helper[lane] += 1
                else:
                    panel, half = divmod(writer[lane], 2)
                    if panel == 32 or normalized < 16 * (panel + 1):
                        break
                    for receiver in range(16):
                        for seq in range(panel * 8 + half * 4, panel * 8 + half * 4 + 4):
                            assert seq < consumed[receiver] + capacity, "unread output"
                            data[receiver, seq % capacity, lane] = seq
                    expanded[half] += 1
                    writer[lane] += 1
                progress = True
        assert progress
    assert consumed == [256] * 16


def prefix(n, producers):
    """Later fields cannot hide one late producer in an earlier field."""
    for panel in range(n):
        goal = sum(producers << (24 - 8 * i) for i in range(panel + 1))
        for late in range(panel + 1):
            arrived = sum((producers - (i == late)) << (24 - 8 * i) for i in range(n))
            assert arrived < goal


def short():
    for rows in (32, 64, 128):
        for producers in (16, 40):
            prefix(128 // rows, producers)
    prefix(3, 16)
    prefix(3, 56)
    emitted = []
    for start in range(0, 128, 32):
        ready = 3 if start == 96 else (start + 32) // 56
        for panel in range(start // 56, ready):
            emitted.append((panel, start + 32))
            for worker in range(56):
                row = 56 * panel + worker
                if row < 128:
                    assert row < start + 32
    assert emitted == [(0, 64), (1, 128), (2, 128)]


if __name__ == "__main__":
    short()
    for slow_worker in range(32):
        expansion(slow_worker)
    try:
        expansion(0, 4)
    except AssertionError as exc:
        assert str(exc) == "unread output"
    else:
        raise AssertionError("Missed an induced overwrite in CB14")
    print("All gate prefixes and 32 slow-worker schedules passed")
