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


def normalization(rows, slow, missing=None):
    """Keep all eight CB15 pages live until every W1 consumer finishes."""
    assert rows in (32, 64)
    rng = Random(slow)
    workers = list(range(32))
    helper = [0] * 16
    writer = [0] * 16
    # W1 counts first rows on 5 and full panels on 6. Helper
    # counters 4 and 5 return first and second expansion halves.
    ready = {5: 0, 6: 0}
    returned = [0, 0]
    pages = {}
    while min(helper) < 32 * 10:
        rng.shuffle(workers)
        progress = False
        for actor in workers:
            lane = actor % 16
            for _ in range(1 if actor == slow else rng.randrange(1, 7)):
                if actor < 16:
                    panel, step = divmod(helper[lane], 10)
                    if panel == 32:
                        break
                    if step < 8:
                        if panel:
                            assert pages[lane, step] == (panel - 1, 0xFFFF)
                        pages[lane, step] = (panel, 0)
                        if step + 1 == rows // 16:
                            ready[5] += 1
                        if step == 7:
                            ready[6] += 1
                    elif returned[step - 8] < (panel + 1) * 16:
                        break
                    helper[lane] += 1
                else:
                    panel, block = divmod(writer[lane], 4)
                    if panel == 32:
                        break
                    fence = 5 if block * 32 < rows else 6
                    if missing != fence and ready[fence] < (panel + 1) * 16:
                        break
                    for source in range(16):
                        for page in (block * 2, block * 2 + 1):
                            slot = (source, page)
                            epoch, mask = pages.get(slot, (-1, 0))
                            assert epoch == panel, "unpublished input"
                            assert not mask & (1 << lane)
                            pages[slot] = (epoch, mask | (1 << lane))
                    if block % 2:
                        returned[block // 2] += 1
                    writer[lane] += 1
                progress = True
        assert progress
    assert ready == {5: 512, 6: 512} and returned == [512, 512]
    assert all(state == (31, 0xFFFF) for state in pages.values())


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
    for rows in (32, 64):
        for slow_worker in range(32):
            normalization(rows, slow_worker)
        for missing in (5, 6):
            try:
                normalization(rows, 15, missing)
            except AssertionError as exc:
                assert str(exc) == "unpublished input"
            else:
                raise AssertionError(f"Missed missing semaphore {missing}")
    print("Both normalization prefixes passed all 32 slow-worker schedules and caught each missing fence")
