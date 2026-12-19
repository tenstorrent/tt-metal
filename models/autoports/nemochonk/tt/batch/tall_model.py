# SPDX-License-Identifier: Apache-2.0
"""Simple FIFO estimate of projection timing on the busiest bank. All times in µs."""
from heapq import heappop, heappush
from itertools import product
from statistics import mean


def finish(d, h, c=6.84, r=59.0, arrival=25, setup=0.5, extra=599000, port=43.2, lat=0.08):
    """d and h are low/high slot counts, c is µs per column and r is GB/s."""
    # Equivalent serialization of all activation/state/history traffic first
    queue = []
    issue = [0] * 4
    received = [0] * 4
    used = [0] * 4
    link = [0] * 4
    depth = [h] + [d] * 3
    size = [24576] + [13056] * 3
    active = [False] * 4
    bank = setup + extra / (r * 1000)
    start = arrival

    def send(j, t):
        if issue[j] < min(received[j] + 2, used[j] + depth[j], 40):
            issue[j] += 1
            heappush(queue, (t + lat, j, "send"))

    def consume(j, t):
        if not active[j] and t >= start and used[j] < min(received[j], issue[j] - int(issue[j] < 40)):
            active[j] = True
            heappush(queue, (t + c / 8, j, "pop"))

    for j in range(4):
        send(j, setup)
        send(j, setup + 0.04)
        heappush(queue, (start, j, "start"))
    times = [[] for j in range(4)]
    initial = 0
    while queue:
        t, j, state = heappop(queue)
        if state == "send":
            a = max(bank, t)
            bank = a + size[j] / (1000 * r)
            link[j] = max(a, link[j]) + size[j] / (port * 1000)
            heappush(queue, (max(bank, link[j]) + lat, j, "received"))
        if state == "received":
            received[j] += 1
            send(j, t)
            if t <= start:
                initial += size[j]
        if state == "pop":
            used[j] += 1
            active[j] = False
            if not used[j] % 8:
                times[j].append(round(t, 3))
            send(j, t)
        consume(j, t)
    assert used == received == issue == [40] * 4
    return [round(max(q), 2) for q in zip(*times, strict=True)] + [round(t + 1.2, 2)], initial


if __name__ == "__main__":
    for r in (55, 57, 59, 61, 63):
        print("per-bank rate", r)
        for d, h, c in [
            (6, 10, 6.84),
            (8, 10, 6.84),
            (10, 10, 6.84),
            (12, 10, 6.84),
            (12, 10, 3.45),
            (32, 17, 6.84),
            (32, 17, 3.45),
        ]:
            print((d, h, c), *finish(d, h, c, r))
    for x in (485000, 550000, 600000):
        for d, h, c in [(12, 10, 6.84), (12, 10, 3.45), (32, 17, 6.84), (32, 17, 3.45)]:
            ds = [finish(d, h, c, r, a, s, x)[0][-1] for r, a, s in product([55, 59, 63], [23, 24, 25], [0.2, 1])]
            print(x, d, h, c, round(min(ds), 2), round(mean(ds), 2), round(max(ds), 2))
