"""Which NoC each bank-side reader forwards on, from a link-load model: every reader sends the same amount to every worker.
NoC 0 goes right along the row, then down the column; NoC 1 up the column, then left along the row (both wrap around).
Logical coordinates stand in for the physical ones: the columns in between (DRAM, harvested) only make links longer."""
import numpy as np

X, Y = 11, 10


def path(noc, a, b):
    (x, y), out = a, []
    if noc == 0:
        while x != b[0]:
            out.append((0, 0, x, y)); x = (x + 1) % X
        while y != b[1]:
            out.append((0, 1, x, y)); y = (y + 1) % Y
    else:
        while y != b[1]:
            out.append((1, 1, x, y)); y = (y - 1) % Y
        while x != b[0]:
            out.append((1, 0, x, y)); x = (x - 1) % X
    return out


def loads(readers, workers):
    """[reader][noc] -> load per link, 1 = one reader's whole stream"""
    t = np.zeros((len(readers), 2, 2, 2, X, Y))
    for i, r in enumerate(readers):
        for n in (0, 1):
            for w in workers:
                for l in path(n, r, w):
                    t[(i, n, *l)] += 1 / len(workers)
    return t


def send_nocs(readers, workers):
    t = loads(readers, workers)
    cost = lambda s: (sum(t[i, n] for i, n in enumerate(s)) ** 6).sum()  # close to the worst link
    best = None
    for seed in range(8):
        s = list(np.random.default_rng(seed).integers(0, 2, len(readers)))
        c, again = cost(s), True
        while again:
            again = False
            for i in range(len(s)):
                s[i] ^= 1
                d = cost(s)
                if d < c - 1e-9:
                    c, again = d, True
                else:
                    s[i] ^= 1
        if best is None or c < best[0]:
            best = c, [int(v) for v in s]
    return best[1]


def worst(readers, workers, s):
    """per reader: the most loaded link on its paths"""
    t = loads(readers, workers)
    a = sum(t[i, n] for i, n in enumerate(s))
    return [float(a[t[i, n] > 0].max()) for i, n in enumerate(s)]
