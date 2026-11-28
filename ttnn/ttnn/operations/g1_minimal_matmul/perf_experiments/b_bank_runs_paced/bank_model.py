"""Host model of the chunked-finish output drain's DRAM bank load under the P2E1 bank-run layouts (no device).

Every core drains chunk n of its block at about the same time (lockstep); step cost = the most loaded bank's tile
count over all cores. Prints sum over chunks of max bank load / ideal for each layout rotation multiplier."""
import sys

NB = 8


def layout(c0, w, M):
    """slot -> block-relative column for mode 3 (whole runs), rho from multiplier M (None = natural order)."""
    if M is None:
        return list(range(w))
    q, r = divmod(w, NB)
    ng = min(w, NB)
    rho = 0
    if M >= 0:
        rho = ((c0 // BN) * M - c0) % NB
        if ng != NB and ng:
            rho %= ng
    cols = []
    g = rho
    for _ in range(ng):
        ln = q + (1 if g < r else 0)
        cols += [g + i * NB for i in range(ln)]
        g = g + 1 if g + 1 < ng else 0
    return cols


def model(N, gm, gn, cm, cn, bm, bn, sbw, M):
    global BN
    BN = bn
    nsb = -(-bn // sbw)
    mixed = bn % sbw != 0
    lo = bn // nsb if mixed else sbw
    nf = bn % nsb if mixed else nsb
    widths = [lo + 1 if (mixed and i < nf) else (sbw if not mixed else lo) for i in range(nsb)]
    cost = 0
    ideal = 0
    for n in range(nsb):
        off = sum(widths[:n])
        load = [0] * NB
        tot = 0
        for j in range(gn):
            c0 = j * cn
            w = min(bn, N - c0)
            if w <= 0:
                continue
            lay = layout(c0, w, M)
            for i in range(gm):
                for rr in range(bm):
                    trow = i * cm + rr
                    for s in range(off, min(off + widths[n], w)):
                        load[(trow * N + c0 + lay[s]) % NB] += 1
                        tot += 1
        cost += max(load)
        ideal += tot / NB
    return cost / ideal


CASES = {  # N tiles, grid_m, grid_n, core_m, core_n, block_m, block_n, sb_w  (from test_plan)
    0: (272, 8, 11, 2, 25, 2, 25, 4),
    3: (160, 8, 10, 2, 16, 2, 16, 4),
    5: (112, 8, 11, 2, 11, 2, 11, 4),
    6: (130, 11, 10, 3, 13, 3, 13, 4),
    10: (112, 11, 10, 3, 12, 3, 12, 4),
    4: (160, 8, 11, 2, 15, 2, 15, 3),
    2: (130, 8, 11, 2, 12, 2, 12, 4),
    8: (272, 11, 10, 3, 28, 3, 28, 4),
}
if __name__ == "__main__":
    for c, p in CASES.items():
        print(c, "nat %.2f" % model(*p, None), " ".join("M%d %.2f" % (m, model(*p, m)) for m in (-1, 1, 3, 5, 7)))
