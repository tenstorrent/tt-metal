"""Host mirror of the R1 block walk (baseline and graded), for planning only (no device).

python3 walk_sim.py  -> per cell: tiles/core, nominal block, block lists of a few cores.
"""
import sys

G = 110
CASES = {
    "c276": (128, 128, 256),
    "c274": (64, 128, 256),
    "c295": (1, 8192, 128),
    "c2020": (8, 1024, 2560),
    "c1987": (16, 1024, 2560),
    "c304": (1024, 2048, 128),
    "c1978": (16, 4096, 2560),
    "c271": (1, 2048, 128),
    "c2006": (1, 64, 2560),
    "c2017": (1, 160, 2560),
    "c2025": (1, 32, 512),
    "c2003": (1, 32, 2560),
    "c300": (256, 256, 256),
    "c2031": (1, 4096, 2560),
    "c2036": (1, 1024, 2560),
}


def div_up(a, b):
    return -(-a // b)


def split(tiles):
    n = min(G, tiles)
    hi = div_up(tiles, n)
    lo = tiles // n
    more = tiles % n
    counts = [hi] * more + [lo] * (n - more) if more else [lo] * n
    out, t = [], 0
    for c in counts:
        out.append((t, c))
        t += c
    return out, max(counts)


def blocking(cols, core_max, bpc=16):
    max_block_tiles = 1347776 // (4 * 2048)
    bc = min(cols, core_max, max_block_tiles)
    if bc < cols:
        return 1, bc
    rows = div_up(core_max // cols, bpc)
    return max(1, min(rows, max_block_tiles // bc)), bc


def walk(begin, n, cols_t, brows, bcols, head=0, tail=0, mode=0, ramp=2):
    """Mirror of BlockWalk::next with grading (kernels/g6_to_layout_block_walk.hpp). [(g, rows, col, cols)]."""
    full_rows = bcols == cols_t
    nominal = brows * bcols
    tile, end, head_cap, out = begin, begin + n, head, []
    while tile < end:
        g, col = divmod(tile, cols_t)
        rem = end - tile
        span = min(cols_t - col, rem)
        cap = 1 << 40
        if head_cap:
            if head_cap < nominal:
                cap = head_cap
                head_cap *= ramp
            else:
                head_cap = 0
        full_span = full_rows and col == 0 and span == cols_t
        if tail:
            if mode == 0:
                unc = min(brows, rem // cols_t) * cols_t if full_span else min(bcols, span)
                if unc == rem and rem > tail:
                    cap = min(cap, rem - tail)
            elif mode == 1 and rem < 2 * nominal and rem > tail:
                cap = min(cap, max(tail, (rem + 1) // 2))
            elif mode == 2 and rem < 2 * nominal and rem >= 2 * tail:
                cap = min(cap, (rem + 1) // 2)
        if full_span:
            rows = min(brows, rem // cols_t)
            if rows * cols_t > cap:
                if cap >= cols_t:
                    rows = cap // cols_t
                else:
                    out.append((g, 1, 0, cap))
                    tile += cap
                    continue
            out.append((g, rows, 0, cols_t))
            tile += rows * cols_t
        else:
            c = min(bcols, span, cap)
            out.append((g, 1, col, c))
            tile += c
    assert tile == end
    return out


def main():
    head, tail, mode, ramp = (list(map(int, sys.argv[1:])) + [0, 0, 0, 2][len(sys.argv) - 1 :])[:4]
    only = None
    for name, (n, h, w) in CASES.items():
        rt, ct = n * div_up(h, 32), div_up(w, 32)
        cores, core_max = split(rt * ct)
        br, bc = blocking(ct, core_max)
        print(f"{name} [{n},{h},{w}] tiles={rt*ct} cores={len(cores)} max/core={core_max} block={br}x{bc}")
        nb = []
        for k, (b, c) in enumerate(cores):
            bl = walk(b, c, ct, br, bc, head, tail, mode, ramp)
            nb.append(len(bl))
            if k in (0, 1, 2, len(cores) - 1):
                print("   core", k, [r * cc for _, r, _, cc in bl])
        print("   blocks/core min/max", min(nb), max(nb))


if __name__ == "__main__":
    main()
