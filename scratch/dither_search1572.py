"""Search the 4x4 orders of levels 0..15 whose four stride-2 subsets each sum to 30 (mean 7.5) and whose every
wrapped 2x2 block does too, and rank them by how evenly each threshold's pixels are spread (void-and-cluster
energy, lower is better). Prints the Bayer order's energy beside the best ones. Task 1572, step 2."""
import itertools
import sys

import numpy as np

COSETS = [(0, 5, 10, 15), (1, 4, 11, 14), (2, 7, 8, 13), (3, 6, 9, 12)]  # the spec's example subsets
SIGMA = 1.0

dy, dx = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
flat_y, flat_x = dy.reshape(-1), dx.reshape(-1)
d_y = np.abs(flat_y[:, None] - flat_y[None, :])
d_x = np.abs(flat_x[:, None] - flat_x[None, :])
# torus distance, with the tile's own images
kernel = np.zeros((16, 16))
for wrap_y in (-8, -4, 0, 4, 8):
    for wrap_x in (-8, -4, 0, 4, 8):
        yy = flat_y[:, None] - flat_y[None, :] + wrap_y
        xx = flat_x[:, None] - flat_x[None, :] + wrap_x
        kernel += np.exp(-(yy**2 + xx**2) / (2 * SIGMA**2))


def energy(order: np.ndarray) -> float:
    flat = order.reshape(-1)
    total = 0.0
    for threshold in range(1, 16):
        on = (flat < threshold).astype(np.float64)
        on -= on.mean()
        total += on @ kernel @ on
    return total


def blocks_ok(order: np.ndarray) -> bool:
    rolled = order + np.roll(order, -1, 0) + np.roll(order, -1, 1) + np.roll(np.roll(order, -1, 0), -1, 1)
    return bool((rolled == 30).all())


bayer = np.array([[0, 2], [3, 1]])
bayer = np.block([[4 * bayer, 4 * bayer + 2], [4 * bayer + 3, 4 * bayer + 1]])
print("bayer", bayer.tolist(), "energy %.4f" % energy(bayer))
offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
found = []
perms = list(itertools.permutations(range(4)))
for assign in perms:  # which subset sits at which offset
    for placements in itertools.product(perms, repeat=4):
        if assign[0] != 0 or placements[0][0] != 0:
            continue  # level 0 at the top left: the rest are shifts of the same tiling
        order = np.zeros((4, 4), dtype=int)
        for (oy, ox), coset, placement in zip(offsets, assign, placements):
            order[oy::2, ox::2] = np.array(COSETS[coset])[list(placement)].reshape(2, 2)
        if blocks_ok(order):
            found.append((energy(order), order.tolist()))
found.sort(key=lambda item: item[0])
print(len(found), "orders with every stride-2 subset and every wrapped 2x2 block at 30")
for value, order in found[: int(sys.argv[1]) if len(sys.argv) > 1 else 8]:
    rows = [sum(row) for row in order]
    cols = [sum(col) for col in zip(*order)]
    print("%.4f" % value, order, "rows", rows, "cols", cols)
