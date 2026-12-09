"""As dither_search1572.py without the 2x2-block condition: the lowest void-and-cluster energy any order with the
spec's four stride-2 subsets reaches, to see what the block condition costs. Task 1572, step 2."""
import itertools

import numpy as np

COSETS = np.array([(0, 5, 10, 15), (1, 4, 11, 14), (2, 7, 8, 13), (3, 6, 9, 12)])
flat_y, flat_x = (grid.reshape(-1) for grid in np.meshgrid(np.arange(4), np.arange(4), indexing="ij"))
kernel = np.zeros((16, 16))
for wrap_y in (-8, -4, 0, 4, 8):
    for wrap_x in (-8, -4, 0, 4, 8):
        yy = flat_y[:, None] - flat_y[None, :] + wrap_y
        xx = flat_x[:, None] - flat_x[None, :] + wrap_x
        kernel += np.exp(-(yy**2 + xx**2) / 2.0)
perms = np.array(list(itertools.permutations(range(4))))
index = np.arange(16).reshape(4, 4)
slots = [index[oy::2, ox::2].reshape(-1) for oy, ox in ((0, 0), (0, 1), (1, 0), (1, 1))]
best = []
for assign in perms[perms[:, 0] == 0]:
    grids = np.stack(np.meshgrid(*[np.arange(24)] * 4, indexing="ij"), -1).reshape(-1, 4)
    grids = grids[perms[grids[:, 0], 0] == 0]
    orders = np.zeros((len(grids), 16), dtype=np.int64)
    for slot, coset, column in zip(slots, assign, range(4)):
        orders[:, slot] = COSETS[coset][perms[grids[:, column]]]
    total = np.zeros(len(orders))
    for threshold in range(1, 16):
        on = (orders < threshold).astype(np.float64)
        on -= on.mean(axis=1, keepdims=True)
        total += np.einsum("ni,ij,nj->n", on, kernel, on)
    at = np.argsort(total)[:3]
    best += [(float(total[i]), orders[i].reshape(4, 4).tolist()) for i in at]
best.sort(key=lambda item: item[0])
for value, order in best[:6]:
    o = np.array(order)
    block = o + np.roll(o, -1, 0) + np.roll(o, -1, 1) + np.roll(np.roll(o, -1, 0), -1, 1)
    print("%.4f" % value, order, "2x2 block sums", int(block.min()), "to", int(block.max()))
