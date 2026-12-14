# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""How pre_table.pt was made (host only): pick counts by checkpoint layer and expert for RoutedExperts(pre_slots=),
the file HY4_MLP2_PRE_TABLE names. The MLP half fetches the most picked experts of each group before the router has
run (HY4_MLP2_PRE=<N> slots a chip); the table only says which experts to guess, a wrong guess costs time, not
correctness.

    python pre_table.py <picks.pt> <out.pt>

<picks.pt>: recorded router picks, {name: {"layers": [checkpoint layer numbers], "picks": [S, layers, 8] expert
ids}} (pre_table.pt: three recorded texts of 433 to 1,000 positions, the first half of each; the latency cases of
layer_mlp/tests/test_mlp2.py use the second halves). <out.pt>: a float tensor [layers + 1, 256], row = checkpoint
layer, the mean picks of each expert a position.
"""
import sys

import torch

P = torch.load(sys.argv[1])
layers = P[list(P)[0]]["layers"]
counts = torch.zeros(max(layers) + 1, 256)
for k, v in P.items():
    half = v["picks"][: v["picks"].shape[0] // 2].long()  # [S / 2, layers, 8]
    for i, layer in enumerate(v["layers"]):
        counts[layer] += torch.bincount(half[:, i].flatten(), minlength=256).float() / half.shape[0] / len(P)
torch.save(counts, sys.argv[2])
print("layers", int((counts.sum(1) > 0).sum()), "mean picks a position", float(counts[1:].sum(1).mean()))
