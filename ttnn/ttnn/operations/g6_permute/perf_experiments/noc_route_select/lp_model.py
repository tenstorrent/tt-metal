"""Min-max link load over per-(core, bank) NoC1 shares (LP), on the link_model topology. Offline."""
import numpy as np
from scipy.optimize import linprog
from link_model import CORES, BANKS, path, load
from collections import defaultdict

pairs = [(c, b) for c in CORES for b in BANKS]
links = {}
A0 = defaultdict(lambda: defaultdict(float))  # link -> var -> coef for NoC1 share s (NoC0 gets 1-s)
const = defaultdict(float)
for k, (c, b) in enumerate(pairs):
    e0, e1 = BANKS[b]
    for l in path(e0, c, 0):
        const[l] += 1.0
        A0[l][k] -= 1.0
    for l in path(e1, c, 1):
        A0[l][k] += 1.0
all_links = sorted(set(const) | set(A0))
n = len(pairs)
# vars: s_0..s_{n-1}, t ; minimize t ; const + A s <= t
A = np.zeros((len(all_links), n + 1))
bvec = np.zeros(len(all_links))
for i, l in enumerate(all_links):
    for k, v in A0[l].items():
        A[i, k] = v
    A[i, n] = -1
    bvec[i] = -const[l]
cost = np.zeros(n + 1)
cost[n] = 1
res = linprog(cost, A_ub=A, b_ub=bvec, bounds=[(0, 1)] * n + [(0, None)], method="highs")
print("LP min max-link:", round(res.x[n], 1), "(split 132.0)")
s = res.x[:n]
port = defaultdict(float)
for k, (c, b) in enumerate(pairs):
    port[(b, 1)] += s[k]
    port[(b, 0)] += 1 - s[k]
print("ports", {k: round(v, 1) for k, v in sorted(port.items())})
