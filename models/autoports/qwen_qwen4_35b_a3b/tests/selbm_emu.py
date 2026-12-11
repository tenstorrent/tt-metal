# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU check of qsa_pf_selt2.cpp QSA_PF_SELBM logic: select_row_long vs the block-maximum prefilter (numpy port) over
adversarial score patterns x row lengths; asserts the same tau, gcut and bits wherever the prefilter applies."""
# CPU port of qsa_pf_selt2.cpp select_row_long vs select_row_bm (QSA_PF_SELBM): same tau, gcut, bits?
import numpy as np

TOPK, CC = 512, 8192


def nk(k):
    return np.where(k & 0x80000000, 0, k).astype(np.uint64)


def top_bin(h, nb, need):
    b = nb - 1
    while h[b] < need:
        need -= h[b]
        b -= 1
    return b, need


def ref(keys):  # select_row_long semantics (stable top-512: larger key, ties lower index)
    k = nk(keys)
    cg = len(k)
    order = sorted(range(cg), key=lambda g: (-int(k[g]), g))[:TOPK]
    bits = np.zeros(cg, bool)
    bits[order] = True
    last = order[-1]
    return int(k[last]), bits


def long_(keys):
    k = nk(keys)
    h = np.bincount((k >> 16).astype(np.int64), minlength=65536)
    need = TOPK
    b1 = int((k >> 16).max())
    while h[b1] < need:
        need -= h[b1]
        b1 -= 1
    c = k[(k >> 16) == b1]
    g = np.nonzero((k >> 16) == b1)[0]
    h8 = np.bincount(((c >> 8) & 0xFF).astype(np.int64), minlength=256)
    d1, need = top_bin(h8, 256, need)
    sel = (c >> 8) == ((b1 << 8) | d1)
    h8b = np.bincount((c[sel] & 0xFF).astype(np.int64), minlength=256)
    d2, need = top_bin(h8b, 256, need)
    tau = (b1 << 16) | (d1 << 8) | d2
    gcut = g[c == tau][need - 1]
    bits = (k > tau) | ((k == tau) & (np.arange(len(k)) <= gcut))
    return tau, gcut, bits


def bm_(keys):
    k = nk(keys)
    cg = len(k)
    nbk = (cg + 31) // 32
    if nbk < TOPK:
        return None
    pad = np.zeros(nbk * 32, np.uint64)
    pad[:cg] = k
    bm = pad.reshape(nbk, 32).max(1)
    h = np.bincount((bm >> 16).astype(np.int64), minlength=65536)
    bt, cum = int((bm >> 16).max()), 0
    while True:
        cum += h[bt]
        if cum >= TOPK:
            break
        bt -= 1
    need = TOPK - (cum - h[bt])  # block maxima still needed from bin bt
    hb = np.bincount(((bm[(bm >> 16) == bt] >> 8) & 0xFF).astype(np.int64), minlength=256)
    db, _ = top_bin(hb, 256, need)
    t = (bt << 16) | (db << 8)
    sg = np.nonzero(k >= t)[0]
    if len(sg) > 16384:
        return "overflow"
    sk = k[sg]
    h = np.bincount((sk >> 16).astype(np.int64), minlength=65536)
    need = TOPK
    b1 = int((sk >> 16).max())
    while h[b1] < need:
        need -= h[b1]
        b1 -= 1
    m = (sk >> 16) == b1
    h8 = np.bincount(((sk[m] >> 8) & 0xFF).astype(np.int64), minlength=256)
    d1, need = top_bin(h8, 256, need)
    m2 = (sk >> 8) == ((b1 << 8) | d1)
    h8b = np.bincount((sk[m2] & 0xFF).astype(np.int64), minlength=256)
    d2, need = top_bin(h8b, 256, need)
    tau = (b1 << 16) | (d1 << 8) | d2
    gcut = sg[sk == tau][need - 1]
    bits = np.zeros(cg, bool)
    s = (sk > tau) | ((sk == tau) & (sg <= gcut))
    bits[sg[s]] = True
    return tau, gcut, bits


rng = np.random.default_rng(0)


def f2k(x):
    return np.asarray(x, np.float32).view(np.uint32)


pats = {
    "normal": lambda n: f2k(np.abs(rng.standard_normal(n)) * 3),
    "relu_sparse": lambda n: f2k(np.maximum(rng.standard_normal(n) - 2.5, 0)),
    "heavy_ties": lambda n: f2k(rng.integers(0, 40, n).astype(np.float32)),
    "one_bin": lambda n: f2k(1.0 + rng.random(n).astype(np.float32) * 2**-8),
    "negzero": lambda n: np.where(
        rng.random(n) < 0.3, np.uint32(0x80000000), f2k(np.abs(rng.standard_normal(n)))
    ).astype(np.uint32),
    "clustered": lambda n: f2k(
        np.repeat(rng.random(n // 32 + 1) * 10, 32)[:n] + rng.random(n).astype(np.float32) * 0.01
    ),
    "periodic37": lambda n: f2k(np.tile(rng.random(37).astype(np.float32), n // 37 + 1)[:n]),
    "rising": lambda n: f2k(np.arange(n, dtype=np.float32)),
}
stats = {}
for name, gen in pats.items():
    for cg in (513, 16384, 16400, 20480, 40000, 65536, 131072, 262143):
        keys = gen(cg).astype(np.uint32)
        t0, g0, b0 = long_(keys)
        tr, br = ref(keys)
        assert np.array_equal(b0, br), (name, cg, "long != stable top-512")
        r = bm_(keys)
        st = "n/a" if r is None else "overflow" if isinstance(r, str) else "used"
        if st == "used":
            t1, g1, b1 = r
            assert (t0, g0) == (t1, g1) and np.array_equal(b0, b1), (name, cg)
        stats.setdefault(name, []).append(st if st != "used" else int((nk(keys) >= 0).sum()) and "used")
for k, v in stats.items():
    print(k, v)


# QSA_PF_SELBM_HINT: any threshold t > 0 that >= 512 keys reach (and <= 16384 do) gives the same selection
def from_list(k, t):
    sg = np.nonzero(k >= t)[0]
    if not (TOPK <= len(sg) <= 16384):
        return None
    sk = k[sg]
    h = np.bincount((sk >> 16).astype(np.int64), minlength=65536)
    need = TOPK
    b1 = int((sk >> 16).max())
    while h[b1] < need:
        need -= h[b1]
        b1 -= 1
    m = (sk >> 16) == b1
    h8 = np.bincount(((sk[m] >> 8) & 0xFF).astype(np.int64), minlength=256)
    d1, need = top_bin(h8, 256, need)
    m2 = (sk >> 8) == ((b1 << 8) | d1)
    h8b = np.bincount((sk[m2] & 0xFF).astype(np.int64), minlength=256)
    d2, need = top_bin(h8b, 256, need)
    tau = (b1 << 16) | (d1 << 8) | d2
    gcut = sg[sk == tau][need - 1]
    bits = np.zeros(len(k), bool)
    s_ = (sk > tau) | ((sk == tau) & (sg <= gcut))
    bits[sg[s_]] = True
    return tau, gcut, bits


nh = 0
for name, gen in pats.items():
    for cg in (513, 16384, 65536):
        keys = gen(cg).astype(np.uint32)
        k = nk(keys)
        t0, g0, b0 = long_(keys)
        for t in (
            set(int(v) for v in np.quantile(k[k > 0], [0.5, 0.9, 0.97, 0.99, 0.995]) if v > 0) if (k > 0).any() else []
        ):
            r = from_list(k, t)
            if r is not None:
                nh += 1
                assert (t0, g0) == (r[0], r[1]) and np.array_equal(b0, r[2]), (name, cg, t)
print(f"hint thresholds checked: {nh}")
print("ALL EQUAL")
