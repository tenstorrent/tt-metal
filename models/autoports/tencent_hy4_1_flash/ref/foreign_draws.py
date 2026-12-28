"""Does the device sampler's arithmetic (sampler.cpp, shown equal to the boards draw by draw in tests/test_sampler.py) draw tokens in a foreign script as often as softmax(logits / 0.9) says?
Host only, fp32 logits of own_*. Also by probability of the drawn token: below 1e-5, 1e-6, 1e-7, 1e-8. usage: python ref/foreign_draws.py WORK SEEDS THREADS
Rule, before the first number: each count within 3 standard errors (sqrt of the expected count) of its expectation, else the sampler has a fault in its tail."""
import sys, time
import numpy as np
from foreign_script import F, T, tok
from sampler_check import lib, ptr

W, SEEDS, TH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
L, rng = lib("off"), np.random.default_rng(28)
r = np.zeros(6); L.all_noise(ptr(r), TH)
print(f"noise over all 2^31 uniforms: largest error {r[0]:.2e} at {r[1] * 2**-31:.9f}; mean {r[2]:.7f} exact {r[4]:.7f}", flush=True)
cuts, ids = np.array([1e-5, 1e-6, 1e-7, 1e-8]), None
seen, want, n = np.zeros(5), np.zeros(5), 0
for t in ("own_chem", "own_quantum", "own_phys", "own_bio"):
    g, t0 = f"{W}/goldens/{t}/", time.time()
    lg = np.load(g + "logits.npy", mmap_mode="r"); pos = np.load(g + "logit_positions.npy")
    if ids is None:
        ids = np.zeros(lg.shape[1], bool); ids[[i for i in range(lg.shape[1]) if F.search(tok.decode([i]))]] = True
    for i in range(0, len(pos), 512):
        z, at = np.array(lg[i:i + 512], np.float32), (pos[i:i + 512] + 1).astype(np.int64)
        p = np.exp(z / T - (z / T).max(1, keepdims=True), dtype=np.float32); p /= p.sum(1, keepdims=True)
        want += SEEDS * np.array([p[:, ids].sum(dtype=np.float64)] + [np.where(p < c, p, 0).sum(dtype=np.float64) for c in cuts])
        for _ in range(SEEDS):
            out, ref = np.zeros((2, len(z)), np.int32)
            L.draws(ptr(z), *z.shape, np.float32(1 / T), int(rng.integers(0, 2**63)), ptr(at), ptr(out), ptr(ref), TH)
            q = p[np.arange(len(z)), out]
            seen += [ids[out].sum()] + [(q < c).sum() for c in cuts]
        n += SEEDS * len(z)
    print(f"{t}: {n} draws so far, {time.time() - t0:.0f} s; foreign: seen {seen[0]:.0f}, expected {want[0]:.1f}", flush=True)
for name, s, w in zip(["foreign script"] + [f"p below {c:.0e}" for c in cuts], seen, want):
    print(f"{name:16s} seen {s:7.0f}  expected {w:9.1f}  z {(s - w) / w**0.5:+.2f}")
print("PASS" if (np.abs(seen - want) <= 3 * np.sqrt(want) + 1).all() else "FAIL")
