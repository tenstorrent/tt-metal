"""The device sampler's distribution: many draws from one set of logits, against softmax(logits / T) and against the host's copy of its
arithmetic (ref/sampler.cpp). The program is the decode step without layers, embedding -> LM head, with the kernels, reloads and seeds
of the served one. Final hidden states of real text positions (goldens) stand in as embedding rows, so the logits are real ones; every
step is forced to the same token, at a new position and with a new seed.

  python tests/test_sampler.py collect FILE.npz     on the boards (tools/djob.sh): one-user and 16-user program, about 200000 draws
  python tests/test_sampler.py check FILE.npz       on the host: every draw equal to the host's, chi-square, excess surprise in nats"""
import ctypes, os, sys, time
import numpy as np

TEXT, POSITIONS, ROWS, FLAT = "own_quantum", (3035, 2811, 3915), (119001, 119002, 119003), 74116  # FLAT: an ordinary token, its logits here are nearly equal
T16 = np.r_[np.full(13, 0.9), 0.6, 1.2, 0.0]  # by row; the one-user program: 0.9
VOCAB = 120832


def collect(path):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.decode import program as one
    from models.autoports.tencent_hy4_1_flash.tt.decode16 import program as six
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    ck, g, emb_name = Checkpoint(), Golden(TEXT), "model.embed_tokens.weight"
    n0 = ck.raw("model.layers.0.input_layernorm.weight").float()
    e = g.final_hidden()[list(POSITIONS)] / n0  # behind the program's norm: the hidden state, divided by r
    r = e.pow(2).mean(1).sqrt().numpy().astype(np.float64)
    emb = ck.raw(emb_name).clone()
    emb[list(ROWS)] = (e / torch.from_numpy(r)[:, None].float()).to(emb.dtype)

    class Changed:
        def raw(self, n):
            return emb if n == emb_name else ck.raw(n)

        def __getattr__(self, n):
            return getattr(ck, n)

    rng, out = np.random.default_rng(7), {}
    states = [(t, 1 / v) for t, v in zip(ROWS, r)] + [(FLAT, 1.0)]  # token, factor of the temperature
    with mesh("FABRIC_1D_RING", trace=60_000_000) as m:
        w = Weights(m, Changed())
        for name, lib, users, ring in (("one", one, 1, 1024), ("sixteen", six, 16, 256)):
            t0, items = time.time(), [(one.START, 0), (one.HEAD, 42)]
            d = one.Decode(m, w.ck, items, weights=w, bail=60_000_000) if users == 1 else six.Decode16(m, w.ck, items, weights=w, bail=60_000_000)
            d.upload()
            core, trace, feed = d.ix[d.r.root if users == 1 else d.r.hub], None, 0
            hist = lambda: ttnn.to_torch(ttnn.get_device_tensors(d.l1)[0]).numpy().reshape(110, -1)[core, lib.M.HIST // 4 :][: ring * users].astype(np.int64).reshape(ring, users)
            for s, (token, f) in enumerate(states):
                T = (T16 if users == 16 else np.array([0.9])) * f
                got = []
                for b in range((8 if users == 16 else 12) if token != FLAT else 4):
                    pos, seed = rng.integers(0, 1 << 20, (ring, users)), rng.integers(0, 1 << 63, (ring, users))
                    at = np.zeros(ring, np.int64)
                    for i in range(ring):
                        feed += 1
                        at[i] = feed % ring
                        if users == 1:
                            d.reload(token, int(pos[i, 0]), feed, 0, float(T[0]), int(seed[i, 0]))
                        else:
                            d.reload([token] * 16, pos[i], feed, None, T, seed[i])
                        if trace is None:
                            d.run()
                            bad = d.stuck(d.read())
                            if bad:
                                sys.exit(f"RES FAIL {name}: step {feed} stuck: {bad[:6]}")
                            if feed == 2:
                                trace = ttnn.begin_trace_capture(m, cq_id=0)
                                d.run()
                                ttnn.end_trace_capture(m, trace, cq_id=0)
                        else:
                            ttnn.execute_trace(m, trace, cq_id=0, blocking=False)
                        if i % 64 == 63:
                            ttnn.synchronize_device(m)
                    got.append((hist()[at], pos + 1, seed))  # the token sampled at the position behind
                out[f"{name}_{s}_token"], out[f"{name}_{s}_pos"], out[f"{name}_{s}_seed"] = (np.concatenate(v) for v in zip(*got))
                out[f"{name}_{s}_T"], out[f"{name}_{s}_logits"] = T, d.read_logits().reshape(users, -1)
                print(f"RES {name}, state {s}: {out[f'{name}_{s}_token'].size} draws, {time.time() - t0:.1f} s", flush=True)
            mem = d.read()
            same = (mem[:, core, lib.M.HIST // 4 :][:, : ring * users] == mem[:1, core, lib.M.HIST // 4 :][:, : ring * users]).all()
            stuck = d.stuck(mem)
            print(f"RES {name}: tokens the same on all chips {bool(same)}, waits that gave up {len(stuck)}", flush=True)
            if stuck or not same:
                sys.exit("RES FAIL")
            ttnn.release_trace(m, trace)
            ttnn.deallocate(d.l1)
        want = g.logits()[np.searchsorted(g.logit_positions(), POSITIONS)]
        for s in range(3):
            v = out[f"one_{s}_logits"][0] * r[s]
            print(f"RES state {s}: logits against fp32, largest difference {np.abs(v - want[s]).max():.3f}")
    np.savez(path, **out)
    print("RES collected", path)


def check(path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ref"))
    from sampler_check import chi2, lib, ptr

    L, z, ok = lib("off"), np.load(path), True
    L.draws_one.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p] * 6 + [ctypes.c_int]
    groups = {}
    for name in ("one", "sixteen"):
        for s in range(4):
            k = f"{name}_{s}_"
            tok, pos, seed, T, lg = (z[k + v] for v in ("token", "pos", "seed", "T", "logits"))
            rows = np.flatnonzero(T > 0)
            if (lg.view(np.uint32) != lg[:1].view(np.uint32)).any():
                ok = False
                print(f"{name} state {s}: the rows' logits differ")
            for u in np.flatnonzero(T == 0):
                good = (tok[:, u] == lg[u].argmax()).all()
                ok &= bool(good)
                print(f"{name} state {s}: greedy row {'ok' if good else 'WRONG'}")
            a, p, q = tok[:, rows].reshape(-1), pos[:, rows].reshape(-1).astype(np.int64), seed[:, rows].reshape(-1).astype(np.uint64)
            inv = np.broadcast_to((1 / T[rows]).astype(np.float32), tok[:, rows].shape).reshape(-1).copy()
            x, mine, ref, gap = lg[0].astype(np.float32).copy(), np.zeros(len(a), np.int32), np.zeros(len(a), np.int32), np.zeros(len(a))
            L.draws_one(ptr(x), VOCAB, len(a), ptr(inv), ptr(q), ptr(p), ptr(mine), ptr(ref), ptr(gap), 6)
            other = a != mine
            ok &= bool((gap[other] < 1e-4).all())
            print(f"{name} state {s}: {len(a)} draws, not the host's token: {other.sum()}" + (f", the host's lead there up to {gap[other].max():.1e}" if other.any() else ""))
            for t in np.unique(inv):
                c = inv == t
                lp = x.astype(np.float64) * t
                lp -= lp.max()
                lp -= np.log(np.exp(lp).sum())
                pr = np.exp(lp)
                H = -(pr * lp).sum()
                sd = ((pr * lp**2).sum() - H**2) ** 0.5
                n, order = np.bincount(a[c], minlength=VOCAB).astype(float), np.argsort(-pr)
                stat = chi2(n[order], c.sum() * pr[order])
                chip = chi2(n.reshape(-1, 64 * 59).sum(1), c.sum() * pr.reshape(-1, 64 * 59).sum(1)) if s == 3 else None  # 32 stretches of the vocabulary
                groups.setdefault((s, float(t)), []).append((c.sum(), (-lp[a[c]] - H).sum(), sd, stat))
                print(f"   1/T {t:7.3f}: entropy {H:6.3f}  chi-square {stat[0]:.0f} for {stat[1]}, z {stat[2]:+.2f}" + (f"; by stretch of the vocabulary {chip[0]:.0f} for {chip[1]}, z {chip[2]:+.2f}" if chip else "")
                      + f"  excess {(-lp[a[c]] - H).mean():+.5f} +- {sd / c.sum() ** 0.5:.5f}")  # fmt: skip
                ok &= abs(stat[2]) < 4 and (chip is None or abs(chip[2]) < 4)
    real = [v for (s, _), g in groups.items() if s < 3 for v in g]
    n, x, v = sum(r[0] for r in real), sum(r[1] for r in real), sum(r[0] * r[2] ** 2 for r in real)
    print(f"real logits, all: {n} draws, excess {x / n:+.5f} +- {v**0.5 / n:.5f} nats, z {x / v**0.5:+.2f}")
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    dict(collect=collect, check=check)[sys.argv[1]](sys.argv[2])
