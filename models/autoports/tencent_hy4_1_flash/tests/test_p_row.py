# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill's sliding-window attention: does the ring row at start - 512, one older than any token of the chunk may see, change the result, and how?

  python -u -m models.autoports.tencent_hy4_1_flash.tests.test_p_row ref layer:start,..          (host: inputs and results of test_p_swa.py)
  python -u -m models.autoports.tencent_hy4_1_flash.tests.test_p_row layer layer:start,..        (tools/djob.sh)
  python -u -m models.autoports.tencent_hy4_1_flash.tests.test_p_row model text begin end step   (tools/djob.sh)
  python -u -m models.autoports.tencent_hy4_1_flash.tests.test_p_row turns text begin,begin,..   (tools/djob.sh)

layer: one stage, 512 tokens of mixed4k, all from the same state but for one row of the ring:
  row start - 512:  another token's row; zeros; all values of the other sign; times 100
  row start - 511:  the other sign (the control: seen by the first token and by no other, so exactly that token has to change)
with K as served (bfp8, the 16 tokens of a tile's face row on one exponent) and with K as bf16 (this test only). The other sign keeps every
exponent of bfp8, so it tells the two apart: a mask that leaks shows it, a shared exponent does not.
  LEAK              the first token alone, or anything under the other sign or under bf16
  SHARED EXPONENT   only tokens start .. start + 14, only under bfp8, and not under the other sign
Fails on a leak, on any other token that changes, or if the control does not show exactly the first token.
Also: the error of the unchanged run against the fp32 golden, tokens start .. start + 14 beside the others.
model: turns of 512 tokens at begin, begin + step, .. up to end, whole model; the logits behind each, once with the row as the server has it
(fresh) and once with the row that the decode step at start + 512 wrote there: KL between the two, KL of each from fp32, the first
choice, and where the largest difference of a logit lies. Reports only.
turns: the same for single turns; the text is repeated as often as needed, as test_p_turn.py does. For scale, also the turn read as two
chunks of 256 in place of one of 512: another order of the same sums, with nothing overwritten."""
import sys, time, zlib
import numpy as np

T = 512
TEXT = "mixed4k"
parse = lambda a: [tuple(map(int, c.split(":"))) for c in a.split(",")]


def ref(cases):
    """test_p_swa.reference for any layer: the stage values of layers that have none in the goldens are computed from the golden residual"""
    from models.autoports.tencent_hy4_1_flash.ref import goldens, hy_ref
    from models.autoports.tencent_hy4_1_flash.tests import test_p_swa as S
    import torch

    torch.set_num_threads(4)
    have, kept = goldens.Golden.stage, {}

    def stage(g, layer, name):
        if layer in goldens.STAGE_LAYERS:
            return have(g, layer, name)
        if layer not in kept:
            r, cap = hy_ref.HyRef(), {}
            assert not r.c.dsa[layer] and layer not in r.c.eng_layers
            sq = hy_ref.Seq(g.tokens, cap=lambda l, n, x: cap.__setitem__(n, x.clone()) if n != "q" else None, stages=[layer])
            with torch.no_grad():
                p = f"model.layers.{layer}."
                _, h = r.hc(g.resid_in(layer), p + "hc_attn_layer.hc_pre.", "attn_hc", r._cap(sq, layer))
                cap["attn_in"] = h = hy_ref.rms(h, r.w(p + "input_layernorm.weight"), r.c.eps)
                r.attention(layer, sq, h, r._cap(sq, layer))
            kept[layer] = cap
        return kept[layer][name]

    goldens.Golden.stage = stage
    g = goldens.Golden(TEXT)
    for layer, start in cases:
        d = S.reference(layer, T, start, start + T, TEXT)
        e = np.sqrt(((d["want"] - d["gold"]).astype(np.float64) ** 2).sum((1, 2)) / (d["gold"].astype(np.float64) ** 2).sum((1, 2)))
        print(f"RES ref layer {layer} start {start}: the dequantised weights alone against the golden, per token: median {np.median(e):.4f} max {e.max():.4f}", flush=True)


def layer(cases):
    from models.autoports.tencent_hy4_1_flash.tests import test_p_swa as S
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, swa

    refs, log, bad = {c: S.reference(c[0], T, c[1], c[1] + T, TEXT) for c in cases}, [], []
    S.print = lambda *a, **k: log.append(" ".join(map(str, a)))
    swa.TK = swa.T16
    size = S.l1_size(T)
    swa.TK = swa.T8
    fixed, rel = {}, lambda a, b: np.sqrt(((a - b).astype(np.float64) ** 2).sum((1, 2)) / (b.astype(np.float64) ** 2).sum((1, 2)))
    with mesh() as m:
        st = D.Stage(m, size + 4096)
        st.write(np.zeros((4, 110, size // 4 + 1024), np.uint32))
        for (l, start), r in refs.items():
            at = start - 512 - max(0, start - 1024)  # the row in r["lat"], r["kr"]

            def change(row, f):
                out = dict(r, lat=r["lat"].copy(), kr=r["kr"].copy())
                for k in ("lat", "kr"):
                    out[k][row] = f(out[k])
                return out

            ways = {
                "unchanged": r,
                "again": r,
                "another token": change(at, lambda x: x[at + 212]),
                "zeros": change(at, lambda x: 0 * x[at]),
                "other sign": change(at, lambda x: -x[at]),
                "times 100": change(at, lambda x: 100 * x[at]),
                "CONTROL start - 511, other sign": change(at + 1, lambda x: -x[at + 1]),
            }
            for tk, k in ((swa.T8, "bfp8"), (swa.T16, "bf16")):
                got = {}
                for name, x in ways.items():
                    swa.TK = tk
                    ok = S.case(m, st, size, fixed, x, l, T, start, start + T, TEXT)
                    swa.TK = swa.T8
                    got[name] = np.load(f"{S.WORK}/out_{l}_{T}_{start}_{start + T}_{TEXT}.npy")
                    if [o for o in ok if o != "values"] or (ok and name in ("unchanged", "again")):
                        bad.append((l, start, k, name, ok))
                        print("RES FAIL", l, start, k, name, ok, *log[-40:], sep="\n", flush=True)
                base = got["unchanged"]
                e, w = rel(base, r["gold"]), rel(base, r["want"])
                print(
                    f"RES layer {l} start {start} K {k}: error of the unchanged run, tokens 0-14 | the others: against the golden median {np.median(e[:15]):.5f} | {np.median(e[15:]):.5f}, "
                    f"max {e[:15].max():.5f} | {e[15:].max():.5f}; against fp64 on the same weights median {np.median(w[:15]):.5f} | {np.median(w[15:]):.5f}, max {w[:15].max():.5f} | {w[15:].max():.5f}",
                    flush=True,
                )
                for name, x in list(got.items())[1:]:
                    hit = np.flatnonzero((x != base).any((1, 2)))
                    d, h = rel(x, base), rel(x, r["want"])
                    if name == "again":
                        verdict, good = "equal" if not len(hit) else "REPEAT DIFFERS", not len(hit)
                    elif name.startswith("CONTROL"):
                        good = hit.tolist() == [0]
                        verdict = "seen, first token only" if good else "THE TEST DOES NOT SEE A LEAK AS IT SHOULD"
                    elif not len(hit):
                        verdict, good = "nothing changes", True
                    else:
                        good = k == "bfp8" and name != "other sign" and hit.max() < 15 and len(hit) > 1
                        verdict = "SHARED EXPONENT" if good else "LEAK" if hit.tolist() == [0] or k == "bf16" or name == "other sign" else "NEITHER"
                    if not good:
                        bad.append((l, start, k, name, verdict))
                    print(
                        f"RES layer {l} start {start} K {k}, {name}: {verdict}; tokens changed {hit.tolist() if len(hit) < 20 else (len(hit), int(hit.min()), int(hit.max()))}"
                        + (f"; change per token {[float(f'{v:.2g}') for v in d[hit][:16]]}; error against fp64 of these: before {np.median(w[hit]):.5f}, now {np.median(h[hit]):.5f}" if len(hit) else ""),
                        flush=True,
                    )
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


def model(text, begin, end, step, single=()):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tests.test_p_ab import SIZE, SIZES
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
    from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
    from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
    from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
    from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    ck, tab, g = Checkpoint(), E.Tables(), Golden(text)
    own = np.asarray(g.tokens)
    ids = np.r_[[120002, 120002], np.tile(own, -(-(end + 4) // len(own)))[: end + 4]].astype(np.int32)
    where = {int(p): i for i, p in enumerate(g.logit_positions())} if end < len(own) else {}
    logits = g.logits()

    def logp(x):
        x = np.asarray(x, np.float64).reshape(-1)
        x = x - x.max()
        return x - np.log(np.exp(x).sum())

    kl = lambda p, q: float((np.exp(p) * (p - q)).sum())
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=max(256, end // 256 + 18), arena=arena)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 1)[: u.d.table.shape[1]])
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        p, snaps = Prefill(m, ck, W, tab, u.d, arena, SIZES), Snapshots(u.d, 1)
        u.capture()
        arena.now = None
        p.capture()

        def chunks(at, n, most=0):
            arena.now = None
            p._load()
            i = 0
            while at < n:
                k = most or p.take(n - at, at)
                p.chunk(0, ids[at : at + k + 2], at, k)
                at, i = at + k, i + 1
                if i % 16 == 0:
                    ttnn.synchronize_device(m)
            ttnn.synchronize_device(m)

        def turn(a, most=0):
            """512 tokens at a, then the decode step at a + 512, whose row lands where a - 512 was"""
            chunks(a, a + 512, most)
            u.force(ids[a + 512 : a + 515], a + 512)
            u.step()
            return u.d.read_logits().copy()

        if not single:
            chunks(0, begin)
        rows = []
        for a in single or range(begin, end - 512 + 1, step):
            if single:
                chunks(0, a)
            snaps.save(0, 0)
            x = turn(a)
            y = turn(a)
            snaps.load(0, 0)
            z = turn(a)
            small = None
            if single:
                snaps.load(0, 0)
                small = turn(a, 256)
            P, Q, n = logp(x), logp(y), a + 512
            d = np.abs(x.astype(np.float64) - y).reshape(-1)
            i, order = int(d.argmax()), np.argsort(-P)
            rank, middle = int(np.flatnonzero(order == i)[0]), abs(np.median((y - x).reshape(-1).astype(np.float64)))
            likely = P > np.log(1e-3)
            row = [kl(P, Q)]
            s = f"RES {text} {a}+512: fresh against the overwritten row: KL {row[0]:.5f}, first choice {'same' if P.argmax() == Q.argmax() else 'OTHER'} (p {np.exp(P.max()):.3f} -> {np.exp(Q[P.argmax()]):.3f}); largest difference of a logit {d[i]:.2f} at the token of rank {rank} (p {np.exp(P[i]):.1e} -> {np.exp(Q[i]):.1e}), median shift of all {middle:.2f}; largest change of log p among the {likely.sum()} tokens over 0.001: {np.abs(P - Q)[likely].max():.3f}; restored row gives fresh again: {np.array_equal(x, z)}"
            if n in where:
                R = logp(logits[where[n]])
                row += [kl(R, P), kl(R, Q)]
                s += f"; KL from fp32: fresh {row[1]:.5f}, overwritten {row[2]:.5f}"
            if single:
                V, e = logp(small), np.abs(x.astype(np.float64) - small).reshape(-1)
                j = int(e.argmax())
                s += f"; FOR SCALE two chunks of 256: KL {kl(P, V):.5f}, first choice {'same' if P.argmax() == V.argmax() else 'OTHER'}, largest difference {e[j]:.2f} at rank {int(np.flatnonzero(order == j)[0])} (p {np.exp(P[j]):.1e})"
                s += f"; checksums {zlib.crc32(np.ascontiguousarray(x).tobytes()):08x} and {zlib.crc32(np.ascontiguousarray(y).tobytes()):08x}; largest logit {x.max():.2f}, spread of all (1 % to 99 %) {np.quantile(x, 0.01):.1f} to {np.quantile(x, 0.99):.1f}"
            rows.append(row)
            print(s, flush=True)
            snaps.load(0, 0)
            ttnn.synchronize_device(m)
            if not single:
                chunks(a, a + step)
        t = np.array(rows)
        print(f"RES SUMMARY {text}: {len(t)} turns, median and mean KL: " + ", ".join(f"{k} {np.median(t[:, j]):.5f} {t[:, j].mean():.5f}" for j, k in enumerate(("fresh to overwritten", "fp32 to fresh", "fp32 to overwritten")[: t.shape[1]])))
        u.close()


if __name__ == "__main__":
    t0, a = time.time(), sys.argv[1:]
    if a[0] == "model":
        model(a[1], *map(int, a[2:5]))
    elif a[0] == "turns":
        b = tuple(map(int, a[2].split(",")))
        model(a[1], 0, max(b) + 512, 0, b)
    else:
        {"ref": ref, "layer": layer}[a[0]](parse(a[1]))
