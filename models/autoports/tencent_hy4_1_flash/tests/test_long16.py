# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Accuracy of the 16-user program at 131,072 tokens: own_131k, 640 tokens the served model wrote behind a prompt of 130,432, against fp32 of the whole text.

  HY41_BAIL=300000000 python tests/test_long16.py [without]     (tools/djob.sh; tables in RAM)
  LONG16=own_131k_b ...                  the second text instead: 3,072 tokens behind 127,999, the bounds are the same. Fixed with the text (REPORT.md): one run, all positions
  python tests/test_long16.py score      no boards: the kept logits (<work>/long16) once more, against the reference as it is now

As served (tt/backend.py): the prompt read by prefill in calls of 2048, its last token and the model's own ones through decode, forced. First the one-user
program (not with `without`), then the prompt read again and the 16-user program: rows 2 and 11, two slots with a prompt read each, row 11 five steps
later, beside 14 rows of other texts at 0 to 36,000 tokens. Row 2 is scored, row 11 must have the same logits bit for bit, and the programs are compared in pairs."""
import json, os, sys, time
from pathlib import Path

import numpy as np

from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import ROOT, Golden

NAME, A, B, LATE = os.environ.get("LONG16", "own_131k"), 2, 11, 5
STEPS = {"own_131k": 640, "own_131k_b": 3072}[NAME]
MAX_KL, MIN_TOP1 = 0.020, 95.0
OUT = Path(ROOT).parent / ("long16" if NAME == "own_131k" else f"long16_{NAME}")


def interval(d, block=64):
    """95 % of the mean, over blocks of neighbours"""
    m = np.array([b.mean() for b in np.array_split(np.asarray(d, float), max(2, len(d) // block))])
    return 1.96 * m.std(ddof=1) / np.sqrt(len(m))


def others(ids):
    """14 x (text, tokens read by prefill)"""
    own = lambda t: np.asarray(Golden(t).tokens)
    out = [(own("own_swe32k"), 36000), (own("long32k"), 32400), (own("own_chem"), 3500), (own("own_quantum"), 3400), (own("own_bio"), 800)]
    for i, n in enumerate((17000, 9000, 4500, 2300, 2040, 1500, 600, 100, 0)):
        out.append((ids[18000 + 11000 * i :][: n + STEPS + LATE + 8], n))
    for i, (t, n) in enumerate(out):  # with more steps some texts end too early: they begin further in front, or are parts of the long one
        if len(t) < n + STEPS + LATE:
            room = len(t) - STEPS - LATE - 8
            out[i] = (t, room) if room > 0 else (ids[5000 + 7000 * i :][: n + STEPS + LATE + 8], n)
    return out


def texts():
    """rows: [(ids with two pads in front, tokens read by prefill)], and the reference's rows for the positions of the steps"""
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID

    g = Golden(NAME)
    ids, at = np.asarray(g.tokens).astype(np.int32), np.asarray(g.logit_positions())
    keep = np.flatnonzero(metrics.target_mask(g.score_mask, at))
    pos = at[keep]
    P = int(pos[0])
    assert (pos == P + np.arange(STEPS)).all() and P + STEPS < len(ids), "the reference has every one of the model's tokens, in order"
    ref = np.array(g.logits()[keep])
    assert np.isfinite(ref).all() and ref.shape == (STEPS, 120832)
    rows, rest = [None] * 16, others(ids)
    for u in range(16):
        t, n = (ids, P) if u in (A, B) else rest.pop(0)
        rows[u] = (np.r_[[PAD_ID, PAD_ID], t].astype(np.int32), n)
        assert len(t) >= n + STEPS + LATE or u in (A, B), (u, len(t), n)
    return rows, P, ref


def read(b, slot, hist, n, t0):
    for at in range(0, n, 2048):
        e = min(n, at + 2048)
        b.prefill(slot, hist[at : e + 2], at, e, "none", None)
        if at % 65536 == 0:
            print(f"slot {slot}: position {at} of {n}, {time.time() - t0:.0f} s", flush=True)


def reload(rows, pos, slot):
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, Reload

    last3 = [h[p : p + 3] if p >= 0 else [PAD_ID] * 3 for (h, _), p in zip(rows, pos)]
    return Reload(np.array([s if p >= 0 else -1 for s, p in zip(slot, pos)], np.int32), np.array(pos, np.int32), np.array(last3, np.int32), [GREEDY] * len(pos))


def run(b, rows, P, slot, one, sync=lambda: None):
    """-> logits of the one-user program (or None), of row A, steps at which row B differs from row A, rows compared"""
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep

    t0, free = time.time(), 1
    for u, (h, n) in enumerate(rows):
        k = -(-(n + STEPS + LATE + 1) // 256)
        b.write_pages(slot[u], 0, np.r_[np.arange(free, free + k), 0])
        free += k
    single = None
    if one:
        read(b, slot[A], rows[A][0], P, t0)
        single = np.zeros((STEPS, 120832), np.float32)
        for k in range(STEPS):
            single[k] = b.decode(DecodeStep(1, "logits", reload([rows[A]], [P + k], [slot[A]])))["out"][0]
            if k == 0:
                print(f"RES one user: {P} tokens read and one step, {time.time() - t0:.0f} s", flush=True)
        print(f"RES one user: {STEPS} steps, {time.time() - t0:.0f} s", flush=True)
    for u, (h, n) in enumerate(rows):
        read(b, slot[u], h, n, t0)
    sync()
    print(f"RES 16 prompts read, {time.time() - t0:.0f} s", flush=True)
    got, differ, compared, held = np.zeros((STEPS, 120832), np.float32), [], 0, 0
    for k in range(STEPS + LATE):
        pos = [n + k for _, n in rows]
        pos[A], pos[B] = (P + v if 0 <= v < STEPS else -1 for v in (k, k - LATE))
        x = b.decode(DecodeStep(16, "logits", reload(rows, pos, slot)))["out"]
        if k < STEPS:
            got[k] = x[A]
        if k >= LATE:
            compared += 1
            if (x[B] != got[k - LATE]).any():
                differ.append((k - LATE, float(np.abs(x[B] - got[k - LATE]).max())))
        held += int(np.isfinite(x[[u for u in range(16) if pos[u] >= 0]]).all())
        if k % 128 == 127:
            print(f"RES step {k + 1} of 16 users, {time.time() - t0:.0f} s, {len(differ)} of {compared} rows differ", flush=True)
    return single, got, differ, compared, held


def judge(P, ref, single, got, differ=None, compared=0, held=0):
    """differ None: kept logits, of which row B's are not there"""
    ok = []

    def check(name, good, note=""):
        ok.append(bool(good))
        print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)

    res = {}
    for name, x in (("16 users, row 2", got), ("one user", single)):
        if x is None:
            continue
        kl, top1 = metrics.compare(ref, x)
        res[name] = kl, 100.0 * top1
        print(f"RES {NAME}, {name}, positions {P}-{P + STEPS - 1}, {len(kl)} tokens: KL mean {kl.mean():.5f} +- {interval(kl):.5f}, median {np.median(kl):.5f}, p95 {np.quantile(kl, 0.95):.5f}, largest {kl.max():.4f} at {P + int(kl.argmax())}; "
              f"top-1 {100 * top1.mean():.2f} +- {interval(100.0 * top1):.2f} ({int(top1.sum())} of {len(top1)})", flush=True)
        check(f"{name}: KL mean at most {MAX_KL}, top-1 at least {MIN_TOP1}", kl.mean() <= MAX_KL and 100 * top1.mean() >= MIN_TOP1)
        check(f"{name}: logits not all zero", (np.abs(x).max(1) > 0).all() and np.isfinite(x).all())
    if single is not None:
        (k16, t16), (k1, t1) = res["16 users, row 2"], res["one user"]
        d, t = k16 - k1, t16 - t1
        print(f"RES 16 users - one user, in pairs: KL {d.mean():+.5f} +- {interval(d):.5f}; top-1 {t.mean():+.2f} +- {interval(t):.2f} points (right with one alone: 16 users {int((t > 0).sum())}, one user {int((t < 0).sum())})", flush=True)
    if differ is None:
        return all(ok)
    check(f"row {B}, {LATE} steps later, another slot, its own read of the prompt: every logit as in row {A}", not differ and compared == STEPS, f"{compared - len(differ)} of {compared} rows equal; first differences {differ[:5]}")
    check("logits of all rows in use are numbers at every step", held == STEPS + LATE, f"{held} of {STEPS + LATE}")
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "scores.npz", pos=P + np.arange(STEPS), **{f"{k}_{w}": v[i] for k, n in (("u16", "16 users, row 2"), ("u1", "one user")) if n in res for v in [res[n]] for i, w in enumerate(("kl", "top1"))})
    return all(ok)


def main(one):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tests.test_step16 import stuck
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend

    torch.set_num_threads(4)
    rows, P, ref = texts()
    os.environ["HY41_POOL_TOKENS"] = str(256 * 8 * -(-(1 + sum(-(-(n + STEPS + LATE + 1) // 256) for _, n in rows)) // 8))
    os.environ["HY41_SIXTEEN"], os.environ["HY41_SPEC"], os.environ["HY41_SNAPSHOTS"] = "1", "0", "2"
    slot = np.random.default_rng(11).permutation(16).tolist()
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        print(f"RES loaded; slots of rows {A} and {B}: {slot[A]}, {slot[B]}; the others begin at {[n for u, (_, n) in enumerate(rows) if u not in (A, B)]}", flush=True)
        out = run(b, rows, P, slot, one, lambda: ttnn.synchronize_device(m))
        ttnn.synchronize_device(m)
        bad = stuck(b.sixteen.d, "16 users") if b.arena.now == "sixteen" else True
        OUT.mkdir(exist_ok=True)
        (OUT / "u1.npy").unlink(missing_ok=True)
        for name, x in (("u16", out[1]), ("u1", out[0])):
            if x is not None:
                np.save(OUT / f"{name}.npy", x)
        good = judge(P, ref, *out)
        b.close()
    print("RES", "PASS" if good and not bad else "FAIL", flush=True)
    sys.exit(not good or bool(bad))


def score():
    _, P, ref = texts()
    one = OUT / "u1.npy"
    good = judge(P, ref, np.load(one) if one.exists() else None, np.load(OUT / "u16.npy"))
    print("RES", "PASS" if good else "FAIL", "(accuracy only)")
    sys.exit(not good)


if __name__ == "__main__":
    if "score" in sys.argv:
        score()
    main("without" not in sys.argv)
