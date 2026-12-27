"""The verify pass (tt/spec): consecutive positions of one user as rows of one pass, against the same tokens one by one.

  python tests/test_spec.py 0-4 [text] [long|model] [one] [twice] [time] [stages] [pool] [ram]     these layers between embedding and LM head
  python tests/test_spec.py 0-41 mixed4k,own_chem long ram [layers=N] [at=p,q]     several texts; layers: the N worst positions, or these, layer by layer
  python tests/test_spec.py 0-41 long32k far=32512 ram [stages]     pass times at this position, and KL there
  python tests/test_spec.py 0-41 own_quantum,mixed4k groups ram     from 2048 on: groups that the pass and the one-user program choose, and their logits' error
  python tests/test_spec.py 0-41 mixed4k parts ram                  every item of the one-user step and of passes of 1, 2 and 4 rows, us, at 80 and 2520
                                                                   [starts=20]: before it so many starts as in a server, both programs' first runs and traces
  python tests/test_spec.py 0-41 score ram    two texts against the reference: passes of 8 rows, and the one-user program
  python tests/test_spec.py 0-41 own ram      the served model's own four texts to their end, 4 and 5 rows a pass as served, against the serving bounds. The KL by
                                              position goes to <work>/spec/own_pass.npz; tests/spec_pair.py pairs it with the one-user program's (no boards)

Slots: 0 one row per pass; 1 passes of changing sizes; 2 passes whose last rows hold wrong tokens, which the next pass writes again; 3 the
one-user program. 1 and 2 must equal 0 bit for bit; the one-user program computes in another order, so there the distributions are
compared. long: the same around position 2048 and later, where the sparse layers choose; model: the same where that text has tokens of the model. time: ms per pass by rows. stages: where the time of an item goes."""
import os, sys, time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")  # a program that hangs: an exception in the host instead of the job's watchdog
from pathlib import Path
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_model import scored
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tests.spec_sure import places, probs
from models.autoports.tencent_hy4_1_flash.tt.decode.program import HEAD, M, S
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.spec.program import DENSE, DSA, ENG, MOE, SB, SWA, Verify
from models.autoports.tencent_hy4_1_flash.tt.spec.program import M as SM
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

ok = True
WORK = Path("/home/ttuser/bringup-hy41-opus56/work")
SIZES = (4, 8, 3, 1, 5, 2, 7, 6)


def check(name, good, note=""):
    global ok
    ok &= bool(good)
    print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)


def stuck(v, what):
    k = v.d.stuck(v.d.read())
    for x in k[:12]:
        print("RES   gave up", x)
    check(f"{what}: no wait gave up", not k)
    return bool(k)


def close(name, a, b):
    """logits [positions, vocab] of two programs: KL and top-1"""
    kl, top1 = metrics.compare(b, a)
    d = np.abs(a - b).max(1) / np.abs(b).max(1)
    print(f"RES {name}: KL mean {np.mean(kl):.2e} max {np.max(kl):.2e}, top-1 {100 * np.mean(top1):.1f} %, largest difference of a logit, median {np.median(d):.1e}", flush=True)
    check(name, np.isfinite(a).all() and np.mean(kl) < 0.02 and np.mean(top1) >= 0.9)  # the logits of a few layers are so flat that KL alone sees nothing


def main(layers, texts, a):
    if "groups" in a:
        for t in texts:
            group_reference(t)  # a text without one stops here, not when half of the run is through
    ck = Checkpoint()
    tab = E.Tables() if "ram" in a else E.Tables(ram=False, populate=False, keep_warm=0)
    span = (2040, 2150) if "long" in a else (2440, 2520) if "model" in a else (0, 80)
    blocks, rng = 17 if {"own", "groups"} & set(a) else 12, np.random.default_rng(0)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        far = [int(x[4:]) for x in a if x.startswith("far=")]
        one = OneUser(m, Weights(m, ck), tab, layers, slots=4, bail=300_000_000, pool_blocks=max(4 * blocks, far[0] // 256 + 2 if far else 0) + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        v = Verify(one, bail=300_000_000)
        if far:
            one.d.write_table(0, 0, 1 + rng.permutation(far[0] // 256 + 2))
            print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
            far_time(v, Golden(texts[0]), far[0], a)
            one.close()
            return
        for s in range(4):
            one.d.write_table(s, 0, 1 + rng.permutation(blocks) + s * blocks)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)

        if "score" in a:
            for name in ("reason", "code"):
                score_text(one, v, Golden(name), name, 600)
            one.close()
            return
        if "own" in a:
            own_texts(v)
            one.close()
            return
        if "parts" in a:
            from models.autoports.tencent_hy4_1_flash.tests.test_dfly import dump

            try:
                for x in [int(x[7:]) for x in a if x.startswith("starts=")]:
                    starts(one, v, texts[0], x)
                parts(one, v, texts[0])
            except Exception as e:
                print("RES WRONG", repr(e)[:300], flush=True)
                dump(one.d.l1.buffer_address())
                raise
            one.close()
            return
        if "groups" in a:
            for i, name in enumerate(texts):
                groups(one, v, name, i)
            one.close()
            return
        for text in texts:
            if not one_text(one, v, text, layers, span, a):
                break
        one.close()


def far_time(v, g, at, a):
    """slot 0 filled to `at` by passes of 8 rows, then the times there, and against the reference where it has logits"""
    m = v.m
    tok = np.r_[120002, 120002, np.asarray(g.tokens)].astype(int)
    t0 = time.time()
    for p in range(0, at, 8):
        v.block(tok[p : p + 10], p, 0)
        v.step()
        if v.trace is None:
            ttnn.synchronize_device(m)
            if stuck(v, "first pass"):
                return
            v.capture()
    ttnn.synchronize_device(m)
    print(f"RES {at} positions written in {time.time() - t0:.1f} s", flush=True)
    has = {int(p): i for i, p in enumerate(g.logit_positions())}
    if all(at + i in has for i in range(96)):
        got = []
        for p in range(at, at + 96, 4):
            v.block(tok[p : p + 6], p, 0)
            v.step()
            ttnn.synchronize_device(m)
            got.append(v.read_logits()[:4].copy())
        w = np.flatnonzero(g.model_mask[at + 1 : at + 97])  # the next token is the model's
        kl, top1 = metrics.compare(np.stack([g.logits()[has[at + int(i)]] for i in w]).astype(np.float32), np.concatenate(got)[w])
        print(f"RES passes of 4 rows from {at}, {len(w)} positions of the model: KL to fp32 mean {np.mean(kl):.4f} median {np.median(kl):.4f}, top-1 {100 * np.mean(top1):.1f} %", flush=True)
    times(v, tok, at)
    if "stages" in a:
        stages(v, tok, at, 4, (SWA, MOE, DSA))


def times(v, tok, end):
    """ms per pass by its rows, from position `end`; False if a wait gave up"""
    m = v.m
    for r in (1, 2, 4, 8):
        v.block(tok[end : end + r + 2], end, 0)
        v.step()
        ttnn.synchronize_device(m)
        t0 = time.perf_counter()
        for _ in range(40):  # every row goes on by its own token: the passes of a text written by the model
            v.step()
        ttnn.synchronize_device(m)
        t1 = time.perf_counter()
        w = int(v.d.read()[0, v.d.ix[v.d.r.hub], SM.UNI // 4 + 32])
        t2 = time.perf_counter()
        k = 24
        for i in range(k):
            p = end + (i * r) % 64
            v.block(tok[p : p + r + 2], p, 0)
            v.step()
        ttnn.synchronize_device(m)
        print(f"RES {r:2d} rows from position {end}: {(t1 - t0) / 40 * 1e3:.3f} ms per pass going on by itself, {(time.perf_counter() - t2) / k * 1e3:.3f} forced; experts of the last layer {w}", flush=True)
    return not stuck(v, "times")


def one_text(one, v, text, layers, span, a):
    """-> False if a wait gave up"""
    g, m, rng = Golden(text), v.m, np.random.default_rng(1)
    tok = np.r_[120002, 120002, np.asarray(g.tokens)].astype(int)  # tok[p + 2]: the token of position p
    print(f"RES == {text}, positions {span[0]} to {span[1] - 1}", flush=True)

    def go(p, n, slot, toks=None):
        v.block(tok[p : p + n + 2] if toks is None else toks, p, slot)
        return v.step()

    def rows(n):
        ttnn.synchronize_device(m)
        return v.read_logits()[:n].copy()

    # the way to the first position: 8 rows per pass, 5 in slot 1
    for s in (0, 1, 2):
        for p in range(0, span[0], 5 if s == 1 else 8):
            go(p, min(5 if s == 1 else 8, span[0] - p), s)
            if p == 0 and s == 0:
                if stuck(v, "first pass"):
                    return False
                if v.trace is None:
                    v.capture()
    if "pool" in a:
        pool_diff(v, span[0], (0, 1, 2))
    n = span[1] - span[0]
    ref = []
    for i in range(n):
        go(span[0] + i, 1, 0)
        if i == 0 and stuck(v, "one row"):
            return False
        if v.trace is None:
            v.capture()
        ref.append(rows(1)[0])
    ref = np.stack(ref)
    for s, name in ((1, "passes of several rows"), (2, "passes with wrong tokens at their end")):
        i = k = 0
        same, worst, seen = np.zeros(n, bool), np.zeros(n), []
        while i < n:
            r = min(SIZES[k % len(SIZES)], n - i)
            p, t = span[0] + i, tok[span[0] + i :][: r + 2].copy()
            good = r if s == 1 else 1 + k % r
            t[2 + good :] = rng.integers(1000, 100000, r - good)
            go(p, r, s, t)
            x = rows(good)
            d = np.abs(x - ref[i : i + good]).max(1)
            same[i : i + good], worst[i : i + good] = d == 0, d / np.abs(ref[i : i + good]).max(1)
            seen += [(i + j, r, j) for j in range(good) if d[j]]
            i, k = i + good, k + 1
        check(f"{name}: logits bit for bit those of one row per pass", same.all(), f"{same.sum()} of {n}" + ("" if same.all() else f"; largest difference {worst.max():.1e}, (position - first, rows, row) {seen[:12]}"))
    if stuck(v, "passes"):
        return False
    if "one" in a or len(layers) == 42:
        runs = []
        for slot in (3, 2) if "twice" in a else (3,):  # twice: the whole text again, in the slot of the passes with wrong tokens
            got = []
            for p in range(span[1]):
                one.force(tok[p : p + 3], p, slot)
                one.step()
                if one.trace is None:
                    ttnn.synchronize_device(m)
                    one.capture()
                if p >= span[0]:
                    ttnn.synchronize_device(m)
                    got.append(one.d.read_logits())
            runs.append(np.stack(got))
        got = runs[0]
        if len(runs) == 2:
            same = (runs[0] == runs[1]).all(1)
            check("one-user program, the text twice: the same logits bit for bit", same.all(), f"{same.sum()} of {n}")
            print(f"RES   not the same at positions {(span[0] + np.flatnonzero(~same)).tolist()}, KL there by position {[(int(span[0] + i), round(float(k), 3)) for i, k in enumerate(metrics.compare(runs[0], runs[1])[0]) if k > 1e-2]}", flush=True)
        close("against the one-user program", ref, got)
        if text == "mixed4k" and span == (2040, 2150):
            print("RES   this span is the output of a tool: fp32 itself is wrong by 7.3 nats a token, so that tiny errors turn its predictions over. own_chem and own_quantum are judged at these positions, too")
        kl = np.asarray(metrics.compare(got, ref)[0])
        if len(layers) == 42:
            against_reference(g, span, ref, got, kl)
        for w in [int(x[7:]) for x in a if x.startswith("layers=")]:
            by_layer(one, v, g, tok, span, sorted(np.argsort(-kl)[:w].tolist()), ref, got)
        for w in [x[3:].split(",") for x in a if x.startswith("at=")]:
            by_layer(one, v, g, tok, span, sorted(int(p) - span[0] for p in w), ref, got)
    if "time" in a and not times(v, tok, span[1]):
        return False
    if "stages" in a:
        for r in (4, 8):
            stages(v, tok, span[1], r, (SWA, MOE, DSA) if r == 4 else (SWA, DSA))
    return True


def against_reference(g, span, ref, got, kl):
    """both programs on every position of the span that has reference logits, and on the tokens of the model among them"""
    at = {int(p): i for i, p in enumerate(np.asarray(g.logit_positions()))}
    pos = np.array([p for p in range(*span) if p in at], int)
    if not len(pos):
        return
    gold, mine = np.asarray(g.logits()[[at[int(p)] for p in pos]]), np.isin(pos, scored(g, span[1])[0])
    far = [metrics.compare(gold, x[pos - span[0]]) for x in (ref, got)]
    for what, q in (("all positions", np.ones(len(pos), bool)), ("tokens of the model", mine)):
        if q.any():
            for name, (k, top1) in zip(("verify pass", "one-user program"), far):
                print(f"RES {name} against fp32, {what}: {q.sum()} positions, KL mean {k[q].mean():.4f} median {np.median(k[q]):.4f} max {k[q].max():.3f}, top-1 {100 * top1[q].mean():.1f} %", flush=True)
            d = far[0][0][q] - far[1][0][q]
            print(f"RES   the pass is further from fp32 at {(d > 0).sum()} of {q.sum()} positions, mean difference {d.mean():.4f}, its standard error {d.std() / np.sqrt(len(d)):.4f}")
    p = torch.as_tensor(gold).double().softmax(-1)
    ent = -(p * p.clamp_min(1e-300).log()).sum(-1)
    print("RES   worst positions (position, KL between the programs, pass to fp32, one-user to fp32, entropy of fp32):", [(int(pos[i]), *(round(float(x), 3) for x in (kl[pos[i] - span[0]], far[0][0][i], far[1][0][i], ent[i]))) for i in np.argsort(-kl[pos - span[0]])[:16]], flush=True)
    if mine.any():
        q = pos[mine] - span[0]
        close(f"against the one-user program, {mine.sum()} tokens of the model", ref[q], got[q])


def by_layer(one, v, g, tok, span, at, ref, got):
    """the streams after every layer at these positions of the span, one row per pass and the one-user program, against each other and fp32"""
    m, d, items = v.m, (v.d, one.d), v.d.items
    assert [tuple(x) for x in one.d.items] == [tuple(x) for x in items]
    ends = [(x[1], k + 1) for k, x in enumerate(items) if x[0] in (MOE, DENSE)]
    out = {}
    for w, slot in ((0, 0), (1, 3)):
        for i in range(max(at) + 1):
            p, t = span[0] + i, tok[span[0] + i :][:3]
            force = (lambda: v.block(t, p, slot)) if w == 0 else (lambda: one.force(t, p, slot))
            for l, n in ends if i in at else ():
                force()
                d[w].run(n)
                ttnn.synchronize_device(m)
                sparse = (DSA, l) in [tuple(x) for x in items]
                mem = [ttnn.to_torch(x).numpy().reshape(110, -1) for x in ttnn.get_device_tensors(d[w].l1)[: 4 if sparse else 1]]
                s = np.zeros((4, 3072), np.float32)
                for o, c in enumerate(d[w].r.own):
                    for j in range(3 if w == 0 else 2):
                        x = mem[0][d[w].ix[c], ((SM if w == 0 else M).V + j * 4096) // 4 :][:1024].astype(np.int32).view(np.float32).reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)
                        # the pass: 8 rows of 4 streams, 96 values a core; one user: 4 streams, 64 values
                        s[:, (96 if w == 0 else 64) * o + 32 * j :][:, :32] = x[:4]
                ids = set()
                if sparse:
                    b, inv = (SM.DBLK + SB.fb(0) + SB.FHDR if w == 0 else S.DBLK + S.HDR2), {int(b): k for k, b in enumerate(one.d.table[slot, : p // 256 + 1])}
                    for c, x in enumerate(mem):
                        x = x[d[w].ix[d[w].r.d[0]]]
                        lst = b + 16 if w == 0 else S.DBLK + S.LST
                        ids |= {(inv.get(int(y) >> 4, -9999) * 16 + (int(y) & 15)) * 4 + c for y in x[lst // 4 :][: int(x[b // 4])]}
                out[w, i, l] = s, ids
                print(f"layers: {('pass', 'one user')[w]}, position {p}, up to layer {l}", flush=True)  # every end is a program of its own to build
            force()
            (v if w == 0 else one).step()
            if i in at:
                ttnn.synchronize_device(m)
                x = v.read_logits()[0] if w == 0 else one.d.read_logits()
                check(f"position {p} again, {'pass' if w == 0 else 'one-user program'}: the same logits", (x == (ref, got)[w][i]).all())
    err = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    for i in at:
        p, line = span[0] + i, []
        for l, _ in ends:
            (a, ia), (b, ib) = out[0, i, l], out[1, i, l]
            try:
                f = g.resid_in(l + 1)[p].numpy() if len(g.tokens) > 0 else None
            except Exception:
                f = None  # texts whose residuals are kept for their end only
            t = f"{l}: {err(a, b):.3f}" + ("" if f is None else f" {err(a, f):.3f} {err(b, f):.3f}")
            if ia or ib:
                t += f" [groups {len(ia)}/{len(ib)}, {len(ia - ib)} differ"
                try:
                    r = g.stage(l, "index_selected")[p].numpy()
                    r = set(r[r >= 0].tolist()) | {p // 4}
                    t += f", missing of fp32's {len(r - ia)}/{len(r - ib)}"
                except Exception:
                    pass
                t += "]"
            line.append(t)
        print(f"RES position {p}, after layer: pass-one, pass-fp32, one-fp32 (relative error of the streams) | " + " | ".join(line), flush=True)


def pool_diff(v, n, slots):
    """sparse layers: latents, pooled keys and the last token keys of tokens 0..n-1, slot against slot, by position"""
    d = v.one.d
    pool = [np.stack([ttnn.to_torch(x).numpy()[0, 0].astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(p)]) for p in d.pool[:3]]
    P, KP = d.pool_blocks, d.key_pages
    for i, l in enumerate(d.dsa):
        state = []
        for s in slots:
            b = d.table[s, np.arange(n // 256 + 1)].astype(int)
            lat = pool[0].reshape(4, len(d.dsa), P, 16, -1)[:, i, b].view(np.uint16).reshape(4, len(b), 16, 36, 4, 16)  # chip, block, group, piece, token
            lat = lat.transpose(1, 2, 0, 4, 3, 5).reshape(-1, 576)[:n]
            pg = pool[1].reshape(4, len(d.dsa), KP, -1)[:, i, b].view(np.uint8).reshape(4, len(b), 4, 544)
            m, ex = pg[..., 32:].reshape(4, len(b), 4, 2, 16, 16), pg[..., :32].reshape(4, len(b), 4, 2, 16)
            key = np.concatenate([m, ex[..., None]], -1).transpose(1, 4, 0, 2, 3, 5).reshape(-1, 8 * 17)[: n // 4]  # by group
            state.append((lat, key))
        for s, (lat, key) in list(zip(slots, state))[1:]:
            x, y = np.flatnonzero((lat != state[0][0]).any(1)), np.flatnonzero((key != state[0][1]).any(1))
            check(f"layer {l}, slot {s} against slot {slots[0]}: latents and pooled keys the same", not len(x) and not len(y), f"positions {len(x)} {x[:12].tolist()}, groups {len(y)} {y[:24].tolist()}, by first position mod 20 {np.bincount(y * 4 % 20, minlength=20).tolist()}")


def with_one_user(name, pos, x):
    """the pass's logits x against the one-user step's own (tests/test_model.py): position, KL (one-user step || pass), top-1 differs, share of 8 draws at 0.9 that differ; the 256
    best logits of both and their logsumexp go to <work>/spec/pair_<name>.npz"""
    import torch
    from models.autoports.tencent_hy4_1_flash.tests.test_spec_part import Host

    f = places()[0] / f"device_{name}.npz"
    z, host, out = np.load(f), Host(), []
    assert (z["pos"] == pos).all()
    one, best, ids, lse = z["logits"], np.zeros((2, len(pos), 256, 2), np.float32), np.zeros((2, len(pos), 256), np.int32), np.zeros((2, len(pos)))
    for i, p in enumerate(pos):
        a, b = one[i].astype(np.float32), x[i].astype(np.float32)
        ta, tb = (torch.from_numpy(y).double().log_softmax(-1) for y in (a, b))
        more = 9_000_000 + np.arange(8)
        out.append((p, float((ta.exp() * (ta - tb)).sum()), a.argmax() != b.argmax(), (host.draw(a, more, int(p))[0] != host.draw(b, more, int(p))[0]).mean()))
        for w, (y, o) in enumerate(((a, b), (b, a))):
            k = np.argpartition(y, -256)[-256:]
            ids[w, i], best[w, i], lse[w, i] = k, np.stack([y[k], o[k]], 1), float(torch.logsumexp(torch.from_numpy(y).double(), 0))
    out = np.array(out, np.float64)
    np.savez(places()[1] / f"pair_{name}.npz", pair=out, best=best, ids=ids, lse=lse)
    return out


def own_texts(v):
    """as test_step16 texts: the same positions and bounds, which hold for the four texts together"""
    got, pair = {}, {}
    for slot, name in enumerate(("own_chem", "own_quantum", "own_phys", "own_bio")):
        g = Golden(name)
        tok, n = np.r_[120002, 120002, np.asarray(g.tokens)].astype(int), len(g.tokens)
        pos, rows = scored(g, n)
        want, x, p, k, t0 = set(pos.tolist()), {}, 0, 0, time.time()
        while p < n:
            q = min((4, 5)[k % 2], n - p)
            v.block(tok[p : p + q + 2], p, slot)
            v.step()
            if want & set(range(p, p + q)):
                ttnn.synchronize_device(v.m)
                z = v.read_logits()
                x.update({p + i: z[i].copy() for i in range(q) if p + i in want})
            if k == 0:
                ttnn.synchronize_device(v.m)
                if stuck(v, f"{name}, first pass"):
                    return
                if v.trace is None:
                    v.capture()
            p, k = p + q, k + 1
        ttnn.synchronize_device(v.m)
        print(f"RES {name}: {k} passes for {n} tokens, {time.time() - t0:.1f} s with the logits read", flush=True)
        if stuck(v, f"{name}, passes"):
            return
        x = np.stack([x[int(i)] for i in pos])
        check(f"{name}: logits finite, not all zero", np.isfinite(x).all() and (np.abs(x).max(1) > 0).all())
        kl, top1 = (np.asarray(y) for y in metrics.compare(np.asarray(g.logits()[rows]), x))
        got[name] = pos, kl, top1, probs(g.logits()[rows], x)[1]
        pair[name] = with_one_user(name, pos, x)
        for b, y in metrics.buckets(kl, top1, pos, [0, 512, 1024, 2048, 4096, 8192]):
            if y.get("n", 1):
                print("RES", name, b, y, flush=True)
        np.savez(places()[1] / "own_pass.npz", **{f"{t}_{w}": y for t, z in got.items() for w, y in zip(("pos", "kl", "top1", "p"), z)})
    a = np.concatenate(list(pair.values()))
    for what, q in (("below 2048", a[:, 0] < 2048), ("from 2048 on", a[:, 0] >= 2048), ("all", a[:, 0] >= 0)):
        k, d, e = a[q, 1], a[q, 2], a[q, 3]
        ci = lambda y: f"{100 * y.mean():.2f} % (+- {196 * np.std([z.mean() for z in np.array_split(y, len(y) // 32)], ddof=1) / np.sqrt(len(y) // 32):.2f})"
        print(f"RES own_*, one-user step || pass, {what}: {q.sum()} positions, KL mean {k.mean():.5f}, median {np.median(k):.5f}, 95% {np.percentile(k, 95):.5f}; top-1 differs {ci(d)}; tokens at 0.9 with the same noise differ {ci(e)}", flush=True)
    pos, kl, top1, _ = (np.concatenate(y) for y in zip(*got.values()))
    check("own_* together: KL mean at most 0.020, top-1 at least 95.0", kl.mean() <= 0.020 and top1.mean() >= 0.95, str(metrics.summary(kl, top1)))
    a, b = top1[pos < 2048].astype(float), top1[pos >= 2048].astype(float)
    d, e = 100 * (b.mean() - a.mean()), 196 * np.sqrt(a.var() / len(a) + b.var() / len(b))
    print(f"RES own_* together, KL below 2048 {kl[pos < 2048].mean():.4f}, from 2048 on {kl[pos >= 2048].mean():.4f}")
    check("own_* together: top-1 from 2048 on at most 1 point worse than below", d >= -1, f"{100 * a.mean():.2f} of {len(a)}, {100 * b.mean():.2f} of {len(b)}; difference {d:+.2f} points, 95% interval {d - e:+.2f} to {d + e:+.2f}")


def parts(one, v, name):
    """us of every item, from its input at the first W core to the next one's, one-user step and passes of 1, 2, 4 rows after the same tokens; and ms of the
    whole step going on by itself (trace), so that what lies outside the items (start, engram's rows, head, token) is the difference"""
    m, tok, at, own = v.m, np.r_[120002, 120002, np.asarray(Golden(name).tokens)].astype(int), 0, 0
    for pos in (80, 2520):
        while own < pos:
            one.force(tok[own : own + 3], own, 1)
            one.step()
            own += 1
            if one.trace is None:
                ttnn.synchronize_device(m)
                one.capture()
        while at < pos:
            n = min(8, pos - at)
            v.block(tok[at : at + n + 2], at, 0)
            v.step()
            at += n
            if v.trace is None:
                ttnn.synchronize_device(m)
                v.capture()
        ttnn.synchronize_device(m)
        print(f"RES both programs at {pos}", flush=True)
        for rows in (0, 1, 2, 4):  # 0: the one-user step
            p, d, A = (one, one.d, M) if rows == 0 else (v, v.d, SM)
            it = d.items if rows == 0 else d.items[: d.nv]
            put = (lambda: one.force(tok[pos : pos + 3], pos, 1)) if rows == 0 else (lambda: v.block(tok[pos : pos + rows + 2], pos, 0))
            took, stamps, back = np.zeros(len(it) - 1), {}, {}
            # a program cut short has to end with a layer: the readers deliver a layer's weights as one stretch, and wait for ever if its later items never take theirs
            for n in [i + 1 for i in range(2, len(it)) if i + 1 == len(it) or it[i + 1][1] != it[i][1]]:
                v.d.arena.now = None  # all counts from zero
                print(f"at {pos}, {rows} rows (0: one user): first {n} of {len(it)} items, the last one of kind {it[n - 1][0]}", flush=True)
                put()
                d.run(n)
                (one if rows == 0 else v.one).feed += n == len(it)  # with the head the host has got a token, and served the number after it
                ttnn.synchronize_device(m)
                mem = ttnn.to_torch(ttnn.get_device_tensors(d.l1)[0]).numpy().reshape(110, -1)
                t = [int(min((mem[d.ix[x], (A.STAMPS + 512 + (i % 4) * 64) // 4].astype(np.int64) for x in d.r.W), key=int)) for i in range(max(0, n - 4), n)]
                took[max(0, n - 4) : n - 1] = [((y - x) % 2**32) / 1350 for x, y in zip(t, t[1:])]
                for i in range(max(0, n - 4), n - 1):
                    if it[i][0] in (SWA, DSA, MOE, DENSE):
                        back[i] = way_back(mem, d, A, i, rows)
                if it[n - 2][0] == SWA:
                    stamps[n - 2] = window_stages(mem, d, A, n - 2, rows)
            v.d.arena.now = None
            put()
            p.step()
            ttnn.synchronize_device(m)
            t0 = time.perf_counter()
            for _ in range(40):
                p.step()
            ttnn.synchronize_device(m)
            ms = (time.perf_counter() - t0) / 40 * 1e3
            kinds = {n: [took[i] for i in range(len(took)) if it[i][0] == k] for n, k in (("window", SWA), ("sparse", DSA), ("experts", MOE), ("dense", DENSE), ("engram", ENG))}
            total = sum(np.sum(x) for x in kinds.values()) / 1e3  # without START, whose input has no stamp
            print(f"RES at {pos}, {'one-user step' if rows == 0 else f'pass, {rows} rows'}: {ms:.3f} ms; items {total:.3f} ms, start and head {ms - total:.3f}; "
                  + ", ".join(f"{k} {len(x)} x {np.mean(x):.1f} us (median {np.median(x):.1f}) = {np.sum(x) / 1e3:.3f} ms" for k, x in kinds.items() if x), flush=True)
            for i, x in sorted(stamps.items()):
                print(f"window item of layer {it[i][1]}, {rows} rows at {pos}: {took[i]:.1f} us | " + ", ".join(f"{k} {y:.1f}" for k, y in x.items()), flush=True)
            print(f"RES   window items, mean of the layers: {np.mean([took[i] for i in stamps]):.1f} us | " + ", ".join(f"{k} {np.mean([x[k] for x in stamps.values()]):.1f}" for k in next(iter(stamps.values()))), flush=True)
            sums = {}
            for kind, name_ in ((SWA, "window"), (DSA, "sparse"), (MOE, "experts"), (DENSE, "dense")):
                x = np.array([y for i, y in back.items() if it[i][0] == kind])
                if len(x):
                    sums[name_] = x.sum() / 1e3
                    print(f"RES   way back at {pos}, {rows} rows, {name_}, {len(x)} items: {x.sum(1).mean():.1f} us (median {np.median(x.sum(1)):.1f}) | " + ", ".join(f"{k} {y:.1f}" for k, y in zip(BACK, x.mean(0))), flush=True)
            print(f"RES   way back at {pos}, {rows} rows, all {len(back)} items: {sum(sums.values()):.3f} ms = " + " + ".join(f"{k} {y:.3f}" for k, y in sums.items()), flush=True)
            np.savez(WORK / "spec" / f"way_back_{pos}_{rows}.npz", took=took, item=np.array(sorted(back)), kind=np.array([it[i][0] for i in sorted(back)]), back=np.array([back[i] for i in sorted(back)]))


BACK = ("summed over W cores, sent", "chips' sums here", "products done", "scalars at root or users", "scalars sent", "owners' input sent", "input sent", "input at W")


def way_back(mem, d, A, i, rows):
    """us between the stages after the last owner of chip 0 has all partial sums of item i, to the next item's input at the first W core: the same steps for every kind of
    item (but engram) and in both programs. Each stage from its last core to the next one's last core, so that they add up; the last one ends at the first W core"""
    c, one = d.r, rows == 0
    S = lambda cs, who, j, k=i: [int(mem[d.ix[x], (A.STAMPS + who * 256 + (k % 4) * 64) // 4 + j]) for x in cs]
    hub, user = ([c.root], [c.root]) if one else ([c.hub], c.user)
    z = S(c.own, 0, 3)[0]
    us = [[((x - z + 2**31) % 2**32 - 2**31) / 1350 for x in S(*y)] for y in ((c.own, 0, 3), (c.own, 0, 4), (c.own, 0, 5), (c.own, 0, 6), (user, 0, 3), (user, 0, 6 if one else 4), (c.own, 0, 8), (hub, 0, 7), (c.W, 2, 0, i + 1))]
    t = [max(x) for x in us[:-1]] + [min(us[-1])]
    return np.diff(t)


def window_stages(mem, d, A, i, rows):
    """us after window item i reached the first W core, the last core of chip 0 that ends each stage; the same stages in the one-user program (rows 0) and the pass"""
    c = d.r
    S = lambda cs, who, j: mem[[d.ix[x] for x in cs], (A.STAMPS + who * 256 + (i % 4) * 64) // 4 + j].astype(np.int64)
    z = min(S(c.W, 2, 0), key=int)
    us = lambda x: float((((x - z + 2**31) % 2**32 - 2**31) / 1350).max())
    one = rows == 0
    hub, user = ([c.root], [c.lat]) if one else ([c.hub], c.user)
    k = c.k if one else [x for j, x in enumerate(c.k) if j % 4 < rows]
    own = [("q sent", hub, 0, 0), ("kv_a here", user, 0, 0), ("token row sent", user, 0, 1), ("scores' input done", c.W, 2, 1), ("K: window read", k, *((0, 0) if one else (1, 0))), ("K: query here", k, *((0, 4) if one else (0, 0))),
           ("K: o sent", k, 0, 3), ("W: gate done", c.W, 2, 3), ("W: o here", c.W, 2, 4), ("W: o_proj done", c.W, 2, 5), ("owner: sums here", c.own, 0, 3), ("owner: chip sum sent", c.own, 0, 4),
           ("owner: chips' sums here", c.own, 0, 5), ("owner: products done", c.own, 0, 6), ("all arrived", hub if one else user, 0, 3), ("scalars sent", hub if one else user, 0, 6 if one else 4), ("owner: input sent", c.own, 0, 8), ("input sent", hub, 0, 7)]  # fmt: skip
    return {n: us(S(cs, who, j)) for n, cs, who, j in own}


def starts(one, v, name, times):
    """the start of a server again and again: traces and cached programs dropped, L1 loaded anew, 80 one-user steps and then 10 passes, the first run of each program
    without a trace, the others with the one captured behind it. The logits at the end have to be the same every time"""
    m, tok, first = v.m, np.r_[120002, 120002, np.asarray(Golden(name).tokens)].astype(int), None
    for i in range(times):
        ttnn.synchronize_device(m)
        v.close()
        if one.trace is not None:
            ttnn.release_trace(m, one.trace)
            one.trace = None
        m.clear_program_cache()
        v.d.arena.now = None
        got = []
        for p in range(80):
            one.force(tok[p : p + 3], p, 1)
            one.step()
            if one.trace is None:
                ttnn.synchronize_device(m)
                one.capture()
        ttnn.synchronize_device(m)
        got.append(one.d.read_logits().copy())
        for p in range(0, 80, 8):
            v.block(tok[p : p + 10], p, 0)
            v.step()
            if v.trace is None:
                ttnn.synchronize_device(m)
                v.capture()
        ttnn.synchronize_device(m)
        got.append(v.read_logits().copy())
        first = first or got
        check(f"start {i + 1} of {times}: went through, logits as at the first", all(np.array_equal(x, y) for x, y in zip(got, first)))


def group_reference(name):
    """-> groups that layer 41 chooses [T, 511], what they come from, positions whose choice is a tie"""
    own = WORK / "spec" / "own"
    try:
        sel = Golden(name).stage(41, "index_selected").numpy()
        return sel, "fp32", np.zeros(len(sel), bool)
    except FileNotFoundError:
        pass
    if (own / f"{name}_sel41.npz").exists():  # ref/group_reference.py
        z = np.load(own / f"{name}_sel41.npz")
        whole, err, tie = float(z["whole"]), z["err"], z["tie"]
        k = int(err.argmax())
        check(f"{name}: layer 41 for the groups' reference against its stored output, relative error over the whole text at most 1e-5", whole < 1e-5, f"{whole:.1e}; largest at position {k}: {err[k]:.1e}{', a tie of the 511th and 512th group' if tie[k] else ''}")
        check(f"{name}: the same at every position but the {int(tie.sum())} with a tie, at most 1e-5", err[~tie].max() < 1e-5, f"largest {err[~tie].max():.1e}")
        return z["sel"], "fp32", tie
    sel = torch.load(own / f"{name}.pt", weights_only=False, mmap=True)["sel"][-1].numpy()  # ref/spec_own.py
    return sel, "fp32 with the devices' weight formats", np.zeros(len(sel), bool)


def groups(one, v, name, slot):
    """both programs over a text (the pass: 4 and 5 rows); from 2048 on the KL and the relative error of the logits (their mean removed) at every position with a
    reference, and at every 20th the groups chosen in layer 41, against each other and the reference's (group_reference)"""
    g, m, d = Golden(name), v.m, one.d
    tok, n = np.r_[120002, 120002, np.asarray(g.tokens)].astype(int), len(g.tokens)
    at = {int(p): i for i, p in enumerate(np.asarray(g.logit_positions())) if p >= 2048}
    sel, src, tie = group_reference(name)
    look, table = [p for p in range(2050, n, 20) if not tie[p]], lambda s: {int(b): k for k, b in enumerate(d.table[s, : (n - 1) // 256 + 1])}
    want = {p: set(sel[p][sel[p] >= 0].tolist()) - {p // 4} for p in look}
    ids = lambda x, inv, c: {(inv.get(int(y) >> 4, -9999) * 16 + (int(y) & 15)) * 4 + c for y in x}
    got, out, p, k = ({}, {}), ({}, {}), 0, 0

    def judge(w, q, x):
        r = np.asarray(g.logits()[[at[q]]])[0].astype(np.float64)
        e, y = x.astype(np.float64) - r, r - r.mean()
        out[w][q] = float(np.asarray(metrics.compare(r[None].astype(np.float32), x[None])[0])[0]), float(np.linalg.norm(e - e.mean()) / np.linalg.norm(y))

    while p < n:
        q = min((4, 5)[k % 2], n - p)
        v.block(tok[p : p + q + 2], p, slot)
        v.step()
        ttnn.synchronize_device(m)
        if v.trace is None:
            v.capture()
        if any(p + i in at for i in range(q)):
            x = v.read_logits()
            for i in range(q):
                if p + i in at:
                    judge(0, p + i, x[i])
        if any(p + i in want for i in range(q)):
            mem = [ttnn.to_torch(x).numpy().reshape(8, 8, -1) for x in ttnn.get_device_tensors(v.d.lists)]  # [row, bank = the drafter's layer, words]
            for i in range(q):
                if p + i in want:
                    got[0][p + i] = set().union(*(ids(x[i, 4, 4 : 4 + x[i, 4, 0]], table(slot), c) for c, x in enumerate(mem))) - {(p + i) // 4}
        p, k = p + q, k + 1
    print(f"{name}: pass done", flush=True)
    for p in range(n):
        if p % 256 == 0:
            print(f"{name}: one user at {p}", flush=True)  # the job's watchdog wants a sign of life
        one.force(tok[p : p + 3], p, slot + 2)
        one.step()
        if one.trace is None:
            ttnn.synchronize_device(m)
            one.capture()
        if p in at:
            ttnn.synchronize_device(m)
            judge(1, p, one.d.read_logits())
        if p in want:
            ttnn.synchronize_device(m)
            res = set()
            for c, x in enumerate(ttnn.get_device_tensors(d.l1)):
                x = ttnn.to_torch(x).numpy().reshape(110, -1)[d.ix[d.r.d[0]]]
                res |= ids(x[(S.DBLK + S.LST) // 4 :][: int(x[(S.DBLK + S.HDR2) // 4])], table(slot + 2), c)
            got[1][p] = res - {p // 4}
    miss = np.array([[len(want[p] - got[0][p]), len(want[p] - got[1][p]), len(got[0][p] - got[1][p]), len(got[0][p]), len(got[1][p])] for p in look])
    check(f"{name}: 511 groups before the own one, both programs", (miss[:, 3:] == 511).all(), str(sorted(set(miss[:, 3].tolist() + miss[:, 4].tolist()))[:6]))
    diff = miss[:, 0] - miss[:, 1]
    print(f"RES {name}, layer 41, {len(look)} positions, reference {src}: groups of the reference missed, mean: pass {miss[:, 0].mean():.2f}, one user {miss[:, 1].mean():.2f}, difference {diff.mean():+.2f} +- {1.96 * diff.std() / len(diff) ** 0.5:.2f}; "
          f"pass and one user differ in {miss[:, 2].mean():.2f} (most {miss[:, 2].max()})", flush=True)
    pos = np.array(sorted(at))
    a, b = (np.array([out[w][int(p)] for p in pos]) for w in (0, 1))
    for i, what in ((0, "KL to fp32"), (1, "relative error of the logits")):
        e = a[:, i] - b[:, i]
        runs = [x.mean() for x in np.array_split(e, max(2, len(e) // 32))]
        print(f"RES {name}, 2048 on, {len(pos)} positions, {what}: pass {a[:, i].mean():.5f}, one user {b[:, i].mean():.5f}, difference {e.mean():+.5f} +- {1.96 * np.std(runs, ddof=1) / len(runs) ** 0.5:.5f}, median {np.median(e):+.6f}, pass worse at {100 * (e > 0).mean():.1f} %", flush=True)
    np.savez(WORK / "spec" / f"groups_{name}.npz", pos=pos, out_pass=a, out_one=b, look=np.array(look), miss=miss)


def score_text(one, v, g, name, n):
    """a text through passes of 8 rows (slot 0) and token by token through the one-user program (slot 3): both against the reference on the
    tokens the model wrote"""
    tok = np.r_[120002, 120002, np.asarray(g.tokens)].astype(int)
    pos, at = scored(g, n)
    out = [{}, {}]
    want = set(pos.tolist())
    for p in range(0, n, 8):
        v.block(tok[p : p + 10], p, 0)
        v.step()
        if want & set(range(p, p + 8)):
            ttnn.synchronize_device(v.m)
            x = v.read_logits()
            out[0].update({p + i: x[i].copy() for i in range(8) if p + i in want})
        elif p % 64 == 0:
            ttnn.synchronize_device(v.m)
    if stuck(v, f"{name}, passes"):
        return
    for p in range(n):
        one.force(tok[p : p + 3], p, 3)
        one.step()
        if p in want:
            ttnn.synchronize_device(v.m)
            out[1][p] = one.d.read_logits().copy()
    x, y = (np.stack([o[int(q)] for q in pos]) for o in out)
    gold = np.asarray(g.logits()[at])
    kl = []
    for who, z in (("verify pass", x), ("one-user program", y)):
        k, top1 = metrics.compare(gold, z)
        kl.append(np.mean(k))
        print(f"RES {name}, {who} against the reference: {len(pos)} positions, KL mean {np.mean(k):.4f} p95 {np.percentile(k, 95):.4f} max {np.max(k):.3f}, top-1 {100 * np.mean(top1):.2f} %", flush=True)
    k, top1 = metrics.compare(y, x)
    print(f"RES {name}, verify pass against the one-user program: KL mean {np.mean(k):.4f} max {np.max(k):.3f}, top-1 {100 * np.mean(top1):.2f} %; the same token {int((x.argmax(1) == y.argmax(1)).sum())} of {len(pos)}")
    check(f"{name}: the pass is as close to the reference as the one-user program", kl[0] < 1.15 * kl[1] + 1e-3, f"KL {kl[0]:.4f} and {kl[1]:.4f}")


def stages(v, tok, pos, r, kinds):
    """stages of the last item of these kinds, us after its input reached the first W core: the last core of chip 0 that ends it (median core)"""
    d, it, c = v.d, v.d.items, v.d.r
    for kind in kinds:
        k = max((i for i, x in enumerate(it) if x[0] == kind), default=None)
        if k is None:
            continue
        d.arena.now = None  # all counts from zero
        v.block(tok[pos : pos + r + 2], pos, 0)
        d.run(k + 2)  # the item after it: its first stamp is this one's end
        v.one.feed += k + 2 == len(it)  # with the head the host has got tokens, and served the number after them
        ttnn.synchronize_device(v.m)
        mem = ttnn.to_torch(ttnn.get_device_tensors(d.l1)[0]).numpy().reshape(110, -1)
        S = lambda cs, who, j, i=k: mem[[d.ix[x] for x in cs], (SM.STAMPS + who * 256 + (i % 4) * 64) // 4 + j].astype(np.int64)
        z = S(c.W, 2, 0).min()
        kc = [x for i, x in enumerate(c.k) if (i if r > 4 else i % 4) < r]  # up to 4 rows: two cores a row
        us = lambda x: ((x - z + 2**31) % 2**32 - 2**31) / 1350
        rows = {
            MOE: [("W: gate|up of shared sent", c.W, 2, 1), ("W io: latents sent", c.W, 1, 0), ("owner: latents summed, sent", c.own[:16], 0, 0), ("hub: latents, scores here", [c.hub], 0, 8), ("hub: sent", [c.hub], 0, 0), ("user: chosen", c.user, 0, 1), ("hub: set sent", [c.hub], 0, 1), ("user: weights sent", c.user, 0, 2),
                  ("hub: weights sent", [c.hub], 0, 5), ("W: shared expert done", c.W, 2, 2), ("W: first expert starts", c.W, 2, 3), ("W: experts done", c.W, 2, 4), ("owner: experts' sums here", c.own[:24], 0, 1), ("lane: sums out", c.lanes, 0, 1), ("hub: sum sent", [c.hub], 0, 2), ("W: up done", c.W, 2, 6)],
            SWA: [("hub: q sent", [c.hub], 0, 0), ("W: scores' input done", c.W, 2, 1), ("user: kv_a here", c.user, 0, 0), ("user: token row sent", c.user, 0, 1), ("K: window read", kc, 1, 0), ("K: token rows here", kc, 1, 1), ("W io: query sent", c.W, 1, 1), ("K: query here", kc, 0, 0), ("K: halves exchanged", kc if r <= 4 else kc[:0], 0, 1), ("K: first o packed", kc, 0, 2), ("K: o sent", kc, 0, 3),
                  ("W: gate done", c.W, 2, 3), ("W: latents here", c.W, 2, 4), ("W: o_proj done", c.W, 2, 5)],
            DSA: [("hub: q sent", [c.hub], 0, 0), ("W: query on latents done", c.W, 2, 1), ("W io: ready for the first job", c.W, 1, 0), ("W: gate done", c.W, 2, 3), ("W: first row's sums here", c.W, 2, 6), ("W io: last job sent", c.W, 1, 1), ("W: all o in place", c.W, 2, 4), ("W: o_proj done", c.W, 2, 5)],
        }.get(kind, [])  # fmt: skip
        rows += [("owner: sums here", c.own, 0, 3), ("owner: chip sum sent", c.own, 0, 4), ("lane: output out", c.lanes, 0, 2), ("owner: chips' sums here", c.own, 0, 5), ("owner: products done", c.own, 0, 6), ("user: all arrived", c.user, 0, 3), ("user: scalars sent", c.user, 0, 4), ("hub: scalars here", [c.hub], 0, 3),
                 ("owner: input sent", c.own, 0, 8), ("hub: input sent", [c.hub], 0, 7)]  # fmt: skip
        n = {MOE: "experts", SWA: "window", DSA: "sparse", ENG: "engram", DENSE: "dense"}[kind]
        print(f"RES {r} rows, {n} item of layer {it[k][1]}: {us(S(c.W, 2, 0, k + 1).min()):.1f} us to the next input | " + ", ".join(f"{name} {us(S(cs, who, j)).max():.1f} ({np.median(us(S(cs, who, j))):.1f})" for name, cs, who, j in rows if len(cs)), flush=True)
        if kind == DSA and "HY41_SPEC_LOOPS" in os.environ:
            K, (hist, more, lists) = c.d, (S(c.d, 0, j) / 1350 for j in (10, 11, 12))
            at = lambda cs, j: f"{us(S(cs, 0, j)).max():.1f} ({np.median(us(S(cs, 0, j))):.1f})"
            hubs = [K[SB.hub_of(i)] for i in range(min(r, SB.NB))]
            print(f"RES   the last batch's choice: sums passed on {at(K, 1)}, first histograms sent {at(K, 4)}, all lists sent {at(K, 5)}, batch done {at(K, 9)}; row's hub (cut known, own list sent, chosen groups sent): "
                  + ", ".join("/".join(f"{us(S([h], 0, j))[0]:.1f}" for j in (6, 7, 8)) for h in hubs) + f"; in the loops, max (median) us of a core: first histograms {hist.max():.1f} ({np.median(hist):.1f}), further ones {more.max():.1f} ({np.median(more):.1f}), lists {lists.max():.1f} ({np.median(lists):.1f})", flush=True)
    d.arena.now = None


if __name__ == "__main__":
    lo, hi = (int(x) for x in sys.argv[1].split("-"))
    if "stages" in sys.argv:
        os.environ["HY41_SPEC_LOOPS"] = "1"
    known = ("reason", "code", "agentic", "mixed4k", "long32k", "own_bio", "own_chem", "own_phys", "own_quantum")
    texts = next((x.split(",") for x in sys.argv[2:] if set(x.split(",")) <= set(known)), ["mixed4k" if {"long", "model"} & set(sys.argv) else "reason"])
    main(list(range(lo, hi + 1)), texts, sys.argv[2:])
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)
