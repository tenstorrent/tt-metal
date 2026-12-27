# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the model wants to say at one place of a text, reached as the server reached it: prompt through prefill in calls of 2048, its last token and the
reply's through decode, forced. Made for replies that go on with a wrong special token behind their JSON (REPORT.md, "Open: replies that do not end cleanly").

  python tests/test_ends.py TEXTS.json OUT.npz [one=SECONDS] [sixteen=SECONDS]      (tools/djob.sh; tables in RAM)

TEXTS.json: [{"name", "ids": all tokens up to the place, "prompt": how many of them are the prompt, "group", ...}], most wanted first. one: with the one-user program, a
conversation's next text from a snapshot at the last multiple of 256 they have in common, as the prefix cache does it. sixteen: 16 texts at a time, the shortest
first, each prompt read from 0. No new text is begun after SECONDS (default 600 and 200; 0: not at all); what is left out is named.
OUT.npz, per program P of one, sixteen: P_name, P_logits (ids FIRST.. of the vocabulary: all special tokens), P_all (log of the sum of exp(logits / 0.9) over all tokens),
P_top (5 ids), P_topv. A check, not a measurement: the first text read once more from 0 at the end must give the same logits bit for bit."""
import json, os, sys, time

import numpy as np

T, FIRST, NAMED = 0.9, 120000, {120025: "end of turn", 120043: "</arg_value>", 120030: "</think>"}
ok = True


def check(name, good, note=""):
    global ok
    ok &= bool(good)
    print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)


def common(a, b):
    n = min(len(a), len(b))
    d = np.flatnonzero(a[:n] != b[:n])
    return int(d[0]) if len(d) else n


def reload(rows):
    """rows: (slot, position, ids with two pads in front) or None"""
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, Reload

    return Reload(np.array([r[0] if r else -1 for r in rows], np.int32), np.array([r[1] if r else -1 for r in rows], np.int32),
                  np.array([r[2][r[1] : r[1] + 3] if r else [PAD_ID] * 3 for r in rows], np.int32), [GREEDY] * len(rows))


def read(b, slot, h, at, n):
    """positions at .. n - 1, at a multiple of 256, in the server's calls: up to 2048 tokens"""
    while at < n:
        e = min(n, at + 2048)
        b.prefill(slot, h[at : e + 2], at, e, "none", None)
        at = e


class Table:
    def __init__(self, what):
        self.what, self.rows = what, []

    def add(self, name, x, note=""):
        assert np.isfinite(x).all() and np.abs(x).max() > 0, name
        v = x.astype(np.float64) / T
        z = v.max() + np.log(np.exp(v - v.max()).sum())
        top = np.argsort(-x)[:5]
        self.rows.append((name, x[FIRST:].copy(), z, top, x[top]))
        p = np.exp(v[FIRST:] - z)
        named = [p[i - FIRST] for i in NAMED]
        print(f"RES {self.what} {name}: " + ", ".join(f"p({i} {s}) {q:.3e}" for (i, s), q in zip(NAMED.items(), named)) + f", other ids from {FIRST} {p.sum() - sum(named):.3e}; first choice {top[0]} {np.exp(x[top[0]] / T - z):.4f}{note}", flush=True)

    def out(self):
        if not self.rows:
            return {}
        n, l, z, t, v = zip(*self.rows)
        l, z = np.stack(l), np.array(z)
        p = np.exp(l.astype(np.float64) / T - z[:, None])
        named = [p[:, i - FIRST].sum() for i in NAMED]
        print(f"RES {self.what}, sum over {len(n)} texts at T {T}: " + ", ".join(f"p({i} {s}) {q:.4f}" for (i, s), q in zip(NAMED.items(), named)) + f", other ids from {FIRST} {p.sum() - sum(named):.4f}", flush=True)
        return {f"{self.what}_{k}": w for k, w in (("name", np.array(n)), ("logits", l), ("all", z), ("top", np.stack(t)), ("topv", np.stack(v)))}


def one_user(b, texts, seconds, slot, save, sync):
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep

    out, t0, have, snaps, first, read_n, forced = Table("one"), time.time(), np.zeros(0, np.int32), {}, None, 0, 0

    def text(ids, prompt, reuse=True):
        """-> logits behind ids; have: what the slot holds; snaps: position -> entry"""
        nonlocal have, read_n, forced
        same = min(common(have, ids), prompt - 1) if reuse else 0
        for p in [p for p in snaps if p > same]:
            del snaps[p]
        at, h = max(snaps, default=0), np.r_[[120002, 120002], ids].astype(np.int32)
        b.release(slot)
        if at:
            b.snapshot_load(snaps[at], slot, at)
        read(b, slot, h, at, prompt - 1)
        for p in range(prompt - 1, len(ids)):
            last = p == len(ids) - 1
            x = b.decode(DecodeStep(1, "logits" if last else "token", reload([(slot, p, h)])))
            if p == prompt - 1:
                keep((prompt - 1) // 256 * 256)  # as the server: behind the prompt, from the ring, which holds 1024 positions
        read_n, forced, have = read_n + prompt - 1 - at, forced + len(ids) - prompt + 1, ids
        keep(len(ids) // 256 * 256)
        return x["out"][0].copy(), at

    def keep(p):
        if p and p not in snaps:
            free = set(range(SNAPSHOTS)) - set(snaps.values())
            if not free:
                free = {snaps.pop(min(snaps))}
            snaps[p] = min(free)
            b.snapshot_save(slot, p, snaps[p])

    groups = {}
    for t in texts:
        groups.setdefault(t.get("group", t["name"]), []).append(t)
    left = []
    for g in groups.values():
        for t in sorted(g, key=lambda t: len(t["ids"])):
            if time.time() - t0 > seconds:
                left.append(t["name"])
                continue
            x, at = text(t["ids"], t["prompt"])
            first = first or (t, x if not at else text(t["ids"], t["prompt"], False)[0])
            out.add(t["name"], x, f"; {t['prompt']} + {len(t['ids']) - t['prompt']} tokens, from {at}, {time.time() - t0:.0f} s")
            if len(out.rows) % 10 == 0:
                save(out, False)
    sync()
    print(f"RES one: {len(out.rows)} of {len(texts)} texts in {time.time() - t0:.0f} s, {read_n} tokens read, {forced} steps; left out {left}", flush=True)
    if first:
        again = text(first[0]["ids"], first[0]["prompt"], False)[0]
        check("one: the first text once more from 0, every logit the same", (again == first[1]).all(), f"{int((again != first[1]).sum())} differ")
    return out


def sixteen(b, texts, seconds, slots, save, sync):
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep

    out, t0, order, took = Table("sixteen"), time.time(), sorted(texts, key=lambda t: len(t["ids"])), 0.0
    while order and time.time() - t0 + took < seconds:
        now, order, t1 = order[:16], order[16:], time.time()
        h = [np.r_[[120002, 120002], t["ids"]].astype(np.int32) for t in now]
        for s in slots:
            b.release(s)
        for s, t, x in zip(slots, now, h):
            read(b, s, x, 0, t["prompt"] - 1)
        for k in range(max(len(t["ids"]) - t["prompt"] + 1 for t in now)):
            pos = [t["prompt"] - 1 + k for t in now]
            ends = [u for u, t in enumerate(now) if pos[u] == len(t["ids"]) - 1]
            rows = [(slots[u], pos[u], h[u]) if u < len(now) and pos[u] < len(now[u]["ids"]) else None for u in range(16)]
            x = b.decode(DecodeStep(16, "logits" if ends else "token", reload(rows)))
            for u in ends:
                out.add(now[u]["name"], x["out"][u].copy())
        sync()
        took = time.time() - t1
        print(f"RES sixteen: {len(out.rows)} texts, {time.time() - t0:.0f} s", flush=True)
        save(out, False)
    print(f"RES sixteen: left out {[t['name'] for t in order]}", flush=True)
    return out


SNAPSHOTS = 24


def main(path, to, limit):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tests.test_step16 import stuck
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend

    torch.set_num_threads(4)
    texts = json.load(open(path))
    for t in texts:
        t["ids"] = np.asarray(t["ids"], np.int32)
        assert 1 < t["prompt"] <= len(t["ids"]), t["name"]
    assert len({t["name"] for t in texts}) == len(texts)
    longest = max(len(t["ids"]) for t in texts)
    short = sorted(len(t["ids"]) for t in texts)
    size16 = next((v for v in reversed(short) if 16 * (v // 256 + 2) <= 4096), 0)  # the 16 rows' pages: a million tokens at most
    k1, k16 = longest // 256 + 2, size16 // 256 + 2
    os.environ["HY41_POOL_TOKENS"] = str(max(1 << 18, 2048 * -(-(1 + max(k1, 16 * k16)) // 8)))
    os.environ["HY41_SIXTEEN"], os.environ["HY41_SPEC"], os.environ["HY41_SNAPSHOTS"] = "1", "0", str(SNAPSHOTS)
    res = {}

    def save(table, last):
        n, l, z, t, v = zip(*table.rows)
        res.update({f"{table.what}_{k}": np.array(w) for k, w in (("name", n), ("logits", l), ("all", z), ("top", t), ("topv", v))})
        np.savez(to + ".part.npz", first=FIRST, T=T, **res)

    print(f"RES {len(texts)} texts, {short[0]} to {longest} tokens, {sum(t['prompt'] for t in texts)} in prompts, {sum(len(t['ids']) - t['prompt'] for t in texts)} in replies", flush=True)
    slots = np.random.default_rng(11).permutation(16).tolist()
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        print("RES loaded", flush=True)
        sync, out = lambda: ttnn.synchronize_device(m), {}
        if limit["one"]:
            b.write_pages(slots[0], 0, np.r_[1 + np.arange(k1), 0])
            out.update(one_user(b, texts, limit["one"], slots[0], save, sync).out())
        if limit["sixteen"]:
            for u, s in enumerate(slots):
                b.write_pages(s, 0, np.r_[1 + u * k16 + np.arange(k16), 0])
            out.update(sixteen(b, [t for t in texts if len(t["ids"]) <= size16], limit["sixteen"], slots, save, sync).out())
            check("16 users: no wait gave up", not (stuck(b.sixteen.d, "16 users") if b.arena.now == "sixteen" else False))
        np.savez(to, first=FIRST, T=T, **out)
        b.close()
    print("RES", "PASS" if ok else "FAIL", flush=True)
    sys.exit(not ok)


if __name__ == "__main__":
    limits = dict(one=600.0, sixteen=200.0)
    limits.update({k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    main(sys.argv[1], sys.argv[2], limits)
