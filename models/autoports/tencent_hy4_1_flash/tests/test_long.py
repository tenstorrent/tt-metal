# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Accuracy at lengths where fp32 cannot start from position 0: the boards read a long text, go on behind it, and their state is kept for ref/on_state.py.

  python tests/test_long.py controls [NAME]  (tools/djob.sh)  own_swe32k behind 8192 .. 32768 and own_131k behind 130,304 tokens: fp32 of the whole text exists there
  python tests/test_long.py text        (tools/djob.sh)  long1m (ref/long_text.py): 32,768 to 1,047,808 tokens of one text; behind each a question and 640 tokens at 0.9
  python tests/test_long.py second      (tools/djob.sh)  own_131k_b behind 127,744 tokens: every token the model wrote behind a prompt of 128,000. Bar: REPORT.md, fixed before the text existed
  python tests/test_long.py files       (tools/djob.sh)  own_131k's prompt (repository files), 3456 positions behind 28,672 and behind 126,976, as own_131k_files: a comparison, no bar
  python tests/test_long.py near        (tools/djob.sh)  long1m's first 8192 tokens, then 512 more of the same source file, forced, as long1m_near, with the state: why single positions miss
  python tests/test_long.py score NAME ...               no boards: the boards against fp32 on their state, and against the whole pass where there is one

One prefill per text, in calls of 2048 as the server's. At a fork the window rings are copied and the table's blocks shared with another slot, as behind a
prefix hit, and the one-user program goes on there; the text itself then goes on in the first slot. A state is written to <work>/long/NAME (up to 15 GB)."""
import json, os, sys, time
import numpy as np

WORK = os.environ.get("HY41_LONG", "/home/ttuser/bringup-hy41-opus56/work/long")
OWN, V = "/home/ttuser/bringup-hy41-opus56/work/own", 120832


def cases(which):
    """-> [(name, ids, [(P, forced tokens from P on, steps, first scored row)])]"""
    if which == "text":
        with np.load(f"{OWN}/long1m.npz") as z:
            return [("long1m", z["body"], [(int(P), t, 768, 127) for P, t in zip(z["forks"], z["tails"])])]
    if which == "near":
        ids = np.load(f"{OWN}/long1m.npz")["body"][: 8192 + 512].astype(np.int32)
        return [("long1m_near", ids, [(8192, ids[8192:], 512, 0)])]
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden

    if which == "second":  # a second text of the model's own at 131K, its bar fixed in REPORT.md before it existed: every token it wrote, the first one follows the prompt's last
        g, start, P = Golden("own_131k_b"), 128000, 127744
        assert g.model_mask[start] and not g.model_mask[start - 1]
        ids = np.asarray(g.tokens).astype(np.int32)
        return [("own_131k_b", ids, [(P, ids[P:], len(ids) - 1 - P, start - 1 - P)])]
    if which == "files":  # repository files in own_131k's prompt, near its start and near its end: the same kind of text, fp32 from its last hidden states
        ids = np.asarray(Golden("own_131k").tokens).astype(np.int32)
        return [("own_131k_files", ids, [(P, ids[P : P + 3456], 3456, 0) for P in (28672, 126976)])]
    out = []
    for name, forks in (("own_swe32k", (8192, 16384, 24576, 32768)), ("own_131k", (130304,))):
        ids = np.asarray(Golden(name).tokens).astype(np.int32)
        out.append((name, ids, [(P, ids[P : P + 640], 640, 0) for P in forks]))
    return out


class Reader:
    def __init__(self, b):
        self.d, self.m = b.u.d, b.m

    def ring(self, slot, end, n):
        """[30, n, 640] fp32 of positions end - n .. end - 1"""
        import ttnn

        ttnn.synchronize_device(self.m)
        a = ttnn.to_torch(ttnn.get_device_tensors(self.d.ring)[0]).numpy().reshape(len(self.d.swa), self.d.rings, 32, -1)[:, slot]
        x = np.ascontiguousarray(a).view(np.uint16).reshape(-1, 32, 20, 2, 2, 16, 16).transpose(0, 1, 3, 5, 2, 4, 6).reshape(-1, 1024, 640)
        return (x[:, np.arange(end - n, end) % 1024].astype(np.uint32) << 16).view(np.float32)

    def pools(self, path, table, forks):
        """rows of the shared table's blocks to lat_LL, key_LL; the forks' own ones, from P on, into forks[P]"""
        import ttnn

        d, nd, nb = self.d, len(self.d.dsa), len(table)
        lat = [np.lib.format.open_memmap(f"{path}/lat_{l:02d}.npy", "w+", np.uint16, (nb * 64, 4, 576)) for l in d.dsa]
        key = np.zeros((nd, nb * 64, 128), np.float32)
        rows = lambda a, i, t: np.ascontiguousarray(a[i, t]).view(np.uint16).reshape(len(t) * 16, 36, 4, 16).transpose(0, 2, 1, 3).reshape(-1, 4, 576)

        def keys(a, i, t):
            k = np.ascontiguousarray(a[i, t]).view(np.uint8).reshape(len(t), 4, 544)
            v = k[..., 32:].reshape(len(t), 4, 2, 16, 16)
            x = np.exp2(k[..., :32].reshape(len(t), 4, 2, 16, 1).astype(np.float32) - 127) * ((v & 127) / np.float32(64)) * np.where(v >> 7, np.float32(-1), np.float32(1))
            return x.transpose(0, 3, 1, 2, 4).reshape(-1, 128)

        for c in range(4):
            a = ttnn.to_torch(ttnn.get_device_tensors(d.pool[0])[c]).numpy().reshape(nd, d.pool_blocks, 16, -1)
            k = ttnn.to_torch(ttnn.get_device_tensors(d.pool[1])[c]).numpy().reshape(nd, d.key_pages, -1)
            for i in range(nd):
                lat[i][c::4] = rows(a, i, table)
                key[i, c::4] = keys(k, i, table)
                for f in forks.values():
                    f["lat"][i].reshape(-1, 4, 576)[c::4] = (rows(a, i, f["blocks"]).astype(np.uint32) << 16).view(np.float32)[: len(f["lat"][i]) // 16]
                    f["key"][i][c::4] = keys(k, i, f["blocks"])[: len(f["key"][i]) // 4]
            print(f"state of chip {c} read, {time.time() - self.t0:.0f} s", flush=True)
            del a, k
        for i, l in enumerate(d.dsa):
            np.save(f"{path}/key_{l:02d}.npy", key[i])
            lat[i].flush()


def boards(which, names=()):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID, Sampling

    torch.set_num_threads(2)
    todo = [c for c in cases(which) if not names or c[0] in names]
    assert todo and all(P % 256 == 0 for _, _, forks in todo for P, *_ in forks), "prompts are cut at blocks"
    need = 1 + sum(-(-forks[-1][0] // 256) + sum(-(-n // 256) for _, _, n, _ in forks) for _, _, forks in todo)
    os.environ["HY41_POOL_TOKENS"] = str((need + 7) // 8 * 8 * 256)
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_SPEC"] = "0"
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20 if which == "text" else 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        u, r, free = b.u, Reader(b), 1
        r.t0, state = time.time(), which in ("controls", "text", "near")  # for ref/on_state; the others have fp32 of the whole text
        for case, (name, ids, forks) in enumerate(todo):
            path, slot, nb = f"{WORK}/{name}", 2 * case, forks[-1][0] // 256
            os.makedirs(path, exist_ok=True)
            table, free = np.arange(free, free + nb), free + nb
            b.write_pages(slot, 0, np.r_[table, 0])
            hist, at, kept, meta = np.r_[[PAD_ID, PAD_ID], ids].astype(np.int32), 0, {}, []
            for P, tail, steps, first in forks:
                while at < P:
                    e = min(P, at + 2048)
                    b.prefill(slot, hist[at : e + 2], at, e, "none", None)
                    if at % 65536 == 0:
                        print(f"{name}: position {at}, {time.time() - r.t0:.0f} s", flush=True)
                    at = e
                ring, own = r.ring(slot, P, 512) if state else None, np.arange(free, free + -(-steps // 256))
                free += len(own)
                print(f"RES {name}: {P} tokens read, {time.time() - r.t0:.0f} s", flush=True)
                b.snapshot_save(slot, P, 0)
                b.write_pages(slot + 1, 0, np.r_[table[: P // 256], own, 0][:4096])
                b.snapshot_load(0, slot + 1, P)
                seq, x = [int(v) for v in hist[P : P + 2]] + [int(v) for v in tail], np.lib.format.open_memmap(f"{path}/dev_{P}.npy", "w+", np.float32, (steps - first, V))
                for i in range(steps):
                    u.force(seq[i : i + 3], P + i, slot + 1, Sampling(0.9, 1000 + P))
                    feed = u.step()
                    ttnn.synchronize_device(m)
                    if i >= first:
                        x[i - first] = u.d.read_logits()
                    t = u.token(feed)
                    if len(seq) < i + 4:
                        seq.append(t)
                x.flush()
                ids_ = np.array(seq[: steps + 2], np.int32)
                if state:
                    kept[P] = dict(ids=ids_, ring=ring, win=r.ring(slot + 1, P + steps, steps), blocks=own, lat=np.zeros((12, steps, 576), np.float32), key=np.zeros((12, steps // 4, 128), np.float32))
                meta.append(dict(P=P, first=first, n=steps - first))
                print(f"RES {name}: {steps} steps behind {P}, to position {P + steps - 1}, {time.time() - r.t0:.0f} s; finite {bool(np.isfinite(x).all())}; tokens {seq[-8:]}", flush=True)
            if state:
                r.pools(path, table, kept)
            for P, f in kept.items():
                np.savez(f"{path}/fork_{P}.npz", **{k: v for k, v in f.items() if k != "blocks"})
            json.dump(dict(forks=meta, commit=os.environ.get("HY41_COMMIT", "")), open(f"{path}/meta.json", "w"))
        bad = u.d.stuck_report()
        b.close()
    print("RES", "FAIL" if bad else "done", f"{time.time() - r.t0:.0f} s", flush=True)
    sys.exit(bool(bad))


def score(names):
    import torch
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.on_state import interval, kl_top  # nothing here may import ttnn: that opens the boards

    torch.set_num_threads(4)
    bad, res = [], {}

    def head(g, at, row):
        """fp32 logits from the last hidden states, checked at positions whose logits are stored"""
        from models.autoports.tencent_hy4_1_flash.ref.hy_ref import HyRef

        w, h, known = HyRef().w("lm_head.weight").float(), g.final_hidden(), sorted(row)[:: max(1, len(row) // 16)]
        out = lambda p: torch.nn.functional.linear(h[torch.as_tensor(np.asarray(p))].float(), w).numpy()
        off = float(np.abs(out(known) - g.logits()[[row[p] for p in known]]).max())
        print(f"RES {g.text}: logits from the last hidden states against the stored ones at {len(known)} positions: largest difference {off:.1e}", flush=True)
        assert off < 1e-3
        return out(at)

    for name in names:
        files = name == "own_131k_files"
        g = None if name.startswith("long") else Golden("own_131k" if files else name)
        row = {} if g is None else {int(p): i for i, p in enumerate(g.logit_positions())}
        for f in json.load(open(f"{WORK}/{name}/meta.json"))["forks"]:
            P, first, n = f["P"], f["first"], f["n"]
            load = lambda what: np.load(f"{WORK}/{name}/{what}.npy", mmap_mode="r")
            state = os.path.exists(f"{WORK}/{name}/fp32_{P}_h.npy")
            x = dict(dev=load(f"dev_{P}"), **({k: load(f"fp32_{P}_{k}") for k in "ahe"} if state else {}))
            keep = np.arange(n - 1 if g is None else n) if g is None or files else np.flatnonzero(np.append(g.model_mask, 0)[P + first + 1 : P + first + n + 1])
            if not len(keep):
                print(f"RES {name} behind {P}: no position whose next token the model wrote, not judged", flush=True)
                continue
            if g is not None:
                at = P + first + keep
                x["full"] = g.logits()[[row[int(p)] for p in at]] if all(int(p) in row for p in at) else head(g, at, row)
            if os.path.exists(f"{WORK}/{name}/pass_{P}.npy"):  # tests/test_spec_far.py forks
                x["pass"] = load(f"pass_{P}")
            pairs = [("h", "dev"), ("a", "dev"), ("a", "h"), ("h", "e")] if state else []
            pairs += [("full", "dev")] + ([("full", "h"), ("full", "e")] if state else []) if g is not None else []
            pairs += [("h", "pass"), ("dev", "pass")] if "pass" in x else []
            for p, q in pairs:
                k, t = kl_top(*(x[w] if w == "full" else x[w][keep] for w in (p, q)))
                res[f"{name}/{P}/{p}-{q}"] = np.stack([k, t])
                print(f"RES {name} behind {P}: {p:4s} || {q:3s} KL {k.mean():.5f} +- {interval(k):.5f} (max {k.max():.3f}), top-1 {100 * t.mean():.2f} +- {100 * interval(t):.2f}, {len(k)} positions", flush=True)
            if g is None:  # its token would be the first one behind the text
                k, t = kl_top(x["h"][n - 1 : n], x["dev"][n - 1 : n])
                print(f"RES {name}: last row, position {P + first + n - 1}: KL {k[0]:.5f}, top-1 {'agrees' if t[0] else 'differs'}", flush=True)
            if files:  # not text of the model's own: compared, no bar
                continue
            k, t = res[f"{name}/{P}/{'h' if g is None else 'full'}-dev"]
            ok = k.mean() <= 0.020 and 100 * t.mean() >= 95.0
            bad += [] if ok else [(name, P)]
            print(f"RES {name} behind {P}: KL at most 0.020 and top-1 at least 95.0 {'ok' if ok else 'WRONG'}", flush=True)
    bad += [(name, "nothing judged") for name in names if not any(k.startswith(f"{name}/") for k in res)]
    assert "ttnn" not in sys.modules
    np.savez(f"{WORK}/scores.npz", **res)
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    score(sys.argv[2:]) if sys.argv[1] == "score" else boards(sys.argv[1], sys.argv[2:])
