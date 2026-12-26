"""Garbage where a program has to write before it, or anybody behind it, reads: other garbage in front of every run, so that a value that
was not written in this run, or read before it was written, cannot be the right one left by the run before.

    s = State(u, p)                 # u: tt/backend.py OneUser, p: Prefill
    s.spoil(slot, n)                # garbage in the slot's state of its first n tokens, in prefill's DRAM between steps and in the L1 block
    s.read(slot, n) -> {(what, layer): [4, pages, words]}
    Same().add(name, now, before)   # bit for bit the first run's; `before`: what lay there, so that places nobody writes do not count"""
import numpy as np, torch, ttnn


def garbage(rng, shape):
    """any bits, but finite as bf16 and as fp32"""
    return rng.integers(0, 1 << 32, shape, np.uint32) & np.uint32(0xFBFFFBFF)


def put(m, t, a):
    """uint32 [4, ...] -> an existing DRAM tensor of equal shape on every chip, in order with the programs"""
    s = ttnn.get_device_tensors(t)[0].shape
    x = torch.from_numpy(np.ascontiguousarray(a).view(np.int32)).reshape(4, 1, s[-2], s[-1])
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0)), t)


def get(t):
    """-> uint32 [4, pages, words]"""
    x = [ttnn.to_torch(v).numpy() for v in ttnn.get_device_tensors(t)]
    assert x[0].dtype.itemsize == 4
    return np.stack([v.view(np.uint32).reshape(-1, v.shape[-1]) for v in x])


def spoil_all(m, rng, tensors):
    for t in tensors:
        s = ttnn.get_device_tensors(t)[0].shape
        put(m, t, garbage(rng, (4, s[-2], s[-1])))


class Same:
    """compares every run with the first one"""

    def __init__(self):
        self.first, self.wrote, self.bad, self.runs = {}, {}, {}, {}

    def add(self, name, now, before=None):
        """-> number of words that differ. A word counts as written if any run so far changed it"""
        run = self.runs[name] = self.runs.get(name, -1) + 1
        w = np.ones(now.shape, bool) if before is None else now != before
        if run == 0:
            self.first[name], self.wrote[name] = now.copy(), w
            return 0
        self.wrote[name] |= w
        off = self.wrote[name] & (now != self.first[name])
        if off.any():
            self.bad.setdefault(name, []).append((run, int(off.sum()), [int(v[0]) for v in np.nonzero(off)]))
        return int(off.sum())

    def report(self, title):
        for name, v in self.bad.items():
            print(f"RES {title}: {name} DIFFERS from run 0 in (run, words, first place): {v[:6]}", flush=True)
        if not self.bad:
            print(f"RES {title}: the same bits in all runs: {len(self.first)} parts, {sum(int(w.sum()) for w in self.wrote.values())} words written", flush=True)
        return sorted(map(str, self.bad))


class State:
    def __init__(self, u, p, seed=1):
        self.u, self.d, self.p, self.m, self.rng = u, u.d, p, u.d.m, np.random.default_rng(seed)

    def places(self, slot, n):
        """-> [(what, tensor, [layer, pages])]: decode's state of the slot's tokens 0 .. n - 1; for a ring all of it"""
        d, b = self.d, self.d.table[slot, : -(-n // 256)].astype(np.int64)
        k = np.arange(len(d.dsa))[:, None]
        return [("latents", d.pool[0], d.dsa, (k[:, :, None] * d.pool_blocks * 16 + b[None, :, None] * 16 + np.arange(16)).reshape(len(k), -1)),
                ("group keys", d.pool[1], d.dsa, k * d.key_pages + b[None]), ("unfinished group", d.pool[2], d.dsa, k * 16 + slot),
                ("ring", d.ring, d.swa, (np.arange(len(d.swa))[:, None] * d.rings + slot) * 32 + np.arange(32))]  # fmt: skip

    def read(self, slot, n):
        ttnn.synchronize_device(self.m)
        out = {}
        for what, t, layers, pages in self.places(slot, n):
            a = get(t)
            out.update({(what, l): a[:, q] for l, q in zip(layers, pages)})
        return out

    def spoil_state(self, slot, n):
        """-> what lies there now, as read() gives it. Other slots keep theirs"""
        ttnn.synchronize_device(self.m)
        out = {}
        for what, t, layers, pages in self.places(slot, n):
            a = get(t).copy()
            a[:, pages.reshape(-1)] = garbage(self.rng, (4, pages.size, a.shape[2]))
            put(self.m, t, a)
            out.update({(what, l): a[:, q] for l, q in zip(layers, pages)})
        return out

    def spoil_between(self):
        """prefill's DRAM between its steps, and all of the L1 block: whoever runs next has to load its image"""
        from models.autoports.tencent_hy4_1_flash.tt.prefill.device import Stage

        a = self.d.arena
        ttnn.synchronize_device(self.m)
        if a.settle:
            a.settle()  # the host writes engram rows into L1
        for c in self.p.chains.values():
            ts = [c.att[k].t[n] for k, names in (("dsa", ("qa", "hw", "gate", "sel")), ("swa", ("qa", "lat", "kr", "gate", "out"))) if k in c.att for n in names]
            spoil_all(self.m, self.rng, ts + ([c.park.t] if c.park else []))
        Stage(self.m, a.size, a.l1).fill(garbage(self.rng, (4, 110, a.size // 4)))
        a.now = None
        ttnn.synchronize_device(self.m)

    def spoil(self, slot, n):
        before = self.spoil_state(slot, n)
        self.spoil_between()
        return before
