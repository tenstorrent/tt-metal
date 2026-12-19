# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sliding-window rings (DFLASH_SWR): the sliding layers' KV block layout (_SlidingRings: per-request rings, scratch,
window snapshots) and the release snapshot (DFLASH_SWR_RELSNAP)."""

import torch

import ttnn

from .vllm_batched_config import SWR_COARSE, SWR_POOL, SWR_PROMOTE, SWR_R, SWR_RING_SNAP, SWR_SCR, SWR_SNAP, SWR_TAIL


class _SlidingRings:
    """The sliding-window layers' KV blocks (DFLASH_SWR). A sliding layer attends only the last `window` (128)
    positions, so its cache holds, per drafter cache p (a request's ring follows its drafter cache across slot remaps),
    a ring of R blocks (logical block b at 1 + p R + b mod R), a scratch region (a resumed prompt's suffix: the
    resumed prefill's attention reads its own rows from the cache) and a pool of window snapshots: the 2 blocks before
    each multiple x of SNAP inside a prompt, keyed by a hash of the prompt's first x tokens. A prompt resumes (prefix
    cache hit) at the largest snapshot x <= vLLM's cached length: its window before x is read from the snapshot.
    Block 0 takes every write no one reads (vLLM's null block, padding rows, positions outside any window)."""

    def __init__(self, mesh, phys, width, bs=64):
        import collections

        self.mesh, self.phys, self.W, self.bs = mesh, phys, width, bs
        self.ring0 = 1
        self.scr0 = 1 + phys * SWR_R
        self.pool0 = self.scr0 + SWR_SCR
        self.blocks = self.pool0 + SWR_POOL
        b = torch.arange(width)
        self.rows = torch.stack([1 + p * SWR_R + b % SWR_R for p in range(phys)]).int()  # [phys, W]
        self.snaps = collections.OrderedDict()  # key -> pair index j (blocks pool0 + 2 j, + 1)
        self.coarse = collections.OrderedDict()  # the snapshots away from a prompt's end (evicted before the tail ones)
        self.free = list(range(SWR_POOL // 2))
        self.ctx = None
        self.pft = None  # (traced resumed prefill: its persistent tables, returned by prefill_tables)
        self._zeros = {}
        self.stats = dict(hit=0, miss=0, made=0, dup=0, evict=0)

    @staticmethod
    def chain(toks, n):
        """Hash of toks[:x] for every multiple x of SNAP up to n (chained per SNAP tokens)."""
        import hashlib

        import numpy as np

        a = np.asarray(toks[:n], dtype=np.int32)
        out, h = {}, b""
        for x in range(SWR_SNAP, n + 1, SWR_SNAP):
            h = hashlib.blake2b(h + a[x - SWR_SNAP : x].tobytes(), digest_size=16).digest()
            out[x] = h
        return out

    def pick(self, keys, v, n, top):
        """The resume position for a prompt of n tokens whose cache hit allows v: the largest snapshot x <= v."""
        x = v // SWR_SNAP * SWR_SNAP
        while x > 0:
            k = keys.get(x)
            if k in self.snaps and x + (1 << max(7, (n - x - 1).bit_length())) <= top:
                self.snaps.move_to_end(k)
                if SWR_PROMOTE:
                    self.coarse.pop(k, None)
                self.stats["hit"] += 1
                return x
            x -= SWR_SNAP
        self.stats["miss"] += 1 if v > 0 else 0
        return 0

    def has(self, keys, x):
        """Whether a snapshot of the window before position x (a multiple of SWR_SNAP) is held; marks it recently used."""
        k = keys.get(x)
        if k in self.snaps:
            self.snaps.move_to_end(k)
            if k in self.coarse:
                if SWR_PROMOTE:
                    del self.coarse[k]
                else:
                    self.coarse.move_to_end(k)
            return True
        return False

    def plan(self, p, n, S0, keys):
        """A request's prefill context: drafter cache p, prompt length n, resumed at S0 (a snapshot or 0)."""
        bs = self.bs
        win = None
        if S0 > 0:
            j = self.snaps[keys[S0]]
            win = (self.pool0 + 2 * j, self.pool0 + 2 * j + 1)
        nv = -(-n // bs)
        snap_blocks, snap3 = {}, {}
        ring_lo = n - SWR_R * bs
        for x in range(SWR_SNAP, n + 1, SWR_SNAP):
            if x - 128 < S0 or (x > ring_lo and not SWR_RING_SNAP):
                continue
            if (
                x % SWR_COARSE and x < n - SWR_TAIL
            ):  # (fine snapshots only near the prompt's end: a later turn resumes there)
                continue
            k = keys[x]
            if k in self.snaps:
                self.snaps.move_to_end(k)
                self.stats["dup"] += 1
                continue
            if not self.free:
                if self.coarse:  # (a later turn resumes near a prompt's end: keep those snapshots longest)
                    old, _ = self.coarse.popitem(last=False)
                    j_ = self.snaps.pop(old)
                else:
                    old, j_ = self.snaps.popitem(last=False)
                self.free.append(j_)
                self.stats["evict"] += 1
            j = self.free.pop()
            self.snaps[k] = j
            if x < n - SWR_TAIL:
                self.coarse[k] = True
            self.stats["made"] += 1
            for b_, d_ in ((x // bs - 2, self.pool0 + 2 * j), (x // bs - 1, self.pool0 + 2 * j + 1)):
                # (a block the prefill writes into the request's ring: a third fill copies it into the snapshot)
                (snap3 if b_ >= nv - SWR_R else snap_blocks)[b_] = d_
        return dict(p=p, n=n, nv=nv, S0=S0, win=win, snap=snap_blocks, snap3=snap3, dev={})

    def _dest(self, ctx, b):
        """Where the prefill writes logical block b of the request (fill: ring / snapshot / block 0)."""
        if b >= ctx["nv"]:
            return 0
        if b >= ctx["nv"] - SWR_R:
            return 1 + ctx["p"] * SWR_R + b % SWR_R
        return ctx["snap"].get(b, 0)

    def _put(self, t):
        return ttnn.from_torch(t.reshape(1, -1).int(), dtype=ttnn.int32, device=self.mesh,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip

    def zero_like(self, t):
        key = (tuple(t.shape), t.dtype, t.layout)
        z = self._zeros.get(key)
        if z is None:
            z = self._zeros[key] = ttnn.from_torch(
                torch.zeros(tuple(t.shape), dtype=torch.int32), dtype=t.dtype, layout=t.layout, device=self.mesh,
                memory_config=t.memory_config(), mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        return z

    def host_tables(self, ctx, S0, seq_len, Wp):
        """The resumed prefill's tables on the host (a traced prefill writes them into its persistent ones): fill1 (the
        suffix into scratch), sdpa (the sliding SDPA's read table), fill2 (ring / snapshot / block 0), fill3 (snapshots of
        ring blocks, else block 0). ctx None (warmup): every write to block 0."""
        bs = self.bs
        nb = -(-int(seq_len) // bs)
        s0b = S0 // bs
        z = torch.zeros(nb, dtype=torch.int32)
        if ctx is None:
            return dict(fill1=z, sdpa=torch.zeros(Wp, dtype=torch.int32), fill2=z, fill3=z)
        sd = torch.full((Wp,), -1, dtype=torch.int32)
        sd[:s0b] = 0
        if S0 == ctx["S0"] and ctx["win"] is not None:
            sd[s0b - 2], sd[s0b - 1] = ctx["win"]
        else:
            for b in (s0b - 2, s0b - 1):
                sd[b] = 1 + ctx["p"] * SWR_R + b % SWR_R
        sd[s0b : s0b + nb] = self.scr0 + torch.arange(nb, dtype=torch.int32)
        s3 = ctx.get("snap3") or {}
        return dict(fill1=self.scr0 + torch.arange(nb, dtype=torch.int32), sdpa=sd,
                    fill2=torch.tensor([self._dest(ctx, s0b + i) for i in range(nb)], dtype=torch.int32),
                    fill3=torch.tensor([s3.get(s0b + i, 0) for i in range(nb)], dtype=torch.int32))  # fmt: skip

    def prefill_tables(self, mesh, chunk, seq_len, batch_size, page_table):
        if self.pft is not None:
            return self.pft
        ctx = self.ctx
        if ctx is None or batch_size != 1:  # (warmups: every sliding write to block 0)
            out = dict(pt=None if page_table is None else self.zero_like(page_table))
            if chunk is not None:
                out["fill1"] = self.zero_like(chunk[0])
                out["sdpa"] = None if chunk[3] is None else self.zero_like(chunk[3])
                if chunk[3] is None and page_table is not None:
                    out["sdpa"] = out["pt"]
            return out
        bs = self.bs
        S0 = int(chunk[1]) if chunk is not None else 0
        key = (S0, int(seq_len))
        got = ctx["dev"].get(key)
        if got is not None:
            return got
        nb = -(-int(seq_len) // bs)
        s0b = S0 // bs
        fill = torch.tensor([self._dest(ctx, s0b + i) for i in range(nb)], dtype=torch.int32)
        s3 = ctx.get("snap3") or {}
        fill3 = None
        if any(s0b <= b < s0b + nb for b in s3):
            fill3 = self._put(torch.tensor([s3.get(s0b + i, 0) for i in range(nb)], dtype=torch.int32))
        if chunk is None:
            got = dict(pt=self._put(fill), user0=True)
        else:
            Wp = max(int(chunk[3].shape[-1]) if chunk[3] is not None else int(page_table.shape[-1]), s0b + nb)
            sd = torch.full((Wp,), -1, dtype=torch.int32)
            sd[:s0b] = 0
            if S0 == ctx["S0"] and ctx["win"] is not None:
                sd[s0b - 2], sd[s0b - 1] = ctx["win"]
            else:  # (a later chunk of the same prompt: the previous chunk wrote the ring)
                for b in (s0b - 2, s0b - 1):
                    sd[b] = 1 + ctx["p"] * SWR_R + b % SWR_R
            sd[s0b : s0b + nb] = self.scr0 + torch.arange(nb, dtype=torch.int32)
            assert nb <= SWR_SCR, (nb, SWR_SCR)
            got = dict(pt=page_table, fill1=self._put(self.scr0 + torch.arange(nb, dtype=torch.int32)),
                       sdpa=self._put(sd), fill2=self._put(fill))  # fmt: skip
        if fill3 is not None:
            got["fill3"] = fill3
        ctx["dev"][key] = got
        return got

    def release(self, ctx):
        for d in ctx["dev"].values():
            for k, t in d.items():
                if isinstance(t, ttnn.Tensor) and k != "pt" or (k == "pt" and d.get("user0")):
                    t.deallocate(True)
        ctx["dev"] = {}


class _SwrMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: the sliding-window rings' release snapshot."""

    def _swr_copy(self, src, dst):
        """(lv RELSNAP) copy the sliding layers' K / V blocks src (2 block ids) to dst (2 block ids), on device."""
        m = self.model[0]
        mesh = self._dflash.mesh
        pt = ttnn.from_torch(torch.tensor([list(dst)], dtype=torch.int32), dtype=ttnn.int32, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        for i, layer in enumerate(m.layers):
            if not layer.self_attn.config.sliding_window:
                continue
            for cache in self._lv_kv[i][:2]:
                sh = list(cache.shape)
                parts = [ttnn.slice(cache, [b, 0, 0, 0], [b + 1, sh[1], sh[2], sh[3]]) for b in src]
                x = ttnn.concat(parts, dim=2)
                for t in parts:
                    t.deallocate(True)
                ttnn.experimental.paged_fill_cache(cache, x, pt, batch_idx=0)
                x.deallocate(True)
        pt.deallocate(True)

    def _relsnap(self, slot):
        """(lv RELSNAP) the window before the last SNAP-aligned position x of the request's tokens (hist: prompt +
        output; positions below len - 2 hold KV of exactly those tokens) from its ring into the snapshot pool, keyed by
        the hash of hist[:x], so the next turn (whose prompt starts with them) resumes at x, not at this prompt's end.
        """
        h = self._hist[slot]
        sw = self._swr
        if h is None:
            return
        x = (len(h) - 2) // SWR_SNAP * SWR_SNAP
        if x <= self._plen[slot] or x < 2 * sw.bs:
            return
        k = _SlidingRings.chain(h, x)[x]
        if k in sw.snaps:
            sw.snaps.move_to_end(k)
            return
        if not sw.free:
            if sw.coarse:
                old, _ = sw.coarse.popitem(last=False)
                j_ = sw.snaps.pop(old)
            else:
                old, j_ = sw.snaps.popitem(last=False)
            sw.free.append(j_)
            sw.stats["evict"] += 1
        j = sw.free.pop()
        sw.snaps[k] = j
        p = self._phys[slot]
        src = tuple(1 + p * SWR_R + b % SWR_R for b in (x // sw.bs - 2, x // sw.bs - 1))
        self._swr_copy(src, (sw.pool0 + 2 * j, sw.pool0 + 2 * j + 1))
        sw.stats["rel"] = sw.stats.get("rel", 0) + 1
        self._bstats["relsnap"] = self._bstats.get("relsnap", 0) + 1
