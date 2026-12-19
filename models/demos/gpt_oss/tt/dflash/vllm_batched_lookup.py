# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-request token state: DFLASH_SAMPLE sampling parameters and seeds, the prompt-lookup history, its index (_KeyIdx
with DFLASH_NPIDX) and lookup (DFLASH_LOOKUP), and the lookup diagnosis counters."""

import os

import torch
from loguru import logger

import ttnn

from .vllm import K
from .vllm_batched_config import (
    DIST_NAMES,
    KQ,
    LOOKUP_BACK,
    LOOKUP_EXPLORE,
    LOOKUP_GATE,
    LOOKUP_MIN,
    LOOKUP_N,
    LOOKUP_SURE,
    SAMPLE,
    USERS,
    _dbin,
)


class _KeyIdx:
    """(DFLASH_NPIDX) prompt-lookup index of one request: a hash of every N-token window, by window end position e,
    in a numpy array. Building it is vectorized (a 100K-token prompt: ~3 ms, vs ~70 ms for the dict it replaces on the
    first decode step); get() scans the array (~40 us at 100K) and returns candidate ends, which the caller verifies
    against the tokens (hash collisions are filtered there)."""

    __slots__ = ("N", "keys", "n")

    def __init__(self, N):
        import numpy as np

        self.N, self.keys, self.n = N, np.empty(4096, dtype=np.uint64), 0

    @staticmethod
    def _hash(win):
        import numpy as np

        h = np.zeros(win.shape[0], dtype=np.uint64)
        for j in range(win.shape[1]):
            h = h * np.uint64(1000003) + win[:, j]
        return h

    def set_from(self, h, done):
        """Index the window ends e in (done, len(h)] (the ones up to done are kept)."""
        import numpy as np

        N, L = self.N, len(h)
        start = max(N, done + 1)
        self.n = min(self.n, max(0, start - N))
        start = self.n + N
        if L < start:
            return
        a = np.asarray(h[start - N : L], dtype=np.uint64)
        k = self._hash(np.lib.stride_tricks.sliding_window_view(a, N))
        need = self.n + k.shape[0]
        if need > self.keys.shape[0]:
            grown = np.empty(max(need, 2 * self.keys.shape[0]), dtype=np.uint64)
            grown[: self.n] = self.keys[: self.n]
            self.keys = grown
        self.keys[self.n : need] = k
        self.n = need

    def get(self, key):
        import numpy as np

        hk = self._hash(np.asarray([key], dtype=np.uint64))[0]
        pos = np.flatnonzero(self.keys[: self.n] == hk)
        if pos.size == 0:
            return None
        return (pos[-16:] + self.N).tolist()


class _LookupMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: sampling parameters and the prompt lookup."""

    # -- DFLASH_SAMPLE ------------------------------------------------------------------------------------------------
    def _samp_rseed(self):
        if getattr(self, "_rseed", None) is None:
            import random as _rnd

            self._rseed = [_rnd.getrandbits(31) for _ in range(USERS)]
        return self._rseed

    def _samp_update(self, sampling, live):
        """Each live row's (seed, temperature, top_k, top_p) from the step's sampling parameters (None: greedy)."""
        if getattr(self, "_samp", None) is None:
            self._samp = [(0, 0.0, 1, 1.0)] * USERS
        rs = self._samp_rseed()
        for u in live:
            if sampling is None:
                self._samp[u] = (rs[u], 0.0, 1, 1.0)
                continue
            seed = self._value(getattr(sampling, "seed", None), u, None)
            seed = rs[u] if seed is None or int(seed) == 0 else int(seed) & 0x7FFFFFFF
            self._samp[u] = (
                seed,
                float(self._value(sampling.temperature, u, 0.0)),
                int(self._value(sampling.top_k, u, 0)),
                float(self._value(sampling.top_p, u, 1.0)),
            )
            self._samp_last = self._samp[u][1:]

    def _samp_prefill(self, sampling, slots):
        """A new request's parameters before its first decode step (DFLASH_PRE_BOOT runs its first round at the end of
        the prefill): the prefill's sampling parameters when it has them (device-sampled prefill), else the last ones a
        decode step gave (one workload's requests share them), else DFLASH_SAMPLE_INIT ("temperature,top_k,top_p",
        default "1.0,32,1.0"); the next decode step replaces them."""
        if getattr(self, "_samp", None) is None:
            self._samp = [(0, 0.0, 1, 1.0)] * USERS
        rs = self._samp_rseed()
        init = getattr(self, "_samp_last", None)
        if init is None:
            t_, k_, p_ = os.environ.get("DFLASH_SAMPLE_INIT", "1.0,32,1.0").split(",")
            init = (float(t_), int(k_), float(p_))
        for i_, s_ in enumerate(slots):
            u = int(s_)
            if u >= USERS:
                continue
            if sampling is not None:
                seed = self._value(getattr(sampling, "seed", None), i_, None)
                seed = rs[u] if seed is None or int(seed) == 0 else int(seed) & 0x7FFFFFFF
                self._samp[u] = (
                    seed,
                    float(self._value(sampling.temperature, i_, 0.0)),
                    int(self._value(sampling.top_k, i_, 0)),
                    float(self._value(sampling.top_p, i_, 1.0)),
                )
            else:
                self._samp[u] = (rs[u],) + tuple(init)

    def _samp_apply(self, verify, us):
        """Load users us' parameters into verify's merge (written when they differ from what it holds)."""
        ag = getattr(verify, "argmax_gather", None) if verify is not None else None
        if ag is None or not getattr(ag, "sample", False):
            return
        samp = getattr(self, "_samp", None) or [(0, 0.0, 1, 1.0)] * USERS
        words = ag.param_words([samp[u] for u in us])
        if getattr(verify, "_samp_w", None) == words:
            return
        host = ttnn.from_torch(torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 8), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(verify.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, ag.params)
        verify._samp_w = words
        self._lstat["samp_w"] = self._lstat.get("samp_w", 0) + 1

    def _samp_b1(self, u):
        if SAMPLE and self._b1 is not None:
            self._samp_apply(self._b1.verify, [u])
            self._samp_apply(getattr(self._b1, "verify4", None), [u])

    def _index_now(self, u):
        import gc

        n = self._idx_pending.pop(u)
        if self._hist[u] is None:
            return
        g = gc.isenabled()
        gc.disable()  # (a 100K-position index makes ~200K tuples: collections mid-build cost up to ~150 ms)
        try:
            self._hist_set(u, n, [])
        finally:
            if g:
                gc.enable()

    def _hist_set(self, u, p0, toks):
        """Row u's tokens from position p0 on are toks (drops what followed); index the new end positions."""
        h = self._hist[u]
        if self._dlh is not None:
            self._dlh.touch(self._phys[u], p0)
        if p0 > len(h):  # (a gap: positions the host never saw; stop looking up for this request)
            self._hist[u] = self._lidx[u] = None
            return
        del h[p0:]
        h.extend(int(t) for t in toks)
        if p0 >= self._plen[u] and any(int(t) in (200002, 200012) for t in toks):
            self._post[u] = True
        idx = self._lidx[u]
        d, done = idx[0], min(idx[1], p0)
        if isinstance(d, _KeyIdx):
            d.set_from(h, done)
            idx[1] = len(h)
            return
        N = LOOKUP_N
        for e in range(max(N, done + 1), len(h) + 1):
            key = tuple(h[e - N : e])
            lst = d.get(key)
            if lst is None:
                d[key] = [e]
            elif lst[-1] != e:
                lst.append(e)
                if len(lst) > 16:
                    del lst[:8]
        idx[1] = len(h)

    def _cand(self, h, best, L):
        out, per = [], L - best
        for i in range(K):
            j = best + i
            while j >= L:
                j -= per
            out.append(h[j])
        return out

    def _lookup(self, u, anchor, pos):
        """7 tokens after the latest earlier occurrence of row u's longest suffix (>= LOOKUP_MIN tokens), or None."""
        h = self._hist[u]
        if h is None:
            self._lstat["why_none"] = self._lstat.get("why_none", 0) + 1
            return None
        if len(h) != pos + 1 or h[pos] != anchor:
            self._lstat["why_len"] = self._lstat.get("why_len", 0) + 1
            if self._lstat["why_len"] < 6:
                logger.info(f"DFLASH_LOOKUP len {len(h)} pos {pos} last {h[-3:]} anchor {anchor}")
            return None
        L, N = len(h), LOOKUP_N
        if L <= N:
            return None
        self._shadow = None
        lst = self._lidx[u][0].get(tuple(h[L - N : L]))
        if not lst:
            self._lstat["why_nokey"] = self._lstat.get("why_nokey", 0) + 1
            return None
        best, bm = None, 0
        for e in reversed(lst[-8:]):
            if e >= L or h[e - N : e] != h[L - N : L]:
                continue
            m = N
            while m < LOOKUP_BACK and e - m - 1 >= 0 and h[e - m - 1] == h[L - m - 1]:
                m += 1
            if m > bm:
                best, bm = e, m
        if best is None or bm < LOOKUP_MIN:
            self._lstat["why_short"] = self._lstat.get("why_short", 0) + 1
            if best is not None:
                self._dskip("short", L - best, bm)
                self._shadow = (
                    u,
                    f"m{min(bm, 9)}s{1 if best - N >= self._plen[u] else 0}",
                    self._cand(h, best, L),
                    L - best,
                )
            return None
        src = 1 if best - N >= self._plen[u] else 0  # (the earlier occurrence: in the prompt or in the output)
        if bm < LOOKUP_SURE and self._lema[u][src] < LOOKUP_GATE * self._dema[u] and self._lskip[u] < LOOKUP_EXPLORE:
            self._lskip[u] += 1
            self._lstat["why_gate"] = self._lstat.get("why_gate", 0) + 1
            self._dskip("gate", L - best, bm)
            self._shadow = (u, f"g{min(bm, 16)}s{src}", self._cand(h, best, L), L - best)
            return None
        self._lskip[u] = 0
        self._lsrc = src
        if getattr(self, "_lkd", None) is None:
            self._lkd = {}
        self._lkd[u] = (L - best, bm, src)  # (lstat "dist" at the round's result)
        out, per = [], L - best
        for i in range(KQ):
            j = best + i
            while j >= L:
                j -= per
            out.append(h[j])
        return out

    def _dskip(self, kind, d, bm):
        """(diagnosis) a lookup candidate not taken (kind short: match < LOOKUP_MIN; gate: the acceptance gate):
        per distance bucket [candidates, sum of match lengths]."""
        b = self._lstat.setdefault("dsk_" + kind, [[0, 0] for _ in DIST_NAMES])[_dbin(d)]
        b[0] += 1
        b[1] += bm

    def _dtaken(self, u, a):
        """(diagnosis) a lookup round's result: per distance bucket [rounds, tokens committed, sum of match lengths,
        rounds copying from the output (else the prompt)]."""
        info = (getattr(self, "_lkd", None) or {}).pop(u, None)
        if info is None:
            return
        d, bm, src = info
        b = self._lstat.setdefault("dist", [[0, 0, 0, 0] for _ in DIST_NAMES])[_dbin(d)]
        b[0] += 1
        b[1] += a
        b[2] += bm
        b[3] += src
