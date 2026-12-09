# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Pure helpers of the P4 W4 driver ``run_rows_tier_w4_v1.py`` (the rows path at 256K / 512K / 1M, ONE layer, ONE chip): numpy / torch and the pure host module ``qsa_rows`` only, so the CPU tests import this file.

W3 (``tier_stats``) kept the token set of every real row of every pass in host memory (about 1 GB per user and pass plus 2.1 GB of outputs at 128K: 50-100 GB at 1M).  W4 records instead

* ``row_digests`` / ``Recorder``: per real row a 4 x uint64 DIGEST of its token set (count, sum, sum of squares, xor of a mixed hash: order independent, so no sort is needed), the CPU reference
  (``qsa_rows.row_set_violation``) on EVERY row of the reference pass R, and the sorted sets of a 1 / ``SAMPLE`` row sample (Jaccard on the sample).  32 B per row and pass: 64 MB for two users at 1M.
* ``OutAcc``: the streaming form of ``tier_stats.out_compare`` (the same numbers from chunk-sized pieces), so only the outputs of pass R are kept (bf16, 8.6 GB at 1M); ``out_hash``: a 64-bit hash of every output row.
* ``compare_recorders``: row-exact comparison of two recorders (passes or users) from the digests; ``ar1_stream``: the W3 hidden stream (bit-identical for the same seed) generated in bf16 without the 8.6 GB float32 copy;
  ``slots_of``: the pool slots driven (slot 0 and the HIGHEST slot, so the largest flat row offset of the pool is written).
"""
import os
import resource
import time

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats as ts
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw

SENT = ts.SENT
SAMPLE = 97  # rows whose position % SAMPLE == 0 keep their sorted token set (Jaccard on the sample)
_K1, _K2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9)
_S29, _S32 = np.uint64(29), np.uint64(32)


def slots_of(users):
    """Pool slots of the two driven (logical) users: slot 0 and the HIGHEST slot of the chain (the largest flat row offset ``slot * cap + position``)."""
    assert users >= 2
    return [0, users - 1]


def max_flat_row(users, cap, total):
    """The highest flat pool row the cell writes: the last prompt row of the highest driven slot."""
    return slots_of(users)[1] * cap + total - 1


def ar1_stream(total, hidden, seed, block=65536):
    """The W3 hidden stream (one AR(1) process of unit variance, ``tier_stats`` / ``run_rows_tier_v1``) as a bf16 [total, hidden] tensor: the same generator calls and the same float32 arithmetic row by row,
    so the values are bit-identical to the W3 loop for the same seed; the float32 copy of the whole stream (8.6 GB at 1M) is never made.
    """
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(total, hidden, dtype=torch.bfloat16)
    prev = torch.randn(hidden, generator=g)
    for b0 in range(0, total, block):
        b1 = min(total, b0 + block)
        buf = torch.empty(b1 - b0, hidden)
        for t_ in range(b0, b1):
            if t_ > 0:
                prev = 0.9 * prev + (1 - 0.81) ** 0.5 * torch.randn(hidden, generator=g)
            buf[t_ - b0] = prev
        out[b0:b1] = buf.bfloat16()
    return out


def row_digests(ix, base):
    """[n, 4] uint64 digest of the token set of each row of ``ix`` ([n, W] int64, entries ``SENT`` are padding; ``base`` = slot * cap is removed from the real entries): count, sum, sum of squares (mod 2^64), xor of a
    splitmix-style mix.  Equal sets give equal digests whatever the entry order."""
    v = ix != SENT
    r = np.where(v, ix - int(base), 0).astype(np.uint64)
    with np.errstate(over="ignore"):
        m = r * _K1
        m ^= m >> _S29
        m *= _K2
        m ^= m >> _S32
        m[~v] = 0
        return np.stack(
            [
                v.sum(1).astype(np.uint64),
                r.sum(1, dtype=np.uint64),
                (r * r).sum(1, dtype=np.uint64),
                np.bitwise_xor.reduce(m, axis=1),
            ],
            axis=1,
        )


def expected_mask(plan, total):
    """Boolean [total]: the positions a rows pass must record (the chunks that end beyond the dense regime), ``tier_stats.expected_rows`` as a mask."""
    m, p0 = np.zeros(total, bool), 0
    for t_ in plan:
        if p0 + t_ > rw.DENSE_CTX:
            m[p0 : p0 + t_] = True
        p0 += t_
    return m


class Recorder:
    """Streaming record of ONE pass: ``add`` takes the index-row blocks of a chunk (``pre.dbg['rows']``: ``(blk, idx)``) and keeps digests, optionally runs the CPU reference on every row, keeps the sample sets."""

    def __init__(self, live, total, cap, slots, sample=SAMPLE):
        self.live, self.total, self.cap, self.slots, self.sample = live, total, cap, list(slots), sample
        self.dig = np.zeros((live, total, 4), np.uint64)
        self.have = np.zeros((live, total), bool)
        self.sets = {}  # (logical user, position) -> sorted uint32, positions % sample == 0
        self.ref_checked = [0] * live
        self.ref_bad = [[] for _ in range(live)]

    def add(self, ui, p0, t_, blocks, ref=False, vs=None):
        """``ref`` = run the CPU reference on every row (the reference pass R); ``vs`` = the recorder of R: the reference runs on every row whose digest differs from R's (a row equal to a reference-checked row of R needs none)."""
        base = self.slots[ui] * self.cap
        for blk, idx in blocks:
            n = min(blk.n, t_ - blk.a)  # real rows only: the padded rows of the last chunk have no counterpart
            if n <= 0:
                continue
            ix = (idx[0, 0].to(torch.int64) & SENT)[:n].numpy()
            q0 = p0 + blk.a
            self.dig[ui, q0 : q0 + n] = row_digests(ix, base)
            self.have[ui, q0 : q0 + n] = True
            differs = (
                np.ones(n, bool)
                if vs is None
                else ~((vs.dig[ui, q0 : q0 + n] == self.dig[ui, q0 : q0 + n]).all(-1) & vs.have[ui, q0 : q0 + n])
            )
            for i in range(n):
                p = q0 + i
                keep = p % self.sample == 0
                chk = ref or (vs is not None and differs[i])
                if not (chk or keep):
                    continue
                row = ix[i]
                r_ = np.sort(row[row != SENT] - base)
                if keep:
                    self.sets[ui, p] = r_.astype(np.uint32)
                if chk:
                    self.ref_checked[ui] += 1
                    why = rw.row_set_violation(p, r_)
                    if why:
                        self.ref_bad[ui].append((p, why))

    def check(self, plan, ui):
        """Coverage against the plan + the CPU reference result: the ``sel_check`` event of ``tier_stats.check_sets`` plus ``ref_checked`` (R: every row; the other passes: the rows that differ from R)."""
        exp = expected_mask(plan, self.total)
        have = self.have[ui]
        sparse = exp & (np.arange(self.total) >= rw.DENSE_ROWS) & have
        bad = self.ref_bad[ui]
        return dict(
            user=ui,
            n_expected=int(exp.sum()),
            n_recorded=int(have.sum()),
            missing=int((exp & ~have).sum()),
            extra=int((have & ~exp).sum()),
            ref_bad=len(bad),
            ref_checked=self.ref_checked[ui],
            ref_first_bad=f"{bad[0][0]}: {bad[0][1]}" if bad else None,
            mean_selected_sparse=round(float(self.dig[ui, sparse, 0].mean()), 3) if sparse.any() else None,
        )


def compare_recorders(plan_a, ua, A, plan_b, ub, B):
    """Row-by-row comparison of user ``ua`` of recorder A with user ``ub`` of recorder B over the positions both plans expect: exactness from the digests (ALL rows), Jaccard from the sample sets."""
    ea, eb = expected_mask(plan_a, A.total), expected_mask(plan_b, B.total)
    pos_mask = ea & eb
    ka, kb = A.have[ua], B.have[ub]
    common = pos_mask & ka & kb
    same = (A.dig[ua] == B.dig[ub]).all(-1)
    idx = np.nonzero(common)[0]
    dense = idx < rw.DENSE_ROWS
    eq = same[idx]
    ex = lambda m: round(float(eq[m].mean()), 6) if m.any() else None  # noqa: E731
    jac = []
    for p in idx[(idx % A.sample == 0) & (idx % B.sample == 0)]:
        x, y = A.sets.get((ua, int(p))), B.sets.get((ub, int(p)))
        if x is None or y is None:
            continue
        i = np.intersect1d(x, y).size
        jac.append(1.0 if np.array_equal(x, y) else i / max(1, x.size + y.size - i))
    jac = np.array(jac, dtype=np.float64)
    return dict(
        n_positions=int(pos_mask.sum()),
        n_common=int(common.sum()),
        missing_a=int((pos_mask & ~ka).sum()),
        missing_b=int((pos_mask & ~kb).sum()),
        n_dense=int(dense.sum()),
        n_sparse=int((~dense).sum()),
        n_mismatch=int((~eq).sum()),
        first_mismatch=[int(p) for p in idx[~eq][:8]],
        exact_frac_all=round(float(eq.mean()), 6) if eq.size else None,
        exact_frac_sparse=ex(~dense),
        exact_frac_dense=ex(dense),
        n_sample=int(jac.size),
        mean_jaccard=round(float(jac.mean()), 6) if jac.size else None,
        min_jaccard=round(float(jac.min()), 6) if jac.size else None,
    )


_HW = torch.from_numpy(np.random.default_rng(12345).integers(1, 2**31, size=2048).astype(np.int64))


def out_hash(o):
    """[rows] int64 hash of every row of a bf16 layer output [rows, 2048] (the raw bits weighted by a fixed random vector): equal rows give equal hashes."""
    assert o.dtype == torch.bfloat16 and o.shape[-1] == _HW.numel()
    return (o.view(torch.int16).to(torch.int64) * _HW).sum(-1)


class OutAcc:
    """Streaming ``tier_stats.out_compare``: ``add(a, b, p0)`` takes two [rows, hidden] pieces whose first row is the token position ``p0``; ``result()`` has the same keys and numbers as ``out_compare`` of the whole tensors
    (PCC over all elements, worst token row, dense / sparse split at ``DENSE_ROWS`` by position, max abs, bit-equal fraction, NaN).
    """

    def __init__(self):
        self.acc = {k: [0.0] * 6 for k in ("all", "dense", "sparse")}
        self.worst, self.eq, self.numel, self.mx, self.nan, self.n_sparse = 1.0, 0.0, 0, 0.0, False, 0

    def _sums(self, key, x, y):
        if x.numel() == 0:
            return
        x, y = x.double().reshape(-1), y.double().reshape(-1)
        s = self.acc[key]
        for i, v in enumerate(
            (
                float(x.numel()),
                float(x.sum()),
                float(y.sum()),
                float((x * x).sum()),
                float((y * y).sum()),
                float((x * y).sum()),
            )
        ):
            s[i] += v

    def add(self, a, b, p0, step=8192):
        d = rw.DENSE_ROWS
        for i in range(0, a.shape[0], step):
            x, y = a[i : i + step], b[i : i + step]
            q0, nrow = p0 + i, x.shape[0]
            nd = max(0, min(nrow, d - q0))  # rows of this piece below DENSE_ROWS (positions are ascending)
            self.worst = min(
                self.worst, float(ts.row_pcc(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])).min())
            )
            xf, yf = x.float(), y.float()
            self.eq += float((xf == yf).float().sum())
            self.numel += x.numel()
            self.mx = max(self.mx, float((xf - yf).abs().max()))
            self.nan = self.nan or bool(torch.isnan(x).any() or torch.isnan(y).any())
            self._sums("all", x, y)
            self._sums("dense", x[:nd], y[:nd])
            self._sums("sparse", x[nd:], y[nd:])
            self.n_sparse += nrow - nd

    @staticmethod
    def _pcc(s):
        n, sx, sy, sxx, syy, sxy = s
        vx, vy, cv = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2, sxy / n - sx * sy / n / n
        if vx <= 0 or vy <= 0:
            return 1.0 if vx <= 0 and vy <= 0 and abs(sx - sy) < 1e-12 * max(1.0, abs(sx)) else 0.0
        return cv / (vx * vy) ** 0.5

    def result(self):
        return dict(
            pcc_all=round(self._pcc(self.acc["all"]), 7),
            min_token_row_pcc=round(self.worst, 6),
            pcc_dense_rows=round(self._pcc(self.acc["dense"]), 7) if self.acc["dense"][0] else None,
            pcc_sparse_rows=round(self._pcc(self.acc["sparse"]), 7) if self.n_sparse else None,
            max_abs=self.mx,
            bit_equal=round(self.eq / self.numel, 6),
            nan=self.nan,
        )


class RowFile:
    """bf16 rows [n, hidden] on DISK, appended in position order and read back by position: the stream and the outputs of pass R stay out of host RAM (at 1M each is 4.3 / 8.6 GB, and the chain's own pool init needs ~26 GB at B = 16)."""

    def __init__(self, path, hidden):
        assert not os.path.exists(path), f"{path} exists"
        self.path, self.h, self.n = path, int(hidden), 0

    def append(self, x):
        assert x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] == self.h, (x.dtype, tuple(x.shape))
        with open(self.path, "ab") as f:
            x.contiguous().view(torch.int16).numpy().tofile(f)
        self.n += x.shape[0]

    def read(self, a, t):
        assert 0 <= a and a + t <= self.n, (a, t, self.n)
        z = np.fromfile(self.path, dtype=np.int16, count=t * self.h, offset=a * self.h * 2)
        assert z.size == t * self.h, "short read"
        return torch.from_numpy(z).view(torch.bfloat16).reshape(t, self.h)

    def remove(self):
        if os.path.exists(self.path):
            os.remove(self.path)


def host_peak_bytes():
    """Peak resident set of this process so far (ru_maxrss is in KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def wait_ack(path, timeout, poll=2.0, sleep=time.sleep, clock=time.time):
    """The timing handshake of the W4 window: wait until the window has written ``path`` ("ok <load1>" = its quiet hold is up, "fail <load1>" = it could not get one) and return the file's text, or "timeout" after ``timeout`` seconds, or "none" when
    ``path`` is empty (no window: a CPU run, nothing to wait for).  The driver records the answer; it never decides anything on it (the evaluator does).
    """
    if not path:
        return "none"
    t0 = clock()
    while not os.path.exists(path):
        if clock() - t0 >= timeout:
            return "timeout"
        sleep(poll)
    return open(path).read().strip() or "empty"
