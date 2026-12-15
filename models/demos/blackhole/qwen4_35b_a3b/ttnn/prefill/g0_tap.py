# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G0 tap capture (host only, default OFF): dump the five DFlash2 target taps of every prefilled token, per request, for the CPU acceptance-length evaluator.

Armed by ``QWEN4_G0_TAP_DIR=<dir>`` (``sp4_dev.Sp4Ops.__init__`` builds one ``G0Tap`` from it); unset = ``ops.g0_tap is None`` and ``sp4.chunk_body`` runs exactly the code it ran before.
No new device op: every tap is an existing tensor of the schedule read back per device with ``ttnn.to_torch`` (``MeshIO.read``), so the JIT cache stays warm.

Taps (DFlash2 card: target layers 19, 23, 27, 31, 35), two candidate semantics per tap k (``qwen4_program/G0_AL.md`` s1):
  A  ``post_next_hc_mix``   the block ``hc_read("attn", R)`` of layer k+1 hands to the mixer (the tensor the layer k+1 attention norm sees),
  B  ``layer_output_mean``  the mean over the 4 HC streams of R after layer k's last ``hc_write("mlp")``.
A / B rows are ``[n, 2048]`` bf16 per tap (B: the mean in fp32 on the host, rounded to bf16 once).

Per request (keyed by ``binding.user``; a chunk with ``start == 0`` opens it, the chunk with ``last`` writes it): ``<dir>/u{user:02d}.pt`` =
  ``{"ids": int64 [n], "A": bf16 [5, n, 2048], "B": bf16 [5, n, 2048], "taps": (19, 23, 27, 31, 35), "user", "request_id", "n"}``  (~150 MB at n = 3756).
Rows are the REAL tokens only (the pad rows of the last chunk are dropped); token order = prompt order (device d of a chunk holds rows ``[d*m, (d+1)*m)``).
"""

from __future__ import annotations

import os
import time

import torch

ENV = "QWEN4_G0_TAP_DIR"
TAPS = (19, 23, 27, 31, 35)


class G0Tap:
    """``read_all(t)`` -> the host tensor ``[1, C, n_pad, 2048]`` of a mesh tensor (rows of the K devices concatenated in chunk order)."""

    def __init__(self, out_dir: str, read_all, taps=TAPS, log=lambda s: print(s, flush=True)):
        self.dir, self.read_all, self.taps, self.log = out_dir, read_all, tuple(taps), log
        self._slot = {k: i for i, k in enumerate(self.taps)}
        self._reqs: dict = {}  # user -> open request buffers
        self._ci = self._r = self._binding = None
        self._seen: set = set()
        self.t_read = 0.0
        os.makedirs(out_dir, exist_ok=True)

    # ---- chunk_body hooks (host calls only)
    def begin(self, ci, binding) -> None:
        n_real, start, user = ci.chunk.n_real, ci.chunk.start, binding.user
        r = self._reqs.get(user)
        if start == 0 or r is None:
            if start != 0:
                raise RuntimeError(
                    f"g0 tap: user {user} resumes at {start} without an open request (prefix-cache hit?)"
                )
            r = self._reqs[user] = dict(n=0, ids=[], A=[[] for _ in self.taps], B=[[] for _ in self.taps])
        elif r["n"] != start:
            raise RuntimeError(f"g0 tap: user {user} chunk starts at {start}, {r['n']} rows captured")
        r["ids"].append(torch.as_tensor(ci.tokens[:n_real], dtype=torch.int64).clone())
        self._ci, self._r, self._binding = ci, r, binding

    def _rows(self, t, what: str) -> torch.Tensor:
        t0 = time.perf_counter()
        x = self.read_all(t)  # [1, C, n_pad, H]
        self.t_read += time.perf_counter() - t0
        if what not in self._seen:
            self._seen.add(what)
            self.log(f"  g0 tap first read {what}: {tuple(x.shape)} {x.dtype}")
        n_real = self._ci.chunk.n_real
        if x.dim() != 4 or x.shape[0] != 1 or x.shape[2] < n_real:
            raise RuntimeError(f"g0 tap {what}: read {tuple(x.shape)}, chunk has {n_real} real rows")
        return x[0, :, :n_real]  # [C, n_real, H]

    def a(self, li: int, block) -> None:
        """After layer ``li``'s ``hc_read("attn")``: tap k = li - 1."""
        s = self._slot.get(li - 1)
        if s is not None:
            self._r["A"][s].append(self._rows(block, f"A@L{li}")[0].to(torch.bfloat16).clone())

    def b(self, li: int, R) -> None:
        """After layer ``li``'s ``hc_write("mlp")``: tap k = li."""
        s = self._slot.get(li)
        if s is not None:
            self._r["B"][s].append(self._rows(R, f"B@L{li}").float().mean(0).to(torch.bfloat16))

    def end_chunk(self) -> None:
        ci, r = self._ci, self._r
        r["n"] += ci.chunk.n_real
        if not ci.chunk.last:
            return
        user = self._binding.user
        n = r["n"]
        out = dict(
            ids=torch.cat(r["ids"]),
            A=torch.stack([torch.cat(x) for x in r["A"]]),
            B=torch.stack([torch.cat(x) for x in r["B"]]),
            taps=self.taps,
            user=user,
            request_id=getattr(self._binding, "request_id", None),
            n=n,
        )
        if not (out["ids"].shape[0] == out["A"].shape[1] == out["B"].shape[1] == n):
            raise RuntimeError(
                f"g0 tap user {user}: ids {tuple(out['ids'].shape)} A {tuple(out['A'].shape)} B {tuple(out['B'].shape)} n {n}"
            )
        path = os.path.join(self.dir, f"u{user:02d}.pt")
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path)  # the evaluator never sees a half-written file
        del self._reqs[user]
        self.log(
            f"  g0 tap wrote {path}: n={n} A{tuple(out['A'].shape)} B{tuple(out['B'].shape)} (readback {self.t_read:.1f}s so far)"
        )


def from_env(read_all, log=lambda s: print(s, flush=True)):
    """-> a ``G0Tap`` when ``QWEN4_G0_TAP_DIR`` is set, else None (the default: no hook, no behaviour change)."""
    d = os.environ.get(ENV)
    return G0Tap(d, read_all, log=log) if d else None
