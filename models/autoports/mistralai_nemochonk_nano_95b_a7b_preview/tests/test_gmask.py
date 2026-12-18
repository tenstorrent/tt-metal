"""Device job: tt/sampler_fast.GrammarMask (sparse in-place grammar mask program) against TTSampling's ttnn path and the
host, bit for bit, on the sampler's own buffers (QB2Sampling, 32 rows, 4 x 65536 vocab); then traced timings.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_gmask
Masks: all allowed; dense random (every tile restricted on every row: the program's worst case); llguidance-like (16
rows restricting ~600 scattered words each, the shape seen on the stub's card check); one allowed token per row; a row
with nothing allowed on one chip; shard-edge tokens. Exit 1 on any mismatch.
"""
from __future__ import annotations

import sys
import time

import torch

import ttnn
from models.common.sampling.tt_sampling import TTSampling

from ..tt.common import close_mesh, open_mesh
from ..tt.sampler_fast import GrammarMask
from .test_sampler_card import ROWS, V, Harness, pack

FAIL = []
N = 200


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def masks():
    g = torch.Generator().manual_seed(11)
    out = {"all_allowed": torch.ones(ROWS, V, dtype=torch.bool)}
    out["dense_random"] = torch.rand(ROWS, V, generator=g) < 0.7
    a = torch.ones(ROWS, V, dtype=torch.bool)
    for r in range(16):  # ~600 scattered restricted words per row, mixed partial / empty words
        words = torch.randperm(V // 32, generator=g)[:600]
        for j, w in enumerate(words.tolist()):
            if j % 3 == 0:
                a[r, 32 * w:32 * w + 32] = False
            else:
                a[r, 32 * w:32 * w + 32] = torch.rand(32, generator=g) < 0.5
    out["llguidance_like"] = a
    one = torch.zeros(ROWS, V, dtype=torch.bool)
    one[torch.arange(ROWS), torch.randint(0, V, (ROWS,), generator=g)] = True
    out["one_allowed"] = one
    e = torch.ones(ROWS, V, dtype=torch.bool)
    e[3, 2 * V // 4:3 * V // 4] = False  # nothing allowed on chip 2 for row 3
    e[5, :] = False
    for t in (0, V // 4 - 1, V // 4, V // 2 - 1, V // 2, 3 * V // 4, V - 1):
        e[5, t] = True  # shard-edge tokens
    e[7, 31::32] = False  # the last column of every tile
    e[8, 15::32] = False
    e[9, 16::32] = False
    out["edges"] = e
    return out


def read_logits(h):
    return ttnn.to_torch(h.logits, mesh_composer=ttnn.ConcatMeshToTensor(h.mesh, dim=3)).reshape(ROWS, V)


def timed(mesh, fn, n=N):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / n * 1e6
    ttnn.release_trace(mesh, tid)
    return us


def main():
    mesh = open_mesh()
    try:
        h = Harness(mesh, cand=32)
        s = h.s
        fused = GrammarMask(mesh, s)
        g = torch.Generator().manual_seed(5)
        x = (torch.randn(ROWS, V, generator=g) * 3.0).to(torch.bfloat16).float()
        x[0, :64] = 0.0  # zeros and negative zeros stay as they are
        x[1, :64] = -0.0
        ms = masks()
        for name, allowed in ms.items():
            s.update_grammar_bitmask(pack(allowed))
            h.set_logits(x)
            TTSampling._apply_grammar_bitmask(s, h.logits)
            ref = read_logits(h)
            h.set_logits(x)
            fused(h.logits)
            got = read_logits(h)
            host = x.to(torch.bfloat16).masked_fill(~allowed, float("-inf"))
            check(torch.equal(got, ref), f"{name}: fused == ttnn path (all {ROWS}x{V} logits)")
            check(torch.equal(got, host.float()), f"{name}: fused == host masked_fill")
            check(bool(torch.isneginf(got[~allowed]).all()) and not bool(torch.isneginf(got[allowed]).any()),
                  f"{name}: -inf exactly on the disallowed tokens ({int((~allowed).sum())})")
        # bf16 bit patterns of the kept logits (signed zeros included)
        s.update_grammar_bitmask(pack(ms["llguidance_like"]))
        h.set_logits(x)
        fused(h.logits)
        got = ttnn.to_torch(h.logits, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=3)).reshape(ROWS, V)
        keep = ms["llguidance_like"]
        check(torch.equal(got[keep].view(torch.int16), x.to(torch.bfloat16)[keep].view(torch.int16)),
              "kept logits keep their bf16 bits (incl. -0.0)")

        # traced timings: the mask alone (ttnn path / fused) and the full sampler step (grammar on)
        for name in ("all_allowed", "llguidance_like", "dense_random"):
            s.update_grammar_bitmask(pack(ms[name]))
            h.set_logits(x)
            t_ttnn = timed(mesh, lambda: TTSampling._apply_grammar_bitmask(s, h.logits))
            t_fused = timed(mesh, lambda: fused(h.logits))
            print(f"TIME mask {name:16s} ttnn {t_ttnn:8.1f} us  fused {t_fused:8.1f} us", flush=True)
        for name in ("llguidance_like", "dense_random"):
            s.update_grammar_bitmask(pack(ms[name]))
            h.set_logits(x)
            h.set_params([32] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.005] * ROWS, list(range(ROWS)), watch=[1.0] * ROWS)
            t_old = timed(mesh, lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=True))
            s._apply_grammar_bitmask = fused
            t_new = timed(mesh, lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=True))
            del s._apply_grammar_bitmask
            t_none = timed(mesh, lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=False))
            print(f"TIME step {name:16s} ttnn-mask {t_old:8.1f} us  fused-mask {t_new:8.1f} us  "
                  f"no grammar {t_none:8.1f} us", flush=True)
    finally:
        close_mesh(mesh)
    print(f"RESULT {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failures)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
