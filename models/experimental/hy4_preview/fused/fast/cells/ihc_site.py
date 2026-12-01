# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``ihc_site``: the four chip-local programs of a fused iHC site (``tt/hy4/ihc_fused.py``: the coefficient
program, ``broadcast``, ``mix``, ``post``) on ONE chip, at a chip's rows of a short and of a long prefill pass.

The inputs, the references and the comparison are the cold tests' own (``tests/hy4/test_hy4_ihc_fused.py``, loaded
from the server's tree): the references are the stock op chains' values on the same host-written inputs.

Resident a row count (made at the window's first request that names it):
    x, g, h, gathered     the device tensors, holding input set "A" or "B" (the timing cell's two sets, seeds
                          rows + 1 and 3 rows + 11); a request leaves them on the set it ended with
    gathered_p            the gathered partials of ``test_ihc_site_one_chip`` (seed 7 rows + 1; its x, g, h ARE set A)
    the references        the chains' outputs for A, B and (coefficients only) P, on the host

Modes (each for every row count of the request):
    check   ``test_ihc_site_one_chip``'s comparisons: on set A, eager: broadcast, mix, post, and the coefficient
            program on the P partials and on A's
    perf    ``test_ihc_site_cell``'s: the four programs eager (compared), captured as ONE trace, ``samples`` samples
            of ``replays`` replays, the last replay's outputs compared, then the OTHER input set written by the host
            into the same tensors, one more replay, compared with that set's reference
    both    check, then perf
The metric is the timing cell's: the median over the samples of the sum over the row counts, us a replay.
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import ttnn

from .. import core

TESTS = (
    Path(os.environ.get("HY4_KTREE") or Path(__file__).resolve().parents[6]) / "models/demos/deepseek_v3_d_p/tests/hy4"
)
MODULE = "models/demos/deepseek_v3_d_p/tt/hy4/ihc_fused.py"
NAMES = ("coefficients (fp32)", "broadcast (fp32)", "mix (bf16)", "post (fp32)")


class IhcSite:
    name = "ihc_site"
    profile = "chip"
    mesh = False
    kind = "path"
    bundle = (
        MODULE,
        "models/demos/deepseek_v3_d_p/tt/hy4/kernels/ihc_*.cpp",
        "models/demos/deepseek_v3_d_p/tt/hy4/kernels/*.h",
        "models/demos/deepseek_v3_d_p/tt/hy4/kernels/*.hpp",
    )
    defaults = dict(rows="128,512", samples=9, replays=100, parts=0)

    def __init__(self):
        self.h = core.load_helper("hy4_fast_ihc_helper", str(TESTS / "test_hy4_ihc_fused.py"))
        self.sizes = {}
        self.chips = 1

    # ------------------------------------------------------------------------------------------ resident state
    def _host_set(self, rows, seed):
        hx, hg, hh = self.h.host_inputs(rows, self.chips, seed=seed)
        return hx, hg, hh, self.h.host_gathered(rows, self.chips, seed=7 * seed + 1)

    def _host_tensor(self, device, t, dtype):
        """``t`` [chips, ...] as a host tensor ready to be written into the resident device tensor."""
        if not self.mesh:
            return ttnn.from_torch(t[0:1], dtype=dtype, layout=ttnn.TILE_LAYOUT)
        shards = [
            ttnn.from_torch(t[c : c + 1].contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT) for c in range(self.chips)
        ]
        return ttnn.from_host_shards(shards, device.shape)

    def _chains(self, s):
        h, N, C = self.h, self.h.N, self.h.C
        return (
            h.chain_coef(s.wrap, s.gathered, N * C),
            h.chain_broadcast(s.g),
            h.chain_mix(s.x, s.g),
            h.chain_post(s.x, s.h, s.g),
        )

    def _reference(self, device, s, tag):
        outs = self._chains(s)
        ttnn.synchronize_device(device)
        refs = None
        if not core.MOCK:
            refs = [core.Ref(name, self.h.download(t, device, self.mesh)) for name, t in zip(NAMES, outs)]
        for t in outs:
            ttnn.deallocate(t)
        return refs

    def _put(self, s, which):
        """Input set ``which`` written by the host into the resident tensors."""
        if s.cur != which:
            for host, dev in zip(s.host[which], (s.x, s.g, s.h, s.gathered)):
                ttnn.copy_host_to_device_tensor(host, dev)
            s.cur = which

    def setup(self, session, opts):
        device, h, mesh = session.device, self.h, self.mesh
        self.chips = device.get_num_devices() if mesh else 1
        chips = self.chips
        for rows in opts["rows"]:
            if rows in self.sizes:
                continue
            t0 = time.perf_counter()
            dtypes = (ttnn.float32, ttnn.float32, ttnn.bfloat16, ttnn.float32)
            sets = {"A": self._host_set(rows, rows + chips), "B": self._host_set(rows, 3 * rows + 11)}
            s = SimpleNamespace(rows=rows, cur="A")
            s.x, s.g, s.h, s.gathered = (h.upload(t, device, d, mesh) for t, d in zip(sets["A"], dtypes))
            s.host = {k: [self._host_tensor(device, t, d) for t, d in zip(v, dtypes)] for k, v in sets.items()}
            s.wrap = h.fake_wrap(device, chips, seed=rows)
            s.gathered_p = h.upload(h.host_gathered(rows, chips, seed=7 * rows + chips), device, ttnn.float32, mesh)
            s.want = {"A": self._reference(device, s, "A")}
            pc = h.chain_coef(s.wrap, s.gathered_p, h.N * h.C)
            ttnn.synchronize_device(device)
            s.want_p = None if core.MOCK else core.Ref(NAMES[0], h.download(pc, device, mesh))
            ttnn.deallocate(pc)
            self._put(s, "B")
            s.want["B"] = self._reference(device, s, "B")
            if not core.MOCK:
                assert any(a.sha != b.sha for a, b in zip(s.want["A"], s.want["B"])), "set B changes nothing"
            s.setup_s = time.perf_counter() - t0
            self.sizes[rows] = s

    def teardown(self):
        for s in self.sizes.values():
            for t in (s.x, s.g, s.h, s.gathered, s.gathered_p, s.wrap.scale_row, s.wrap.base_row, s.wrap.gain_row):
                ttnn.deallocate(t)
        self.sizes.clear()

    # ------------------------------------------------------------------------------------------ a request
    def _equal(self, device, result, tag, refs, outs):
        ok = True
        for ref, t in zip(refs, outs):
            ok = result.check(core.compare(ref, self.h.download(t, device, self.mesh), tag)) and ok
        return ok

    def _consts(self, mod, s, scope):
        """The candidate's constant tiles of the site (its ``_consts`` caches them on the wrap it is given: a copy)."""
        wrap = SimpleNamespace(**{k: v for k, v in vars(s.wrap).items() if k != "_pf_consts"})
        return scope.keep(mod._consts(wrap, self.h.N * self.h.C))

    def _check(self, session, mod, s, scope, result):
        device, N, TP = session.device, self.h.N, self.h.TP
        tag = f"[{s.rows} rows] eager"
        self._put(s, "A")
        consts = self._consts(mod, s, scope)
        t0 = time.perf_counter()
        spread = scope.keep(mod.broadcast(s.g))
        ttnn.synchronize_device(device)
        result.build_s[f"check {s.rows}"] = time.perf_counter() - t0
        steps = (
            (s.want["A"][1] if s.want["A"] else None, lambda: mod.broadcast(s.g)),
            (s.want["A"][2] if s.want["A"] else None, lambda: mod.mix(s.x, spread, N)),
            (s.want["A"][3] if s.want["A"] else None, lambda: mod.post(s.x, s.h, spread, N)),
            (s.want_p, lambda: mod.coefficient_program(s.gathered_p, consts, N, TP)),
            (s.want["A"][0] if s.want["A"] else None, lambda: mod.coefficient_program(s.gathered, consts, N, TP)),
        )
        for k, (ref, fn) in enumerate(steps):
            out = scope.keep(fn())
            ttnn.synchronize_device(device)
            if not core.MOCK:
                what = tag + (" (the one-chip test's partials)" if k == 3 else "")
                result.check(core.compare(ref, self.h.download(out, device, self.mesh), what))
            ttnn.deallocate(out)

    def _perf(self, session, mod, s, scope, result, samples, replays, parts):
        device, N, TP = session.device, self.h.N, self.h.TP
        label = f"[{s.rows} rows]"
        self._put(s, "A")  # (the cold cell times set A, always)
        consts = self._consts(mod, s, scope)

        def site():
            coef = mod.coefficient_program(s.gathered, consts, N, TP)
            spread = mod.broadcast(s.g)
            return coef, spread, mod.mix(s.x, spread, N), mod.post(s.x, s.h, spread, N)

        t0 = time.perf_counter()
        warm = scope.keep(site())
        ttnn.synchronize_device(device)
        result.build_s[f"perf {s.rows}"] = time.perf_counter() - t0
        if core.MOCK:
            return []
        self._equal(device, result, f"{label} eager, set {s.cur}", s.want[s.cur], warm)
        for t in warm:
            ttnn.deallocate(t)
        tid, outs = scope.capture(site)
        times = core.samples_us(device, tid, samples, replays) if samples and replays else []
        if not times:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
        n = 1 + len(times) * replays
        self._equal(device, result, f"{label} replay {n} of the trace, set {s.cur}", s.want[s.cur], outs)
        other = "B" if s.cur == "A" else "A"
        self._put(s, other)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        self._equal(device, result, f"{label} one replay on the other inputs, set {other}", s.want[other], outs)
        if times:
            result.note(
                f"{label} the four programs as ONE trace, us a replay ({samples} samples of {replays} replays): "
                f"min {min(times):.1f}, median {statistics.median(times):.1f}, max {max(times):.1f}"
            )
        if parts and times:
            spread = outs[1]
            alone = (
                (NAMES[0], lambda: (mod.coefficient_program(s.gathered, consts, N, TP),)),
                (NAMES[1], lambda: (mod.broadcast(s.g),)),
                (NAMES[2], lambda: (mod.mix(s.x, spread, N),)),
                (NAMES[3], lambda: (mod.post(s.x, s.h, spread, N),)),
            )
            for name, fn in alone:
                ptid, _ = scope.capture(fn)
                pt = core.samples_us(device, ptid, parts, replays)
                result.extra.setdefault("parts", {}).setdefault(str(s.rows), {})[name] = min(pt)
                result.note(f"{label} {name} alone as a trace: {min(pt):.1f} us a replay (min of {len(pt)})")
        return times

    def run(self, session, candidate, mode, opts, scope, result):
        mod = candidate.module(MODULE)
        per_size = []
        for rows in opts["rows"]:
            s = self.sizes[rows]
            if mode in ("check", "both"):
                self._check(session, mod, s, scope, result)
            if mode in ("perf", "both"):
                per_size.append(
                    self._perf(session, mod, s, scope, result, opts["samples"], opts["replays"], opts["parts"])
                )
            for problem in scope.close():  # (a row count's tensors and traces go before the next one's)
                result.note(f"[{rows} rows] cleanup: {problem}")
        if per_size and all(per_size):
            sums = [sum(sample) for sample in zip(*per_size)]
            result.times = dict(
                metric=statistics.median(sums),
                samples=sums,
                per={str(r): core.summary(t) for r, t in zip(opts["rows"], per_size)},
            )

    @staticmethod
    def parse(opts: dict) -> dict:
        out = dict(IhcSite.defaults)
        out.update(opts)
        rows = out["rows"]
        out["rows"] = [int(v) for v in (rows.split(",") if isinstance(rows, str) else rows) if str(v)]
        for key in ("samples", "replays", "parts"):
            out[key] = int(out[key])
        assert out["rows"] and all(r > 0 and r % 32 == 0 for r in out["rows"]), f"rows {out['rows']}: multiples of 32"
        return out


class IhcSite32(IhcSite):
    """The same programs on the 32 chips (other values on every chip), as ``test_ihc_site_mesh`` runs them: set A is
    that test's (seeds rows + 32 and 7 rows + 32). A launch costs more there than on one chip."""

    name = "ihc_site32"
    profile = "mesh"
    mesh = True


assert os.path.isdir(TESTS), TESTS
