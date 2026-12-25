# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""SP4 prefill backend, HOST side (no device import): the shard plan, the per-chunk layer schedule as a generator that yields a ``Seam`` at every
ring collective, the two drivers that resolve the seams (``drive_mesh``: one body on a real 1xK mesh with device collectives; ``drive_lockstep``: K bodies
of K slice models on ONE chip, seams resolved on the host exactly like ``model.lockstep_step``), and ``Sp4Backend`` (the ``driver.Backend`` for both).

Layout (D-47, executable form of ``driver.SP4_LAYER_SCHEDULE``): the chunk's ``n_pad`` tokens are split over K devices (device d = tokens
``[d*m, (d+1)*m)``, m = n_pad / K, a multiple of 32).  The residual ``[1,4,m,2048]``, HC read/write, the shared expert and PLE run on the device's own tokens;
before the head-parallel mixer and before the EP routed experts the HC-read output is ALL-GATHERED over tokens (``ag``: ``[1,1,m,2048] -> [1,1,n_pad,2048]``) and
the per-device partial ``[1,1,n_pad,2048]`` (this device's head slice / 64 experts of ALL tokens) is REDUCE-SCATTERED back (``rs``: sum over devices, device d keeps
its token shard).  Mixer weights, expert weights and decode state stay in the decode TP4 / EP4 layout (no replicated dense copy, no extra DRAM): the GDN / QSA
cores (C1 / C2) and the MoE (C3) run on all tokens of their slice.  An all-gather of x (2048 wide) moves 6x less than gathering the full-width projections
(12544 wide) the shootout modelled, at the same FLOPs: this is the 'TP4 + sequence-sharded residual' form of the same ring schedule (D-47 runner-up L2, +4-8 %
modelled): documented deviation, same seams.

Seam kinds (payload -> result):
  ag    x shard [1,1,m,2048]            -> x_full [1,1,n_pad,2048]
  rs    partial [1,1,n_pad,2048]        -> reduced shard [1,1,m,2048]
  halo  (tail, carry) PLE conv rows      -> (state for this device, tail of the LAST device): device 0 takes the chunk-carried state, device d > 0 the tail of d-1
  ple_window  (xn shard, carry, n_real)  -> the last 9 valid normalized rows of the chunk (only the last chunk: pad rows break 'tail of the last device')
  bcast (last-token R row, owner)        -> the owner's row on every device (the decode head is vocab parallel)
  candidate_gather                       -> decode head candidates gathered over devices
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Protocol, Sequence

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import PLE_SLOTS, Binding, Chunk, ChunkInputs

TILE = 32


# ---------------------------------------------------------------------------------------------------------------- shard plan
@dataclass(frozen=True)
class ShardPlan:
    """Token shards of one chunk over ``devices`` ring devices."""

    chunk: Chunk
    devices: int = 4

    def __post_init__(self):
        if self.chunk.n_pad % (self.devices * TILE):
            raise ValueError(f"chunk of {self.chunk.n_pad} rows does not split into {self.devices} tile-aligned shards")

    @property
    def m(self) -> int:
        return self.chunk.n_pad // self.devices

    def span(self, d: int) -> tuple[int, int]:
        return d * self.m, (d + 1) * self.m

    def valid(self, d: int) -> int:
        """Real tokens in device d's shard (the pad sits at the end of the chunk, i.e. on the last devices)."""
        lo, hi = self.span(d)
        return max(0, min(hi, self.chunk.n_real) - lo)

    @property
    def last_owner(self) -> int:
        return (self.chunk.n_real - 1) // self.m

    @property
    def last_row(self) -> int:
        return (self.chunk.n_real - 1) % self.m

    def split(self, a: np.ndarray) -> list[np.ndarray]:
        """Per-device slices of an array whose first axis is the chunk's ``n_pad`` tokens."""
        assert a.shape[0] == self.chunk.n_pad, (a.shape, self.chunk.n_pad)
        return [a[d * self.m : (d + 1) * self.m] for d in range(self.devices)]


@dataclass(frozen=True)
class Seam:
    kind: str  # ag | rs | halo | ple_window | bcast | candidate_gather
    layer: int
    block: str  # attn | mlp | ''
    payload: Any
    meta: Any = None


@dataclass
class ChunkCtx:
    """What a layer needs about the chunk besides the activations."""

    chunk: Chunk
    plan: ShardPlan
    binding: Binding
    pos0: int  # position of the chunk's first token
    n_real: int
    n_pad: int
    vision: Any = None  # ``vision.VisionPrompt`` of an image request (3-D RoPE rows for the QSA layers); None = text


# ---------------------------------------------------------------------------------------------------------------- ops protocol
class LayerOps(Protocol):
    """One decoder layer of one device view (prefill side).  Activations are opaque (ttnn tensors / torch in the tests)."""

    kind: str  # gdn | qsa

    def new_carry(self) -> Any:
        ...

    def hc_read(self, which: str, R):
        ...  # -> (block [1,1,m,2048], coef)

    def mixer(self, x_full, ctx: ChunkCtx, carry):
        ...  # -> partial [1,1,n_pad,2048]

    def shared(self, block):
        ...  # -> [1,1,m,2048]

    def routed(self, x_full, ctx: ChunkCtx):
        ...  # -> partial [1,1,n_pad,2048]

    def combine(self, reduced, shared):
        ...  # routed + shared

    def hc_write(self, which: str, out, R, coef):
        ...  # -> R'

    def hand_off(self, carry, binding: Binding, n: int) -> dict:
        ...  # decode state of the lane; returns {checklist name: detail}


class PleOps(Protocol):
    def pre(self, rows, R):
        ...  # -> (gv, xn)

    def tail(self, xn):
        ...  # -> [1,4,9,2048] last 9 rows at padded positions

    def post(self, gv, xn, R, state):
        ...  # -> R' (state = the 9 normalized rows before this device's first token)

    def zero_state(self):
        ...

    def window(self, xn_full, carry, n_real: int):
        ...  # -> last 9 valid rows of [carry | xn_full]

    def hand_off(self, window, binding: Binding, n: int) -> dict:
        ...


class Ops(Protocol):
    layer_ids: Sequence[int]
    ple_layer: int | None
    layers: Sequence[LayerOps]
    ple: PleOps | None

    def stage(self, plan: ShardPlan, ci: ChunkInputs):
        ...  # upload ids / ple rows of the shard(s); -> opaque staged

    def embed(self, staged):
        ...  # -> R [1,4,m,2048]

    def ple_rows(self, staged):
        ...

    def take_row(self, R, row: int):
        ...  # -> [1,4,1,2048]

    def head(self, row, binding: Binding):
        ...  # lane tile + final mixer + LM head shard + candidates -> cand

    def finish_head(self, gathered, row, binding: Binding) -> tuple[int, dict]:
        ...  # resolve; first token; R tap into the decode model


@dataclass
class ChunkState:
    """Per-request carries (the prefill cores' state until the hand-off)."""

    carries: list = field(default_factory=list)
    ple_carry: Any = None
    row: Any = None  # the last token's R row (last chunk)
    cand: Any = None


# ---------------------------------------------------------------------------------------------------------------- the schedule
def chunk_body(
    ops: Ops, ci: ChunkInputs, plan: ShardPlan, binding: Binding, st: ChunkState
) -> Generator[Seam, Any, None]:
    """One chunk through all layers for ONE device view; yields a seam at every collective and receives its result."""
    ctx = ChunkCtx(
        ci.chunk, plan, binding, ci.chunk.start, ci.chunk.n_real, ci.chunk.n_pad, getattr(ci, "vision", None)
    )
    staged = ops.stage(plan, ci)
    R = ops.embed(staged)
    # G0 tap capture (g0_tap.py, QWEN4_G0_TAP_DIR): None = off, the schedule below is untouched
    tap = getattr(ops, "g0_tap", None)
    if tap is not None:
        tap.begin(ci, binding)
    for li, L, carry in zip(ops.layer_ids, ops.layers, st.carries):
        if ops.ple is not None and li == ops.ple_layer:
            gv, xn = ops.ple.pre(ops.ple_rows(staged), R)
            state, last_tail = yield Seam("halo", li, "", (ops.ple.tail(xn), st.ple_carry))
            R = ops.ple.post(gv, xn, R, state)
            if ci.chunk.last:
                window = yield Seam("ple_window", li, "", (xn, st.ple_carry), meta=ctx.n_real)
                st.ple_carry = window
            else:
                st.ple_carry = last_tail
        block, coef = L.hc_read("attn", R)
        if tap is not None:
            tap.a(li, block)
        xf = yield Seam("ag", li, "attn", block)
        if tap is not None and getattr(tap, "gathered", False):
            tap.g(li, xf)  # D-799: the gathered block holds ALL rows on every device (one read instead of K)
        part = L.mixer(xf, ctx, carry)
        red = yield Seam("rs", li, "attn", part)
        R = L.hc_write("attn", red, R, coef)
        block, coef = L.hc_read("mlp", R)
        sh = L.shared(block)
        xf = yield Seam("ag", li, "mlp", block)
        part = L.routed(xf, ctx)
        red = yield Seam("rs", li, "mlp", part)
        R = L.hc_write("mlp", L.combine(red, sh), R, coef)
        if tap is not None:
            tap.b(li, R)
    if tap is not None:
        tap.end_chunk()
    if ci.chunk.last:
        st.row = ops.take_row(R, plan.last_row)
        row = yield Seam("bcast", -1, "", st.row, meta=plan.last_owner)
        st.row = row
        cand = ops.head(row, binding)
        st.cand = yield Seam("candidate_gather", -1, "", cand)


# ---------------------------------------------------------------------------------------------------------------- drivers
def drive_mesh(gen: Generator, resolve: Callable[[Seam], Any]) -> None:
    """One body on a real mesh: every seam is a device collective ``resolve(seam) -> result``."""
    try:
        seam = next(gen)
        while True:
            seam = gen.send(resolve(seam))
    except StopIteration:
        return


class SeamMismatch(RuntimeError):
    pass


def drive_lockstep(gens: Sequence[Generator], resolve: Callable[[Seam, list[Seam]], list]) -> None:
    """K bodies (K slice models) advance to their next seam together; ``resolve(first, all_seams) -> K results`` (host sum / concat)."""
    cur = []
    for g in gens:
        try:
            cur.append(next(g))
        except StopIteration:
            cur.append(None)
    while any(s is not None for s in cur):
        if any(s is None for s in cur):
            raise SeamMismatch("a slice finished while another still yields seams")
        key = {(s.kind, s.layer, s.block) for s in cur}
        if len(key) != 1:
            raise SeamMismatch(f"slices at different seams: {sorted(key)}")
        results = resolve(cur[0], cur)
        nxt = []
        for g, r in zip(gens, results):
            try:
                nxt.append(g.send(r))
            except StopIteration:
                nxt.append(None)
        cur = nxt


class HostSeams:
    """Seam resolution on the host for the lockstep harness.  ``to_host`` / ``to_dev`` convert a device tensor <-> torch (identity for torch
    tests); sums are done in fp32 and rounded back through ``to_dev`` (bf16), like ``model.host_sum_reduce``."""

    def __init__(
        self,
        devices: int,
        to_host: Callable,
        to_dev: Callable,
        cat: Callable,
        add: Callable,
        split_rows: Callable,
        gather_candidates: Callable | None = None,
    ):
        self.k, self.to_host, self.to_dev, self.cat, self.add, self.split_rows = (
            devices,
            to_host,
            to_dev,
            cat,
            add,
            split_rows,
        )
        self.gather_candidates = gather_candidates

    def __call__(self, first: Seam, seams: list[Seam]) -> list:
        k, p = first.kind, [s.payload for s in seams]
        if k == "ag":  # concat the K token shards, every device gets all
            full = self.cat([self.to_host(x) for x in p])
            return [self.to_dev(full, i) for i in range(self.k)]
        if k == "rs":  # sum the K partials, device d keeps its token rows
            tot = self.add([self.to_host(x) for x in p])
            return [self.to_dev(part, i) for i, part in enumerate(self.split_rows(tot, self.k))]
        if k == "halo":
            tails = [self.to_host(t) for t, _ in p]
            carry = self.to_host(p[0][1])
            return [
                (self.to_dev(carry if d == 0 else tails[d - 1], d), self.to_dev(tails[-1], d)) for d in range(self.k)
            ]
        if k == "ple_window":
            n_real = first.meta
            xn = self.cat([self.to_host(x) for x, _ in p])  # [.., n_pad, 2048] along tokens (dim 2)
            carry = self.to_host(p[0][1])
            win = self.cat([carry, xn])[..., n_real : n_real + PLE_SLOTS, :]
            return [self.to_dev(win, d) for d in range(self.k)]
        if k == "bcast":
            row = self.to_host(p[first.meta])
            return [self.to_dev(row, d) for d in range(self.k)]
        if k == "candidate_gather":
            return self.gather_candidates(p)
        raise ValueError(k)


# ---------------------------------------------------------------------------------------------------------------- backend
class Sp4Backend:
    """``driver.Backend`` over K device views.  ``views`` = one ``Ops`` per slice model (lockstep, K views) or ONE ``Ops`` on the mesh (``resolve_mesh``)."""

    def __init__(
        self,
        views: Sequence[Ops],
        *,
        devices: int = 4,
        resolve_lockstep: Callable | None = None,
        resolve_mesh: Callable | None = None,
    ):
        if (resolve_lockstep is None) == (resolve_mesh is None):
            raise ValueError("exactly one of resolve_lockstep / resolve_mesh")
        if resolve_lockstep is not None and len(views) != devices:
            raise ValueError(f"lockstep needs {devices} slice views, got {len(views)}")
        if resolve_mesh is not None and len(views) != 1:
            raise ValueError("mesh mode takes one view")
        self.views, self.devices = list(views), devices
        self.resolve_lockstep, self.resolve_mesh = resolve_lockstep, resolve_mesh
        self.states: list[ChunkState] = []
        self.pool: list[
            ChunkState
        ] | None = None  # D-628: QWEN4_CHUNKED_PREFILL=1 and every view can pool (``pool_state``): the carries of every request are these
        self.timings: dict = {}
        self._plan: list = []  # (start, end) of the chunks the request ran: the steady-state key (D-646)
        self._layers_seen = 0

    def _mark(self, what: str) -> None:
        """``QWEN4_PERSIST_TRACE=1``: DRAM bytes per bank at this point of ``begin`` (print only; views without ``trace_mark`` ignore it)."""
        for v in self.views:
            if hasattr(v, "trace_mark"):
                v.trace_mark(what)

    # ---- driver.Backend
    def begin(self, binding: Binding, tail=None) -> None:
        """New request: fresh carries only (``tail`` = the n-gram history of a prompt resumed from the prefix cache: the 2 tokens before the resume point, passed to ``begin_request``).  No lane reset is needed: the hand-off overwrites the lane's complete decode state (GDN state + the 3 live ring rows,
        PLE ring, QSA rows [0, n) + index blocks + ring); rows >= n are never read.  A failed request leaves a lane nobody reads.
        """
        self._mark("begin: start (everything since the previous finish_request mark is before this)")
        if self._pooled():
            return self._begin_pooled(binding, tail)
        self.states = []
        self._mark("begin: previous request's carries dropped")
        for v in self.views:
            carries = [L.new_carry() for L in v.layers]
            self._mark("begin: layer carries allocated")
            st = ChunkState(carries, v.ple.zero_state() if v.ple is not None else None)
            self._mark("begin: PLE zero state allocated")
            self.states.append(st)
            if hasattr(v, "begin_request"):  # model-level per-request host state (the n-gram tail)
                v.begin_request(binding) if tail is None else v.begin_request(binding, tail=tail)
        self._n = 0
        self._plan = []

    def _pooled(self) -> bool:
        return os.environ.get("QWEN4_CHUNKED_PREFILL") == "1" and all(hasattr(v, "pool_state") for v in self.views)

    def _begin_pooled(self, binding: Binding, tail=None) -> None:
        """D-628: the same as ``begin`` with the carries of ``self.pool`` (made by the first request: the warmup prefills run before any decode capture) zeroed in place: nothing is allocated, so a decode replay between two chunks of a request cannot overwrite a carry."""
        if self.pool is None:
            self.pool = [v.pool_state() for v in self.views]
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard

            persist_guard.POOLED[0] = True
        self.states = []
        for v, pool in zip(self.views, self.pool):
            v.reset_state(pool)
            self.states.append(ChunkState(list(pool.carries), pool.ple_carry))
            if hasattr(v, "begin_request"):
                v.begin_request(binding) if tail is None else v.begin_request(binding, tail=tail)
        self._n = 0
        self._plan = []

    def run_chunk(self, binding: Binding, inputs: ChunkInputs) -> None:
        plan = ShardPlan(inputs.chunk, self.devices)
        t0 = time.perf_counter()
        gens = [chunk_body(v, inputs, plan, binding, st) for v, st in zip(self.views, self.states)]
        if self.resolve_mesh is not None:
            drive_mesh(gens[0], self.resolve_mesh)
        else:
            drive_lockstep(gens, self.resolve_lockstep)
        for v in self.views:
            if hasattr(
                v, "end_chunk"
            ):  # P0: per-chunk tensors of the view that are dead once every layer has run the chunk (views without the hook: nothing)
                v.end_chunk(inputs)
        if self.pool is not None and not inputs.chunk.last:
            for v, st, pool in zip(self.views, self.states, self.pool):
                v.park(st, pool)  # D-628: the chunk's new PLE carry goes back into the pooled tensor
        self._n = inputs.chunk.end
        self._plan.append((inputs.chunk.start, inputs.chunk.end))
        t_enq = time.perf_counter() - t0
        if os.environ.get("QWEN4_PF_HOST_PROBE") == "1" and hasattr(self.views[0], "io"):
            # host-bound probe: t_enq = host time to issue the chunk (until the last op is enqueued), t_all = until the device is idle; wait = t_all - t_enq is device time the host was NOT hiding
            self.views[0].io.sync()
            t_all = time.perf_counter() - t0
            c = inputs.chunk
            print(
                f"pf_probe chunk={c.index} start={c.start} n_real={c.n_real} enq_s={t_enq:.3f} all_s={t_all:.3f} wait_s={t_all - t_enq:.3f}",
                flush=True,
            )
        self.timings[f"chunk{inputs.chunk.index}_s"] = time.perf_counter() - t0

    def finish(self, binding: Binding, n_tokens: int) -> tuple[int, dict]:
        report: dict = {}
        token = None
        ft = self.finish_t = dict(
            ho_layers_s=0.0, ho_ple_s=0.0, head_s=0.0, req_s=0.0
        )  # host-side split of the finish (the driver logs it)
        for v, st in zip(self.views, self.states):
            t0 = time.perf_counter()
            for li, L, carry in zip(v.layer_ids, v.layers, st.carries):
                for name, detail in L.hand_off(carry, binding, n_tokens).items():
                    report[f"{name}[{li}]"] = detail
            ft["ho_layers_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            if v.ple is not None:
                report.update(v.ple.hand_off(st.ple_carry, binding, n_tokens))
            else:  # a layer subset without the PLE layer (bring-up runs): nothing to hand off
                report.update(ple_ring="n/a (no PLE layer)", ple_host_tail="n/a (no PLE layer)")
            ft["ho_ple_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            token, extra = v.finish_head(st.cand, st.row, binding)
            report.update(extra)
            ft["head_s"] += time.perf_counter() - t0
        report["first_token"] = token
        t0 = time.perf_counter()
        for v in self.views:
            if hasattr(v, "finish_request"):  # model-level bookkeeping (decode position counter)
                v.request_sig = tuple(
                    getattr(self, "_plan", ())
                )  # the chunk geometry the request ran: a prompt of the same length resumed from another record position builds other programs (new kernel binaries), not a leak
                v.finish_request(binding, n_tokens)
        ft["req_s"] = time.perf_counter() - t0
        return int(token), report

    def abort(self, binding: Binding) -> None:
        self.states = []
        for v in self.views:
            if hasattr(v, "abort_request"):
                v.abort_request(binding)
