# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The serving loop's policies in the AgentX trace simulator (``generated/hy4_preview/agentx_model/sim.py``, used
read-only): ``PolicySim`` keeps the simulator's client and KV accounting and replaces its engine with the
loop's own rules, driven by the SAME policy objects (``policy.py``) and the same costs (``config.ServeConfig``):

  * which pass next: ``policy.Policy.choose`` on the same ``View``;
  * the prefill queue order (``fifo`` / ``srpt``) with the workbench copies, and a copy-out + copy-in more when a
    long prefill is put aside;
  * decode rows: a request keeps its row (``row_quantum`` = 0) or hands it over after a quantum; every pass after a
    change of binding pays one table write. ``round_robin=True`` is the simulator's own rule (every prefilled
    request takes turns, free of charge), for comparison;
  * ``fix_compaction``: a prompt that does not continue the conversation's previous prompt is prefilled whole
    (the simulator's ``_admit`` takes the whole cached prompt as shared when the recorded prefix is 0);
  * a prompt that is cached whole needs no pass; an append restarts on the 4096 grid.

    python sim_policy.py [--export profile_export.jsonl] [--duration 900] [--out table.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque

AGENTX_MODEL = "generated/hy4_preview/agentx_model"
if AGENTX_MODEL not in sys.path:
    sys.path.insert(0, AGENTX_MODEL)

import sim as base  # noqa: E402
import workload  # noqa: E402

from models.experimental.hy4_preview.fused.serve import policy as pol  # noqa: E402
from models.experimental.hy4_preview.fused.serve.config import ServeConfig  # noqa: E402

FRAME = 8192


class PolicySim(base.Sim):
    def __init__(self, reqs, trees, cfg: ServeConfig, concurrency: int, duration: float = 3600.0, *,
                 round_robin: bool = False, fix_compaction: bool = True, store_costs: bool = True,
                 host_s=None, stop_arrivals_at: float | None = None, grace: float = 30.0,
                 cancel_drain: float = 10.0, **kw):  # fmt: skip
        engine = base.EngineParams(
            name=f"{cfg.policy}/{cfg.queue}", rows=cfg.rows, kv_tokens=cfg.kv_tokens, chunk=cfg.chunk,
            start_grid=cfg.grid or cfg.chunk, pass_time=lambda k: cfg.decode_pass_s,
            chunk_time=lambda real, ctxs: cfg.prefill_pass_s + cfg.prefill_per_token_s * real + cfg.prefill_per_context_token_s * sum(ctxs),
        )  # fmt: skip
        super().__init__(reqs, trees, engine, concurrency, duration, **kw)
        self.cfg = cfg
        self.policy = pol.make(cfg.policy, cfg.policy_k, cfg.max_wait_s, cfg.prefill_cap)
        self.round_robin, self.fix_compaction, self.store_costs = round_robin, fix_compaction, store_costs
        self.host_s = host_s  # None or f(req) -> seconds of host work before a request reaches the loop
        # The client's end of a benchmark (aiperf, read from its log and source): nothing is issued after the
        # profiling time D = ``stop_arrivals_at``; requests in flight get ``grace`` seconds; what is still in flight
        # then is cancelled and NOT counted; the phase lasts D + grace, + ``cancel_drain`` when anything was
        # cancelled (the client waits that long for the cancelled requests to come back, in vain). Its throughput
        # is the output tokens of the completed requests over the phase's length. Run with duration D + grace.
        self.stop_arrivals_at, self.grace, self.cancel_drain = stop_arrivals_at, grace, cancel_drain
        seen = set()
        self.first_of_stream = set()
        for r in reqs:
            if r.stream not in seen:
                seen.add(r.stream)
                self.first_of_stream.add(r.rid)
        self.pfq = []
        self.ready = deque()
        self.bound = [None] * cfg.rows
        self.bench = None
        self.tables_dirty = False
        self.decode_since_prefill = 0
        self.prefill_since_decode = 0
        self.prefill_run_max = 0
        self.passes_since_tables = 0
        self.admit_seq = 0
        self.n_table = self.n_swap = self.n_rebind = 0
        self.t_store = 0.0

    # ---- admission: the simulator's, with the prefix of a compaction fixed and host work in front ------------------
    def _arrive(self, r, inst):
        if self.stop_arrivals_at is not None and self.now > self.stop_arrivals_at:
            return
        if self.p.replay or self.host_s is None:
            return super()._arrive(r, inst)
        run = base._Run(req=r, skey=(inst.idx, r.stream), inst=inst, arrive=self.now)
        self.runs.append(run)
        self.in_flight += 1
        self._at(self.now + self.host_s(r), lambda: (self.wait_slot.append(run), self._admit()))

    def _admit(self):
        p = self.p
        while self.wait_slot:
            run = self.wait_slot[0]
            r = run.req
            st = self.streams.setdefault(run.skey, base._Stream())
            need = r.isl + r.osl
            if not self._room(st, need):
                break
            self.wait_slot.popleft()
            cached = st.cached if st.has_slot else 0
            if r.lcp > 0 or not self.fix_compaction:
                lcp = r.lcp or cached
            else:
                lcp = cached if r.rid in self.first_of_stream else 0  # first turn: what the warmup left
            keep = min(cached, lcp)
            st.has_slot = True
            self.kv_used += need - st.tokens
            st.tokens = need
            st.busy = True
            start = r.isl if keep >= r.isl else keep // p.start_grid * p.start_grid
            run.pf_pos, run.pf_left = start, r.isl - start
            run.pf_tokens = run.pf_left
            run.saved = start
            run.swaps = 0
            run.t_admit = self.now
            self.admit_seq += 1
            run.admit_seq = self.admit_seq
            self.pf_tokens += run.pf_left
            self.pf_tokens_evicted += max(lcp - keep, 0)
            if run.pf_left <= 0:
                self._to_decode(run)
            else:
                self.pfq.append(run)
        self._kick()

    def _to_decode(self, run):
        run.pf_done = self.now
        run.row_passes = 0
        self.ready.append(run)
        self._kick()

    # ---- the engine -------------------------------------------------------------------------------------------------
    def _view(self) -> pol.View:
        if self.round_robin:
            want = len(self.ready)
        else:
            want = sum(b is not None for b in self.bound) + len(self.ready)
        active = min(self.cfg.rows, want)
        for q in self.pfq:
            q.passes_left = -(-q.pf_left // self.cfg.chunk)
            q.max_new = q.req.osl
        return pol.View(
            next_prefill_passes=pol.pick_prefill(self.pfq, self.cfg.queue).passes_left if self.pfq else 0,
            prefill_waiting=len(self.pfq),
            oldest_wait_s=max((self.now - q.t_admit for q in self.pfq), default=0.0),
            rows_active=active, rows_free=self.cfg.rows - active, ready=want - active,
            decode_since_prefill=self.decode_since_prefill, prefill_since_decode=self.prefill_since_decode,
            unbound=0 if self.round_robin else min(len(self.ready), self.cfg.rows - sum(b is not None for b in self.bound)),
            decoding=() if self.round_robin else tuple((b.req.osl, b.out) for b in self.bound if b is not None),
        )  # fmt: skip

    def _kick(self):
        if self.busy:
            return
        what = self.policy.choose(self._view())
        if what == pol.PREFILL:
            self._chunk_pass()
        elif what == pol.DECODE:
            self._decode_pass()

    def _chunk_pass(self):
        cfg = self.cfg
        for q in self.pfq:
            q.passes_left = -(-q.pf_left // cfg.chunk)
            q.max_new = q.req.osl
        run = pol.pick_prefill(self.pfq, cfg.queue)
        extra = 0.0
        if self.bench is not run:
            other = self.bench
            if other is not None and other.pf_pos > other.saved:
                extra += cfg.copy_cost(-(-other.pf_pos // FRAME) - other.saved // FRAME, out=True)
                other.saved = other.pf_pos
                other.swaps += 1
                self.n_swap += 1
            if run.pf_pos > 0:
                extra += cfg.copy_cost(-(-run.pf_pos // FRAME), out=False)
            self.bench = run
        take = min(run.pf_left, cfg.chunk)
        last = take == run.pf_left
        if last:
            extra += cfg.copy_cost(-(-(run.pf_pos + take) // FRAME) - run.saved // FRAME, out=True)
        if not self.store_costs:
            extra = 0.0
        dt = cfg.prefill_cost(run.pf_pos, run.pf_pos + take) + extra
        self.busy = True
        self.n_chunk += 1
        self.chunk_real += take
        self.t_store += extra
        t0 = self.now

        def done():
            self.busy = False
            self.t_prefill += min(self.now, self.T) - t0
            run.pf_pos += take
            run.pf_left -= take
            self.decode_since_prefill = 0
            self.prefill_since_decode += 1
            self.prefill_run_max = max(self.prefill_run_max, self.prefill_since_decode)
            if run.pf_left <= 0:
                self.pfq.remove(run)
                self.bench = None
                run.pf_done = self.now
                run.row_passes = 0
                self.ready.append(run)
            self._kick()

        self._at(self.now + dt, done)

    def _decode_pass(self):
        cfg = self.cfg
        if self.round_robin:  # the simulator's rule: the first rows of the queue, back to its end after the pass
            rows = [self.ready.popleft() for _ in range(min(cfg.rows, len(self.ready)))]
            dt = cfg.decode_pass_s
        else:
            q = cfg.row_quantum
            full = all(b is not None for b in self.bound)
            if cfg.first_burst > 0:
                want, key = pol.rows_wanted([b for b in self.bound if b is not None], self.ready, cfg.rows,
                                            cfg.first_burst, generated=lambda r: r.out, short=cfg.short_first,
                                            remaining=lambda r: r.req.osl - r.out)  # fmt: skip
                if self.ready and full and self.passes_since_tables >= max(q, 1):
                    keep = {id(r) for r in want}
                    for i, run in enumerate(self.bound):
                        if id(run) not in keep:
                            self.bound[i] = None
                            self.ready.append(run)
                            self.n_rebind += 1
                            self.tables_dirty = True
                for i in range(cfg.rows):
                    if self.bound[i] is None and self.ready:
                        run = min(self.ready, key=key)
                        self.ready.remove(run)
                        self.bound[i] = run
                        run.row_passes = 0
                        self.tables_dirty = True
            elif q > 0 and self.ready and self.passes_since_tables >= q and full:
                holders = sorted((b for b in self.bound if b.row_passes >= 1), key=lambda b: -b.row_passes)
                for run in holders[: len(self.ready)]:
                    self.bound[self.bound.index(run)] = None
                    self.ready.append(run)
                    self.n_rebind += 1
                    self.tables_dirty = True
            for i in range(cfg.rows):
                if self.bound[i] is None and self.ready:
                    self.bound[i] = self.ready.popleft()
                    self.bound[i].row_passes = 0
                    self.tables_dirty = True
            rows = [b for b in self.bound if b is not None]
            dt = cfg.decode_pass_s
            if self.tables_dirty:
                self.tables_dirty = False
                self.passes_since_tables = 0
                self.n_table += 1
                if self.store_costs:
                    dt += cfg.table_write_s
                    self.t_store += cfg.table_write_s
        k = len(rows)
        self.busy = True
        self.n_pass += 1
        self.rows_served += k
        self.decode_since_prefill += 1
        self.prefill_since_decode = 0
        self.passes_since_tables += 1
        t0 = self.now

        def done():
            self.busy = False
            self.t_decode += min(self.now, self.T) - t0
            finished = []
            for run in rows:
                run.out += 1
                run.row_passes += 1
                if run.first is None:
                    run.first = self.now
                    run.max_gap = 0.0
                else:
                    run.max_gap = max(run.max_gap, self.now - run.last_t)
                run.last_t = self.now
                if run.out >= run.req.osl:
                    finished.append(run)
                elif self.round_robin:
                    self.ready.append(run)
            self.tokens_out_t.append((self.now, k))
            for run in finished:
                if not self.round_robin:
                    self.bound[self.bound.index(run)] = None
                    self.tables_dirty = True
                st = self.streams[run.skey]
                st.busy = False
                st.last_use = self.now
                st.cached = run.req.isl
                if self.cfg.trim:
                    self.kv_used -= st.tokens - run.req.isl
                    st.tokens = run.req.isl
                self._returned(run)
            if finished:
                self._admit()
            self._kick()

        self._at(self.now + dt, done)

    def result(self) -> dict:
        r = super().result()
        T = self.T

        def pct(a, q):
            a = sorted(a)
            return a[min(len(a) - 1, int(len(a) * q))] if a else None

        done = [x for x in self.runs if x.done is not None and x.done <= T]
        ttft = [x.first - x.arrive for x in self.runs if x.first is not None and x.first <= T]
        itl = [(x.done - x.first) / (x.req.osl - 1) for x in done if x.req.osl > 1]
        gap = [x.max_gap for x in done if x.req.osl > 1]
        lat = [x.done - x.arrive for x in done]
        if self.stop_arrivals_at is not None:
            D = self.stop_arrivals_at
            counted = [x for x in self.runs if x.done is not None and x.done <= D + self.grace]
            dropped = [x for x in self.runs if x.done is None or x.done > D + self.grace]
            phase = D + self.grace + (self.cancel_drain if dropped else 0.0)
            r.update(
                client_phase_s=phase, client_tokens=sum(x.req.osl for x in counted), client_requests=len(counted),
                client_tokens_per_s=sum(x.req.osl for x in counted) / phase, client_cancelled=len(dropped),
                client_cancelled_tokens=sum(x.out for x in dropped),
                emitted_in_profiling=sum(n for t, n in self.tokens_out_t if t <= D) / D,
            )  # fmt: skip
        r.update(
            policy=self.policy.describe(), queue=self.cfg.queue, row_quantum=self.cfg.row_quantum,
            round_robin=self.round_robin, ttft_mean=sum(ttft) / len(ttft) if ttft else None, ttft_p99=pct(ttft, 0.99),
            itl_mean_ms=1e3 * sum(itl) / len(itl) if itl else None, itl_p50_ms=1e3 * pct(itl, 0.5) if itl else None,
            itl_p90_ms=1e3 * pct(itl, 0.9) if itl else None, table_writes=self.n_table, swaps=self.n_swap,
            rebinds=self.n_rebind, store_s=self.t_store, completed=len(done),
            gap_p50=pct(gap, 0.5), gap_p90=pct(gap, 0.9), gap_max=max(gap, default=None),
            latency_p50=pct(lat, 0.5), latency_p90=pct(lat, 0.9),
            output_tokens_completed=sum(x.req.osl for x in done),
        )  # fmt: skip
        return r


def run(reqs, trees, cfg: ServeConfig, C: int = 16, T: float = 3600.0, **kw) -> dict:
    return PolicySim(reqs, trees, cfg, C, T, **kw).run()


HEADER = (f"{'':46s}{'tok/s':>7s}{'req/h':>7s}{'TTFT p50':>9s}{'p90':>7s}{'p99':>7s}{'ITL p50':>8s}{'p90':>7s}"
          f"{'gap p50':>8s}{'p90':>7s}{'max':>7s}{'prefill':>8s}{'decode':>7s}{'idle':>6s}{'rows':>6s}{'evict':>6s}{'tables':>7s}")  # fmt: skip


def fmt(label: str, r: dict) -> str:
    def f(x, w, d=1):
        return f"{x:{w}.{d}f}" if x is not None else " " * (w - 1) + "-"

    return (f"{label:46s}{r['tokens_per_s']:7.1f}{r['requests_per_hour']:7.0f}{f(r['ttft_p50'], 9, 2)}{f(r['ttft_p90'], 7)}"
            f"{f(r['ttft_p99'], 7)}{f(r['itl_p50_ms'], 8)}{f(r['itl_p90_ms'], 7)}{f(r['gap_p50'], 8, 2)}{f(r['gap_p90'], 7)}{f(r['gap_max'], 7)}{r['share_prefill']:8.0%}{r['share_decode']:7.0%}"
            f"{r['share_idle']:6.0%}{r['rows_per_pass']:6.1f}{r['evictions']:6d}{r['table_writes']:7d}")  # fmt: skip


VARIANTS = [  # label, ServeConfig overrides, PolicySim options
    (
        "simulator's rules (round robin, no store costs)",
        dict(policy="prefill_first", trim=False),
        dict(round_robin=True, store_costs=False, fix_compaction=False),
    ),
    ("  + compaction prefix fixed", dict(policy="prefill_first"), dict(round_robin=True, store_costs=False)),
    ("  + store copies", dict(policy="prefill_first"), dict(round_robin=True)),
    ("prefill_first, rows kept to the end", dict(policy="prefill_first"), {}),
    ("prefill_first, quantum 1", dict(policy="prefill_first", row_quantum=1), {}),
    ("prefill_first, quantum 4", dict(policy="prefill_first", row_quantum=4), {}),
    ("prefill_first, quantum 8", dict(policy="prefill_first", row_quantum=8), {}),
    ("prefill_first, quantum 16", dict(policy="prefill_first", row_quantum=16), {}),
    ("prefill_first, quantum 64", dict(policy="prefill_first", row_quantum=64), {}),
    ("prefill_first, srpt, quantum 8", dict(policy="prefill_first", queue="srpt", row_quantum=8), {}),
    ("prefill_first, burst 1", dict(policy="prefill_first", row_quantum=8, first_burst=1), {}),
    ("prefill_first, burst 8", dict(policy="prefill_first", row_quantum=8, first_burst=8), {}),
    ("prefill_first, burst 32", dict(policy="prefill_first", row_quantum=8, first_burst=32), {}),
    ("prefill_first, srpt, burst 8", dict(policy="prefill_first", queue="srpt", row_quantum=8, first_burst=8), {}),
    (
        "fill_rows 1:4, srpt, burst 8, short 128",
        dict(policy="fill_rows", policy_k=4, queue="srpt", row_quantum=8, first_burst=8, short_first=128),
        {},
    ),
    (
        "fill_rows 1:4, srpt, burst 8, short 512",
        dict(policy="fill_rows", policy_k=4, queue="srpt", row_quantum=8, first_burst=8, short_first=512),
        {},
    ),
    (
        "fill_rows 1:4, srpt, burst 8, short 2048",
        dict(policy="fill_rows", policy_k=4, queue="srpt", row_quantum=8, first_burst=8, short_first=2048),
        {},
    ),
    (
        "fill_rows 1:4, srpt, burst 8, short 100000",
        dict(policy="fill_rows", policy_k=4, queue="srpt", row_quantum=8, first_burst=8, short_first=100000),
        {},
    ),
    (
        "prefill_first, burst 8, short 512",
        dict(policy="prefill_first", row_quantum=8, first_burst=8, short_first=512),
        {},
    ),
    ("ratio 1:4, srpt, burst 8", dict(policy="ratio", policy_k=4, queue="srpt", row_quantum=8, first_burst=8), {}),
    ("ratio 1:12, srpt, burst 8", dict(policy="ratio", policy_k=12, queue="srpt", row_quantum=8, first_burst=8), {}),
    (
        "fill_rows 1:4, srpt, burst 8",
        dict(policy="fill_rows", policy_k=4, queue="srpt", row_quantum=8, first_burst=8),
        {},
    ),
    (
        "fill_rows 1:12, srpt, burst 8",
        dict(policy="fill_rows", policy_k=12, queue="srpt", row_quantum=8, first_burst=8),
        {},
    ),
    (
        "decode_first, wait <= 2 s, srpt, burst 8",
        dict(policy="decode_first", max_wait_s=2.0, queue="srpt", row_quantum=8, first_burst=8),
        {},
    ),
    (
        "decode_first, wait <= 10 s, srpt, burst 8",
        dict(policy="decode_first", max_wait_s=10.0, queue="srpt", row_quantum=8, first_burst=8),
        {},
    ),
    ("ratio 1:4, quantum 8", dict(policy="ratio", policy_k=4, row_quantum=8), {}),
    ("ratio 1:12, quantum 8", dict(policy="ratio", policy_k=12, row_quantum=8), {}),
    ("ratio 1:12, srpt, quantum 8", dict(policy="ratio", policy_k=12, queue="srpt", row_quantum=8), {}),
    ("ratio 1:48, srpt, quantum 8", dict(policy="ratio", policy_k=48, queue="srpt", row_quantum=8), {}),
    ("fill_rows 1:4, srpt, quantum 8", dict(policy="fill_rows", policy_k=4, queue="srpt", row_quantum=8), {}),
    ("fill_rows 1:12, quantum 8", dict(policy="fill_rows", policy_k=12, row_quantum=8), {}),
    ("fill_rows 1:12, srpt, quantum 8", dict(policy="fill_rows", policy_k=12, queue="srpt", row_quantum=8), {}),
    ("fill_rows 1:48, srpt, quantum 8", dict(policy="fill_rows", policy_k=48, queue="srpt", row_quantum=8), {}),
    ("decode_first, wait <= 2 s, quantum 8", dict(policy="decode_first", max_wait_s=2.0, row_quantum=8), {}),
    ("decode_first, wait <= 10 s, quantum 8", dict(policy="decode_first", max_wait_s=10.0, row_quantum=8), {}),
    (
        "decode_first, wait <= 10 s, srpt, quantum 8",
        dict(policy="decode_first", max_wait_s=10.0, queue="srpt", row_quantum=8),
        {},
    ),
    (
        "decode_first, wait <= 60 s, srpt, quantum 8",
        dict(policy="decode_first", max_wait_s=60.0, queue="srpt", row_quantum=8),
        {},
    ),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default=workload.EXPORT, help="profile_export.jsonl the workload is read from")
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--pass-ms", type=float, nargs="+", default=[43.0, 26.3])
    ap.add_argument("--kv", type=float, nargs="+", default=[6e6])
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument(
        "--client-end",
        action="store_true",
        help="end the run as the client does (30 s grace, the rest cancelled) and print its figure",
    )
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    reqs, trees = workload.load(args.export)
    out, lines = {"export": args.export, "duration": args.duration, "runs": []}, []
    for ms in args.pass_ms:
        for kv in args.kv:
            lines += [
                "",
                f"C = {args.concurrency}, {args.duration:g} s, decode pass {ms:g} ms, {args.rows} rows, KV {kv / 1e6:g} M tokens, traced prefill",
                HEADER,
            ]
            print("\n".join(lines[-2:]), flush=True)
            for label, over, opts in VARIANTS:
                cfg = ServeConfig.load(decode_pass_s=ms / 1e3, kv_tokens=kv, rows=args.rows, **over)
                if args.client_end:
                    r = run(
                        reqs, trees, cfg, args.concurrency, args.duration + 30.0, stop_arrivals_at=args.duration, **opts
                    )
                else:
                    r = run(reqs, trees, cfg, args.concurrency, args.duration, **opts)
                r.update(label=label, pass_ms=ms, kv=kv)
                out["runs"].append(r)
                lines.append(fmt(label, r))
                if args.client_end:
                    lines[-1] += (f"   client: {r['client_tokens_per_s']:6.1f} tok/s, {r['client_requests']} requests, "
                                  f"{r['client_cancelled']} cancelled with {r['client_cancelled_tokens']} tokens")  # fmt: skip
                print(lines[-1], flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        with open(args.out.rsplit(".", 1)[0] + ".txt", "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
