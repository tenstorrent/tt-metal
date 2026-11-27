# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``sim_policy.PolicySim`` (the serving loop's rules in the AgentX trace simulator) with the per-user figure the
requirement is read against, and with two uses of SPARE decode rows (CPU only, seconds a run):

    python -m models.experimental.hy4_preview.fused.serve.sim_blocks --run <AgentX run dir> --config costs.json \
        [--set decode_pass_s=0.02 ...] [--feed 1024:4] [--verify 4] [--rows 16] [--out sweep.json] [--sweep]

  per user     the client's ``Output Token Throughput Per User``: per completed request of the profiling phase,
               (tokens - 1) / (time of the last token - time of the first); avg / p50 / p90 over the requests.
  --feed N:b   a request whose NEW prompt tokens (prompt - what the store holds of it, to the token, not to the
               4,096 grid) are at most N takes no prefill pass: its rows feed the new tokens through decode passes,
               b consecutive positions a pass when b - 1 rows are spare (a row a position; forced tokens, no
               output), then it decodes. No other row stalls for it. (fused/mtp: several rows of one pass on
               consecutive positions of one conversation.)
  --verify w   a decoding request holds w rows of a pass when w - 1 rows are spare and commits COMMIT[w] tokens a
               pass (1.87 at 2 rows, 3.20 at 4: the draft-verification figures the lead gave), 1 token with one
               row. Spare rows go to feeding requests first, then to the requests longest in decode.
  --rows 16    a pass of 16 rows costs ``--wide 1.3`` times the pass of 8.

What the simulator is and is not (serve/RESULTS.md section 6): the client is replayed from the run's own export
(its trees, dependencies and gaps; prompts and output lengths as the server counted them), costs are constants of
``ServeConfig``; nothing of the host (tokenising, HTTP), no jitter. ``--sweep`` prints the table of RESULTS.md 11.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from models.experimental.hy4_preview.fused.serve import sim_policy
import random

from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.sim_policy import PolicySim, base, pol

COMMIT = {1: 1.0, 2: 1.87, 4: 3.20}  # tokens a pass a verify block of that many rows commits (expected)


class BlockSim(PolicySim):
    def __init__(self, reqs, trees, cfg, concurrency, duration, *, feed_max=0, feed_width=1, verify=1, wide=1.0,
                 commit=None, feed_exact=True, **kw):  # fmt: skip
        super().__init__(reqs, trees, cfg, concurrency, duration, **kw)
        assert verify in COMMIT and feed_width >= 1
        self.feed_max, self.feed_width, self.verify, self.wide = int(feed_max), int(feed_width), int(verify), float(wide)
        self.commit = dict(COMMIT, **(commit or {}))
        self.feed_exact = feed_exact
        self.n_fed = self.fed_tokens = self.feed_passes = 0
        # cfg.pass_rows: the loop's own form (round four): the pass follows its live rows (config.decode_cost), the
        # rows are dealt by policy.deal_rows when the binding changes, a block's accepted drafts are drawn from
        # the measured histogram, a pass with drafts costs cfg.draft_pass_s more
        self._rng = random.Random(cfg.accept_seed)
        self._rot = 0
        self.width_rows = {}  # rows a decoding request held -> row passes

    # ---- admission: a small delta goes to the decode rows -------------------------------------------------------
    def _admit(self):
        if not self.feed_max:
            return super()._admit()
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
                lcp = cached if r.rid in self.first_of_stream else 0
            keep = min(cached, lcp)
            st.has_slot = True
            self.kv_used += need - st.tokens
            st.tokens = need
            st.busy = True
            delta = r.isl - keep
            run.feed_left = 0
            if 0 < delta <= self.feed_max:  # fed by decode passes from the exact position
                start = r.isl
                run.feed_left = delta
                self.n_fed += 1
                self.fed_tokens += delta
            else:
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

    # ---- a decode pass: one row a bound request, the spare rows as blocks ------------------------------------------
    def _decode_pass(self):
        cfg = self.cfg
        if self.round_robin or cfg.first_burst > 0 or cfg.row_quantum > 0:
            assert self.verify == 1 and not self.feed_max, "blocks: rows kept to the end of a request"
            return super()._decode_pass()
        for i in range(cfg.rows):
            if self.bound[i] is None and self.ready:
                self.bound[i] = self.ready.popleft()
                self.bound[i].row_passes = 0
                self.tables_dirty = True
        users = [b for b in self.bound if b is not None]
        if cfg.pass_rows:
            return self._measured_pass(users)
        width = {id(u): 1 for u in users}
        spare = cfg.rows - len(users)
        for u in users:  # feeding requests first
            left = getattr(u, "feed_left", 0)
            if left > 0 and spare > 0 and self.feed_width > 1:
                extra = min(self.feed_width - 1, spare, left - 1)
                width[id(u)] += extra
                spare -= extra
        if self.verify > 1:
            decoding = sorted((u for u in users if getattr(u, "feed_left", 0) <= 0), key=lambda u: u.admit_seq)
            for w in (4, 2):
                if w > self.verify:
                    continue
                for u in decoding:
                    if width[id(u)] == 1 and spare >= w - 1:
                        width[id(u)] = w
                        spare -= w - 1
        dt = cfg.decode_pass_s * (self.wide if cfg.rows > 8 else 1.0)
        if self.tables_dirty:
            self.tables_dirty = False
            self.passes_since_tables = 0
            self.n_table += 1
            if self.store_costs:
                dt += cfg.table_write_s
                self.t_store += cfg.table_write_s
        self.busy = True
        self.n_pass += 1
        self.rows_served += cfg.rows - spare
        self.decode_since_prefill += 1
        self.prefill_since_decode = 0
        self.passes_since_tables += 1
        t0 = self.now

        def done():
            self.busy = False
            self.t_decode += min(self.now, self.T) - t0
            finished, emitted = [], 0.0
            for run in users:
                w = width[id(run)]
                run.row_passes += 1
                if getattr(run, "feed_left", 0) > 0:
                    run.feed_left -= w
                    self.feed_passes += 1
                    continue
                self.width_rows[w] = self.width_rows.get(w, 0) + 1
                gain = min(self.commit[w], run.req.osl - run.out)
                run.out += gain
                emitted += gain
                if run.first is None:
                    run.first = self.now
                    run.max_gap = 0.0
                else:
                    run.max_gap = max(run.max_gap, self.now - run.last_t)
                run.last_t = self.now
                if run.out >= run.req.osl - 1e-9:
                    run.out = run.req.osl
                    finished.append(run)
            self.tokens_out_t.append((self.now, emitted))
            for run in finished:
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

    def _measured_pass(self, users):
        cfg = self.cfg
        if getattr(self, "_ge", None) is None:  # the rule's gains: of the histogram the drafts are drawn from
            h = cfg.hist()
            self._ge = tuple(sum(h[k:]) / sum(h) for k in (1, 2, 3))
        dt = 0.0
        if self.tables_dirty:  # the binding changed: the rows are dealt again, the tables written
            dealt = pol.deal_rows(
                len(users), cfg.rows, self.verify, self._ge, cfg.decode_cost, 0.0 if cfg.draft_always else cfg.draft_pass_s, self._rot,
                pol.block_weights(cfg.block_rule, [u.req.osl for u in users], [u.out for u in users], cfg.block_young),
                cfg.block_rule == "short_floor",
            )
            self._rot += 1
            for u, w in zip(users, dealt):
                u.dealt = w
            self.tables_dirty = False
            self.passes_since_tables = 0
            self.n_table += 1
            if self.store_costs:
                dt += cfg.table_write_s
                self.t_store += cfg.table_write_s
        width = {}
        for u in users:  # cut to the drafts there are (none in a request's first pass) and to the tokens left
            width[id(u)] = max(1, min(u.dealt, 1 + getattr(u, "drafts", 0), int(u.req.osl - u.out)))
        live = sum(width.values())
        tail = (cfg.draft_always and self.verify > 1) or any(u.dealt > 1 for u in users)
        dt += cfg.decode_cost(live) + (cfg.draft_pass_s if tail else 0.0)  # the drafter
        dt += cfg.step_pass_s if any(u.dealt > 2 for u in users) else 0.0  # (a block wants more than one draft)
        self.busy = True
        self.n_pass += 1
        self.rows_served += live
        self.decode_since_prefill += 1
        self.prefill_since_decode = 0
        self.passes_since_tables += 1
        t0 = self.now

        def done():
            self.busy = False
            self.t_decode += min(self.now, self.T) - t0
            finished, emitted = [], 0.0
            for run in users:
                w = width[id(run)]
                run.row_passes += 1
                self.width_rows[w] = self.width_rows.get(w, 0) + 1
                d = self._rng.choices((0, 1, 2, 3), weights=cfg.hist())[0]
                gain = min(1 + min(w - 1, d), run.req.osl - run.out)
                run.out += gain
                run.drafts = run.dealt - 1
                if cfg.chain_whole and min(w - 1, d) < w - 1:  # (not accepted whole: the anchor's one draft)
                    run.drafts = min(run.drafts, 1)
                emitted += gain
                if run.first is None:
                    run.first = self.now
                    run.max_gap = 0.0
                else:
                    run.max_gap = max(run.max_gap, self.now - run.last_t)
                run.last_t = self.now
                if run.out >= run.req.osl:
                    finished.append(run)
            self.tokens_out_t.append((self.now, emitted))
            for run in finished:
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
        D = self.stop_arrivals_at if self.stop_arrivals_at is not None else self.T
        counted = [x for x in self.runs if x.done is not None and x.done <= D + (self.grace if self.stop_arrivals_at else 0.0)]
        per_user = sorted((x.req.osl - 1) / (x.done - x.first) for x in counted if x.req.osl > 1 and x.done > x.first)
        ttft = sorted(x.first - x.arrive for x in counted if x.first is not None)
        q = lambda a, f: a[min(len(a) - 1, int(len(a) * f))] if a else None
        r.update(
            per_user_avg=statistics.fmean(per_user) if per_user else None, per_user_p50=q(per_user, 0.5),
            per_user_p90=q(per_user, 0.9), per_user_requests=len(per_user),
            ttft_p50_counted=q(ttft, 0.5), ttft_p90_counted=q(ttft, 0.9), ttft_avg_counted=statistics.fmean(ttft) if ttft else None,
            fed_requests=self.n_fed, fed_tokens=self.fed_tokens, feed_row_passes=self.feed_passes,
            width_row_passes=dict(self.width_rows), prefill_passes=self.n_chunk, decode_passes=self.n_pass,
            rows_per_pass=self.rows_served / max(self.n_pass, 1),
            prefill_share=self.t_prefill / self.T, decode_share=self.t_decode / self.T,
        )  # fmt: skip
        return r


def load(run: Path):
    """The workload of an AgentX run directory (the client's export + the requests it cancelled at its end, with what
    the warm-up left in the store: summarize.py's loaders)."""
    from models.experimental.hy4_preview.fused.serve import summarize

    path, _ = summarize.merged_export(run)
    return summarize.load_workload(path)


def simulate(workload, cfg: ServeConfig, concurrency=8, duration=900.0, **opts) -> dict:
    reqs, trees = workload
    sim = BlockSim(reqs, trees, cfg, concurrency, duration + 30.0, hold_truncated=True, stop_arrivals_at=duration, **opts)
    return sim.run()


def line(label, r) -> str:
    f = lambda v, d=1: "   -" if v is None else f"{v:.{d}f}"
    return (
        f"{label:58s} per user {f(r['per_user_avg'])} / {f(r['per_user_p50'])} / {f(r['per_user_p90'])}  total "
        f"{f(r['client_tokens_per_s'])} tok/s  requests {r['client_requests']:4d}  TTFT p50 {f(r['ttft_p50_counted'], 2)} "
        f"p90 {f(r['ttft_p90_counted'], 2)} s  prefill {100 * r['prefill_share']:.0f} % ({r['prefill_passes']} passes)  rows "
        f"{f(r['rows_per_pass'], 2)}  fed {r['fed_requests']}"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the AgentX run directory whose workload is replayed")
    ap.add_argument("--config", help="ServeConfig file (analyze_run.py --config: a run's measured costs)")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--feed", help="N:b: deltas of at most N tokens through decode rows, b positions a pass")
    ap.add_argument("--verify", type=int, default=1, choices=sorted(COMMIT))
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--wide", type=float, default=1.3, help="cost of a pass of more than 8 rows, in passes of 8")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    over = {k: sim_policy_value(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    cfg = ServeConfig.load(args.config, rows=args.rows, **over)
    opts = dict(verify=args.verify, wide=args.wide)
    if args.feed:
        n, b = args.feed.split(":")
        opts.update(feed_max=int(n), feed_width=int(b))
    r = simulate(load(Path(args.run)), cfg, args.concurrency, args.duration, **opts)
    print(line("run", r))
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=1, default=str))


def sim_policy_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


if __name__ == "__main__":
    sys.exit(main())
