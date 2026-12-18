"""Device test (1x4 ring, device job): the NemoChonk device sampler (tt/generator.py QB2Sampling = TTSampling over 4
chips, logits bf16 [1,1,32,65536] per chip) with min_p and the vLLM grammar bitmask, eager and traced.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_sampler_card
Checks:
  greedy      k=1 rows return the host argmax (with and without a mask)
  min_p       support of the draws == {tokens with logit - max >= T ln(min_p)} at several T / min_p, boundary tokens
              included/excluded; empirical frequencies match the host distribution (vLLM order: grammar, temperature,
              min_p, top-k, top-p) within 5 sigma
  grammar     draws only from allowed tokens on every chip shard; mask + min_p combined (max over allowed tokens)
  traced      sampler step captured once (grammar on), replayed with new masks/params: same checks
  bound watch per-row counters (TTSampling.min_p_bound_counts): watched rows count each draw, and count a "may bite"
              draw exactly when >= 32 tokens pass min_p (10 / 31 / 32 / 40 in one shard / 100 spread / 40 with a
              5-token mask); unwatched, greedy and min_p 0 rows count nothing; eager and traced
Exit 1 on any failure.
"""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import torch

import ttnn
from models.common.tt_ccl import TT_CCL

from ..tt.common import close_mesh, open_mesh
from ..tt.generator import QB2Sampling

V = 262144
ROWS = 32
CAND = int(os.environ.get("NEMOCHONK_SAMPLER_CANDIDATES", "32"))  # sampler candidates per shard (tt/generator.py)
FAIL = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def pack(allowed: torch.Tensor) -> torch.Tensor:
    """bool [rows, V] -> vLLM packed int32 [rows, V/32] (word w bit j = token 32w+j)."""
    bits = allowed.reshape(allowed.shape[0], -1, 32).to(torch.int64) << torch.arange(32)
    w = bits.sum(-1)
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)


def host_dist(row, temp, k, p, min_p, allowed):
    x = row.float().clone()
    if allowed is not None:
        x[~allowed] = float("-inf")
    x = x / temp
    pr = torch.softmax(x, -1)
    if min_p > 0:
        x[pr < min_p * pr.max()] = float("-inf")
    vals, idx = torch.topk(x, k)
    pr = torch.softmax(vals, -1)
    if p < 1.0:
        c = torch.cumsum(pr, -1)
        pr = pr * ((c - pr) < p)
        pr = pr / pr.sum()
    return {int(i): float(q) for i, q in zip(idx, pr) if q > 0}


class Harness:
    def __init__(self, mesh, min_p=True, cand=None, batch=ROWS):
        self.mesh = mesh
        self.ccl = TT_CCL(mesh) if not isinstance(mesh, Harness) else mesh.ccl
        if isinstance(mesh, Harness):
            self.mesh = mesh = mesh.mesh
        args = SimpleNamespace(
            vocab_size=V, padded_vocab_size=V, max_batch_size=batch, max_top_k=cand or CAND, cluster_shape=tuple(mesh.shape),
            pad_logits_to_power_of_2=True,
            model_config={"SAMPLING_AG_CONFIG": {"allow_force_argmax": False, "num_links": 2,
                                                 "topology": ttnn.Topology.Ring}})
        self.s = QB2Sampling(mesh, self.ccl, args)
        if min_p:
            self.s.enable_min_p()
        self.s.enable_device_grammar()
        self.logits = ttnn.empty((1, 1, ROWS, V // 4), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.tok = ttnn.from_torch(torch.zeros(1, 1, 1, ROWS, dtype=torch.int32), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.trace = None

    def set_logits(self, x):
        self.last_x = x  # the grammar mask is added to the logits buffer in place: re-upload before a new mask
        host = ttnn.from_torch(x.reshape(1, 1, ROWS, V).to(torch.bfloat16), dtype=ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=3))
        ttnn.copy_host_to_device_tensor(host, self.logits)

    def set_params(self, k, p, temp, min_p, seeds, watch=None):
        k = torch.tensor(k, dtype=torch.int64)
        temp = torch.tensor(temp, dtype=torch.float32)
        p = torch.tensor(p, dtype=torch.float32)
        greedy = temp == 0
        k = torch.where(greedy, 1, k)
        p = torch.where(p >= 1.0, 2.0, p)  # as tt/generator.py set_sampling: top_p >= 1 = no nucleus cut
        p = torch.where(greedy, 0.0, p)
        temp = torch.where(greedy, 1.0, temp)
        self.s.reset_params(k=k, p=p, temp=temp.reciprocal(), min_p=torch.tensor(min_p, dtype=torch.float32),
                            min_p_watch=None if watch is None else torch.tensor(watch, dtype=torch.float32))
        host = ttnn.from_torch(torch.tensor(seeds, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.s.seeds_tt_tensor)

    def _step(self, grammar):
        self.s(self.logits, tt_out_tok=self.tok, apply_grammar=grammar)
        ttnn.plus_one(self.s.seeds_tt_tensor)

    def sample(self, grammar, traced=False):
        if traced:
            if self.trace is None:
                self._step(True)  # compile
                ttnn.synchronize_device(self.mesh)
                tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                self._step(True)
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                self.trace = tid
            ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=True)
        else:
            self._step(grammar)
        return ttnn.to_torch(ttnn.get_device_tensors(self.tok)[0]).flatten().to(torch.int64)


def scenario(h, traced, label):
    g = torch.Generator().manual_seed(5 if traced else 3)
    x = torch.randn(ROWS, V, generator=g) * 1.5 - 8.0
    # ten structured candidates spread over the four vocab shards (65536 per chip)
    cand = torch.tensor([i * 26111 + 123 for i in range(10)])
    vals = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    x[:, cand] = vals
    h.set_logits(x)
    xb = x.to(torch.bfloat16).float()
    # per-row configs: (temp, k, p, min_p, masked)
    cfg = []
    for r in range(ROWS):
        grp = r // 4
        cfg.append([(0.0, 1, 1.0, 0.0, False), (1.0, 32, 1.0, 0.05, False), (2.0, 32, 1.0, 0.05, False),
                    (1.0, 32, 1.0, 0.005, False), (1.0, 20, 0.9, 0.0, False), (1.0, 32, 1.0, 0.0, True),
                    (1.0, 32, 1.0, 0.05, True), (0.0, 1, 1.0, 0.0, True)][grp])
    allowed = torch.ones(ROWS, V, dtype=torch.bool)
    allow_set = torch.zeros(V, dtype=torch.bool)
    allow_set[cand[[3, 4, 9]]] = True
    allow_set[7] = True  # an ordinary token, low logit
    for r, c in enumerate(cfg):
        if c[4]:
            allowed[r] = allow_set
    use_mask = any(c[4] for c in cfg)
    h.s.update_grammar_bitmask(pack(allowed))
    h.set_params([c[1] for c in cfg], [c[2] for c in cfg], [c[0] for c in cfg], [c[3] for c in cfg],
                 [1000 + 7919 * r for r in range(ROWS)])
    draws = [[] for _ in range(ROWS)]
    n_iter = 48
    for _ in range(n_iter):
        t = h.sample(grammar=use_mask, traced=traced)
        for r in range(ROWS):
            draws[r].append(int(t[r]))
    for grp in range(8):
        rows = range(grp * 4, grp * 4 + 4)
        temp, k, p, mp, masked = cfg[grp * 4]
        dist = host_dist(xb[grp * 4], temp if temp > 0 else 1.0, 1 if temp == 0 else k, p, mp,
                         allowed[grp * 4] if masked else None)
        if temp == 0:
            exp = max(dist, key=dist.get)
            got = {d for r in rows for d in draws[r]}
            check(got == {exp}, f"{label} greedy masked={masked}: draws {sorted(got)} == argmax {exp}")
            continue
        support = set(dist)
        got = [d for r in rows for d in draws[r]]
        extra = set(got) - support
        check(not extra, f"{label} T={temp} k={k} p={p} min_p={mp} masked={masked}: draws within host support "
                         f"({len(support)} tokens){' extra ' + str(sorted(extra)[:5]) if extra else ''}")
        n = len(got)
        worst = 0.0
        for tok, q in dist.items():
            c = sum(1 for d in got if d == tok)
            sd = math.sqrt(max(n * q * (1 - q), 1e-9))
            worst = max(worst, abs(c - n * q) / sd)
        check(worst < 5.0, f"{label} T={temp} min_p={mp} masked={masked}: frequencies vs host distribution, worst "
                           f"{worst:.2f} sigma (n={n})")
    # explicit boundary statements for the min_p rows
    b1 = {int(cand[i]) for i in range(3)}  # T=1, min_p .05: keep logit >= 10 - 2.996 -> 10, 9, 8 (7 is out)
    got1 = {d for r in range(4, 8) for d in draws[r]}
    check(got1 <= b1 and int(cand[3]) not in got1, f"{label} T=1 min_p=0.05 boundary: {sorted(got1)} within {sorted(b1)}")
    b2 = {int(cand[i]) for i in range(6)}  # T=2: keep >= 10 - 5.99 -> 10..5 (4 is out at -6)
    got2 = {d for r in range(8, 12) for d in draws[r]}
    check(got2 <= b2 and int(cand[6]) not in got2, f"{label} T=2 min_p=0.05 boundary: {sorted(got2)} within {sorted(b2)}")
    b3 = {int(cand[3]), int(cand[4])}  # mask {7,6,1,tok7}, min_p .05 T=1: max 7 -> keep >= 4.004: 7, 6
    got3 = {d for r in range(24, 28) for d in draws[r]}
    check(got3 <= b3, f"{label} mask + min_p: {sorted(got3)} within {sorted(b3)}")


def wide_min_p(h, label, traced=False):
    """top_k unset + min_p with 20..60 survivors (the card recipe in the rare unsure step). The device draws from the
    min_p survivors among its best CAND candidates: vLLM's distribution while fewer than CAND tokens pass, else the top
    CAND survivors renormalised (the documented bound; with CAND=64 every row here is exact)."""
    x = torch.full((ROWS, V), -30.0)
    spread = lambda n: torch.arange(n) * (V // n) + 11  # noqa: E731
    # (survivor indices, temp, k, p): graded logits 0 .. -5 (all pass min_p 0.005 at T=1: >= -5.298)
    kinds = [(spread(48), 1.0, V, 1.0), (torch.arange(48) * 5 + 3, 1.0, V, 1.0), (spread(60), 1.0, V, 1.0),
             (spread(48), 1.0, 32, 1.0), (spread(48), 1.0, V, 0.9), (spread(48), 1.2, V, 1.0),
             (torch.arange(60) * 3 + 2, 1.0, V, 1.0), (spread(20), 1.0, V, 1.0)]
    for r in range(ROWS):
        idx = kinds[r // 4][0]
        x[r, idx] = torch.linspace(0.0, -5.0, idx.numel())
    h.set_logits(x)
    xb = x.to(torch.bfloat16).float()
    h.s.update_grammar_bitmask(pack(torch.ones(ROWS, V, dtype=torch.bool)))
    h.set_params([kinds[r // 4][2] for r in range(ROWS)], [kinds[r // 4][3] for r in range(ROWS)],
                 [kinds[r // 4][1] for r in range(ROWS)], [0.005] * ROWS,
                 # seeds far apart: each row's seed advances by 1 per draw, and rows whose seed ranges overlap repeat each
                 # other's draws (the first version, 777 + 13 r, made 4 rows of a group correlated and failed at 5-7 sigma)
                 [777 + 100003 * r for r in range(ROWS)])
    draws = [[] for _ in range(ROWS)]
    for _ in range(96):
        t = h.sample(grammar=True, traced=traced)
        for r in range(ROWS):
            draws[r].append(int(t[r]))
    for g, (idx, temp, k, p) in enumerate(kinds):
        dist = host_dist(xb[g * 4], temp, min(k, CAND), p, 0.005, None)
        got = [d for r in range(g * 4, g * 4 + 4) for d in draws[r]]
        extra = set(got) - set(dist)
        n = len(got)
        worst = max(abs(sum(1 for d in got if d == tok) - n * q) / math.sqrt(max(n * q * (1 - q), 1e-9))
                    for tok, q in dist.items())
        rank = {int(t): i for i, t in enumerate(idx)}
        deep = sum(1 for d in got if rank.get(d, 0) >= 32)
        exp_deep = n * sum(q for tok, q in dist.items() if rank.get(tok, 0) >= 32)
        check(not extra and worst < 5.0, f"{label} min_p wide: {idx.numel()} survivors T={temp} "
                                         f"k={'unset' if k == V else k} p={p}: support ok={not extra}, worst "
                                         f"{worst:.2f} sigma (n={n}); draws ranked >= 33: {deep} "
                                         f"(expected {exp_deep:.1f})")


def single_allowed(h, label, min_p=True, traced=False):
    """The grammar allows one token (7) whose logit is far below the others: every row must draw it, whatever its
    logit (+20 .. -90), k, temperature and min_p."""
    x = torch.randn(ROWS, V, generator=torch.Generator().manual_seed(9)) * 1.5 + 5.0
    lv = [20.0, 0.0, -8.0, -20.0, -30.0, -45.0, -60.0, -90.0]
    rc = [(0.0, 1, 0.0), (1.0, 32, 0.005), (1.0, 32, 0.0), (0.6, 32, 0.005)]  # (temp, k, min_p) per row in a group
    for r in range(ROWS):
        x[r, 7] = lv[r // 4]
    h.set_logits(x)
    only7 = torch.zeros(ROWS, V, dtype=torch.bool)
    only7[:, 7] = True
    h.s.update_grammar_bitmask(pack(only7))
    cfg = [rc[r % 4] for r in range(ROWS)]
    h.set_params([c[1] for c in cfg], [1.0] * ROWS, [c[0] for c in cfg], [c[2] if min_p else 0.0 for c in cfg],
                 [31 + r for r in range(ROWS)])
    bad = {}
    for _ in range(4):
        t = h.sample(grammar=True, traced=traced)
        for r in range(ROWS):
            if int(t[r]) != 7:
                bad.setdefault((lv[r // 4], cfg[r]), set()).add(int(t[r]))
    check(not bad, f"{label} single allowed token at logit +20..-90 always drawn"
                   f"{'' if not bad else ': wrong draws (logit, (T, k, min_p)) -> tokens ' + str(sorted(bad.items()))}")


def per_row(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().flatten()


def bound_watch(h, traced, label):
    """Rows (4 each): survivors of min_p 0.005 at T=1 (logit >= max - 5.298) and whether the row is watched."""
    x = torch.full((ROWS, V), -30.0)
    allowed = torch.ones(ROWS, V, dtype=torch.bool)
    spread = lambda n: torch.arange(n) * (V // n) + 11  # n survivors over all four shards  # noqa: E731
    # (n survivors, indices, temp, min_p, watch, mask to 5 survivors, expected bite)
    C, O = CAND, CAND + 8
    kinds = [(10, spread(10), 1.0, 0.005, 1, False, False), (C - 1, spread(C - 1), 1.0, 0.005, 1, False, False),
             (C, spread(C), 1.0, 0.005, 1, False, True), (O, torch.arange(O) * 7 + 5, 1.0, 0.005, 1, False, True),
             (150, spread(150), 1.0, 0.005, 1, False, True), (O, spread(O), 1.0, 0.005, 1, True, False),
             (O, spread(O), 1.0, 0.005, 0, False, False), (O, spread(O), 0.0, 0.005, 1, False, False)]
    cfg = []
    for r in range(ROWS):
        n, idx, temp, mp, w, m, bite = kinds[r // 4]
        x[r, idx] = -2.0
        x[r, idx[0]] = 0.0
        if m:
            allowed[r] = False
            allowed[r, idx[:5]] = True
        cfg.append((temp, mp, w, bite and w and temp > 0, w and temp > 0 and mp > 0))
    h.set_logits(x)
    h.s.update_grammar_bitmask(pack(allowed))
    h.set_params([V] * ROWS, [1.0] * ROWS, [c[0] for c in cfg], [c[1] for c in cfg],  # top_k unset
                 [17 + r for r in range(ROWS)], watch=[c[2] for c in cfg])
    if traced and h.trace is None:
        h.sample(grammar=True, traced=True)  # compile + capture (the compile step is a real, counted draw)
    s0, b0 = per_row(h.s.min_p_watch_steps), per_row(h.s.min_p_bound_hits)
    t0 = h.s.min_p_bound_counts()
    n = 6
    for _ in range(n):
        h.sample(grammar=True, traced=traced)
    s1, b1 = per_row(h.s.min_p_watch_steps) - s0, per_row(h.s.min_p_bound_hits) - b0
    exp_s = torch.tensor([n * float(c[4]) for c in cfg])
    exp_b = torch.tensor([n * float(c[3]) for c in cfg])
    check(torch.equal(s1, exp_s), f"{label} bound watch: watched draws per row {s1.tolist()} == {exp_s.tolist()}")
    check(torch.equal(b1, exp_b), f"{label} bound watch: may-bite draws per row {b1.tolist()} == {exp_b.tolist()}")
    t1 = h.s.min_p_bound_counts()
    check((t1[0] - t0[0], t1[1] - t0[1]) == (int(exp_s.sum()), int(exp_b.sum())),
          f"{label} bound watch totals {(t1[0] - t0[0], t1[1] - t0[1])} == {(int(exp_s.sum()), int(exp_b.sum()))}")


def main():
    mesh = open_mesh()
    try:
        h = Harness(mesh)
        scenario(h, traced=False, label="eager")
        scenario(h, traced=True, label="traced")
        # traced replay picks up a new mask: allow only token 7 for every row
        only7 = torch.zeros(ROWS, V, dtype=torch.bool)
        only7[:, 7] = True
        h.s.update_grammar_bitmask(pack(only7))
        t = h.sample(grammar=True, traced=True)
        check(bool((t == 7).all()), f"traced replay with a new mask (only token 7): {sorted(set(t.tolist()))}")
        bound_watch(h, traced=False, label="eager")
        bound_watch(h, traced=True, label="traced")  # replays the trace captured in scenario()
        # the same replay with the bound-watch logits and parameters (rows of 4: kinds of bound_watch). The logits are
        # re-uploaded: _apply_grammar_bitmask adds the mask to the logits buffer in place, so rows 20-23 still carry
        # the bound-watch 5-token mask (token 7 at -inf) otherwise; serving writes fresh logits before every sample
        h.set_logits(h.last_x)
        h.s.update_grammar_bitmask(pack(only7))
        t = h.sample(grammar=True, traced=True)
        wrong = {r: int(t[r]) for r in range(ROWS) if int(t[r]) != 7}
        check(not wrong, f"traced replay, only token 7, after the bound-watch parameters: wrong rows {wrong}")
        h.set_logits(h.last_x)
        e = h.sample(grammar=True, traced=False)
        wrong = {r: int(e[r]) for r in range(ROWS) if int(e[r]) != 7}
        check(not wrong, f"eager, only token 7, bound-watch parameters: wrong rows {wrong}")
        ttnn.release_trace(mesh, h.trace)
        h.trace = None
        wide_min_p(h, "eager")
        wide_min_p(h, "traced", traced=True)
        ttnn.release_trace(mesh, h.trace)
        h.trace = None
        single_allowed(h, "eager (min_p enabled)")
        single_allowed(h, "traced (min_p enabled)", traced=True)
        ttnn.release_trace(mesh, h.trace)
        h.trace = None
        h2 = Harness(h, min_p=False)
        single_allowed(h2, "eager (sampler without min_p)", min_p=False)
    finally:
        close_mesh(mesh)
    print("RESULT", "FAIL" if FAIL else "PASS", f"({len(FAIL)} failures)")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
