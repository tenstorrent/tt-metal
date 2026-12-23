# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: draft2's 40-layer round A/B (lever draft2, opt2). test_stack_round_ab.py's harness (flag sets switched at capture
time, alternated with stock, logits of trace A and the mono-round packs compared bit for bit, walls of M and A) plus the SERVED round:
D2_SERVED=1 runs ``runner._round`` with sampled rows (the split round A | S | B1 | B2 of the vLLM server, sampler of DSV41_SHARED_SAMPLER_SPEC)
for a greedy and a sampled configuration and compares its accepted tokens / accept counts / drafts / confidences bit for bit with the first
stock arm; walls S_<cfg> (trace S), B1, B2 and SRV_<cfg> (A + S + B1 + B2 replayed back to back, no host work).
Host-inclusive walls of the served path: H_<cfg> = ``runner._round`` back to back (feed, sampler params, the four traces, the drafter wait and
the read-backs: the round the server runs, minus the vLLM step), P_<cfg> = host ms of the sampler params (``_set_sample_params``), F = host ms of
the feed (``_feed``: Engram hash / rows, packed upload). Host-only flags (HOST_ONLY, read per call by ``_round``) are switched per arm instead of
at capture time; a set of host-only flags reuses the stock traces (no capture).

(harness of test_stack_round_ab.py:)

The model and the adaptive runner set (k = 3 and 5) are built like tests/test_fusedec_round_prof.py (``_setup``). Every MoE layer takes forced
routes from MB_ROUTES (an npz of moebal_emul.py, ``off_k{k}_s{s}`` [L, 4 B (k + 1), 6]; the router program still runs), so the in-column replica
choice (DSV41_MOE_RC) sees the traffic its hot set was fit for, and the MoE work does not depend on the stream. A forced-routes forward skips its
own router call only when the layer already ran one (DSV41_ROUTER_SHARED), so every arm runs exactly one router per layer.

Flags of a set are switched at capture time. Off = the value the process started with (the catalog env), then STACK_BASE (applied in every arm,
stock included), then the set's flags. Three kinds of switch:
  - call-time env flags (decode fusions, drafter, dense levers, DSV41_MOE_RC_ACTIVE: the replica choice op and its dispatch in the trace or not);
  - moe_compute's program-build env (MZ_FLAGS, MOE_COMPUTE_WSLOTS, MOE_COMPUTE_PIN_EAST_X): while a set holds MZ_FLAGS, every moe_compute call
    passes num_shared_experts_per_device=None instead of 0 (same op, another program-cache key), so the variant compiles its own programs;
  - boot-time: DSV41_MOE_RC=R installs the 12 + R slot experts for the whole process (both arms run on them).
Order: one compile pass with every flag at its highest value of any set (persistent outputs and variant programs before any trace exists), the
stock capture, then per set its ON capture, the alternation, and the ON traces released before the next set. Per runner and route draw,
stock / set alternate STACK_ALT times from the same restored state:
  - correctness: verify trace A replayed once -> logits of every chip, and the mono round trace M replayed twice -> the host read-back pack of
    each round (accepted tokens, drafts, confidence); compared bit for bit with the first stock arm of the same (k, draw) in the boot;
  - time: unprofiled replay wall of M (the greedy round) and A (verify), median of 3 x 20 replays after 3 warm ones.
Results: FD_OUT/stack_ab.json and STACK_ARM / STACK_AB lines.
Env: STACK_SETS ('name:FLAG,FLAG=V;...'), STACK_BASE (comma list), STACK_ALT (default 3), STACK_SEEDS (route draws, default 3), STACK_WALLS
(default M,A), STACK_BUDGET_S (no new set or draw after this many seconds from the test start; 0 = no limit), STACK_HOSTS_FILE / STACK_AGENT
(TIMED start / end lines around the timing loops), MB_ROUTES, plus the FD_* variables of test_fusedec_round_prof.py except FD_ROUTES.
"""

import hashlib
import json
import os
import socket
import statistics
import time

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from ttnn import _ttnn

ALT = int(os.environ.get("STACK_ALT", "3"))
SERVED = os.environ.get("D2_SERVED", "1") == "1"
# served sampling configurations: greedy rows, and sampled rows with the shared sampler's top-32 law (vLLM defaults: no top_k, top_p 1; temperature 0.6)
SCFG = [("g", dict(temperature=0.0, top_k=1, top_p=1.0)), ("s", dict(temperature=0.6, top_k=0, top_p=0.95))]
SEEDS = int(os.environ.get("STACK_SEEDS", "3"))
WALLS = os.environ.get("STACK_WALLS", "M,A,S_g,S_s,B1,B2,SRV_g,SRV_s,H_s,P_g,P_s,F").split(",")
BUDGET_S = float(os.environ.get("STACK_BUDGET_S", "0"))
HOSTS = os.environ.get("STACK_HOSTS_FILE", "")
HOST_IP = os.environ.get("STACK_HOST_IP", "10.82.97.43")
AGENT = os.environ.get("STACK_AGENT", "draft2")
ROUTES = os.environ.get("MB_ROUTES", "")
# FD_IDLE (test_fusedec_round_prof._setup): users of the batch that are idle slots (base 0, token 0: the served padding rows). Their forced
# routes are one shared pattern (the first idle user's rows: same token at the same positions -> the same picks, as served); a set
# with DSV41_RFL_IDLEMASK runs its ON arm on the routes the router's idle-row remap gives (every idle row takes the picks of the first
# live row of its mesh row; row 0 of the mesh row when all are idle), and the bit checks cover the live users' logits only.
IDLE = [int(u) for u in os.environ.get("FD_IDLE", "").split(",") if u.strip()]


def _idle_routes(z, U, n, rows_mesh, remap):
    """z [L, rows, 6] forced routes -> (copy) idle users' rows set to the shared idle pattern, and with ``remap`` to the donor picks"""
    z = z.copy()
    G = U * n
    idle_rows = [b * n + j for b in IDLE for j in range(n)]
    if IDLE:
        pat = z[:, IDLE[0] * n : IDLE[0] * n + n].copy()
        for b in IDLE:
            z[:, b * n : b * n + n] = pat
    if remap:
        for g in range(rows_mesh):
            rows = list(range(g * G, (g + 1) * G))
            live = [r for r in rows if r not in idle_rows]
            d = live[0] if live else rows[0]
            for r in rows:
                if r in idle_rows and r != d:
                    z[:, r] = z[:, d]
    return z


def _live_users(x, B):
    """packs / served outputs (tensors with a leading user dim B, nested in tuples) restricted to the live users (FD_IDLE)"""
    if not IDLE or x is None:
        return x
    if torch.is_tensor(x):
        if x.dim() >= 1 and x.shape[0] == B:
            return x[[b for b in range(B) if b not in IDLE]].clone()
        return x
    if isinstance(x, (list, tuple)):
        return type(x)(_live_users(v, B) for v in x)
    return x


def _live_logits(lg, U, n, cols):
    """the logits rows of live users only (FD_IDLE): device d is mesh row d // cols; its rows are its U users x n"""
    if not IDLE:
        return lg
    out = []
    for d, t in enumerate(lg):
        g = d // cols
        x = t.reshape(-1, t.shape[-1])
        keep = [r for r in range(min(U * n, x.shape[0])) if (g * U + r // n) not in IDLE]
        out.append(x[keep].clone())
    return out


VARIANT_KEY = "MZ_FLAGS"  # a set holding it runs moe_compute under the variant program-cache key
# read per call by SpecRunner._round (not captured): set in the "on" arms only
HOST_ONLY = {"DSV41_SPLIT_LATE_PARAMS", "DSV41_ENGRAM_NATIVE"}
H_REPS = int(os.environ.get("D2_H_REPS", "5"))


def _parse(lst):
    return [x for x in lst.split(",") if x]


def _sets():
    out = []
    for part in [p for p in os.environ.get("STACK_SETS", "").split(";") if p]:
        name, _, fl = part.partition(":")
        out.append((name, _parse(fl)))
    return out


SETS = _sets()
BASE = _parse(os.environ.get("STACK_BASE", ""))
ALL_FLAGS = sorted({f.partition("=")[0] for _, fl in SETS for f in fl} | {f.partition("=")[0] for f in BASE})
_ORIG = {k: os.environ.get(k) for k in ALL_FLAGS}
_variant_on = False


def _log(m):
    print(m, flush=True)


def _timed(what, end=False):
    if not HOSTS:
        return
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = (
        f"{HOST_IP} {AGENT} {ts} TIMED end  {what}"
        if end
        else f"{HOST_IP} {AGENT} {ts} TIMED start  {what}; please defer builds / mocks"
    )
    with open(HOSTS, "a") as f:
        f.write(line + "\n")


def _apply(flags):
    for f in flags:
        name, _, val = f.partition("=")
        os.environ[name] = val or "1"


def _host_env(flags, on):
    """the HOST_ONLY flags among ``flags``: on = the set's value, off = the start value"""
    for f in flags:
        name, _, val = f.partition("=")
        if name not in HOST_ONLY:
            continue
        if on:
            os.environ[name] = val or "1"
        elif _ORIG.get(name) is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = _ORIG[name]


def _host_ms(fn, reps=20, outer=3):
    """host ms of fn (device work it enqueues is not waited for inside the timing; synchronized after)"""
    ms = []
    for _ in range(outer):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        ms.append((time.perf_counter() - t) / reps * 1e3)
    return statistics.median(ms)


def _set_flags(flags):
    """every flag back to its start value, then STACK_BASE, then ``flags`` (NAME or NAME=VALUE, default 1)"""
    global _variant_on
    for name, v in _ORIG.items():
        if v is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = v
    _apply(BASE)
    _apply(flags or ())
    _variant_on = any(f.partition("=")[0] == VARIANT_KEY for f in (flags or ()))


def _union_flags():
    """each flag at the highest value any set gives it"""
    hi = {}
    for _, fl in SETS:
        for f in fl:
            name, _, val = f.partition("=")
            val = val or "1"
            if not val.isdigit():
                hi[name] = val
            elif not isinstance(hi.get(name), str):
                hi[name] = max(hi.get(name, 0), int(val))
    return [f"{k}={v}" for k, v in hi.items()]


_moe_compute = ttnn.experimental.moe_compute


def _moe_compute_ab(*args, **kwargs):
    if _variant_on:
        assert (
            kwargs.get("num_shared_experts_per_device") == 0
        ), "the cache-key switch needs num_shared_experts_per_device=0"
        kwargs["num_shared_experts_per_device"] = None
    return _moe_compute(*args, **kwargs)


ttnn.experimental.moe_compute = _moe_compute_ab

# The model shards the routing inputs on the tilize drain core it asks for at setup; a set that moves the core placement
# (MOE_COMPUTE_PIN_EAST_X) must keep that core, or its tilize program reads another core's L1.
_drain_calls = []
_drain_core = ttnn.experimental.get_moe_tilize_drain_core


def _drain_core_rec(*args, **kwargs):
    r = _drain_core(*args, **kwargs)
    _drain_calls.append((args, kwargs, (int(r.x), int(r.y))))
    return r


ttnn.experimental.get_moe_tilize_drain_core = _drain_core_rec


def _check_drain_core():
    moved = []
    for name, flags in SETS:
        _set_flags(flags)
        try:
            for args, kwargs, ref in _drain_calls:
                r = _drain_core(*args, **kwargs)
                if (int(r.x), int(r.y)) != ref:
                    moved.append((name, ref, (int(r.x), int(r.y))))
        finally:
            _set_flags(None)
    _log(f"STACK drain core check: {len(_drain_calls)} setup calls, moved {moved}")
    assert _drain_calls and not moved, "a set moves the tilize drain core (or the setup never asked for it)"


class _ProgCount:
    """device-operation ids issued between begin and end of every trace capture (tid -> programs)"""

    def __init__(self):
        self.n, self._b = {}, None
        ob, oe = ttnn.begin_trace_capture, ttnn.end_trace_capture
        pc = self

        def begin(*a, **k):
            pc._b = int(_ttnn.get_device_operation_id())
            return ob(*a, **k)

        def end(md, tid, *a, **k):
            r = oe(md, tid, *a, **k)
            if pc._b is not None:
                pc.n[int(tid)] = int(_ttnn.get_device_operation_id()) - pc._b
            pc._b = None
            return r

        ttnn.begin_trace_capture, ttnn.end_trace_capture = begin, end


def _xt(md, tid):
    """replay a captured trace, or every part of a parted one (DSV41_HOST1_SPLIT_A) back to back"""
    for t in tid if isinstance(tid, list) else [tid]:
        ttnn.execute_trace(md, t, cq_id=0, blocking=False)


def _progs(pc, t):
    out = {}
    for nm in ("tid", "tid_a", "tid_b", "tid_b1", "tid_b2"):
        if t.get(nm) is None:
            continue
        try:
            v = t[nm]
            out[nm] = sum(pc.n.get(int(x), -1) for x in v) if isinstance(v, list) else pc.n.get(int(v), -1)
        except Exception as e:  # noqa: BLE001 (bookkeeping only)
            out[nm] = f"? {type(e).__name__}"
    ts = t.get("tid_s")
    if ts is not None:
        for f, tid in getattr(ts, "tids", {}).items():
            out[f"tid_s_{int(bool(f))}"] = pc.n.get(int(tid), -1)
    return out


class _Routes:
    """persistent forced ids / scores of every MoE layer of one runner; ``set`` overwrites the ids in place (the traces replay with the buffer
    addresses they captured)"""

    def __init__(self, md, dec, ids0):
        rows, cols = md.shape
        self.n_rows = ids0.shape[1]
        self.mapper = ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(rows, cols))
        self.t_i, self.held = {}, []
        # FZT_ROUTES_L1=1 (harness start, all arms): the forced ids / scores sit in the layouts the MoE dispatch reads (ids L1
        # interleaved, scores height-sharded L1) and every MoE block is told about them, so DSV41_FZTAIL_DSPO's dispatch (merged into the
        # router + shared-expert program) reads the forced routes like the stock dispatch op does
        l1 = os.environ.get("FZT_ROUTES_L1", "0") == "1"
        if l1:
            from models.demos.blackhole.deepseek_v41_flash.tt.router_mm import scores_shard_config
        for lid, layer, _ in dec.layers:
            t_i = ttnn.from_torch(
                self._rows(ids0[lid]),
                device=md,
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mapper,
            )
            # the scores of test_fusedec_round_prof._inject_routes / test_moebal_round_ab (seeded per layer)
            sc = torch.rand(self.n_rows, 6, generator=torch.Generator().manual_seed(1000 + int(lid))) + 0.1
            sc = (sc / sc.sum(1, keepdim=True)).to(torch.bfloat16).reshape(self.n_rows, 1, 1, 6)
            t_s = ttnn.from_torch(
                sc,
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=scores_shard_config(self.n_rows // rows, 6) if l1 else ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mapper,
            )
            self.t_i[lid] = t_i
            self.held.append((t_i, t_s))
            moe = layer.moe
            if l1 and hasattr(moe, "decode"):
                moe.decode.dspo_route = (t_s, t_i)
            orig = moe.forward

            def fwd(h, h_tok, forced_routing=None, fold=None, ft_defer=False, _o=orig, _m=moe, _s=t_s, _i=t_i):
                if forced_routing is None:  # else the layer already ran the router (DSV41_ROUTER_SHARED)
                    _m.gate.forward(h)
                kw = {"ft_defer": True} if ft_defer else {}
                return _o(h, h_tok, (_s, _i), fold=fold, **kw) if fold is not None else _o(h, h_tok, (_s, _i))

            moe.forward = fwd

    def _rows(self, ids):
        return torch.from_numpy(np.ascontiguousarray(ids.astype(np.int32))).reshape(self.n_rows, 1, 1, 6)

    def set(self, ids):
        for lid, t_i in self.t_i.items():
            host = ttnn.from_torch(
                self._rows(ids[lid]), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.mapper
            )
            ttnn.copy_host_to_device_tensor(host, t_i)


def _host(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, (list, tuple)):
        return type(x)(_host(v) for v in x)
    return x


def _eq(a, b):
    if torch.is_tensor(a):
        if a.dtype == torch.float32:
            return torch.equal(a.view(torch.int32), b.view(torch.int32))
        if a.dtype == torch.bfloat16:
            return torch.equal(a.view(torch.int16), b.view(torch.int16))
        return torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return a == b


def _logits(lg):
    return [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(lg)]


def _pcc(a, b):
    a, b = torch.cat([x.reshape(-1) for x in a]).double(), torch.cat([x.reshape(-1) for x in b]).double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def _digest(lg):
    h = hashlib.sha256()
    for t in lg:
        h.update(t.contiguous().view(torch.int32).numpy().tobytes())
    return h.hexdigest()[:16]


def _served(r, Xr, base, cfg):
    """one served round (r._round with sampled rows, split tail resolved) -> host (a, m, drafts, conf)"""
    r.sample_cfg = dict(cfg, gens=torch.Generator().manual_seed(7))
    try:
        a, mm, d = r._round(Xr, base, None, lazy_tail=False)
    finally:
        r.sample_cfg = None
    return (_host(a), _host(mm), _host(d), None if r.conf is None else _host(r.conf))


def _set_cfg(r, cfg):
    r.sample_cfg = dict(cfg, gens=torch.Generator().manual_seed(7))
    try:
        r._set_sample_params()
    finally:
        r.sample_cfg = None


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_draft2_round_ab(mesh_device):
    md = mesh_device
    assert SETS, "STACK_SETS"
    assert ROUTES, "MB_ROUTES: the forced routes npz (moebal_emul.py)"
    assert not RP.ROUTES, "FD_ROUTES is replaced by MB_ROUTES here"
    Z = dict(np.load(ROUTES))
    out_dir = RP.OUT
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    pc = _ProgCount()
    _log(f"STACK flags at start (catalog): {json.dumps(_ORIG)}; base {BASE}")
    _set_flags(None)
    gen, runner, X, base = RP._setup(md, None)
    spec = gen.spec
    runners = dict(spec.runners) if hasattr(spec, "runners") else {runner.k: runner}
    master = spec.seedr if hasattr(spec, "seedr") else runner
    routes = {}
    for k, r in runners.items():
        assert Z[f"off_k{k}_s0"].shape[1] == r.U * r.n * md.shape[0], (k, Z[f"off_k{k}_s0"].shape, r.U, r.n)
        routes[k] = _Routes(md, r.dec, Z[f"off_k{k}_s0"])
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    _log(f"STACK setup done: runners {sorted(runners)} base {base.tolist()} sets {SETS} routes {ROUTES}")
    _check_drain_core()
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

    rc_r = moe_rc.rc_R()
    if rc_r:
        moe_rc.set_tables(md, on=True)  # the choice runs only in traces captured with DSV41_MOE_RC_ACTIVE=1
    # ---- compile pass of every runner with every set's flags at their highest value, before ANY trace exists: fused / variant programs
    # compiled and the persistent outputs allocated (a tensor allocated after a capture can sit on that trace's freed scratch memory)
    t0 = time.time()
    _set_flags(_union_flags())
    for k, r in runners.items():
        r.prepare(Xw[:, : r.n], base)
    _set_flags(None)
    _log(f"STACK union compile pass ({_union_flags()}) in {time.time() - t0:.0f} s")
    # ---- stock: compile passes of every runner, then their traces (the shipped capture order)
    t0 = time.time()
    if getattr(master, "siblings", None):
        master._capture_all(lambda nn: Xw[:, :nn], base)
    else:
        runner.capture(Xw[:, : runner.n], base)
    tr_off = {k: r.tr for k, r in runners.items()}
    _log(f"STACK captured stock in {time.time() - t0:.0f} s")

    res = dict(
        meta=dict(
            B=RP.B,
            layers=RP.LAYERS,
            max_ctx=RP.MAX_CTX,
            base=base.tolist(),
            sets=SETS,
            stack_base=BASE,
            orig=_ORIG,
            alt=ALT,
            seeds=SEEDS,
            walls=WALLS,
            routes=ROUTES,
            rc=rc_r,
            rc_table=os.environ.get("DSV41_MOE_RC_TABLE", ""),
            rc_layers=os.environ.get("DSV41_MOE_RC_LAYERS", ""),
            host=socket.gethostname(),
        )
    )
    ok_all, ref = True, {}  # ref[(k, s)]: logits / packs of the first stock arm of the boot
    _timed(f"{AGENT} stacked round A/B B={RP.B} sets {[n for n, _ in SETS]}")
    try:
        for name, flags in SETS:
            if BUDGET_S > 0 and time.time() - t_start > BUDGET_S:
                _log(f"STACK_SKIP set {name}: budget {BUDGET_S:.0f} s reached")
                res.setdefault("skipped", []).append(name)
                continue
            only_host = bool(flags) and all(f.partition("=")[0] in HOST_ONLY for f in flags)
            _set_flags(flags)
            t0 = time.time()
            if only_host:
                tr_on = tr_off
            else:
                for k, r in runners.items():
                    r.capture_trace()
                tr_on = {k: r.tr for k, r in runners.items()}
            _set_flags(None)
            _log(
                f"STACK set {name} {'host-only (stock traces)' if only_host else 'captured ON'} in {time.time() - t0:.0f} s"
            )
            rs = res[name] = dict(flags=flags)
            tr = {"off": tr_off, "on": tr_on}
            for k in sorted(runners):
                r = runners[k]
                dec = r.dec
                Xr = Xw[:, : r.n]
                r.tr = tr_off[k]
                r._ensure(base)
                r._use(base)
                snaps = r.snaps
                bucket = r.cur_bucket
                progs = {v: _progs(pc, tr[v][k].get(bucket, {})) for v in ("off", "on")}
                per_draw = {}

                def bind(v):
                    r.tr = tr[v][k]
                    r._use(base)
                    _host_env(flags, v == "on")

                def fresh():
                    dec.restore_states(snaps)
                    dec.set_force(r.n - 1)
                    r._feed(Xr, base)

                for s in range(SEEDS):
                    if BUDGET_S > 0 and time.time() - t_start > BUDGET_S and per_draw:
                        _log(f"STACK_SKIP set {name} k={k} s={s}: budget {BUDGET_S:.0f} s reached")
                        res.setdefault("skipped", []).append(f"{name}_k{k}_s{s}")
                        continue
                    routes[k].set(Z[f"off_k{k}_s{s}"])
                    walls, checks = {"off": [], "on": []}, []
                    idle_set = bool(IDLE) and any(f.partition("=")[0] == "DSV41_RFL_IDLEMASK" for f in flags)
                    if IDLE:
                        z_off = _idle_routes(Z[f"off_k{k}_s{s}"], r.U, r.n, int(md.shape[0]), False)
                        z_on = _idle_routes(Z[f"off_k{k}_s{s}"], r.U, r.n, int(md.shape[0]), idle_set)
                        routes[k].set(z_off)
                    for i, v in enumerate(["off", "on"] * ALT):
                        bind(v)
                        if IDLE:
                            routes[k].set(z_on if v == "on" else z_off)
                        fresh()
                        _xt(md, r.tid_a)
                        ttnn.synchronize_device(md)
                        lg = _live_logits(_logits(r.cur_logits), r.U, r.n, int(md.shape[1]))
                        fresh()
                        _xt(md, r.tid)
                        ttnn.synchronize_device(md)
                        p1 = _live_users(_host(r._readback(r.pack_mono)), RP.B)
                        _xt(md, r.tid)
                        ttnn.synchronize_device(md)
                        p2 = _live_users(_host(r._readback(r.pack_mono)), RP.B)
                        srv = {}
                        if SERVED and r.sampled and r.split_tail:
                            for tag, cfg in SCFG:
                                fresh()
                                srv[tag] = _live_users(_served(r, Xr, base, cfg), RP.B)
                        if (k, s) not in ref:
                            ref[(k, s)] = (lg, p1, p2, srv)
                            chk = dict(arm=i, v=v, ref=True, served=sorted(srv))
                        else:
                            rk = ref[(k, s)]
                            chk = dict(
                                arm=i,
                                v=v,
                                logits_bitexact=_eq(lg, rk[0]),
                                logits_pcc=round(_pcc(lg, rk[0]), 7),
                                pack1_equal=_eq(p1, rk[1]),
                                pack2_equal=_eq(p2, rk[2]),
                            )
                            for tag in srv:
                                chk[f"served_{tag}_equal"] = (
                                    _eq(list(srv[tag]), list(rk[3][tag])) if tag in rk[3] else None
                                )
                            chk["pass"] = (
                                chk["logits_bitexact"]
                                and chk["pack1_equal"]
                                and chk["pack2_equal"]
                                and all(chk[f"served_{tag}_equal"] for tag in srv)
                            )  # (FD_IDLE: logits, packs and served outputs of the live users only)
                            ok_all &= chk["pass"]
                        chk["sha"] = _digest(lg)
                        checks.append(chk)
                        stress_s = float(os.environ.get("FZT_STRESS_S", "0"))
                        if v == "on" and stress_s > 0 and i == 2 * ALT - 1 and (k, s) in ref:
                            # FZT_STRESS_S (fz_tail): the ON verify trace replayed back to back for that many seconds, then one more
                            # replay from the restored state must give the reference logits bit for bit (a stale or lost hand-over
                            # shows as a hang or a difference)
                            n_rep, t_s0 = 0, time.time()
                            while time.time() - t_s0 < stress_s:
                                for _ in range(50):
                                    _xt(md, r.tid_a)
                                ttnn.synchronize_device(md)
                                n_rep += 50
                            fresh()
                            _xt(md, r.tid_a)
                            ttnn.synchronize_device(md)
                            ok_s = _eq(_live_logits(_logits(r.cur_logits), r.U, r.n, int(md.shape[1])), ref[(k, s)][0])
                            n_a = progs["on"].get("tid_a", -1) if isinstance(progs.get("on"), dict) else -1
                            n_ch = int(md.shape[0]) * int(md.shape[1])
                            _log(
                                f"STACK_STRESS set={name} k={k} s={s} replays={n_rep} programs_per_replay={n_a} "
                                f"programs_total={n_rep * n_a * n_ch if isinstance(n_a, int) and n_a > 0 else -1} "
                                f"seconds={time.time() - t_s0:.0f} logits_bitexact={ok_s}"
                            )
                            ok_all &= ok_s
                        fresh()
                        w = {}
                        for nm, tid in (("M", r.tid), ("A", r.tid_a), ("B1", r.tid_b1), ("B2", r.tid_b2)):
                            if tid is None or nm not in WALLS:
                                continue
                            w[nm] = RP._wall(md, lambda tid=tid: _xt(md, tid))
                        if SERVED and r.sampled and r.split_tail:
                            for tag, cfg in SCFG:
                                _set_cfg(r, cfg)
                                if f"S_{tag}" in WALLS:
                                    w[f"S_{tag}"] = RP._wall(md, lambda: r.tid_s.replay())
                                if f"SRV_{tag}" in WALLS:

                                    def srv_round():
                                        _xt(md, r.tid_a)
                                        r.tid_s.replay()
                                        ttnn.execute_trace(md, r.tid_b1, cq_id=0, blocking=False)
                                        ttnn.execute_trace(md, r.tid_b2, cq_id=0, blocking=False)

                                    w[f"SRV_{tag}"] = RP._wall(md, srv_round)
                                if f"H_{tag}" in WALLS:
                                    r.sample_cfg = dict(cfg, gens=torch.Generator().manual_seed(7))
                                    try:
                                        w[f"H_{tag}"] = RP._wall(
                                            md, lambda: r._round(Xr, base, None, lazy_tail=False), reps=H_REPS
                                        )
                                    finally:
                                        r.sample_cfg = None
                                if f"P_{tag}" in WALLS:
                                    w[f"P_{tag}"] = _host_ms(lambda: _set_cfg(r, cfg))
                            if "F" in WALLS:
                                w["F"] = _host_ms(lambda: r._feed(Xr, base))
                            ttnn.synchronize_device(md)
                            dec.restore_states(snaps)
                        walls[v].append(w)
                        _log(
                            f"STACK_ARM set={name} k={k} s={s} {json.dumps(chk)} walls {json.dumps({a: round(b, 4) for a, b in w.items()})}"
                        )
                    dec.restore_states(snaps)
                    med = {v: {nm: statistics.median([w[nm] for w in walls[v]]) for nm in walls[v][0]} for v in walls}
                    per_draw[s] = dict(
                        walls=walls,
                        median=med,
                        saving_ms={nm: round(med["off"][nm] - med["on"][nm], 4) for nm in med["off"]},
                        checks=checks,
                    )
                    _log(
                        f"STACK_DRAW set={name} k={k} s={s} median {json.dumps(med)} saving {per_draw[s]['saving_ms']}"
                    )
                nms = list(next(iter(per_draw.values()))["median"]["off"])
                agg = {
                    "off": {nm: statistics.median([d["median"]["off"][nm] for d in per_draw.values()]) for nm in nms},
                    "on": {nm: statistics.median([d["median"]["on"][nm] for d in per_draw.values()]) for nm in nms},
                }
                sav = {nm: round(statistics.median([d["saving_ms"][nm] for d in per_draw.values()]), 4) for nm in nms}
                rs[f"k{k}"] = dict(
                    n=r.n, T=r.U * r.n, bucket=str(bucket), programs=progs, draws=per_draw, median=agg, saving_ms=sav
                )
                _log(
                    f"STACK_AB set={name} k={k} T={r.U * r.n} programs {progs} median {json.dumps(agg)} saving {sav} draws {sorted(per_draw)}"
                )
            _host_env(flags, False)
            for k, r in runners.items():
                if tr_on is not tr_off:
                    r.tr = tr_on[k]
                    r.release()
                r.tr = tr_off[k]
                r._use(base)
            json.dump(res, open(os.path.join(out_dir, "draft2_ab.json"), "w"), indent=1)
    finally:
        _timed(f"{AGENT} stacked round A/B B={RP.B}", end=True)
        for k in routes:
            routes[k].set(Z[f"off_k{k}_s0"])
    json.dump(res, open(os.path.join(out_dir, "draft2_ab.json"), "w"), indent=1)
    _log("STACK_DONE ok=" + str(ok_all))
    assert ok_all
