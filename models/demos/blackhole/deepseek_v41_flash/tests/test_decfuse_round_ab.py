# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: the spec-decode round with the decode fusions off vs on (DSV41_FUSE_SWIGLU_GLUE + DSV41_FUSE_STEP_STATE by default).

The model and the spec runner set are built like tests/test_fusedec_round_prof.py (``_setup``: create_tt_model on FD_LAYERS at FD_MAX_CTX, B = FD_B users,
synthetic GSM8K token windows at positions FD_BASE_POS + 7 b). Every runner of the adaptive set (k = 3 and 5) is prepared and captured with the flags OFF
(the stock traces), then captured again with the flags ON (the fused programs compiled by the pre-capture eager step), so both trace sets live in
one process. Per runner, alternating off / on DECFUSE_ALT times from the same restored state:
  - correctness: verify trace A replayed once -> logits of every chip, and the mono round trace M replayed twice -> the host read-back pack of each
    round; compared bit for bit with the first off arm (off vs off shows run-to-run determinism);
  - time: unprofiled replay wall of M (the greedy round), A (verify) and B (accept + commit + drafter), median of 3 x 20 replays after 3 warm ones.
Programs per trace = device-operation ids issued inside its capture. Results: FD_OUT/decfuse_ab.json and DECFUSE_AB lines.
Several ON sets per boot (DECFUSE_SETS): one compile pass with every set's flags at their highest value allocates the persistent outputs before any
trace exists; then per set the ON traces are captured, alternated with the OFF traces, and released before the next set (the trace region holds
OFF + one ON set, as with a single set).
Env: DECFUSE_FLAGS (comma list of flags switched on in the ON arm, NAME or NAME=VALUE, default both at 1), DECFUSE_ALT (alternations, default 3), DECFUSE_HOSTS_FILE
(when set: '<host> <DECFUSE_AGENT> <ts> TIMED start/end ...' lines around the timing loops), DECFUSE_PCC_MIN (for fusions that are not bit-exact: an ON arm passes
on logits PCC >= this vs the first off arm, its packs are reported but not required; off arms stay bit for bit), DECFUSE_SETS ('name:FLAG,FLAG=V[:pcc_min];...',
replaces DECFUSE_FLAGS / DECFUSE_PCC_MIN), DECFUSE_WALLS (traces timed, default M,A,B), DECFUSE_BUDGET_S (no new set starts after this many seconds
from the test start; 0 = no limit), plus the FD_* variables of test_fusedec_round_prof.py (FD_ROUTES: every runner's MoE layers take the
same real routes in both arms).
"""

import json
import os
import socket
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from ttnn import _ttnn

FLAGS = [f for f in os.environ.get("DECFUSE_FLAGS", "DSV41_FUSE_SWIGLU_GLUE,DSV41_FUSE_STEP_STATE").split(",") if f]
ALT = int(os.environ.get("DECFUSE_ALT", "3"))
HOSTS = os.environ.get("DECFUSE_HOSTS_FILE", "")
HOST_IP = os.environ.get("DECFUSE_HOST_IP", "10.82.97.43")
AGENT = os.environ.get("DECFUSE_AGENT", "decfuse")
PCC_MIN = float(os.environ.get("DECFUSE_PCC_MIN", "0"))
WALLS = os.environ.get("DECFUSE_WALLS", "M,A,B").split(",")
BUDGET_S = float(os.environ.get("DECFUSE_BUDGET_S", "0"))


def _sets():
    """[(name, [flag, ...], pcc_min)]: DECFUSE_SETS, else the single set DECFUSE_FLAGS / DECFUSE_PCC_MIN."""
    spec = os.environ.get("DECFUSE_SETS", "")
    if not spec:
        return [("on", FLAGS, PCC_MIN)]
    out = []
    for part in [p for p in spec.split(";") if p]:
        f = part.split(":")
        out.append((f[0], [x for x in f[1].split(",") if x], float(f[2]) if len(f) > 2 else 0.0))
    return out


SETS = _sets()
ALL_FLAGS = sorted({f.partition("=")[0] for _, fl, _ in SETS for f in fl})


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


def _set_flags(flags):
    """every flag of every set to 0, then ``flags`` (NAME or NAME=VALUE, default 1) on."""
    for name in ALL_FLAGS:
        os.environ[name] = "0"
    for f in flags or ():
        name, _, val = f.partition("=")
        os.environ[name] = val or "1"


def _union_flags():
    """each flag at the highest value any set gives it: one compile pass then allocates every set's persistent outputs."""
    hi = {}
    for _, fl, _ in SETS:
        for f in fl:
            name, _, val = f.partition("=")
            val = val or "1"
            if not val.isdigit():  # a named value (DSV41_SPARSE_FID=HiFi3): no persistent outputs depend on it
                hi[name] = val
            elif not isinstance(hi.get(name), str):
                hi[name] = max(hi.get(name, 0), int(val))
    return [f"{k}={v}" for k, v in hi.items()]


class _ProgCount:
    """device-operation ids issued between begin and end of every trace capture (tid -> programs)."""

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


def _progs(pc, t):
    """programs of the round (tid), verify (tid_a) and tail (tid_b / tid_b1 / tid_b2) traces of one bucket (-1: unknown)."""
    out = {}
    for nm in ("tid", "tid_a", "tid_b", "tid_b1", "tid_b2"):
        if t.get(nm) is None:
            continue
        try:
            out[nm] = pc.n.get(int(t[nm]), -1)
        except Exception as e:  # noqa: BLE001 (bookkeeping only)
            out[nm] = f"? {type(e).__name__}"
    return out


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


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_decfuse_round_ab(mesh_device):
    md = mesh_device
    out_dir = RP.OUT
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    pc = _ProgCount()
    _set_flags(None)
    gen, runner, X, base = RP._setup(md, None)
    spec = gen.spec
    runners = dict(spec.runners) if hasattr(spec, "runners") else {runner.k: runner}
    master = spec.seedr if hasattr(spec, "seedr") else runner
    held = []
    if RP.ROUTES:
        # the same real routes in both arms: the MoE work then does not depend on the stream, so the time of a fusion that is not bit-exact is
        # not mixed with the cost of a different routing
        R = RP._load_routes(RP.ROUTES)
        for k in sorted(runners):
            r = runners[k]
            held.append(RP._inject_routes(md, r.dec, R, r.U, r.n, int(os.environ.get("FD_ROUTE_SEED", "7"))))
        _log(f"DECFUSE real routes injected from {RP.ROUTES}")
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    _log(f"DECFUSE setup done: runners {sorted(runners)} base {base.tolist()} sets {SETS}")
    # ---- ON compile pass of every runner before ANY trace exists: fused programs compiled, and the persistent outputs (DSV41_FUSE_STEP_STATE=2,
    # DSV41_FUSE_ENGRAM_GATE) allocated (a tensor allocated after a capture can sit on that trace's freed scratch memory)
    t0 = time.time()
    _set_flags(_union_flags())
    for k, r in runners.items():
        r.prepare(Xw[:, : r.n], base)
    _set_flags(None)
    _log(f"DECFUSE ON compile pass ({_union_flags()}) in {time.time() - t0:.0f} s")
    # ---- OFF: compile passes of every runner, then their traces (the shipped capture order)
    t0 = time.time()
    if getattr(master, "siblings", None):
        master._capture_all(lambda nn: Xw[:, :nn], base)
    else:
        runner.capture(Xw[:, : runner.n], base)
    tr_off = {k: r.tr for k, r in runners.items()}
    _log(f"DECFUSE captured OFF in {time.time() - t0:.0f} s")

    res = dict(
        meta=dict(
            B=RP.B,
            layers=RP.LAYERS,
            max_ctx=RP.MAX_CTX,
            base=base.tolist(),
            sets=SETS,
            alt=ALT,
            walls=WALLS,
            host=socket.gethostname(),
        )
    )
    ok_all, ref = True, {}  # ref[k]: logits / packs of the first OFF arm of the boot
    _timed(f"{AGENT} round A/B B={RP.B} sets {[n for n, _, _ in SETS]}")
    try:
        for name, flags, pcc_min in SETS:
            if BUDGET_S > 0 and time.time() - t_start > BUDGET_S:
                _log(f"DECFUSE_SKIP set {name}: budget {BUDGET_S:.0f} s reached")
                res.setdefault("skipped", []).append(name)
                continue
            # ---- ON traces of this set (capture_trace runs one eager step of every traced function first)
            _set_flags(flags)
            t0 = time.time()
            for k, r in runners.items():
                r.capture_trace()
            tr_on = {k: r.tr for k, r in runners.items()}
            _set_flags(None)
            _log(f"DECFUSE set {name} captured ON in {time.time() - t0:.0f} s")
            rs = res[name] = dict(flags=flags, pcc_min=pcc_min)
            tr = {"off": tr_off, "on": tr_on}
            for k in sorted(runners):
                r = runners[k]
                dec = r.dec
                Xr = Xw[:, : r.n]
                r.tr = tr_off[k]
                r._ensure(base)
                r._use(base)
                # the state snapshot of the runner's compile pass (taken before any trace existed)
                snaps = r.snaps
                bucket = r.cur_bucket
                progs = {v: _progs(pc, tr[v][k].get(bucket, {})) for v in ("off", "on")}
                walls, checks = {"off": [], "on": []}, []

                def bind(v):
                    r.tr = tr[v][k]
                    r._use(base)

                def fresh():
                    dec.restore_states(snaps)
                    dec.set_force(r.n - 1)
                    r._feed(Xr, base)

                for i, v in enumerate(["off", "on"] * ALT):
                    bind(v)
                    # correctness from the restored state
                    fresh()
                    ttnn.execute_trace(md, r.tid_a, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    lg = _logits(r.cur_logits)
                    fresh()
                    ttnn.execute_trace(md, r.tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    p1 = _host(r._readback(r.pack_mono))
                    ttnn.execute_trace(md, r.tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    p2 = _host(r._readback(r.pack_mono))
                    if k not in ref:
                        ref[k] = (lg, p1, p2)
                        chk = dict(arm=i, v=v, ref=True)
                    else:
                        rk = ref[k]
                        chk = dict(
                            arm=i,
                            v=v,
                            logits_bitexact=_eq(lg, rk[0]),
                            logits_pcc=round(_pcc(lg, rk[0]), 7),
                            pack1_equal=_eq(p1, rk[1]),
                            pack2_equal=_eq(p2, rk[2]),
                        )
                        exact = chk["logits_bitexact"] and chk["pack1_equal"] and chk["pack2_equal"]
                        chk["pass"] = exact if (v == "off" or pcc_min <= 0) else chk["logits_pcc"] >= pcc_min
                        ok_all &= chk["pass"]
                    checks.append(chk)
                    # time (state advances replay to replay: same work every round)
                    fresh()
                    w = {}
                    for nm, tid in (("M", r.tid), ("A", r.tid_a), ("B", r.tid_b if r.tid_b is not None else r.tid_b1)):
                        if tid is None or nm not in WALLS:
                            continue
                        w[nm] = RP._wall(md, lambda tid=tid: ttnn.execute_trace(md, tid, cq_id=0, blocking=False))
                    walls[v].append(w)
                    _log(
                        f"DECFUSE_ARM set={name} k={k} {json.dumps(chk)} walls {json.dumps({a: round(b, 4) for a, b in w.items()})}"
                    )
                dec.restore_states(snaps)
                med = {v: {nm: statistics.median([w[nm] for w in walls[v]]) for nm in walls[v][0]} for v in walls}
                rs[f"k{k}"] = dict(
                    n=r.n,
                    T=r.U * r.n,
                    bucket=str(bucket),
                    programs=progs,
                    walls=walls,
                    median=med,
                    saving_ms={nm: round(med["off"][nm] - med["on"][nm], 4) for nm in med["off"]},
                    checks=checks,
                )
                _log(
                    f"DECFUSE_AB set={name} k={k} T={r.U * r.n} programs {progs} median {json.dumps(med)} saving {rs[f'k{k}']['saving_ms']}"
                )
            # ---- release this set's traces before the next set captures
            for k, r in runners.items():
                r.tr = tr_on[k]
                r.release()
                r.tr = tr_off[k]
                r._use(base)
            json.dump(res, open(os.path.join(out_dir, "decfuse_ab.json"), "w"), indent=1)
    finally:
        _timed(f"{AGENT} round A/B B={RP.B}", end=True)
    _log("DECFUSE_DONE ok=" + str(ok_all))
    assert ok_all
