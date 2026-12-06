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
Env: DECFUSE_FLAGS (comma list of flags switched on in the ON arm, NAME or NAME=VALUE, default both at 1), DECFUSE_ALT (alternations, default 3), DECFUSE_HOSTS_FILE
(when set: '<host> decfuse <ts> TIMED start/end ...' lines around the timing loops), DECFUSE_PCC_MIN (for fusions that are not bit-exact: an ON arm passes
on logits PCC >= this vs the first off arm, its packs are reported but not required; off arms stay bit for bit), plus the FD_* variables of
test_fusedec_round_prof.py.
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
PCC_MIN = float(os.environ.get("DECFUSE_PCC_MIN", "0"))


def _log(m):
    print(m, flush=True)


def _timed(what, end=False):
    if not HOSTS:
        return
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = (
        f"{HOST_IP} decfuse {ts} TIMED end  {what}"
        if end
        else f"{HOST_IP} decfuse {ts} TIMED start  {what}; please defer builds / mocks"
    )
    with open(HOSTS, "a") as f:
        f.write(line + "\n")


def _set_flags(on):
    for f in FLAGS:
        name, _, val = f.partition("=")  # NAME or NAME=VALUE (the value the ON arm sets; default 1)
        os.environ[name] = (val or "1") if on else "0"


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
    pc = _ProgCount()
    _set_flags(False)
    gen, runner, X, base = RP._setup(md, None)
    spec = gen.spec
    runners = dict(spec.runners) if hasattr(spec, "runners") else {runner.k: runner}
    master = spec.seedr if hasattr(spec, "seedr") else runner
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    _log(f"DECFUSE setup done: runners {sorted(runners)} base {base.tolist()} flags {FLAGS}")
    # ---- ON compile pass of every runner before ANY trace exists: fused programs compiled, and the persistent step-state outputs of
    # DSV41_FUSE_STEP_STATE=2 allocated (a tensor allocated after a capture can sit on that trace's freed scratch memory)
    t0 = time.time()
    _set_flags(True)
    for k, r in runners.items():
        r.prepare(Xw[:, : r.n], base)
    _set_flags(False)
    _log(f"DECFUSE ON compile pass in {time.time() - t0:.0f} s")
    # ---- OFF: compile passes of every runner, then their traces (the shipped capture order)
    t0 = time.time()
    if getattr(master, "siblings", None):
        master._capture_all(lambda nn: Xw[:, :nn], base)
    else:
        runner.capture(Xw[:, : runner.n], base)
    tr = {"off": {k: r.tr for k, r in runners.items()}}
    _log(f"DECFUSE captured OFF in {time.time() - t0:.0f} s")
    # ---- ON: re-capture every runner with the flags on (capture_trace runs one eager step of every traced function first)
    _set_flags(True)
    t0 = time.time()
    for k, r in runners.items():
        r.capture_trace()
    tr["on"] = {k: r.tr for k, r in runners.items()}
    _set_flags(False)
    _log(f"DECFUSE captured ON in {time.time() - t0:.0f} s; programs per trace {pc.n}")

    res = dict(
        meta=dict(
            B=RP.B,
            layers=RP.LAYERS,
            max_ctx=RP.MAX_CTX,
            base=base.tolist(),
            flags=FLAGS,
            alt=ALT,
            pcc_min=PCC_MIN,
            host=socket.gethostname(),
        )
    )
    ok_all = True
    for k in sorted(runners):
        r = runners[k]
        dec = r.dec
        Xr = Xw[:, : r.n]
        r.tr = tr["off"][k]
        r._ensure(base)
        r._use(base)
        # the state snapshot of the runner's compile pass (taken before any trace existed: a tensor allocated after a capture can sit on
        # that trace's freed scratch memory and be overwritten by its replays)
        snaps = r.snaps
        bucket = r.cur_bucket
        progs = {v: _progs(pc, tr[v][k].get(bucket, {})) for v in ("off", "on")}
        ref, walls, checks = None, {"off": [], "on": []}, []

        def bind(v):
            r.tr = tr[v][k]
            r._use(base)

        def fresh():
            dec.restore_states(snaps)
            dec.set_force(r.n - 1)
            r._feed(Xr, base)

        order = ["off", "on"] * ALT
        _timed(f"decfuse round A/B B={RP.B} k={k} ({len(order)} arms)")
        try:
            for i, v in enumerate(order):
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
                if ref is None:
                    ref = (lg, p1, p2)
                    chk = dict(arm=i, v=v, ref=True)
                else:
                    chk = dict(
                        arm=i,
                        v=v,
                        logits_bitexact=_eq(lg, ref[0]),
                        logits_pcc=round(_pcc(lg, ref[0]), 7),
                        pack1_equal=_eq(p1, ref[1]),
                        pack2_equal=_eq(p2, ref[2]),
                    )
                    exact = chk["logits_bitexact"] and chk["pack1_equal"] and chk["pack2_equal"]
                    ok_all &= exact if (v == "off" or PCC_MIN <= 0) else chk["logits_pcc"] >= PCC_MIN
                checks.append(chk)
                # time (state advances replay to replay: same work every round)
                fresh()
                w = {}
                for nm, tid in (("M", r.tid), ("A", r.tid_a), ("B", r.tid_b if r.tid_b is not None else r.tid_b1)):
                    if tid is None:
                        continue
                    w[nm] = RP._wall(md, lambda tid=tid: ttnn.execute_trace(md, tid, cq_id=0, blocking=False))
                walls[v].append(w)
                _log(f"DECFUSE_ARM k={k} {json.dumps(chk)} walls {json.dumps({a: round(b, 4) for a, b in w.items()})}")
        finally:
            _timed(f"decfuse round A/B B={RP.B} k={k}", end=True)
        dec.restore_states(snaps)
        med = {v: {nm: statistics.median([w[nm] for w in walls[v]]) for nm in walls[v][0]} for v in walls}
        res[f"k{k}"] = dict(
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
            f"DECFUSE_AB k={k} T={r.U * r.n} programs {progs} median {json.dumps(med)} saving {res[f'k{k}']['saving_ms']}"
        )
        json.dump(res, open(os.path.join(out_dir, "decfuse_ab.json"), "w"), indent=1)
    r.tr = tr["off"][k]
    _log("DECFUSE_DONE ok=" + str(ok_all))
    assert ok_all
