# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: the spec-decode round with moe_compute's stock ring vs a variant selected by environment variables.

The model and the spec runner set are built like tests/test_fusedec_round_prof.py (``_setup``: create_tt_model on FD_LAYERS at FD_MAX_CTX, B = FD_B
users, synthetic GSM8K token windows at positions FD_BASE_POS + 7 b). The variant is MOERING_SET='K=V,K=V' (e.g. MZ_FLAGS=3075,MOE_COMPUTE_WSLOTS=15),
read by moe_compute's program factory when it builds a program. Both program sets live in one process: while the variant is on, every moe_compute
call passes num_shared_experts_per_device=None instead of 0 (the same op, a different program-cache key), so the variant compiles its own programs.
Order: compile pass of every runner with the variant on (before any trace exists), stock capture of every runner, variant capture; then per runner
(k = 3 and 5), alternating stock / variant MOERING_ALT times from the same restored state:
  - correctness: verify trace A replayed once -> logits of every chip, and the mono round trace M replayed twice -> the host read-back pack of each
    round; compared bit for bit with the first stock arm (stock vs stock shows run-to-run determinism);
  - time: unprofiled replay wall of M (the greedy round) and A (verify), median of 3 x 20 replays after 3 warm ones.
Results: FD_OUT/moering_ab.json and MOERING_AB lines. Env: MOERING_SET, MOERING_ALT (default 3), MOERING_WALLS (default M,A), MOERING_HOSTS_FILE
(when set: '<host> <MOERING_AGENT> <ts> TIMED start/end ...' lines around the alternation), plus the FD_* variables of test_fusedec_round_prof.py.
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

SET = [kv.partition("=") for kv in os.environ.get("MOERING_SET", "MZ_FLAGS=3075").split(",") if kv]
ALT = int(os.environ.get("MOERING_ALT", "3"))
WALLS = os.environ.get("MOERING_WALLS", "M,A").split(",")
HOSTS = os.environ.get("MOERING_HOSTS_FILE", "")
HOST_IP = os.environ.get("MOERING_HOST_IP", "10.82.97.43")
AGENT = os.environ.get("MOERING_AGENT", "moekern")

_variant_on = False
_moe_compute = ttnn.experimental.moe_compute


def _moe_compute_ab(*args, **kwargs):
    if _variant_on:
        assert (
            kwargs.get("num_shared_experts_per_device") == 0
        ), "the cache-key switch needs num_shared_experts_per_device=0"
        kwargs["num_shared_experts_per_device"] = None
    return _moe_compute(*args, **kwargs)


ttnn.experimental.moe_compute = _moe_compute_ab


# The catalog env may already set a key of the set (e.g. MOE_COMPUTE_PIN_EAST_X=7): the stock arm gets its value back.
_ORIG = {k: os.environ.get(k) for k, _, _ in SET}


def _variant(on):
    global _variant_on
    _variant_on = on
    for k, _, v in SET:
        if on:
            os.environ[k] = v
        elif _ORIG[k] is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = _ORIG[k]


# The model shards the routing inputs on the tilize drain core it asks for at setup; a variant that moves the core
# placement (MOE_COMPUTE_PIN_EAST_X) must keep that core, or its tilize program reads another core's L1.
_drain_calls = []
_drain_core = ttnn.experimental.get_moe_tilize_drain_core


def _drain_core_rec(*args, **kwargs):
    r = _drain_core(*args, **kwargs)
    _drain_calls.append((args, kwargs, (int(r.x), int(r.y))))
    return r


ttnn.experimental.get_moe_tilize_drain_core = _drain_core_rec


def _check_drain_core():
    _variant(True)
    try:
        moved = []
        for args, kwargs, ref in _drain_calls:
            r = _drain_core(*args, **kwargs)
            if (int(r.x), int(r.y)) != ref:
                moved.append((ref, (int(r.x), int(r.y))))
    finally:
        _variant(False)
    _log(f"MOERING drain core check: {len(_drain_calls)} setup calls, moved {moved}")
    assert _drain_calls and not moved, "the variant moves the tilize drain core (or the setup never asked for it)"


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
def test_moe_ring_round_ab(mesh_device):
    md = mesh_device
    out_dir = RP.OUT
    os.makedirs(out_dir, exist_ok=True)
    _variant(False)
    gen, runner, X, base = RP._setup(md, None)
    spec = gen.spec
    runners = dict(spec.runners) if hasattr(spec, "runners") else {runner.k: runner}
    master = spec.seedr if hasattr(spec, "seedr") else runner
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    _log(f"MOERING setup done: runners {sorted(runners)} base {base.tolist()} set {SET}")
    _check_drain_core()
    t0 = time.time()
    _variant(True)
    for k, r in runners.items():
        r.prepare(Xw[:, : r.n], base)
    _variant(False)
    _log(f"MOERING variant compile pass in {time.time() - t0:.0f} s")
    t0 = time.time()
    if getattr(master, "siblings", None):
        master._capture_all(lambda nn: Xw[:, :nn], base)
    else:
        runner.capture(Xw[:, : runner.n], base)
    tr_off = {k: r.tr for k, r in runners.items()}
    _log(f"MOERING captured stock in {time.time() - t0:.0f} s")
    _variant(True)
    t0 = time.time()
    for k, r in runners.items():
        r.capture_trace()
    tr_on = {k: r.tr for k, r in runners.items()}
    _variant(False)
    _log(f"MOERING captured variant in {time.time() - t0:.0f} s")

    res = dict(
        meta=dict(
            B=RP.B,
            layers=RP.LAYERS,
            max_ctx=RP.MAX_CTX,
            base=base.tolist(),
            set=SET,
            alt=ALT,
            walls=WALLS,
            host=socket.gethostname(),
        )
    )
    ok_all, ref = True, {}
    tr = {"off": tr_off, "on": tr_on}
    _timed(f"{AGENT} moe ring round A/B B={RP.B} set {os.environ.get('MOERING_SET', '')}")
    try:
        for k in sorted(runners):
            r = runners[k]
            dec = r.dec
            Xr = Xw[:, : r.n]
            r.tr = tr_off[k]
            r._ensure(base)
            r._use(base)
            snaps = r.snaps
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
                    chk["pass"] = chk["logits_bitexact"] and chk["pack1_equal"] and chk["pack2_equal"]
                    ok_all &= chk["pass"]
                checks.append(chk)
                fresh()
                w = {}
                for nm, tid in (("M", r.tid), ("A", r.tid_a)):
                    if tid is None or nm not in WALLS:
                        continue
                    w[nm] = RP._wall(md, lambda tid=tid: ttnn.execute_trace(md, tid, cq_id=0, blocking=False))
                walls[v].append(w)
                _log(f"MOERING_ARM k={k} {json.dumps(chk)} walls {json.dumps({a: round(b, 4) for a, b in w.items()})}")
            dec.restore_states(snaps)
            med = {v: {nm: statistics.median([w[nm] for w in walls[v]]) for nm in walls[v][0]} for v in walls}
            res[f"k{k}"] = dict(
                n=r.n,
                T=r.U * r.n,
                median=med,
                saving_ms={nm: round(med["off"][nm] - med["on"][nm], 4) for nm in med["off"]},
                walls=walls,
                checks=checks,
            )
            _log(f"MOERING_AB k={k} T={r.U * r.n} median {json.dumps(med)} saving {res[f'k{k}']['saving_ms']}")
            json.dump(res, open(os.path.join(out_dir, "moering_ab.json"), "w"), indent=1)
    finally:
        _timed(f"{AGENT} moe ring round A/B B={RP.B}", end=True)
    _log("MOERING_DONE ok=" + str(ok_all))
    assert ok_all
