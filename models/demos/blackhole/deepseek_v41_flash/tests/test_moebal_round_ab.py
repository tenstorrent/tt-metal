# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: the 40-layer spec-decode round with forced real routes, the stock ids vs ids that emulate a
decode expert layout (balance levers: in-column replicas, samecol placement, an LPT balance ceiling).

The model and the adaptive runner set (k = 3 and 5) are built like tests/test_fusedec_round_prof.py (``_setup``). Every
MoE layer of every runner takes persistent device ids / scores instead of its router output (the router program still
runs). MB_ROUTES is an npz of moebal_emul.py: per k and draw s, ``off_k{k}_s{s}`` [L, B*(k+1), 6] and one array per
variant whose ids rename every active expert to an expert of the sequential map on the chip the variant puts it on, so
the stock moe_compute does the variant's per-chip work. The traces are captured once; an arm copies its ids into the
same device tensors, then replays.

Per runner and draw, the arms off, <variants> alternate MB_ALT times: verify logits + the round's read-back pack
compared bit for bit with the first arm of the same ids (run-to-run determinism), then the unprofiled replay wall of M
(the round), median of 3 x 20 replays after 3 warm ones. Results: FD_OUT/moebal_ab.json and MB_AB lines.
MB_RC=1: the model runs the real in-column replicas (DSV41_MOE_RC=R, tt/moe_rc.py); the arms are off (choice table
without replica entries) and rc on the same real ids, and every rc arm's logits + pack must equal the off arm's bit for
bit. Every arm also records a sha256 of its logits (cross-boot comparison with a stock boot). With
DSV41_MOE_RC_CHOICE=tilize the choice is made inside moe_compute's tilize cores (no rc_choice op in the trace); the
arms switch its table page the same way.
With DSV41_MOE_RC_DISPATCH=sparse the arms also switch the per-layer dispatch mapping (MB_RC_ARMS, default rc,bc,rcbc):
off = choice off + plain mapping (the stock sparse dispatch), rc = choice on + home and replica chips, bc = choice off +
every chip of the column (BROADCAST's traffic), rcbc = choice on + every chip of the column (the bcast design). The
dispatch output buffer is shared by every layer, so a token missing on the chip that runs it would read another layer's
row there and break the bit-exact check against off.
Env: MB_ROUTES, MB_VARIANTS (default every variant of the npz), MB_SEEDS (draws, default 3), MB_ALT (default 3),
MB_BUDGET_S (no new draw starts after this many seconds from the test start; 0 = no limit), MB_KS (the k values
timed, default all), MB_DISPATCH (a ttnn.DispatchAlgorithm name for every runner's MoE dispatch, default the
config's), MB_HOSTS_FILE / MB_AGENT
(TIMED start / end lines around the timing loops), plus the FD_* variables of test_fusedec_round_prof.py except FD_ROUTES.
"""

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

ROUTES = os.environ.get("MB_ROUTES", "")
SEEDS = int(os.environ.get("MB_SEEDS", "3"))
ALT = int(os.environ.get("MB_ALT", "3"))
BUDGET_S = float(os.environ.get("MB_BUDGET_S", "0"))
HOSTS = os.environ.get("MB_HOSTS_FILE", "")
HOST_IP = os.environ.get("MB_HOST_IP", "10.82.97.43")
AGENT = os.environ.get("MB_AGENT", "moebal")
DISPATCH = os.environ.get("MB_DISPATCH", "")
RC = os.environ.get("MB_RC", "0") == "1"
# timed k values (default every runner): one k per boot keeps a device-lock hold short
KS = [int(v) for v in os.environ.get("MB_KS", "").split(",") if v]
# MB_RC arms with DSV41_MOE_RC_DISPATCH=sparse: (choice table on, dispatch mapping mode); off = (False, plain)
RC_ARMS = {"off": (False, "plain"), "rc": (True, "rc"), "bc": (False, "all"), "rcbc": (True, "all")}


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


def _digest(lg):
    import hashlib

    h = hashlib.sha256()
    for t in lg:
        h.update(t.contiguous().view(torch.int32).numpy().tobytes())
    return h.hexdigest()[:16]


def _host(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, (list, tuple)):
        return type(x)(_host(v) for v in x)
    return x


class _Routes:
    """persistent forced ids / scores of every MoE layer of one runner; ``set`` overwrites the ids in place (the traces
    replay with the buffer addresses they captured)"""

    def __init__(self, md, dec, ids0):
        rows, cols = md.shape
        self.md, self.n_rows = md, ids0.shape[1]
        self.mapper = ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(rows, cols))
        self.t_i = {}
        self.held = []
        for lid, layer, _ in dec.layers:
            t_i = ttnn.from_torch(
                self._rows(ids0[lid]),
                device=md,
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mapper,
            )
            # the scores of test_fusedec_round_prof._inject_routes (seeded per layer): only the ids differ between arms
            sc = torch.rand(self.n_rows, 6, generator=torch.Generator().manual_seed(1000 + int(lid))) + 0.1
            sc = (sc / sc.sum(1, keepdim=True)).to(torch.bfloat16).reshape(self.n_rows, 1, 1, 6)
            t_s = ttnn.from_torch(
                sc,
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mapper,
            )
            self.t_i[lid] = t_i
            self.held.append((t_i, t_s))
            moe = layer.moe
            orig = moe.forward

            def fwd(h, h_tok, forced_routing=None, fold=None, ft_defer=False, _o=orig, _m=moe, _s=t_s, _i=t_i):
                _m.gate.forward(h)  # the router program stays in the round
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


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_moebal_round_ab(mesh_device):
    md = mesh_device
    assert ROUTES, "MB_ROUTES: the npz of moebal_emul.py"
    Z = dict(np.load(ROUTES))
    out_dir = RP.OUT
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    gen, runner, X, base = RP._setup(md, None)
    spec = gen.spec
    runners = dict(spec.runners) if hasattr(spec, "runners") else {runner.k: runner}
    master = spec.seedr if hasattr(spec, "seedr") else runner
    have = sorted({k.split("_k")[0] for k in Z if not k.startswith(("pred_", "fb_"))} - {"off"})
    variants = [v for v in os.environ.get("MB_VARIANTS", ",".join(have)).split(",") if v]
    if RC:
        from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

        assert moe_rc.enabled(), "MB_RC=1 needs DSV41_MOE_RC=R"
        variants = ["rc"]
        if moe_rc.dispatch_mode() == "sparse":
            variants = [v for v in os.environ.get("MB_RC_ARMS", "rc,bc,rcbc").split(",") if v]
            assert all(v in RC_ARMS and v != "off" for v in variants), variants
    if DISPATCH:
        alg = getattr(ttnn.DispatchAlgorithm, DISPATCH)
        for r in runners.values():
            for _, layer, _ in r.dec.layers:
                d = layer.moe.decode
                d.config = d.config.model_copy(
                    update={"dispatch": d.config.dispatch.model_copy(update={"dispatch_algorithm": alg})}
                )
    routes = {}
    for k, r in runners.items():
        assert Z[f"off_k{k}_s0"].shape[1] == r.U * r.n * md.shape[0], (k, Z[f"off_k{k}_s0"].shape, r.U, r.n)
        routes[k] = _Routes(md, r.dec, Z[f"off_k{k}_s0"])
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    _log(f"MB setup done: runners {sorted(runners)} base {base.tolist()} variants {variants} routes {ROUTES}")
    t0 = time.time()
    if getattr(master, "siblings", None):
        master._capture_all(lambda nn: Xw[:, :nn], base)
    else:
        runner.capture(Xw[:, : runner.n], base)
    _log(f"MB captured in {time.time() - t0:.0f} s")

    res = dict(
        meta=dict(
            B=RP.B,
            layers=RP.LAYERS,
            max_ctx=RP.MAX_CTX,
            base=base.tolist(),
            variants=variants,
            seeds=SEEDS,
            alt=ALT,
            routes=ROUTES,
            dispatch=DISPATCH or "default",
            rc=int(os.environ.get("DSV41_MOE_RC", "0") or 0) if RC else 0,
            rc_table=os.environ.get("DSV41_MOE_RC_TABLE", "") if RC else "",
            rc_dispatch=moe_rc.dispatch_mode() if RC else "",
            rc_choice=moe_rc.choice_mode() if RC else "",
            host=socket.gethostname(),
        )
    )
    ok_all = True
    _timed(f"{AGENT} round A/B B={RP.B} variants {variants}")
    try:
        for k in sorted(runners):
            if KS and k not in KS:
                continue
            r = runners[k]
            dec = r.dec
            Xr = Xw[:, : r.n]
            r._ensure(base)
            r._use(base)
            snaps = r.snaps

            def fresh():
                dec.restore_states(snaps)
                dec.set_force(r.n - 1)
                r._feed(Xr, base)

            for s in range(SEEDS):
                if BUDGET_S > 0 and time.time() - t_start > BUDGET_S:
                    _log(f"MB_SKIP k={k} s={s}: budget {BUDGET_S:.0f} s reached")
                    res.setdefault("skipped", []).append(f"k{k}_s{s}")
                    continue
                arms = ["off"] + variants
                walls = {v: [] for v in arms}
                checks, ref = [], {}
                for i, v in enumerate(arms * ALT):
                    routes[k].set(Z[f"off_k{k}_s{s}"] if RC else Z[f"{v}_k{k}_s{s}"])
                    if RC:
                        on, dmode = RC_ARMS[v]
                        moe_rc.set_tables(md, on=on)
                        if moe_rc.dispatch_mode() == "sparse":
                            moe_rc.set_dispatch(md, dmode)
                    fresh()
                    ttnn.execute_trace(md, r.tid_a, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    lg = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(r.cur_logits)]
                    fresh()
                    ttnn.execute_trace(md, r.tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    p1 = _host(r._readback(r.pack_mono))
                    if v not in ref:
                        ref[v] = (lg, p1)
                        chk = dict(arm=i, v=v, ref=True)
                    else:
                        chk = dict(arm=i, v=v, logits_bitexact=_eq(lg, ref[v][0]), pack_equal=_eq(p1, ref[v][1]))
                        chk["pass"] = chk["logits_bitexact"] and chk["pack_equal"]
                        ok_all &= chk["pass"]
                    chk["sha"] = _digest(lg)
                    if RC and v != "off":  # the replicas must not change a bit of the round
                        chk["vs_off_logits_bitexact"] = _eq(lg, ref["off"][0])
                        chk["vs_off_pack_equal"] = _eq(p1, ref["off"][1])
                        ok_all &= chk["vs_off_logits_bitexact"] and chk["vs_off_pack_equal"]
                    checks.append(chk)
                    fresh()
                    w = RP._wall(md, lambda: ttnn.execute_trace(md, r.tid, cq_id=0, blocking=False))
                    walls[v].append(w)
                    _log(f"MB_ARM k={k} s={s} {json.dumps(chk)} M {w:.4f}")
                dec.restore_states(snaps)
                med = {v: statistics.median(walls[v]) for v in arms}
                pkey = lambda v: (
                    (f"pred_rc{moe_rc.rc_R()}_k{k}_s{s}" if RC_ARMS[v][0] else f"pred_off_k{k}_s{s}")
                    if RC
                    else f"pred_{v}_k{k}_s{s}"
                )
                pred = {v: float(Z[pkey(v)].mean()) for v in arms}
                rs = res[f"k{k}_s{s}"] = dict(
                    n=r.n,
                    T=r.U * r.n,
                    bucket=str(r.cur_bucket),
                    walls=walls,
                    median=med,
                    saving_ms={v: round(med["off"] - med[v], 4) for v in variants},
                    pred_busiest=pred,
                    checks=checks,
                )
                _log(
                    f"MB_AB k={k} s={s} median {json.dumps({v: round(x, 4) for v, x in med.items()})} "
                    f"saving {rs['saving_ms']} pred_busiest {json.dumps({v: round(x, 3) for v, x in pred.items()})}"
                )
                json.dump(res, open(os.path.join(out_dir, "moebal_ab.json"), "w"), indent=1)
            routes[k].set(Z[f"off_k{k}_s0"])
            if RC:
                moe_rc.set_tables(md, on=True)
                if moe_rc.dispatch_mode() == "sparse":
                    moe_rc.set_dispatch(md, "rc")
    finally:
        _timed(f"{AGENT} round A/B B={RP.B}", end=True)
    _log("MB_DONE ok=" + str(ok_all))
    assert ok_all
