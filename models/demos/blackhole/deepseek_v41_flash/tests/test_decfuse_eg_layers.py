# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, eager: the residual streams of one verify block after every layer, decode fusions off vs on, to tell a bug in a fused path
from its rounding being amplified through the layers.

Built like tests/test_fusedec_round_prof.py (FD_* variables). Every runner is compiled with all arm flags on and then off before any trace exists.
Per runner, from the same restored state, the arms of DECFUSE_EGL_ARMS ('name:FLAG,FLAG=V;...', empty flag list = stock) run ``forward_verify``
eagerly with ``dbg_store`` on (streams of the first device of every mesh row after each Engram call and each layer) and their logits are
compared with the first arm. Arm names starting with 'mir' run the stock Engram gate plus the mirrored fused deviation, stock + (stock - fused):
a perturbation of the same size as the fused one with the opposite sign, done with stock programs; each such call also logs fused vs stock. With DECFUSE_EGL_TRACE='name;name', the verify
trace of each named arm is captured and replayed from the same state and its logits compared with that arm's eager logits. FD_REAL=1: the block
runs on a prefilled real context (FD_PROMPTS). With FD_ROUTES, arms named fr_* run every MoE layer on the same real routes and are compared
with the first fr_* arm. With DSV41_ROUTE_CAPTURE=1, every arm also logs the MoE calls whose routed expert set differs from its reference's.
Lines DECFUSE_EGL; FD_OUT/decfuse_eg_layers.json.
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from models.demos.blackhole.deepseek_v41_flash.tt import fused_engram_gate as FEG
from models.demos.blackhole.deepseek_v41_flash.tt import moe_block as _MB

ARMS = [
    (p.split(":")[0], [f for f in (p.split(":")[1] if ":" in p else "").split(",") if f])
    for p in os.environ.get(
        "DECFUSE_EGL_ARMS",
        "off:;eg:DSV41_FUSE_ENGRAM_GATE;mir:DSV41_FUSE_ENGRAM_GATE;off2:;eg2:DSV41_FUSE_ENGRAM_GATE",
    ).split(";")
    if p
]
TRACE = [a for a in os.environ.get("DECFUSE_EGL_TRACE", "off;eg").split(";") if a]
ALL_FLAGS = sorted({f.partition("=")[0] for _, fl in ARMS for f in fl})


def _log(m):
    print(m, flush=True)


def _set_flags(flags):
    for name in ALL_FLAGS:
        os.environ[name] = "0"
    for f in flags or ():
        name, _, val = f.partition("=")
        os.environ[name] = val or "1"


def _union():
    hi = {}
    for _, fl in ARMS:
        for f in fl:
            name, _, val = f.partition("=")
            hi[name] = max(hi.get(name, 0), int(val or "1"))
    return [f"{k}={v}" for k, v in hi.items()]


def _logits(lg):
    return [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(lg)]


def _cmp(a, b):
    """lists of tensors -> dict(max abs diff, ref absmax, PCC, bitexact, first row (token) whose max diff exceeds 1e-3 x ref absmax)."""
    fa, fb = torch.cat([x.reshape(-1) for x in a]).double(), torch.cat([x.reshape(-1) for x in b]).double()
    d = (fa - fb).abs()
    da, db = fa - fa.mean(), fb - fb.mean()
    pcc = float((da * db).sum() / (da.norm() * db.norm() + 1e-30))
    rows = None
    if a[0].dim() == 2:
        per_row = torch.stack([(x.double() - y.double()).abs().amax(dim=1) for x, y in zip(a, b)]).amax(dim=0)
        big = (per_row > 1e-3 * float(fb.abs().max())).nonzero()
        rows = int(big[0]) if len(big) else None
    return dict(
        maxdiff=float(d.max()),
        absmax=float(fb.abs().max()),
        pcc=round(pcc, 7),
        bitexact=bool(torch.equal(fa, fb)),
        nonfinite=int((~torch.isfinite(fa)).sum()),
        first_row=rows,
    )


def _real_block(gen, runner):
    """FD_REAL=1: prefill of the FD_PROMPTS prompts and the drafter seeded from its taps (as in test_fusedec_round_prof.py), so the block runs on a real
    context; the traces made on the way are released (nothing replays them, and the compile passes below allocate after them). -> (X, base).
    """
    from models.common.sampling import SamplingParams
    from models.tt_transformers.demo.simple_text_demo import load_inputs
    from models.tt_transformers.tt.common import preprocess_inputs_prefill

    args, B = gen.fd_args, RP.B
    # load_inputs makes its context cache dir under the working directory (the model tree is mounted read-only)
    cwd = os.getcwd()
    os.makedirs("/tmp/decfuse_real", exist_ok=True)
    os.chdir("/tmp/decfuse_real")
    try:
        prompts, _ = load_inputs(RP.PROMPTS, B, instruct=True)
    finally:
        os.chdir(cwd)
    toks, _, pos, _ = preprocess_inputs_prefill(
        prompts[:B], args.tokenizer, [args], instruct=True, max_generated_tokens=64, max_prefill_len=RP.MAX_CTX
    )
    toks = torch.stack(toks).view(B, -1)
    kw = dict(
        prompt_lens=pos, sampling_params=SamplingParams(temperature=0, top_k=1, top_p=1.0), enable_trace=True, chunk=512
    )
    gen.prefill_forward_text(toks, **kw)
    first, _ = gen.prefill_forward_text(toks, **kw)
    X, base = runner.seed(toks, torch.as_tensor(pos).long(), first.view(-1))
    ttnn.synchronize_device(runner.md)
    runner.free_other_traces()
    gen.spec.release()
    _log(f"DECFUSE_EGL real context: prompt lens {[int(p) for p in pos]} block {X.tolist()} base {base.tolist()}")
    return X, base


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(5400)
@torch.no_grad()
def test_decfuse_eg_layers(mesh_device):
    md = mesh_device
    os.makedirs(RP.OUT, exist_ok=True)
    gen, runner, X, base = RP._setup(md, None)
    runners = dict(gen.spec.runners) if hasattr(gen.spec, "runners") else {runner.k: runner}
    if RP.REAL:
        X, base = _real_block(gen, runner)
    held, moes = [], []  # moes: (moe, router forward, forced-routes forward)
    if (
        RP.ROUTES
    ):  # arms named fr*: every MoE layer takes the same real routes, so what is left of the drift is not a routing flip
        R = RP._load_routes(RP.ROUTES)
        for k in sorted(runners):
            r = runners[k]
            nat = [(layer.moe, layer.moe.forward) for _, layer, _ in r.dec.layers]
            held.append(RP._inject_routes(md, r.dec, R, r.U, r.n, int(os.environ.get("FD_ROUTE_SEED", "7"))))
            moes += [(m, f, m.forward) for m, f in nat]

    def routing(forced):
        assert moes or not forced, "fr* arms need FD_ROUTES"
        for m, nat, frc in moes:
            m.forward = frc if forced else nat

    routing(False)
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    _set_flags(_union())
    for r in runners.values():
        r.prepare(Xw[:, : r.n], base)
    _set_flags(None)
    for r in runners.values():
        r.prepare(Xw[:, : r.n], base)
    _log(f"DECFUSE_EGL compiled: runners {sorted(runners)} arms {ARMS} union {_union()}")

    orig = FEG.gate

    calls = []

    def mirror(eng, x, kv):
        f = orig(eng, x, kv)
        if f is None:
            return None
        s = eng._gate_matmul(x, kv)
        ttnn.synchronize_device(md)
        c = _cmp(
            [ttnn.to_torch(d) for d in ttnn.get_device_tensors(f)],
            [ttnn.to_torch(d) for d in ttnn.get_device_tensors(s)],
        )
        calls.append(dict(T=int(x.shape[0]), fused_vs_stock=c))
        _log(f"DECFUSE_EGL call T={int(x.shape[0])} fused vs stock {json.dumps(c)}")
        return ttnn.subtract(ttnn.multiply(s, 2.0), f)

    res = {}
    for k in sorted(runners):
        r = runners[k]
        dec, Xr = r.dec, Xw[:, : r.n]
        P = r.bucket_for(int(base.max()) + r.n + 1)
        r.set_bucket(P)

        def fresh():
            dec.restore_states(r.snaps)
            dec.set_force(r.n - 1)
            r._feed(Xr, base)

        out, routes = {}, {}
        for name, flags in ARMS:
            _set_flags(flags)
            FEG.gate = mirror if name.removeprefix("fr_").startswith("mir") else orig
            routing(name.startswith("fr"))
            try:
                fresh()
                dec.dbg_store = []
                if _MB.ROUTE_LOG is not None:
                    _MB.ROUTE_LOG.clear()
                    _MB.ROUTE_ON[0] = True
                lg = dec.forward_verify()
                ttnn.synchronize_device(md)
                out[name] = (list(dec.dbg_store), _logits(lg))
                routes[name] = list(_MB.ROUTE_LOG or [])
            finally:
                _MB.ROUTE_ON[0] = False
                dec.dbg_store = None
                FEG.gate = orig
                routing(False)
                _set_flags(None)
        dec.restore_states(r.snaps)
        refs = {}  # the first arm of each routing kind (router / forced) is the reference of that kind
        for name, _ in ARMS:
            refs.setdefault(name.startswith("fr"), name)
        rk = res[f"k{k}"] = dict(n=r.n, T=r.U * r.n, bucket=str(P), arms={}, mirror_calls=list(calls))
        calls.clear()
        for name, _ in ARMS:
            ref_name = refs[name.startswith("fr")]
            if name == ref_name:
                continue
            ref_st, ref_lg = out[ref_name]
            st, lg = out[name]
            assert [t for t, _ in st] == [t for t, _ in ref_st], f"arm {name}: tags differ"
            layers = [(tag, _cmp(v, rv)) for (tag, v), (_, rv) in zip(st, ref_st)]
            lc = _cmp(lg, ref_lg)
            # MoE layers whose routed expert set differs from the reference arm's, with the number of token rows that differ
            flips = [
                (i, int(sum(set(a[j].tolist()) != set(b[j].tolist()) for j in range(a.shape[0]))))
                for i, (a, b) in enumerate(zip(routes[name], routes[ref_name]))
            ]
            flips = [(i, n) for i, n in flips if n]
            rk["arms"][name] = dict(ref=ref_name, layers=layers, logits=lc, route_flips=flips)
            _log(f"DECFUSE_EGL k={k} arm={name} vs {ref_name} routed-expert changes (MoE call, rows): {flips}")
            for tag, c in layers:
                _log(f"DECFUSE_EGL k={k} arm={name} vs {ref_name} {tag:10s} {json.dumps(c)}")
            _log(f"DECFUSE_EGL k={k} arm={name} vs {ref_name} logits {json.dumps(lc)}")
        # ---- the same verify block traced (capture runs its own eager warm-up step first), replayed from the restored state
        for name in TRACE:
            flags = dict(ARMS)[name]
            _set_flags(flags)
            routing(name.startswith("fr"))
            try:
                r.capture_trace()
            finally:
                _set_flags(None)
            r._use(base)
            fresh()
            ttnn.execute_trace(md, r.tid_a, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            lt = _logits(r.cur_logits)
            r.release()
            routing(False)
            dec.restore_states(r.snaps)
            r.set_bucket(P)
            ref_name = refs[name.startswith("fr")]
            c_eager, c_ref = _cmp(lt, out[name][1]), _cmp(lt, out[ref_name][1])
            rk.setdefault("trace", {})[name] = dict(vs_eager=c_eager, vs_ref=c_ref)
            _log(
                f"DECFUSE_EGL k={k} trace {name} vs eager {name} {json.dumps(c_eager)} | vs eager {ref_name} {json.dumps(c_ref)}"
            )
        json.dump(res, open(os.path.join(RP.OUT, "decfuse_eg_layers.json"), "w"), indent=1)
    _log("DECFUSE_EGL_DONE")
