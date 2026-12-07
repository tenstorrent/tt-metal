# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-QSA in-situ gate (B6-FUSION D-81): ONE chip slice of the real 40-layer model, a QSA lever off vs on, in ONE session, the replay-only gain per config.

Configs, in the report order (MTP first, plain B=4 last): ``mtp4`` = MTP B=4 (8 lanes over the two pairs, 4 per chip), ``mtp8`` (16 lanes), ``mtp16`` (32), ``plain4``
(plain B=4: 2 users per chip), ``plain8``... ``--configs mtp4,mtp8,mtp16,plain4`` is the default.  Per config the slice is built (eager, once per run) and
traced; flags interleave (off, on, off, on, ...: ``--repeat``) so a drift of the box shows up between repeats.  MTP: ``MtpV2Model`` round replay-only
(``round_us``, the stage traces back to back; the commit trace is reported separately); plain: ``Qwen4Model.replay_only_us``.  One JSON line per run, one verdict
per config and one ``gain`` per config in the format of hcdense's absorb_insitu.py (saved_us, programs_removed, product_us, ratio) plus ``programs_before`` /
``programs_after`` per QSA layer and per step, ``est_us`` / ``ratio_vs_est`` (the merge gate: >= 0.5 of the estimate) and the tokens (K-split is NOT bit-identical to K = 1:
the verdict reports the token agreement and finiteness; the flag-OFF runs must be bit-identical to each other: ``sha_off`` equal across repeats and to a
later run on another commit proves that plain tokens did not move).

    chips.sh run b2-qsa -- timeout -s TERM 1500 python ksplit_insitu.py --out X.jsonl                        (K-split: QWEN4_QSA_KSPLIT)
    chips.sh run b2-qsa -- timeout -s TERM 1500 python ksplit_insitu.py --lever QWEN4_QSA_TAILFUSE --removed-per-layer 1 --removed-kernel-us-per-layer 13.7   ((c): est = 13.7 + 1.5 = 15.2 us per QSA layer)
    chips.sh run b2-qsa -- timeout -s TERM 2400 python ksplit_insitu.py --lever QWEN4_QSA_LIVE_LANES --configs mtp2,mtp4,mtp8 --pos0 0,2100,8100 --est-by-config mtp2=12.2,mtp4=10.5,mtp8=7.0   (stage C: LIVE_LANES alone; est = the E2 score fit, [E]; ONE device process, all cells inside)
Lone smoke: ``--layers 4 --configs mtp4 --repeat 1 --steps 4`` (one QSA layer; programs_removed / est scale with the QSA layers of the slice)."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def _mtp_module():
    path = Path(__file__).resolve().parents[1] / "mtp" / "run_mtp_v2.py"
    spec = importlib.util.spec_from_file_location("run_mtp_v2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_cfg(name: str):
    """``mtp4`` / ``plain4``; ``mtp4k16`` = the same with ``QWEN4_QSA_KSPLIT_K=16`` for the cell (a K sweep inside one device process); returns (kind, live, k or 0)."""
    kind = "mtp" if name.startswith("mtp") else "plain"
    live, _, k = name[len(kind) :].partition("k")
    return kind, int(live), int(k or 0)


def lanes_per_chip(kind: str, live: int) -> int:
    return (
        live if kind == "mtp" else min(live, 16)
    )  # MTP (lanes mode, balanced): B / 2 users per pair x 2 rows = B; plain slice (``mtp_pair_users`` default B: pair 0 takes ALL live users, the census B=4 is 4 users on the chip)


def check_dummy_rows(m, where):
    """Audit 2 F2-2: the all-zero dummy row (user 0, ctx - 1) of every QSA layer's pool (trunk + the MTP layer) is still zero (one small readback per layer)."""
    layers = [*m.layers, *([m.draft.layer] if getattr(m, "draft", None) is not None else [])]
    n = 0
    for layer in layers:
        if getattr(layer, "kind", None) == "qsa":
            layer.mix.chain.check_dummy_row(where)
            n += 1
    return n


def run_mtp(mesh, a, live, mtp):
    ns = SimpleNamespace(
        context=a.context, live=live, pair_users=0, layer_ids=None, layers=a.layers, root=a.root, chip=a.chip,
        seed=a.seed, prompt_len=a.prompt_len, new_tokens=a.steps,
    )  # fmt: skip
    m = mtp.build(mesh, ns, lanes=True, use_trace=True)
    if (
        a.pos0
    ):  # deep context without a long prefill: every position the round / commit see is shifted by pos0 (the pool holds zeros there: timing only; the QSA selection is the full top-k)
        rnd0, com0 = m.round, m.commit
        m.round = lambda x, d, pos: rnd0(x, d, pos + a.pos0)
        m.commit = lambda pos, acc: com0(pos + a.pos0, acc)
    prompts = mtp.batch_prompts(ns, "random")
    check_dummy_rows(m, "at start")
    res = m.generate_mtp(prompts, a.steps)  # eager prefill; first round of each variant = eager + capture
    rnd, com = m.round_us(reps=a.reps, windows=a.windows)
    check_dummy_rows(m, "at end")
    toks = [list(map(int, t)) for t in res.tokens]
    finite = bool(torch.isfinite(ttnn.to_torch(m.R_head).float()).all())
    m.close()
    return dict(us=rnd, commit_us=com, tokens=toks, finite=finite)


def run_plain(mesh, a, live):
    m = M.Qwen4Model(
        mesh, CFG, a.root, chip=a.chip, layer_ids=list(range(a.layers)),
        options=M.ModelOptions(split_trace=True, warm_calls=1, use_trace=True, context=a.context),
    )  # fmt: skip
    toks = torch.randint(0, CFG.vocab_size, (32, 40), generator=torch.Generator().manual_seed(a.seed))
    toks[live:] = 0
    m.reset_state()
    check_dummy_rows(m, "at start")
    outs, pos = [], 0
    P0 = a.pos0  # deep context: positions shifted by pos0 (pool zeros, timing only)
    while pos < a.steps:
        r = m.step(toks[:, pos], P0 + pos)
        outs.append((r.tokens.clone(), ttnn.to_torch(m._cand).float().reshape(32, -1).clone()))
        pos += 1
    while True:  # the variants of the last position are captured on their second visit
        try:
            rep = m.replay_only_us(P0 + pos - 1)
            break
        except KeyError:
            if pos >= 40:
                raise
            r = m.step(toks[:, pos], P0 + pos)
            outs.append((r.tokens.clone(), ttnn.to_torch(m._cand).float().reshape(32, -1).clone()))
            pos += 1
    finite = all(bool(torch.isfinite(c).all()) for _, c in outs)
    check_dummy_rows(m, "at end")
    m.close()
    return dict(us=rep["median_us"], commit_us=None, tokens=[t[:live].tolist() for t, _ in outs], finite=finite)


def sha(tokens) -> str:
    return hashlib.sha1(json.dumps(tokens).encode()).hexdigest()[:16]


def agree(x, y) -> float:
    flat = lambda t: [v for row in t for v in (row if isinstance(row, list) else [row])]  # noqa: E731
    fx, fy = flat(x), flat(y)
    n = min(len(fx), len(fy))
    return round(sum(p == q for p, q in zip(fx[:n], fy[:n])) / max(1, n), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--layers", type=int, default=CFG.num_hidden_layers)
    ap.add_argument("--configs", default="mtp4,mtp8,mtp16,plain4", help="report order: MTP first, plain B=4 last")
    ap.add_argument("--steps", type=int, default=24, help="MTP: new tokens per user; plain: decode steps")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument(
        "--pos0",
        default="2100",
        help="start position, or a comma list run in ONE device process (stage C: --pos0 0,2100,8100 = shallow / 2K / 8K; the census runs at pos 23: the sparse_sdpa is 17.9 us there; the K-split gate needs >= 2100, the full top-k; 0 = the no-regression run at the census context)",
    )
    ap.add_argument(
        "--est-by-config",
        default=None,
        help="per-config estimate per QSA layer in us, e.g. mtp2=12.2,mtp4=10.5,mtp8=7.0 (LIVE_LANES alone, D-85 [E]); overrides --est-us-per-layer for the named configs",
    )
    ap.add_argument(
        "--no-live-lanes",
        action="store_true",
        help="do not set QWEN4_QSA_LIVE_LANES=1 for both flag states (default: ON, so the K-split is measured against the shrunk K = 1 chain, not against the 16-lane chain)",
    )
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--lever", default=ksp.ENV, help="the env flag toggled (0 / 1)")
    ap.add_argument(
        "--removed-per-layer", type=int, default=0, help="programs the lever removes per QSA layer (K-split 0, (c) 1)"
    )
    ap.add_argument(
        "--removed-kernel-us-per-layer",
        type=float,
        default=None,
        help="D-85: kernel us of the removed programs per QSA layer (a merged concurrent program hides the SMALLER kernel: (c) = 13.7); with --removed-per-layer / --added-kernel-us-per-layer the estimate is removed_kernel + 1.5 x removed - added",
    )
    ap.add_argument("--added-kernel-us-per-layer", type=float, default=0.0)
    ap.add_argument(
        "--est-us-per-layer",
        type=float,
        default=None,
        help="estimate per QSA layer (default: the K-split table by lanes per chip)",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.no_live_lanes:
        os.environ[
            "QWEN4_QSA_LIVE_LANES"
        ] = "1"  # QsaShard.chain_users: pool / lanes = the live ones in BOTH flag states (isolates the K-split from the lane shrink)
    fo = open(a.out, "a") if a.out else None

    def emit(**r):
        s = json.dumps(r, default=str)
        print(s, flush=True)
        if fo:
            fo.write(s + "\n")
            fo.flush()

    torch.set_num_threads(1)
    mtp = _mtp_module() if any(c.startswith("mtp") for c in a.configs.split(",")) else None
    qsa_layers = sum(CFG.layer_types[i] != "linear_attention" for i in range(a.layers))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=512 << 20)
    ok = True
    est_cfg = dict(kv.split("=") for kv in a.est_by_config.split(",")) if a.est_by_config else {}
    pos_list = [int(x) for x in str(a.pos0).split(",")]
    try:
        # ONE device process for every cell (D-190): all positions x configs x flags inside the one open mesh
        for pos0 in pos_list:
            a.pos0 = pos0
            for name in a.configs.split(","):
                kind, live, kk = parse_cfg(name)
                saved_k = os.environ.get(ksp.ENV_K)
                if kk:
                    os.environ[ksp.ENV_K] = str(kk)
                lanes = lanes_per_chip(kind, live)
                rpu = 2 if kind == "mtp" else 1
                res, us = {}, {"0": [], "1": []}
                for flag in [f for _ in range(a.repeat) for f in ("0", "1")]:
                    saved = os.environ.get(a.lever)
                    os.environ[a.lever] = flag
                    os.environ["QWEN4_B"] = str(live)
                    t0 = time.time()
                    try:
                        r = run_mtp(mesh, a, live, mtp) if kind == "mtp" else run_plain(mesh, a, live)
                    finally:
                        os.environ.pop(a.lever, None) if saved is None else os.environ.__setitem__(a.lever, saved)
                        gc.collect()
                    res.setdefault(flag, []).append(r)
                    us[flag].append(r["us"])
                    emit(ev="run", config=name, lanes_per_chip=lanes, pos0=a.pos0, lever=a.lever, flag=flag, layers=a.layers, qsa_layers=qsa_layers,
                         k=ksp.pick_k(lanes), replay_us=round(r["us"], 1), commit_us=r["commit_us"], finite=r["finite"],
                         secs=round(time.time() - t0, 1), sha=sha(r["tokens"]))  # fmt: skip
                off, on = res["0"], res["1"]
                good = (
                    all(r["finite"] for rs in res.values() for r in rs) and len({sha(r["tokens"]) for r in off}) == 1
                )  # flag OFF is deterministic
                ok &= good
                emit(ev="verdict", config=name, pos0=pos0, ok=good, timing_only=1, sha_off=sha(off[0]["tokens"]), off_repeat_equal=len({sha(r["tokens"]) for r in off}) == 1,
                     token_agreement_on_vs_off=agree(off[0]["tokens"], on[0]["tokens"]), finite=all(r["finite"] for rs in res.values() for r in rs))  # fmt: skip
                if a.removed_kernel_us_per_layer is not None:  # D-85 rule
                    est_layer = ksp.expected_saved_us(
                        a.removed_kernel_us_per_layer, a.removed_per_layer, a.added_kernel_us_per_layer
                    )
                elif name in est_cfg:
                    est_layer = float(est_cfg[name])
                else:
                    est_layer = (
                        a.est_us_per_layer if a.est_us_per_layer is not None else ksp.EST_US_PER_LAYER.get(lanes, 0.0)
                    )
                before = ksp.programs_per_layer(rpu, lanes // rpu)
                removed_layer = a.removed_per_layer
                emit(ev="gain", config=name, pos0=pos0, lever=a.lever, lanes_per_chip=lanes, k=ksp.pick_k(lanes), qsa_layers=qsa_layers,
                     programs_per_layer_before=before, programs_per_layer_after=before - removed_layer,
                     programs_step_before=before * qsa_layers, programs_step_after=(before - removed_layer) * qsa_layers,
                     **ksp.gain_event(us["0"], us["1"], removed_layer * qsa_layers, est_us=round(est_layer * qsa_layers, 1) or None))  # fmt: skip
                if kk:
                    os.environ.pop(ksp.ENV_K, None) if saved_k is None else os.environ.__setitem__(ksp.ENV_K, saved_k)
    finally:
        ttnn.close_mesh_device(mesh)
    emit(ev="done", ok=ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
