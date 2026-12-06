# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B7 H5b chip check (~20 min for B = 4 and B = 8, all four chips, 40 layers): traced forced prompt rounds == eager forced prompt rounds, plus the second-call acceptance sizing.

``MtpV2Model`` on the real 1x4 ring (``run_mtp_ring.make_builder``, traced), real P1 prompts (5-shot GSM8K, ``b7_batches``: the first FULL equal-length batch of an EVEN and of an ODD
prompt length, every lane a real prompt).  One process = one B; calls on ONE model, in this order (``prefill=`` of ``generate_mtp``):

  c1  even  eager          first call of the model: the legacy override prompt rounds run truly eager -> the REFERENCE tokens and acceptance
  c2  even  eager          second call: the legacy prefill REPLAYS the captured stage-B trace and ignores the override (B7_PLAN H5b item 9) -> the SIZING of the effect
  c3  even  forced_traced  must equal c1: emitted tokens bit-identical in every lane AND the per-round accept flags / positions identical (even tail = eager bypass path)
  c4  odd   eager_bypass   true-eager reference for an odd prompt (the model is traced: a plain eager call would replay)
  c5  odd   forced_traced  must equal c4 (odd tail = a normal forced-reject round)

Verdict ``ok`` = tokens equal in c1 / c2 / c3 (G1': emitted tokens never depend on the draft) and accept flags equal c1 == c3 and c4 == c5.  The sizing is reported, not gated:
``acceptance(c1) - acceptance(c2)`` (>= 0 expected) = how much a second call on a traced model understates acceptance.  Exit 0 = ok, 11 = a clean verdict failure (window convention), anything
else = a throw (keep the claim).  Timings are [wall] (prefill_s of c1 / c3 = eager vs traced prompt feed).

    chips.sh run b6-prefill -- python run_h5b_check.py --live 4 --layers 40
    chips.sh run b6-prefill -- python run_h5b_check.py --live 8 --layers 40
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "prefill"))


def emit(**kw):
    print(json.dumps(kw, default=str), flush=True)


def acc_matrix(rounds):
    return [[bool(x) for x in r["acc"]] for r in rounds]


def compare(ref, got):
    """c-vs-c verdict of two ``V2Result``: tokens, accept flags, positions (pure host, CPU-tested)."""
    return dict(
        tokens_equal=ref.tokens == got.tokens,
        acc_equal=acc_matrix(ref.rounds) == acc_matrix(got.rounds),
        pos_equal=[list(map(int, r["pos"])) for r in ref.rounds] == [list(map(int, r["pos"])) for r in got.rounds],
        rounds=(len(ref.rounds), len(got.rounds)),
    )


def acceptance(res):
    flat = [x for r in acc_matrix(res.rounds) for x in r]
    return sum(flat) / max(1, len(flat))


def verdict(c):
    """``c`` = {name: V2Result}: the gate of the module docstring."""
    v = dict(
        c1_c2=compare(c["c1"], c["c2"]),
        c1_c3=compare(c["c1"], c["c3"]),
        c4_c5=compare(c["c4"], c["c5"]),
        acceptance={k: round(acceptance(r), 4) for k, r in c.items()},
    )
    v["acceptance_gap_c1_minus_c2"] = round(v["acceptance"]["c1"] - v["acceptance"]["c2"], 4)
    v["ok"] = v["c1_c2"]["tokens_equal"] and all(
        v[k]["tokens_equal"] and v[k]["acc_equal"] and v[k]["pos_equal"] for k in ("c1_c3", "c4_c5")
    )
    return v


def pick_prompts(B, k=5):
    """The first FULL equal-length batch of an even and of an odd P1 prompt length: {name: [B prompts]}, {name: length}."""
    import b7_batches as bb

    _, _, toks = bb.load_p1(k)
    full = [b for b in bb.equal_length_batches([len(t) for t in toks], B) if b["real"] == B]
    pick = {par: next(b for b in full if b["plen"] % 2 == par) for par in (0, 1)}
    return {"even": [toks[q] for q in pick[0]["q"]], "odd": [toks[q] for q in pick[1]["q"]]}, {
        "even": pick[0]["plen"],
        "odd": pick[1]["plen"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--layer-ids", default=None)
    ap.add_argument("--live", type=int, default=4, choices=[4, 8])
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--ple-mode", choices=["pread", "mmap"], default="pread")
    ap.add_argument("--no-ple-warm", dest="ple_warm", action="store_false")
    ap.add_argument("--dead-rows", choices=["off", "ple", "moe"], default=None)
    ap.add_argument("--trace-mb", type=int, default=1024)
    ap.add_argument("--l1-small", type=int, default=4096)
    ap.add_argument("--fewshot", type=int, default=5)
    ap.add_argument(
        "--skip-sizing", action="store_true", help="skip c2 (the second legacy call, ~96 s eager prompt feed)"
    )
    a = ap.parse_args()

    import run_mtp_ring as R  # noqa: E402  (imports run_mtp_v2: SIGTERM -> exit 143)
    import torch  # noqa: E402

    a.root, a.trace, a.mutate, a.chip, a.pair_users = R.H.ROOT, True, "none", 0, 0
    torch.set_num_threads(1)
    prompts, plen = pick_prompts(a.live, a.fewshot)
    emit(
        ev="h5b_args",
        live=a.live,
        layers=a.layers,
        new_tokens=a.new_tokens,
        plen=plen,
        env={k: v for k, v in os.environ.items() if k.startswith("QWEN4_")},
    )
    mesh = R.open_ring(a)
    rc = 1
    try:
        m = R.make_builder(mesh, a, use_trace=True)(True)
        got = {}

        def call(name, which, prefill):
            t0 = time.perf_counter()
            res = m.generate_mtp(prompts[which], a.new_tokens, prefill=prefill)
            got[name] = res
            emit(
                ev="h5b_call", name=name, prompts=which, plen=plen[which], prefill=prefill, wall_s=round(time.perf_counter() - t0, 2),
                prefill_s=round(res.prefill_s, 2), rounds_s=round(res.rounds_s, 2), rounds=len(res.rounds), acceptance=round(acceptance(res), 4),
                traces=len(m._traces), commit_traced=m._cm is not None, stats=dict(m.stats), tokens0=res.tokens[0][:8],
            )  # fmt: skip

        call("c1", "even", "eager")
        if a.skip_sizing:
            got["c2"] = got["c1"]  # no sizing: c1_c2 trivially equal, the gap reads 0
        else:
            call("c2", "even", "eager")
        call("c3", "even", "forced_traced")
        call("c4", "odd", "eager_bypass")
        call("c5", "odd", "forced_traced")
        v = verdict(got)
        v["sizing_skipped"] = a.skip_sizing
        emit(ev="h5b_verdict", live=a.live, **v)
        rc = 0 if v["ok"] else 11
        m.close()
    finally:
        R.close_ring(mesh)
    sys.exit(rc)


if __name__ == "__main__":
    main()
