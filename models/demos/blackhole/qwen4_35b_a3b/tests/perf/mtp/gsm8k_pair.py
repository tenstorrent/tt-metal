# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the D-254 relative GSM8K gate of two arms of ``gsm8k_v2_loop.py`` dumps (OFF = the shipped default, ON = the candidate stack) + the OFF repeat.

    python gsm8k_pair.py --manifest m.json --off dirOFF --on dirON [--repeat dirOFF2 --repeat-ks 0-39] [--ks 0-119] [--json out.json]

Scoring = ``gsm8k_score.py`` (b6 / D-52: first solution up to the first stop, strict = the number after "answer is" / "####", flexible = strict else the last number; reference = the ``#### N`` of the test question).
Questions = the live lanes (``real``) of the batches dumped by BOTH arms (``--ks`` restricts / names the planned batches: both arms must hold all of them, else INCOMPLETE).

D-254 rule (fixed before any run; thresholds are not to be loosened):
  validity  both arms complete the same batches AND the OFF repeat is bit-equal to the OFF run on its batches (else VOID: rerun, no ruling).
  PASS      (a) acc_ON - acc_OFF >= -1.0 pt (point estimate) for strict AND flexible, (b) the lower end of the paired-bootstrap 95 % CI of acc_ON - acc_OFF > -3.0 pt for both,
            (c) no significant McNemar loss (not [exact p < 0.05 with OFF-only correct > ON-only correct]) for both.  A non-significant point-estimate miss still fails: investigate, never loosen.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gsm8k_score import extract, first_solution, loops, to_float, wilson  # noqa: E402

POINT_MIN, CI_MIN, P_LOSS, BOOT, SEED = -1.0, -3.0, 0.05, 10_000, 0


def mcnemar_p(b: int, c: int) -> float:
    """two-sided exact McNemar p from the discordant counts."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def load_arm(d: Path) -> dict[int, dict]:
    return {int(f.stem[1:]): json.loads(f.read_text()) for f in sorted(Path(d).glob("b[0-9]*.json"))}


def score(dumps: dict[int, dict], ks: list[int], decode, refs: dict[int, float]) -> dict[int, dict]:
    """{question index: record} over the live lanes of the batches ``ks``: strict / flex correct, extracted numbers, terminated, loop, generated ids, solution text."""
    out = {}
    for k in ks:
        d = dumps[k]
        for lane in range(d["real"]):
            q, ids = d["q"][lane], d["tokens"][lane]
            sol, term = first_solution(decode(ids))
            strict, flex = extract(sol)
            ref = refs[q]
            ok = lambda v: v is not None and abs(v - ref) < 1e-6  # noqa: E731
            out[q] = dict(
                strict=ok(strict),
                flex=ok(flex),
                sv=strict,
                fv=flex,
                term=term,
                loop=loops(ids),
                gen=ids,
                sol=sol,
                plen=d["plen"],
            )
    return out


def paired(off: dict, on: dict, key: str, boot: int = BOOT) -> dict:
    qs = sorted(off)
    n = len(qs)
    a = np.array([off[q][key] for q in qs], dtype=np.int8)
    b = np.array([on[q][key] for q in qs], dtype=np.int8)
    d = (b - a).astype(np.int64)  # +1 only ON, -1 only OFF
    idx = np.random.default_rng(SEED).integers(0, n, size=(boot, n))
    ci = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5])
    only_on, only_off = int((d == 1).sum()), int((d == -1).sum())
    k_off, k_on = int(a.sum()), int(b.sum())
    return dict(n=n, off=dict(correct=k_off, acc=round(100 * k_off / n, 2), wilson95=wilson(k_off, n)),
                on=dict(correct=k_on, acc=round(100 * k_on / n, 2), wilson95=wilson(k_on, n)),
                diff_pt=round(100 * (k_on - k_off) / n, 2), boot95_pt=[round(float(ci[0]), 2), round(float(ci[1]), 2)],
                both=int(((a == 1) & (b == 1)).sum()), only_on=only_on, only_off=only_off, none=int(((a == 0) & (b == 0)).sum()),
                mcnemar_p=round(mcnemar_p(only_on, only_off), 4))  # fmt: skip


def verdict(res: dict[str, dict]) -> dict:
    """PASS / FAIL per rule (a), (b), (c) for strict and flex (``res`` = {key: paired(...)})."""
    a = {k: r["diff_pt"] >= POINT_MIN for k, r in res.items()}
    b = {k: r["boot95_pt"][0] > CI_MIN for k, r in res.items()}
    c = {k: not (r["mcnemar_p"] < P_LOSS and r["only_off"] > r["only_on"]) for k, r in res.items()}
    return dict(a_point=a, b_ci=b, c_mcnemar=c, passed=all(a.values()) and all(b.values()) and all(c.values()))


def first_div(x: list[int], y: list[int]):
    return next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)


def arm_stats(recs: dict) -> dict:
    n = len(recs)
    return dict(n=n, never_terminate=sum(not r["term"] for r in recs.values()), loop=sum(r["loop"] for r in recs.values()),
                no_answer_marker=sum(r["sv"] is None for r in recs.values()))  # fmt: skip


def analyse(
    manifest: dict,
    off: dict,
    on: dict,
    repeat: dict | None,
    ks: list[int] | None,
    repeat_ks: list[int] | None,
    decode,
    refs,
) -> dict:
    planned = ks if ks is not None else sorted(set(off) | set(on))
    miss_off, miss_on = [k for k in planned if k not in off], [k for k in planned if k not in on]
    out = dict(planned_batches=len(planned), missing_off=miss_off, missing_on=miss_on)
    rep = None
    if repeat is not None:
        rks = repeat_ks if repeat_ks is not None else sorted(repeat)
        bad = [k for k in rks if k not in repeat or k not in off or repeat[k]["tokens"] != off[k]["tokens"]]
        rep = dict(batches=len(rks), unequal=bad, bit_equal=not bad and bool(rks))
    out["off_repeat"] = rep
    common = [k for k in planned if k in off and k in on]
    complete = not miss_off and not miss_on
    out["complete"] = complete
    if not common:
        out["status"] = "INCOMPLETE (no common batch)"
        return out
    so, sn = score(off, common, decode, refs), score(on, common, decode, refs)
    res = {k: paired(so, sn, k) for k in ("strict", "flex")}
    out.update(
        n=len(so),
        batches=len(common),
        strict=res["strict"],
        flex=res["flex"],
        verdict=verdict(res),
        off_stats=arm_stats(so),
        on_stats=arm_stats(sn),
    )
    div = {q: first_div(so[q]["gen"], sn[q]["gen"]) for q in so}
    dv = sorted(d for d in div.values() if d is not None)
    out["agreement"] = dict(same_generation=sum(d is None for d in div.values()), same_solution=sum(so[q]["sol"] == sn[q]["sol"] for q in so),
                            same_strict_answer=sum(so[q]["sv"] == sn[q]["sv"] for q in so), same_flex_answer=sum(so[q]["fv"] == sn[q]["fv"] for q in so),
                            first_divergence_median=dv[len(dv) // 2] if dv else None, diverge_within_16=sum(d is not None and d < 16 for d in div.values()))  # fmt: skip
    out["per_question"] = [
        dict(
            q=q,
            plen=so[q]["plen"],
            ref=refs[q],
            off=[so[q]["sv"], so[q]["fv"]],
            on=[sn[q]["sv"], sn[q]["fv"]],
            first_div=div[q],
        )
        for q in sorted(so)
    ]
    out["status"] = (
        "INCOMPLETE"
        if not complete
        else "VALID-PENDING-REPEAT"
        if rep is None
        else "VALID"
        if rep["bit_equal"]
        else "VOID (OFF repeat not bit-equal)"
    )
    out["final"] = (
        ("PASS" if out["verdict"]["passed"] else "FAIL")
        if out["status"] == "VALID"
        else "NO VERDICT (" + out["status"] + ")"
    )
    return out


def refs_and_decode():
    from gsm8k_batches import load_all_rows
    from tokenizers import Tokenizer  # noqa: F401  (through gsm8k_batches)

    rows, tk = load_all_rows()
    refs = {q: to_float(re.search(r"####\s*(.+)", r[1]).group(1)) for q, r in enumerate(rows)}
    return refs, lambda ids: tk.decode(ids, skip_special_tokens=False)


def render(o: dict) -> str:
    L = [
        f"planned batches {o['planned_batches']}; missing OFF {o['missing_off'][:8]}, missing ON {o['missing_on'][:8]}; OFF repeat: {o['off_repeat']}",
        f"STATUS: {o['status']}",
    ]
    if "strict" in o:
        L.append(
            f"questions n = {o['n']} (live lanes of {o['batches']} common batches); OFF stats {o['off_stats']}; ON stats {o['on_stats']}"
        )
        for k in ("strict", "flex"):
            r = o[k]
            L.append(f"  {k:6s} OFF {r['off']['acc']:.2f} % {r['off']['wilson95']}  ON {r['on']['acc']:.2f} % {r['on']['wilson95']}  diff {r['diff_pt']:+.2f} pt, paired bootstrap 95 % CI {r['boot95_pt']}, "
                     f"both {r['both']} only-ON {r['only_on']} only-OFF {r['only_off']} none {r['none']}, McNemar exact p {r['mcnemar_p']}")  # fmt: skip
        v = o["verdict"]
        L.append(
            f"  rule: (a) point >= {POINT_MIN} pt {v['a_point']}; (b) CI lower > {CI_MIN} pt {v['b_ci']}; (c) no significant McNemar loss {v['c_mcnemar']}"
        )
        L.append(f"  agreement: {o['agreement']}")
    L.append(f"FINAL: {o.get('final', 'NO VERDICT (' + o['status'] + ')')}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--repeat", default=None)
    ap.add_argument("--repeat-ks", default=None)
    ap.add_argument("--ks", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    from gsm8k_v2_loop import parse_ks

    manifest = json.loads(Path(a.manifest).read_text())
    refs, decode = refs_and_decode()
    o = analyse(manifest, load_arm(a.off), load_arm(a.on), load_arm(a.repeat) if a.repeat else None, parse_ks(a.ks) if a.ks else None,
                parse_ks(a.repeat_ks) if a.repeat_ks else None, decode, refs)  # fmt: skip
    print(render(o))
    if a.json:
        Path(a.json).write_text(json.dumps(o, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
