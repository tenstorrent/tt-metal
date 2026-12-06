# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the PRE-REGISTERED decision rule of the long-prompt (5-shot GSM8K) gate, applied mechanically (rule text: b6/integ/LONG_GATE.md, frozen before the window).

    python long_gate_verdict.py [--dir b6/integ]        # after `window4.sh all5` (+ gsm8k_compare.py runs, done by all5): prints the table, writes LONG_GATE_VERDICT.json

Inputs: ``<dir>/<label>.jsonl`` (last run of each), ``<dir>/gsm_pf/<own>_vs_<base>.json`` (gsm8k_compare.py), labels gsm5_ctrl / gsm5_pf / gsm5_pf_uni / gsm5_floor / gsm5_div /
users_ring_n704 / users_ring_n704_uni.  ``decide`` is pure (unit-tested): thresholds are constants, never arguments.
"""

import argparse
import json
from pathlib import Path

M, ALPHA, BIG_GAP, MAX_BIG, AGREE_SLACK, N = 5, 0.05, 2.0, 11, 10, 96
CTRL, STOCK, UNI, FLOOR = "gsm5_ctrl", "gsm5_pf", "gsm5_pf_uni", "gsm5_floor"


def acc_ok(c):
    """A / D: ``c`` = gsm8k_compare summary (own = the variant, base = its reference): point estimates within M questions, no significant loss."""
    out = []
    for k in ("strict", "flex"):
        d = c[f"paired_{k}"]
        out.append(c[f"own_{k}"]["correct"] >= c[f"base_{k}"]["correct"] - M)
        out.append(not (d["mcnemar_p"] < ALPHA and d["only_base"] > d["only_own"]))
    return all(out)


def acc_detail(c):
    return " ".join(
        f"{k}={c[f'own_{k}']['correct']}/{c[f'base_{k}']['correct']}(p={c[f'paired_{k}']['mcnemar_p']},{c[f'paired_{k}']['only_own']}/{c[f'paired_{k}']['only_base']})"
        for k in ("strict", "flex")
    )


def hist(gaps):
    b = dict(near_tie=0, g0_25_1=0, g1_2=0, gt2=0)
    for g in gaps:
        b["near_tie" if g <= 0.25 else "g0_25_1" if g <= 1 else "g1_2" if g <= BIG_GAP else "gt2"] += 1
    s = sorted(gaps)
    return dict(b, n=len(gaps), median=s[len(s) // 2] if s else None, max=s[-1] if s else None)


def decide(d):
    """d = dict(run={label: dict(ok, errors, fallbacks, policy=[(mode, p)], batch_p=[p], fewshot=dict|None)}, cmp={label: gsm8k_compare summary vs the control},
    uni_vs_stock=summary|None, gaps={label: [oracle gaps]}, pre={stock: bool|None, unified: bool|None}) -> dict(checks=[(name, ok|None, detail)], stock, unified, valid).
    """
    chk = []

    def add(name, ok, detail=""):
        chk.append((name, ok, detail))

    run, cmp_, gaps = d["run"], d["cmp"], d["gaps"]
    for lb in [CTRL, STOCK, UNI, "gsm5_div"] + ([FLOOR] if FLOOR in run else []):
        r = run.get(lb)
        add(f"G0 {lb} ran clean", bool(r) and r["ok"] is True and not r["errors"] and not r["fallbacks"])
    fs = (run.get(CTRL) or {}).get("fewshot")
    add("G0 fewshot k=5, plen_min>=128", bool(fs) and fs["k"] == 5 and fs["plen_min"] >= 128, str(fs))
    for lb in (STOCK, UNI):
        r = run.get(lb) or {}
        pol = r.get("policy") or []
        add(
            f"G0 {lb} sp4 p>=128 in 3 batches", len(pol) == 3 and all(m == "sp4" and p >= 128 for m, p in pol), str(pol)
        )
    add(
        "G0 control p=0 in 3 batches",
        (run.get(CTRL) or {}).get("batch_p") == [0, 0, 0],
        str((run.get(CTRL) or {}).get("batch_p")),
    )
    for lb in (STOCK, UNI) + ((FLOOR,) if FLOOR in cmp_ else ()):
        add(f"G0 {lb} vs control n=96", lb in cmp_ and cmp_[lb]["n"] == N)
    valid = all(ok for n, ok, _ in chk if n.startswith("G0"))
    per = {}
    for lb, name, pre in ((STOCK, "stock", "stock"), (UNI, "unified", "unified")):
        c = cmp_.get(lb)
        a = bool(c) and acc_ok(c)
        add(f"A {name} accuracy vs control", a, acc_detail(c) if c else "missing")
        h = hist(gaps.get(lb, []))
        add(f"B {name} gap>{BIG_GAP} count <= {MAX_BIG}", "gsm5_div" in run and h["gt2"] <= MAX_BIG, json.dumps(h))
        if FLOOR in cmp_ and c:
            fa, va = cmp_[FLOOR]["same_answer"]["flex"], c["same_answer"]["flex"]
            add(f"C {name} agreement vs floor", va >= fa - AGREE_SLACK, f"same_answer_flex {va} vs floor {fa}")
        else:
            add(f"C {name} agreement vs floor", None, "not evaluated (no floor)")
        add(f"P {name} n=704 pre-check", d["pre"].get(pre) is True)
        per[name] = all(
            ok is not False for n, ok, _ in chk if n.split()[1] == name and n[0] in "ABCP"
        )  # C None = not evaluated
    stock = valid and per["stock"]
    dv = d.get("uni_vs_stock")
    add("D unified vs stock (paired)", bool(dv) and acc_ok(dv), acc_detail(dv) if dv else "missing")
    unified = stock and valid and per["unified"] and bool(dv) and acc_ok(dv)
    return dict(checks=chk, valid=valid, stock=stock, unified=unified)


def _last_run(path):
    ev = [json.loads(line) for line in open(path)] if path.exists() else []
    return ev[max([i for i, e in enumerate(ev) if e.get("ev") == "args"] or [0]) :]


def _run_info(ev):
    by = {}
    for e in ev:
        by.setdefault(e.get("ev"), []).append(e)
    v = by.get("verdict")
    return dict(
        ok=v[-1]["ok"] if v else None,
        errors=len(by.get("error", [])),
        fallbacks=len(by.get("fallback", [])) + sum(bool(e.get("fell_back")) for e in by.get("batch", [])),
        policy=[(e["mode"], e["p"] or e["p_wanted"]) for e in by.get("prefill_policy", [])],
        batch_p=[e["p"] for e in by.get("batch", [])],
        fewshot=by["fewshot"][0] if by.get("fewshot") else None,
    )


def load_inputs(O):
    O = Path(O)
    jl = lambda lb: _last_run(O / f"{lb}.jsonl")  # noqa: E731
    cm = lambda own, base: (  # noqa: E731
        json.loads(f.read_text())["summary"] if (f := O / "gsm_pf" / f"{own}_vs_{base}.json").exists() else None
    )
    labels = [CTRL, STOCK, UNI, FLOOR, "gsm5_div"]
    run = {lb: _run_info(jl(lb)) for lb in labels if (O / f"{lb}.jsonl").exists()}
    gaps = {}
    for e in jl("gsm5_div"):
        if e.get("ev") == "div":
            gaps.setdefault(e["own"], []).append(e["oracle_gap"])

    def pre(lb):
        return _run_info(jl(lb))["ok"] if (O / f"{lb}.jsonl").exists() else None

    return dict(
        run=run,
        cmp={lb: c for lb in (STOCK, UNI, FLOOR) if (c := cm(lb, CTRL))},
        uni_vs_stock=cm(UNI, STOCK),
        gaps=gaps,
        pre=dict(stock=pre("users_ring_n704"), unified=pre("users_ring_n704_uni")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ttuser/ssinghal/qwen4_program/b6/integ")
    a = ap.parse_args()
    d = load_inputs(a.dir)
    r = decide(d)
    for n, ok, det in r["checks"]:
        print(f"{'PASS' if ok else 'n/a ' if ok is None else 'FAIL'}  {n}  {det}")
    print(
        f"LONG GATE VERDICT: valid={r['valid']} STOCK={'PASS' if r['stock'] else 'FAIL'} UNIFIED={'PASS (eligible for default-on)' if r['unified'] else 'FAIL (stays env-gated OFF)'}"
        + ("" if r["valid"] else "  *** INVALID RUN: no quality verdict ***")
    )
    (Path(a.dir) / "LONG_GATE_VERDICT.json").write_text(json.dumps(dict(inputs=d, result=r), indent=1, default=str))


if __name__ == "__main__":
    main()
