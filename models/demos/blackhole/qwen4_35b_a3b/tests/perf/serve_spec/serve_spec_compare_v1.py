#!/usr/bin/env python3
"""serve_spec_compare_v1.py (K-S, SERVE_SPEC_WINDOWS.md): AR vs spec on the SAME prompts, row by row.  Aggregates only (counts, fractions): never a question, a choice or a model answer is printed.
  python3 -I serve_spec_compare_v1.py gpqa|image NEW.jsonl REF.jsonl      NEW = this session's per-row file (gpqa.json.jsonl / eval_run.json.jsonl), REF = the AR run's (final-config baselines below)
Per row id in both files: identical answer (content + reasoning, exact) | first divergence as a fraction of the shorter text | completion tokens spec / AR; gpqa adds the class transitions (eval_think_lib.classify) and the exact two-sided
McNemar p of the correct -> wrong / wrong -> correct flips.  Greedy spec decoding is the target's greedy up to bf16 near-ties (a [B, 1 + K] verify reduces in another order than a [B, 1] step): identical rows are expected for short
answers, long chains may split late and still land on the same answer; the accuracy gates (serve_spec_gate_v1.py) decide, this explains.  Tau: eval_think_compare_v2.py (class flips per task), image accuracy flips: b8 eval_report.py --host REF --device NEW.
AR references (final config, B = 8 / 4, chunked text class): GPQA s4/gpqa_data/runs/w1v4_gpqa1m_1212_2200Z (156 / 198), tau s4/eval_think/runs/w2v4_tau1m_1213_0108Z (39 / 50), image b7-serving/agentx_imgeval2_1213_0652Z (705 / 950).
Exit 0; 2 usage.  Self-check: python3 -I serve_spec_compare_v1.py selftest"""
import json
import math
import statistics
import sys
import tempfile

EV = "/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/s4/eval_think"


def rows(p):
    return {r["id"]: r for r in map(json.loads, open(p)) if r.get("id") is not None}


def split(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n / max(1, min(len(a), len(b)))


def mcnemar_p(b, c):  # exact two-sided
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def compare(kind, new, ref):
    a, b = rows(ref), rows(new)
    ids = sorted(set(a) & set(b))
    txt = lambda r: (r.get("content") or "") + "\x00" + (r.get("reasoning") or "")  # noqa: E731
    same = [i for i in ids if txt(a[i]) == txt(b[i])]
    fr = [split(txt(a[i]), txt(b[i])) for i in ids if i not in set(same)]
    ratio = [
        b[i]["completion_tokens"] / a[i]["completion_tokens"]
        for i in ids
        if a[i].get("completion_tokens") and b[i].get("completion_tokens")
    ]
    print(f"COMPARE {kind}: {len(ids)} common ids (ref {len(a)}, new {len(b)}); identical answers {len(same)} ({100 * len(same) / max(1, len(ids)):.1f} %); diverged {len(fr)}"
          + (f", first divergence at median {statistics.median(fr):.2f} of the shorter text (p10 {sorted(fr)[len(fr) // 10]:.2f})" if fr else "")
          + (f"; completion tokens spec / AR median {statistics.median(ratio):.3f}" if ratio else ""))  # fmt: skip
    if kind == "gpqa":
        sys.path.insert(0, EV)
        import eval_think_lib as L

        ca, cb = {i: L.classify(a[i]) for i in ids}, {i: L.classify(b[i]) for i in ids}
        lost = sum(1 for i in ids if ca[i] == "correct" and cb[i] != "correct")
        gained = sum(1 for i in ids if ca[i] != "correct" and cb[i] == "correct")
        print(
            f"COMPARE gpqa: correct AR {sum(v == 'correct' for v in ca.values())} -> spec {sum(v == 'correct' for v in cb.values())}; lost {lost}, gained {gained}, McNemar exact two-sided p {mcnemar_p(lost, gained):.3f}"
        )
    return len(ids)


def selftest():
    d = tempfile.mkdtemp(prefix="cmp_selftest_")
    mk = lambda c, t, g="A": dict(
        id=None, status=200, finish="stop", content=c, reasoning="", completion_tokens=t, gold=g
    )  # noqa: E731
    ref = [
        dict(mk("Answer: A", 10), id="r1"),
        dict(mk("long text xxxxxxxxxxxx\nAnswer: B", 20), id="r2"),
        dict(mk("same", 5), id="r3"),
    ]
    new = [
        dict(mk("Answer: A", 10), id="r1"),
        dict(mk("long text xxxxxxxxxxyy\nAnswer: A", 22), id="r2"),
        dict(mk("same", 5), id="r4"),
    ]
    for n, rs in (("ref", ref), ("new", new)):
        open(f"{d}/{n}.jsonl", "w").write("\n".join(json.dumps(r) for r in rs))
    assert compare("gpqa", f"{d}/new.jsonl", f"{d}/ref.jsonl") == 2
    assert split("abcdef", "abcxyz") == 0.5 and mcnemar_p(0, 0) == 1.0 and abs(mcnemar_p(3, 0) - 0.25) < 1e-9
    print("SERVE SPEC COMPARE SELFTEST PASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 4 and sys.argv[1] in ("gpqa", "image"):
        compare(*sys.argv[1:4])
    else:
        print(__doc__)
        sys.exit(2)
