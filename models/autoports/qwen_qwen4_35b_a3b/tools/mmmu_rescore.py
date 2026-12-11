"""Rescore mmmu_eval.py jsonl offline. Variants for multiple choice:
 strict  = mmmu_eval.parse_mc as run (official MMMU candidates "(X)" / "X " / option text; no fallback)
 lenient = strips markdown (*, #, `); a leading letter ("B. text", "(C)") wins, then the last "answer (is): X",
           then strict, then the last " X." / " X)" / " X:"
 official_random = strict with the official random-letter fallback for unparsed (expectation: 1/n_choices each)
Open questions: unchanged (mmmu_eval.eval_open). Prints acc with 95 % normal CI per variant."""
import json, math, re, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from mmmu_eval import load, load_pro, options_of, parse_mc  # noqa: E402

LEAD = re.compile(r"\s*\(?([A-I])(?:[.):]|\s*$|\s)")
ANS = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*\(?([A-I])\)?\b", re.I)


def lenient(resp, choices, idx2ans):
    t = re.sub(r"[*#`]", "", resp)
    m0 = LEAD.match(t)
    if m0 and m0.group(1) in choices:  # the response starts with the letter ("B. Donatello", "(C)")
        return m0.group(1)
    m = ANS.findall(t)
    if m and m[-1].upper() in choices:
        return m[-1].upper()
    p = parse_mc(t, choices, idx2ans)
    if p is not None:
        return p
    t2 = " " + t + " "
    c = [(t2.rfind(f" {x}{s}"), x) for x in choices for s in ".):" if f" {x}{s}" in t2]
    return max(c)[1] if c else None


def ci(k, n):
    p = k / n
    h = 1.96 * math.sqrt(p * (1 - p) / n)
    return f"{p:.3f} [{p - h:.3f}, {p + h:.3f}] ({k:.1f}/{n})"


def main(path, data, dataset="mmmu"):
    rows = {r["id"]: r for r in (load(data) if dataset == "mmmu" else load_pro(data, dataset))}
    recs = [json.loads(l) for l in open(path)]
    s = {"strict": 0.0, "lenient": 0.0, "official_random": 0.0}
    unp = {"strict": 0, "lenient": 0}
    for r in recs:
        if r["type"] != "multiple-choice" or "pred" not in r or not isinstance(r.get("pred"), (str, type(None))):
            ok = float(bool(r["correct"]))
            for k in s:
                s[k] += ok
            continue
        q = rows[r["id"]]
        opts = options_of(q)
        ch = [chr(65 + i) for i in range(len(opts))]
        i2a = dict(zip(ch, opts))
        p0 = parse_mc(r["response"], ch, i2a)
        p1 = lenient(r["response"], ch, i2a)
        s["strict"] += p0 == r["answer"]
        s["lenient"] += p1 == r["answer"]
        s["official_random"] += (p0 == r["answer"]) if p0 is not None else 1 / len(ch)
        unp["strict"] += p0 is None
        unp["lenient"] += p1 is None
    n = len(recs)
    out = {k: ci(v, n) for k, v in s.items()}
    out["unparsed"] = unp
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    # mmmu_rescore.py RESULTS.jsonl [DATA_ROOT] [mmmu|pro10|pro4|provision]
    ds = sys.argv[3] if len(sys.argv) > 3 else "mmmu"
    dflt = "/data/MMMU" if ds == "mmmu" else "/datasets/MMMU_Pro"
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.environ.get("QWEN4_VIS_HOME", "") + dflt, ds)
