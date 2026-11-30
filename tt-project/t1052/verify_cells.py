"""t1052: check that each of #1045's 12 cells has a valid result on disk and print the `cells` rows.

Reads only: judge.json, shimmer.jsonl (the result folder), results.jsonl (job 608's records). Reruns nothing.
A cell is valid when its control and arm clips exist, both read 243 frames with a full 242-pair series, the
job's records show both from the same first-pass noise with the refine's 3 forwards at 1344x768, and the
verdict recomputed from shimmer.jsonl by RULES.txt equals judge.json's.
"""
import json, os, sys, hashlib

D = "/home/smarton/fasth3/private/dense-parity-v1t/refine-same-res"
R = "/home/smarton/fasth3/data/t1045/out/4dd5215c522c/results.jsonl"
CELLS = [f"{c}-{f}p3-{s}" for c in ("c4", "c1", "alley") for f in (8, 6) for s in ("euler", "lcm")]
RULES_SHA = "615f861deb404eec3907d14d0505cb2246eb9eb7be9cf3071d0b356ac55bdcd7"


def pct(a, b):
    return 100.0 * (a - b) / b


def main():
    judge = json.load(open(f"{D}/judge.json"))
    sh = {r["name"]: r for r in map(json.loads, open(f"{D}/shimmer.jsonl"))}
    res = {r["name"]: r for r in map(json.loads, open(R)) if "name" in r}
    rules_ok = hashlib.sha256(open(f"{D}/RULES.txt", "rb").read()).hexdigest() == RULES_SHA
    out, bad = {}, []
    for cell in CELLS:
        case, fp, smp = cell.split("-")
        ctl = f"{case}-{fp[0]}f-{smp}"
        why = []
        for n in (ctl, cell):
            if not os.path.getsize(f"{D}/{n}.mp4") > 1e6:
                why.append(f"{n}.mp4 missing or small")
            s = sh.get(n) or {}
            if s.get("frames") != 243 or s.get("n") != 242:
                why.append(f"{n}: frames {s.get('frames')} series {s.get('n')}")
            if n not in res:
                why.append(f"{n}: no record in results.jsonl")
        c, a = sh[ctl], sh[cell]
        sp, p90, det = pct(a["spike_height"], c["spike_height"]), pct(a["shimmer_p90"], c["shimmer_p90"]), pct(a["detail"], c["detail"])
        verdict = "pass" if sp < -10 and p90 < -10 and det >= -5 else "miss"
        j = judge[cell]
        if not j.get("done"):
            why.append("judge.json: not done")
        if j["verdict"] != verdict:
            why.append(f"verdict {j['verdict']} != recomputed {verdict}")
        if abs(j["spike_pct"] - sp) > 0.06 or abs(j["p90_pct"] - p90) > 0.06 or abs(j["detail_pct"] - det) > 0.06:
            why.append("percentages differ from shimmer.jsonl")
        rc, ra = res.get(ctl, {}), res.get(cell, {})
        fp_rec = ra.get("first_pass") or {}
        if fp_rec.get("name") != ctl or (fp_rec.get("rows") or {}).get("sha256_16") != (rc.get("rows") or {}).get("sha256_16"):
            why.append("the arm's first pass is not its control's result")
        if ra.get("forwards") != 3 or rc.get("forwards") != int(fp[0]) or ra.get("job") != "608":
            why.append(f"forwards {rc.get('forwards')}+{ra.get('forwards')} job {ra.get('job')}")
        if ra.get("size") != [768, 1344] or rc.get("size") != [768, 1344]:
            why.append(f"size {ra.get('size')}")
        row = {
            "valid": not why and rules_ok,
            "verdict": verdict,
            "control": ctl,
            "spike_height_x1000": [round(c["spike_height"] * 1000, 1), round(a["spike_height"] * 1000, 1)],
            "spike_height_pct": round(sp, 1),
            "worst_tenth": [c["shimmer_p90"], a["shimmer_p90"]],
            "worst_tenth_pct": round(p90, 1),
            "median": [c["shimmer"], a["shimmer"]],
            "detail": [c["detail"], a["detail"]],
            "detail_pct": round(det, 1),
            "render_s": [j["times"]["control_render_s"], j["times"]["arm_render_s"]],
            "added_render_s": j["times"]["added_s"],
            "background_outside_limit": j["bg"]["outside"],
            "sound_differs_from_control": j["sound"]["differs"],
            "source": "blx04 job 608 (task #1045), judge.json and shimmer.jsonl",
        }
        if why:
            row["why_invalid"] = why
            bad.append(cell)
        out[cell] = row
    json.dump({"rules_sha256_unchanged": rules_ok, "cells": out}, sys.stdout, indent=1)
    print()
    print(f"valid {len(CELLS) - len(bad)} of {len(CELLS)}; rules unchanged {rules_ok}; invalid {bad}", file=sys.stderr)
    return 0 if not bad and rules_ok else 1


if __name__ == "__main__":
    sys.exit(main())
