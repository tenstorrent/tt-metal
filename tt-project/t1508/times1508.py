#!/usr/bin/env python3
"""times1508.py (task 1508): TIMES.txt. Seconds per clip of the new arms from the render jobs' own records
(out/<label>/renders.jsonl), by B5 / A5 / A7: the warm-up clip and the first timed clip of each arm in a process are
left out; a steady clip with a stall (a forward more than 1.5x the others of its pass, or more than 0.5 s between the
last forward and the end of the denoise section) is named and kept out of the mean. Every steady clip is reconciled:
per-forward seconds x forwards + the other stages = the whole clip, each residue named; for the two-pass arms the
small pass, the upscaler, the refine forwards and the decode apart. Also prints, loudly, any line
"low-res first stage does not run for" of a run.log (the arm then ran one pass). Reads only; prints to stdout."""
import json
import os
import re

OUT = os.environ.get("OUT1508", "/home/smarton/fasth3/data/t1508/out")
# arm: (label folder, clip token, what it is)
NEW = {
    "ML": ("ML", "ex4fl-10-f4-eu", "v1nm025 (Mystic on) + LightX2V, L's keys, 4 forwards"),
    "ML3": ("ML", "ex4fl-10-f3-eu", "v1nm025 (Mystic on) + LightX2V, L3's keys, 3 forwards"),
    "2pL3": ("2pL3", "ex4fl-10-f4r3-2e", "v1n + LightX2V, L3's keys, two passes: 4 small + 3 full forwards"),
    "2pLs3": ("2pLs3", "ex4fl-10-f4r3-2e", "v1n + LightX2V, Ls3's keys, two passes: 4 small + 3 full forwards"),
    "L4s": ("2pLs3", "ex4fl-10-f4-eu", "task 1442's arm Ls (4 forwards, SDPA hifi2); seed 43 rendered here"),
}
FALLBACK = "low-res first stage does not run for"
OUT42 = "/home/smarton/fasth3/data/t1442/out"   # task 1442's records: read only
REF = {"L": (OUT42 + "/L", "ex4fl-10-f4-eu"), "L3": (OUT42 + "/L3", "ex4fl-10-f3-eu"),
       "Ls3": (OUT42 + "/Ls3", "ex4fl-10-f3-eu"), "Ls": (OUT42 + "/Ls", "ex4fl-10-f4-eu")}


def records(folder):
    """renders.jsonl of a label folder, in order, each with 'state': warm-up | error | first | steady."""
    out, seen = [], set()
    p = f"{folder}/renders.jsonl"
    if not os.path.exists(p):
        return out
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict) or "name" not in r:
            continue
        tok = re.sub(r"-s\d+(-w|-b|-wb)?$", "", str(r.get("token") or r["name"]))
        key = (r.get("job"), tok)
        if r.get("error") or "render_s" not in r:
            r["state"] = "error"
        elif r.get("warmup"):
            r["state"] = "warm-up"
        elif key not in seen:
            seen.add(key)
            r["state"] = "first"
        else:
            r["state"] = "steady"
        r["arm_token"] = tok
        out.append(r)
    return out


def split(r):
    """([(term, seconds)], stall notes): the terms add up to render_s."""
    st, sec = [float(x) for x in r["step_s"]], r.get("sections_s") or {}
    low, ref = int(r.get("lowres_forwards") or 0), int(r.get("refine_forwards") or 0)
    terms, notes = [], []

    def one_pass(steps, what, first_extra=0.0):
        others = steps[1:] or [steps[0] - first_extra]
        med = min(others)
        slow = sum(max(0.0, x - med) for x in steps[1:] if x > 1.5 * med)
        head = steps[0] - first_extra - med
        rest = sum(steps) - first_extra - med * len(steps) - slow - head
        terms.append((f"{len(steps)} {what} x {med:.3f}", med * len(steps)))
        terms.append((f"first {what.rstrip('s')} over the others", head))
        if abs(rest) >= 0.0005:
            terms.append((f"other {what} over the fastest", rest))
        if slow:
            terms.append((f"stalled {what}", slow))
            notes.append(f"a {what.rstrip('s')} more than 1.5x the others (+{slow:.2f} s)")
        if steps[0] - first_extra > 1.5 * med:
            notes.append(f"the first {what.rstrip('s')} is {(steps[0] - first_extra) / med:.2f}x the others")

    if low and ref and len(st) == low + ref:
        up = None
        for x in r.get("upscale_log") or []:
            m = re.search(r"learned latent upscale[^:]*:\s*([\d.]+)\s*s", str(x))
            if m:
                up = float(m.group(1))
        one_pass(st[:low], "small-pass forwards")
        if up is None:
            notes.append("the upscaler's seconds are not in the record: they sit in the first refine forward")
        else:
            terms.append(("upscaler", up))
        one_pass(st[low:], "refine forwards", up or 0.0)
    else:
        if low or ref:
            notes.append(f"record says {low} small + {ref} refine forwards but has {len(st)} step times: read as one pass")
        one_pass(st, "forwards")
    tail = sec.get("denoising", sum(st)) - sum(st)
    terms.append(("denoise section outside the forwards", tail))
    if tail > 0.5:
        notes.append(f"{tail:.2f} s between the last forward and the end of the denoise section")
    for k, lab in (("encoder", "prompt encode"), ("vae_encode", "picture encode"), ("audio", "audio"), ("vae", "decode")):
        if k in sec:
            terms.append((lab, sec[k]))
    for k in sec:
        if k not in ("denoising", "encoder", "vae_encode", "audio", "vae"):
            terms.append((f"section {k}", sec[k]))
    terms.append(("outside every section", r["render_s"] - sum(sec.values())))
    return terms, notes


def steady(arm):
    """(mean seconds of the steady clips without a stall or None, their names, all records of the arm)."""
    label, tok, _ = NEW[arm]
    recs = [r for r in records(f"{OUT}/{label}") if r["arm_token"] == tok]
    good = [r for r in recs if r["state"] == "steady" and not split(r)[1]]
    return (sum(r["render_s"] for r in good) / len(good) if good else None), [r["name"] for r in good], recs


def fallbacks():
    out = []
    for label in sorted({v[0] for v in NEW.values()}):
        p = f"{OUT}/{label}/run.log"
        if os.path.exists(p):
            hit = sorted({ln.strip()[-200:] for ln in open(p, errors="replace") if FALLBACK in ln})
            out.append((label, hit))
        else:
            out.append((label, None))
    return out


def main():
    print("Seconds per clip, task 1508: from the render jobs' own records (out/<label>/renders.jsonl), B5 / A5 / A7.")
    print("Left out of the warm time: the warm-up clip and the first timed clip of each arm in a process (job).")
    print("A steady clip with a stall is named and kept out of the mean.")
    print()
    for label, hit in fallbacks():
        if hit is None:
            print(f"run.log of {label}: not there yet")
        elif hit:
            print(f"!!!! FALLBACK in out/{label}/run.log: THE TWO-PASS ARM OF THIS LABEL RAN ONE PASS AT FULL SIZE ({len(hit)} line(s)) !!!!")
            for h in hit:
                print(f"!!!!   {h}")
        else:
            print(f"run.log of {label}: no line '{FALLBACK}'")
    for arm, (label, tok, what) in NEW.items():
        mean, names, recs = steady(arm)
        print()
        print(f"arm {arm} (label {label}, token {tok}): {what}")
        if not recs:
            print("  no record yet")
            continue
        for r in recs:
            if r["state"] == "error":
                print(f"  {r['name']:<34} job {r.get('job')}  error, no time: {str(r.get('error'))[:120]}")
                continue
            terms, notes = split(r)
            why = {"warm-up": "left out: warm-up clip", "first": f"left out: first timed clip of the arm in job {r.get('job')}",
                   "steady": "steady"}[r["state"]]
            if r["state"] == "steady" and notes:
                why = "steady but STALLED, not in the mean: " + "; ".join(notes)
            load = (r.get("host") or {}).get("load1") if isinstance(r.get("host"), dict) else None
            leaf = r.get("leaf")
            print(f"  {r['name']:<34} job {r.get('job')}  {r['render_s']:7.3f} s  {why}"
                  + (f"  [host load {load}]" if load is not None else "") + (f"  [leaf {leaf}]" if leaf else ""))
            if r["state"] in ("steady", "first"):
                total = sum(v for _, v in terms)
                print("      " + " + ".join(f"{v:.3f} ({k})" for k, v in terms) + f" = {total:.3f}; whole clip {r['render_s']:.3f}"
                      + ("" if abs(total - r["render_s"]) < 0.01 else "  DOES NOT ADD UP"))
                if r["state"] == "first" and notes:
                    print("      note: " + "; ".join(notes))
        n_steady = sum(1 for r in recs if r["state"] == "steady")
        if mean is None:
            print(f"  steady clips: {n_steady} remain, {len(names)} without a stall: no warm time for {arm} from these records")
        else:
            print(f"  steady clips: {n_steady} remain, {len(names)} without a stall; warm time {mean:.2f} s (mean of {', '.join(names)})")
    print()
    print("Beside them, task 1442's records read the same way (same leave-outs; S as served: 10.18 s, table3_1442.py's S_CLEAN):")
    for arm, (folder, tok) in REF.items():
        recs = [r for r in records(folder) if r["arm_token"] == tok]
        good = [r for r in recs if r["state"] == "steady" and not split(r)[1]]
        timed = [r for r in recs if r["state"] in ("first", "steady")]
        if good:
            print(f"  {arm:<4} {sum(r['render_s'] for r in good) / len(good):.2f} s (mean of {len(good)} steady clips: "
                  + ", ".join(f"{r['name']} {r['render_s']:.2f}" for r in good) + ")")
        else:
            print(f"  {arm:<4} no steady clip without a stall; timed clips: "
                  + (", ".join(f"{r['name']} {r['render_s']:.2f} ({r['state']})" for r in timed) or "none"))

if __name__ == "__main__":
    main()
