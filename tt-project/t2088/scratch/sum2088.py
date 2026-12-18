"""Task 2088: the stop check and one short line per clip of job s4 for the notes (task 2087's sum2087.py with this job's arms).
Usage: sum2088.py <reader rows.jsonl> <rows-signal.json> <job rows.jsonl> <job 494 reader rows.jsonl> <job 494 job rows.jsonl> <per-line rows.jsonl or ->
Reading rule (fixed before the data, tt-project/t2088/NOTES.md): keeps the voice at 0.60 or more, loses it at 0.20 or less.
Stop check: J, P and Q4 at seed 42 within 0.10 of 0.04, 0.75 and 0.64, frames equal to job 494's."""
import json
import re
import sys

H = "welcome to greenfield we have the best new garden tools".split()
R = "hold on does this dirt make carrots grow instantly asking for a friend".split()
L = "the quick delivery arrives on tuesday morning before the market opens".split()
Q = "then we open the shop early on tuesday".split()
WANT = {"J": [("H", H), ("R", R)], "Q3": [("H", H), ("R", R)], "Q1": [("H", H)], "Q2": [("R", R)],
        "P": [("L", L)], "Q5": [("L", L)], "Q4": [("L", L), ("Q", Q)],
        "R1": [("L", L), ("Q", Q)], "R1m": [("L", L), ("Q", Q)], "R3": [("L", L), ("Q", Q)],
        "R2": [("L+", L + ["in", "town"]), ("Q+", Q + ["morning", "too"])]}
NOT = {"Q1": [("R", R)], "Q2": [("H", H)]}  # the line the arm dropped: words of it still heard


def in_order(words, text):
    heard = re.findall(r"[a-z']+", (text or "").lower())
    i = n = 0
    for w in words:
        if w in heard[i:]:
            i = heard.index(w, i) + 1
            n += 1
    return n


def verdict(x):
    return "?" if x is None else "keeps" if x >= 0.60 else "loses" if x <= 0.20 else "between"


def rows(path, key):
    out = {}
    for l in open(path):
        try:
            r = json.loads(l)
            out[r[key]] = r
        except Exception:
            pass
    return out


read = rows(sys.argv[1], "label")
old, oldjob = rows(sys.argv[4], "label"), rows(sys.argv[5], "name")
per_line = rows(sys.argv[6], "label") if sys.argv[6] != "-" else {}
sig = {g["label"]: g for g in json.load(open(sys.argv[2]))}
job = rows(sys.argv[3], "name")
ok = True
for arm, want in (("J", 0.04), ("P", 0.75), ("Q4", 0.64)):
    lab = f"hf8-swap-{arm}-s42"
    now, was = read.get(lab, {}).get("likeness_whole"), old.get(lab, {}).get("likeness_whole")
    f1, f0 = job.get(lab, {}).get("frames_sha256"), oldjob.get(lab, {}).get("frames_sha256")
    good = now is not None and abs(now - want) <= 0.10 and f1 is not None and f1 == f0
    ok = ok and good
    print(f"STOP CHECK {arm}-s42: likeness {now} (want {want} +-0.10; job 494 read {was}); frames {str(f1)[:12]} "
          f"{'equal to' if f1 == f0 else 'DIFFER from'} job 494's {str(f0)[:12]} -> {'ok' if good else 'FAIL'}")
print("STOP CHECK", "PASSES" if ok else "FAILS: read no arm")
print()
order = ["J", "P", "Q4", "R1", "R1m", "R2", "R3", "Q2", "Q5"]
labs = sorted(read, key=lambda s: (order.index(s.split("-")[2]) if s.split("-")[2] in order else 9, s))
by = {}
for lab in labs:
    r, g, j = read[lab], sig.get(lab, {}), job.get(lab, {})
    arm = lab.split("-")[2]
    sp = r.get("speakers", {})
    t1, t2 = r.get("text", ""), r.get("second_text", "")
    lines = " ".join(f"{n} {in_order(w, t1)}/{len(w)}|{in_order(w, t2)}/{len(w)}" for n, w in WANT.get(arm, []))
    drop = " ".join(f"dropped-{n} {in_order(w, t1)}/{len(w)}|{in_order(w, t2)}/{len(w)}" for n, w in NOT.get(arm, []))
    per = ""
    if arm in ("J", "Q1", "Q2", "Q3"):
        per = " per line: " + ", ".join(
            f"{k[0].upper()} {v.get('likeness_to_reference')} @{(v.get('pitch') or {}).get('f0_median')}Hz"
            for k, v in sp.items())
    st = g.get("stereo") or {}
    lw = r.get("likeness_whole")
    by.setdefault(arm, []).append(lw)
    print(f"{arm}-s{lab.split('-s')[-1]}: likeness {lw} ({verdict(lw)}) pitch {r['pitch_whole'].get('f0_median')} Hz;{per} "
          f"words in order (recognizer 1|2): {lines} {drop}; outside {r.get('n_extra')}; {g.get('lufs')} LUFS, "
          f"full-scale {g.get('samples_at_full_scale')}, L/R {st.get('corr')}; frames {str(j.get('frames_sha256', '?'))[:12]}")
    pl = per_line.get(lab, {}).get("speakers") or {}
    if pl:
        print("    by line, in spoken order: " + "; ".join(
            f"{k} line {v.get('heard_in_order')}/{v.get('line_words')} words {v.get('t0')}-{v.get('t1')} s likeness "
            f"{v.get('likeness_to_reference')} pitch {(v.get('pitch') or {}).get('f0_median')} Hz" for k, v in pl.items()))
    print(f"    1: {t1[:200]}")
    print(f"    2: {t2[:200]}")
print()
for arm in order:
    v = [x for x in by.get(arm, []) if x is not None]
    if v:
        print(f"{arm}: n={len(v)} likeness {min(v):.2f} to {max(v):.2f} -> {'/'.join(verdict(x) for x in v)}")
