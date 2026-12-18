"""Task 2087: one short line per clip of job s3 for the notes, from the reader's rows, the signal rows and the job's rows.
Usage: sum2087.py <reader rows.jsonl> <rows-signal.json> <job rows.jsonl>
Reading rule (fixed before the data, tt-project/t2087/NOTES.md): keeps the voice at 0.60 or more, loses it at 0.20 or less."""
import json
import re
import sys

H = "welcome to greenfield we have the best new garden tools".split()
R = "hold on does this dirt make carrots grow instantly asking for a friend".split()
L = "the quick delivery arrives on tuesday morning before the market opens".split()
Q = "then we open the shop early on tuesday".split()
WANT = {"J": [("H", H), ("R", R)], "Q3": [("H", H), ("R", R)], "Q1": [("H", H)], "Q2": [("R", R)],
        "P": [("L", L)], "Q5": [("L", L)], "Q4": [("L", L), ("Q", Q)]}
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


read = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    read[r["label"]] = r
sig = {g["label"]: g for g in json.load(open(sys.argv[2]))}
job = {}
for l in open(sys.argv[3]):
    try:
        r = json.loads(l)
        job[r["name"]] = r
    except Exception:
        pass
order = ["J", "P", "Q1", "Q2", "Q3", "Q4", "Q5"]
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
    print(f"    1: {t1[:200]}")
    print(f"    2: {t2[:200]}")
print()
for arm in order:
    v = [x for x in by.get(arm, []) if x is not None]
    if v:
        print(f"{arm}: n={len(v)} likeness {min(v):.2f} to {max(v):.2f} -> {'/'.join(verdict(x) for x in v)}")
