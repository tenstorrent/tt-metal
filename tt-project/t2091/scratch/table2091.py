"""Task 2091: one short line per clip, the stop check, the rule per arm.
Usage: table2091.py <job rows.jsonl> <sound folder> [<sound folder> ...]   (each holds rows-<tag>.jsonl, rows-<tag>-B.jsonl and sig/rows-signal.json)"""
import glob
import json
import re
import sys

LINE = "the quick delivery arrives on tuesday morning before the market opens".split()
W2_502 = next(json.loads(l)["frames_sha256"] for l in open("/home/smarton/fasth3/data/t2089/out/w1/rows.jsonl") if '"flash-word-W2-s42"' in l)
job = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    job[r["name"]] = r
read, readB, sig = {}, {}, {}
for d in sys.argv[2:]:
    for f in glob.glob(d + "/rows-*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            (readB if f.endswith("-B.jsonl") else read)[r["label"]] = r
    for g in json.load(open(d + "/sig/rows-signal.json")):
        sig[g["label"]] = g


def line_words(text):
    heard = re.findall(r"[a-z']+", text.lower())
    i = n = 0
    for w in LINE:
        if w in heard[i:]:
            i = heard.index(w, i) + 1
            n += 1
    rest = list(heard)
    for w in LINE:
        if w in rest:
            rest.remove(w)
    return n, len(rest), len(heard)


arms = {}
ORDER = ["W2v", "W2n", "W3n", "F2", "M2"]
print("clip | likeness to man's file | to second voice | pitch Hz | line words | invented words | LUFS | samples at full scale | frames sha")
for name in sorted(job, key=lambda n: (ORDER.index(job[n]["arm"]), job[n]["seed"])):
    j, r, g = job[name], read.get(name), sig.get(name, {})
    if not r:
        print(f"{j['arm']}-s{j['seed']} | not read yet | frames {j['frames_sha256'][:16]}")
        continue
    lk, f0 = r["likeness_whole"], r["pitch_whole"]["f0_median"]
    lb = (readB.get(name) or {}).get("likeness_whole")
    n, rest, heard = line_words(r.get("text", ""))
    print(f"{j['arm']}-s{j['seed']} | {lk:.2f} | {lb if lb is None else format(lb, '.2f')} | {f0} | {n}/11 | {rest} of {heard} heard | {g.get('lufs')} | {g.get('samples_at_full_scale')} | {j['frames_sha256'][:16]}")
    arms.setdefault(j["arm"], []).append((j["seed"], lk, lb, f0, n >= 9))
print()
name, lo, hi = "flash-twin-W2v-s42", 0.52 - 0.10, 0.52 + 0.10
j, r = job.get(name), read.get(name)
if j and r:
    same, near = j["frames_sha256"] == W2_502, lo <= r["likeness_whole"] <= hi
    print(f"stop check {name}: frames {'equal' if same else 'DIFFER'} (want {W2_502[:16]}), likeness {r['likeness_whole']:.2f} {'inside' if near else 'OUTSIDE'} {lo:.2f}..{hi:.2f}: {'PASS' if same and near else 'FAIL'}")
else:
    print(f"stop check {name}: not there yet")
for a in ("W2n", "W3n"):
    v = arms.get(a, [])
    if len(v) == 3:
        m = sum(x[1] for x in v) / 3
        rule = "voice file does it (<= 0.20)" if all(x[1] <= 0.20 for x in v) else "description alone does it (>= 0.40)" if all(x[1] >= 0.40 for x in v) else "between"
        print(f"rule {a}: likeness to the man's file {[round(x[1], 2) for x in v]} mean {m:.2f}: {rule}")
for a in ("F2", "M2"):
    v = arms.get(a, [])
    if v:
        print(f"{a}: likeness to second voice {[None if x[2] is None else round(x[2], 2) for x in v]}; to man's file {[round(x[1], 2) for x in v]}; pitch {[x[3] for x in v]}; line words >= 9: {[x[4] for x in v]}")
