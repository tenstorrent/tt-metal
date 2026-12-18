"""Task 2090: one short line per clip, the stop check and the first-pass line per arm.
Usage: table2090.py <job rows.jsonl> <sound folder> [<sound folder> ...]   (each holds rows-<tag>.jsonl and sig/rows-signal.json)"""
import glob
import json
import re
import sys

LINE = "the quick delivery arrives on tuesday morning before the market opens".split()
J432 = "3531904d5342147f01480f0e9645190002cecb8957edfaeaedf2c6264303eed4"
K491 = next(
    json.loads(l)["frames_sha256"]
    for l in open("/home/smarton/fasth3/data/t2082/out/f1/rows.jsonl")
    if '"flash-swap-P-s42"' in l
)
job = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    job[r["name"]] = r
read, sig = {}, {}
for d in sys.argv[2:]:
    for f in glob.glob(d + "/rows-*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            read[r["label"]] = r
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
print("clip | likeness | pitch Hz | line words | invented words | LUFS | samples at full scale | frames sha")
for name in sorted(job, key=lambda n: (["J", "K", "W1", "W2", "W3", "JW"].index(job[n]["arm"]), job[n]["seed"])):
    j, r, g = job[name], read.get(name), sig.get(name, {})
    if not r:
        print(f"{j['arm']}-s{j['seed']} | not read yet | frames {j['frames_sha256'][:16]}")
        continue
    lk, f0 = r["likeness_whole"], r["pitch_whole"]["f0_median"]
    if j["arm"] in ("J", "JW"):
        sp = r["speakers"]
        h, rb = sp["hedgehog"], sp["rabbit"]
        words = f"hedgehog {h['heard_in_order']}/{h['line_words']} (likeness {h.get('likeness_to_reference')}), rabbit {rb['heard_in_order']}/{rb['line_words']} (likeness {rb.get('likeness_to_reference')})"
        extra, ok_words = f"{r['n_extra']} outside the two lines", h["heard_in_order"] >= 8
    else:
        n, rest, heard = line_words(r.get("text", ""))
        words, extra, ok_words = f"{n}/11", f"{rest} of {heard} heard", n >= 9
    print(
        f"{j['arm']}-s{j['seed']} | {lk:.2f} | {f0} | {words} | {extra} | {g.get('lufs')} | {g.get('samples_at_full_scale')} | {j['frames_sha256'][:16]}"
    )
    arms.setdefault(j["arm"], []).append((j["seed"], lk, f0, ok_words))
print()
for name, want, lo, hi in (
    ("flash-word-J-s42", J432, 0.02 - 0.10, 0.02 + 0.10),
    ("flash-word-K-s42", K491, 0.02 - 0.10, 0.06 + 0.10),
):
    j, r = job.get(name), read.get(name)
    if j and r:
        same, near = j["frames_sha256"] == want, lo <= r["likeness_whole"] <= hi
        print(
            f"stop check {name}: frames {'equal' if same else 'DIFFER'} (want {want[:16]}), likeness {r['likeness_whole']:.2f} {'inside' if near else 'OUTSIDE'} {lo:.2f}..{hi:.2f}: {'PASS' if same and near else 'FAIL'}"
        )
    else:
        print(f"stop check {name}: not there yet")
for a, v in arms.items():
    if a in ("J", "K") or len(v) < 3:
        continue
    hold = sum(1 for s, lk, f0, ok in v if lk >= 0.45)
    pitch = all(f0 and 100 <= f0 <= 135 for s, lk, f0, ok in v)
    wd = all(ok for s, lk, f0, ok in v)
    print(
        f"first pass {a}: likeness >= 0.45 on {hold} of 3 seeds; pitch 100-135 Hz on all: {pitch}; line words kept on all: {wd}; "
        f"by numbers {'holds (scene look still needed)' if hold >= 2 and pitch and wd else 'does not hold'}"
    )
