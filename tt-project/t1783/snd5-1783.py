"""snd5-1783.py <data root>: the voice, speech and sound tables of jobs 5 and 6 of task 1783 (labels sv5, sv6; tree
3eac3ce13fc9, where the full forwards of the split step the sound rows of a voice request). Per clip two tracks: the
clip's own sound (<clip>.wav) and the first pass's sound of the same clip (<clip>-p1.wav, the control). Reads the
likeness rows (snd/t1783-<job>/measures.jsonl, task 1735's measure), the loudness rows (snd/lufs5.jsonl, BS.1770) and
the saved tracks (snd/t1783-<job>/wav/<clip>.npy); for the man scene the first-pass sound is set beside the same
token of jobs 3 and 4. Writes rows/LIKENESS-sv5.md and rows/sound5.json. CPU only."""
import sys, os, json, re
import numpy as np

D = sys.argv[1]
LINE = "the quick delivery arrives on tuesday morning before the market opens".split()
SEEDS = (42, 43, 44)
ARMS = [  # (job, stem, arm, the job and arm whose own sound the first-pass sound should repeat)
    ("sv5", "em-manfl-10-f2r2-2p-va", "AF served 2 + 2, man", "sv3"),
    ("sv5", "em-womfl-10-f2r2-2p-vb", "AF served 2 + 2, woman", None),
    ("sv5", "ec-manfl-10-f2r2-2p-va", "D1F card 2 + 2, man", "sv3"),
    ("sv5", "ec-womfl-10-f2r2-2p-vb", "D1F card 2 + 2, woman", None),
    ("sv5", "ec-manfl-10-f3r2-2p-va", "D2F card 3 + 2, man", "sv4"),
    ("sv5", "ec-womfl-10-f3r2-2p-vb", "D2F card 3 + 2, woman", None),
    ("sv6", "ec-womfl-10-f3r2-2p-vb", "D2F card 3 + 2, woman (job 6)", None),
    ("sv6", "em-manfl-10-f6-eu-va", "C6 served one pass 6, man", None),
    ("sv6", "em-manfl-10-f8-eu-va", "C8 served one pass 8, man", None),
    ("sv3", "em-manfl-10-f4-eu-va", "C served one pass 4, man (job 3)", None),
    ("sv3", "ec-manfl-10-f6-eu-va", "D0 card one pass 6, man (job 3)", None),
]


def rows_of(f):
    out = {}
    if os.path.exists(f):
        for l in open(f):
            if l.strip().startswith("{"):
                r = json.loads(l)
                if "name" in r:
                    out[r["name"]] = r
    return out


def speech(r):  # the line in order among the recognised words: whole or not, where it ends, the words after it
    wt, k, end, last = r.get("word_times") or [], 0, None, -1
    for i, w in enumerate(wt):
        if k < len(LINE) and re.sub(r"[^a-z0-9]", "", w[0].lower()) == LINE[k]:
            k, end, last = k + 1, w[2], i
    return {
        "line_words": k,
        "line_end_s": end,
        "words_after": len(wt) - 1 - last,
        "speech_end_s": wt[-1][2] if wt else None,
    }


def local(path):  # as snd1783.py: peak, clipped share, noise floor (the quietest tenth of the 50 ms frames)
    x = np.load(path, allow_pickle=False).astype(np.float64)
    x = x.T if x.ndim == 2 and x.shape[0] > x.shape[1] else x
    x = x[None] if x.ndim == 1 else x
    peak, mono = np.abs(x).max(0), x.mean(0)
    n = len(mono) // 1600
    lev = 20 * np.log10(np.sqrt((mono[: n * 1600].reshape(n, 1600) ** 2).mean(1)) + 1e-9)
    return {"peak": round(float(peak.max()), 4), "clipped": round(float((peak >= 0.999).mean()), 5),
            "floor_db": round(float(np.sort(lev)[: max(1, n // 10)].mean()), 2)}  # fmt: skip


M = {j: rows_of(f"{D}/snd/t1783-{j}/measures.jsonl") for j in ("sv3", "sv4", "sv5", "sv6")}
LU = {}
if os.path.exists(f"{D}/snd/lufs5.jsonl"):
    for l in open(f"{D}/snd/lufs5.jsonl"):
        if l.strip().startswith("{"):
            r = json.loads(l)
            LU[(r.get("label"), r.get("name"))] = r.get("lufs")
out, voice, talk, sound = [], [], [], []
f3 = lambda v: "-" if v is None else "%.3f" % v
f2 = lambda v: "-" if v is None else "%.2f" % v
for job, stem, arm, twin in ARMS:
    key = "sB" if "-vb" in stem else "sA"
    for track, suffix in (("own", ""), ("first pass", "-p1")):
        rs = [M[job].get(f"{stem}-s{s}{suffix}") for s in SEEDS]
        if not any(rs):
            continue
        per = []
        for s, r in zip(SEEDS, rs):
            if not r:
                per.append(None); continue  # fmt: skip
            e = {"job": job, "arm": arm, "track": track, "seed": s, "name": r["name"], "likeness": r[key],
                 "other_voice": r["sA" if key == "sB" else "sB"], "wer_line": r["wer_line"], "words": r["words"],
                 "text": r.get("text"), "lufs": LU.get((f"t1783-{job}", r["name"])), **speech(r)}  # fmt: skip
            p = f"{D}/snd/t1783-{job}/wav/{r['name']}.npy"
            e.update(local(p) if os.path.exists(p) else {})
            if twin and suffix:
                t = M[twin].get(f"{stem}-s{s}")
                e["twin_job"], e["twin_likeness"] = twin, (t[key] if t else None)
            per.append(e); out.append(e)  # fmt: skip
        v = [e and e["likeness"] for e in per]
        have = [x for x in v if x is not None]
        tw = [e and e.get("twin_likeness") for e in per]
        twd = max(
            [abs(a - b) for a, b in zip(v, tw) if a is not None and b is not None] or [None], key=lambda x: x or 0
        )
        voice.append("| %s | %s | %s | %d of %d | %s | %s | %s |" % (
            arm, track, " / ".join(f3(x) for x in v), sum(x >= 0.68 for x in have), len(have),
            f3(np.mean([e["other_voice"] for e in per if e])), " / ".join(f3(x) for x in tw) if any(x is not None for x in tw) else "-",
            f3(twd)))  # fmt: skip
        talk.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            arm, track, " / ".join("-" if not e else "%d of %d" % (e["line_words"], len(LINE)) for e in per),
            " / ".join(f2(e and e["line_end_s"]) for e in per), " / ".join("-" if not e else str(e["words_after"]) for e in per),
            " / ".join(f2(e and e["speech_end_s"]) for e in per), " / ".join(f2(e and e["wer_line"]) for e in per)))  # fmt: skip
        sound.append("| %s | %s | %s | %s | %s | %s |" % (
            arm, track, " / ".join(f2(e and e.get("lufs")) for e in per), " / ".join(f3(e and e.get("peak")) for e in per),
            " / ".join("-" if not e or "clipped" not in e else "%.5f" % e["clipped"] for e in per),
            " / ".join(f2(e and e.get("floor_db")) for e in per)))  # fmt: skip
print(
    "Jobs 5 and 6 of task 1783 (tree 3eac3ce13fc9), 10 s 1344x768, seeds 42 / 43 / 44. Track `own`: the clip's sound (in the "
    "split arms of jobs 5 and 6: after the 2 full forwards). Track `first pass`: the small forwards' sound of the same clip.\n"
)
print("Voice: likeness to the scene's reference voice (line 0.68)\n")
print(
    "| arm | track | likeness 42 / 43 / 44 | at 0.68 | to the other voice (mean) | same token in job 3 or 4 | largest gap to it |"
)
print("|---|---|---|---|---|---|---|")
print("\n".join(voice))
print("\nSpeech: the line (11 words) in order, where it ends, what follows\n")
print(
    "| arm | track | line words found | line ends (s) | words after the line | last word ends (s) | WER to the line |"
)
print("|---|---|---|---|---|---|---|")
print("\n".join(talk))
print("\nSound\n")
print("| arm | track | loudness LUFS | peak | clipped share | noise floor dB |")
print("|---|---|---|---|---|---|")
print("\n".join(sound))
json.dump(out, open(f"{D}/rows/sound5.json", "w"), indent=1)
