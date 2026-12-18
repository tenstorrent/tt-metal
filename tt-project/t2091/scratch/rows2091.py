"""Task 2091: one line per clip from the reader's rows, the signal rows, the 17-frame rows and the job's rows.
Usage: rows2091.py <reader rows.jsonl> <reader rows B.jsonl (second voice file)> <rows-signal.json> <phase17.txt> <job rows.jsonl>"""
import json
import re
import sys

LINE_1785 = "the quick delivery arrives on tuesday morning before the market opens".split()
LINE_Q4 = "then we open the shop early on tuesday".split()  # task 2087: the second speaker's line added in arm Q4


def in_order(words, text):  # words of a line that the recognizer's text holds in order
    heard = re.findall(r"[a-z']+", text.lower())
    i = n = 0
    for w in words:
        if w in heard[i:]:
            i = heard.index(w, i) + 1
            n += 1
    return n


read = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    read[r["label"]] = r
readB = {}
for l in open(sys.argv[2]):
    r = json.loads(l)
    readB[r["label"]] = r
sig = {g["label"]: g for g in json.load(open(sys.argv[3]))}
p17, cur = {}, None
for l in open(sys.argv[4]):
    if l.startswith("== "):
        cur = l[3:].strip()
        p17[cur] = []
    elif cur and l.strip():
        p17[cur].append(l.strip())
job = {}
for l in open(sys.argv[5]):
    try:
        r = json.loads(l)
        job[r["name"]] = r
    except Exception:
        pass
for lab in sorted(set(read) | set(p17)):
    r, g, j = read.get(lab), sig.get(lab), job.get(lab, {})
    print(f"## {lab}: {j.get('request', '?')}")
    fs = j.get("frames_sha256") or (j.get("files") or {}).get("frames_sha256") or "?"
    print(f"   frames sha256 {str(fs)[:16]}")
    if r:
        sp = r.get("speakers", {})
        per = "; ".join(
            f"{k}: {v.get('heard_in_order')}/{v.get('line_words')} words, likeness {v.get('likeness_to_reference')}, "
            f"pitch {(v.get('pitch') or {}).get('f0_median')}"
            for k, v in sp.items()
        )
        print(f"   likeness to voice 432's man {r.get('likeness_whole')}  to the second voice {(readB.get(lab) or {}).get('likeness_whole')}  pitch {r['pitch_whole'].get('f0_median')} Hz  "
              f"words outside the lines {r.get('n_extra')}  doubtful {len(r.get('doubtful_words') or [])}")
        print(f"   job 432's two lines: {per}")
        print(f"   task 1785's line: {in_order(LINE_1785, r.get('text', ''))}/{len(LINE_1785)} words in order")
        heard = re.findall(r"[a-z']+", r.get("text", "").lower())
        rest, last = list(heard), 0
        for w in LINE_1785:  # the line's own words are not invented words
            if w in rest:
                rest.remove(w)
                last = max(last, len(heard) - heard[::-1].index(w))
        print(f"   words heard {len(heard)}; not words of task 1785's line {len(rest)}; after the line's last word {len(heard) - last}")
        if "-Q4-" in lab:
            print(f"   arm Q4's added line: {in_order(LINE_Q4, r.get('text', ''))}/{len(LINE_Q4)} words in order")
        print(f"   recognizer text: {r.get('text', '')[:230]}")
    if g:
        st = g.get("stereo") or {}
        print(f"   {g.get('lufs')} LUFS, peak {g.get('peak')}, samples at full scale {g.get('samples_at_full_scale')}, "
              f"left against right corr {st.get('corr')}, side against mid {st.get('side_vs_mid_db')} dB")
    for l in p17.get(lab, []):
        print(f"   17: {l[:200]}")
