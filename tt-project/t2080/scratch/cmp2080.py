"""Task 2080 dry test: our read of a clip against task 2073's row of the same clip (the fields that do not depend on
the prompt's lines).  python cmp2080.py <ours.jsonl> <theirs.jsonl> <our rows-signal.json> <their rows-signal.json> <label>"""
import json
import sys

lab = sys.argv[5]
row = lambda f: {json.loads(l)["label"]: json.loads(l) for l in open(f) if l.strip()}[lab]
a, b = row(sys.argv[1]), row(sys.argv[2])
sa, sb = ({r["label"]: r for r in json.load(open(f))}[lab] for f in sys.argv[3:5])
bad = 0
for k in ("likeness_whole", "pitch_whole", "dur", "text", "second_text", "text_left", "text_right", "words"):
    same = a.get(k) == b.get(k)
    bad += not same
    print(f"{'SAME' if same else 'DIFF'} {k}: ours {str(a.get(k))[:90]} | task 2073 {str(b.get(k))[:90]}")
for k in ("lufs", "samples_at_full_scale", "peak", "rms_db", "seconds"):
    same = sa.get(k) == sb.get(k)
    bad += not same
    print(f"{'SAME' if same else 'DIFF'} signal {k}: ours {sa.get(k)} | task 2073 {sb.get(k)}")
same = sa.get("stereo") == sb.get("stereo")
bad += not same
print(f"{'SAME' if same else 'DIFF'} signal stereo: ours {sa.get('stereo')}")
print("line fields (prompt lines differ: ours job 432's two lines, task 2073's row the one-line prompt):",
      {n: (s.get("heard_in_order"), s.get("likeness_to_reference")) for n, s in a["speakers"].items()})
print("DRY TEST", "EQUAL" if not bad else f"{bad} FIELDS DIFFER")
