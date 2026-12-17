"""Task 2073: one compact line per reader row (read2073.py's jsonl). Usage: sum2073.py <rows.jsonl> [label ...]"""
import json
import sys

want = set(sys.argv[2:])
for line in open(sys.argv[1]):
    r = json.loads(line)
    if want and r["label"] not in want:
        continue
    if "missing" in r:
        print(r["label"], "MISSING", r["missing"][:80])
        continue
    p = r.get("pitch_whole") or {}
    print(
        f'{r["label"]}: dur {r.get("dur")} likeness_whole {r.get("likeness_whole")} pitch {p.get("f0_median")} Hz (p10 {p.get("f0_p10")}, p90 {p.get("f0_p90")}, voiced {p.get("voiced_frames")}) hedgehog~rabbit {r.get("likeness_hedgehog_rabbit")} unread {r.get("unread_loud_s")} s extra {r.get("n_extra")}'
    )
    for name, s in (r.get("speakers") or {}).items():
        sp = s.get("pitch") or {}
        print(
            f'   {name}: {s.get("heard_in_order")}/{s.get("line_words")} missed {s.get("missed")} {s.get("t0")}-{s.get("t1")} s likeness {s.get("likeness_to_reference")} pitch {sp.get("f0_median")} | rec2: {s.get("second_recognizer")}'
        )
    print("   rec1:", r.get("text"))
    print(
        "   doubtful:", [(d["word"], d.get("read_alone"), d.get("second_alone")) for d in r.get("doubtful_words") or []]
    )
