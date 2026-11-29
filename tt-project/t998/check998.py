"""t998: read the landing check's results (run998.sh) and print what the hand-off quotes.

  python3 check998.py [/home/smarton/fasth3/data/t998/out]
Per clip: length, kind (first = untimed), seed, wall seconds, the low-res and packed-sequence log lines, the Sol flags
(d = dense forward, s = Sol forward). Exit 0 when no 6 s clip has a low-res line and every 10 s clip has
'low-res first stage: 2 of 8 forwards'; 1 otherwise.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t998/out")
ok = True
for cell, lowres in (("hf-t2v-6s-8", False), ("hf-t2v-10s-8", True)):
    rows = [json.loads(line) for line in (root / cell / "results.jsonl").read_text().splitlines()]
    for row in rows:
        lines = [line for line in row["log"] if "low-res" in line or "packed sequence" in line]
        has = any("low-res first stage: 2 of 8 forwards" in line for line in lines)
        ok &= has == lowres and (lowres or not any("low-res" in line for line in lines))
        steps = [round(b - a, 2) for a, b in zip([0.0] + row["step_end_s"], row["step_end_s"])]
        print(f"{cell} job {row['job']} {row['kind']} seed {row['seed']}: {row['wall_s']:.2f} s, flags {row['sol_flags']}, "
              f"steps {steps}, low-res line {'yes' if has else 'no'}")
        for line in lines:
            print(f"    {line}")
    timed = [row["wall_s"] for row in rows if row["kind"] == "timed"]
    ok &= bool(timed)
    print(f"{cell}: timed clips {', '.join(f'{t:.2f}' for t in timed)} s; pipeline up {rows[0]['pipeline']['up_s']} s")
print("check998:", "pass" if ok else "FAIL")
sys.exit(0 if ok else 1)
