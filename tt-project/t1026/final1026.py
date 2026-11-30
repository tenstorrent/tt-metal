"""t1026: the hand-off table, read from what the jobs wrote (read only; no measurement of its own).
Per arm: clips in the user's folder of 12, render seconds (mean, range) beside the 3.7 s target, broker job ids,
the path the kept clips took (the driver's proof fields), and one clip's stage times for the reconcile line."""
import json
import os
from pathlib import Path

OUT = Path(os.environ.get("T1026_OUT", "/home/smarton/fasth3/data/t1022/out/4dd5215c522c-oldcases"))
DEST = Path(os.environ.get("T1026_DEST", "/home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases"))
# arms D and T since the coordinator update of 21:18 PST 11-29 (message id 1761)
ARMS, CLIPS, TARGET = os.environ.get("T1026_ARMS", "DT"), 12, 3.7


def rows(name):
    path, out = OUT / name, []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def distinct(recs, key):
    return sorted({json.dumps(r.get(key)) for r in recs})


def main():
    timed = [r for r in rows("results.jsonl") if r.get("kind") == "timed" and "error" not in r]
    errors = [r for r in rows("results.jsonl") if "error" in r]
    misses = rows("proof-mismatch.jsonl")
    total = 0
    for arm in ARMS:
        recs = {r["key"]: r for r in timed if r["arm"] == arm}  # a clip rendered twice: the last row
        recs = [r for k, r in sorted(recs.items()) if (DEST / f"{arm}_{k}.mp4").exists()]
        on_disk = len(list(DEST.glob(f"{arm}_ex*_s*.mp4")))
        total += on_disk
        print(f"arm {arm}: {on_disk} of {CLIPS} clips in the folder, {len(recs)} with a row")
        if not recs:
            continue
        secs = [r["wall_s"] for r in recs]
        mean = sum(secs) / len(secs)
        print(f"  render s: mean {mean:.2f} (range {min(secs):.2f}-{max(secs):.2f}); target {TARGET} s, gap {mean - TARGET:+.2f} s")
        print(f"  jobs: {sorted({str(r.get('job')) for r in recs})}")
        print(f"  path: lowres_line {distinct(recs, 'lowres_line')}; sparse per forward {distinct(recs, 'sparse')}; "
              f"sol_steps {distinct(recs, 'sol_steps')}; stage_steps {distinct(recs, 'stage_steps')}; "
              f"compiled or captured in a timed clip: {max((r.get('programs_added', 0) + r.get('capture_calls', 0)) for r in recs)}")
        print(f"  path-proof mismatches: {[m for m in misses if m.get('arm') == arm] or 'none'}")
        one = recs[0]
        forwards = sum(one.get("step_s") or [])
        rest = one["wall_s"] - (one.get("to_denoise_s") or 0) - forwards
        print(f"  reconcile ({arm}_{one['key']}): wall {one['wall_s']} = prompt encode {one.get('to_denoise_s')} + forwards "
              f"{forwards:.3f} {one.get('step_s')} + after the last forward {rest:.3f}; sections {json.dumps(one.get('sections_s'))}")
    print(f"total: {total} of {len(ARMS) * CLIPS} clips; render-seconds.json rows: "
          f"{len(json.loads((DEST / 'render-seconds.json').read_text())) if (DEST / 'render-seconds.json').exists() else 'no file'}; "
          f"rows with an error: {[(r.get('arm'), r.get('key'), str(r['error'])[:120]) for r in errors] or 'none'}")


if __name__ == "__main__":
    main()
