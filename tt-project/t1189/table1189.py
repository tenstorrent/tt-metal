"""table1189.py <out dir of a label>...: rule (a)'s rows of task #1189 from each job's errs.jsonl and clip records.

err(k) = rms(device rows after forward k - the authors' rows after forward k) / rms(the authors' update of forward k),
forward 1 from the authors' noise, forwards 2-4 from the authors' saved state. Lines of RULE.txt part (a): a number
counts when its read-back is within 0.01; pass: on <= off + 0.005 on all 16 numbers; closer: on < off - 0.005 (video).
"""
import json
import re
import sys
from pathlib import Path

for folder in map(Path, sys.argv[1:]):
    rows = {}
    for line in (folder / "errs.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[(r["case"], r["name"].rsplit("-", 1)[1], r["forward"])] = r
    clips = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob(f"{folder.name}-*.json"))}
    first = next(iter(clips.values()))
    print(f"\n{folder.name}: blx04 job {first['job']}, tree {first['tree'][:12]}, {first['size']}, {first['frames']} frames")
    print("clip forward | video off    on   diff | audio off    on   diff | read-back max | video rows  | all rows")
    ok, closer, undecided = True, True, False
    for case in sorted({k[0] for k in rows}):
        for k in range(1, 5):
            off, on = rows.get((case, "off", k)), rows.get((case, "on", k))
            if off is None or on is None:
                print(f"{case:4} {k}: missing a row"); ok = closer = False; continue
            back = max(r.get(f"{m}_set", 0.0) for r in (off, on) for m in ("video", "audio"))
            dv, da = on["video"] - off["video"], on["audio"] - off["audio"]
            good, near = dv <= 0.005 and da <= 0.005, dv < -0.005
            if back > 0.01:
                undecided = True
            ok, closer = ok and good and back <= 0.01, closer and near and back <= 0.01
            print(
                f"{case:4} {k}       | {off['video']:.5f} {on['video']:.5f} {dv:+.5f} | {off['audio']:.5f} {on['audio']:.5f} {da:+.5f} |"
                f" {back:.5f}       | {'closer' if near else 'not further' if dv <= 0.005 else 'FURTHER':11} | {'pass' if good else 'MISS'}"
            )
    blk = [r for (case, arm, k), r in rows.items() if arm == "blkon"]
    for r in sorted(blk, key=lambda r: r["forward"]):
        print(f"{r['case']:4} {r['forward']} blkon | video {r['video']:.4f} audio {r['audio']:.4f} (block-rows clip, fix on)")
    print(f"part (a) on these rows: {'PASS' if ok else 'MISS'}; closer on the video rows at all 8 forwards: {closer}; undecided rows: {undecided}")
    for name, c in clips.items():
        times = [m.group(0) for line in c.get("lines", []) for m in [re.search(r"denoise breakdown.*", line)] if m]
        print(f"  {name}: host_time_embedding={c.get('host_time_embedding')} temb last dim={sorted({s[-1] for s in c.get('timestep_shapes', [])})}"
              f" prepare_modulation={c.get('prepare_modulation')} noise={c['noise']['result']} errors={c.get('errors')} warnings={len(c.get('warnings', []))} | {'; '.join(times)}")
