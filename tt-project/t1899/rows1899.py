"""Task 1899: the stage rows of one or more results.jsonl files (arm S or arm M), one line per clip.
   rows1899.py <results.jsonl> [...]   prints: tag seed wall | each section | forwards (gaps between step ends) | rest
"""
import json
import sys

for path in sys.argv[1:]:
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "export":
            print(f"export of {r.get('of')}: {r.get('export_s')} s, {r.get('mp4_mb')} MB, load1 {r.get('load1', 0):.1f}")
            continue
        if "wall_s" not in r:
            continue
        sec = r.get("sections_s") or {}
        ends = r.get("step_end_s") or []
        gaps = [round(b - a, 2) for a, b in zip(ends, ends[1:])]
        d0 = (r.get("section_start_s") or {}).get("denoising")
        first = round(ends[0] - d0, 2) if ends and d0 is not None else None
        rest = round(r["wall_s"] - sum(v for v in sec.values() if isinstance(v, (int, float))), 2)
        print(
            f"{r.get('arm')} {r.get('tag')} seed {r.get('seed')}: wall {r['wall_s']:.2f} | "
            + " ".join(f"{k} {v:.2f}" for k, v in sec.items() if isinstance(v, (int, float)))
            + f" | first step end {first} then {gaps} | outside sections {rest} | load1 {r.get('load1', 0):.1f} aiclk {r.get('aiclk')} sha {r.get('sha')}"
        )
