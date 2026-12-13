"""Task 1722: the split job's rows as a table. rows1722.py <run folder> -> <run folder>/rows.md and rows.short."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines() if line.strip()]
lines = [
    "| arm | wave | hops | s (best / median or total) | equal rows | max abs | sha | load1 |",
    "|---|---|---|---|---|---|---|---|",
]
short = []
for r in rows:
    if r["arm"] == "setup":
        continue
    if "error" in r:
        lines.append(f"| {r['arm']} | - | - | error: {r['error'][:160]} | | | | {r['load1']} |")
        short.append(f"{r['arm']} error")
        continue
    secs = f"{r['best']} / {r['median']}" if "best" in r else f"{r['total']}"
    lines.append(
        f"| {r['arm']} | {r.get('wave')} | {r.get('hops')} | {secs} | {r.get('equal', 'ref')} | {r.get('max_abs', '')} | {r['sha']} | {r['load1']} |"
    )
    short.append(f"{r['arm']}/{r.get('wave')} {secs.split(' / ')[0]}s{'' if r.get('equal', True) else ' rows differ'}")
    if "parts" in r:
        lines.append(f"| {r['arm']} parts | | | {json.dumps(r['parts'])} | | | | |")
    if "device_wait_s" in r:
        short.append(f"dispatch {r['dispatch_s']} wait {r['device_wait_s']}")
(out / "rows.md").write_text("\n".join(lines) + "\n")
(out / "rows.short").write_text("; ".join(short) + "\n")
print("\n".join(lines))
