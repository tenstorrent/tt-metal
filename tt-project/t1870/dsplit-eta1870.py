"""t1870 decode split: one line on the pace of the authors' decode from its progress.jsonl (tiles done, when the
frames land at the last pace). Use: python3 -I dsplit-eta1870.py <progress.jsonl>"""
import json
import sys
import time

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
u = [r for r in rows if r.get("step") == "unit"]
if len(u) < 2:
    print("No pace yet.")
    sys.exit(0)
a, b = u[-2], u[-1]
pace = (b["s"] - a["s"]) / max(1, b["n"] - a["n"])
h, m, s = (int(v) for v in b["t"].split()[0].split(":"))
last = h * 3600 + m * 60 + s
now = int(time.time() - 8 * 3600) % 86400
gap = (now - last) % 86400
late = gap > 1.5 * 7 * pace  # a tile line comes every 7 tiles
if late:
    pace = gap / 7.0


def at(n):  # PST clock time when tile n ends, from the last logged tile at that pace
    t = last + max(0, n - b["n"]) * pace
    return f"{int(t // 3600) % 24:02d}:{int(t % 3600 // 60):02d} PST"


clock = f"{now // 3600:02d}:{now % 3600 // 60:02d} PST"
print(f"Read at {clock}: the last tile line is {b['n']} of 392 at {b['t']}; the pace is "
      + (f"slower than {pace:.0f}" if late else f"{pace:.0f}")
      + " s per tile (it was 35 s while the 16 CPUs were ours alone; another job of this task shares them since about "
      f"03:07 PST). At that pace frame 120 (tile 84) lands {'not before' if late else 'about'} {at(84)}, frame 24 (tile 112) "
      f"{'not before' if late else 'about'} {at(112)}, the whole clip with every frame's mean luma (auth-luma.json) "
      f"{'not before' if late else 'about'} {at(392)}.")
