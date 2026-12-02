"""table1162.py <cmp file> [<cmp file> ...]: the per-forward table of every LCM twin in cmp1125.py's output.

One block per twin: forward, the video sigma, video input PCC, video clean PCC, the audio sigma, audio input PCC, audio
clean PCC (clean = the forward's clean estimate against ComfyUI's x0 of that forward; input = what the forward read
against ComfyUI's input of that forward). A clean PCC under the bar (0.99) is marked with '<'.
"""
import re
import sys

BAR = 0.99
row = re.compile(r"\s+(video|audio) forward (\d) \(sigma ([\d.]+)\): (input|clean)\s+PCC ([\d.]+)")
for path in sys.argv[1:]:
    name, rows = None, {}

    def flush():
        if name and rows:
            print(f"{name}  ({path.rsplit('/', 1)[-1]})")
            print("  fwd  v sigma   v input  v clean    a sigma   a input  a clean")
            under = []
            for n in sorted(rows):
                r = rows[n]
                cells = []
                for s in ("video", "audio"):
                    clean = r.get((s, "clean"))
                    mark = "<" if clean is not None and clean[1] < BAR else " "
                    if mark == "<":
                        under.append(f"{s} {n}: {clean[1]:.5f}")
                    got = r.get((s, "input")) or clean
                    cell = lambda v: "   -   " if v is None else f"{v[1]:.5f}"
                    cells.append(f"{got[0]:.6f}  {cell(r.get((s, 'input')))}  {cell(clean)}{mark}" if got else "   -         -        -     ")
                print(f"  {n}    " + "   ".join(cells))
            print(f"  under {BAR}: {', '.join(under) if under else 'none'}")

    for line in open(path):
        if line.startswith("== "):
            flush()
            name, rows = line.split()[1], {}
            continue
        m = row.match(line)
        if m:
            rows.setdefault(int(m.group(2)), {})[(m.group(1), m.group(4))] = (float(m.group(3)), float(m.group(5)))
    flush()
