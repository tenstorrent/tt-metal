"""Compact table of sat1449.py's JSON lines: python -I sum1449.py ROWS.jsonl [mask]"""
import json
import os
import sys

FR = ["0", "1", "2", "4", "8", "12", "24", "48", "120"]


def main():
    mask = sys.argv[2] if len(sys.argv) > 2 else "full"
    print(
        f"mask {mask}: chroma magnitude / picture at frames {' '.join(FR)} | chroma f8/f0 | HSV S f8/f0 | gainU gainV still f0->f8 | Y-pic f0 f8 f24"
    )
    for line in open(sys.argv[1]):
        d = json.loads(line)
        ref, rows = d["ref"][mask], d["rows"]
        name = os.path.basename(d["clip"]).rsplit(".", 1)[0]
        c = [rows[f][mask]["chroma"] / ref["chroma"] if f in rows else float("nan") for f in FR]
        r0, r8 = rows["0"], rows["8"]
        y = [rows[f][mask]["y"] - ref["y"] if f in rows else float("nan") for f in ("0", "8", "24")]
        print(
            f"{name:34s} "
            + " ".join(f"{v:5.3f}" for v in c)
            + f" | {r8[mask]['chroma'] / r0[mask]['chroma']:5.3f} | {r8[mask]['sat'] / r0[mask]['sat']:5.3f}"
            + f" | U {r0['gain_u']:5.3f}->{r8['gain_u']:5.3f} V {r0['gain_v']:5.3f}->{r8['gain_v']:5.3f}"
            + " | "
            + " ".join(f"{v:+5.1f}" for v in y)
        )


main()
