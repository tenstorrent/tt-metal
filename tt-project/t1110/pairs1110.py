#!/usr/bin/env python3
"""t1110: Mystic 0.25 beside plain Turbo, one line a cell (device clips of ROWS.tsv, numbers of bgkept.jsonl).

    pairs1110.py ROWS.tsv BGKEPT.jsonl > table
"""
import json
import sys

from chart1110 import by_rule


def main():
    rows_file, bg_file = sys.argv[1:3]
    bg = {}
    for line in open(bg_file):
        if line.strip():
            d = json.loads(line)
            bg[d["clip"]] = d
    arms = {"mystic025": {}, "turbo": {}}
    order = []
    for line in open(rows_file):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        name = f[0].split("/")[-1]
        for arm in arms:
            pre = f"dev-{arm}-dense-"
            if name.startswith(pre):
                cell = name[len(pre):-len(".mp4")]
                arms[arm][cell] = (bg[name], f[8], f[9])
                if cell not in order:
                    order.append(cell)

    def side(x):
        d, r50, r100 = x
        return [f"{d['kept_50']:.3f} / {d['kept_100']:.3f} / {d['kept_min']:.3f}", f"{r50} / {r100}", by_rule(r50, r100)]

    head = ["cell", "Mystic kept_50/100/min", "Mystic stills 50%/100%", "Mystic", "Turbo kept_50/100/min",
            "Turbo stills 50%/100%", "Turbo"]
    table = [head]
    for cell in order:
        if cell in arms["mystic025"] and cell in arms["turbo"]:
            table.append([cell] + side(arms["mystic025"][cell]) + side(arms["turbo"][cell]))
    widths = [max(len(r[i]) for r in table) for i in range(len(head))]
    for r in table:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


if __name__ == "__main__":
    main()
