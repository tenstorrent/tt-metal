#!/usr/bin/env python3
"""t1110: TABLE.txt of the picked cell. Prints the answer (a hand-written text file), the head lines (a text file), the
rows of the cell out of ROWS.tsv with their bgkept numbers (chart1110.py's reading of both files), each row's clip and
strip, the final-rows PCC lines of fin1110.py, then the hand-written notes file.

    table1110.py ROWS.tsv BGKEPT.jsonl CELL ANSWER.txt HEAD.txt NOTES.txt [FINAL-PCC.jsonl] > TABLE.txt
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QS = ("0%", "25%", "50%", "75%", "100%")


def model(clip):
    return "Mystic 0.25" if "mystic025" in clip else "plain Turbo" if "turbo" in clip else "?"


def order(clip):  # the device clip, the reference, the device rows through the torch VAE, the preview, plain Turbo
    keys = ("dev-mystic025-dense", "ref-fp32torch-mystic025-exact", "dev-latents-torchvae-mystic025", "prediction-f1", "turbo")
    rank = 0 if clip.startswith(keys[0]) else 2 if clip.startswith(keys[2]) else 1
    rank = 3 if keys[3] in clip else rank
    return 4 + ("ref" in clip) if keys[4] in clip else rank


def main():
    rows_file, bg_file, cell, answer, head_file, notes = sys.argv[1:7]
    pcc_file = sys.argv[7] if len(sys.argv) > 7 else None
    spec = importlib.util.spec_from_file_location("chart1110", str(HERE / "chart1110.py"))
    chart = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chart)
    bg = {}
    for line in open(bg_file):
        if line.strip():
            d = json.loads(line)
            bg[d["clip"]] = d  # the last line of a clip wins
    head = ["row", "model", "ran on", "attention", "length", "size", "seed", "forwards", "kept_25", "kept_50", "kept_75",
            "kept_100", "kept_min", "bgkept band", "stills 50%", "stills 100%", "by the rule"]
    table, files, picked = [head], [], []
    for line in open(rows_file):
        if not line.strip() or line.startswith("#"):
            continue
        clip, where, attention, length, size, seed, forwards, export, r50, r100, strip = line.rstrip("\n").split("\t")
        name = clip.split("/")[-1]
        if cell not in name:
            continue
        assert r50 in chart.READS and r100 in chart.READS, line
        d = bg[name]
        picked.append((order(name), [model(name), where, attention, length, size, seed, forwards]
                       + [f"{d[k]:.3f}" for k in ("kept_25", "kept_50", "kept_75", "kept_100", "kept_min")]
                       + [chart.band(d["kept_min"]), r50, r100, chart.by_rule(r50, r100)], (clip, strip, export)))
    for n, (_, cells, paths) in enumerate(sorted(picked, key=lambda x: x[0]), 1):
        table.append([str(n)] + cells)
        files.append((n,) + paths)
    print(Path(answer).read_text().rstrip("\n") + "\n")
    print(Path(head_file).read_text().rstrip("\n") + "\n")
    widths = [max(len(r[i]) for r in table) for i in range(len(head))]
    for r in table:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    print("\nfiles of the rows (clip, strip; strips are relative to this folder):")
    for n, clip, strip, export in files:
        print(f"  {n}  {clip}\n     {strip}   export: {export}")
    if pcc_file and Path(pcc_file).exists():
        print("\nfinal video rows side by side (PCC of the two latents; fin1110.py; 1.0 = the same clip before the VAE):")
        for line in open(pcc_file):
            if not line.strip():
                continue
            d = json.loads(line)
            at = " / ".join(f"{d['pcc_top45_at'][q]:.3f}" for q in QS)
            print(f"  {d['label']}\n     whole latent {d['pcc']:.3f} | top 45% band (sign and wall) {d['pcc_top45']:.3f} | under it "
                  f"{d['pcc_bottom']:.3f} | the band at 0/25/50/75/100% of the clip: {at}")
    print("\n" + Path(notes).read_text().rstrip("\n"))


if __name__ == "__main__":
    main()
