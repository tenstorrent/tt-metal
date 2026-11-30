#!/usr/bin/env python3
"""score1059.py: the measures and sheets of row 1, from the clips the jobs left and the windows in windows.json.

  fasth3-cpu python -I score1059.py            (a rerun skips what is on disk)

For every clip named in windows.json ({"<name>": {"fur": [x, y], "edge": [x, y]}}, both placed on the clip's
frame-100 still before any measure of it was read): bandnoise.py on the 128x128 fur window of the three exports,
then one look.py sheet a model and seed at the fur and one at the shelf edge (Chili's clip and our Mystic 8 dense
control as the first two rows), then table.json: each clip and export with tex_ratio, fur and whole-frame
flicker / amount, and the class by RULE.txt (read at the lossless export, fur flicker F).
The whole-clip measures (tex_ratio, whole-frame bandnoise) come from post1059.sh.
"""
import json
import subprocess
import sys
from pathlib import Path

PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
C = Path("/home/smarton/chat-run")
R = Path("/home/smarton/fasth3/data/t1059")
D = Path(__file__).resolve().parent
MEAS = R / "meas"
SHA = "8f79ff9811f4"
CHILI = (C / "ref/chili-slo-ex4-t2v-10s_42.mp4", (300, 480), (150, 20))
MYSTIC = (Path("/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/mysticd-ctl-c4-s42.mp4"), (330, 510), (250, 100))
EXPORTS = ("lossless", "v1", "crf17")
FUR = 128
ABSENT, YES = 2.13, 2.875  # RULE.txt: fur flicker F at the lossless export


def label_of(name):
    model, math = name.split("-")[:2]
    return f"{model}-{'default' if math == 'served' else 'exact'}"


def clip_of(name, export):
    out = R / "out" / f"{SHA}-{label_of(name)}"
    return {"lossless": out / "lossless" / f"{name}.mp4", "v1": out / f"{name}.mp4", "crf17": out / "crf17" / f"{name}.mp4"}[export]


def tool(script, *args):
    p = subprocess.run([PY, "-I", str(C / script), *map(str, args)], capture_output=True, text=True, cwd=MEAS)
    if p.returncode:
        raise RuntimeError(f"{script} {args}: {p.stderr[-400:]}")
    return p.stdout


def band(path):
    rec = json.loads(Path(path).read_text().strip().splitlines()[0])
    f, rest = rec["b1"].split("/")
    return float(f), float(rest.split("=")[0])


def klass(f):
    return "absent" if f <= ABSENT else "weaker" if f < YES else "yes"


def main():
    windows = json.loads((D / "windows.json").read_text())
    rows = []
    for name, win in sorted(windows.items()):
        x, y = win["fur"]
        for export in EXPORTS:
            clip = clip_of(name, export)
            if not clip.exists():
                continue
            out = MEAS / f"{name}.{export}.band-fur.json"
            if not out.exists() or out.stat().st_size == 0:
                out.write_text(tool("bandnoise.py", f"{clip}@{x}:{y}:{FUR}:{FUR}"))
            row = {"name": name, "export": export, "clip": str(clip), "fur_window": [x, y, FUR, FUR], "edge_window": [*win["edge"], 96, 96]}
            row["fur_F"], row["fur_A"] = band(out)
            whole, tex = MEAS / f"{name}.{export}.band-whole.json", MEAS / f"{name}.{export}.tex.json"
            if whole.exists() and whole.stat().st_size:
                row["whole_F"], row["whole_A"] = band(whole)
            if tex.exists() and tex.stat().st_size:
                row["tex_ratio"] = json.loads(tex.read_text().strip().splitlines()[0])["tex_ratio"]
            if export == "lossless":
                row["class"] = klass(row["fur_F"])
            rows.append(row)
    (MEAS / "table.json").write_text(json.dumps(rows, indent=1) + "\n")
    (MEAS / "sheets").mkdir(exist_ok=True)
    groups = {}
    for name in sorted(windows):
        parts = name.split("-")  # <model>-<math>-<arm>-c4-s<seed>
        groups.setdefault((parts[0], parts[-1]), []).append(name)
    for (model, seed), names in groups.items():
        for kind, ref_i in (("fur", 1), ("edge", 2)):
            sheet = MEAS / "sheets" / f"{model}-{seed}-{kind}.png"
            specs = [f"chili s42 (its file)={CHILI[0]}:{CHILI[ref_i][0]}:{CHILI[ref_i][1]}", f"mystic8 dense s42 (/v1 file)={MYSTIC[0]}:{MYSTIC[ref_i][0]}:{MYSTIC[ref_i][1]}"]
            for name in names:
                if clip_of(name, "lossless").exists():
                    x, y = windows[name][kind]
                    specs.append(f"{name} lossless={clip_of(name, 'lossless')}:{x}:{y}")
            stamp = sheet.with_suffix(".specs")
            if sheet.exists() and stamp.exists() and stamp.read_text() == "\n".join(specs):
                continue
            tool("look.py", sheet, *specs)
            stamp.write_text("\n".join(specs))
    for row in rows:
        if row["export"] == "lossless":
            print(json.dumps({k: row.get(k) for k in ("name", "export", "tex_ratio", "fur_F", "fur_A", "whole_F", "whole_A", "class")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
