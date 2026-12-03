#!/usr/bin/env python3
"""fold1220.py: task 1205's kept chain clips (blx04, lxhc-<arm>-k<k>) read on the chat's scale, the one REPORT.md's
table of task #1215 uses: tt-project/t1215/stat8.py's measure (4-neighbour Laplacian variance of the grey frame at
672x384, ffmpeg scale + gray, as a share of the first picture's by PIL L + LANCZOS) on the client export
<name>.client.mp4 (frame-0 pin, x264 veryfast crf 17: what a client gets). Read only on task 1205's folders: it links
the exports into OUT/<arm>/c<k>.mp4 and the client stills into OUT/<arm>/last<k>.png, prints one block per arm and
writes OUT/rows.json. CPU only: run as `fasth3-cpu python3 fold1220.py`."""
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1215")
import stat8

SRC = [Path("/home/smarton/fasth3/data/t1205/out/lxhc"), Path("/home/smarton/fasth3/data/t1205/tmp/chainmeas")]
OUT = Path(os.environ.get("OUT", "/home/smarton/fasth3/private/lx-chain-runaway/t1205"))
ARMS = ["a", "lev085", "mlev085", "m", "lev10", "b06", "b09", "bf06", "c95", "c85", "d", "e9", "e3"]
FROM_A = ("bf06", "lev085", "mlev085", "m", "lev10")  # their clip 1 is arm a's clip 1


def source(arm, k, ext):
    name = f"lxhc-{'a' if arm in FROM_A and k == 1 else arm}-k{k}"
    for root in SRC:
        p = root / f"{name}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def main():
    ref = stat8.lap(np.asarray(stat8.Image.open(stat8.REF).convert("L").resize((stat8.W, stat8.H), stat8.Image.LANCZOS)))
    table = {}
    for arm in ARMS:
        d = OUT / arm
        k, missing = 1, []
        while True:
            mp4 = source(arm, k, "client.mp4")
            if mp4 is None:
                if source(arm, k, "yuv") is not None:
                    missing.append(k)  # kept, but its client export is not made yet
                break
            d.mkdir(parents=True, exist_ok=True)
            for src, dst in ((mp4, d / f"c{k}.mp4"), (source(arm, k, "client.png"), d / f"last{k}.png")):
                if src is not None and not dst.is_symlink():
                    os.symlink(src, dst)
            k += 1
        n = k - 1
        if n == 0 or (arm in FROM_A and n == 1):
            table[arm] = {"clips": 0, "no_export_yet": missing}
            print(f"{arm:6s} 0 clips" + (f" (clip {missing[0]} kept, client export not made yet)" if missing else ""), flush=True)
            continue
        rows = stat8.stat(str(d))
        first25 = []
        for i in range(1, n + 1):
            f = stat8.frames(str(d / f"c{i}.mp4"))
            first25.append(round(float(np.mean([stat8.lap(x) for x in f[:25]])) / ref, 3))
        joins = [r["join"] for r in rows if "join" in r]
        table[arm] = {"clips": n, "d_last": [r["d_last"] for r in rows], "d_mid": [r["d_mid"] for r in rows],
                      "d_first": [r["d_first"] for r in rows], "first25": first25, "grey_last": [r["grey_last"] for r in rows],
                      "join": joins, "no_export_yet": missing}
        fmt = lambda v, p=2: " ".join(f"{x:.{p}f}" for x in v)
        print(f"{arm:6s} {n} clips\n  d_last  {fmt(table[arm]['d_last'])}\n  d_mid   {fmt(table[arm]['d_mid'])}\n  first25 {fmt(first25)}\n"
              f"  grey    {fmt(table[arm]['grey_last'], 0)}\n  join    {fmt(joins)}" + (f"\n  clip {missing[0]} kept, client export not made yet" if missing else ""), flush=True)
    tmp = OUT / "rows.json.tmp"
    tmp.write_text(json.dumps(table, indent=1))
    os.replace(tmp, OUT / "rows.json")


if __name__ == "__main__":
    main()
