#!/usr/bin/env python3
"""t1026: link the finished clips of the old-case render into the user's folder, write render-seconds.json there and
note each arm once its 12 clips are in (`ttp note`, the coordinator posts the path). Run again and again by
chain1026.sh; every step is idempotent. Reads results.jsonl of the job's output folder; changes nothing there."""
import json
import os
import shutil
import subprocess
from pathlib import Path

OUT = Path("/home/smarton/fasth3/data/t1022/out/4dd5215c522c-oldcases")
DEST = Path("/home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases")
HERE = Path(__file__).resolve().parent
ARMS, CLIPS = "DFTS", 12


def main():
    if not (OUT / "results.jsonl").exists():
        return
    DEST.mkdir(parents=True, exist_ok=True)
    rows = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a line being written
        if rec.get("kind") != "timed" or "error" in rec:
            continue
        name = f"{rec['arm']}_{rec['key']}.mp4"
        src, dst = OUT / name, DEST / name
        if not src.exists():
            continue
        if not dst.exists():
            tmp = DEST / f".{name}.tmp"
            tmp.unlink(missing_ok=True)
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        rows[name] = {
            "clip": name, "arm": rec["arm"], "case": int(rec["ex"][2:]), "seed": rec["seed"],
            "render_s": rec["wall_s"], "job": rec.get("job", ""),
            "prompt_encode_s": rec.get("to_denoise_s"), "forward_s": rec.get("step_s"), "sections_s": rec.get("sections_s"),
        }
    order = sorted(rows.values(), key=lambda r: (ARMS.index(r["arm"]), r["case"], r["seed"]))
    tmp = DEST / ".render-seconds.json.tmp"
    tmp.write_text(json.dumps(order, indent=1) + "\n")
    os.replace(tmp, DEST / "render-seconds.json")
    for arm in ARMS:
        mark = HERE / f"noted-{arm}"
        if mark.exists() or sum(r["arm"] == arm for r in order) < CLIPS:
            continue
        text = f"arm {arm} done: {DEST}/ ({CLIPS} clips)"
        done = subprocess.run(["ttp", "note", text], capture_output=True, text=True)
        print(f"note {arm}: rc={done.returncode} {done.stdout.strip()[-200:]} {done.stderr.strip()[-200:]}", flush=True)
        if done.returncode == 0:
            mark.write_text(text + "\n")


if __name__ == "__main__":
    main()
