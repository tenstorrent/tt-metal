#!/usr/bin/env python3
"""t1026: link the finished clips of the old-case render into the user's folder, write render-seconds.json there and
note each arm once its 12 clips are in (`ttp note`, the coordinator posts the path). Run again and again by
chain1026.sh; every step is idempotent. Reads results.jsonl of the job's output folder; changes nothing there.
The chain calls it every 20 s and each call leaves three more passes 5 s apart behind it, so a clip is in the
user's folder about 5 s after its row. One pass at a time (collect1026.lock); collect1026.alive is touched by
every pass."""
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

# T1026_OUT and T1026_DEST: a test's own folders
OUT = Path(os.environ.get("T1026_OUT", "/home/smarton/fasth3/data/t1022/out/4dd5215c522c-oldcases"))
DEST = Path(os.environ.get("T1026_DEST", "/home/smarton/fasth3/private/lowres-first2-v1t-10s-old-cases"))
HERE = Path(__file__).resolve().parent
# arms D and T only (coordinator update of 21:18 PST 11-29, message id 1761): F and S clips a job made stay in OUT
ARMS, CLIPS = "DT", 12


def main():
    with (HERE / "collect1026.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return  # another pass is at work
        one_pass()
        (HERE / "collect1026.alive").touch()


def one_pass():
    DEST.mkdir(parents=True, exist_ok=True)
    if not (OUT / "results.jsonl").exists():
        return
    rows = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a line being written
        if rec.get("kind") != "timed" or "error" in rec or rec.get("arm") not in ARMS:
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
        text = f"result: arm {arm} done, {CLIPS} clips in {DEST}/"
        if len(order) == CLIPS * len(ARMS):
            text += f" ({len(order)} clips with the other arm: all there)"
        done = subprocess.run(["ttp", "note", text], capture_output=True, text=True)
        print(f"note {arm}: rc={done.returncode} {done.stdout.strip()[-200:]} {done.stderr.strip()[-200:]}", flush=True)
        if done.returncode == 0:
            mark.write_text(text + "\n")
            for duty in ("o271", "o272", "o93"):  # the orders this render serves: progress on record, model-free
                subprocess.run(["ttp", "obligation", "progress", duty, f"t1026 {text} (render-seconds.json there)"],
                               capture_output=True, text=True)


if __name__ == "__main__":
    main()
    if os.fork() == 0:
        for _ in range(3):
            time.sleep(5)
            main()
