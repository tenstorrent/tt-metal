#!/usr/bin/env python3
"""Task 1328 step B, the miss branch: playable pairs of task 1324's 10-seed stream pair for the proposal.

  pairs10_1328.py <result folder> [<task 1324 result folder>]

Reads task 1324's exported clips and its table.json (read only) and writes <result>/pairs/H31e-s<S>.mp4 (3 small +
1 full Euler) and H31l-s<S>.mp4 (3 small + 1 full LCM) for seeds 42-51: as served left, the arm right, each 640x366,
labelled with the seed, the head travel and dip of task 1324's part 4 and its WORSE / BETTER / SAME reading, with
the arm's sound. Both sides are task 1324's own measure export without serving's sharpen (the same export on both).
Run through fasth3-cpu; a rerun skips finished pairs.
"""
import json
import subprocess
import sys
from pathlib import Path

ARMS = {"3+1": ("2e", "H31e", "3 small + 1 full Euler"), "3+1 LCM": ("2p", "H31l", "3 small + 1 full LCM")}


def text(s, y):
    s = s.replace(":", "\\:").replace("'", "").replace(",", "\\,")
    return f"drawtext=text='{s}':x=8:y={y}:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4"


def main(argv):
    out = Path(argv[0])
    src = Path(argv[1] if len(argv) > 1 else "/home/smarton/fasth3/private/head-dip-rate")
    table = json.loads((src / "table.json").read_text())
    pairs = out / "pairs"
    pairs.mkdir(exist_ok=True)
    made = []
    for key, (tok, short, long) in ARMS.items():
        for row in table["part4"][key]["per_seed"]:
            s = row["seed"]
            base = src / "clips" / f"srv-ex4fl-10-f4-eu-s{s}.mp4"
            arm = src / "clips" / f"srv-ex4fl-10-f3r1-{tok}-s{s}.mp4"
            dst = pairs / f"{short}-s{s}.mp4"
            made.append({"pair": dst.name, "arm": key, "seed": s, "side": row["side"], "T_srv": row["T_srv"],
                         "T_arm": row["T_arm"], "D_srv": row["D_srv"], "D_arm": row["D_arm"],
                         "base": str(base), "arm_clip": str(arm)})
            if dst.exists():
                continue
            left = f"LEFT as served, one pass 4 Euler, seed {s}: travel {row['T_srv']:.1f} px, dip {row['D_srv']} px"
            right = f"RIGHT {long}, seed {s}: travel {row['T_arm']:.1f} px, dip {row['D_arm']} px ({row['side']})"
            note = "task 1324 measure export, no sharpen, both sides"
            tmp = pairs / f".{short}-s{s}.tmp.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", str(base), "-i", str(arm), "-filter_complex",
                 f"[0:v]scale=640:366,{text(left, 8)},{text(note, 340)}[a];[1:v]scale=640:366,{text(right, 8)}[b];"
                 "[a][b]hstack=inputs=2", "-map", "1:a", "-c:a", "copy", "-shortest", "-c:v", "libx264", "-preset",
                 "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", "mbtree=0", "-movflags",
                 "+faststart", str(tmp)], check=True)
            tmp.rename(dst)
            print("pair video", dst, dst.stat().st_size, flush=True)
    (out / "pairs10.json").write_text(json.dumps({"table_made": table.get("made"), "pairs": made}, indent=1) + "\n")
    print("pairs10 done", len(made), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
